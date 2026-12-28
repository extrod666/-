"""板块 C：二维激光雷达障碍识别与“激光 + 视觉”校核节点（perception_fusion_node）。

职责（轻量校核，不涉及视觉 SLAM）：
1. 常规障碍物识别完全由二维激光雷达（lidar_node / /scan_raw）负责；
   超声波已独立作为近距防撞急停保险（由 mission_fsm_node 直接监听 /ultrasonic/state）。
2. 三态校核逻辑：
   - 视觉识别到消杀/终点色块 + 激光雷达同方位扇区存在近距物体 -> DISINFECT_TARGET / FINISH_TARGET（verified=True）。
   - 激光雷达前向扇区发现近距物体，且视觉未识别为立牌 -> OBSTACLE（静态障碍物）。
   - 视觉看到色块，但雷达同扇区无近距物体 -> 判定为远景杂色误报，输出 NONE。

坐标系约定：
- 内部与输出统一为“左负右正”（与视觉水平方位角 angle_deg 一致）。
- 标准 ROS LaserScan（REP-103）逆时针为正（左正右负），当 lidar_ccw_positive=True 时自动取反对齐。
"""

import math
import time
from typing import Dict, Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from disinfect_car.topics import (
    EVENT_DISINFECT_TARGET,
    EVENT_FINISH_TARGET,
    EVENT_NONE,
    EVENT_OBSTACLE,
    MARKER_DISINFECT,
    MARKER_FINISH,
    MARKER_NONE,
    TOPIC_FUSION_EVENT,
    TOPIC_LIDAR_STATE,
    TOPIC_SCAN_RAW,
    TOPIC_VISION_MARKER,
    dumps_json,
    loads_json,
)


def _normalize_deg(angle_deg: float) -> float:
    """将角度归一化至 [-180, 180)。"""
    while angle_deg >= 180.0:
        angle_deg -= 360.0
    while angle_deg < -180.0:
        angle_deg += 360.0
    return angle_deg


class PerceptionFusionNode(Node):
    """激光雷达障碍检测与视觉/雷达轻量化校核节点。"""

    def __init__(self) -> None:
        super().__init__('perception_fusion_node')

        self.declare_parameter('scan_topic', TOPIC_SCAN_RAW)
        self.declare_parameter('lidar_angle_offset_deg', 0.0)
        self.declare_parameter('lidar_ccw_positive', True)
        self.declare_parameter('front_half_angle_deg', 25.0)
        self.declare_parameter('side_sector_min_deg', 25.0)
        self.declare_parameter('side_sector_max_deg', 75.0)
        self.declare_parameter('match_half_angle_deg', 10.0)
        self.declare_parameter('obs_slow_dist_m', 0.55)
        self.declare_parameter('obs_stop_dist_m', 0.30)
        self.declare_parameter('marker_max_dist_m', 1.00)
        self.declare_parameter('vision_timeout_sec', 0.6)
        self.declare_parameter('scan_timeout_sec', 1.0)
        self.declare_parameter('publish_rate_hz', 15.0)

        self.scan_topic = str(self.get_parameter('scan_topic').value)
        self.offset_deg = float(self.get_parameter('lidar_angle_offset_deg').value)
        self.ccw_positive = bool(self.get_parameter('lidar_ccw_positive').value)
        self.front_half_deg = float(self.get_parameter('front_half_angle_deg').value)
        self.side_min_deg = float(self.get_parameter('side_sector_min_deg').value)
        self.side_max_deg = float(self.get_parameter('side_sector_max_deg').value)
        self.match_half_deg = float(self.get_parameter('match_half_angle_deg').value)
        self.obs_slow_dist = float(self.get_parameter('obs_slow_dist_m').value)
        self.obs_stop_dist = float(self.get_parameter('obs_stop_dist_m').value)
        self.marker_max_dist = float(self.get_parameter('marker_max_dist_m').value)
        self.vision_timeout = float(self.get_parameter('vision_timeout_sec').value)
        self.scan_timeout = float(self.get_parameter('scan_timeout_sec').value)

        self._last_scan: Optional[LaserScan] = None
        self._last_scan_ts = 0.0
        self._last_lidar: Dict = {}
        self._last_lidar_ts = 0.0
        self._last_vision: Dict = {}
        self._last_vision_ts = 0.0

        self.create_subscription(
            LaserScan, self.scan_topic, self._on_scan, qos_profile_sensor_data
        )
        self.create_subscription(String, TOPIC_LIDAR_STATE, self._on_lidar_state, 10)
        self.create_subscription(String, TOPIC_VISION_MARKER, self._on_vision, 10)
        self.event_pub = self.create_publisher(String, TOPIC_FUSION_EVENT, 10)

        rate = max(1.0, float(self.get_parameter('publish_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate, self._on_timer)

        self.get_logger().info(
            f'perception_fusion_node 已启动（纯激光雷达避障 + 视觉/雷达方位角校核）| '
            f'lidar={TOPIC_LIDAR_STATE} | vision={TOPIC_VISION_MARKER}'
        )

    def _on_scan(self, msg: LaserScan) -> None:
        self._last_scan = msg
        self._last_scan_ts = time.time()

    def _on_lidar_state(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self._last_lidar = data
            self._last_lidar_ts = time.time()

    def _on_vision(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self._last_vision = data
            self._last_vision_ts = time.time()

    def _to_car_angle_deg(self, raw_deg: float) -> float:
        """将雷达原始角转换为车体“左负右正”角度（度）。"""
        aligned = _normalize_deg(raw_deg + self.offset_deg)
        return _normalize_deg(-aligned if self.ccw_positive else aligned)

    def _sector_min_dist(self, scan: LaserScan, center_deg: float, half_deg: float) -> Tuple[float, float]:
        """在指定车体角度扇区（左负右正）内查找有效最小距离及其角度。"""
        min_d = float('inf')
        min_ang = 0.0
        r_min = max(0.02, float(scan.range_min))
        r_max = float(scan.range_max) if scan.range_max > r_min else 12.0

        for idx, dist in enumerate(scan.ranges):
            if not math.isfinite(dist):
                continue
            if dist <= r_min or dist >= r_max:
                continue
            raw_deg = math.degrees(scan.angle_min + idx * scan.angle_increment)
            ang = self._to_car_angle_deg(raw_deg)
            if abs(_normalize_deg(ang - center_deg)) <= half_deg:
                if dist < min_d:
                    min_d = dist
                    min_ang = ang
        return min_d, min_ang

    def _on_timer(self) -> None:
        now = time.time()
        lidar_state_fresh = bool(self._last_lidar) and (now - self._last_lidar_ts) <= self.scan_timeout
        scan_fresh = self._last_scan is not None and (now - self._last_scan_ts) <= self.scan_timeout
        if not lidar_state_fresh and not scan_fresh:
            return

        scan = self._last_scan if scan_fresh else None
        vision_fresh = (now - self._last_vision_ts) < self.vision_timeout
        v_detected = bool(vision_fresh and self._last_vision.get('detected', False))
        v_type = str(self._last_vision.get('marker_type', MARKER_NONE)) if v_detected else MARKER_NONE
        v_angle = float(self._last_vision.get('angle_deg', 0.0)) if v_detected else 0.0

        if lidar_state_fresh:
            front_d = float(self._last_lidar.get('front_min_dist_m', 9.99))
            if front_d >= 9.9:
                front_d = float('inf')
            front_ang = float(self._last_lidar.get('front_angle_deg', 0.0))
            left_d = float(self._last_lidar.get('left_min_dist_m', 9.99))
            right_d = float(self._last_lidar.get('right_min_dist_m', 9.99))
        elif scan is not None:
            front_d, front_ang = self._sector_min_dist(scan, 0.0, self.front_half_deg)
            side_center = 0.5 * (self.side_min_deg + self.side_max_deg)
            side_half = 0.5 * max(1.0, self.side_max_deg - self.side_min_deg)
            left_d, _ = self._sector_min_dist(scan, -side_center, side_half)
            right_d, _ = self._sector_min_dist(scan, +side_center, side_half)
        else:
            front_d, front_ang = float('inf'), 0.0
            left_d, right_d = float('inf'), float('inf')

        event_type = EVENT_NONE
        dist_m = front_d if math.isfinite(front_d) else 9.99
        angle_deg = front_ang if math.isfinite(front_d) else 0.0
        verified = False

        # 1) 优先做视觉 + 激光雷达同扇区测距校核（避免把消杀牌误判成普通障碍）
        if v_detected and v_type in (MARKER_DISINFECT, MARKER_FINISH) and scan is not None:
            m_dist, m_ang = self._sector_min_dist(scan, v_angle, self.match_half_deg)
            if m_dist <= self.marker_max_dist:
                event_type = (
                    EVENT_DISINFECT_TARGET if v_type == MARKER_DISINFECT else EVENT_FINISH_TARGET
                )
                dist_m = m_dist
                angle_deg = m_ang
                verified = True

        # 2) 未匹配到立牌时，由激光雷达前向扇区判定普通障碍物
        if event_type == EVENT_NONE and front_d <= self.obs_slow_dist:
            event_type = EVENT_OBSTACLE
            dist_m = front_d
            angle_deg = front_ang
            verified = True

        msg = String()
        msg.data = dumps_json({
            'event_type': event_type,
            'dist_m': round(dist_m, 3),
            'angle_deg': round(angle_deg, 2),
            'verified': verified,
            'front_min_dist_m': round(front_d, 3) if math.isfinite(front_d) else 9.99,
            'left_min_dist_m': round(left_d, 3) if math.isfinite(left_d) else 9.99,
            'right_min_dist_m': round(right_d, 3) if math.isfinite(right_d) else 9.99,
            'vision_fresh': vision_fresh,
            'ts': round(now, 3),
        })
        self.event_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PerceptionFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
