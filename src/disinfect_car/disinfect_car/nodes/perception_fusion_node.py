"""板块 C：二维激光雷达感知与“激光 + 视觉”双向校核节点（perception_fusion_node）。

三态校核逻辑：
1. 视觉识别到立牌 + 雷达同扇区存在近距实体回波 -> DISINFECT_TARGET / FINISH_TARGET（verified=True）。
2. 雷达前向扇区发现近距物体，且视觉未识别为对应立牌 -> OBSTACLE（静态障碍物）。
3. 视觉看到色块，但雷达同扇区无近距物体 -> 判定为远景/行人衣物误报，输出 NONE。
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
    TOPIC_FUSION_EVENT,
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
    """激光雷达障碍检测与视觉/雷达双向校核节点。"""

    def __init__(self) -> None:
        super().__init__('perception_fusion_node')

        self.declare_parameter('scan_topic', TOPIC_SCAN_RAW)
        self.declare_parameter('lidar_angle_offset_deg', 0.0)
        self.declare_parameter('front_half_angle_deg', 25.0)
        self.declare_parameter('match_half_angle_deg', 10.0)
        self.declare_parameter('obs_slow_dist_m', 0.55)
        self.declare_parameter('obs_stop_dist_m', 0.30)
        self.declare_parameter('marker_max_dist_m', 1.00)
        self.declare_parameter('publish_rate_hz', 15.0)

        self.scan_topic = str(self.get_parameter('scan_topic').value)
        self.offset_deg = float(self.get_parameter('lidar_angle_offset_deg').value)
        self.front_half_deg = float(self.get_parameter('front_half_angle_deg').value)
        self.match_half_deg = float(self.get_parameter('match_half_angle_deg').value)
        self.obs_slow_dist = float(self.get_parameter('obs_slow_dist_m').value)
        self.obs_stop_dist = float(self.get_parameter('obs_stop_dist_m').value)
        self.marker_max_dist = float(self.get_parameter('marker_max_dist_m').value)

        self._last_scan: Optional[LaserScan] = None
        self._last_vision: Dict = {}
        self._last_vision_ts = 0.0

        self.create_subscription(
            LaserScan, self.scan_topic, self._on_scan, qos_profile_sensor_data
        )
        self.create_subscription(String, TOPIC_VISION_MARKER, self._on_vision, 10)
        self.event_pub = self.create_publisher(String, TOPIC_FUSION_EVENT, 10)

        rate = max(1.0, float(self.get_parameter('publish_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate, self._on_timer)

        self.get_logger().info(f'perception_fusion_node 已启动 | scan={self.scan_topic}')

    def _on_scan(self, msg: LaserScan) -> None:
        self._last_scan = msg

    def _on_vision(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self._last_vision = data
            self._last_vision_ts = time.time()

    def _sector_min_dist(self, scan: LaserScan, center_deg: float, half_deg: float) -> Tuple[float, float]:
        """在指定角度扇区内查找有效最小距离及其角度。"""
        min_d = float('inf')
        min_ang = 0.0
        for idx, dist in enumerate(scan.ranges):
            if not math.isfinite(dist):
                continue
            if dist <= scan.range_min or dist >= scan.range_max:
                continue
            raw_deg = math.degrees(scan.angle_min + idx * scan.angle_increment)
            ang = _normalize_deg(raw_deg + self.offset_deg)
            if abs(_normalize_deg(ang - center_deg)) <= half_deg:
                if dist < min_d:
                    min_d = dist
                    min_ang = ang
        return min_d, min_ang

    def _on_timer(self) -> None:
        if self._last_scan is None:
            return

        scan = self._last_scan
        vision_fresh = (time.time() - self._last_vision_ts) < 0.6
        v_detected = bool(vision_fresh and self._last_vision.get('detected', False))
        v_type = str(self._last_vision.get('marker_type', MARKER_NONE)) if v_detected else MARKER_NONE
        v_angle = float(self._last_vision.get('angle_deg', 0.0)) if v_detected else 0.0

        event_type = EVENT_NONE
        dist_m = 9.99
        angle_deg = 0.0
        verified = False

        # 1) 优先做视觉 + 雷达同扇区校核（避免把消杀牌误判成普通障碍）
        if v_detected and v_type in (MARKER_DISINFECT, MARKER_FINISH):
            m_dist, m_ang = self._sector_min_dist(scan, v_angle, self.match_half_deg)
            if m_dist <= self.marker_max_dist:
                event_type = (
                    EVENT_DISINFECT_TARGET if v_type == MARKER_DISINFECT else EVENT_FINISH_TARGET
                )
                dist_m = m_dist
                angle_deg = m_ang
                verified = True
            # 若雷达同方位无近距回波，则视为远景误报，继续检测前方真实障碍

        # 2) 未匹配到立牌时，检查车头前向扇区是否存在普通静态障碍物
        if event_type == EVENT_NONE:
            front_d, front_ang = self._sector_min_dist(scan, 0.0, self.front_half_deg)
            if front_d <= self.obs_slow_dist:
                event_type = EVENT_OBSTACLE
                dist_m = front_d
                angle_deg = front_ang
                verified = True
            elif math.isfinite(front_d):
                dist_m = front_d
                angle_deg = front_ang

        msg = String()
        msg.data = dumps_json({
            'event_type': event_type,
            'dist_m': round(dist_m, 3),
            'angle_deg': round(angle_deg, 2),
            'verified': verified,
            'ts': round(time.time(), 3),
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
