"""板块 C：二维激光雷达障碍识别与“激光 + 视觉”高度差交叉校核节点（perception_fusion_node）。

职责（轻量校核，不涉及视觉 SLAM）：
1. 立体静态障碍物由二维激光雷达（/scan_raw & /lidar/state）负责扫描测距，并计算左/右前侧及侧翼净空，
   为麦轮闭环避让提供实时距离反馈。
2. 地面低矮红/绿/蓝消杀小球高度低于激光雷达扫描面，采用“视觉识别测距 + 激光雷达同方位反向互斥校核”：
   - 若前向激光雷达探测到近距立体障碍（<= obs_stop_dist）：安全优先，直接输出 OBSTACLE；
   - 若视觉识别到地面红/蓝消杀球（单目距 <= marker_max_dist）且同方位激光雷达无近距高障碍（> marker_lidar_clear_dist）：
     高度差校核通过，确认为地面待消杀目标 DISINFECT_TARGET（绿球对应 FINISH_TARGET）；
   - 若视觉看到色块但激光雷达同方位存在近距高物体（<= marker_lidar_clear_dist）：
     校核判定为高大彩色障碍物，拒绝误消杀并按 OBSTACLE 避让；
   - 若仅雷达前向扇区发现近距物体（<= obs_slow_dist）：输出 OBSTACLE。

坐标系约定：
- 内部与输出统一为“左负右正”（与视觉水平方位角 angle_deg 一致）。
- 标准 ROS LaserScan（REP-103）逆时针为正（左正右负），当 lidar_ccw_positive=True 时自动取反对齐。
"""

import math
import time
from typing import Any, Dict, List, Optional, Tuple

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
        self.declare_parameter('match_half_angle_deg', 12.0)
        self.declare_parameter('obs_slow_dist_m', 0.55)
        self.declare_parameter('obs_stop_dist_m', 0.30)
        self.declare_parameter('marker_max_dist_m', 0.54)
        self.declare_parameter('marker_lidar_clear_dist_m', 0.45)
        self.declare_parameter('disinfect_ball_colors', ['RED', 'BLUE'])
        self.declare_parameter('finish_ball_colors', ['GREEN'])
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
        self.marker_lidar_clear_dist = float(self.get_parameter('marker_lidar_clear_dist_m').value)
        self.disinfect_colors = {str(c).upper() for c in self.get_parameter('disinfect_ball_colors').value}
        self.finish_colors = {str(c).upper() for c in self.get_parameter('finish_ball_colors').value}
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

    def _select_ball_candidate(self, balls: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """从视觉识别球列表中选出优先级最高、距离最近的合法目标球（消杀球优先于终点球）。"""
        disinfect_cands: List[Dict[str, Any]] = []
        finish_cands: List[Dict[str, Any]] = []
        for b in balls:
            if not isinstance(b, dict):
                continue
            color = str(b.get('color', '')).upper()
            b_dist = float(b.get('dist_m', 9.99))
            if b_dist <= 0.02 or b_dist > self.marker_max_dist:
                continue
            if color in self.disinfect_colors:
                disinfect_cands.append(b)
            elif color in self.finish_colors:
                finish_cands.append(b)
        if disinfect_cands:
            return min(disinfect_cands, key=lambda x: float(x.get('dist_m', 9.99)))
        if finish_cands:
            return min(finish_cands, key=lambda x: float(x.get('dist_m', 9.99)))
        return None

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
        v_balls = self._last_vision.get('balls', []) if v_detected else []
        if not isinstance(v_balls, list):
            v_balls = []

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

        # 计算车体左右侧翼净空（±45°~±115°），用于麦轮越障阶段实时检测障碍物是否被甩到身后
        if scan is not None:
            flank_left_d, _ = self._sector_min_dist(scan, -80.0, 35.0)
            flank_right_d, _ = self._sector_min_dist(scan, +80.0, 35.0)
        else:
            flank_left_d, flank_right_d = left_d, right_d

        event_type = EVENT_NONE
        dist_m = front_d if math.isfinite(front_d) else 9.99
        angle_deg = front_ang if math.isfinite(front_d) else 0.0
        verified = False
        target_color = ''
        sector_lidar_d = 9.99
        cross_check_note = 'CLEAR'

        # 1) 安全最高优先：前向激光雷达 <= 停车距离，必然按立体静态障碍物处理（绝不误冲撞）
        if front_d <= self.obs_stop_dist:
            event_type = EVENT_OBSTACLE
            dist_m = front_d
            angle_deg = front_ang
            verified = True
            cross_check_note = 'LIDAR_CLOSE_OBSTACLE'

        # 2) 地面低矮红/绿/蓝小球“视觉测距 + 激光高度差反向校核”
        if event_type == EVENT_NONE and v_detected:
            cand = self._select_ball_candidate(v_balls)
            if cand is not None:
                c_color = str(cand.get('color', '')).upper()
                c_ang = float(cand.get('angle_deg', 0.0))
                c_dist = float(cand.get('dist_m', 9.99))
                if scan is not None:
                    sec_d, _ = self._sector_min_dist(scan, c_ang, self.match_half_deg)
                    sector_lidar_d = sec_d if math.isfinite(sec_d) else 9.99
                else:
                    sector_lidar_d = front_d if math.isfinite(front_d) else 9.99

                # 高度差交叉校核：地面小球低于雷达扫描面，若同方位雷达无近距高障碍则确认是低矮小球；
                # 若同方位雷达扫到与球距离重合的近距高物体（<= marker_lidar_clear_dist 且 <= c_dist + 0.08m），
                # 则判定为高大彩色障碍物拒绝误消杀（避免把球后方 10~15cm 的墙面/立障误判为球本身）
                is_tall_box_in_sector = (
                    sector_lidar_d <= self.marker_lidar_clear_dist
                    and sector_lidar_d <= (c_dist + 0.08)
                )
                if not is_tall_box_in_sector:
                    event_type = (
                        EVENT_DISINFECT_TARGET if c_color in self.disinfect_colors else EVENT_FINISH_TARGET
                    )
                    dist_m = c_dist
                    angle_deg = c_ang
                    verified = True
                    target_color = c_color
                    cross_check_note = f'FLOOR_BALL_{c_color}_VERIFIED'
                else:
                    cross_check_note = f'REJECT_{c_color}_TALL_OBSTACLE'
            elif v_type in (MARKER_DISINFECT, MARKER_FINISH) and scan is not None:
                # 兼容旧版立式标牌协议
                m_dist, m_ang = self._sector_min_dist(scan, v_angle, self.match_half_deg)
                if m_dist <= self.marker_max_dist:
                    event_type = (
                        EVENT_DISINFECT_TARGET if v_type == MARKER_DISINFECT else EVENT_FINISH_TARGET
                    )
                    dist_m = m_dist
                    angle_deg = m_ang
                    verified = True
                    cross_check_note = 'LEGACY_SIGN_VERIFIED'

        # 3) 未确认消杀目标时，前向激光雷达 <= 减速距离判定为普通静态障碍物
        if event_type == EVENT_NONE and front_d <= self.obs_slow_dist:
            event_type = EVENT_OBSTACLE
            dist_m = front_d
            angle_deg = front_ang
            verified = True
            if cross_check_note == 'CLEAR':
                cross_check_note = 'LIDAR_OBSTACLE'

        msg = String()
        msg.data = dumps_json({
            'event_type': event_type,
            'dist_m': round(dist_m, 3),
            'angle_deg': round(angle_deg, 2),
            'verified': verified,
            'target_color': target_color,
            'lidar_sector_dist_m': round(sector_lidar_d, 3),
            'cross_check_note': cross_check_note,
            'front_min_dist_m': round(front_d, 3) if math.isfinite(front_d) else 9.99,
            'left_min_dist_m': round(left_d, 3) if math.isfinite(left_d) else 9.99,
            'right_min_dist_m': round(right_d, 3) if math.isfinite(right_d) else 9.99,
            'flank_left_min_dist_m': round(flank_left_d, 3) if math.isfinite(flank_left_d) else 9.99,
            'flank_right_min_dist_m': round(flank_right_d, 3) if math.isfinite(flank_right_d) else 9.99,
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
