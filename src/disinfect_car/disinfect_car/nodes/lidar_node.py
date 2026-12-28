"""独立传感器节点：二维激光雷达感知节点（lidar_node）。

职责：
1. 订阅底层激光雷达话题 /scan_raw（sensor_msgs/LaserScan）。
2. 将雷达原始极坐标统一对齐至车体“左负右正”坐标系。
3. 计算前向扇区与左/右侧辅助扇区最小净空，发布独立 JSON 状态至 /lidar/state。
"""

import math
import time
from typing import Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from disinfect_car.topics import TOPIC_LIDAR_STATE, TOPIC_SCAN_RAW, dumps_json


def _normalize_deg(angle_deg: float) -> float:
    while angle_deg >= 180.0:
        angle_deg -= 360.0
    while angle_deg < -180.0:
        angle_deg += 360.0
    return angle_deg


class LidarNode(Node):
    """二维激光雷达独立感知节点。"""

    def __init__(self) -> None:
        super().__init__('lidar_node')

        self.declare_parameter('scan_topic', TOPIC_SCAN_RAW)
        self.declare_parameter('lidar_angle_offset_deg', 0.0)
        self.declare_parameter('lidar_ccw_positive', True)
        self.declare_parameter('front_half_angle_deg', 25.0)
        self.declare_parameter('side_sector_min_deg', 25.0)
        self.declare_parameter('side_sector_max_deg', 75.0)
        self.declare_parameter('obs_slow_dist_m', 0.55)
        self.declare_parameter('obs_stop_dist_m', 0.30)
        self.declare_parameter('scan_timeout_sec', 1.0)
        self.declare_parameter('publish_rate_hz', 15.0)

        self.scan_topic = str(self.get_parameter('scan_topic').value)
        self.offset_deg = float(self.get_parameter('lidar_angle_offset_deg').value)
        self.ccw_positive = bool(self.get_parameter('lidar_ccw_positive').value)
        self.front_half_deg = float(self.get_parameter('front_half_angle_deg').value)
        self.side_min_deg = float(self.get_parameter('side_sector_min_deg').value)
        self.side_max_deg = float(self.get_parameter('side_sector_max_deg').value)
        self.obs_slow_dist = float(self.get_parameter('obs_slow_dist_m').value)
        self.obs_stop_dist = float(self.get_parameter('obs_stop_dist_m').value)
        self.scan_timeout = float(self.get_parameter('scan_timeout_sec').value)

        self._last_scan: Optional[LaserScan] = None
        self._last_scan_ts = 0.0

        self.create_subscription(
            LaserScan, self.scan_topic, self._on_scan, qos_profile_sensor_data
        )
        self.pub = self.create_publisher(String, TOPIC_LIDAR_STATE, 10)

        rate = max(1.0, float(self.get_parameter('publish_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate, self._on_timer)
        self.get_logger().info(
            f'lidar_node 已启动 | scan={self.scan_topic} | ccw_positive={self.ccw_positive}'
        )

    def _on_scan(self, msg: LaserScan) -> None:
        self._last_scan = msg
        self._last_scan_ts = time.time()

    def _to_car_angle_deg(self, raw_deg: float) -> float:
        aligned = _normalize_deg(raw_deg + self.offset_deg)
        return _normalize_deg(-aligned if self.ccw_positive else aligned)

    def _sector_min_dist(
        self, scan: LaserScan, center_deg: float, half_deg: float
    ) -> Tuple[float, float, int]:
        min_d = float('inf')
        min_ang = 0.0
        valid_pts = 0
        r_min = max(0.02, float(scan.range_min))
        r_max = float(scan.range_max) if scan.range_max > r_min else 12.0

        for idx, dist in enumerate(scan.ranges):
            if not math.isfinite(dist) or dist <= r_min or dist >= r_max:
                continue
            valid_pts += 1
            raw_deg = math.degrees(scan.angle_min + idx * scan.angle_increment)
            ang = self._to_car_angle_deg(raw_deg)
            if abs(_normalize_deg(ang - center_deg)) <= half_deg:
                if dist < min_d:
                    min_d = dist
                    min_ang = ang
        return min_d, min_ang, valid_pts

    def _on_timer(self) -> None:
        now = time.time()
        if self._last_scan is None or (now - self._last_scan_ts) > self.scan_timeout:
            return

        scan = self._last_scan
        front_d, front_ang, valid_pts = self._sector_min_dist(scan, 0.0, self.front_half_deg)
        side_center = 0.5 * (self.side_min_deg + self.side_max_deg)
        side_half = 0.5 * max(1.0, self.side_max_deg - self.side_min_deg)
        left_d, _, _ = self._sector_min_dist(scan, -side_center, side_half)
        right_d, _, _ = self._sector_min_dist(scan, +side_center, side_half)

        msg = String()
        msg.data = dumps_json({
            'front_min_dist_m': round(front_d, 3) if math.isfinite(front_d) else 9.99,
            'front_angle_deg': round(front_ang, 2) if math.isfinite(front_d) else 0.0,
            'left_min_dist_m': round(left_d, 3) if math.isfinite(left_d) else 9.99,
            'right_min_dist_m': round(right_d, 3) if math.isfinite(right_d) else 9.99,
            'valid_points': valid_pts,
            'obs_slow': bool(front_d <= self.obs_slow_dist),
            'obs_stop': bool(front_d <= self.obs_stop_dist),
            'ts': round(now, 3),
        })
        self.pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LidarNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
