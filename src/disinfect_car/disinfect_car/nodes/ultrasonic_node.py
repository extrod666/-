"""独立传感器节点：STM32 超声波近距防撞急停节点（ultrasonic_node）。

职责：
1. 订阅底层 STM32 透传的 /ros_robot_controller/ultrasonic（std_msgs/UInt16，单位 mm）。
2. 仅作为正前方近距防撞急停保险（默认 < 0.10m 且连续命中 confirm_frames 帧触发急停），
   不参与常规障碍物减速/避障（常规障碍物检测完全由激光雷达负责）。
3. 独立发布 JSON 状态至 /ultrasonic/state。
"""

import time
from typing import Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, UInt16

from disinfect_car.topics import (
    TOPIC_ULTRASONIC_HARDWARE,
    TOPIC_ULTRASONIC_STATE,
    dumps_json,
)


class UltrasonicNode(Node):
    """超声波近距防撞急停独立节点。"""

    def __init__(self) -> None:
        super().__init__('ultrasonic_node')

        self.declare_parameter('ultrasonic_topic', TOPIC_ULTRASONIC_HARDWARE)
        self.declare_parameter('min_dist_m', 0.02)
        self.declare_parameter('max_dist_m', 4.0)
        self.declare_parameter('estop_dist_m', 0.10)
        self.declare_parameter('estop_confirm_frames', 2)
        self.declare_parameter('timeout_sec', 1.0)
        self.declare_parameter('publish_rate_hz', 15.0)

        self.ultrasonic_topic = str(self.get_parameter('ultrasonic_topic').value)
        self.min_dist = float(self.get_parameter('min_dist_m').value)
        self.max_dist = float(self.get_parameter('max_dist_m').value)
        self.estop_dist = float(self.get_parameter('estop_dist_m').value)
        self.estop_confirm = max(1, int(self.get_parameter('estop_confirm_frames').value))
        self.timeout_sec = float(self.get_parameter('timeout_sec').value)

        self._last_mm: Optional[int] = None
        self._last_ts = 0.0
        self._hit_count = 0

        self.create_subscription(UInt16, self.ultrasonic_topic, self._on_ultra, 10)
        self.pub = self.create_publisher(String, TOPIC_ULTRASONIC_STATE, 10)

        rate = max(1.0, float(self.get_parameter('publish_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate, self._on_timer)
        self.get_logger().info(
            f'ultrasonic_node 已启动 | topic={self.ultrasonic_topic} | '
            f'近距防撞急停阈值={self.estop_dist:.2f}m (连续{self.estop_confirm}帧)'
        )

    def _on_ultra(self, msg: UInt16) -> None:
        self._last_mm = int(msg.data)
        self._last_ts = time.time()

    def _on_timer(self) -> None:
        now = time.time()
        if self._last_mm is None or (now - self._last_ts) > self.timeout_sec:
            return

        dist_m = self._last_mm / 1000.0
        valid = self.min_dist <= dist_m <= self.max_dist
        out_dist = round(dist_m, 3) if valid else 9.99

        if valid and dist_m <= self.estop_dist:
            self._hit_count += 1
        else:
            self._hit_count = 0

        estop_triggered = self._hit_count >= self.estop_confirm

        msg = String()
        msg.data = dumps_json({
            'dist_m': out_dist,
            'dist_mm': self._last_mm,
            'valid': valid,
            'estop_dist_m': round(self.estop_dist, 3),
            'estop_triggered': estop_triggered,
            'ts': round(now, 3),
        })
        self.pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = UltrasonicNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
