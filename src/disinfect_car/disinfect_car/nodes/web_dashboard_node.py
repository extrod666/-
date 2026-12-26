"""板块 D+（20 分拓展）：Web 实时监控与自动 CSV 数据记录节点（web_dashboard_node）。

当前骨架已实现：
- 零侵入订阅 /fsm/state，自动按固定周期将运行数据写入 docs/data/run_YYYYMMDD_HHMMSS.csv；
- 预留 /fsm/cmd 发布器与 web_port 参数，后续在此挂载 Flask/FastAPI 提供实时画面、曲线与一键启停/急停。
"""

import csv
import os
import time
from datetime import datetime

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from disinfect_car.topics import TOPIC_FSM_CMD, TOPIC_FSM_STATE, loads_json

CSV_FIELDS = [
    'ts',
    'state',
    'led',
    'linear_x',
    'angular_z',
    'err',
    'ir_bits',
    'obstacle_dist_m',
    'disinfect_done',
    'disinfect_goal',
    'fusion_event',
]


class WebDashboardNode(Node):
    """运行日志自动采集与 Web 监控扩展节点。"""

    def __init__(self) -> None:
        super().__init__('web_dashboard_node')

        self.declare_parameter('log_dir', 'docs/data')
        self.declare_parameter('enable_csv_log', True)
        self.declare_parameter('log_interval_sec', 0.1)
        self.declare_parameter('web_port', 8080)

        self.enable_csv = bool(self.get_parameter('enable_csv_log').value)
        self.log_interval = float(self.get_parameter('log_interval_sec').value)
        self.log_dir = str(self.get_parameter('log_dir').value)
        self.web_port = int(self.get_parameter('web_port').value)

        self._last_write_ts = 0.0
        self._csv_file = None
        self._csv_writer = None
        self._latest_state = {}

        if self.enable_csv:
            os.makedirs(self.log_dir, exist_ok=True)
            fname = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            self.csv_path = os.path.join(self.log_dir, fname)
            self._csv_file = open(self.csv_path, 'w', newline='', encoding='utf-8')
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=CSV_FIELDS)
            self._csv_writer.writeheader()
            self._csv_file.flush()
            self.get_logger().info(f'CSV 日志已开启: {self.csv_path}')

        self.cmd_pub = self.create_publisher(String, TOPIC_FSM_CMD, 10)
        self.create_subscription(String, TOPIC_FSM_STATE, self._on_state, 20)

        # TODO(板块 D+): 在此用守护线程启动 Flask/FastAPI（监听 0.0.0.0:self.web_port），
        # 提供 /api/state、/api/cmd（转发到 self.cmd_pub）、/video_feed（MJPEG 调试图像流）。
        self.get_logger().info(f'web_dashboard_node 已启动（Web 端口预留: {self.web_port}）')

    def _on_state(self, msg: String) -> None:
        data = loads_json(msg.data)
        if not data:
            return
        self._latest_state = data

        if self._csv_writer is None:
            return
        now = time.time()
        if (now - self._last_write_ts) < self.log_interval:
            return
        self._last_write_ts = now

        row = {field: data.get(field, '') for field in CSV_FIELDS}
        self._csv_writer.writerow(row)
        self._csv_file.flush()

    def destroy_node(self) -> None:
        if self._csv_file is not None:
            try:
                self._csv_file.flush()
                self._csv_file.close()
            except Exception:  # noqa: BLE001
                pass
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WebDashboardNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
