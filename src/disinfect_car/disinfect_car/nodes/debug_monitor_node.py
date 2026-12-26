"""调试监控节点（debug_monitor_node）。

职责：
1. 统一订阅全车各模块关键话题：
   - /ir_line/state      （自主循迹节点）
   - /vision/marker      （视觉识别节点）
   - /fusion/event       （雷达与视觉校核节点）
   - /fsm/state          （核心控制与消杀状态机）
   - /controller/cmd_vel （实际下发给 STM32 底盘的速度指令）
2. 实时统计每个模块的在线状态（ONLINE / STALE / OFFLINE）、消息频率（Hz）与延迟（ms）。
3. 在终端输出结构化彩色状态面板，方便现场排错与调参；同时汇总发布 JSON 至 /debug/summary。
"""

import collections
import sys
import time
from typing import Any, Deque, Dict

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import String

from disinfect_car.topics import (
    TOPIC_CMD_VEL,
    TOPIC_DEBUG_SUMMARY,
    TOPIC_FSM_STATE,
    TOPIC_FUSION_EVENT,
    TOPIC_IR_LINE_STATE,
    TOPIC_VISION_MARKER,
    dumps_json,
    loads_json,
)

# ANSI 终端颜色（便于快速分辨 ONLINE / STALE / OFFLINE 及三色 LED）
C_RESET = '\033[0m'
C_BOLD = '\033[1m'
C_GREEN = '\033[92m'
C_YELLOW = '\033[93m'
C_RED = '\033[91m'
C_CYAN = '\033[96m'
C_GRAY = '\033[90m'


class _TopicTracker:
    """单话题接收统计器：记录最新数据、更新时间与滑动窗口频率。"""

    def __init__(self, window_sec: float = 2.0) -> None:
        self.window_sec = window_sec
        self.data: Dict[str, Any] = {}
        self.last_rx: float = 0.0
        self.count: int = 0
        self._stamps: Deque[float] = collections.deque()

    def update(self, payload: Dict[str, Any], now: float) -> None:
        self.data = payload
        self.last_rx = now
        self.count += 1
        self._stamps.append(now)
        self._prune(now)

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._stamps and self._stamps[0] < cutoff:
            self._stamps.popleft()

    def status(self, now: float, stale_timeout: float) -> Dict[str, Any]:
        self._prune(now)
        if self.last_rx <= 0.0:
            return {'health': 'OFFLINE', 'age_ms': -1, 'hz': 0.0, 'count': 0}
        age = now - self.last_rx
        health = 'ONLINE' if age <= stale_timeout else 'STALE'
        hz = len(self._stamps) / self.window_sec
        return {
            'health': health,
            'age_ms': int(age * 1000),
            'hz': round(hz, 1),
            'count': self.count,
        }


def _fmt_health(health: str) -> str:
    if health == 'ONLINE':
        return f'{C_GREEN}ONLINE {C_RESET}'
    if health == 'STALE':
        return f'{C_YELLOW}STALE  {C_RESET}'
    return f'{C_RED}OFFLINE{C_RESET}'


def _fmt_led(led: str) -> str:
    color = {
        'GREEN': C_GREEN,
        'YELLOW': C_YELLOW,
        'RED': C_RED,
        'BLUE': C_CYAN,
    }.get(led, C_GRAY)
    return f'{color}{C_BOLD}{led:<6}{C_RESET}'


def _fmt_ir_bar(bits: str) -> str:
    """将 4 位红外字符串渲染为直观图形，例如 '0110' -> '[· █ █ ·]'。"""
    if len(bits) != 4:
        return f'[????] {bits}'
    cells = ['█' if ch == '1' else '·' for ch in bits]
    return f"[{' '.join(cells)}] {bits}"


class DebugMonitorNode(Node):
    """全车多模块状态聚合与终端调试看板节点。"""

    def __init__(self) -> None:
        super().__init__('debug_monitor_node')

        self.declare_parameter('refresh_rate_hz', 2.0)
        self.declare_parameter('stale_timeout_sec', 1.0)
        self.declare_parameter('clear_screen', True)
        self.declare_parameter('publish_summary', True)

        self.stale_timeout = float(self.get_parameter('stale_timeout_sec').value)
        self.clear_screen = bool(self.get_parameter('clear_screen').value)
        self.publish_summary = bool(self.get_parameter('publish_summary').value)

        self.trackers: Dict[str, _TopicTracker] = {
            'ir': _TopicTracker(),
            'vision': _TopicTracker(),
            'fusion': _TopicTracker(),
            'fsm': _TopicTracker(),
            'cmd_vel': _TopicTracker(),
        }

        self.create_subscription(String, TOPIC_IR_LINE_STATE, self._make_json_cb('ir'), 10)
        self.create_subscription(String, TOPIC_VISION_MARKER, self._make_json_cb('vision'), 10)
        self.create_subscription(String, TOPIC_FUSION_EVENT, self._make_json_cb('fusion'), 10)
        self.create_subscription(String, TOPIC_FSM_STATE, self._make_json_cb('fsm'), 10)
        self.create_subscription(Twist, TOPIC_CMD_VEL, self._on_cmd_vel, 10)

        self.summary_pub = (
            self.create_publisher(String, TOPIC_DEBUG_SUMMARY, 10) if self.publish_summary else None
        )

        rate = max(0.5, float(self.get_parameter('refresh_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate, self._on_refresh)
        self.get_logger().info('debug_monitor_node 已启动，正在监听全车各模块状态...')

    def _make_json_cb(self, key: str):
        def _cb(msg: String) -> None:
            data = loads_json(msg.data)
            if data:
                self.trackers[key].update(data, time.time())

        return _cb

    def _on_cmd_vel(self, msg: Twist) -> None:
        self.trackers['cmd_vel'].update(
            {
                'linear_x': round(float(msg.linear.x), 3),
                'linear_y': round(float(msg.linear.y), 3),
                'angular_z': round(float(msg.angular.z), 3),
            },
            time.time(),
        )

    def _build_panel(self, now: float) -> str:
        st = {k: t.status(now, self.stale_timeout) for k, t in self.trackers.items()}
        ir = self.trackers['ir'].data
        vis = self.trackers['vision'].data
        fus = self.trackers['fusion'].data
        fsm = self.trackers['fsm'].data
        cmd = self.trackers['cmd_vel'].data

        ts_str = time.strftime('%H:%M:%S', time.localtime(now))
        lines = [
            f'{C_CYAN}{C_BOLD}================ MentorPi 智能循迹消杀小车 · 模块调试看板 ({ts_str}) ================ {C_RESET}',
            (
                f"[FSM  核心控制] {_fmt_health(st['fsm']['health'])} ({st['fsm']['hz']:4.1f}Hz) | "
                f"状态: {C_BOLD}{fsm.get('state', '-'):<12}{C_RESET} | "
                f"LED: {_fmt_led(str(fsm.get('led', 'OFF')))} | "
                f"消杀: {fsm.get('disinfect_done', 0)}/{fsm.get('disinfect_goal', 0)} "
                f"(余 {fsm.get('disinfect_remain_sec', 0.0):.1f}s / 冷却 {fsm.get('cooldown_remain_sec', 0.0):.1f}s)"
            ),
            (
                f"[CMD  底盘输出] {_fmt_health(st['cmd_vel']['health'])} ({st['cmd_vel']['hz']:4.1f}Hz) | "
                f"vx={cmd.get('linear_x', 0.0):+.3f} m/s  "
                f"vy={cmd.get('linear_y', 0.0):+.3f} m/s  "
                f"wz={cmd.get('angular_z', 0.0):+.3f} rad/s"
                + (
                    f"  | {C_RED}故障原因: {fsm.get('fault_reason')}{C_RESET}"
                    if fsm.get('fault_reason')
                    else ''
                )
            ),
            (
                f"[IR   自主循迹] {_fmt_health(st['ir']['health'])} ({st['ir']['hz']:4.1f}Hz) | "
                f"{_fmt_ir_bar(str(ir.get('bits', '----')))} | "
                f"err={float(ir.get('err', 0.0)):+.2f} | "
                f"路口={ir.get('is_cross', False)} 丢线={ir.get('is_lost', False)} "
                f"({ir.get('mode', '-')})"
            ),
            (
                f"[VIS  视觉识别] {_fmt_health(st['vision']['health'])} ({st['vision']['hz']:4.1f}Hz) | "
                f"目标={str(vis.get('marker_type', 'NONE')):<9} | "
                f"角度={float(vis.get('angle_deg', 0.0)):+5.1f}° | "
                f"面积={int(vis.get('area', 0)):5d} | "
                f"置信={float(vis.get('conf', 0.0)):.2f} | "
                f"FPS={float(vis.get('fps', 0.0)):.1f}"
            ),
            (
                f"[FUS  雷达融合] {_fmt_health(st['fusion']['health'])} ({st['fusion']['hz']:4.1f}Hz) | "
                f"事件={str(fus.get('event_type', 'NONE')):<16} (校核={fus.get('verified', False)}) | "
                f"目标距={float(fus.get('dist_m', 9.99)):.2f}m | "
                f"净空 L={float(fus.get('left_min_dist_m', 9.99)):.2f} "
                f"F={float(fus.get('front_min_dist_m', 9.99)):.2f} "
                f"R={float(fus.get('right_min_dist_m', 9.99)):.2f}m"
            ),
            f'{C_GRAY}提示: 另开终端发指令 -> ros2 topic pub --once /fsm/cmd std_msgs/msg/String \'{{data: "{{\\"cmd\\":\\"START\\"}}"}}\'{C_RESET}',
        ]
        return '\n'.join(lines)

    def _on_refresh(self) -> None:
        now = time.time()
        panel = self._build_panel(now)
        if self.clear_screen and sys.stdout.isatty():
            sys.stdout.write('\033[2J\033[H')
        sys.stdout.write(panel + '\n')
        sys.stdout.flush()

        if self.summary_pub is not None:
            summary = {
                'ts': round(now, 3),
                'modules': {
                    k: {
                        **t.status(now, self.stale_timeout),
                        'latest': t.data,
                    }
                    for k, t in self.trackers.items()
                },
            }
            msg = String()
            msg.data = dumps_json(summary)
            self.summary_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DebugMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
