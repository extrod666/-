"""板块 D：中央有限状态机与执行控制节点（mission_fsm_node）。

严格抢占优先级：
  P1 最高：FAULT_STOP（急停 / 丢线超时）      -> 红灯，锁死速度为 0
  P2     ：DISINFECTING（校核消杀延时模拟）    -> 红灯，停车延时并加冷却锁
  P3     ：OBS_SLOW / OBS_STOP（遇障减速待命） -> 黄灯，远距减速、近距停车
  P4     ：LINE_FOLLOW / CROSS_PASS（循迹）    -> 绿灯，PD 差速跟线 / 路口直行
  P5 终止：FINISHED（达标 + 识别异色终点牌）   -> 熄灭/提示音，平稳停车完工
"""

import time
from typing import Dict, List

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import String

from disinfect_car.topics import (
    CMD_ESTOP,
    CMD_RESET,
    CMD_START,
    EVENT_DISINFECT_TARGET,
    EVENT_FINISH_TARGET,
    EVENT_NONE,
    EVENT_OBSTACLE,
    LED_COLOR_MAP,
    STATE_CROSS_PASS,
    STATE_DISINFECTING,
    STATE_FAULT_STOP,
    STATE_FINISHED,
    STATE_IDLE,
    STATE_LINE_FOLLOW,
    STATE_OBS_SLOW,
    STATE_OBS_STOP,
    TOPIC_CMD_VEL,
    TOPIC_FSM_CMD,
    TOPIC_FSM_STATE,
    TOPIC_FUSION_EVENT,
    TOPIC_IR_LINE_STATE,
    TOPIC_SET_BUZZER,
    TOPIC_SET_RGB,
    dumps_json,
    loads_json,
)

# 兼容未安装 ros_robot_controller_msgs 的离线虚拟机环境
try:
    from ros_robot_controller_msgs.msg import BuzzerState, RGBState, RGBStates

    HAS_RRC_MSGS = True
except ImportError:
    BuzzerState = None
    RGBState = None
    RGBStates = None
    HAS_RRC_MSGS = False


class MissionFsmNode(Node):
    """中央任务调度状态机节点。"""

    def __init__(self) -> None:
        super().__init__('mission_fsm_node')

        self.declare_parameter('cruise_speed', 0.18)
        self.declare_parameter('slow_speed', 0.07)
        self.declare_parameter('cross_speed', 0.16)
        self.declare_parameter('kp', 0.85)
        self.declare_parameter('kd', 0.18)
        self.declare_parameter('max_angular_z', 1.2)
        self.declare_parameter('cross_pass_sec', 0.55)
        self.declare_parameter('lost_recover_sec', 1.5)
        self.declare_parameter('lost_recover_angular_z', 0.45)
        self.declare_parameter('marker_stop_dist_m', 0.45)
        self.declare_parameter('disinfect_duration_sec', 3.0)
        self.declare_parameter('disinfect_cooldown_sec', 3.0)
        self.declare_parameter('disinfect_goal', 3)
        self.declare_parameter('obs_slow_dist_m', 0.55)
        self.declare_parameter('obs_stop_dist_m', 0.30)
        self.declare_parameter('control_rate_hz', 20.0)
        self.declare_parameter('auto_start', False)
        self.declare_parameter('rgb_indices', [0, 1])

        self.cruise_speed = float(self.get_parameter('cruise_speed').value)
        self.slow_speed = float(self.get_parameter('slow_speed').value)
        self.cross_speed = float(self.get_parameter('cross_speed').value)
        self.kp = float(self.get_parameter('kp').value)
        self.kd = float(self.get_parameter('kd').value)
        self.max_wz = float(self.get_parameter('max_angular_z').value)
        self.cross_pass_sec = float(self.get_parameter('cross_pass_sec').value)
        self.lost_recover_sec = float(self.get_parameter('lost_recover_sec').value)
        self.lost_recover_wz = float(self.get_parameter('lost_recover_angular_z').value)
        self.marker_stop_dist = float(self.get_parameter('marker_stop_dist_m').value)
        self.disinfect_sec = float(self.get_parameter('disinfect_duration_sec').value)
        self.cooldown_sec = float(self.get_parameter('disinfect_cooldown_sec').value)
        self.disinfect_goal = int(self.get_parameter('disinfect_goal').value)
        self.obs_slow_dist = float(self.get_parameter('obs_slow_dist_m').value)
        self.obs_stop_dist = float(self.get_parameter('obs_stop_dist_m').value)
        self.rgb_indices: List[int] = list(self.get_parameter('rgb_indices').value)

        auto_start = bool(self.get_parameter('auto_start').value)
        self.state = STATE_LINE_FOLLOW if auto_start else STATE_IDLE
        self.led_color = 'GREEN' if auto_start else 'OFF'
        self._last_led_sent = ''

        self.ir_data: Dict = {'bits': '0110', 'err': 0.0, 'is_cross': False, 'is_lost': False}
        self.fusion_data: Dict = {'event_type': EVENT_NONE, 'dist_m': 9.99, 'verified': False}
        self._last_err = 0.0
        self._last_dir = 1.0  # 丢线回正记忆方向

        self.disinfect_done = 0
        self._estop_latched = False
        self._cross_until = 0.0
        self._lost_since = 0.0
        self._disinfect_until = 0.0
        self._cooldown_until = 0.0

        self.cmd_vel_pub = self.create_publisher(Twist, TOPIC_CMD_VEL, 10)
        self.state_pub = self.create_publisher(String, TOPIC_FSM_STATE, 10)
        self.rgb_pub = self.create_publisher(RGBStates, TOPIC_SET_RGB, 10) if HAS_RRC_MSGS else None
        self.buzzer_pub = self.create_publisher(BuzzerState, TOPIC_SET_BUZZER, 10) if HAS_RRC_MSGS else None

        self.create_subscription(String, TOPIC_IR_LINE_STATE, self._on_ir, 10)
        self.create_subscription(String, TOPIC_FUSION_EVENT, self._on_fusion, 10)
        self.create_subscription(String, TOPIC_FSM_CMD, self._on_cmd, 10)

        rate = max(1.0, float(self.get_parameter('control_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate, self._tick)

        mode_hint = '实车 RRC 消息已启用' if HAS_RRC_MSGS else '离线模式（无 ros_robot_controller_msgs）'
        self.get_logger().info(f'mission_fsm_node 已启动 | init={self.state} | {mode_hint}')

    def _on_ir(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self.ir_data = data

    def _on_fusion(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self.fusion_data = data

    def _on_cmd(self, msg: String) -> None:
        data = loads_json(msg.data)
        cmd = str(data.get('cmd', '')).upper()
        if cmd == CMD_ESTOP:
            self._estop_latched = True
            self.state = STATE_FAULT_STOP
            self._beep(1800, 0.2, 0.1, 2)
            self.get_logger().warn('收到急停指令 ESTOP，进入 P1 FAULT_STOP')
        elif cmd == CMD_START:
            if not self._estop_latched and self.state in (STATE_IDLE, STATE_FINISHED):
                self.state = STATE_LINE_FOLLOW
                self.get_logger().info('收到 START，进入 LINE_FOLLOW')
        elif cmd == CMD_RESET:
            self._estop_latched = False
            self.disinfect_done = 0
            self._lost_since = 0.0
            self._cross_until = 0.0
            self._disinfect_until = 0.0
            self._cooldown_until = 0.0
            self.state = STATE_IDLE
            self.get_logger().info('收到 RESET，状态与计数已清零，回到 IDLE')

    def _set_led(self, color_name: str) -> None:
        self.led_color = color_name
        if color_name == self._last_led_sent:
            return
        self._last_led_sent = color_name
        r, g, b = LED_COLOR_MAP.get(color_name, (0, 0, 0))
        if self.rgb_pub is not None and HAS_RRC_MSGS:
            msg = RGBStates()
            msg.states = [
                RGBState(index=int(idx), red=int(r), green=int(g), blue=int(b))
                for idx in self.rgb_indices
            ]
            self.rgb_pub.publish(msg)
        else:
            self.get_logger().info(f'[LED 模拟] 切换为 {color_name} ({r},{g},{b})')

    def _beep(self, freq: int, on_t: float, off_t: float, repeat: int = 1) -> None:
        if self.buzzer_pub is not None and HAS_RRC_MSGS:
            msg = BuzzerState()
            msg.freq = int(freq)
            msg.on_time = float(on_t)
            msg.off_time = float(off_t)
            msg.repeat = int(repeat)
            self.buzzer_pub.publish(msg)

    def _publish_cmd_vel(self, vx: float, wz: float) -> None:
        twist = Twist()
        twist.linear.x = float(vx)
        twist.angular.z = float(wz)
        self.cmd_vel_pub.publish(twist)

    def _compute_pd_wz(self, err: float) -> float:
        d_err = err - self._last_err
        self._last_err = err
        if abs(err) > 0.05:
            self._last_dir = -1.0 if err < 0.0 else 1.0
        wz = -(self.kp * err + self.kd * d_err)
        return max(-self.max_wz, min(self.max_wz, wz))

    def _tick(self) -> None:
        now = time.time()
        err = float(self.ir_data.get('err', 0.0))
        ir_bits = str(self.ir_data.get('bits', '0110'))
        is_cross = bool(self.ir_data.get('is_cross', False))
        is_lost = bool(self.ir_data.get('is_lost', False))

        ev_type = str(self.fusion_data.get('event_type', EVENT_NONE))
        ev_dist = float(self.fusion_data.get('dist_m', 9.99))
        ev_verified = bool(self.fusion_data.get('verified', False))

        vx, wz = 0.0, 0.0

        # ---- P1 最高：急停锁死 / 故障停机 ----
        if self._estop_latched or self.state == STATE_FAULT_STOP:
            self.state = STATE_FAULT_STOP
            self._set_led('RED')
        # ---- 待机与完工态 ----
        elif self.state == STATE_IDLE:
            self._set_led('OFF')
        elif self.state == STATE_FINISHED:
            self._set_led('OFF')
        # ---- P2：消杀延时作业中（不打断） ----
        elif self.state == STATE_DISINFECTING:
            self._set_led('RED')
            if now >= self._disinfect_until:
                self.disinfect_done += 1
                self._cooldown_until = now + self.cooldown_sec
                self.state = STATE_LINE_FOLLOW
                self._set_led('GREEN')
                self._beep(1200, 0.12, 0.08, 1)
                self.get_logger().info(
                    f'消杀完成 ({self.disinfect_done}/{self.disinfect_goal})，启动冷却锁 {self.cooldown_sec}s'
                )
        else:
            # 丢线超时监测（进入 P1 前先短时记忆回正）
            if is_lost:
                if self._lost_since <= 0.0:
                    self._lost_since = now
                if (now - self._lost_since) >= self.lost_recover_sec:
                    self.state = STATE_FAULT_STOP
                    self._set_led('RED')
                    self._beep(1800, 0.25, 0.1, 2)
                    self.get_logger().error('丢线超时，触发 P1 FAULT_STOP')
                    self._publish_cmd_vel(0.0, 0.0)
                    self._publish_state(0.0, 0.0, err, ir_bits, ev_dist, ev_type, now)
                    return
            else:
                self._lost_since = 0.0

            # P2 触发：校核到消杀立牌且不在冷却期
            if (
                ev_verified
                and ev_type == EVENT_DISINFECT_TARGET
                and ev_dist <= self.marker_stop_dist
                and now >= self._cooldown_until
            ):
                self.state = STATE_DISINFECTING
                self._disinfect_until = now + self.disinfect_sec
                self._set_led('RED')
                self._beep(1000, 0.2, 0.1, 1)
                self.get_logger().info(f'到达消杀点 dist={ev_dist:.2f}m，停车延时 {self.disinfect_sec}s')

            # P5 触发：消杀点数达标 + 校核到终点立牌
            elif (
                ev_verified
                and ev_type == EVENT_FINISH_TARGET
                and self.disinfect_done >= self.disinfect_goal
                and ev_dist <= self.marker_stop_dist
            ):
                self.state = STATE_FINISHED
                self._set_led('OFF')
                self._beep(1500, 0.15, 0.1, 3)
                self.get_logger().info('已达标并抵达终点立牌，任务完工 FINISHED！')

            # P3 触发：普通静态障碍物（远距黄灯减速，近距停车待命）
            elif ev_verified and ev_type == EVENT_OBSTACLE and ev_dist <= self.obs_stop_dist:
                self.state = STATE_OBS_STOP
                self._set_led('YELLOW')
            elif ev_verified and ev_type == EVENT_OBSTACLE and ev_dist <= self.obs_slow_dist:
                self.state = STATE_OBS_SLOW
                self._set_led('YELLOW')
                vx = self.slow_speed
                wz = self._compute_pd_wz(err)

            # P4：正常循迹 / 路口直行 / 短时丢线回正
            elif is_cross or now < self._cross_until:
                if is_cross:
                    self._cross_until = now + self.cross_pass_sec
                self.state = STATE_CROSS_PASS
                self._set_led('GREEN')
                vx = self.cross_speed
                wz = 0.0
            elif is_lost:
                self.state = STATE_LINE_FOLLOW
                self._set_led('YELLOW')
                vx = 0.0
                wz = -self._last_dir * self.lost_recover_wz
            else:
                self.state = STATE_LINE_FOLLOW
                self._set_led('GREEN')
                vx = self.cruise_speed
                wz = self._compute_pd_wz(err)

        self._publish_cmd_vel(vx, wz)
        self._publish_state(vx, wz, err, ir_bits, ev_dist, ev_type, now)

    def _publish_state(
        self, vx: float, wz: float, err: float, ir_bits: str, dist_m: float, ev_type: str, ts: float
    ) -> None:
        msg = String()
        msg.data = dumps_json({
            'state': self.state,
            'led': self.led_color,
            'linear_x': round(vx, 3),
            'angular_z': round(wz, 3),
            'err': round(err, 3),
            'ir_bits': ir_bits,
            'obstacle_dist_m': round(dist_m, 3),
            'disinfect_done': self.disinfect_done,
            'disinfect_goal': self.disinfect_goal,
            'fusion_event': ev_type,
            'ts': round(ts, 3),
        })
        self.state_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionFsmNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._publish_cmd_vel(0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
