"""板块 D：中央有限状态机与执行控制节点（mission_fsm_node）。

将消杀作业状态机耦合进核心控制节点，作为全车唯一运动决策与底层指令出口。
严格抢占优先级：
  P1 最高：FAULT_STOP（急停 / 丢线超时 / 传感器看门狗超时） -> 红灯，锁死速度为 0
  P2     ：DISINFECTING（校核消杀延时模拟）                  -> 红灯，停车延时并加冷却锁
  P3     ：OBS_SLOW / OBS_STOP / OBS_DETOUR（遇障响应）      -> 黄灯，远距减速、近距停车（可选麦轮绕障）
  P4     ：LINE_FOLLOW / CROSS_PASS（循迹）                  -> 绿灯，PID 差速跟线 / 路口直行
  P5 终止：FINISHED（达标 + 识别异色终点牌）                 -> 熄灭/提示音，平稳停车完工
"""

import math
import time
from typing import Dict, List

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import String

from disinfect_car.topics import (
    CMD_ESTOP,
    CMD_ESTOP_CLEAR,
    CMD_MANUAL_OFF,
    CMD_MANUAL_ON,
    CMD_NAV_START,
    CMD_NAV_STOP,
    CMD_RESET,
    CMD_START,
    EVENT_DISINFECT_TARGET,
    EVENT_FINISH_TARGET,
    EVENT_NONE,
    EVENT_OBSTACLE,
    LED_COLOR_MAP,
    STATE_AUTO_NAV,
    STATE_CROSS_PASS,
    STATE_DISINFECTING,
    STATE_FAULT_STOP,
    STATE_FINISHED,
    STATE_IDLE,
    STATE_LINE_FOLLOW,
    STATE_MANUAL,
    STATE_OBS_DETOUR,
    STATE_OBS_SLOW,
    STATE_OBS_STOP,
    TOPIC_CMD_VEL,
    TOPIC_FSM_CMD,
    TOPIC_FSM_STATE,
    TOPIC_FUSION_EVENT,
    TOPIC_GIMBAL_CMD,
    TOPIC_IR_LINE_STATE,
    TOPIC_MANUAL_CMD,
    TOPIC_NAV_VEL,
    TOPIC_SET_BUZZER,
    TOPIC_SET_RGB,
    TOPIC_ULTRASONIC_STATE,
    TOPIC_VISION_LANE,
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
    """中央任务调度状态机与底盘执行控制节点（耦合消杀作业流程）。"""

    def __init__(self) -> None:
        super().__init__('mission_fsm_node')

        self.declare_parameter('cruise_speed', 0.15)
        self.declare_parameter('slow_speed', 0.07)
        self.declare_parameter('cross_speed', 0.14)
        self.declare_parameter('kp', 0.48)
        self.declare_parameter('ki', 0.0)
        self.declare_parameter('kd', 0.08)
        self.declare_parameter('vis_kp_lat', 1.35)
        self.declare_parameter('vis_kp_hdg', 0.42)
        self.declare_parameter('vis_ir_weight', 0.15)
        self.declare_parameter('wz_slew_rate', 1.8)
        self.declare_parameter('max_angular_z', 0.65)
        self.declare_parameter('cross_pass_sec', 0.55)
        self.declare_parameter('lost_recover_sec', 1.5)
        self.declare_parameter('lost_recover_angular_z', 0.45)
        self.declare_parameter('enable_watchdog', True)
        self.declare_parameter('sensor_timeout_sec', 1.0)
        self.declare_parameter('marker_stop_dist_m', 0.45)
        self.declare_parameter('disinfect_duration_sec', 3.0)
        self.declare_parameter('disinfect_cooldown_sec', 3.0)
        self.declare_parameter('disinfect_goal', 3)
        self.declare_parameter('obs_slow_dist_m', 0.55)
        self.declare_parameter('obs_stop_dist_m', 0.30)
        self.declare_parameter('enable_ultrasonic_estop', True)
        self.declare_parameter('enable_marker_disinfect', False)
        self.declare_parameter('enable_obstacle_detour', False)
        self.declare_parameter('obs_detour_wait_sec', 2.5)
        self.declare_parameter('obs_detour_lateral_speed', 0.12)
        self.declare_parameter('obs_detour_duration_sec', 1.8)
        self.declare_parameter('manual_cmd_timeout_sec', 0.6)
        self.declare_parameter('manual_max_linear_x', 0.45)
        self.declare_parameter('manual_max_linear_y', 0.35)
        self.declare_parameter('manual_max_angular_z', 1.8)
        self.declare_parameter('control_rate_hz', 20.0)
        self.declare_parameter('auto_start', False)
        self.declare_parameter('rgb_indices', [0, 1])

        self.cruise_speed = float(self.get_parameter('cruise_speed').value)
        self.slow_speed = float(self.get_parameter('slow_speed').value)
        self.cross_speed = float(self.get_parameter('cross_speed').value)
        self.kp = float(self.get_parameter('kp').value)
        self.ki = float(self.get_parameter('ki').value)
        self.kd = float(self.get_parameter('kd').value)
        self.vis_kp_lat = float(self.get_parameter('vis_kp_lat').value)
        self.vis_kp_hdg = float(self.get_parameter('vis_kp_hdg').value)
        self.vis_ir_weight = max(0.0, min(0.5, float(self.get_parameter('vis_ir_weight').value)))
        self.wz_slew_rate = max(0.3, float(self.get_parameter('wz_slew_rate').value))
        self.max_wz = float(self.get_parameter('max_angular_z').value)
        self.cross_pass_sec = float(self.get_parameter('cross_pass_sec').value)
        self.lost_recover_sec = float(self.get_parameter('lost_recover_sec').value)
        self.lost_recover_wz = float(self.get_parameter('lost_recover_angular_z').value)
        self.enable_watchdog = bool(self.get_parameter('enable_watchdog').value)
        self.sensor_timeout = float(self.get_parameter('sensor_timeout_sec').value)
        self.marker_stop_dist = float(self.get_parameter('marker_stop_dist_m').value)
        self.disinfect_sec = float(self.get_parameter('disinfect_duration_sec').value)
        self.cooldown_sec = float(self.get_parameter('disinfect_cooldown_sec').value)
        self.disinfect_goal = int(self.get_parameter('disinfect_goal').value)
        self.obs_slow_dist = float(self.get_parameter('obs_slow_dist_m').value)
        self.obs_stop_dist = float(self.get_parameter('obs_stop_dist_m').value)
        self.enable_ultrasonic_estop = bool(self.get_parameter('enable_ultrasonic_estop').value)
        self.enable_marker_disinfect = bool(self.get_parameter('enable_marker_disinfect').value)
        self.enable_detour = bool(self.get_parameter('enable_obstacle_detour').value)
        self.detour_wait_sec = float(self.get_parameter('obs_detour_wait_sec').value)
        self.detour_vy = float(self.get_parameter('obs_detour_lateral_speed').value)
        self.detour_dur_sec = float(self.get_parameter('obs_detour_duration_sec').value)
        self.manual_timeout = float(self.get_parameter('manual_cmd_timeout_sec').value)
        self.manual_max_vx = float(self.get_parameter('manual_max_linear_x').value)
        self.manual_max_vy = float(self.get_parameter('manual_max_linear_y').value)
        self.manual_max_wz = float(self.get_parameter('manual_max_angular_z').value)
        self.rgb_indices: List[int] = list(self.get_parameter('rgb_indices').value)

        auto_start = bool(self.get_parameter('auto_start').value)
        self.state = STATE_LINE_FOLLOW if auto_start else STATE_IDLE
        self.led_color = 'GREEN' if auto_start else 'OFF'
        self._last_led_sent = ''
        self.fault_reason = ''

        self.ir_data: Dict = {'bits': '0110', 'err': 0.0, 'is_cross': False, 'is_lost': False}
        self.fusion_data: Dict = {
            'event_type': EVENT_NONE,
            'dist_m': 9.99,
            'verified': False,
            'left_min_dist_m': 9.99,
            'right_min_dist_m': 9.99,
        }
        self.ultra_data: Dict = {}
        self.vision_lane_data: Dict = {}
        self._last_ir_rx = 0.0
        self._last_fusion_rx = 0.0
        self._last_ultra_rx = 0.0
        self._last_vision_lane_rx = 0.0
        self._manual_vel = (0.0, 0.0, 0.0)
        self._last_manual_rx = 0.0
        self._nav_vel = (0.0, 0.0, 0.0)
        self._last_nav_rx = 0.0

        self._last_err = 0.0
        self._err_integral = 0.0
        self._last_dir = 1.0  # 丢线回正记忆方向
        self._prev_cmd_wz = 0.0  # 转向角速度斜率限幅状态（防甩头漂移）

        self.disinfect_done = 0
        self._estop_latched = False
        self._cross_until = 0.0
        self._lost_since = 0.0
        self._disinfect_until = 0.0
        self._cooldown_until = 0.0
        self._obs_stop_since = 0.0
        self._detour_until = 0.0
        self._detour_dir = 1.0  # +1 左移, -1 右移

        self.cmd_vel_pub = self.create_publisher(Twist, TOPIC_CMD_VEL, 10)
        self.state_pub = self.create_publisher(String, TOPIC_FSM_STATE, 10)
        self.gimbal_cmd_pub = self.create_publisher(String, TOPIC_GIMBAL_CMD, 10)
        self.rgb_pub = self.create_publisher(RGBStates, TOPIC_SET_RGB, 10) if HAS_RRC_MSGS else None
        self.buzzer_pub = self.create_publisher(BuzzerState, TOPIC_SET_BUZZER, 10) if HAS_RRC_MSGS else None

        self.create_subscription(String, TOPIC_IR_LINE_STATE, self._on_ir, 10)
        self.create_subscription(String, TOPIC_VISION_LANE, self._on_vision_lane, 10)
        self.create_subscription(String, TOPIC_FUSION_EVENT, self._on_fusion, 10)
        self.create_subscription(String, TOPIC_ULTRASONIC_STATE, self._on_ultrasonic, 10)
        self.create_subscription(String, TOPIC_FSM_CMD, self._on_cmd, 10)
        self.create_subscription(String, TOPIC_MANUAL_CMD, self._on_manual_cmd, 10)
        self.create_subscription(String, TOPIC_NAV_VEL, self._on_nav_vel, 10)

        rate = max(1.0, float(self.get_parameter('control_rate_hz').value))
        self.dt = 1.0 / rate
        self.timer = self.create_timer(self.dt, self._tick)

        mode_hint = '实车 RRC 消息已启用' if HAS_RRC_MSGS else '离线模式（无 ros_robot_controller_msgs）'
        self.get_logger().info(f'mission_fsm_node 已启动 | init={self.state} | {mode_hint}')

    def _on_ir(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self.ir_data = data
            self._last_ir_rx = time.time()

    def _on_fusion(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self.fusion_data = data
            self._last_fusion_rx = time.time()

    def _on_ultrasonic(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self.ultra_data = data
            self._last_ultra_rx = time.time()

    def _on_vision_lane(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self.vision_lane_data = data
            self._last_vision_lane_rx = time.time()

    def _request_gimbal_mode(self, mode: str) -> None:
        msg = String()
        msg.data = dumps_json({'mode': mode, 'ts': round(time.time(), 3)})
        self.gimbal_cmd_pub.publish(msg)

    def _on_cmd(self, msg: String) -> None:
        data = loads_json(msg.data)
        cmd = str(data.get('cmd', '')).upper()
        if cmd == CMD_ESTOP:
            self._estop_latched = True
            self.fault_reason = 'ESTOP'
            self.state = STATE_FAULT_STOP
            self._beep(1800, 0.2, 0.1, 2)
            self.get_logger().warn('收到急停指令 ESTOP，进入 P1 FAULT_STOP')
        elif cmd in (CMD_ESTOP_CLEAR, 'CANCEL_ESTOP'):
            self._estop_latched = False
            self.fault_reason = ''
            self._last_err = 0.0
            self._err_integral = 0.0
            self._prev_cmd_wz = 0.0
            self._lost_since = 0.0
            self._obs_stop_since = 0.0
            self._manual_vel = (0.0, 0.0, 0.0)
            self._nav_vel = (0.0, 0.0, 0.0)
            if self.state == STATE_FAULT_STOP:
                self.state = STATE_IDLE
                self._set_led('OFF')
            self._beep(1100, 0.1, 0.05, 1)
            self.get_logger().info('收到解除急停指令 ESTOP_CLEAR，已解锁并回到安全待机 IDLE（保留任务进度）')
        elif cmd == CMD_START:
            if not self._estop_latched and self.state in (STATE_IDLE, STATE_FINISHED, STATE_MANUAL):
                self.fault_reason = ''
                self._last_err = 0.0
                self._err_integral = 0.0
                self._prev_cmd_wz = 0.0
                self._lost_since = 0.0
                self._obs_stop_since = 0.0
                self._manual_vel = (0.0, 0.0, 0.0)
                # 巡线与抬头严格互斥：启动巡线自动令云台低头至 LINE 模式
                self._request_gimbal_mode('LINE')
                self.state = STATE_LINE_FOLLOW
                self.get_logger().info('收到 START，切换云台至 LINE 并进入 LINE_FOLLOW')
        elif cmd == CMD_MANUAL_ON:
            if not self._estop_latched:
                self.fault_reason = ''
                self._manual_vel = (0.0, 0.0, 0.0)
                self._last_manual_rx = time.time()
                self.state = STATE_MANUAL
                self.get_logger().info('收到 MANUAL_ON，进入上位机手动遥控模式（蓝灯）')
        elif cmd == CMD_MANUAL_OFF:
            if self.state == STATE_MANUAL:
                self._manual_vel = (0.0, 0.0, 0.0)
                self.state = STATE_IDLE
                self.get_logger().info('收到 MANUAL_OFF，退出遥控模式回到 IDLE')
        elif cmd == CMD_NAV_START:
            if not self._estop_latched:
                self.fault_reason = ''
                self._nav_vel = (0.0, 0.0, 0.0)
                self._last_nav_rx = time.time()
                self.state = STATE_AUTO_NAV
                self.get_logger().info('收到 NAV_START，进入 A* 自动导航模式 (AUTO_NAV)')
        elif cmd == CMD_NAV_STOP:
            if self.state == STATE_AUTO_NAV:
                self._nav_vel = (0.0, 0.0, 0.0)
                self.state = STATE_IDLE
                self.get_logger().info('收到 NAV_STOP，结束 A* 导航回到 IDLE')
        elif cmd == CMD_RESET:
            self._estop_latched = False
            self.fault_reason = ''
            self.disinfect_done = 0
            self._last_err = 0.0
            self._err_integral = 0.0
            self._prev_cmd_wz = 0.0
            self._lost_since = 0.0
            self._cross_until = 0.0
            self._disinfect_until = 0.0
            self._cooldown_until = 0.0
            self._obs_stop_since = 0.0
            self._detour_until = 0.0
            self._manual_vel = (0.0, 0.0, 0.0)
            self.state = STATE_IDLE
            self.get_logger().info('收到 RESET，状态与计数已清零，回到 IDLE')

    def _on_manual_cmd(self, msg: String) -> None:
        """接收上位机手动遥控速度，由主控单出口限幅下发。"""
        data = loads_json(msg.data)
        if not data or self._estop_latched:
            return
        active = bool(data.get('active', True))
        if not active:
            self._manual_vel = (0.0, 0.0, 0.0)
            if self.state == STATE_MANUAL:
                self.state = STATE_IDLE
            return

        vx = max(-self.manual_max_vx, min(self.manual_max_vx, float(data.get('linear_x', 0.0))))
        vy = max(-self.manual_max_vy, min(self.manual_max_vy, float(data.get('linear_y', 0.0))))
        wz = max(-self.manual_max_wz, min(self.manual_max_wz, float(data.get('angular_z', 0.0))))
        self._manual_vel = (vx, vy, wz)
        self._last_manual_rx = time.time()
        if self.state != STATE_MANUAL:
            self.fault_reason = ''
            self.state = STATE_MANUAL
            self.get_logger().info('收到上位机遥控指令，自动切换至 MANUAL 模式（蓝灯）')

    def _on_nav_vel(self, msg: String) -> None:
        """接收 A* 自动导航速度，由主控单出口限幅与防撞急停仲裁。"""
        data = loads_json(msg.data)
        if not data or self._estop_latched:
            return
        active = bool(data.get('active', False))
        if not active:
            self._nav_vel = (0.0, 0.0, 0.0)
            return
        vx = max(-self.manual_max_vx, min(self.manual_max_vx, float(data.get('linear_x', 0.0))))
        vy = max(-self.manual_max_vy, min(self.manual_max_vy, float(data.get('linear_y', 0.0))))
        wz = max(-self.manual_max_wz, min(self.manual_max_wz, float(data.get('angular_z', 0.0))))
        self._nav_vel = (vx, vy, wz)
        self._last_nav_rx = time.time()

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

    def _publish_cmd_vel(self, vx: float, wz: float, vy: float = 0.0) -> None:
        twist = Twist()
        twist.linear.x = float(vx)
        twist.linear.y = float(vy)
        twist.angular.z = float(wz)
        self.cmd_vel_pub.publish(twist)

    def _slew_limit_wz(self, target_wz: float) -> float:
        """转向角速度斜率限幅，消除瞬间反向扭矩导致的麦轮甩头与侧滑漂移。"""
        max_step = self.wz_slew_rate * self.dt
        delta = max(-max_step, min(max_step, target_wz - self._prev_cmd_wz))
        self._prev_cmd_wz = max(-self.max_wz, min(self.max_wz, self._prev_cmd_wz + delta))
        return self._prev_cmd_wz

    def _compute_pid_wz(self, err: float) -> float:
        """PID 差速转向计算：err 左负右正 -> wz 正为左转、负为右转。"""
        d_err = err - self._last_err
        self._last_err = err
        self._err_integral = max(-2.0, min(2.0, self._err_integral + err * self.dt))
        if abs(err) > 0.05:
            self._last_dir = -1.0 if err < 0.0 else 1.0
        wz = -(self.kp * err + self.ki * self._err_integral + self.kd * d_err)
        return max(-self.max_wz, min(self.max_wz, wz))

    def _trigger_fault(self, reason: str) -> None:
        self.fault_reason = reason
        self.state = STATE_FAULT_STOP
        self._set_led('RED')
        self._beep(1800, 0.25, 0.1, 2)
        self.get_logger().error(f'触发 P1 FAULT_STOP | reason={reason}')

    def _tick(self) -> None:
        now = time.time()
        ir_fresh = self._last_ir_rx > 0.0 and (now - self._last_ir_rx) <= self.sensor_timeout
        fusion_fresh = self._last_fusion_rx > 0.0 and (now - self._last_fusion_rx) <= self.sensor_timeout
        ultra_fresh = self._last_ultra_rx > 0.0 and (now - self._last_ultra_rx) <= self.sensor_timeout
        ultra_estop = bool(
            self.enable_ultrasonic_estop
            and ultra_fresh
            and self.ultra_data.get('estop_triggered', False)
        )
        ultra_dist = float(self.ultra_data.get('dist_m', 9.99)) if ultra_fresh else 9.99

        err = float(self.ir_data.get('err', 0.0))
        ir_bits = str(self.ir_data.get('bits', '0110'))
        is_cross = bool(self.ir_data.get('is_cross', False))
        is_lost = bool(self.ir_data.get('is_lost', False))

        # 视觉黑线前馈状态（与云台模式严格互斥）
        vis_lane_fresh = self._last_vision_lane_rx > 0.0 and (now - self._last_vision_lane_rx) <= self.sensor_timeout
        vis_gimbal_mode = str(self.vision_lane_data.get('gimbal_mode', 'LINE')) if vis_lane_fresh else 'LINE'
        vis_gimbal_ready = bool(self.vision_lane_data.get('gimbal_ready', True)) if vis_lane_fresh else True
        vis_lane_ok = bool(vis_lane_fresh and vis_gimbal_ready and self.vision_lane_data.get('detected', False))
        vis_err_m = float(self.vision_lane_data.get('lookahead_err_m', 0.0)) if vis_lane_ok else 0.0
        vis_heading_rad = math.radians(float(self.vision_lane_data.get('heading_deg', 0.0))) if vis_lane_ok else 0.0
        vis_curve = str(self.vision_lane_data.get('curve_type', 'NONE')) if vis_lane_ok else 'NONE'

        ev_type = str(self.fusion_data.get('event_type', EVENT_NONE)) if fusion_fresh else EVENT_NONE
        ev_dist = float(self.fusion_data.get('dist_m', 9.99)) if fusion_fresh else 9.99
        ev_verified = bool(self.fusion_data.get('verified', False)) if fusion_fresh else False

        vx, vy, wz = 0.0, 0.0, 0.0

        # ---- P1 最高：急停锁死 / 故障停机 ----
        if self._estop_latched or self.state == STATE_FAULT_STOP:
            self.state = STATE_FAULT_STOP
            self._set_led('RED')
        # ---- 上位机手动遥控模式（超时自动归零停车，防止断连失控） ----
        elif self.state == STATE_MANUAL:
            self._set_led('BLUE')
            if (now - self._last_manual_rx) <= self.manual_timeout:
                vx, vy, wz = self._manual_vel
                if ultra_estop and vx > 0.0:
                    vx = 0.0
            else:
                vx, vy, wz = 0.0, 0.0, 0.0
        # ---- A* 自动导航至目标点模式（保留超声波 10cm 急停防撞保护） ----
        elif self.state == STATE_AUTO_NAV:
            if ultra_estop:
                self._trigger_fault(f'ULTRASONIC_ESTOP({ultra_dist:.2f}m)')
                self._publish_cmd_vel(0.0, 0.0, 0.0)
                self._publish_state(0.0, 0.0, 0.0, err, ir_bits, ev_dist, ev_type, now)
                return
            self._set_led('GREEN')
            if (now - self._last_nav_rx) <= self.manual_timeout:
                vx, vy, wz = self._nav_vel
            else:
                vx, vy, wz = 0.0, 0.0, 0.0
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
        # ---- P3 进阶：麦轮横向绕障执行中 ----
        elif self.state == STATE_OBS_DETOUR:
            self._set_led('YELLOW')
            if now >= self._detour_until:
                self._obs_stop_since = 0.0
                self.state = STATE_LINE_FOLLOW
                self.get_logger().info('麦轮绕障动作结束，切回 LINE_FOLLOW 寻线')
            else:
                vx = self.slow_speed
                vy = self._detour_dir * self.detour_vy
                wz = 0.0
        else:
            # 超声波近距防撞急停保险（默认 < 10cm 立即 P1 急停防撞）
            if ultra_estop:
                self._trigger_fault(f'ULTRASONIC_ESTOP({ultra_dist:.2f}m)')
                self._publish_cmd_vel(0.0, 0.0, 0.0)
                self._publish_state(0.0, 0.0, 0.0, err, ir_bits, ev_dist, ev_type, now)
                return

            # 传感器看门狗：已收到过红外数据后若断流超时，立即 P1 安全停车
            if self.enable_watchdog and self._last_ir_rx > 0.0 and not ir_fresh:
                self._trigger_fault('IR_TIMEOUT')
                self._publish_cmd_vel(0.0, 0.0, 0.0)
                self._publish_state(0.0, 0.0, 0.0, err, ir_bits, ev_dist, ev_type, now)
                return

            # 云台与巡线严格互斥：若云台处于抬头 SCAN 模式或正在转动未稳定，暂停前进巡线
            if vis_lane_fresh and (vis_gimbal_mode != 'LINE' or not vis_gimbal_ready):
                self._set_led('YELLOW')
                self._publish_cmd_vel(0.0, 0.0, 0.0)
                self._publish_state(0.0, 0.0, 0.0, err, ir_bits, ev_dist, ev_type, now)
                return

            # 丢线超时监测（视觉与红外同时丢线才计时，进入 P1 前先短时记忆回正）
            both_lost = is_lost and (not vis_lane_ok)
            if both_lost:
                if self._lost_since <= 0.0:
                    self._lost_since = now
                if (now - self._lost_since) >= self.lost_recover_sec:
                    self._trigger_fault('LINE_LOST_TIMEOUT')
                    self._publish_cmd_vel(0.0, 0.0, 0.0)
                    self._publish_state(0.0, 0.0, 0.0, err, ir_bits, ev_dist, ev_type, now)
                    return
            else:
                self._lost_since = 0.0

            # P2 触发：校核到消杀立牌且不在冷却期（当前默认关闭，待确定目标判定规则后启用）
            if (
                self.enable_marker_disinfect
                and ev_verified
                and ev_type == EVENT_DISINFECT_TARGET
                and ev_dist <= self.marker_stop_dist
                and now >= self._cooldown_until
            ):
                self._obs_stop_since = 0.0
                self.state = STATE_DISINFECTING
                self._disinfect_until = now + self.disinfect_sec
                self._set_led('RED')
                self._beep(1000, 0.2, 0.1, 1)
                self.get_logger().info(f'到达消杀点 dist={ev_dist:.2f}m，停车延时 {self.disinfect_sec}s')

            # P5 触发：消杀点数达标 + 校核到终点立牌（当前默认关闭，待确定目标判定规则后启用）
            elif (
                self.enable_marker_disinfect
                and ev_verified
                and ev_type == EVENT_FINISH_TARGET
                and self.disinfect_done >= self.disinfect_goal
                and ev_dist <= self.marker_stop_dist
            ):
                self._obs_stop_since = 0.0
                self.state = STATE_FINISHED
                self._set_led('OFF')
                self._beep(1500, 0.15, 0.1, 3)
                self.get_logger().info('已达标并抵达终点立牌，任务完工 FINISHED！')

            # P3 触发：普通静态障碍物（近距停车待命 / 可选超时麦轮绕障，远距黄灯减速）
            elif ev_verified and ev_type == EVENT_OBSTACLE and ev_dist <= self.obs_stop_dist:
                self.state = STATE_OBS_STOP
                self._set_led('YELLOW')
                if self._obs_stop_since <= 0.0:
                    self._obs_stop_since = now
                elif self.enable_detour and (now - self._obs_stop_since) >= self.detour_wait_sec:
                    left_d = float(self.fusion_data.get('left_min_dist_m', 9.99))
                    right_d = float(self.fusion_data.get('right_min_dist_m', 9.99))
                    self._detour_dir = 1.0 if left_d >= right_d else -1.0
                    self._detour_until = now + self.detour_dur_sec
                    self.state = STATE_OBS_DETOUR
                    side_str = '左侧' if self._detour_dir > 0 else '右侧'
                    self.get_logger().info(
                        f'障碍持续阻塞，向{side_str}麦轮侧移绕障 (L={left_d:.2f}m, R={right_d:.2f}m)'
                    )
            elif ev_verified and ev_type == EVENT_OBSTACLE and ev_dist <= self.obs_slow_dist:
                self._obs_stop_since = 0.0
                self.state = STATE_OBS_SLOW
                self._set_led('YELLOW')
                vx = self.slow_speed
                if vis_lane_ok:
                    wz_raw = max(
                        -self.max_wz,
                        min(self.max_wz, self.vis_kp_lat * vis_err_m + self.vis_kp_hdg * vis_heading_rad),
                    )
                else:
                    wz_raw = self._compute_pid_wz(err)
                wz = self._slew_limit_wz(wz_raw)

            # P4：正常循迹（视觉前馈为主 85% + 4 路红外轻度对齐 15%） / 路口直行 / 短时丢线回正
            elif is_cross or now < self._cross_until:
                self._obs_stop_since = 0.0
                if is_cross:
                    self._cross_until = now + self.cross_pass_sec
                self.state = STATE_CROSS_PASS
                self._set_led('GREEN')
                vx = self.cross_speed
                wz = self._slew_limit_wz(0.0)
            elif both_lost:
                self._obs_stop_since = 0.0
                self.state = STATE_LINE_FOLLOW
                self._set_led('YELLOW')
                vx = 0.0
                wz = self._slew_limit_wz(-self._last_dir * self.lost_recover_wz)
            else:
                self._obs_stop_since = 0.0
                self.state = STATE_LINE_FOLLOW
                self._set_led('GREEN')
                if vis_lane_ok:
                    # 柔和视觉 Pure Pursuit + 航向角前馈（匹配实车 ~2x 实际转向增益，防甩头漂移）
                    wz_vis = max(
                        -self.max_wz,
                        min(self.max_wz, self.vis_kp_lat * vis_err_m + self.vis_kp_hdg * vis_heading_rad),
                    )
                    if abs(vis_err_m) > 0.025:
                        self._last_dir = -1.0 if vis_err_m > 0.0 else 1.0
                    if not is_lost and self.vis_ir_weight > 0.0:
                        wz_ir = self._compute_pid_wz(err)
                        wz_raw = (1.0 - self.vis_ir_weight) * wz_vis + self.vis_ir_weight * wz_ir
                    else:
                        wz_raw = wz_vis
                    wz = self._slew_limit_wz(wz_raw)
                    if vis_curve in ('LEFT_90', 'RIGHT_90'):
                        base_vx = self.slow_speed
                    elif vis_curve in ('LEFT_CURVE', 'RIGHT_CURVE'):
                        base_vx = max(self.slow_speed, self.cruise_speed * 0.72)
                    else:
                        base_vx = self.cruise_speed
                    # 转向越急线速度越柔和，避免弯道麦轮侧滑甩尾
                    turn_ratio = abs(wz) / max(0.1, self.max_wz)
                    vx = max(self.slow_speed, base_vx * (1.0 - 0.55 * turn_ratio))
                else:
                    # 视觉暂不可用时平滑退化为 4 路红外 PID 兜底
                    wz = self._slew_limit_wz(self._compute_pid_wz(err))
                    turn_ratio = abs(wz) / max(0.1, self.max_wz)
                    vx = max(self.slow_speed, self.cruise_speed * (1.0 - 0.50 * turn_ratio))

        if self.state not in (STATE_LINE_FOLLOW, STATE_OBS_SLOW, STATE_CROSS_PASS):
            self._prev_cmd_wz = 0.0
        self._publish_cmd_vel(vx, wz, vy)
        self._publish_state(vx, vy, wz, err, ir_bits, ev_dist, ev_type, now)

    def _publish_state(
        self,
        vx: float,
        vy: float,
        wz: float,
        err: float,
        ir_bits: str,
        dist_m: float,
        ev_type: str,
        ts: float,
    ) -> None:
        disinfect_remain = (
            max(0.0, self._disinfect_until - ts) if self.state == STATE_DISINFECTING else 0.0
        )
        cooldown_remain = max(0.0, self._cooldown_until - ts)
        msg = String()
        msg.data = dumps_json({
            'state': self.state,
            'led': self.led_color,
            'linear_x': round(vx, 3),
            'linear_y': round(vy, 3),
            'angular_z': round(wz, 3),
            'err': round(err, 3),
            'ir_bits': ir_bits,
            'obstacle_dist_m': round(dist_m, 3),
            'disinfect_done': self.disinfect_done,
            'disinfect_goal': self.disinfect_goal,
            'disinfect_remain_sec': round(disinfect_remain, 2),
            'cooldown_remain_sec': round(cooldown_remain, 2),
            'fault_reason': self.fault_reason,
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
        node._publish_cmd_vel(0.0, 0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
