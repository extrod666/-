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
    CMD_DISINFECT_ONCE,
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

        self.declare_parameter('use_vision_lane_in_follow', False)
        self.declare_parameter('cruise_speed', 0.18)
        self.declare_parameter('center_transition_speed', 0.10)
        self.declare_parameter('mild_turn_speed', 0.11)
        self.declare_parameter('medium_turn_speed', 0.090)
        self.declare_parameter('sharp_turn_speed', 0.072)
        self.declare_parameter('slow_speed', 0.09)
        self.declare_parameter('cross_speed', 0.15)
        self.declare_parameter('center_stable_sec', 0.25)
        self.declare_parameter('center_stable_frames', 2)
        self.declare_parameter('kp', 0.34)
        self.declare_parameter('ki', 0.0)
        self.declare_parameter('kd', 0.06)
        self.declare_parameter('kd_return', 0.20)
        self.declare_parameter('return_brake_sec', 0.14)
        self.declare_parameter('follow_max_angular_z', 0.26)
        self.declare_parameter('vis_kp_lat', 1.35)
        self.declare_parameter('vis_kp_hdg', 0.42)
        self.declare_parameter('vis_ir_weight', 0.15)
        self.declare_parameter('wz_slew_rate', 2.6)
        self.declare_parameter('wz_release_rate', 10.0)
        self.declare_parameter('max_angular_z', 0.80)
        self.declare_parameter('cross_pass_sec', 0.35)
        self.declare_parameter('center_gap_bridge_sec', 0.25)
        self.declare_parameter('edge_memory_sec', 0.55)
        self.declare_parameter('lost_recover_sec', 5.5)
        self.declare_parameter('lost_brake_sec', 0.12)
        self.declare_parameter('lost_pulse_sec', 0.30)
        self.declare_parameter('lost_pause_sec', 0.22)
        self.declare_parameter('lost_recover_angular_z', 0.72)
        self.declare_parameter('lost_primary_cycles', 5)
        self.declare_parameter('lost_pullback_every_cycles', 3)
        self.declare_parameter('lost_pullback_sec', 0.28)
        self.declare_parameter('lost_pullback_vx', -0.065)
        self.declare_parameter('lost_pullback_wz', 0.35)
        self.declare_parameter('relock_brake_min_sec', 0.18)
        self.declare_parameter('relock_brake_max_sec', 0.32)
        self.declare_parameter('relock_soft_landing_sec', 0.25)
        self.declare_parameter('relock_soft_speed', 0.072)
        self.declare_parameter('enable_watchdog', True)
        self.declare_parameter('sensor_timeout_sec', 1.0)
        self.declare_parameter('marker_stop_dist_m', 0.42)
        self.declare_parameter('marker_approach_dist_m', 0.54)
        self.declare_parameter('marker_approach_speed', 0.10)
        self.declare_parameter('disinfect_duration_sec', 3.0)
        self.declare_parameter('disinfect_cooldown_sec', 5.5)
        self.declare_parameter('disinfect_goal', 2)
        self.declare_parameter('obs_slow_dist_m', 0.55)
        self.declare_parameter('obs_stop_dist_m', 0.30)
        self.declare_parameter('enable_ultrasonic_estop', True)
        self.declare_parameter('enable_marker_disinfect', True)
        self.declare_parameter('enable_obstacle_detour', True)
        self.declare_parameter('obs_detour_wait_sec', 1.0)
        self.declare_parameter('obs_detour_min_side_m', 0.35)
        self.declare_parameter('obs_detour_lateral_speed', 0.14)
        self.declare_parameter('obs_detour_return_lateral_speed', 0.11)
        self.declare_parameter('obs_detour_pass_speed', 0.12)
        self.declare_parameter('obs_detour_clear_dist_m', 0.46)
        self.declare_parameter('obs_detour_extra_shift_sec', 0.22)
        self.declare_parameter('obs_detour_max_shift_sec', 1.4)
        self.declare_parameter('obs_detour_min_pass_sec', 1.3)
        self.declare_parameter('obs_detour_max_pass_sec', 3.0)
        self.declare_parameter('obs_detour_flank_clear_dist_m', 0.45)
        self.declare_parameter('obs_detour_max_return_sec', 2.2)
        self.declare_parameter('obs_detour_extend_shift_sec', 2.2)
        self.declare_parameter('obs_detour_search_sec', 2.0)
        self.declare_parameter('obs_detour_settle_sec', 0.25)
        self.declare_parameter('obs_detour_duration_sec', 1.6)
        self.declare_parameter('manual_cmd_timeout_sec', 0.6)
        self.declare_parameter('manual_max_linear_x', 0.45)
        self.declare_parameter('manual_max_linear_y', 0.35)
        self.declare_parameter('manual_max_angular_z', 1.8)
        self.declare_parameter('control_rate_hz', 20.0)
        self.declare_parameter('auto_start', False)
        self.declare_parameter('rgb_indices', [0, 1])

        self.use_vision_lane = bool(self.get_parameter('use_vision_lane_in_follow').value)
        self.cruise_speed = float(self.get_parameter('cruise_speed').value)
        self.center_transition_speed = float(self.get_parameter('center_transition_speed').value)
        self.mild_turn_speed = float(self.get_parameter('mild_turn_speed').value)
        self.medium_turn_speed = float(self.get_parameter('medium_turn_speed').value)
        self.sharp_turn_speed = float(self.get_parameter('sharp_turn_speed').value)
        self.slow_speed = float(self.get_parameter('slow_speed').value)
        self.cross_speed = float(self.get_parameter('cross_speed').value)
        self.center_stable_sec = max(0.0, float(self.get_parameter('center_stable_sec').value))
        self.center_stable_frames = max(1, int(self.get_parameter('center_stable_frames').value))
        self.kp = float(self.get_parameter('kp').value)
        self.ki = float(self.get_parameter('ki').value)
        self.kd = float(self.get_parameter('kd').value)
        self.kd_return = max(self.kd, float(self.get_parameter('kd_return').value))
        self.return_brake_sec = max(0.05, float(self.get_parameter('return_brake_sec').value))
        self.follow_max_wz = max(0.10, float(self.get_parameter('follow_max_angular_z').value))
        self.vis_kp_lat = float(self.get_parameter('vis_kp_lat').value)
        self.vis_kp_hdg = float(self.get_parameter('vis_kp_hdg').value)
        self.vis_ir_weight = max(0.0, min(0.5, float(self.get_parameter('vis_ir_weight').value)))
        self.wz_slew_rate = max(0.3, float(self.get_parameter('wz_slew_rate').value))
        self.wz_release_rate = max(self.wz_slew_rate, float(self.get_parameter('wz_release_rate').value))
        self.max_wz = float(self.get_parameter('max_angular_z').value)
        self.cross_pass_sec = float(self.get_parameter('cross_pass_sec').value)
        self.center_gap_bridge_sec = max(0.0, float(self.get_parameter('center_gap_bridge_sec').value))
        self.edge_memory_sec = max(0.0, float(self.get_parameter('edge_memory_sec').value))
        self.lost_recover_sec = float(self.get_parameter('lost_recover_sec').value)
        self.lost_brake_sec = max(0.05, float(self.get_parameter('lost_brake_sec').value))
        self.lost_pulse_sec = max(0.10, float(self.get_parameter('lost_pulse_sec').value))
        self.lost_pause_sec = max(0.10, float(self.get_parameter('lost_pause_sec').value))
        self.lost_recover_wz = min(self.max_wz, abs(float(self.get_parameter('lost_recover_angular_z').value)))
        self.lost_primary_cycles = max(1, int(self.get_parameter('lost_primary_cycles').value))
        self.lost_pullback_every = max(0, int(self.get_parameter('lost_pullback_every_cycles').value))
        self.lost_pullback_sec = max(0.10, float(self.get_parameter('lost_pullback_sec').value))
        self.lost_pullback_vx = -abs(float(self.get_parameter('lost_pullback_vx').value))
        self.lost_pullback_wz = min(self.max_wz, abs(float(self.get_parameter('lost_pullback_wz').value)))
        self.relock_brake_min_sec = max(0.05, float(self.get_parameter('relock_brake_min_sec').value))
        self.relock_brake_max_sec = max(self.relock_brake_min_sec, float(self.get_parameter('relock_brake_max_sec').value))
        self.relock_soft_landing_sec = max(0.0, float(self.get_parameter('relock_soft_landing_sec').value))
        self.relock_soft_speed = max(self.sharp_turn_speed, float(self.get_parameter('relock_soft_speed').value))
        self.enable_watchdog = bool(self.get_parameter('enable_watchdog').value)
        self.sensor_timeout = float(self.get_parameter('sensor_timeout_sec').value)
        self.marker_stop_dist = float(self.get_parameter('marker_stop_dist_m').value)
        self.marker_approach_dist = float(self.get_parameter('marker_approach_dist_m').value)
        self.marker_approach_speed = float(self.get_parameter('marker_approach_speed').value)
        self.disinfect_sec = float(self.get_parameter('disinfect_duration_sec').value)
        self.cooldown_sec = float(self.get_parameter('disinfect_cooldown_sec').value)
        self.disinfect_goal = int(self.get_parameter('disinfect_goal').value)
        self.obs_slow_dist = float(self.get_parameter('obs_slow_dist_m').value)
        self.obs_stop_dist = float(self.get_parameter('obs_stop_dist_m').value)
        self.enable_ultrasonic_estop = bool(self.get_parameter('enable_ultrasonic_estop').value)
        self.enable_marker_disinfect = bool(self.get_parameter('enable_marker_disinfect').value)
        self.enable_detour = bool(self.get_parameter('enable_obstacle_detour').value)
        self.detour_wait_sec = float(self.get_parameter('obs_detour_wait_sec').value)
        self.detour_min_side = float(self.get_parameter('obs_detour_min_side_m').value)
        self.detour_vy = abs(float(self.get_parameter('obs_detour_lateral_speed').value))
        self.detour_return_vy = max(0.06, abs(float(self.get_parameter('obs_detour_return_lateral_speed').value)))
        self.detour_pass_vx = abs(float(self.get_parameter('obs_detour_pass_speed').value))
        self.detour_clear_dist = float(self.get_parameter('obs_detour_clear_dist_m').value)
        self.detour_extra_shift_sec = max(0.0, float(self.get_parameter('obs_detour_extra_shift_sec').value))
        self.detour_max_shift_sec = max(0.5, float(self.get_parameter('obs_detour_max_shift_sec').value))
        self.detour_min_pass_sec = max(0.5, float(self.get_parameter('obs_detour_min_pass_sec').value))
        self.detour_max_pass_sec = max(self.detour_min_pass_sec, float(self.get_parameter('obs_detour_max_pass_sec').value))
        self.detour_flank_clear_dist = float(self.get_parameter('obs_detour_flank_clear_dist_m').value)
        self.detour_max_return_sec = max(0.8, float(self.get_parameter('obs_detour_max_return_sec').value))
        self.detour_extend_shift_sec = max(0.5, float(self.get_parameter('obs_detour_extend_shift_sec').value))
        self.detour_search_sec = max(0.5, float(self.get_parameter('obs_detour_search_sec').value))
        self.detour_settle_sec = max(0.10, float(self.get_parameter('obs_detour_settle_sec').value))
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
        self._cached_d_err = 0.0
        self._d_err_is_return = False
        self._d_err_ts = 0.0
        self._last_ir_seq = -1
        self._last_exit_seq = -1
        self._err_integral = 0.0
        self._last_dir = 1.0  # 最近有效偏出方向（-1: 线偏左, +1: 线偏右）
        self._prev_valid_side = 0.0  # 上一有效帧线位置（+左 / -右，与 wz 同号）
        self._ir_exit_score = 0.0  # 平滑后的黑线偏向与消失趋势得分（+左 / -右）
        self._ir_exit_dir = 0  # +1=左转找线, -1=右转找线, 0=居中未知
        self._edge_dir = 0  # 当前是否压外侧/直角位型（+1=左外侧, -1=右外侧, 0=非外侧）
        self._edge_streak = 0
        self._last_edge_dir = 0
        self._last_edge_ts = 0.0
        self._center_stable_since = 0.0
        self._center_stable_frames_seen = 0
        self._last_center_seq = -1
        self._pre_center_dir = 0  # 刚进入单帧 0110 前的黑线侧向（+1 左 / -1 右），用于识别穿中线过冲丢线
        self._recover_dir = -1.0  # 丢线锁存主回寻角速度方向（+1: 左转, -1: 右转）
        self._recover_phase = 0  # 0=未进入/中缝桥接, 1=主方向步进回寻, 2=反方向兜底回寻
        self._recover_step = 'BRAKE'  # BRAKE / PULSE / PAUSE / PULLBACK
        self._recover_step_since = 0.0
        self._recover_cycles = 0
        self._recover_did_pullback_at = 0
        self._relock_active = False
        self._relock_since = 0.0
        self._relock_entry_seq = -1
        self._relock_soft_until = 0.0
        self._lost_is_center_gap = False
        self._lost_entry_err = 0.0
        self._prev_cmd_wz = 0.0
        self._detour_stage = ''
        self._detour_stage_since = 0.0
        self._detour_clear_ts = 0.0
        self._detour_shifted_sec = 0.0
        self._detour_flank_clear_since = 0.0
        self._detour_blocked_since = 0.0  # 转向角速度斜率限幅状态（防甩头漂移）

        self.disinfect_done = 0
        self._estop_latched = False
        self._cross_until = 0.0
        self._lost_since = 0.0
        self._disinfect_until = 0.0
        self._cooldown_until = 0.0
        self._obs_stop_since = 0.0
        self._detour_until = 0.0
        self._detour_dir = 1.0  # +1 左移, -1 右移
        self._detour_stage = ''  # SHIFT_OUT / PASS_OBS / SHIFT_BACK / SHIFT_EXTEND / SEARCH_ARC / SETTLE
        self._detour_stage_since = 0.0
        self._detour_clear_ts = 0.0
        self._detour_shifted_sec = 0.0
        self._detour_flank_clear_since = 0.0
        self._detour_blocked_since = 0.0
        self._detour_last_vy = 0.0
        self._detour_settle_pullback_since = 0.0
        self._detour_found_bits = '0110'
        self._detour_found_err = 0.0
        self._active_target_color = ''
        self._disinfect_return_state = STATE_LINE_FOLLOW
        self._disinfect_count_inc = True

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
        track_src = '视觉+红外融合' if self.use_vision_lane else '纯4路红外(合规模式)'
        self.get_logger().info(f'mission_fsm_node 已启动 | init={self.state} | 循迹源={track_src} | {mode_hint}')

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

    def _reset_follow_state(self) -> None:
        """统一复位纯红外循迹、出边记忆、丢线步进回寻与重锁状态。"""
        self._last_err = 0.0
        self._cached_d_err = 0.0
        self._d_err_is_return = False
        self._d_err_ts = 0.0
        self._last_ir_seq = -1
        self._last_exit_seq = -1
        self._err_integral = 0.0
        self._prev_valid_side = 0.0
        self._ir_exit_score = 0.0
        self._ir_exit_dir = 0
        self._edge_dir = 0
        self._edge_streak = 0
        self._last_edge_dir = 0
        self._last_edge_ts = 0.0
        self._center_stable_since = 0.0
        self._center_stable_frames_seen = 0
        self._last_center_seq = -1
        self._pre_center_dir = 0
        self._recover_phase = 0
        self._recover_step = 'BRAKE'
        self._recover_step_since = 0.0
        self._recover_cycles = 0
        self._recover_did_pullback_at = 0
        self._relock_active = False
        self._relock_since = 0.0
        self._relock_entry_seq = -1
        self._relock_soft_until = 0.0
        self._lost_since = 0.0
        self._lost_is_center_gap = False
        self._lost_entry_err = 0.0
        self._prev_cmd_wz = 0.0
        self._detour_stage = ''
        self._detour_stage_since = 0.0
        self._detour_clear_ts = 0.0
        self._detour_shifted_sec = 0.0
        self._detour_flank_clear_since = 0.0
        self._detour_blocked_since = 0.0
        self._detour_last_vy = 0.0
        self._detour_settle_pullback_since = 0.0
        self._detour_found_bits = '0110'
        self._detour_found_err = 0.0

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
            self._reset_follow_state()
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
                self._reset_follow_state()
                self._obs_stop_since = 0.0
                self._manual_vel = (0.0, 0.0, 0.0)
                if self.use_vision_lane or self.enable_marker_disinfect:
                    # 启用视觉巡线或地面小球消杀识别时，启动即自动将云台切至低头 LINE（pitch=1800）覆盖地面 12~95cm
                    self._request_gimbal_mode('LINE')
                self.state = STATE_LINE_FOLLOW
                self.get_logger().info(
                    f'收到 START，进入 LINE_FOLLOW（{"视觉+红外" if self.use_vision_lane else "纯4路红外"}）'
                )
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
                self._reset_follow_state()
                self._obs_stop_since = 0.0
                self._manual_vel = (0.0, 0.0, 0.0)
                self._nav_vel = (0.0, 0.0, 0.0)
                self._last_nav_rx = time.time()
                self.state = STATE_AUTO_NAV
                self.get_logger().info('收到 NAV_START，进入 A* 自动导航模式 (AUTO_NAV)')
        elif cmd == CMD_NAV_STOP:
            if self.state == STATE_AUTO_NAV:
                self._nav_vel = (0.0, 0.0, 0.0)
                self.state = STATE_IDLE
                self.get_logger().info('收到 NAV_STOP，结束 A* 导航回到 IDLE')
        elif cmd == CMD_DISINFECT_ONCE:
            if not self._estop_latched:
                self.fault_reason = ''
                self._reset_follow_state()
                self._obs_stop_since = 0.0
                self._manual_vel = (0.0, 0.0, 0.0)
                self._nav_vel = (0.0, 0.0, 0.0)
                self._active_target_color = str(data.get('color', data.get('label', 'ZONE')))
                self._disinfect_return_state = STATE_IDLE
                self._disinfect_count_inc = False
                self._disinfect_until = time.time() + self.disinfect_sec
                self.state = STATE_DISINFECTING
                self._set_led('RED')
                self._beep(1000, 0.2, 0.1, 1)
                self.get_logger().info(
                    f'收到直通定点消杀指令 DISINFECT_ONCE ({self._active_target_color})，红灯模拟消杀 {self.disinfect_sec}s 后回 IDLE'
                )
        elif cmd == CMD_RESET:
            self._estop_latched = False
            self.fault_reason = ''
            self.disinfect_done = 0
            self._reset_follow_state()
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

    def _slew_limit_wz(
        self,
        target_wz: float,
        bypass: bool = False,
        max_limit: float = 0.0,
        apply_edge_guard: bool = False,
    ) -> float:
        """不对称转向斜率限幅 + 出边防反打保护（参考 final_task.py send() 逻辑）：
        - 丢线回寻/重锁刹车（bypass=True）直接下发目标角速度，无滞后；
        - 正常跟线增大转向时柔和爬坡，回正/跨中线换向时立即撤掉旧方向防惯性甩飞；
        - 确认压外侧边时绝不允许保留上一帧反方向角速度。
        """
        lim = max_limit if max_limit > 0.0 else self.max_wz
        target_wz = max(-lim, min(lim, float(target_wz)))
        if bypass:
            self._prev_cmd_wz = target_wz
            return self._prev_cmd_wz

        prev = self._prev_cmd_wz
        # 1. 回中（target=0）或跨中线换向（异号）：先立刻清零旧方向，不再拖延 150~250ms
        if abs(target_wz) < 1e-4:
            self._prev_cmd_wz = 0.0
            return 0.0
        if prev * target_wz < 0.0:
            prev = 0.0

        # 2. 不对称斜率：收舵快释，加弯柔和
        rate = self.wz_release_rate if abs(target_wz) < abs(prev) else self.wz_slew_rate
        max_step = rate * self.dt
        delta = max(-max_step, min(max_step, target_wz - prev))
        wz = max(-lim, min(lim, prev + delta))

        # 3. 出边防反打（参考 final_task.py: self.edge_dir * cmd.steer < 0 -> 归零）
        if apply_edge_guard and self._edge_dir != 0 and (self._edge_dir * wz) < 0.0:
            wz = 0.0

        self._prev_cmd_wz = wz
        return self._prev_cmd_wz

    def _update_ir_exit_dir(self, ir_bits: str, err: float, raw_seq: int, now: float) -> None:
        """参考 final_task.py _update_vision_exit_dir：用 4 路红外位型维护平滑消失方向与出边记忆。

        符号约定：+1 = 黑线在左（需左转 wz > 0），-1 = 黑线在右（需右转 wz < 0）。
        """
        if ir_bits in ('0000', '1111'):
            return
        if raw_seq >= 0 and raw_seq == self._last_exit_seq:
            return
        if raw_seq >= 0:
            self._last_exit_seq = raw_seq

        side = -float(err)  # err 左负右正 -> side 左正右负（与 wz 同号）
        d_side = max(-0.8, min(0.8, side - self._prev_valid_side))
        self._prev_valid_side = side

        if ir_bits in ('1000', '1100', '1110'):
            edge = 1
        elif ir_bits in ('0001', '0011', '0111'):
            edge = -1
        else:
            edge = 0

        if edge == 0 or edge != self._edge_dir:
            self._edge_streak = 0
        if edge != 0:
            self._edge_streak += 1
            self._last_edge_dir = edge
            self._last_edge_ts = now
        self._edge_dir = edge

        raw_score = max(-1.5, min(1.5, side + 0.35 * d_side))
        self._ir_exit_score = 0.35 * self._ir_exit_score + 0.65 * raw_score
        if edge != 0:
            self._ir_exit_dir = edge
        elif abs(raw_score) >= 0.25:
            self._ir_exit_dir = 1 if raw_score > 0.0 else -1
        elif abs(self._ir_exit_score) >= 0.20:
            self._ir_exit_dir = 1 if self._ir_exit_score > 0.0 else -1
        elif ir_bits == '0110':
            self._ir_exit_score *= 0.5

    def _infer_ir_recover_dir(self, last_valid_err: float) -> float:
        """参考 final_task.py _infer_dir：按优先级锁存丢线回寻方向（+1 左转 / -1 右转）。"""
        if self._ir_exit_dir != 0:
            return float(self._ir_exit_dir)
        if self._last_edge_dir != 0:
            return float(self._last_edge_dir)
        if abs(last_valid_err) >= 0.20:
            return 1.0 if last_valid_err < 0.0 else -1.0
        return -self._last_dir

    def _update_center_stability(self, err: float, raw_seq: int, now: float) -> None:
        """追踪连续 L1/R1 双亮（0110）新硬件帧数，杜绝单帧斜穿中线误提速或误判中缝桥接。"""
        if abs(err) <= 0.10:
            if self._center_stable_since <= 0.0:
                self._center_stable_since = now
                self._center_stable_frames_seen = 1
                self._last_center_seq = raw_seq
            elif raw_seq < 0 or raw_seq != self._last_center_seq:
                self._center_stable_frames_seen += 1
                if raw_seq >= 0:
                    self._last_center_seq = raw_seq
            if self._center_stable_frames_seen >= self.center_stable_frames:
                self._pre_center_dir = 0
        else:
            self._center_stable_since = 0.0
            self._center_stable_frames_seen = 0
            self._last_center_seq = -1
            self._pre_center_dir = 1 if err < 0.0 else -1

    def _compute_pid_wz(
        self,
        err: float,
        raw_seq: int = -1,
        now: float = 0.0,
        max_limit: float = 0.0,
    ) -> float:
        """纯 4 路红外不对称阻尼 PID 差速转向：
        - 仅在新硬件样本到达时更新微分项，消除 20Hz 阶跃毛刺；
        - 向外偏离（|err| 变大）用小 kd 辅助快起手拉回 0110；
        - 向中线收敛（|err| 变小且同侧，含回到 0110）用强 kd_return 并在 return_brake_sec 内限时输出回正阻尼，
          刹住 4Hz 周期与电机惯性，防止斜穿 0110 左右画龙。

        err 左负右正 -> wz 正为左转、负为右转。
        """
        if now <= 0.0:
            now = time.time()
        if raw_seq < 0 or raw_seq != self._last_ir_seq:
            prev_err = self._last_err
            self._cached_d_err = err - prev_err
            self._d_err_is_return = (abs(err) < abs(prev_err) - 1e-6) and ((err * prev_err) >= 0.0)
            self._d_err_ts = now
            self._last_err = err
            if raw_seq >= 0:
                self._last_ir_seq = raw_seq
        self._err_integral = max(-1.5, min(1.5, self._err_integral + err * self.dt))
        if abs(err) >= 0.25:
            self._last_dir = -1.0 if err < 0.0 else 1.0

        if self._d_err_is_return:
            d_term = self.kd_return * self._cached_d_err if (now - self._d_err_ts) <= self.return_brake_sec else 0.0
        else:
            d_term = self.kd * self._cached_d_err

        wz = -(self.kp * err + self.ki * self._err_integral + d_term)
        lim = max_limit if max_limit > 0.0 else self.follow_max_wz
        return max(-lim, min(lim, wz))

    def _compute_ir_piecewise_vx(self, err: float, now: float) -> float:
        """按 4 路红外偏差分段调速：必须连续确认多帧 0110 才提满巡航速，小偏/中偏/急弯分档稳速。"""
        aerr = abs(err)
        if aerr <= 0.10:
            is_center_confirmed = (
                self._center_stable_since > 0.0
                and self._center_stable_frames_seen >= self.center_stable_frames
                and (now - self._center_stable_since) >= self.center_stable_sec
            )
            if is_center_confirmed:
                vx = self.cruise_speed
            else:
                # 刚回到 0110 的第 1 帧保持低过渡速，专心把车身回正锁住再提速
                vx = min(self.cruise_speed, self.center_transition_speed)
        else:
            if aerr <= 0.50:
                vx = min(self.cruise_speed, self.mild_turn_speed)
            elif aerr <= 0.80:
                vx = min(self.mild_turn_speed, self.medium_turn_speed)
            else:
                vx = self.sharp_turn_speed

        if now < self._relock_soft_until:
            vx = min(vx, self.relock_soft_speed)
        return vx

    def _compute_lost_recovery_cmd(self, now: float) -> tuple:
        """参考 final_task.py 揉库丢线状态机改造的麦轮 4Hz 纯红外步进回寻函数：
        - Phase 0（中缝短桥接）：仅在平稳直行且近期未压出边时短时低速前探（对标 MAP_NAV 极短盲推）；
        - Phase 1（主方向步进回寻）：BRAKE 卸惯性 -> 破静摩擦 PULSE 转动 -> PAUSE 停轮等 4Hz 红外帧，
          并按周期穿插 MICRO_PULLBACK 微退回拉（吸收 K-turn KT_REV 精髓，专治冲过 90° 直角弯顶点）；
        - Phase 2（反方向步进兜底）：主方向扫满 lost_primary_cycles（>95°）仍未找回时，反方向同节奏兜底。
        """
        lost_elapsed = max(0.0, now - self._lost_since)

        # Phase 0：中缝极短桥接（严禁在出边/急弯状态下触发）
        if self._recover_phase == 0:
            if self._lost_is_center_gap and lost_elapsed < self.center_gap_bridge_sec:
                vx_b = min(self.slow_speed, max(self.sharp_turn_speed, 0.07))
                return vx_b, 0.0, False
            self._recover_phase = 1
            self._recover_step = 'BRAKE'
            self._recover_step_since = now
            self._recover_cycles = 0
            self._recover_did_pullback_at = 0

        # Phase 1 / Phase 2：步进状态机推进（始终 bypass 慢斜率，保证瞬时破静摩擦与瞬时刹停）
        step_elapsed = max(0.0, now - self._recover_step_since)
        if self._recover_step == 'BRAKE':
            if step_elapsed >= self.lost_brake_sec:
                self._recover_step = 'PULSE'
                self._recover_step_since = now
        elif self._recover_step == 'PULSE':
            if step_elapsed >= self.lost_pulse_sec:
                self._recover_cycles += 1
                self._recover_step = 'PAUSE'
                self._recover_step_since = now
        elif self._recover_step == 'PULLBACK':
            if step_elapsed >= self.lost_pullback_sec:
                self._recover_step = 'PAUSE'
                self._recover_step_since = now
        elif self._recover_step == 'PAUSE':
            if step_elapsed >= self.lost_pause_sec:
                if self._recover_phase == 1 and self._recover_cycles >= self.lost_primary_cycles:
                    # 主方向已扫满 >95° 仍未找回，切换 Phase 2 反方向兜底
                    self._recover_phase = 2
                    self._recover_cycles = 0
                    self._recover_did_pullback_at = 0
                    self._recover_step = 'PULSE'
                    self._recover_step_since = now
                elif (
                    self._recover_phase == 1
                    and self.lost_pullback_every > 0
                    and self._recover_cycles > 0
                    and (self._recover_cycles % self.lost_pullback_every == 0)
                    and self._recover_did_pullback_at != self._recover_cycles
                ):
                    # 每扫若干步穿插一次微退回拉，把车头红外探头拉回直角弯黑线上方
                    self._recover_did_pullback_at = self._recover_cycles
                    self._recover_step = 'PULLBACK'
                    self._recover_step_since = now
                else:
                    self._recover_step = 'PULSE'
                    self._recover_step_since = now

        search_dir = self._recover_dir if self._recover_phase == 1 else -self._recover_dir
        if self._recover_step in ('BRAKE', 'PAUSE'):
            return 0.0, 0.0, True
        if self._recover_step == 'PULLBACK':
            return self.lost_pullback_vx, search_dir * self.lost_pullback_wz, True
        return 0.0, search_dir * self.lost_recover_wz, True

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
        ir_raw_seq = int(self.ir_data.get('raw_seq', -1))
        ir_last_valid_err = float(self.ir_data.get('last_valid_err', self._last_err))
        is_cross = bool(self.ir_data.get('is_cross', False))
        is_lost = bool(self.ir_data.get('is_lost', False))

        # 视觉黑线前馈状态（仅当 use_vision_lane_in_follow=True 时参与巡线，默认彻底关闭）
        vis_lane_fresh = self._last_vision_lane_rx > 0.0 and (now - self._last_vision_lane_rx) <= self.sensor_timeout
        vis_gimbal_mode = str(self.vision_lane_data.get('gimbal_mode', 'LINE')) if vis_lane_fresh else 'LINE'
        vis_gimbal_ready = bool(self.vision_lane_data.get('gimbal_ready', True)) if vis_lane_fresh else True
        vis_lane_ok = bool(
            self.use_vision_lane
            and vis_lane_fresh
            and vis_gimbal_ready
            and self.vision_lane_data.get('detected', False)
        )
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
                if self._disinfect_count_inc:
                    self.disinfect_done += 1
                    self._cooldown_until = now + self.cooldown_sec
                next_st = self._disinfect_return_state
                self._disinfect_return_state = STATE_LINE_FOLLOW
                self._disinfect_count_inc = True
                self.state = next_st
                self._set_led('GREEN' if next_st == STATE_LINE_FOLLOW else 'OFF')
                self._beep(1200, 0.12, 0.08, 1)
                if next_st == STATE_LINE_FOLLOW:
                    self.get_logger().info(
                        f'消杀完成 ({self.disinfect_done}/{self.disinfect_goal})，启动冷却锁 {self.cooldown_sec}s'
                    )
                else:
                    self.get_logger().info('直通消杀区模拟消杀完成，已安全停车返回 IDLE')
        # ---- P3 进阶：麦轮 4 阶段闭环绕障回线（SHIFT_OUT -> PASS_OBS -> SHIFT_BACK -> SETTLE，全程黄灯） ----
        elif self.state == STATE_OBS_DETOUR:
            if ultra_estop:
                self._trigger_fault(f'ULTRASONIC_ESTOP({ultra_dist:.2f}m)')
                self._publish_cmd_vel(0.0, 0.0, 0.0)
                self._publish_state(0.0, 0.0, 0.0, err, ir_bits, ev_dist, ev_type, now)
                return
            self._set_led('YELLOW')
            front_d = float(self.fusion_data.get('front_min_dist_m', 9.99)) if fusion_fresh else 9.99
            left_d = float(self.fusion_data.get('left_min_dist_m', 9.99)) if fusion_fresh else 9.99
            right_d = float(self.fusion_data.get('right_min_dist_m', 9.99)) if fusion_fresh else 9.99
            flank_left_d = float(self.fusion_data.get('flank_left_min_dist_m', left_d)) if fusion_fresh else 9.99
            flank_right_d = float(self.fusion_data.get('flank_right_min_dist_m', right_d)) if fusion_fresh else 9.99
            stage_elapsed = max(0.0, now - self._detour_stage_since)

            if self._detour_stage == 'SHIFT_OUT':
                move_side_d = left_d if self._detour_dir > 0.0 else right_d
                if move_side_d < 0.22:
                    # 侧向逼近墙壁，停止继续侧移
                    if front_d >= self.detour_clear_dist:
                        self._detour_shifted_sec = stage_elapsed
                        self._detour_stage = 'PASS_OBS'
                        self._detour_stage_since = now
                        self._detour_flank_clear_since = 0.0
                        self._detour_blocked_since = 0.0
                        self.get_logger().info('绕障侧向接近边缘且前方已净空，切入 PASS_OBS 平行越障')
                    else:
                        self._detour_stage = ''
                        self._obs_stop_since = 0.0
                        self.state = STATE_OBS_STOP
                        self.get_logger().warn('绕障侧向空间受限，安全退回黄灯停车待命 OBS_STOP')
                else:
                    if front_d >= self.detour_clear_dist:
                        if self._detour_clear_ts <= 0.0:
                            self._detour_clear_ts = now
                    else:
                        self._detour_clear_ts = 0.0

                    if (
                        self._detour_clear_ts > 0.0
                        and (now - self._detour_clear_ts) >= self.detour_extra_shift_sec
                    ):
                        self._detour_shifted_sec = stage_elapsed
                        self._detour_stage = 'PASS_OBS'
                        self._detour_stage_since = now
                        self._detour_flank_clear_since = 0.0
                        self._detour_blocked_since = 0.0
                        self.get_logger().info(
                            f'绕障横向平避完成 (t={self._detour_shifted_sec:.2f}s, front={front_d:.2f}m)，进入 PASS_OBS'
                        )
                    elif stage_elapsed >= self.detour_max_shift_sec:
                        if front_d > (self.obs_stop_dist + 0.08):
                            self._detour_shifted_sec = stage_elapsed
                            self._detour_stage = 'PASS_OBS'
                            self._detour_stage_since = now
                            self._detour_flank_clear_since = 0.0
                            self._detour_blocked_since = 0.0
                            self.get_logger().info('绕障达最大侧移上限，进入 PASS_OBS 平行越障')
                        else:
                            self._detour_stage = ''
                            self._obs_stop_since = 0.0
                            self.state = STATE_OBS_STOP
                            self.get_logger().warn('最大侧移后前方仍阻塞，安全退回黄灯待命 OBS_STOP')
                    else:
                        vx, vy, wz = 0.0, self._detour_dir * self.detour_vy, 0.0

            elif self._detour_stage == 'PASS_OBS':
                if front_d <= self.obs_stop_dist:
                    # 平行越障中前方出现新障碍：立即停等保护
                    vx, vy, wz = 0.0, 0.0, 0.0
                    if self._detour_blocked_since <= 0.0:
                        self._detour_blocked_since = now
                    elif (now - self._detour_blocked_since) >= 3.0:
                        self._detour_stage = ''
                        self._obs_stop_since = 0.0
                        self.state = STATE_OBS_STOP
                        self.get_logger().warn('越障前方持续阻塞，安全退回 OBS_STOP')
                else:
                    self._detour_blocked_since = 0.0
                    obs_flank_d = flank_right_d if self._detour_dir > 0.0 else flank_left_d
                    # 弯道向避让侧弯曲时，车体在越障后半段可能直接迎面踩上黑线：立即闭环刹停锁线，避免越线甩丢
                    if stage_elapsed >= (0.70 * self.detour_min_pass_sec) and (not is_lost):
                        self._detour_stage = 'SETTLE'
                        self._detour_stage_since = now
                        self._detour_last_vy = 0.0
                        self._detour_settle_pullback_since = 0.0
                        self._detour_found_bits = ir_bits
                        self._detour_found_err = err
                        self.get_logger().info(
                            f'越障途中直接捕获弯道黑线 (t={stage_elapsed:.2f}s, bits={ir_bits})，立即进入 SETTLE 刹稳'
                        )
                    else:
                        if stage_elapsed >= self.detour_min_pass_sec:
                            if obs_flank_d >= self.detour_flank_clear_dist:
                                if self._detour_flank_clear_since <= 0.0:
                                    self._detour_flank_clear_since = now
                            else:
                                self._detour_flank_clear_since = 0.0
                        flank_cleared = (
                            self._detour_flank_clear_since > 0.0
                            and (now - self._detour_flank_clear_since) >= 0.25
                        )
                        if flank_cleared or stage_elapsed >= self.detour_max_pass_sec:
                            self._detour_stage = 'SHIFT_BACK'
                            self._detour_stage_since = now
                            self.get_logger().info(
                                f'绕障平行越障完成 (t={stage_elapsed:.2f}s, flank={obs_flank_d:.2f}m)，进入 SHIFT_BACK 闭环归线'
                            )
                        else:
                            vx, vy, wz = self.detour_pass_vx, 0.0, 0.0

            elif self._detour_stage == 'SHIFT_BACK':
                # 常规闭环回线段：以较稳的 detour_return_vy 横移回原赛道位置，全程踩线即停；
                # 若走完原本横移距离仍未踩线（典型弯道偏离），自动无缝进入 SHIFT_EXTEND 多走一段继续闭环找线！
                return_side_d = right_d if self._detour_dir > 0.0 else left_d
                base_return_sec = max(
                    0.50,
                    self._detour_shifted_sec * (self.detour_vy / max(0.05, self.detour_return_vy)),
                )
                base_return_sec = min(base_return_sec, self.detour_max_return_sec)
                if stage_elapsed >= 0.12 and (not is_lost):
                    self._detour_stage = 'SETTLE'
                    self._detour_stage_since = now
                    self._detour_last_vy = -self._detour_dir * self.detour_return_vy
                    self._detour_settle_pullback_since = 0.0
                    self._detour_found_bits = ir_bits
                    self._detour_found_err = err
                    self.get_logger().info(
                        f'麦轮归线踩到黑线 (t={stage_elapsed:.2f}s, bits={ir_bits})，立即刹停进入 SETTLE'
                    )
                elif return_side_d < 0.22:
                    self._detour_stage = 'SEARCH_ARC'
                    self._detour_stage_since = now
                    self.get_logger().info(
                        f'归线侧接近边缘 (side={return_side_d:.2f}m) 暂未遇线，切入 SEARCH_ARC 前探搜线'
                    )
                elif stage_elapsed >= base_return_sec:
                    self._detour_stage = 'SHIFT_EXTEND'
                    self._detour_stage_since = now
                    self.get_logger().info(
                        f'走完原平移距离 ({base_return_sec:.2f}s) 尚未踩线（疑似弯道），进入 SHIFT_EXTEND 延伸多走闭环探线'
                    )
                else:
                    vx, vy, wz = 0.0, -self._detour_dir * self.detour_return_vy, 0.0

            elif self._detour_stage == 'SHIFT_EXTEND':
                # 弯道延伸多走段：继续闭环横移多走一段距离（默认最多额外 ~24cm），任何时刻识别到黑线立即停车成功！
                return_side_d = right_d if self._detour_dir > 0.0 else left_d
                if not is_lost:
                    self._detour_stage = 'SETTLE'
                    self._detour_stage_since = now
                    self._detour_last_vy = -self._detour_dir * self.detour_return_vy
                    self._detour_settle_pullback_since = 0.0
                    self._detour_found_bits = ir_bits
                    self._detour_found_err = err
                    self.get_logger().info(
                        f'弯道延伸回线成功识别黑线 (+{stage_elapsed:.2f}s, bits={ir_bits})，立即刹停进入 SETTLE'
                    )
                elif return_side_d < 0.22 or stage_elapsed >= self.detour_extend_shift_sec:
                    self._detour_stage = 'SEARCH_ARC'
                    self._detour_stage_since = now
                    self.get_logger().info(
                        f'延伸横移结束 (t={stage_elapsed:.2f}s, side={return_side_d:.2f}m) 仍未遇线，切入 SEARCH_ARC 前探弧线搜线'
                    )
                else:
                    vx, vy, wz = 0.0, -self._detour_dir * self.detour_return_vy, 0.0

            elif self._detour_stage == 'SEARCH_ARC':
                # 最终弯道闭环前探搜线段：低速前移并向回线侧微弧转向，全程踩线即停；走满上限仍无线才判回线失败
                return_side_d = right_d if self._detour_dir > 0.0 else left_d
                if not is_lost:
                    self._detour_stage = 'SETTLE'
                    self._detour_stage_since = now
                    self._detour_last_vy = -self._detour_dir * 0.03 if return_side_d >= 0.25 else 0.0
                    self._detour_settle_pullback_since = 0.0
                    self._detour_found_bits = ir_bits
                    self._detour_found_err = err
                    self.get_logger().info(
                        f'前探弧线搜寻成功捕获黑线 (t={stage_elapsed:.2f}s, bits={ir_bits})，立即刹停进入 SETTLE'
                    )
                elif stage_elapsed >= self.detour_search_sec:
                    self._detour_stage = ''
                    self._trigger_fault('DETOUR_LINE_LOST')
                elif front_d <= (self.obs_stop_dist + 0.05):
                    # 前方近距有障则安全原地慢旋搜线，不前冲
                    vx, vy, wz = 0.0, 0.0, -self._detour_dir * 0.35
                else:
                    vy_s = -self._detour_dir * 0.03 if return_side_d >= 0.25 else 0.0
                    vx, vy, wz = 0.08, vy_s, -self._detour_dir * 0.20

            else:
                # SETTLE：先刹停卸掉横向惯性并等待 4Hz 新红外确认；若因惯性微滑过细黑线则慢速反向回拉锁线
                if stage_elapsed < self.detour_settle_sec:
                    vx, vy, wz = 0.0, 0.0, 0.0
                    if not is_lost:
                        self._detour_found_bits = ir_bits
                        self._detour_found_err = err
                elif not is_lost:
                    # 稳稳停在线上：移交纯红外巡线并保留当前线位方向与柔和着陆保护
                    self._detour_stage = ''
                    self._obs_stop_since = 0.0
                    self._reset_follow_state()
                    self._update_ir_exit_dir(ir_bits, err, ir_raw_seq, now)
                    self._relock_soft_until = now + self.relock_soft_landing_sec
                    self.state = STATE_LINE_FOLLOW
                    self._set_led('GREEN')
                    self.get_logger().info(f'麦轮闭环绕障归线锁稳 (bits={ir_bits})，切回绿灯 LINE_FOLLOW 循迹')
                else:
                    # 刹停后发现惯性刚好滑过了细黑线：极慢反向微拉最多 0.55s 拉回黑线
                    if self._detour_settle_pullback_since <= 0.0:
                        self._detour_settle_pullback_since = now
                    pb_elapsed = now - self._detour_settle_pullback_since
                    if pb_elapsed < 0.55 and abs(self._detour_last_vy) > 1e-3:
                        pb_sign = -1.0 if self._detour_last_vy > 0.0 else 1.0
                        vx, vy, wz = 0.0, pb_sign * 0.07, 0.0
                    else:
                        # 兜底：保留记住的黑线偏向移交巡线自带的步进丢线回寻，避免直接红灯锁死
                        saved_bits = self._detour_found_bits
                        saved_err = self._detour_found_err
                        saved_dir = 1.0 if self._detour_last_vy < 0.0 else -1.0
                        self._detour_stage = ''
                        self._obs_stop_since = 0.0
                        self._reset_follow_state()
                        if saved_bits not in ('0000', '1111'):
                            self._update_ir_exit_dir(saved_bits, saved_err, -1, now)
                        else:
                            self._ir_exit_dir = int(saved_dir)
                        self._relock_soft_until = now + self.relock_soft_landing_sec
                        self.state = STATE_LINE_FOLLOW
                        self._set_led('GREEN')
                        self.get_logger().info(
                            f'归线刹稳微滑出线，已保留偏向(bits={saved_bits})移交 LINE_FOLLOW 步进回寻'
                        )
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

            # 云台与巡线互斥仅在启用视觉辅助巡线时生效；纯红外模式下云台可自由保持平视 SCAN
            if self.use_vision_lane and vis_lane_fresh and (vis_gimbal_mode != 'LINE' or not vis_gimbal_ready):
                self._set_led('YELLOW')
                self._publish_cmd_vel(0.0, 0.0, 0.0)
                self._publish_state(0.0, 0.0, 0.0, err, ir_bits, ev_dist, ev_type, now)
                return

            # 丢线超时监测 + 重锁刹稳（RELOCK）管理（参考 final_task.py）
            both_lost = is_lost and (not vis_lane_ok)
            if not both_lost and not is_cross:
                self._update_ir_exit_dir(ir_bits, err, ir_raw_seq, now)
                self._update_center_stability(err, ir_raw_seq, now)

            if both_lost:
                self._relock_active = False
                if self._lost_since <= 0.0:
                    self._lost_since = now
                    self._lost_entry_err = ir_last_valid_err
                    was_stably_centered = (
                        self._center_stable_since > 0.0
                        and self._center_stable_frames_seen >= self.center_stable_frames
                    )
                    is_cross_center_overshoot = (
                        self._center_stable_frames_seen == 1 and self._pre_center_dir != 0
                    )
                    recent_edge = (self._edge_dir != 0) or (
                        self._last_edge_ts > 0.0 and (now - self._last_edge_ts) <= self.edge_memory_sec
                    )
                    low_turn = abs(self._prev_cmd_wz) <= 0.14
                    # 严格复刻 final_task.py 原则：仅在连续稳居中线（>=2帧 0110）且无近期出边/大转向时允许中缝直行桥接
                    self._lost_is_center_gap = (
                        was_stably_centered
                        and (not recent_edge)
                        and low_turn
                        and (abs(ir_last_valid_err) <= 0.15)
                        and (self.center_gap_bridge_sec > 0.0)
                    )
                    if is_cross_center_overshoot:
                        # 仅扫过 1 帧 0110 就 0000：说明转向惯性已冲穿中线到另一侧，需反方向拉回黑线
                        self._recover_dir = float(-self._pre_center_dir)
                    else:
                        self._recover_dir = self._infer_ir_recover_dir(ir_last_valid_err)
                    self._recover_phase = 0 if self._lost_is_center_gap else 1
                    self._recover_step = 'BRAKE'
                    self._recover_step_since = now
                    self._recover_cycles = 0
                    self._recover_did_pullback_at = 0
                self._center_stable_since = 0.0
                self._center_stable_frames_seen = 0
                self._last_center_seq = -1
                if (now - self._lost_since) >= self.lost_recover_sec:
                    self._trigger_fault('LINE_LOST_TIMEOUT')
                    self._publish_cmd_vel(0.0, 0.0, 0.0)
                    self._publish_state(0.0, 0.0, 0.0, err, ir_bits, ev_dist, ev_type, now)
                    return
            else:
                if self._lost_since > 0.0:
                    if self._recover_phase >= 1:
                        # 经过原地回寻/微退后重新踩到黑线：先进入 RELOCK 刹停卸惯性并等 1 帧新红外确认
                        if not self._relock_active:
                            self._relock_active = True
                            self._relock_since = now
                            self._relock_entry_seq = ir_raw_seq
                            self._recover_step = 'BRAKE'
                            self._recover_step_since = now
                            self._prev_cmd_wz = 0.0
                            self._cached_d_err = 0.0
                            self._d_err_is_return = False
                            self._d_err_ts = 0.0
                            self._err_integral = 0.0
                            self._last_err = err
                            self._last_ir_seq = ir_raw_seq
                        else:
                            relock_elapsed = now - self._relock_since
                            got_fresh = (ir_raw_seq >= 0 and ir_raw_seq != self._relock_entry_seq)
                            if (relock_elapsed >= self.relock_brake_min_sec and got_fresh) or (
                                relock_elapsed >= self.relock_brake_max_sec
                            ):
                                # 重锁确认完成：清零丢线计时并开启短时柔和着陆窗口
                                self._relock_active = False
                                self._lost_since = 0.0
                                self._lost_is_center_gap = False
                                self._recover_phase = 0
                                self._recover_cycles = 0
                                self._recover_did_pullback_at = 0
                                self._relock_soft_until = now + self.relock_soft_landing_sec
                                self._center_stable_since = 0.0
                                self._center_stable_frames_seen = 0
                                self._last_center_seq = -1
                    else:
                        # 仅短暂经过 Phase 0 中缝桥接就找回线，无需停轮重锁
                        self._lost_since = 0.0
                        self._lost_is_center_gap = False
                        self._recover_phase = 0

            # 侧边视场补偿：球偏在赛道旁（|angle| >= 20°）会在更远处移出 68° 水平视场，适当提前 5cm 停稳防漏检
            ev_angle_deg = abs(float(self.fusion_data.get('angle_deg', 0.0))) if fusion_fresh else 0.0
            eff_marker_stop_dist = self.marker_stop_dist + (0.05 if ev_angle_deg >= 20.0 else 0.0)

            # P2 触发：视觉+激光高度差校核到近距地面待消杀小球、不在冷却期且未处于丢线原地旋转中
            if (
                self.enable_marker_disinfect
                and (not both_lost)
                and ev_verified
                and ev_type == EVENT_DISINFECT_TARGET
                and ev_dist <= eff_marker_stop_dist
                and now >= self._cooldown_until
            ):
                self._obs_stop_since = 0.0
                self._reset_follow_state()
                self._active_target_color = str(self.fusion_data.get('target_color', ''))
                self._disinfect_return_state = STATE_LINE_FOLLOW
                self._disinfect_count_inc = True
                self.state = STATE_DISINFECTING
                self._disinfect_until = now + self.disinfect_sec
                self._set_led('RED')
                self._beep(1000, 0.2, 0.1, 1)
                self.get_logger().info(
                    f'到达待消杀区({self._active_target_color or "TARGET"}) dist={ev_dist:.2f}m ang={ev_angle_deg:.0f}deg，红灯停车模拟消杀 {self.disinfect_sec}s'
                )

            # P5 触发：消杀点数达标 + 校核到近距绿色终点球（未处于丢线旋转中）
            elif (
                self.enable_marker_disinfect
                and (not both_lost)
                and ev_verified
                and ev_type == EVENT_FINISH_TARGET
                and self.disinfect_done >= self.disinfect_goal
                and ev_dist <= eff_marker_stop_dist
            ):
                self._obs_stop_since = 0.0
                self._reset_follow_state()
                self._active_target_color = str(self.fusion_data.get('target_color', 'GREEN'))
                self.state = STATE_FINISHED
                self._set_led('OFF')
                self._beep(1500, 0.15, 0.1, 3)
                self.get_logger().info(
                    f'消杀达标({self.disinfect_done}/{self.disinfect_goal})并抵达终点区({self._active_target_color})，任务完工 FINISHED！'
                )

            # P3 触发：普通静态障碍物（近距黄灯停车待命 -> 麦轮 4 阶段闭环避让回线；远距黄灯减速）
            elif ev_verified and ev_type == EVENT_OBSTACLE and ev_dist <= self.obs_stop_dist:
                self.state = STATE_OBS_STOP
                self._set_led('YELLOW')
                if self._obs_stop_since <= 0.0:
                    self._obs_stop_since = now
                elif self.enable_detour and (now - self._obs_stop_since) >= self.detour_wait_sec:
                    left_d = float(self.fusion_data.get('left_min_dist_m', 9.99))
                    right_d = float(self.fusion_data.get('right_min_dist_m', 9.99))
                    best_side_d = max(left_d, right_d)
                    if best_side_d >= self.detour_min_side:
                        self._detour_dir = 1.0 if left_d >= right_d else -1.0
                        self._detour_stage = 'SHIFT_OUT'
                        self._detour_stage_since = now
                        self._detour_clear_ts = 0.0
                        self._detour_shifted_sec = 0.0
                        self._detour_flank_clear_since = 0.0
                        self._detour_blocked_since = 0.0
                        self._detour_until = now + self.detour_dur_sec
                        self.state = STATE_OBS_DETOUR
                        side_str = '左侧' if self._detour_dir > 0 else '右侧'
                        self.get_logger().info(
                            f'障碍持续阻塞，向{side_str}启动麦轮闭环避让 (L={left_d:.2f}m, R={right_d:.2f}m)'
                        )
            elif ev_verified and ev_type == EVENT_OBSTACLE and ev_dist <= self.obs_slow_dist:
                self._obs_stop_since = 0.0
                self.state = STATE_OBS_SLOW
                self._set_led('YELLOW')
                vx = self.slow_speed
                if vis_lane_ok:
                    wz_raw = max(
                        -self.follow_max_wz,
                        min(self.follow_max_wz, self.vis_kp_lat * vis_err_m + self.vis_kp_hdg * vis_heading_rad),
                    )
                    wz = self._slew_limit_wz(wz_raw, max_limit=self.follow_max_wz)
                else:
                    wz_raw = self._compute_pid_wz(err, ir_raw_seq, now, max_limit=self.follow_max_wz)
                    wz = self._slew_limit_wz(wz_raw, max_limit=self.follow_max_wz, apply_edge_guard=True)

            # P4：正常循迹（默认纯 4 路红外 PID + 分段调速）/ 路口直行 / 丢线步进回寻与重锁刹稳
            elif is_cross or now < self._cross_until:
                self._obs_stop_since = 0.0
                self._relock_active = False
                self._lost_since = 0.0
                self._lost_is_center_gap = False
                self._recover_phase = 0
                self._center_stable_since = 0.0
                self._center_stable_frames_seen = 0
                self._last_center_seq = -1
                self._pre_center_dir = 0
                if is_cross:
                    self._cross_until = now + self.cross_pass_sec
                self.state = STATE_CROSS_PASS
                self._set_led('GREEN')
                vx = self.cross_speed
                wz = self._slew_limit_wz(0.0, bypass=True)
            elif both_lost:
                self._obs_stop_since = 0.0
                self.state = STATE_LINE_FOLLOW
                self._set_led('YELLOW')
                vx, wz_rec, bypass_slew = self._compute_lost_recovery_cmd(now)
                wz = self._slew_limit_wz(wz_rec, bypass=bypass_slew, max_limit=self.max_wz)
            elif self._relock_active:
                # RELOCK 重锁刹稳阶段：立即归零停车卸掉旋转惯性，等待新帧红外确认再恢复前行
                self._obs_stop_since = 0.0
                self.state = STATE_LINE_FOLLOW
                self._set_led('YELLOW')
                vx = 0.0
                wz = self._slew_limit_wz(0.0, bypass=True)
            else:
                self._obs_stop_since = 0.0
                self.state = STATE_LINE_FOLLOW
                self._set_led('GREEN')
                if vis_lane_ok:
                    # 仅当 use_vision_lane_in_follow=True 时启用的视觉+红外融合分支（保留不删除）
                    wz_vis = max(
                        -self.follow_max_wz,
                        min(self.follow_max_wz, self.vis_kp_lat * vis_err_m + self.vis_kp_hdg * vis_heading_rad),
                    )
                    if abs(vis_err_m) > 0.025:
                        self._last_dir = -1.0 if vis_err_m > 0.0 else 1.0
                    if not is_lost and self.vis_ir_weight > 0.0:
                        wz_ir = self._compute_pid_wz(err, ir_raw_seq, now, max_limit=self.follow_max_wz)
                        wz_raw = (1.0 - self.vis_ir_weight) * wz_vis + self.vis_ir_weight * wz_ir
                    else:
                        wz_raw = wz_vis
                    wz = self._slew_limit_wz(wz_raw, max_limit=self.follow_max_wz)
                    if vis_curve in ('LEFT_90', 'RIGHT_90'):
                        base_vx = self.slow_speed
                    elif vis_curve in ('LEFT_CURVE', 'RIGHT_CURVE'):
                        base_vx = max(self.slow_speed, self.cruise_speed * 0.72)
                    else:
                        base_vx = self.cruise_speed
                    turn_ratio = abs(wz) / max(0.1, self.follow_max_wz)
                    vx = max(self.slow_speed, base_vx * (1.0 - 0.55 * turn_ratio))
                else:
                    # 纯 4 路红外循迹：不对称回正阻尼 PID + 限时中线回正刹车脉冲 + 多帧中线确认分段调速
                    wz_pid = self._compute_pid_wz(err, ir_raw_seq, now, max_limit=self.follow_max_wz)
                    if now < self._relock_soft_until:
                        wz_pid *= 0.75
                    is_center_brake = (
                        (abs(err) <= 0.10)
                        and self._d_err_is_return
                        and ((now - self._d_err_ts) <= self.return_brake_sec)
                    )
                    wz = self._slew_limit_wz(
                        wz_pid,
                        bypass=is_center_brake,
                        max_limit=self.follow_max_wz,
                        apply_edge_guard=not is_center_brake,
                    )
                    vx = self._compute_ir_piecewise_vx(err, now)
                    # 在 0.60~0.85m 区间发现待消杀球/已达标终点球时略微降速靠近，防运动模糊漏检
                    approaching_disinfect = (
                        self.enable_marker_disinfect
                        and ev_verified
                        and ev_type == EVENT_DISINFECT_TARGET
                        and now >= self._cooldown_until
                        and self.marker_stop_dist < ev_dist <= self.marker_approach_dist
                    )
                    approaching_finish = (
                        self.enable_marker_disinfect
                        and ev_verified
                        and ev_type == EVENT_FINISH_TARGET
                        and self.disinfect_done >= self.disinfect_goal
                        and self.marker_stop_dist < ev_dist <= self.marker_approach_dist
                    )
                    if approaching_disinfect or approaching_finish:
                        vx = min(vx, self.marker_approach_speed)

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
            'detour_stage': self._detour_stage if self.state == STATE_OBS_DETOUR else '',
            'target_color': self._active_target_color if self.state in (STATE_DISINFECTING, STATE_FINISHED) else '',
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
