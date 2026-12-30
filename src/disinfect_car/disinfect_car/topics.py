"""统一 Topic 名称、状态/事件常量与 JSON 编解码工具（Day 2 冻结契约）。

各节点一律从本文件导入常量，禁止在业务代码中硬编码 Topic 字符串。
"""

import json
from typing import Any, Dict, Tuple

# ---------- MentorPi 官方底层 Topic（已核对官方 src） ----------
TOPIC_CMD_VEL = '/controller/cmd_vel'
TOPIC_SCAN_RAW = '/scan_raw'
TOPIC_CAMERA_DEFAULT = '/ascamera/camera_publisher/rgb0/image'
TOPIC_IR_HARDWARE = '/ros_robot_controller/linefollow4ch'
TOPIC_ULTRASONIC_HARDWARE = '/ros_robot_controller/ultrasonic'
TOPIC_PWM_SERVO = '/ros_robot_controller/pwm_servo/set_state'
TOPIC_SET_RGB = 'ros_robot_controller/set_rgb'
TOPIC_SET_BUZZER = 'ros_robot_controller/set_buzzer'

# ---------- 小组自研内部 Topic ----------
TOPIC_IR_LINE_STATE = '/ir_line/state'          # 4 路红外独立节点 -> FSM / 上位机
TOPIC_LIDAR_STATE = '/lidar/state'              # 激光雷达独立节点 -> 融合 / 上位机
TOPIC_ULTRASONIC_STATE = '/ultrasonic/state'    # 超声波独立节点 -> 融合 / 上位机
TOPIC_VISION_MARKER = '/vision/marker'          # 视觉标识独立节点 -> 融合 / 上位机
TOPIC_VISION_DEBUG_IMG = '/vision/image_result'  # 视觉标识独立节点 -> 上位机实时画面
TOPIC_VISION_LANE = '/vision/lane'              # 视觉黑线 IPM 独立节点 -> 语义地图 / FSM / 上位机
TOPIC_VISION_LANE_IMG = '/vision/lane_debug_image'  # 视觉黑线鸟瞰图调试画面 -> 上位机
TOPIC_GIMBAL_CMD = '/gimbal/cmd'                # 云台模式控制（LINE 低头巡线 / SCAN 平视识别）
TOPIC_FUSION_EVENT = '/fusion/event'            # 融合校核节点 -> FSM / 上位机
TOPIC_FSM_STATE = '/fsm/state'                  # 状态机 -> Web / CSV 日志 / 调试节点
TOPIC_FSM_CMD = '/fsm/cmd'                    # Web / 上位机 -> 板块 D
TOPIC_MANUAL_CMD = '/host/manual_cmd'         # 上位机遥控速度 -> 板块 D（单出口仲裁）
TOPIC_DEBUG_SUMMARY = '/debug/summary'        # 调试节点 -> 全局健康汇总
TOPIC_SLAM_MAP = '/map'                       # slam_toolbox 实时 2D 占据栅格地图
TOPIC_SEMANTIC_GRID = '/semantic_map/grid'    # 经激光射线动态擦除/注入后的实时融合栅格 -> A* 导航
TOPIC_SEMANTIC_MAP = '/semantic_map/state'    # 综合语义地图节点 -> 上位机可视化
TOPIC_SEMANTIC_MAP_CMD = '/semantic_map/cmd'  # 上位机 -> 综合语义地图清空/控制指令
TOPIC_NAV_CMD = '/nav/cmd'                    # 上位机 -> A* 导航节点（设目标/启动/停止）
TOPIC_NAV_STATE = '/nav/state'                # A* 导航节点 -> 综合地图/上位机（目标点与路径）
TOPIC_NAV_VEL = '/nav/cmd_vel'                # A* 导航节点 -> FSM（单出口安全仲裁）

# ---------- 视觉标识类别 ----------
MARKER_NONE = 'NONE'
MARKER_DISINFECT = 'DISINFECT'
MARKER_FINISH = 'FINISH'

# ---------- 融合校核事件类别 ----------
EVENT_NONE = 'NONE'
EVENT_OBSTACLE = 'OBSTACLE'
EVENT_DISINFECT_TARGET = 'DISINFECT_TARGET'
EVENT_FINISH_TARGET = 'FINISH_TARGET'

# ---------- FSM 状态枚举（优先级：P1 > P2 > P3 > P4 > P5） ----------
STATE_IDLE = 'IDLE'
STATE_MANUAL = 'MANUAL'             # 蓝灯：上位机手动遥控模式
STATE_AUTO_NAV = 'AUTO_NAV'         # 蓝/绿灯：A* 自动导航至目标点模式
STATE_LINE_FOLLOW = 'LINE_FOLLOW'   # P4 绿灯：PID 差速循迹
STATE_CROSS_PASS = 'CROSS_PASS'     # P4 绿灯：路口直行保持
STATE_OBS_SLOW = 'OBS_SLOW'         # P3 黄灯：远距减速
STATE_OBS_STOP = 'OBS_STOP'         # P3 黄灯：近距待命
STATE_OBS_DETOUR = 'OBS_DETOUR'     # P3 黄灯：进阶超时绕障回线
STATE_DISINFECTING = 'DISINFECTING' # P2 红灯：停车延时模拟消杀
STATE_FAULT_STOP = 'FAULT_STOP'     # P1 红灯：急停 / 丢线超时故障
STATE_FINISHED = 'FINISHED'         # P5 完工：消杀达标 + 终点停车

# ---------- 远程控制指令 ----------
CMD_START = 'START'
CMD_ESTOP = 'ESTOP'
CMD_ESTOP_CLEAR = 'ESTOP_CLEAR'
CMD_RESET = 'RESET'
CMD_MANUAL_ON = 'MANUAL_ON'
CMD_MANUAL_OFF = 'MANUAL_OFF'
CMD_NAV_START = 'NAV_START'
CMD_NAV_STOP = 'NAV_STOP'
CMD_DISINFECT_ONCE = 'DISINFECT_ONCE'

# ---------- 三色 LED RGB 配色（低亮度防干扰摄像头色彩） ----------
LED_COLOR_MAP: Dict[str, Tuple[int, int, int]] = {
    'GREEN': (0, 35, 0),
    'YELLOW': (40, 28, 0),
    'RED': (40, 0, 0),
    'BLUE': (0, 12, 28),
    'OFF': (0, 0, 0),
}


def dumps_json(payload: Dict[str, Any]) -> str:
    """将字典序列化为紧凑 UTF-8 JSON 字符串。"""
    return json.dumps(payload, ensure_ascii=False, separators=(',', ':'))


def loads_json(raw: str) -> Dict[str, Any]:
    """安全解析 JSON 字符串；解析失败时返回空字典。"""
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except (TypeError, ValueError):
        return {}
