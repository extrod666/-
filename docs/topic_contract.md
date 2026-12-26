# Topic 与消息接口契约说明书（Day 2 冻结版）

> **原则**：4 位组员统一从 `src/disinfect_car/disinfect_car/topics.py` 导入话题名与常量，**严禁在各节点中硬编码字符串**。

---

## 一、MentorPi 官方底层 Topic（直接复用，已核对 `src.zip`）

| Topic | 消息类型 | 方向 | 说明 |
| :--- | :--- | :--- | :--- |
| `/controller/cmd_vel` | `geometry_msgs/msg/Twist` | FSM → 底盘 | 下发线速度 `linear.x` 与角速度 `angular.z` |
| `/scan_raw` | `sensor_msgs/msg/LaserScan` | 雷达 → 融合节点 | 二维激光雷达原始扫描点云 |
| `/ascamera/camera_publisher/rgb0/image` | `sensor_msgs/msg/Image` | 相机 → 视觉节点 | 默认相机前缀为 `ascamera`，Day 1 按实车确认（可通过 `params.yaml` 修改） |
| `ros_robot_controller/set_rgb` | `ros_robot_controller_msgs/msg/RGBStates` | FSM → 底盘 | 控制板载三色 RGB LED（`states: [RGBState(index, red, green, blue)]`） |
| `ros_robot_controller/set_buzzer` | `ros_robot_controller_msgs/msg/BuzzerState` | FSM → 底盘 | 蜂鸣器提示音（`freq, on_time, off_time, repeat`） |

---

## 二、小组自研内部 Topic（全部采用 `std_msgs/msg/String` + UTF-8 JSON，零自定义 msg 编译成本）

### 1. `/ir_line/state`（板块 A → 板块 D）
```json
{
  "bits": "0110",
  "err": 0.0,
  "is_cross": false,
  "is_lost": false,
  "ts": 1700000000.12
}
```
- `bits`：`[L2, L1, R1, R2]`，约定 **`1` = 压黑线，`0` = 白地**（由 `ir_line_node` 屏蔽硬件极性差异）。
- `err`：归一化偏差（`-1.0` 偏左需左转，`0.0` 居中，`+1.0` 偏右需右转）。
- `is_cross`：连续多帧 `1111` 后置 `true`，表示十字/T 字路口。
- `is_lost`：连续多帧 `0000` 后置 `true`，表示丢线。

### 2. `/vision/marker`（板块 B → 板块 C）
```json
{
  "detected": true,
  "marker_type": "DISINFECT",
  "angle_deg": -5.2,
  "area": 3200,
  "conf": 0.91,
  "ts": 1700000000.15
}
```
- `marker_type`：`"NONE"` | `"DISINFECT"`（蓝色消杀立牌） | `"FINISH"`（紫色终点立牌）。
- `angle_deg`：目标中心相对图像正中的水平方位角（单位度，左负右正）。

### 3. `/vision/image_result`（板块 B → 板块 D+ Web）
- 消息类型：`sensor_msgs/msg/Image`（`bgr8`），绘制了识别框、类别与角度信息的调试画面。

### 4. `/fusion/event`（板块 C → 板块 D）
```json
{
  "event_type": "DISINFECT_TARGET",
  "dist_m": 0.41,
  "angle_deg": -4.8,
  "verified": true,
  "ts": 1700000000.16
}
```
- `event_type`：`"NONE"` | `"OBSTACLE"` | `"DISINFECT_TARGET"` | `"FINISH_TARGET"`。
- `verified`：仅当激光同扇区有实体回波且视觉同步确认时为 `true`（视觉看到但雷达无近距物会被过滤为 `"NONE"`）。

### 5. `/fsm/state`（板块 D → 板块 D+ Web & CSV 日志）
```json
{
  "state": "LINE_FOLLOW",
  "led": "GREEN",
  "linear_x": 0.18,
  "angular_z": -0.05,
  "err": -0.1,
  "ir_bits": "0100",
  "obstacle_dist_m": 1.25,
  "disinfect_done": 1,
  "disinfect_goal": 3,
  "fusion_event": "NONE",
  "ts": 1700000000.18
}
```

### 6. `/fsm/cmd`（板块 D+ Web → 板块 D）
```json
{
  "cmd": "START"
}
```
- `cmd`：`"START"`（启动/恢复循迹） | `"ESTOP"`（立即 P1 急停红灯锁死） | `"RESET"`（解除急停/故障并清零计数回到 `IDLE`）。

---

## 三、FSM 状态与优先级（高优先级无条件抢占）

| 优先级 | 状态枚举 | 三色 LED | 触发与动作 |
| :---: | :--- | :---: | :--- |
| P1 最高 | `FAULT_STOP` | 红灯 | Web 急停或丢线超时未找回，锁死速度为 `0` |
| P2 | `DISINFECTING` | 红灯 | 双向校核到达消杀牌距离，停车延时模拟，完成数 `+1` 并启动冷却锁 |
| P3 | `OBS_SLOW` / `OBS_STOP` / `OBS_DETOUR` | 黄灯 | 普通静态障碍：远距减速、近距待命（进阶分支支持阻塞超时绕障） |
| P4 | `LINE_FOLLOW` / `CROSS_PASS` | 绿灯 | PID 差速跟线；路口 `1111` 短时直行保持通过 |
| P5 终止 | `FINISHED` | 熄灭/完工 | `disinfect_done >= disinfect_goal` 且到达终点立牌后平稳停车 |
