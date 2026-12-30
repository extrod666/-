"""上位机远程控制与遥测桥接节点（host_control_node）。

职责：
1. 在树莓派 ROS 2 内启动轻量 HTTP 服务（纯 Python 标准库，零额外依赖），
   供电脑上位机通过浏览器访问（默认 http://<树莓派IP>:8088）。
2. 信息读取（GET /api/status、GET /api/map、GET /api/frame.jpg）：
   - 实时聚合 /fsm/state、/ir_line/state、/lidar/state、/ultrasonic/state、
     /vision/marker、/fusion/event、/semantic_map/state、/controller/cmd_vel；
   - 提供实时 SLAM 综合语义地图数据（占据栅格 + 激光点云 + 黑线轨迹 + 消杀点）与摄像头调试画面。
3. 远程控制（POST /api/cmd、POST /api/teleop、POST /api/map/cmd）：
   - 下发任务指令（START / ESTOP / RESET / MANUAL_ON / MANUAL_OFF）至 /fsm/cmd；
   - 下发麦轮遥控速度至 /host/manual_cmd；
   - 下发综合地图清空轨迹指令至 /semantic_map/cmd。
"""

import collections
import csv
import json
import os
import subprocess
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Deque, Dict, Optional, Tuple

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import String, UInt8

from disinfect_car.topics import (
    CMD_DISINFECT_ONCE,
    CMD_ESTOP,
    CMD_ESTOP_CLEAR,
    CMD_MANUAL_OFF,
    CMD_MANUAL_ON,
    CMD_RESET,
    CMD_START,
    TOPIC_CMD_VEL,
    TOPIC_FSM_CMD,
    TOPIC_FSM_STATE,
    TOPIC_FUSION_EVENT,
    TOPIC_GIMBAL_CMD,
    TOPIC_IR_HARDWARE,
    TOPIC_IR_LINE_STATE,
    TOPIC_LIDAR_STATE,
    TOPIC_MANUAL_CMD,
    TOPIC_NAV_CMD,
    TOPIC_NAV_STATE,
    TOPIC_SEMANTIC_MAP,
    TOPIC_SEMANTIC_MAP_CMD,
    TOPIC_ULTRASONIC_STATE,
    TOPIC_VISION_DEBUG_IMG,
    TOPIC_VISION_LANE,
    TOPIC_VISION_LANE_IMG,
    TOPIC_VISION_MARKER,
    dumps_json,
    loads_json,
)

try:
    import cv2
    from cv_bridge import CvBridge

    HAS_CV = True
except ImportError:
    cv2 = None
    CvBridge = None
    HAS_CV = False

VALID_FSM_CMDS = {
    CMD_START, CMD_ESTOP, CMD_ESTOP_CLEAR, 'CANCEL_ESTOP',
    CMD_RESET, CMD_MANUAL_ON, CMD_MANUAL_OFF, CMD_DISINFECT_ONCE,
}

LOG_CSV_FIELDS = [
    'elapsed_sec', 'wall_ts', 'state', 'led', 'fault_reason',
    'cmd_vx', 'cmd_vy', 'cmd_wz', 'imu_gz',
    'pose_x', 'pose_y', 'pose_yaw_deg',
    'raw_ir_mask', 'ir_raw_seq', 'ir_hw_age_ms',
    'ir_bits', 'ir_err', 'ir_is_cross', 'ir_is_lost',
    'ir_last_valid_bits', 'ir_last_valid_err',
    'lidar_front_m', 'ultra_m', 'fusion_event',
    'vis_detected', 'vis_err_m', 'vis_hdg_deg', 'vis_curve',
]


class _StreamTracker:
    """线程安全的单话题状态与频率统计器。"""

    def __init__(self, window_sec: float = 2.0) -> None:
        self.window_sec = window_sec
        self.data: Dict[str, Any] = {}
        self.last_rx = 0.0
        self.count = 0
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

    def snapshot(self, now: float, stale_timeout: float) -> Dict[str, Any]:
        self._prune(now)
        if self.last_rx <= 0.0:
            health = 'OFFLINE'
            age_ms = -1
        else:
            age = now - self.last_rx
            health = 'ONLINE' if age <= stale_timeout else 'STALE'
            age_ms = int(age * 1000)
        return {
            'health': health,
            'age_ms': age_ms,
            'hz': round(len(self._stamps) / self.window_sec, 1),
            'count': self.count,
            'data': self.data,
        }


INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>MentorPi 上位机遥控与综合地图监控</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#e2e8f0; --muted:#94a3b8;
          --green:#22c55e; --yellow:#f59e0b; --red:#ef4444; --blue:#38bdf8; }
  * { box-sizing:border-box; }
  body { margin:0; padding:16px; background:var(--bg); color:var(--text);
         font-family:system-ui,-apple-system,"Segoe UI",sans-serif; }
  h1 { margin:0 0 12px; font-size:20px; display:flex; justify-content:space-between; align-items:center; }
  .badge { padding:3px 10px; border-radius:999px; font-size:12px; font-weight:700; }
  .ONLINE { background:#14532d; color:#86efac; }
  .STALE { background:#78350f; color:#fde68a; }
  .OFFLINE { background:#7f1d1d; color:#fca5a5; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; }
  .card.wide { grid-column: span 2; }
  @media (max-width: 900px) { .card.wide { grid-column: span 1; } }
  .card h2 { margin:0 0 10px; font-size:15px; color:var(--blue); display:flex; justify-content:space-between; align-items:center; }
  .row { display:flex; justify-content:space-between; margin:6px 0; font-size:14px; }
  .muted { color:var(--muted); }
  .btns { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:10px; }
  button { border:none; border-radius:8px; padding:8px 12px; font-size:13px; font-weight:600;
           cursor:pointer; color:#fff; background:#334155; user-select:none; }
  button:active { transform:scale(0.97); }
  .b-start { background:#16a34a; }
  .b-manual { background:#0284c7; }
  .b-reset { background:#475569; }
  .b-estop { background:#dc2626; }
  .b-nav { background:#7c3aed; }
  .b-pick { background:#d97706; }
  .b-pick.active { background:#f59e0b; box-shadow:0 0 0 2px #fef08a; }
  .pad { display:grid; grid-template-columns:repeat(3,1fr); gap:8px; max-width:280px; margin:10px auto; }
  .pad button { padding:16px 8px; font-size:15px; background:#1d4ed8; }
  .pad .stop { background:#b91c1c; }
  .sliders label { display:flex; justify-content:space-between; font-size:13px; margin:6px 0 2px; }
  .sliders input { width:100%; }
  .ir-bar { display:flex; gap:8px; justify-content:center; margin:8px 0; }
  .ir-bit { width:34px; height:34px; border-radius:8px; display:flex; align-items:center;
            justify-content:center; font-weight:700; border:1px solid var(--border); }
  .ir-1 { background:#f8fafc; color:#0f172a; }
  .ir-0 { background:#0f172a; color:#64748b; }
  .led-dot { display:inline-block; width:12px; height:12px; border-radius:50%; margin-right:6px; vertical-align:middle; }
  img.cam { width:100%; border-radius:8px; background:#020617; min-height:160px; object-fit:contain; }
  .hint { font-size:12px; color:var(--muted); margin-top:8px; line-height:1.5; }
  .map-wrap { position:relative; background:#0b1220; border:1px solid var(--border); border-radius:10px; overflow:hidden; }
  canvas#mapCanvas { width:100%; height:420px; display:block; cursor:grab; }
  canvas#mapCanvas:active { cursor:grabbing; }
  .map-toolbar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:space-between; margin-bottom:8px; }
  .legend { display:flex; flex-wrap:wrap; gap:10px; font-size:12px; color:var(--muted); margin-top:8px; }
  .lg-item { display:inline-flex; align-items:center; gap:5px; }
  .lg-sw { width:12px; height:12px; border-radius:3px; display:inline-block; }
  .zone-panel { margin-top:10px; padding:10px 12px; background:#0b1220; border:1px solid var(--border); border-radius:10px; }
  .zone-head { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px; }
  .zone-title { font-size:13px; font-weight:700; color:#38bdf8; }
  .zone-list { display:flex; flex-wrap:wrap; gap:8px; }
  .zone-chip { display:flex; align-items:center; gap:8px; padding:7px 10px; border-radius:8px;
               background:#1e293b; border:1px solid #334155; font-size:12px; }
  .zone-chip.nav-active { border-color:#22c55e; box-shadow:0 0 0 1px #22c55e; }
  .zone-dot { width:10px; height:10px; border-radius:50%; flex-shrink:0; border:1px solid #fff; }
  .zone-info { display:flex; flex-direction:column; line-height:1.3; }
  .zone-coord { color:var(--muted); font-family:ui-monospace,monospace; font-size:11px; }
  .b-goto { background:#7c3aed; padding:6px 10px; font-size:12px; }
  .b-goto.running { background:#16a34a; }
  .b-del { background:#475569; padding:5px 7px; font-size:11px; }
</style>
</head>
<body>
  <h1>
    <span>MentorPi 智能循迹消杀小车 · 上位机控制台</span>
    <span id="connBadge" class="badge OFFLINE">未连接</span>
  </h1>

  <div class="grid">
    <!-- 综合语义地图面板 -->
    <div class="card wide">
      <h2>
        <span>实时综合地图 (2D 激光 SLAM + 障碍物 + 红外黑线轨迹 + 消杀点)</span>
        <span id="mapHealth" class="badge OFFLINE">OFFLINE</span>
      </h2>
      <div class="map-toolbar">
        <div class="btns" style="margin:0">
          <button id="pickGoalBtn" class="b-pick" onclick="togglePickGoal()">🎯 标记目标点</button>
          <button id="pickZoneBtn" class="b-nav" onclick="togglePickZone()">📍 标记消杀区</button>
          <button onclick="zoomMap(1.25)">+ 放大</button>
          <button onclick="zoomMap(0.8)">- 缩小</button>
          <button onclick="resetView()">居中重置</button>
          <button class="b-reset" onclick="clearMapTracks()">清空轨迹/标记</button>
          <button id="resetSlamBtn" class="b-estop" onclick="resetSlamMap()">🔄 重新建图 (重置SLAM)</button>
          <button class="b-manual" onclick="exportMapPng()">导出地图 PNG</button>
        </div>
        <div style="font-size:12px; color:var(--muted); display:flex; gap:12px; align-items:center;">
          <label><input type="checkbox" id="followRobot" checked /> 跟随小车</label>
          <span id="mapMeta">坐标系: - | 位姿: (0.00, 0.00, 0.0°)</span>
        </div>
      </div>
      <div class="map-wrap">
        <canvas id="mapCanvas" width="900" height="420"></canvas>
      </div>
      <div class="legend">
        <span class="lg-item"><span class="lg-sw" style="background:#d7e0e8"></span>SLAM空地</span>
        <span class="lg-item"><span class="lg-sw" style="background:#ef4444"></span>SLAM静态障碍</span>
        <span class="lg-item"><span class="lg-sw" style="background:#facc15;border-radius:50%"></span>实时激光点云</span>
        <span class="lg-item"><span class="lg-sw" style="background:rgba(16,185,129,0.45);border:1px solid #10b981"></span>已识别道路走廊</span>
        <span class="lg-item"><span class="lg-sw" style="background:#0f172a;border:2px solid #06b6d4"></span>融合黑线轨道</span>
        <span class="lg-item"><span class="lg-sw" style="background:#34d399;border-radius:50%"></span>当前帧视觉黑线</span>
        <span class="lg-item"><span class="lg-sw" style="background:#fb923c"></span>丢线预警点</span>
        <span class="lg-item"><span class="lg-sw" style="background:#ef4444;border-radius:50%"></span>红球消杀区</span>
        <span class="lg-item"><span class="lg-sw" style="background:#38bdf8;border-radius:50%"></span>蓝球消杀区</span>
        <span class="lg-item"><span class="lg-sw" style="background:#22c55e;transform:rotate(45deg)"></span>绿球终点区</span>
        <span class="lg-item"><span class="lg-sw" style="background:#22c55e"></span>A*规划路径</span>
        <span class="lg-item"><span class="lg-sw" style="background:#f43f5e;border-radius:50%"></span>导航目标点</span>
      </div>
      <div class="zone-panel">
        <div class="zone-head">
          <span class="zone-title">🏥 消杀区域坐标 & 一键直通 (A* 自动避障导航)</span>
          <div style="display:flex; flex-wrap:wrap; gap:10px; align-items:center; font-size:12px;">
            <label style="color:#e2e8f0; cursor:pointer;"><input type="checkbox" id="autoDisinfectChk" checked /> 到达后自动红灯模拟消杀 (3s)</label>
            <button class="b-estop" style="padding:5px 10px; font-size:12px;" onclick="sendNav('STOP')">⏹ 停止直通</button>
          </div>
        </div>
        <div id="zoneButtons" class="zone-list">
          <span class="muted" style="font-size:12px;">暂未标记消杀区域：小车巡线识别红/蓝/绿球后将自动在 SLAM 地图上标记坐标并生成直通按钮，也可点击上方“📍 标记消杀区”手动添加。</span>
        </div>
      </div>
    </div>

    <div class="card">
      <h2><span>任务与遥控控制</span><span id="fsmStateTag" class="muted">-</span></h2>
      <div class="btns">
        <button class="b-start" onclick="sendCmd('START')">启动循迹 (START)</button>
        <button class="b-nav" onclick="sendNav('START')">🚀 前往目标点 (A*)</button>
        <button class="b-reset" onclick="sendNav('STOP')">取消导航</button>
        <button class="b-manual" onclick="sendCmd('MANUAL_ON')">手动遥控 (MANUAL)</button>
        <button class="b-reset" onclick="sendCmd('MANUAL_OFF')">退出遥控</button>
        <button class="b-reset" onclick="sendCmd('RESET')">复位清零 (RESET)</button>
        <button class="b-estop" onclick="sendCmd('ESTOP')">急停 (ESTOP)</button>
        <button class="b-start" onclick="sendCmd('ESTOP_CLEAR')">✅ 解除急停</button>
      </div>
      <div class="btns" style="align-items:center; padding:8px 10px; background:#0b1220; border:1px solid #334155; border-radius:8px;">
        <button id="logToggleBtn" class="b-manual" onclick="toggleTrackLog()">🔴 开始记录赛道日志</button>
        <button id="logDownloadBtn" class="b-reset" onclick="downloadTrackLog()" disabled>📥 下载最新日志 (CSV)</button>
        <span id="logStatusText" style="font-size:12px; color:#94a3b8;">日志: 未记录（20Hz 同步采样红外/PID/IMU/位姿）</span>
      </div>
      <div id="navHint" class="hint" style="margin:0 0 8px; color:#c4b5fd;">
        A* 导航：请先点击地图上方“标记目标点”，再在地图上单击目标位置。
      </div>
      <div class="pad">
        <button onpointerdown="holdVel(0,1,0)" onpointerup="stopVel()" onpointerleave="stopVel()">↖ 左移 (Q)</button>
        <button onpointerdown="holdVel(1,0,0)" onpointerup="stopVel()" onpointerleave="stopVel()">↑ 前进 (W)</button>
        <button onpointerdown="holdVel(0,-1,0)" onpointerup="stopVel()" onpointerleave="stopVel()">↗ 右移 (E)</button>
        <button onpointerdown="holdVel(0,0,1)" onpointerup="stopVel()" onpointerleave="stopVel()">↺ 左转 (A)</button>
        <button class="stop" onclick="stopVel()">■ 停车 (Space)</button>
        <button onpointerdown="holdVel(0,0,-1)" onpointerup="stopVel()" onpointerleave="stopVel()">↻ 右转 (D)</button>
        <div></div>
        <button onpointerdown="holdVel(-1,0,0)" onpointerup="stopVel()" onpointerleave="stopVel()">↓ 后退 (S)</button>
        <div></div>
      </div>
      <div class="sliders">
        <label><span>线速度上限 (vx / vy)</span><span id="linVal">0.20 m/s</span></label>
        <input id="linSlider" type="range" min="0.05" max="0.40" step="0.01" value="0.20"
               oninput="document.getElementById('linVal').textContent=Number(this.value).toFixed(2)+' m/s'" />
        <label><span>角速度上限 (wz)</span><span id="angVal">0.90 rad/s</span></label>
        <input id="angSlider" type="range" min="0.20" max="1.50" step="0.05" value="0.90"
               oninput="document.getElementById('angVal').textContent=Number(this.value).toFixed(2)+' rad/s'" />
      </div>
      <div class="hint">
        键盘支持：<b>W/S</b> 前进后退，<b>A/D</b> 左转右转，<b>Q/E</b> 麦轮横移，<b>Space</b> 停车。
      </div>
    </div>

    <div class="card">
      <h2><span>核心状态机 & 底盘输出</span><span id="fsmHealth" class="badge OFFLINE">OFFLINE</span></h2>
      <div class="row"><span class="muted">当前状态</span><b id="stState">-</b></div>
      <div class="row"><span class="muted">三色 LED</span><span id="stLed">-</span></div>
      <div class="row"><span class="muted">消杀进度</span><span id="stDisinfect">0 / 0</span></div>
      <div class="row"><span class="muted">倒计时 / 冷却</span><span id="stTimers">0.0s / 0.0s</span></div>
      <div class="row"><span class="muted">故障原因</span><span id="stFault" style="color:var(--red)">无</span></div>
      <hr style="border-color:var(--border);opacity:.4" />
      <div class="row"><span class="muted">底盘速度 (vx, vy, wz)</span><b id="stCmdVel">0.00, 0.00, 0.00</b></div>
    </div>

    <div class="card">
      <h2><span>4 路红外循迹 (ir_line_node)</span><span id="irHealth" class="badge OFFLINE">OFFLINE</span></h2>
      <div class="ir-bar" id="irBar">
        <div class="ir-bit ir-0">L2</div><div class="ir-bit ir-0">L1</div>
        <div class="ir-bit ir-0">R1</div><div class="ir-bit ir-0">R2</div>
      </div>
      <div class="row"><span class="muted">归一化偏差 err</span><b id="irErr">0.00</b></div>
      <div class="row"><span class="muted">路口 / 丢线</span><span id="irFlags">false / false</span></div>
      <div class="row"><span class="muted">读取模式 / 频率</span><span id="irMeta">-</span></div>
    </div>

    <div class="card">
      <h2><span>二维激光雷达 (lidar_node)</span><span id="lidarHealth" class="badge OFFLINE">OFFLINE</span></h2>
      <div class="row"><span class="muted">前向最小距离 / 角度</span><b id="lidarFront">9.99m / 0.0°</b></div>
      <div class="row"><span class="muted">左侧 / 右侧净空</span><span id="lidarSides">9.99m / 9.99m</span></div>
      <div class="row"><span class="muted">有效点数 / 减速 / 停车</span><span id="lidarMeta">0 / false / false</span></div>

      <h2 style="margin-top:14px"><span>超声波近距防撞急停 (ultrasonic_node)</span><span id="ultraHealth" class="badge OFFLINE">OFFLINE</span></h2>
      <div class="row"><span class="muted">实测距离</span><b id="ultraDist">9.99 m (0 mm)</b></div>
      <div class="row"><span class="muted">急停阈值 / 触发状态</span><b id="ultraFlags">0.10m / 正常</b></div>
    </div>

    <div class="card">
      <h2><span>激光+视觉轻量化校核 (perception_fusion)</span><span id="fusHealth" class="badge OFFLINE">OFFLINE</span></h2>
      <div class="row"><span class="muted">校核事件 (verified)</span><b id="fusEvent">NONE (false)</b></div>
      <div class="row"><span class="muted">目标距离 / 方位角</span><span id="fusTarget">9.99m / 0.0°</span></div>
      <div class="row"><span class="muted">左 / 前 / 右激光净空</span><b id="fusClear">9.99 / 9.99 / 9.99 m</b></div>
      <div class="hint">
        常规障碍物完全由二维激光雷达识别；视觉识别到色块后由雷达同方位测距校核距离，滤除远景杂色误报。
      </div>
    </div>

    <div class="card">
      <h2><span>视觉黑线 IPM & 标识识别</span><span id="laneHealth" class="badge OFFLINE">OFFLINE</span></h2>
      <div class="btns" style="margin-bottom:8px">
        <button class="b-start" onclick="sendGimbal('LINE')">⬇️ 云台低头 (巡线)</button>
        <button class="b-manual" onclick="sendGimbal('SCAN')">⬆️ 云台平视 (识别)</button>
        <button id="camModeBtn" class="b-reset" onclick="toggleCamMode()">切换画面: 黑线鸟瞰图</button>
      </div>
      <div class="row"><span class="muted">云台模式 / 就绪</span><b id="laneGimbal">-</b></div>
      <div class="row"><span class="muted">黑线形态 / 点数</span><b id="laneCurve">NONE / 0</b></div>
      <div class="row"><span class="muted">前瞻偏差 / 切线角</span><b id="laneGeom">0.0cm / 0.0°</b></div>
      <hr style="border-color:var(--border);opacity:.4" />
      <div class="row"><span class="muted">色块识别 (vision_marker)</span><span id="visHealth" class="badge OFFLINE">OFFLINE</span></div>
      <div class="row"><span class="muted">识别目标 / 方位角</span><span id="visType">NONE</span> <span id="visDetail" class="muted">0.0°</span></div>
      <div class="row"><span class="muted">视觉帧率</span><span id="visFps">0.0 FPS</span></div>
      <div style="margin-top:8px">
        <label style="font-size:13px"><input type="checkbox" id="camToggle" checked /> 开启实时调试画面 (2Hz)</label>
      </div>
      <img id="camImg" class="cam" alt="等待摄像头画面..." />
    </div>
  </div>

<script>
let holdTimer = null;
let curVec = [0, 0, 0];
let camMode = 'lane'; // 'lane' = IPM BEV, 'marker' = color marker

async function sendGimbal(mode) {
  await fetch('/api/gimbal', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({mode})
  }).catch(()=>{});
}

function toggleCamMode() {
  camMode = (camMode === 'lane') ? 'marker' : 'lane';
  document.getElementById('camModeBtn').textContent =
    camMode === 'lane' ? '切换画面: 黑线鸟瞰图' : '切换画面: 色块识别图';
}

function setBadge(id, health, hz) {
  const el = document.getElementById(id);
  el.className = 'badge ' + health;
  el.textContent = health + (hz !== undefined ? ` ${hz}Hz` : '');
}

async function sendCmd(cmd) {
  stopVel(false);
  await fetch('/api/cmd', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({cmd})
  }).catch(()=>{});
}

let trackLogActive = false;
function updateLogUi(lg) {
  if (!lg) return;
  trackLogActive = Boolean(lg.active);
  const tBtn = document.getElementById('logToggleBtn');
  const dBtn = document.getElementById('logDownloadBtn');
  const sTxt = document.getElementById('logStatusText');
  if (!tBtn || !dBtn || !sTxt) return;
  if (trackLogActive) {
    tBtn.textContent = '⏹ 停止记录日志';
    tBtn.className = 'b-estop';
    sTxt.style.color = '#fca5a5';
    sTxt.textContent = `● 录制中 ${Number(lg.duration_sec || 0).toFixed(1)}s (${lg.rows || 0} 行) | ${lg.filename || ''}`;
  } else {
    tBtn.textContent = '🔴 开始记录赛道日志';
    tBtn.className = 'b-manual';
    sTxt.style.color = lg.has_file ? '#86efac' : '#94a3b8';
    sTxt.textContent = lg.has_file
      ? `已保存 ${lg.filename} (${lg.rows || 0} 行, ${Number(lg.duration_sec || 0).toFixed(1)}s)`
      : '日志: 未记录（20Hz 同步采样红外/PID/IMU/位姿）';
  }
  dBtn.disabled = !lg.has_file;
}

async function toggleTrackLog() {
  const url = trackLogActive ? '/api/log/stop' : '/api/log/start';
  try {
    const res = await fetch(url, {method: 'POST'});
    const data = await res.json();
    if (data && data.log) updateLogUi(data.log);
  } catch (e) {}
}

function downloadTrackLog() {
  window.location.href = '/api/log/download?t=' + Date.now();
}

function sendTeleop(active, vx, vy, wz) {
  fetch('/api/teleop', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({active, linear_x:vx, linear_y:vy, angular_z:wz})
  }).catch(()=>{});
}

function holdVel(dx, dy, dz) {
  curVec = [dx, dy, dz];
  const push = () => {
    const lin = parseFloat(document.getElementById('linSlider').value);
    const ang = parseFloat(document.getElementById('angSlider').value);
    sendTeleop(true, curVec[0]*lin, curVec[1]*lin, curVec[2]*ang);
  };
  push();
  if (holdTimer) clearInterval(holdTimer);
  holdTimer = setInterval(push, 100);
}

function stopVel(sendZero = true) {
  if (holdTimer) { clearInterval(holdTimer); holdTimer = null; }
  curVec = [0, 0, 0];
  if (sendZero) sendTeleop(true, 0, 0, 0);
}

const keyMap = {
  'w':[1,0,0], 'arrowup':[1,0,0],
  's':[-1,0,0], 'arrowdown':[-1,0,0],
  'a':[0,0,1], 'arrowleft':[0,0,1],
  'd':[0,0,-1], 'arrowright':[0,0,-1],
  'q':[0,1,0], 'e':[0,-1,0]
};
let activeKey = null;
window.addEventListener('keydown', (e) => {
  const k = e.key.toLowerCase();
  if (k === ' ') { e.preventDefault(); stopVel(true); activeKey = null; return; }
  if (keyMap[k] && activeKey !== k) {
    e.preventDefault(); activeKey = k;
    holdVel(...keyMap[k]);
  }
});
window.addEventListener('keyup', (e) => {
  if (e.key.toLowerCase() === activeKey) { activeKey = null; stopVel(true); }
});

const ledColorCss = {GREEN:'#22c55e', YELLOW:'#f59e0b', RED:'#ef4444', BLUE:'#38bdf8', OFF:'#94a3b8'};

// ---------- 综合地图 Canvas 渲染器 ----------
const mapCanvas = document.getElementById('mapCanvas');
const ctx = mapCanvas.getContext('2d');
let mapScale = 110; // px per meter
let viewCenter = {x: 0, y: 0};
let dragging = false;
let dragStart = {x: 0, y: 0};
let pickGoalMode = false;
let pickZoneMode = false;
let latestMap = null;
let lastZonesSig = '';
let gridImg = null;
let gridImgSeq = -1;
let gridImgLoaded = false;

function zoomMap(factor) {
  mapScale = Math.max(25, Math.min(400, mapScale * factor));
  drawMap();
}

function resetView() {
  mapScale = 110;
  if (latestMap && latestMap.pose) {
    viewCenter.x = latestMap.pose.x || 0;
    viewCenter.y = latestMap.pose.y || 0;
  } else {
    viewCenter = {x: 0, y: 0};
  }
  drawMap();
}

async function sendNav(cmd, extra = {}) {
  stopVel(false);
  await fetch('/api/nav', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify(Object.assign({cmd}, extra))
  }).catch(()=>{});
}

function togglePickGoal() {
  if (pickZoneMode) togglePickZone();
  pickGoalMode = !pickGoalMode;
  const btn = document.getElementById('pickGoalBtn');
  btn.classList.toggle('active', pickGoalMode);
  btn.textContent = pickGoalMode ? '🎯 请在地图上点击位置...' : '🎯 标记目标点';
  mapCanvas.style.cursor = pickGoalMode ? 'crosshair' : 'grab';
}

function togglePickZone() {
  if (pickGoalMode) togglePickGoal();
  pickZoneMode = !pickZoneMode;
  const btn = document.getElementById('pickZoneBtn');
  btn.classList.toggle('active', pickZoneMode);
  btn.textContent = pickZoneMode ? '📍 请在地图上点击消杀区...' : '📍 标记消杀区';
  mapCanvas.style.cursor = pickZoneMode ? 'crosshair' : 'grab';
}

async function addZoneAt(wx, wy) {
  await fetch('/api/map/cmd', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({cmd: 'ADD_MARKER', x: Number(wx.toFixed(3)), y: Number(wy.toFixed(3)), type: 'DISINFECT', color: 'RED'})
  }).catch(()=>{});
}

async function deleteZone(id) {
  await fetch('/api/map/cmd', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({cmd: 'DELETE_MARKER', id: Number(id)})
  }).catch(()=>{});
}

async function gotoZone(id) {
  if (!latestMap || !latestMap.markers) return;
  const mk = latestMap.markers.find((m) => Number(m.id) === Number(id));
  if (!mk) return;
  const tx = (mk.nav_x !== undefined && mk.nav_x !== null) ? Number(mk.nav_x) : Number(mk.x);
  const ty = (mk.nav_y !== undefined && mk.nav_y !== null) ? Number(mk.nav_y) : Number(mk.y);
  const autoChk = document.getElementById('autoDisinfectChk');
  const autoDis = Boolean(autoChk && autoChk.checked && mk.type !== 'FINISH');
  await sendNav('GOTO', {
    x: Number(tx.toFixed(3)),
    y: Number(ty.toFixed(3)),
    label: mk.label || `消杀区#${mk.id}`,
    marker_id: mk.id,
    color: mk.color || '',
    auto_disinfect: autoDis,
  });
}

const zoneDotCss = {RED:'#ef4444', BLUE:'#38bdf8', GREEN:'#22c55e'};
const zoneStatusCn = {PENDING:'待消杀', DISINFECTING:'消杀中', DONE:'已消杀'};

function renderZoneButtons(markers, nav) {
  const box = document.getElementById('zoneButtons');
  if (!box) return;
  const activeMid = (nav && nav.active && nav.marker_id !== undefined && nav.marker_id !== null) ? Number(nav.marker_id) : -1;
  const remDist = (nav && nav.active) ? Number(nav.dist_to_goal_m || 0).toFixed(2) : '';
  const sig = JSON.stringify({markers: markers || [], activeMid, remDist});
  if (sig === lastZonesSig) return;
  lastZonesSig = sig;

  if (!markers || markers.length === 0) {
    box.innerHTML = '<span class="muted" style="font-size:12px;">暂未标记消杀区域：小车巡线识别红/蓝/绿球后将自动在 SLAM 地图上标记坐标并生成直通按钮，也可点击上方“📍 标记消杀区”手动添加。</span>';
    return;
  }
  box.innerHTML = markers.map((mk) => {
    const dot = zoneDotCss[(mk.color || '').toUpperCase()] || (mk.type === 'FINISH' ? '#22c55e' : '#38bdf8');
    const stTxt = mk.type === 'FINISH' ? (mk.status === 'DONE' ? '已完工' : '终点') : (zoneStatusCn[mk.status] || mk.status || '待消杀');
    const isRunning = Number(mk.id) === activeMid;
    const navX = (mk.nav_x !== undefined && mk.nav_x !== null) ? Number(mk.nav_x) : Number(mk.x);
    const navY = (mk.nav_y !== undefined && mk.nav_y !== null) ? Number(mk.nav_y) : Number(mk.y);
    const label = mk.label || (mk.type === 'FINISH' ? '终点区' : `消杀区#${mk.id}`);
    const btnTxt = isRunning ? `🧭 导航中 (${remDist}m)` : '🚀 直通';
    return `<div class="zone-chip ${isRunning ? 'nav-active' : ''}">
      <span class="zone-dot" style="background:${dot}"></span>
      <div class="zone-info">
        <b>${label} <span style="font-weight:400;color:#94a3b8">[${stTxt}]</span></b>
        <span class="zone-coord">球:(${Number(mk.x).toFixed(2)}, ${Number(mk.y).toFixed(2)}) | 泊:(${navX.toFixed(2)}, ${navY.toFixed(2)})</span>
      </div>
      <button class="b-goto ${isRunning ? 'running' : ''}" onclick="gotoZone(${mk.id})">${btnTxt}</button>
      <button class="b-del" title="删除该标记" onclick="deleteZone(${mk.id})">×</button>
    </div>`;
  }).join('');
}

async function clearMapTracks() {
  await fetch('/api/map/cmd', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({cmd: 'CLEAR'})
  }).catch(()=>{});
  await sendNav('CLEAR');
}

let slamResetBusy = false;
async function resetSlamMap() {
  if (slamResetBusy) return;
  slamResetBusy = true;
  const btn = document.getElementById('resetSlamBtn');
  if (btn) btn.disabled = true;
  gridImg = null;
  gridImgLoaded = false;
  gridImgSeq = -1;
  document.getElementById('mapMeta').textContent = '正在重启 SLAM 重新建图，请稍候 2~3 秒...';
  try {
    await fetch('/api/map/cmd', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({cmd: 'RESET_SLAM'})
    }).catch(()=>{});
    await sendNav('CLEAR');
  } finally {
    setTimeout(() => {
      slamResetBusy = false;
      if (btn) btn.disabled = false;
    }, 3500);
  }
}

function exportMapPng() {
  const a = document.createElement('a');
  a.download = `mentorpi_map_${new Date().toISOString().replace(/[:.]/g,'-')}.png`;
  a.href = mapCanvas.toDataURL('image/png');
  a.click();
}

mapCanvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  zoomMap(e.deltaY < 0 ? 1.15 : 0.87);
});
mapCanvas.addEventListener('pointerdown', (e) => {
  if (pickGoalMode || pickZoneMode) {
    const rect = mapCanvas.getBoundingClientRect();
    const cx = (e.clientX - rect.left) * (mapCanvas.width / rect.width);
    const cy = (e.clientY - rect.top) * (mapCanvas.height / rect.height);
    const wx = viewCenter.x + (cx - mapCanvas.width * 0.5) / mapScale;
    const wy = viewCenter.y - (cy - mapCanvas.height * 0.5) / mapScale;
    if (pickGoalMode) {
      sendNav('SET_GOAL', {x: Number(wx.toFixed(3)), y: Number(wy.toFixed(3))});
      togglePickGoal();
    } else if (pickZoneMode) {
      addZoneAt(wx, wy);
      togglePickZone();
    }
    return;
  }
  dragging = true;
  dragStart = {x: e.clientX, y: e.clientY};
  document.getElementById('followRobot').checked = false;
});
window.addEventListener('pointermove', (e) => {
  if (!dragging) return;
  const dx = e.clientX - dragStart.x;
  const dy = e.clientY - dragStart.y;
  dragStart = {x: e.clientX, y: e.clientY};
  viewCenter.x -= dx / mapScale;
  viewCenter.y += dy / mapScale;
  drawMap();
});
window.addEventListener('pointerup', () => { dragging = false; });

function w2c(wx, wy) {
  return [
    mapCanvas.width * 0.5 + (wx - viewCenter.x) * mapScale,
    mapCanvas.height * 0.5 - (wy - viewCenter.y) * mapScale
  ];
}

function drawMap() {
  const W = mapCanvas.width, H = mapCanvas.height;
  ctx.fillStyle = '#0b1220';
  ctx.fillRect(0, 0, W, H);

  if (!latestMap) {
    ctx.fillStyle = '#64748b';
    ctx.font = '14px sans-serif';
    ctx.fillText('等待综合地图节点 (/semantic_map/state) 数据...', 20, 32);
    return;
  }

  const pose = latestMap.pose || {x:0, y:0, yaw_deg:0, led:'OFF'};
  if (document.getElementById('followRobot').checked) {
    viewCenter.x = pose.x || 0;
    viewCenter.y = pose.y || 0;
  }

  // 1) SLAM 栅格底图（双缓冲，刷新时不闪黑）
  const g = latestMap.grid;
  if (g && gridImg && gridImgLoaded && g.width > 0 && g.height > 0) {
    const left = g.origin_x;
    const top = g.origin_y + g.height * g.resolution;
    const [cx, cy] = w2c(left, top);
    const dw = g.width * g.resolution * mapScale;
    const dh = g.height * g.resolution * mapScale;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(gridImg, cx, cy, dw, dh);
  }

  // 2) 1米世界坐标网格
  ctx.strokeStyle = 'rgba(148,163,184,0.16)';
  ctx.lineWidth = 1;
  const minX = Math.floor(viewCenter.x - W / (2 * mapScale));
  const maxX = Math.ceil(viewCenter.x + W / (2 * mapScale));
  const minY = Math.floor(viewCenter.y - H / (2 * mapScale));
  const maxY = Math.ceil(viewCenter.y + H / (2 * mapScale));
  ctx.beginPath();
  for (let gx = minX; gx <= maxX; gx++) {
    const [px] = w2c(gx, 0);
    ctx.moveTo(px, 0); ctx.lineTo(px, H);
  }
  for (let gy = minY; gy <= maxY; gy++) {
    const [, py] = w2c(0, gy);
    ctx.moveTo(0, py); ctx.lineTo(W, py);
  }
  ctx.stroke();

  // 原点十字
  const [ox, oy] = w2c(0, 0);
  ctx.strokeStyle = 'rgba(56,189,248,0.45)';
  ctx.beginPath();
  ctx.moveTo(ox - 8, oy); ctx.lineTo(ox + 8, oy);
  ctx.moveTo(ox, oy - 8); ctx.lineTo(ox, oy + 8);
  ctx.stroke();

  // 3) 小车历史轨迹（细虚线）
  const rpath = latestMap.robot_path || [];
  if (rpath.length > 1) {
    ctx.strokeStyle = 'rgba(56,189,248,0.45)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    rpath.forEach((p, idx) => {
      const [px, py] = w2c(p[0], p[1]);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // 4) 红外识别黑线轨迹（亮青外框 + 黑实线；丢线点橙红标出）
  const lpts = latestMap.line_pts || [];
  if (lpts.length > 1) {
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (let pass = 0; pass < 2; pass++) {
      ctx.strokeStyle = pass === 0 ? '#38bdf8' : '#090d16';
      ctx.lineWidth = pass === 0 ? 7 : 4;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < lpts.length; i++) {
        const [wx, wy, onLine] = lpts[i];
        if (!onLine) { started = false; continue; }
        const [px, py] = w2c(wx, wy);
        if (!started) { ctx.moveTo(px, py); started = true; }
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    ctx.fillStyle = '#fb923c';
    for (let i = 0; i < lpts.length; i++) {
      if (!lpts[i][2]) {
        const [px, py] = w2c(lpts[i][0], lpts[i][1]);
        ctx.beginPath(); ctx.arc(px, py, 3.5, 0, Math.PI * 2); ctx.fill();
      }
    }
  }

  // 4.5) 视觉 + 红外融合净化全局【道路走廊 + 单像素骨架黑线 + 丁字/十字路口】
  const vSegs = latestMap.lane_segments || [];
  const vLane = latestMap.vision_lane_pts || [];
  if (vSegs.length > 0) {
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    // 第一遍：平滑连续半透明道路走廊（约 14cm 宽，不再用散点圆团放大噪点）
    ctx.strokeStyle = 'rgba(16, 185, 129, 0.20)';
    ctx.lineWidth = Math.max(8, 0.14 * mapScale);
    ctx.beginPath();
    for (let s = 0; s < vSegs.length; s++) {
      const seg = vSegs[s];
      if (!seg || seg.length < 2) continue;
      for (let i = 0; i < seg.length; i++) {
        const [px, py] = w2c(seg[i][0], seg[i][1]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
    }
    ctx.stroke();

    // 第二遍：青色描边 + 细锐深黑线芯（真实 1.5~2cm 胶带质感）
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.88)';
    ctx.lineWidth = Math.max(3.5, 0.026 * mapScale);
    ctx.stroke();
    ctx.strokeStyle = '#090d16';
    ctx.lineWidth = Math.max(1.8, 0.014 * mapScale);
    ctx.stroke();
    ctx.restore();
  } else if (vLane.length > 0) {
    const outerPx = Math.max(3.5, Math.ceil(0.024 * mapScale));
    const innerPx = Math.max(1.8, Math.ceil(0.014 * mapScale));
    for (let i = 0; i < vLane.length; i++) {
      const [wx, wy, conf] = vLane[i];
      const [px, py] = w2c(wx, wy);
      ctx.fillStyle = `rgba(6, 182, 212, ${Math.max(0.45, Math.min(0.95, conf || 0.8))})`;
      ctx.fillRect(px - outerPx / 2, py - outerPx / 2, outerPx, outerPx);
      ctx.fillStyle = '#090d16';
      ctx.fillRect(px - innerPx / 2, py - innerPx / 2, innerPx, innerPx);
    }
  }
  // 4.6) 识别到的道路语义路口（丁字路口 T / 十字路口 +）
  const vJuncs = latestMap.lane_junctions || [];
  for (let i = 0; i < vJuncs.length; i++) {
    const jk = vJuncs[i];
    const [px, py] = w2c(jk.x, jk.y);
    const isCross = jk.type === 'CROSSROAD';
    ctx.save();
    ctx.fillStyle = isCross ? '#a855f7' : '#f59e0b';
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(px, py, 7.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 10px sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(isCross ? '+' : 'T', px, py + 0.5);
    ctx.restore();
  }
  // 当前帧实时视觉识别黑线（高亮荧光绿细点）
  const vLive = latestMap.vision_lane_live || [];
  if (vLive.length > 0) {
    ctx.save();
    ctx.fillStyle = '#34d399';
    for (let i = 0; i < vLive.length; i++) {
      const [px, py] = w2c(vLive[i][0], vLive[i][1]);
      ctx.beginPath(); ctx.arc(px, py, 2.2, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
  }

  // 5) 当前帧激光雷达障碍物点云
  const spts = latestMap.scan_pts || [];
  ctx.fillStyle = '#facc15';
  for (let i = 0; i < spts.length; i++) {
    const [px, py] = w2c(spts[i][0], spts[i][1]);
    ctx.fillRect(px - 2, py - 2, 4, 4);
  }

  // 6) 消杀点 & 终点语义地标（区分红/蓝/绿球颜色 + 停靠泊位虚线 + SLAM 坐标标注）
  const markers = latestMap.markers || [];
  markers.forEach((mk) => {
    const [px, py] = w2c(mk.x, mk.y);
    const colorU = (mk.color || '').toUpperCase();
    const fillCol = zoneDotCss[colorU] || (mk.type === 'FINISH' ? '#22c55e' : (mk.status === 'DONE' ? '#22c55e' : '#38bdf8'));
    ctx.save();
    // 若停靠泊位与球位置不同，画出轻量泊位指示
    if (mk.nav_x !== undefined && mk.nav_y !== undefined) {
      const distDock = Math.hypot(mk.nav_x - mk.x, mk.nav_y - mk.y);
      if (distDock > 0.04) {
        const [nx, ny] = w2c(mk.nav_x, mk.nav_y);
        ctx.strokeStyle = 'rgba(226,232,240,0.45)';
        ctx.lineWidth = 1.2;
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(nx, ny); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = 'rgba(226,232,240,0.75)';
        ctx.beginPath(); ctx.arc(nx, ny, 3.2, 0, Math.PI * 2); ctx.fill();
      }
    }
    if (mk.status === 'DISINFECTING') {
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(px, py, 14, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.fillStyle = fillCol;
    if (mk.type === 'FINISH') {
      ctx.beginPath();
      ctx.moveTo(px, py - 9); ctx.lineTo(px + 9, py);
      ctx.lineTo(px, py + 9); ctx.lineTo(px - 9, py);
      ctx.closePath(); ctx.fill();
    } else {
      ctx.beginPath(); ctx.arc(px, py, 8.5, 0, Math.PI * 2); ctx.fill();
    }
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.8; ctx.stroke();
    if (mk.status === 'DONE') {
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 10px sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('✓', px, py + 0.5);
    }
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    const baseLabel = mk.label || (mk.type === 'FINISH' ? '终点区' : `消杀区#${mk.id}`);
    const tag = `${mk.status === 'DONE' ? '✓' : ''}${baseLabel} (${Number(mk.x).toFixed(2)},${Number(mk.y).toFixed(2)})`;
    ctx.font = 'bold 11px sans-serif';
    const tw = ctx.measureText(tag).width;
    ctx.fillStyle = 'rgba(15,23,42,0.78)';
    ctx.fillRect(px + 10, py - 9, tw + 8, 16);
    ctx.fillStyle = '#f8fafc';
    ctx.fillText(tag, px + 14, py + 3);
    ctx.restore();
  });

  // 6.5) A* 规划路径与目标点
  const nav = latestMap.nav || {};
  const navPath = nav.path || [];
  if (navPath.length > 1) {
    ctx.strokeStyle = '#22c55e';
    ctx.lineWidth = 3.5;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    navPath.forEach((p, idx) => {
      const [px, py] = w2c(p[0], p[1]);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }
  if (nav.goal) {
    const [gx, gy] = w2c(nav.goal.x, nav.goal.y);
    ctx.save();
    ctx.strokeStyle = '#f43f5e';
    ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(gx, gy, 11, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = '#f43f5e';
    ctx.beginPath(); ctx.arc(gx, gy, 4.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#fecdd3';
    ctx.font = 'bold 12px sans-serif';
    ctx.fillText(`GOAL (${nav.goal.x.toFixed(2)}, ${nav.goal.y.toFixed(2)})`, gx + 14, gy + 4);
    ctx.restore();
  }

  // 7) 小车实时位姿箭头（与三色 LED 同步）
  const [rx, ry] = w2c(pose.x || 0, pose.y || 0);
  const yawRad = -(pose.yaw_deg || 0) * Math.PI / 180.0;
  ctx.save();
  ctx.translate(rx, ry);
  ctx.rotate(yawRad);
  ctx.fillStyle = ledColorCss[pose.led] || '#38bdf8';
  ctx.strokeStyle = '#ffffff';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(14, 0);
  ctx.lineTo(-10, -9);
  ctx.lineTo(-6, 0);
  ctx.lineTo(-10, 9);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.restore();

  // 比例尺
  ctx.fillStyle = 'rgba(15,23,42,0.75)';
  ctx.fillRect(10, H - 30, 120, 22);
  ctx.strokeStyle = '#e2e8f0'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(18, H - 16); ctx.lineTo(18 + mapScale * 0.5, H - 16); ctx.stroke();
  ctx.fillStyle = '#e2e8f0'; ctx.font = '11px sans-serif';
  ctx.fillText('0.5 m', 22 + mapScale * 0.5, H - 13);
}

async function pollMap() {
  try {
    const res = await fetch('/api/map');
    if (!res.ok) return;
    const data = await res.json();
    if (!data || !data.pose) return;
    latestMap = data;
    if (data.grid && data.grid_png_b64) {
      if (data.grid.seq !== gridImgSeq) {
        const nextSeq = data.grid.seq;
        const nextImg = new Image();
        nextImg.onload = () => {
          gridImg = nextImg;
          gridImgSeq = nextSeq;
          gridImgLoaded = true;
          drawMap();
        };
        nextImg.src = 'data:image/png;base64,' + data.grid_png_b64;
      }
    } else {
      gridImg = null;
      gridImgLoaded = false;
    }
    const p = data.pose;
    const slamTag = data.slam_ready ? 'SLAM已建图' : '等待SLAM(/map)';
    const gCells = (data.vision_lane_pts || []).length;
    const gJuncs = (data.lane_junctions || []).length;
    document.getElementById('mapMeta').textContent =
      `坐标系:${data.frame} (${slamTag}) | 位姿:(${p.x.toFixed(2)}, ${p.y.toFixed(2)}, ${p.yaw_deg.toFixed(1)}°) | 净化骨架点:${gCells} | 路口:${gJuncs}`;
    const nav = data.nav || {};
    if (nav.message) {
      const distTxt = nav.goal ? ` | 距目标 ${Number(nav.dist_to_goal_m || 0).toFixed(2)}m` : '';
      document.getElementById('navHint').textContent = `A* 导航 [${nav.status || 'IDLE'}]: ${nav.message}${distTxt}`;
    }
    renderZoneButtons(data.markers || [], nav);
    drawMap();
  } catch (e) {}
}

async function pollStatus() {
  try {
    const res = await fetch('/api/status');
    const st = await res.json();
    setBadge('connBadge', 'ONLINE');
    if (st.log) updateLogUi(st.log);
    const m = st.modules;
    setBadge('fsmHealth', m.fsm.health, m.fsm.hz);
    setBadge('irHealth', m.ir.health, m.ir.hz);
    setBadge('lidarHealth', m.lidar.health, m.lidar.hz);
    setBadge('ultraHealth', m.ultrasonic.health, m.ultrasonic.hz);
    setBadge('fusHealth', m.fusion.health, m.fusion.hz);
    setBadge('visHealth', m.vision.health, m.vision.hz);
    if (m.vision_lane) setBadge('laneHealth', m.vision_lane.health, m.vision_lane.hz);
    setBadge('mapHealth', m.semantic_map.health, m.semantic_map.hz);

    const fsm = m.fsm.data || {};
    document.getElementById('stState').textContent = fsm.state || '-';
    document.getElementById('fsmStateTag').textContent = fsm.state || '-';
    const led = fsm.led || 'OFF';
    document.getElementById('stLed').innerHTML =
      `<span class="led-dot" style="background:${ledColorCss[led]||'#64748b'}"></span><b>${led}</b>`;
    document.getElementById('stDisinfect').textContent =
      `${fsm.disinfect_done ?? 0} / ${fsm.disinfect_goal ?? 0}`;
    document.getElementById('stTimers').textContent =
      `${(fsm.disinfect_remain_sec ?? 0).toFixed(1)}s / ${(fsm.cooldown_remain_sec ?? 0).toFixed(1)}s`;
    document.getElementById('stFault').textContent = fsm.fault_reason || '无';

    const cmd = m.cmd_vel.data || {};
    document.getElementById('stCmdVel').textContent =
      `${(cmd.linear_x ?? 0).toFixed(2)}, ${(cmd.linear_y ?? 0).toFixed(2)}, ${(cmd.angular_z ?? 0).toFixed(2)}`;

    const ir = m.ir.data || {};
    const bits = String(ir.bits || '0000');
    const labels = ['L2','L1','R1','R2'];
    document.getElementById('irBar').innerHTML = labels.map((lb, i) =>
      `<div class="ir-bit ${bits[i]==='1'?'ir-1':'ir-0'}">${lb}</div>`
    ).join('');
    document.getElementById('irErr').textContent = Number(ir.err ?? 0).toFixed(2);
    document.getElementById('irFlags').textContent = `${ir.is_cross ?? false} / ${ir.is_lost ?? false}`;
    document.getElementById('irMeta').textContent = `${ir.mode || '-'} / ${m.ir.hz}Hz`;

    const lid = m.lidar.data || {};
    document.getElementById('lidarFront').textContent =
      `${Number(lid.front_min_dist_m ?? 9.99).toFixed(2)}m / ${Number(lid.front_angle_deg ?? 0).toFixed(1)}°`;
    document.getElementById('lidarSides').textContent =
      `${Number(lid.left_min_dist_m ?? 9.99).toFixed(2)}m / ${Number(lid.right_min_dist_m ?? 9.99).toFixed(2)}m`;
    document.getElementById('lidarMeta').textContent =
      `${lid.valid_points ?? 0} / ${lid.obs_slow ?? false} / ${lid.obs_stop ?? false}`;

    const ult = m.ultrasonic.data || {};
    document.getElementById('ultraDist').textContent =
      `${Number(ult.dist_m ?? 9.99).toFixed(3)} m (${ult.dist_mm ?? 0} mm)`;
    const uTriggered = Boolean(ult.estop_triggered);
    const uEl = document.getElementById('ultraFlags');
    uEl.textContent = `${Number(ult.estop_dist_m ?? 0.10).toFixed(2)}m / ${uTriggered ? '⚠ 已触发急停' : '正常'}`;
    uEl.style.color = uTriggered ? 'var(--red)' : 'var(--green)';

    const fus = m.fusion.data || {};
    document.getElementById('fusEvent').textContent = `${fus.event_type || 'NONE'} (${fus.verified ?? false})`;
    document.getElementById('fusTarget').textContent =
      `${Number(fus.dist_m ?? 9.99).toFixed(2)}m / ${Number(fus.angle_deg ?? 0).toFixed(1)}°`;
    document.getElementById('fusClear').textContent =
      `${Number(fus.left_min_dist_m ?? 9.99).toFixed(2)} / ${Number(fus.front_min_dist_m ?? 9.99).toFixed(2)} / ${Number(fus.right_min_dist_m ?? 9.99).toFixed(2)} m`;

    const vis = m.vision.data || {};
    document.getElementById('visType').textContent = vis.marker_type || 'NONE';
    document.getElementById('visDetail').textContent =
      `${Number(vis.angle_deg ?? 0).toFixed(1)}° / ${vis.area ?? 0} / ${Number(vis.conf ?? 0).toFixed(2)}`;
    document.getElementById('visFps').textContent = `${Number(vis.fps ?? 0).toFixed(1)} FPS`;

    const vl = (m.vision_lane && m.vision_lane.data) || {};
    document.getElementById('laneGimbal').textContent =
      `${vl.gimbal_mode || '-'} (${vl.gimbal_ready ? '就绪' : '暂停'})`;
    document.getElementById('laneCurve').textContent =
      `${vl.curve_type || 'NONE'} / ${vl.point_count ?? 0} pts`;
    document.getElementById('laneGeom').textContent =
      `${(Number(vl.lookahead_err_m ?? 0) * 100).toFixed(1)}cm / ${Number(vl.heading_deg ?? 0).toFixed(1)}°`;
  } catch (e) {
    setBadge('connBadge', 'OFFLINE');
  }
}

setInterval(pollStatus, 250);
setInterval(pollMap, 300);
setInterval(() => {
  if (document.getElementById('camToggle').checked) {
    const ep = camMode === 'lane' ? '/api/lane_frame.jpg' : '/api/frame.jpg';
    document.getElementById('camImg').src = ep + '?t=' + Date.now();
  }
}, 500);
pollStatus();
pollMap();
</script>
</body>
</html>
"""


class HostControlNode(Node):
    """上位机 HTTP 遥控与信息读取桥接节点。"""

    def __init__(self) -> None:
        super().__init__('host_control_node')

        self.declare_parameter('listen_host', '0.0.0.0')
        self.declare_parameter('listen_port', 8088)
        self.declare_parameter('max_linear_x', 0.40)
        self.declare_parameter('max_linear_y', 0.30)
        self.declare_parameter('max_angular_z', 1.50)
        self.declare_parameter('stale_timeout_sec', 1.0)
        self.declare_parameter('track_log_dir', 'docs/data')

        self.listen_host = str(self.get_parameter('listen_host').value)
        self.listen_port = int(self.get_parameter('listen_port').value)
        self.max_vx = float(self.get_parameter('max_linear_x').value)
        self.max_vy = float(self.get_parameter('max_linear_y').value)
        self.max_wz = float(self.get_parameter('max_angular_z').value)
        self.stale_timeout = float(self.get_parameter('stale_timeout_sec').value)
        self.track_log_dir = str(self.get_parameter('track_log_dir').value)

        self._lock = threading.Lock()
        self._log_lock = threading.RLock()
        self._log_active = False
        self._log_fp: Optional[Any] = None
        self._log_writer: Optional[csv.DictWriter] = None
        self._log_path: str = ''
        self._log_filename: str = ''
        self._log_start_mono: float = 0.0
        self._log_duration_sec: float = 0.0
        self._log_rows: int = 0
        self._latest_imu_gz: float = 0.0
        self._latest_raw_ir_mask: int = -1
        self._slam_restart_lock = threading.Lock()
        self._last_slam_restart_ts = 0.0
        self._trackers: Dict[str, _StreamTracker] = {
            'fsm': _StreamTracker(),
            'ir': _StreamTracker(),
            'lidar': _StreamTracker(),
            'ultrasonic': _StreamTracker(),
            'vision': _StreamTracker(),
            'vision_lane': _StreamTracker(),
            'fusion': _StreamTracker(),
            'semantic_map': _StreamTracker(),
            'cmd_vel': _StreamTracker(),
        }
        self._latest_map: Dict[str, Any] = {}
        self._latest_jpeg: Optional[bytes] = None
        self._latest_lane_jpeg: Optional[bytes] = None
        self._bridge = CvBridge() if HAS_CV and CvBridge is not None else None

        # 发布器：统一交给 mission_fsm_node / vision_lane_node 仲裁
        self.fsm_cmd_pub = self.create_publisher(String, TOPIC_FSM_CMD, 10)
        self.manual_cmd_pub = self.create_publisher(String, TOPIC_MANUAL_CMD, 10)
        self.map_cmd_pub = self.create_publisher(String, TOPIC_SEMANTIC_MAP_CMD, 10)
        self.nav_cmd_pub = self.create_publisher(String, TOPIC_NAV_CMD, 10)
        self.gimbal_cmd_pub = self.create_publisher(String, TOPIC_GIMBAL_CMD, 10)

        # 订阅全车状态
        self.create_subscription(String, TOPIC_FSM_STATE, self._on_fsm_state, 10)
        self.create_subscription(String, TOPIC_IR_LINE_STATE, self._make_json_cb('ir'), 10)
        self.create_subscription(String, TOPIC_LIDAR_STATE, self._make_json_cb('lidar'), 10)
        self.create_subscription(String, TOPIC_ULTRASONIC_STATE, self._make_json_cb('ultrasonic'), 10)
        self.create_subscription(String, TOPIC_VISION_MARKER, self._make_json_cb('vision'), 10)
        self.create_subscription(String, TOPIC_VISION_LANE, self._make_json_cb('vision_lane'), 10)
        self.create_subscription(String, TOPIC_FUSION_EVENT, self._make_json_cb('fusion'), 10)
        self.create_subscription(String, TOPIC_SEMANTIC_MAP, self._on_semantic_map, 5)
        self.create_subscription(Twist, TOPIC_CMD_VEL, self._on_cmd_vel, 10)
        self.create_subscription(UInt8, TOPIC_IR_HARDWARE, self._on_raw_ir, qos_profile_sensor_data)
        self.create_subscription(Imu, '/imu', self._on_imu, qos_profile_sensor_data)
        if self._bridge is not None:
            self.create_subscription(Image, TOPIC_VISION_DEBUG_IMG, self._on_debug_img, 2)
            self.create_subscription(Image, TOPIC_VISION_LANE_IMG, self._on_lane_debug_img, 2)

        self._httpd = self._start_http_server()
        self.get_logger().info(
            f'host_control_node 已启动 | 上位机访问地址: http://{self.listen_host}:{self.listen_port}/'
        )

    def _make_json_cb(self, key: str):
        def _cb(msg: String) -> None:
            data = loads_json(msg.data)
            if data:
                with self._lock:
                    self._trackers[key].update(data, time.time())

        return _cb

    def _on_raw_ir(self, msg: UInt8) -> None:
        self._latest_raw_ir_mask = int(msg.data) & 0x0F

    def _on_imu(self, msg: Imu) -> None:
        self._latest_imu_gz = float(msg.angular_velocity.z)

    def _on_fsm_state(self, msg: String) -> None:
        data = loads_json(msg.data)
        if not data:
            return
        now = time.time()
        with self._lock:
            self._trackers['fsm'].update(data, now)
            if not self._log_active:
                return
            ir_d = dict(self._trackers['ir'].data)
            lid_d = dict(self._trackers['lidar'].data)
            ult_d = dict(self._trackers['ultrasonic'].data)
            vl_d = dict(self._trackers['vision_lane'].data)
            pose_d = dict(self._latest_map.get('pose', {})) if self._latest_map else {}

        with self._log_lock:
            if not self._log_active or self._log_writer is None or self._log_fp is None:
                return
            elapsed = max(0.0, time.monotonic() - self._log_start_mono)
            self._log_duration_sec = elapsed
            row = {
                'elapsed_sec': round(elapsed, 3),
                'wall_ts': round(now, 3),
                'state': data.get('state', ''),
                'led': data.get('led', ''),
                'fault_reason': data.get('fault_reason', ''),
                'cmd_vx': data.get('linear_x', 0.0),
                'cmd_vy': data.get('linear_y', 0.0),
                'cmd_wz': data.get('angular_z', 0.0),
                'imu_gz': round(self._latest_imu_gz, 4),
                'pose_x': pose_d.get('x', ''),
                'pose_y': pose_d.get('y', ''),
                'pose_yaw_deg': pose_d.get('yaw_deg', ''),
                'raw_ir_mask': self._latest_raw_ir_mask if self._latest_raw_ir_mask >= 0 else '',
                'ir_raw_seq': ir_d.get('raw_seq', ''),
                'ir_hw_age_ms': ir_d.get('hw_age_ms', ''),
                'ir_bits': ir_d.get('bits', data.get('ir_bits', '')),
                'ir_err': ir_d.get('err', data.get('err', '')),
                'ir_is_cross': ir_d.get('is_cross', ''),
                'ir_is_lost': ir_d.get('is_lost', ''),
                'ir_last_valid_bits': ir_d.get('last_valid_bits', ''),
                'ir_last_valid_err': ir_d.get('last_valid_err', ''),
                'lidar_front_m': lid_d.get('front_min_dist_m', ''),
                'ultra_m': ult_d.get('dist_m', ''),
                'fusion_event': data.get('fusion_event', ''),
                'vis_detected': vl_d.get('detected', ''),
                'vis_err_m': vl_d.get('lookahead_err_m', ''),
                'vis_hdg_deg': vl_d.get('heading_deg', ''),
                'vis_curve': vl_d.get('curve_type', ''),
            }
            try:
                self._log_writer.writerow(row)
                self._log_rows += 1
                if self._log_rows % 20 == 0:
                    self._log_fp.flush()
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(f'写入赛道日志失败: {exc}')

    def get_log_status(self) -> Dict[str, Any]:
        with self._log_lock:
            dur = (
                max(0.0, time.monotonic() - self._log_start_mono)
                if self._log_active
                else self._log_duration_sec
            )
            has_file = bool(self._log_path and os.path.isfile(self._log_path))
            return {
                'active': self._log_active,
                'filename': self._log_filename,
                'rows': self._log_rows,
                'duration_sec': round(dur, 1),
                'has_file': has_file,
            }

    def start_track_log(self) -> Dict[str, Any]:
        with self._log_lock:
            if not self._log_active:
                os.makedirs(self.track_log_dir, exist_ok=True)
                fname = f"track_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                fpath = os.path.join(self.track_log_dir, fname)
                self._log_fp = open(fpath, 'w', newline='', encoding='utf-8')
                self._log_writer = csv.DictWriter(self._log_fp, fieldnames=LOG_CSV_FIELDS)
                self._log_writer.writeheader()
                self._log_fp.flush()
                self._log_path = fpath
                self._log_filename = fname
                self._log_start_mono = time.monotonic()
                self._log_duration_sec = 0.0
                self._log_rows = 0
                self._log_active = True
                self.get_logger().info(f'[上位机日志] 开始记录赛道日志: {fpath}')
        return self.get_log_status()

    def stop_track_log(self) -> Dict[str, Any]:
        with self._log_lock:
            if self._log_active:
                self._log_duration_sec = max(0.0, time.monotonic() - self._log_start_mono)
                self._log_active = False
            if self._log_fp is not None:
                try:
                    self._log_fp.flush()
                    self._log_fp.close()
                except Exception:  # noqa: BLE001
                    pass
                self._log_fp = None
                self._log_writer = None
            self.get_logger().info(
                f'[上位机日志] 已停止记录: {self._log_filename} ({self._log_rows} 行, {self._log_duration_sec:.1f}s)'
            )
        return self.get_log_status()

    def read_latest_log_bytes(self) -> Tuple[Optional[str], Optional[bytes]]:
        with self._log_lock:
            if self._log_fp is not None:
                try:
                    self._log_fp.flush()
                except Exception:  # noqa: BLE001
                    pass
            fpath = self._log_path
            fname = self._log_filename
        if not fpath or not os.path.isfile(fpath):
            return None, None
        try:
            with open(fpath, 'rb') as fp:
                return fname, fp.read()
        except OSError:
            return None, None

    def _on_semantic_map(self, msg: String) -> None:
        data = loads_json(msg.data)
        if not data:
            return
        now = time.time()
        # /api/status 不携带庞大的地图数组，只保留简要摘要，完整地图由 /api/map 返回
        summary = {
            'frame': data.get('frame', ''),
            'tf_ok': data.get('tf_ok', False),
            'slam_ready': data.get('slam_ready', False),
            'pose': data.get('pose', {}),
            'line_points': len(data.get('line_pts', [])),
            'markers': len(data.get('markers', [])),
        }
        with self._lock:
            self._latest_map = data
            self._trackers['semantic_map'].update(summary, now)

    def _on_cmd_vel(self, msg: Twist) -> None:
        with self._lock:
            self._trackers['cmd_vel'].update(
                {
                    'linear_x': round(float(msg.linear.x), 3),
                    'linear_y': round(float(msg.linear.y), 3),
                    'angular_z': round(float(msg.angular.z), 3),
                },
                time.time(),
            )

    def _on_debug_img(self, msg: Image) -> None:
        if self._bridge is None or cv2 is None:
            return
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            ok, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if ok:
                with self._lock:
                    self._latest_jpeg = buf.tobytes()
        except Exception:  # noqa: BLE001
            pass

    def _on_lane_debug_img(self, msg: Image) -> None:
        if self._bridge is None or cv2 is None:
            return
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            ok, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok:
                with self._lock:
                    self._latest_lane_jpeg = buf.tobytes()
        except Exception:  # noqa: BLE001
            pass

    def get_status_snapshot(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            modules = {
                k: t.snapshot(now, self.stale_timeout) for k, t in self._trackers.items()
            }
        return {'ts': round(now, 3), 'modules': modules, 'log': self.get_log_status()}

    def get_latest_map(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._latest_map)

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def get_latest_lane_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_lane_jpeg

    def send_gimbal_cmd(self, body: Dict[str, Any]) -> bool:
        mode = str(body.get('mode', '')).strip().upper()
        payload: Dict[str, Any] = {'ts': round(time.time(), 3)}
        if mode in {'LINE', 'SCAN'}:
            payload['mode'] = mode
        elif 'pitch' in body or 'yaw' in body:
            if 'pitch' in body:
                payload['pitch'] = int(body['pitch'])
            if 'yaw' in body:
                payload['yaw'] = int(body['yaw'])
        else:
            return False
        msg = String()
        msg.data = dumps_json(payload)
        self.gimbal_cmd_pub.publish(msg)
        self.get_logger().info(f'[上位机云台指令] /gimbal/cmd <- {payload}')
        return True

    def send_fsm_cmd(self, cmd: str) -> bool:
        cmd_u = cmd.strip().upper()
        if cmd_u not in VALID_FSM_CMDS:
            return False
        msg = String()
        msg.data = dumps_json({'cmd': cmd_u, 'ts': round(time.time(), 3)})
        self.fsm_cmd_pub.publish(msg)
        self.get_logger().info(f'[上位机指令] /fsm/cmd <- {cmd_u}')
        return True

    def _restart_slam_async(self) -> None:
        """在后台串行重启 slam_toolbox（带互斥锁与彻底清场），严防双 SLAM 实例并发打架。"""
        if not self._slam_restart_lock.acquire(blocking=False):
            self.get_logger().warn('[上位机] SLAM 正在重启中，已忽略重复 RESET_SLAM 请求')
            return
        try:
            now = time.monotonic()
            if (now - self._last_slam_restart_ts) < 3.0:
                self.get_logger().warn('[上位机] 距离上次 SLAM 重启不足 3s，已防抖忽略')
                return
            self._last_slam_restart_ts = now

            # 1) 杀掉所有旧 slam_toolbox 包装及主进程，并轮询确认全部退出
            subprocess.run(['pkill', '-f', 'sync_slam_toolbox_node'], check=False)
            for _ in range(15):
                chk = subprocess.run(
                    ['pgrep', '-f', 'sync_slam_toolbox_node'],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                if chk.returncode != 0:
                    break
                time.sleep(0.2)
            else:
                subprocess.run(['pkill', '-9', '-f', 'sync_slam_toolbox_node'], check=False)
                time.sleep(0.3)

            # 2) 重新拉起唯一的 slam_toolbox 实例
            start_cmd = (
                'source /opt/ros/humble/setup.bash; '
                '[ -f /home/ubuntu/ros2_ws/install/setup.bash ] && source /home/ubuntu/ros2_ws/install/setup.bash; '
                'CFG=/home/ubuntu/disinfect_deploy/20261226_164356/slam_disinfect.yaml; '
                '[ -f "$CFG" ] || CFG=/home/ubuntu/ros2_ws/src/slam/config/slam.yaml; '
                'exec ros2 run slam_toolbox sync_slam_toolbox_node --ros-args --params-file "$CFG"'
            )
            log_fp = open('/tmp/slam_toolbox.log', 'wb')
            subprocess.Popen(
                ['bash', '-lc', start_cmd],
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.get_logger().info('[上位机] 已干净重启唯一 slam_toolbox 实例以重新建图')
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'重启 slam_toolbox 失败: {exc}')
        finally:
            self._slam_restart_lock.release()

    def send_map_cmd(self, body: Dict[str, Any]) -> bool:
        cmd_u = str(body.get('cmd', '')).strip().upper()
        if cmd_u not in {'CLEAR', 'RESET_SLAM', 'ADD_MARKER', 'DELETE_MARKER'}:
            return False
        payload: Dict[str, Any] = {'cmd': cmd_u, 'ts': round(time.time(), 3)}
        if cmd_u == 'ADD_MARKER':
            payload['x'] = float(body.get('x', 0.0))
            payload['y'] = float(body.get('y', 0.0))
            payload['type'] = str(body.get('type', 'DISINFECT')).upper()
            payload['color'] = str(body.get('color', 'RED')).upper()
            payload['label'] = str(body.get('label', '')).strip()
        elif cmd_u == 'DELETE_MARKER':
            payload['id'] = int(body.get('id', -1))
        msg = String()
        msg.data = dumps_json(payload)
        self.map_cmd_pub.publish(msg)
        if cmd_u == 'RESET_SLAM':
            threading.Thread(target=self._restart_slam_async, daemon=True).start()
        return True

    def send_nav_cmd(self, body: Dict[str, Any]) -> bool:
        cmd_u = str(body.get('cmd', '')).strip().upper()
        if cmd_u not in {'SET_GOAL', 'GOTO', 'START', 'STOP', 'CLEAR'}:
            return False
        payload: Dict[str, Any] = {'cmd': cmd_u, 'ts': round(time.time(), 3)}
        if cmd_u in {'SET_GOAL', 'GOTO'}:
            payload['x'] = float(body.get('x', 0.0))
            payload['y'] = float(body.get('y', 0.0))
            if 'label' in body:
                payload['label'] = str(body.get('label', '')).strip()
            if 'marker_id' in body and body.get('marker_id') is not None:
                payload['marker_id'] = int(body['marker_id'])
            if 'color' in body:
                payload['color'] = str(body.get('color', '')).upper()
            if 'auto_disinfect' in body:
                payload['auto_disinfect'] = bool(body.get('auto_disinfect', False))
        msg = String()
        msg.data = dumps_json(payload)
        self.nav_cmd_pub.publish(msg)
        self.get_logger().info(f'[上位机导航指令] /nav/cmd <- {payload}')
        return True

    def send_teleop(self, active: bool, vx: float, vy: float, wz: float) -> Dict[str, Any]:
        clamped_vx = max(-self.max_vx, min(self.max_vx, float(vx)))
        clamped_vy = max(-self.max_vy, min(self.max_vy, float(vy)))
        clamped_wz = max(-self.max_wz, min(self.max_wz, float(wz)))
        payload = {
            'active': bool(active),
            'linear_x': round(clamped_vx, 3),
            'linear_y': round(clamped_vy, 3),
            'angular_z': round(clamped_wz, 3),
            'ts': round(time.time(), 3),
        }
        msg = String()
        msg.data = dumps_json(payload)
        self.manual_cmd_pub.publish(msg)
        return payload

    def _start_http_server(self) -> ThreadingHTTPServer:
        node_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, data: Dict[str, Any]) -> None:
                body = json.dumps(data, ensure_ascii=False).encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> Dict[str, Any]:
                length = int(self.headers.get('Content-Length', '0'))
                if length <= 0 or length > 65536:
                    return {}
                raw = self.rfile.read(length).decode('utf-8', errors='ignore')
                return loads_json(raw)

            def do_OPTIONS(self) -> None:  # noqa: N802
                self.send_response(204)
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
                self.send_header('Access-Control-Allow-Headers', 'Content-Type')
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split('?', 1)[0]
                if path in ('/', '/index.html'):
                    body = INDEX_HTML.encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == '/api/status':
                    self._send_json(200, node_ref.get_status_snapshot())
                elif path == '/api/map':
                    self._send_json(200, node_ref.get_latest_map())
                elif path == '/api/log/download':
                    fname, raw = node_ref.read_latest_log_bytes()
                    if raw is None or not fname:
                        self._send_json(404, {'ok': False, 'error': '尚无可下载日志，请先开始记录'})
                    else:
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/csv; charset=utf-8')
                        self.send_header('Content-Disposition', f'attachment; filename="{fname}"')
                        self.send_header('Cache-Control', 'no-store')
                        self.send_header('Content-Length', str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                elif path == '/api/frame.jpg':
                    jpg = node_ref.get_latest_jpeg()
                    if jpg is None:
                        self.send_response(204)
                        self.end_headers()
                    else:
                        self.send_response(200)
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Cache-Control', 'no-store')
                        self.send_header('Content-Length', str(len(jpg)))
                        self.end_headers()
                        self.wfile.write(jpg)
                elif path == '/api/lane_frame.jpg':
                    jpg = node_ref.get_latest_lane_jpeg()
                    if jpg is None:
                        self.send_response(204)
                        self.end_headers()
                    else:
                        self.send_response(200)
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Cache-Control', 'no-store')
                        self.send_header('Content-Length', str(len(jpg)))
                        self.end_headers()
                        self.wfile.write(jpg)
                else:
                    self._send_json(404, {'error': 'not found'})

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split('?', 1)[0]
                body = self._read_json()
                if path == '/api/cmd':
                    cmd = str(body.get('cmd', ''))
                    if node_ref.send_fsm_cmd(cmd):
                        self._send_json(200, {'ok': True, 'cmd': cmd.upper()})
                    else:
                        self._send_json(400, {'ok': False, 'error': f'invalid cmd: {cmd}'})
                elif path == '/api/gimbal':
                    if node_ref.send_gimbal_cmd(body):
                        self._send_json(200, {'ok': True})
                    else:
                        self._send_json(400, {'ok': False, 'error': 'invalid gimbal cmd'})
                elif path == '/api/map/cmd':
                    cmd = str(body.get('cmd', ''))
                    if node_ref.send_map_cmd(body):
                        self._send_json(200, {'ok': True, 'cmd': cmd.upper()})
                    else:
                        self._send_json(400, {'ok': False, 'error': f'invalid map cmd: {cmd}'})
                elif path == '/api/nav':
                    if node_ref.send_nav_cmd(body):
                        self._send_json(200, {'ok': True})
                    else:
                        self._send_json(400, {'ok': False, 'error': 'invalid nav cmd'})
                elif path == '/api/log/start':
                    self._send_json(200, {'ok': True, 'log': node_ref.start_track_log()})
                elif path == '/api/log/stop':
                    self._send_json(200, {'ok': True, 'log': node_ref.stop_track_log()})
                elif path == '/api/teleop':
                    payload = node_ref.send_teleop(
                        active=bool(body.get('active', True)),
                        vx=float(body.get('linear_x', 0.0)),
                        vy=float(body.get('linear_y', 0.0)),
                        wz=float(body.get('angular_z', 0.0)),
                    )
                    self._send_json(200, {'ok': True, 'teleop': payload})
                else:
                    self._send_json(404, {'error': 'not found'})

        server = ThreadingHTTPServer((self.listen_host, self.listen_port), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server

    def destroy_node(self) -> None:
        try:
            self.stop_track_log()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._httpd.shutdown()
            self._httpd.server_close()
        except Exception:  # noqa: BLE001
            pass
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HostControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.send_teleop(active=False, vx=0.0, vy=0.0, wz=0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
