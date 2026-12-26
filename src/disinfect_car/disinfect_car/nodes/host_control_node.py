"""上位机远程控制与遥测桥接节点（host_control_node）。

职责：
1. 在树莓派 ROS 2 内启动轻量 HTTP 服务（纯 Python 标准库，零额外依赖），
   供电脑上位机通过浏览器或脚本访问（默认 http://<树莓派IP>:8088）。
2. 信息读取（GET /api/status、GET /api/frame.jpg）：
   - 实时聚合 /fsm/state、/ir_line/state、/vision/marker、/fusion/event、/controller/cmd_vel，
     统计各模块在线状态与频率；
   - 可选输出 /vision/image_result 最新 JPEG 画面。
3. 远程控制（POST /api/cmd、POST /api/teleop）：
   - 下发任务指令（START / ESTOP / RESET / MANUAL_ON / MANUAL_OFF）至 /fsm/cmd；
   - 下发麦轮遥控速度至 /host/manual_cmd，由 mission_fsm_node 单出口限幅与安全看门狗仲裁。
"""

import collections
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Deque, Dict, Optional

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from disinfect_car.topics import (
    CMD_ESTOP,
    CMD_MANUAL_OFF,
    CMD_MANUAL_ON,
    CMD_RESET,
    CMD_START,
    TOPIC_CMD_VEL,
    TOPIC_FSM_CMD,
    TOPIC_FSM_STATE,
    TOPIC_FUSION_EVENT,
    TOPIC_IR_LINE_STATE,
    TOPIC_MANUAL_CMD,
    TOPIC_VISION_DEBUG_IMG,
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

VALID_FSM_CMDS = {CMD_START, CMD_ESTOP, CMD_RESET, CMD_MANUAL_ON, CMD_MANUAL_OFF}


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
<title>MentorPi 上位机遥控与状态监控</title>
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
  .card h2 { margin:0 0 10px; font-size:15px; color:var(--blue); display:flex; justify-content:space-between; }
  .row { display:flex; justify-content:space-between; margin:6px 0; font-size:14px; }
  .muted { color:var(--muted); }
  .btns { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }
  button { border:none; border-radius:8px; padding:10px 14px; font-size:14px; font-weight:600;
           cursor:pointer; color:#fff; background:#334155; user-select:none; }
  button:active { transform:scale(0.97); }
  .b-start { background:#16a34a; }
  .b-manual { background:#0284c7; }
  .b-reset { background:#475569; }
  .b-estop { background:#dc2626; }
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
  img.cam { width:100%; border-radius:8px; background:#020617; min-height:140px; object-fit:contain; }
  .hint { font-size:12px; color:var(--muted); margin-top:8px; line-height:1.5; }
</style>
</head>
<body>
  <h1>
    <span>MentorPi 智能循迹消杀小车 · 上位机控制台</span>
    <span id="connBadge" class="badge OFFLINE">未连接</span>
  </h1>

  <div class="grid">
    <div class="card">
      <h2><span>任务与遥控控制</span><span id="fsmStateTag" class="muted">-</span></h2>
      <div class="btns">
        <button class="b-start" onclick="sendCmd('START')">启动循迹 (START)</button>
        <button class="b-manual" onclick="sendCmd('MANUAL_ON')">手动遥控 (MANUAL)</button>
        <button class="b-reset" onclick="sendCmd('MANUAL_OFF')">退出遥控</button>
        <button class="b-reset" onclick="sendCmd('RESET')">复位清零 (RESET)</button>
        <button class="b-estop" onclick="sendCmd('ESTOP')">急停 (ESTOP)</button>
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
        键盘支持：<b>W/S</b> 前进后退，<b>A/D</b> 左转右转，<b>Q/E</b> 麦轮左/右横移，<b>Space</b> 停车。<br/>
        安全机制：松开按键或断网超过 0.6s 自动归零停车；ESTOP 优先级最高。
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
      <h2><span>4 路红外循迹 (IR)</span><span id="irHealth" class="badge OFFLINE">OFFLINE</span></h2>
      <div class="ir-bar" id="irBar">
        <div class="ir-bit ir-0">L2</div><div class="ir-bit ir-0">L1</div>
        <div class="ir-bit ir-0">R1</div><div class="ir-bit ir-0">R2</div>
      </div>
      <div class="row"><span class="muted">归一化偏差 err</span><b id="irErr">0.00</b></div>
      <div class="row"><span class="muted">路口 / 丢线</span><span id="irFlags">false / false</span></div>
      <div class="row"><span class="muted">读取模式 / 频率</span><span id="irMeta">-</span></div>

      <h2 style="margin-top:14px"><span>雷达 & 视觉融合校核</span><span id="fusHealth" class="badge OFFLINE">OFFLINE</span></h2>
      <div class="row"><span class="muted">融合事件 (校核)</span><b id="fusEvent">NONE (false)</b></div>
      <div class="row"><span class="muted">目标距离 / 方位角</span><span id="fusTarget">9.99m / 0.0°</span></div>
      <div class="row"><span class="muted">左 / 前 / 右净空</span><b id="fusClear">9.99 / 9.99 / 9.99 m</b></div>
    </div>

    <div class="card">
      <h2><span>视觉识别 (OpenCV)</span><span id="visHealth" class="badge OFFLINE">OFFLINE</span></h2>
      <div class="row"><span class="muted">识别目标</span><b id="visType">NONE</b></div>
      <div class="row"><span class="muted">方位角 / 面积 / 置信</span><span id="visDetail">0.0° / 0 / 0.00</span></div>
      <div class="row"><span class="muted">视觉帧率</span><span id="visFps">0.0 FPS</span></div>
      <div style="margin-top:8px">
        <label style="font-size:13px"><input type="checkbox" id="camToggle" /> 开启实时调试画面 (2Hz)</label>
      </div>
      <img id="camImg" class="cam" alt="未开启画面或无摄像头数据" />
    </div>
  </div>

<script>
let holdTimer = null;
let curVec = [0, 0, 0];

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

const ledColorCss = {GREEN:'#22c55e', YELLOW:'#f59e0b', RED:'#ef4444', BLUE:'#38bdf8', OFF:'#64748b'};

async function pollStatus() {
  try {
    const res = await fetch('/api/status');
    const st = await res.json();
    setBadge('connBadge', 'ONLINE');
    const m = st.modules;
    setBadge('fsmHealth', m.fsm.health, m.fsm.hz);
    setBadge('irHealth', m.ir.health, m.ir.hz);
    setBadge('fusHealth', m.fusion.health, m.fusion.hz);
    setBadge('visHealth', m.vision.health, m.vision.hz);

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
  } catch (e) {
    setBadge('connBadge', 'OFFLINE');
  }
}

setInterval(pollStatus, 250);
setInterval(() => {
  if (document.getElementById('camToggle').checked) {
    document.getElementById('camImg').src = '/api/frame.jpg?t=' + Date.now();
  }
}, 500);
pollStatus();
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

        self.listen_host = str(self.get_parameter('listen_host').value)
        self.listen_port = int(self.get_parameter('listen_port').value)
        self.max_vx = float(self.get_parameter('max_linear_x').value)
        self.max_vy = float(self.get_parameter('max_linear_y').value)
        self.max_wz = float(self.get_parameter('max_angular_z').value)
        self.stale_timeout = float(self.get_parameter('stale_timeout_sec').value)

        self._lock = threading.Lock()
        self._trackers: Dict[str, _StreamTracker] = {
            'fsm': _StreamTracker(),
            'ir': _StreamTracker(),
            'vision': _StreamTracker(),
            'fusion': _StreamTracker(),
            'cmd_vel': _StreamTracker(),
        }
        self._latest_jpeg: Optional[bytes] = None
        self._bridge = CvBridge() if HAS_CV and CvBridge is not None else None

        # 发布器：统一交给 mission_fsm_node 仲裁
        self.fsm_cmd_pub = self.create_publisher(String, TOPIC_FSM_CMD, 10)
        self.manual_cmd_pub = self.create_publisher(String, TOPIC_MANUAL_CMD, 10)

        # 订阅全车状态
        self.create_subscription(String, TOPIC_FSM_STATE, self._make_json_cb('fsm'), 10)
        self.create_subscription(String, TOPIC_IR_LINE_STATE, self._make_json_cb('ir'), 10)
        self.create_subscription(String, TOPIC_VISION_MARKER, self._make_json_cb('vision'), 10)
        self.create_subscription(String, TOPIC_FUSION_EVENT, self._make_json_cb('fusion'), 10)
        self.create_subscription(Twist, TOPIC_CMD_VEL, self._on_cmd_vel, 10)
        if self._bridge is not None:
            self.create_subscription(Image, TOPIC_VISION_DEBUG_IMG, self._on_debug_img, 2)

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

    def get_status_snapshot(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            modules = {
                k: t.snapshot(now, self.stale_timeout) for k, t in self._trackers.items()
            }
        return {'ts': round(now, 3), 'modules': modules}

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def send_fsm_cmd(self, cmd: str) -> bool:
        cmd_u = cmd.strip().upper()
        if cmd_u not in VALID_FSM_CMDS:
            return False
        msg = String()
        msg.data = dumps_json({'cmd': cmd_u, 'ts': round(time.time(), 3)})
        self.fsm_cmd_pub.publish(msg)
        self.get_logger().info(f'[上位机指令] /fsm/cmd <- {cmd_u}')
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
                # 避免高频轮询刷屏 ROS 终端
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
