"""A* 自动导航节点（astar_nav_node）。

职责：
1. 订阅 slam_toolbox 发布的 2D 占据栅格地图 (/map) 与实时 TF 位姿 (map -> base_footprint)。
2. 接收上位机 /nav/cmd 指令：
   - SET_GOAL {x, y}：在地图上标记目标点，并立即预规划一条 A* 路径供上位机预览；
   - START：开始沿 A* 路径自主导航前往目标点；
   - STOP / CLEAR：停止导航（或同时清除目标点与路径）。
3. 路径规划：
   - 对地图障碍物按车体安全半径进行膨胀（inflation）；
   - 运行 8 邻域 A* 搜索（欧氏启发 + 障碍邻近软代价），输出稀疏平滑的世界坐标路径；
   - 行进中周期性或遇障阻塞时自动重规划。
4. 路径跟踪：
   - 采用前瞻点（Pure Pursuit / 转向优先）控制器，将速度指令发至 /nav/cmd_vel，
     由 mission_fsm_node 统一做 ESTOP / 超声波 10cm 急停安全仲裁后下发底盘。
"""

import heapq
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from disinfect_car.topics import (
    CMD_DISINFECT_ONCE,
    CMD_ESTOP,
    CMD_MANUAL_ON,
    CMD_NAV_START,
    CMD_NAV_STOP,
    CMD_RESET,
    CMD_START,
    TOPIC_FSM_CMD,
    TOPIC_LIDAR_STATE,
    TOPIC_NAV_CMD,
    TOPIC_NAV_STATE,
    TOPIC_NAV_VEL,
    TOPIC_SEMANTIC_GRID,
    TOPIC_SLAM_MAP,
    dumps_json,
    loads_json,
)

try:
    import cv2

    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False


def _quat_to_yaw(z: float, w: float, x: float = 0.0, y: float = 0.0) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _wrap_pi(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


class AStarNavNode(Node):
    """基于 2D SLAM 占据栅格的 A* 路径规划与前瞻跟踪导航节点。"""

    def __init__(self) -> None:
        super().__init__('astar_nav_node')

        self.declare_parameter('map_topic', TOPIC_SEMANTIC_GRID)
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('inflation_radius_m', 0.16)
        self.declare_parameter('occ_threshold', 50)
        self.declare_parameter('allow_unknown', True)
        self.declare_parameter('lookahead_dist_m', 0.22)
        self.declare_parameter('goal_tolerance_m', 0.14)
        self.declare_parameter('max_linear_x', 0.18)
        self.declare_parameter('max_angular_z', 0.85)
        self.declare_parameter('replan_interval_sec', 1.5)
        self.declare_parameter('control_rate_hz', 10.0)

        self.map_topic = str(self.get_parameter('map_topic').value)
        self.map_frame = str(self.get_parameter('map_frame').value)
        self.odom_frame = str(self.get_parameter('odom_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.inflation_radius = float(self.get_parameter('inflation_radius_m').value)
        self.occ_threshold = int(self.get_parameter('occ_threshold').value)
        self.allow_unknown = bool(self.get_parameter('allow_unknown').value)
        self.lookahead = float(self.get_parameter('lookahead_dist_m').value)
        self.goal_tol = float(self.get_parameter('goal_tolerance_m').value)
        self.max_vx = float(self.get_parameter('max_linear_x').value)
        self.max_wz = float(self.get_parameter('max_angular_z').value)
        self.replan_interval = float(self.get_parameter('replan_interval_sec').value)

        self._tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self._tf_listener = TransformListener(self._tf_buffer, self)

        # 栅格地图缓存
        self._grid_raw: Optional[np.ndarray] = None
        self._grid_inflated: Optional[np.ndarray] = None
        self._grid_w = 0
        self._grid_h = 0
        self._grid_res = 0.05
        self._grid_ox = 0.0
        self._grid_oy = 0.0

        # 导航状态
        self._goal: Optional[Tuple[float, float]] = None
        self._goal_label: str = ''
        self._goal_marker_id: Optional[int] = None
        self._goal_color: str = ''
        self._auto_disinfect: bool = False
        self._path: List[Tuple[float, float]] = []
        self._nav_active = False
        self._status = 'IDLE'  # IDLE / GOAL_SET / NAVIGATING / ARRIVED / NO_PATH / STOPPED
        self._message = '未设置目标点'
        self._last_replan_ts = 0.0
        self._lidar_front_d = 9.99

        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.create_subscription(OccupancyGrid, self.map_topic, self._on_map, map_qos)
        self.create_subscription(String, TOPIC_NAV_CMD, self._on_nav_cmd, 10)
        self.create_subscription(String, TOPIC_FSM_CMD, self._on_fsm_cmd, 10)
        self.create_subscription(String, TOPIC_LIDAR_STATE, self._on_lidar, 10)

        self.nav_state_pub = self.create_publisher(String, TOPIC_NAV_STATE, 10)
        self.nav_vel_pub = self.create_publisher(String, TOPIC_NAV_VEL, 10)
        self.fsm_cmd_pub = self.create_publisher(String, TOPIC_FSM_CMD, 10)

        rate = max(2.0, float(self.get_parameter('control_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate, self._tick)
        self.get_logger().info(
            f'astar_nav_node 已启动 | inflation={self.inflation_radius:.2f}m | max_vx={self.max_vx:.2f}m/s'
        )

    def _on_lidar(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self._lidar_front_d = float(data.get('front_min_dist_m', 9.99))

    def _on_fsm_cmd(self, msg: String) -> None:
        """若收到急停/切回循迹/手动/复位等指令，立即停止后台 A* 导航，避免并发干扰。"""
        data = loads_json(msg.data)
        if not data:
            return
        cmd = str(data.get('cmd', '')).upper()
        if self._nav_active and cmd in (CMD_ESTOP, CMD_RESET, CMD_START, CMD_MANUAL_ON):
            self._nav_active = False
            self._status = 'STOPPED'
            self._message = f'已因 {cmd} 暂停导航'
            self._publish_nav_vel(False, 0.0, 0.0)

    def _on_map(self, msg: OccupancyGrid) -> None:
        w = int(msg.info.width)
        h = int(msg.info.height)
        if w <= 0 or h <= 0 or len(msg.data) < w * h:
            return
        res = float(msg.info.resolution)
        raw = np.asarray(msg.data, dtype=np.int8).reshape((h, w))

        occ = (raw >= self.occ_threshold).astype(np.uint8)
        infl_cells = max(1, int(round(self.inflation_radius / max(1e-4, res))))
        if HAS_CV2 and cv2 is not None:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * infl_cells + 1, 2 * infl_cells + 1)
            )
            inflated = cv2.dilate(occ, k)
        else:
            inflated = occ

        self._grid_raw = raw
        self._grid_inflated = inflated
        self._grid_w = w
        self._grid_h = h
        self._grid_res = res
        self._grid_ox = float(msg.info.origin.position.x)
        self._grid_oy = float(msg.info.origin.position.y)

    def _lookup_pose(self) -> Tuple[float, float, float, bool]:
        for target in (self.map_frame, self.odom_frame):
            try:
                tf = self._tf_buffer.lookup_transform(
                    target, self.base_frame, Time(), timeout=Duration(seconds=0.05)
                )
                tx = float(tf.transform.translation.x)
                ty = float(tf.transform.translation.y)
                q = tf.transform.rotation
                yaw = _quat_to_yaw(q.z, q.w, q.x, q.y)
                return tx, ty, yaw, True
            except TransformException:
                continue
        return 0.0, 0.0, 0.0, False

    def _world_to_grid(self, wx: float, wy: float) -> Tuple[int, int]:
        gx = int(math.floor((wx - self._grid_ox) / self._grid_res))
        gy = int(math.floor((wy - self._grid_oy) / self._grid_res))
        return gx, gy

    def _grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        wx = self._grid_ox + (gx + 0.5) * self._grid_res
        wy = self._grid_oy + (gy + 0.5) * self._grid_res
        return wx, wy

    def _in_bounds(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self._grid_w and 0 <= gy < self._grid_h

    def _find_nearest_free(self, gx: int, gy: int, max_r: int = 8) -> Optional[Tuple[int, int]]:
        """若起点或终点恰好落在膨胀边界内，在邻域内找最近可通行栅格。"""
        if self._grid_inflated is None:
            return None
        gx = max(0, min(self._grid_w - 1, gx))
        gy = max(0, min(self._grid_h - 1, gy))
        if self._grid_inflated[gy, gx] == 0:
            return (gx, gy)
        for r in range(1, max_r + 1):
            for dx in range(-r, r + 1):
                for dy in (-r, r):
                    nx, ny = gx + dx, gy + dy
                    if self._in_bounds(nx, ny) and self._grid_inflated[ny, nx] == 0:
                        return (nx, ny)
            for dy in range(-r + 1, r):
                for dx in (-r, r):
                    nx, ny = gx + dx, gy + dy
                    if self._in_bounds(nx, ny) and self._grid_inflated[ny, nx] == 0:
                        return (nx, ny)
        return None

    def _plan_astar(
        self, start_xy: Tuple[float, float], goal_xy: Tuple[float, float]
    ) -> List[Tuple[float, float]]:
        """在 2D 膨胀栅格上运行 8 邻域 A* 路径规划。"""
        if self._grid_inflated is None or self._grid_raw is None:
            # 若 SLAM 地图尚未就绪，退化为直线路径供预览
            return [start_xy, goal_xy]

        sg = self._world_to_grid(start_xy[0], start_xy[1])
        gg = self._world_to_grid(goal_xy[0], goal_xy[1])
        start_cell = self._find_nearest_free(sg[0], sg[1], max_r=10)
        goal_cell = self._find_nearest_free(gg[0], gg[1], max_r=10)
        if start_cell is None or goal_cell is None:
            return []
        if start_cell == goal_cell:
            return [start_xy, goal_xy]

        infl = self._grid_inflated
        raw = self._grid_raw
        w, h = self._grid_w, self._grid_h
        sx, sy = start_cell
        tx, ty = goal_cell

        neighbors = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
        )

        open_heap: List[Tuple[float, int, int]] = []
        heapq.heappush(open_heap, (math.hypot(tx - sx, ty - sy), sx, sy))
        g_score: Dict[Tuple[int, int], float] = {(sx, sy): 0.0}
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        closed = set()
        max_expansions = 18000
        expansions = 0

        found = False
        while open_heap and expansions < max_expansions:
            _, cx, cy = heapq.heappop(open_heap)
            key = (cx, cy)
            if key in closed:
                continue
            closed.add(key)
            expansions += 1

            if cx == tx and cy == ty:
                found = True
                break

            base_g = g_score[key]
            for dx, dy, step_cost in neighbors:
                nx, ny = cx + dx, cy + dy
                if nx < 0 or nx >= w or ny < 0 or ny >= h:
                    continue
                nkey = (nx, ny)
                if nkey in closed:
                    continue
                if infl[ny, nx] != 0:
                    continue
                if not self.allow_unknown and raw[ny, nx] < 0:
                    continue
                # 未知区域略增代价，优先走已探索空地
                extra = 0.25 if raw[ny, nx] < 0 else 0.0
                ng = base_g + step_cost + extra
                if ng < g_score.get(nkey, float('inf')):
                    g_score[nkey] = ng
                    came_from[nkey] = key
                    f = ng + math.hypot(tx - nx, ty - ny)
                    heapq.heappush(open_heap, (f, nx, ny))

        if not found:
            return []

        # 回溯栅格路径
        cells: List[Tuple[int, int]] = []
        cur = (tx, ty)
        while cur in came_from:
            cells.append(cur)
            cur = came_from[cur]
        cells.append((sx, sy))
        cells.reverse()

        # 转世界坐标并做轻量抽稀（每 2 格取一点，保留首尾）
        world_pts: List[Tuple[float, float]] = [start_xy]
        for idx in range(1, len(cells) - 1, 2):
            wx, wy = self._grid_to_world(cells[idx][0], cells[idx][1])
            world_pts.append((round(wx, 3), round(wy, 3)))
        world_pts.append((round(goal_xy[0], 3), round(goal_xy[1], 3)))
        return world_pts

    def _send_fsm_cmd(self, cmd: str, extra: Optional[Dict[str, Any]] = None) -> None:
        payload: Dict[str, Any] = {'cmd': cmd, 'ts': round(time.time(), 3)}
        if extra:
            payload.update(extra)
        msg = String()
        msg.data = dumps_json(payload)
        self.fsm_cmd_pub.publish(msg)

    def _publish_nav_vel(self, active: bool, vx: float, wz: float) -> None:
        msg = String()
        msg.data = dumps_json({
            'active': bool(active),
            'linear_x': round(float(vx), 3),
            'linear_y': 0.0,
            'angular_z': round(float(wz), 3),
            'ts': round(time.time(), 3),
        })
        self.nav_vel_pub.publish(msg)

    def _on_nav_cmd(self, msg: String) -> None:
        data = loads_json(msg.data)
        if not data:
            return
        cmd = str(data.get('cmd', '')).upper()
        x, y, _, tf_ok = self._lookup_pose()

        if cmd == 'SET_GOAL':
            gx = float(data.get('x', 0.0))
            gy = float(data.get('y', 0.0))
            self._goal = (round(gx, 3), round(gy, 3))
            self._goal_label = str(data.get('label', '')).strip()
            self._goal_marker_id = data.get('marker_id', None)
            self._goal_color = str(data.get('color', '')).upper()
            self._auto_disinfect = bool(data.get('auto_disinfect', False))
            self._nav_active = False
            self._publish_nav_vel(False, 0.0, 0.0)
            tag = f'{self._goal_label} ({gx:.2f}, {gy:.2f})' if self._goal_label else f'({gx:.2f}, {gy:.2f})'
            if tf_ok:
                self._path = self._plan_astar((x, y), self._goal)
                self._last_replan_ts = time.time()
                if self._path:
                    self._status = 'GOAL_SET'
                    self._message = f'已标记目标 {tag}，A* 路径 {len(self._path)} 点'
                else:
                    self._status = 'NO_PATH'
                    self._message = f'目标 {tag} 无法规划无碰路径（可能在障碍物内）'
            else:
                self._path = []
                self._status = 'GOAL_SET'
                self._message = f'已标记目标 {tag}，等待 TF 位姿'
            self.get_logger().info(f'[A*导航] {self._message}')

        elif cmd == 'GOTO':
            gx = float(data.get('x', 0.0))
            gy = float(data.get('y', 0.0))
            self._goal = (round(gx, 3), round(gy, 3))
            self._goal_label = str(data.get('label', '')).strip()
            self._goal_marker_id = data.get('marker_id', None)
            self._goal_color = str(data.get('color', '')).upper()
            self._auto_disinfect = bool(data.get('auto_disinfect', False))
            tag = f'{self._goal_label} ({gx:.2f}, {gy:.2f})' if self._goal_label else f'({gx:.2f}, {gy:.2f})'
            if not tf_ok:
                self._nav_active = False
                self._path = []
                self._status = 'NO_PATH'
                self._message = f'TF 位姿未就绪，无法直通 {tag}'
                self._publish_nav_vel(False, 0.0, 0.0)
                return
            self._path = self._plan_astar((x, y), self._goal)
            self._last_replan_ts = time.time()
            if not self._path:
                self._nav_active = False
                self._status = 'NO_PATH'
                self._message = f'A* 规划失败：{tag} 不可达'
                self._publish_nav_vel(False, 0.0, 0.0)
                self.get_logger().warn(f'[A*导航] {self._message}')
                return
            self._nav_active = True
            self._status = 'NAVIGATING'
            act_hint = '（到达后自动消杀）' if self._auto_disinfect else ''
            self._message = f'正在直通 {tag}{act_hint}'
            self._send_fsm_cmd(CMD_NAV_START)
            self.get_logger().info(f'[A*导航] 一键直通 -> {tag} | auto_disinfect={self._auto_disinfect}')

        elif cmd == 'START':
            if self._goal is None:
                self._status = 'IDLE'
                self._message = '请先在地图上点击标记目标点！'
                return
            if not tf_ok:
                self._status = 'NO_PATH'
                self._message = 'TF 位姿未就绪，无法启动导航'
                return
            self._path = self._plan_astar((x, y), self._goal)
            self._last_replan_ts = time.time()
            if not self._path:
                self._nav_active = False
                self._status = 'NO_PATH'
                self._message = 'A* 规划失败：目标点不可达'
                return
            self._nav_active = True
            self._status = 'NAVIGATING'
            tag = f'{self._goal_label} ({self._goal[0]:.2f}, {self._goal[1]:.2f})' if self._goal_label else f'({self._goal[0]:.2f}, {self._goal[1]:.2f})'
            self._message = f'正在沿 A* 路径前往 {tag}'
            self._send_fsm_cmd(CMD_NAV_START)
            self.get_logger().info(f'[A*导航] 启动导航 -> {tag}')

        elif cmd == 'STOP':
            self._nav_active = False
            self._status = 'STOPPED' if self._goal is not None else 'IDLE'
            self._message = '已停止导航'
            self._publish_nav_vel(False, 0.0, 0.0)
            self._send_fsm_cmd(CMD_NAV_STOP)

        elif cmd == 'CLEAR':
            self._nav_active = False
            self._goal = None
            self._goal_label = ''
            self._goal_marker_id = None
            self._goal_color = ''
            self._auto_disinfect = False
            self._path = []
            self._status = 'IDLE'
            self._message = '已清除目标点与路径'
            self._publish_nav_vel(False, 0.0, 0.0)
            self._send_fsm_cmd(CMD_NAV_STOP)

    def _compute_control(
        self, x: float, y: float, yaw: float
    ) -> Tuple[float, float, bool]:
        """沿 A* 路径执行前瞻点跟踪控制，返回 (vx, wz, arrived)。"""
        if self._goal is None or not self._path:
            return 0.0, 0.0, False

        gx, gy = self._goal
        dist_goal = math.hypot(gx - x, gy - y)
        if dist_goal <= self.goal_tol:
            return 0.0, 0.0, True

        # 找路径上离当前位置最近的索引，然后向前搜索前瞻点
        nearest_idx = 0
        nearest_d = float('inf')
        for idx, (px, py) in enumerate(self._path):
            d = math.hypot(px - x, py - y)
            if d < nearest_d:
                nearest_d = d
                nearest_idx = idx

        target_pt = self._path[-1]
        for idx in range(nearest_idx, len(self._path)):
            px, py = self._path[idx]
            if math.hypot(px - x, py - y) >= self.lookahead:
                target_pt = (px, py)
                break

        desired_yaw = math.atan2(target_pt[1] - y, target_pt[0] - x)
        err_yaw = _wrap_pi(desired_yaw - yaw)

        wz = max(-self.max_wz, min(self.max_wz, 1.45 * err_yaw))
        if abs(err_yaw) > math.radians(38.0):
            # 航向偏差较大时先原地转向对准路径
            vx = 0.0
        else:
            # 距离目标越近、转向角越大，线速度越柔和
            slow_factor = min(1.0, dist_goal / 0.35)
            turn_factor = max(0.35, math.cos(err_yaw))
            vx = self.max_vx * slow_factor * turn_factor
            vx = max(0.06, min(self.max_vx, vx))

        # 实时激光雷达近距防撞保护（< 0.25m 暂停前进并等待重规划）
        if self._lidar_front_d < 0.25 and vx > 0.0:
            vx = 0.0

        return vx, wz, False

    def _tick(self) -> None:
        now = time.time()
        x, y, yaw, tf_ok = self._lookup_pose()

        if self._nav_active:
            if not tf_ok or self._goal is None:
                self._nav_active = False
                self._status = 'STOPPED'
                self._message = 'TF 丢失，已安全停止导航'
                self._publish_nav_vel(False, 0.0, 0.0)
                self._send_fsm_cmd(CMD_NAV_STOP)
            else:
                # 周期性动态重规划（前方近距阻塞时加速到 0.6s 重规划）
                eff_replan = 0.6 if self._lidar_front_d < 0.25 else self.replan_interval
                if (now - self._last_replan_ts) >= eff_replan:
                    new_path = self._plan_astar((x, y), self._goal)
                    self._last_replan_ts = now
                    if new_path:
                        self._path = new_path

                vx, wz, arrived = self._compute_control(x, y, yaw)
                if arrived:
                    self._nav_active = False
                    self._status = 'ARRIVED'
                    tag = f'{self._goal_label} ({self._goal[0]:.2f}, {self._goal[1]:.2f})' if self._goal_label else f'({self._goal[0]:.2f}, {self._goal[1]:.2f})'
                    self._publish_nav_vel(False, 0.0, 0.0)
                    if self._auto_disinfect:
                        self._message = f'已到达 {tag}，正在执行红灯模拟消杀！'
                        self._send_fsm_cmd(
                            CMD_DISINFECT_ONCE,
                            {'color': self._goal_color or 'ZONE', 'label': self._goal_label},
                        )
                    else:
                        self._message = f'已到达 {tag}！'
                        self._send_fsm_cmd(CMD_NAV_STOP)
                    self.get_logger().info(f'[A*导航] {self._message}')
                else:
                    self._publish_nav_vel(True, vx, wz)

        dist_rem = (
            round(math.hypot(self._goal[0] - x, self._goal[1] - y), 3)
            if (self._goal is not None and tf_ok)
            else 0.0
        )
        out = String()
        out.data = dumps_json({
            'status': self._status,
            'active': self._nav_active,
            'message': self._message,
            'goal': {'x': self._goal[0], 'y': self._goal[1]} if self._goal is not None else None,
            'goal_label': self._goal_label,
            'marker_id': self._goal_marker_id,
            'auto_disinfect': self._auto_disinfect,
            'dist_to_goal_m': dist_rem,
            'path': [[p[0], p[1]] for p in self._path],
            'ts': round(now, 3),
        })
        self.nav_state_pub.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AStarNavNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._publish_nav_vel(False, 0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
