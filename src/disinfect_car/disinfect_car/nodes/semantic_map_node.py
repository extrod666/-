"""综合语义地图融合节点（semantic_map_node）。

职责：
1. 订阅 slam_toolbox 发布的 2D 激光 SLAM 占据栅格地图 (/map) 与 TF 位姿 (map -> base_footprint，
   若 SLAM 尚未就绪则自动回退至 odom -> base_footprint)。
2. 在统一世界坐标系下叠加：
   - 激光 SLAM 占据栅格底图（压缩为轻量 PNG base64 供上位机 Canvas 实时渲染）；
   - 当前帧激光雷达障碍物点云 (/scan_raw)；
   - 4 路红外循迹实时识别的黑线轨迹 (/ir_line/state，结合偏差 err 补偿横向偏移)；
   - 视觉+雷达校核确认的消杀点与终点地标 (/fusion/event + /fsm/state 消杀状态)。
3. 以 4Hz 发布紧凑 JSON 到 /semantic_map/state，供 8088 上位机实时可视化调试。
"""

import base64
import math
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from disinfect_car.lane_topology import extract_clean_lane_topology
from disinfect_car.topics import (
    EVENT_DISINFECT_TARGET,
    EVENT_FINISH_TARGET,
    STATE_DISINFECTING,
    STATE_FAULT_STOP,
    STATE_FINISHED,
    TOPIC_FSM_STATE,
    TOPIC_FUSION_EVENT,
    TOPIC_IR_LINE_STATE,
    TOPIC_NAV_STATE,
    TOPIC_SCAN_RAW,
    TOPIC_SEMANTIC_GRID,
    TOPIC_SEMANTIC_MAP,
    TOPIC_SEMANTIC_MAP_CMD,
    TOPIC_SLAM_MAP,
    TOPIC_VISION_LANE,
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
    """从四元数提取偏航角 yaw（弧度）。"""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _normalize_deg(angle_deg: float) -> float:
    while angle_deg >= 180.0:
        angle_deg -= 360.0
    while angle_deg < -180.0:
        angle_deg += 360.0
    return angle_deg


def _point_in_polygon(x: float, y: float, poly: List[List[float]]) -> bool:
    """射线法判断 2D 点是否位于多边形内部（用于激光雷达自由空间擦除约束）。"""
    n = len(poly)
    if n < 3:
        return True
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


class SemanticMapNode(Node):
    """2D 激光 SLAM + 黑线轨迹 + 障碍物 + 消杀点 综合地图融合节点。"""

    def __init__(self) -> None:
        super().__init__('semantic_map_node')

        self.declare_parameter('map_topic', TOPIC_SLAM_MAP)
        self.declare_parameter('scan_topic', TOPIC_SCAN_RAW)
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_footprint')
        self.declare_parameter('lidar_angle_offset_deg', 0.0)
        self.declare_parameter('lidar_ccw_positive', True)
        self.declare_parameter('ir_sensor_offset_x_m', 0.10)
        self.declare_parameter('ir_lateral_scale_m', 0.035)
        self.declare_parameter('track_min_step_m', 0.025)
        self.declare_parameter('max_track_points', 1200)
        self.declare_parameter('marker_merge_dist_m', 0.50)
        self.declare_parameter('enable_marker_mapping', True)
        self.declare_parameter('scan_downsample_step', 2)
        self.declare_parameter('publish_rate_hz', 4.0)
        # 全局道路层 SLAM 精细化参数（以视觉为主、红外辅助对齐；去孤岛、骨架细化、毛刺剪枝、路口保真）
        self.declare_parameter('lane_grid_res_m', 0.02)
        self.declare_parameter('lane_map_x_min_m', 0.15)
        self.declare_parameter('lane_map_x_max_m', 0.72)
        self.declare_parameter('lane_map_y_half_m', 0.36)
        self.declare_parameter('lane_max_write_wz_rad', 1.15)
        self.declare_parameter('lane_confirm_score', 1.8)
        self.declare_parameter('lane_confirm_hits', 2)
        self.declare_parameter('lane_clear_decay', 0.22)
        self.declare_parameter('lane_min_component_span_m', 0.14)
        self.declare_parameter('lane_min_component_pixels', 5)
        self.declare_parameter('lane_spur_prune_length_m', 0.18)
        self.declare_parameter('lane_junction_cluster_radius_m', 0.06)

        self.map_topic = str(self.get_parameter('map_topic').value)
        self.scan_topic = str(self.get_parameter('scan_topic').value)
        self.map_frame = str(self.get_parameter('map_frame').value)
        self.odom_frame = str(self.get_parameter('odom_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.lidar_offset_deg = float(self.get_parameter('lidar_angle_offset_deg').value)
        self.lidar_ccw_positive = bool(self.get_parameter('lidar_ccw_positive').value)
        self.ir_offset_x = float(self.get_parameter('ir_sensor_offset_x_m').value)
        self.ir_lat_scale = float(self.get_parameter('ir_lateral_scale_m').value)
        self.track_min_step = float(self.get_parameter('track_min_step_m').value)
        self.max_track_pts = int(self.get_parameter('max_track_points').value)
        self.marker_merge_dist = float(self.get_parameter('marker_merge_dist_m').value)
        self.enable_marker_mapping = bool(self.get_parameter('enable_marker_mapping').value)
        self.scan_step = max(1, int(self.get_parameter('scan_downsample_step').value))
        self._lane_res = max(0.01, float(self.get_parameter('lane_grid_res_m').value))
        self.lane_x_min = float(self.get_parameter('lane_map_x_min_m').value)
        self.lane_x_max = float(self.get_parameter('lane_map_x_max_m').value)
        self.lane_y_half = float(self.get_parameter('lane_map_y_half_m').value)
        self.lane_max_write_wz = float(self.get_parameter('lane_max_write_wz_rad').value)
        self.lane_confirm_score = float(self.get_parameter('lane_confirm_score').value)
        self.lane_confirm_hits = max(1, int(self.get_parameter('lane_confirm_hits').value))
        self.lane_clear_decay = float(self.get_parameter('lane_clear_decay').value)
        self.lane_min_comp_span = float(self.get_parameter('lane_min_component_span_m').value)
        self.lane_min_comp_px = max(2, int(self.get_parameter('lane_min_component_pixels').value))
        self.lane_spur_prune_m = float(self.get_parameter('lane_spur_prune_length_m').value)
        self.lane_junc_cluster_m = float(self.get_parameter('lane_junction_cluster_radius_m').value)

        # TF 监听
        self._tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self._tf_listener = TransformListener(self._tf_buffer, self)

        # 内部状态缓存
        self._grid_msg_info = None
        self._raw_grid: Optional[np.ndarray] = None
        self._grid_meta: Optional[Dict[str, Any]] = None
        self._grid_png_b64: str = ''
        self._grid_seq: int = 0
        self._last_scan: Optional[LaserScan] = None
        self._last_scan_ts: float = 0.0
        self._ir_data: Dict[str, Any] = {}
        self._ir_ts: float = 0.0
        self._fsm_data: Dict[str, Any] = {}
        self._fusion_data: Dict[str, Any] = {}
        self._fusion_ts: float = 0.0
        self._nav_data: Dict[str, Any] = {}

        # 语义历史缓存
        self._robot_path: List[List[float]] = []
        self._line_pts: List[List[Any]] = []  # [x, y, on_line(1/0)]
        self._markers: List[Dict[str, Any]] = []
        self._next_marker_id = 1
        self._prev_fsm_state = ''
        self._active_disinfect_marker_id: Optional[int] = None

        # 视觉 + 红外融合全局黑线置信度栅格（2cm 稀疏世界格 + 独立观测计数 + 红外物理锚点）
        self._lane_cells: Dict[Tuple[int, int], float] = {}
        self._lane_hits: Dict[Tuple[int, int], int] = {}
        self._lane_ir_anchors: Set[Tuple[int, int]] = set()
        self._lane_dirty: bool = False
        self._last_fused_img_stamp: float = -1.0
        self._cached_lane_topology: Dict[str, Any] = {
            'points': [],
            'segments': [],
            'junctions': [],
        }
        self._vision_lane_data: Dict[str, Any] = {}
        self._vision_lane_ts: float = 0.0
        self._vision_lane_live_world: List[List[float]] = []
        self._prev_pose_yaw: Optional[float] = None
        self._prev_pose_ts: float = 0.0
        self._est_wz: float = 0.0

        # /map 订阅（兼容 TRANSIENT_LOCAL 与 VOLATILE）
        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(OccupancyGrid, self.map_topic, self._on_map, map_qos)
        self.create_subscription(
            LaserScan, self.scan_topic, self._on_scan, qos_profile_sensor_data
        )
        self.create_subscription(String, TOPIC_IR_LINE_STATE, self._on_ir, 10)
        self.create_subscription(String, TOPIC_VISION_LANE, self._on_vision_lane, 10)
        self.create_subscription(String, TOPIC_FUSION_EVENT, self._on_fusion, 10)
        self.create_subscription(String, TOPIC_FSM_STATE, self._on_fsm, 10)
        self.create_subscription(String, TOPIC_NAV_STATE, self._on_nav, 10)
        self.create_subscription(String, TOPIC_SEMANTIC_MAP_CMD, self._on_cmd, 10)

        self.pub = self.create_publisher(String, TOPIC_SEMANTIC_MAP, 10)
        self.grid_pub = self.create_publisher(OccupancyGrid, TOPIC_SEMANTIC_GRID, 2)

        rate = max(1.0, float(self.get_parameter('publish_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate, self._on_timer)
        self.get_logger().info(
            f'semantic_map_node 已启动 | map={self.map_topic} | frames={self.map_frame}/{self.odom_frame}->{self.base_frame}'
        )

    def _on_map(self, msg: OccupancyGrid) -> None:
        w = int(msg.info.width)
        h = int(msg.info.height)
        if w <= 0 or h <= 0 or len(msg.data) < w * h:
            return

        self._grid_msg_info = msg.info
        self._raw_grid = np.asarray(msg.data, dtype=np.int8).reshape((h, w)).copy()
        res = float(msg.info.resolution)
        ox = float(msg.info.origin.position.x)
        oy = float(msg.info.origin.position.y)
        self._grid_meta = {
            'seq': self._grid_seq,
            'width': w,
            'height': h,
            'resolution': round(res, 4),
            'origin_x': round(ox, 3),
            'origin_y': round(oy, 3),
        }

    def _build_dynamic_grid_and_png(
        self, rx: float, ry: float, scan_pts: List[List[float]]
    ) -> None:
        """基于 SLAM 静态底图执行实时激光射线擦除（清除残影）与当前帧障碍物注入。"""
        if self._raw_grid is None or self._grid_meta is None or self._grid_msg_info is None:
            return

        grid = self._raw_grid.copy()
        h, w = grid.shape
        res = float(self._grid_msg_info.resolution)
        ox = float(self._grid_msg_info.origin.position.x)
        oy = float(self._grid_msg_info.origin.position.y)

        if scan_pts and res > 1e-4 and HAS_CV2 and cv2 is not None:
            # 用 uint8 副本做光栅射线擦除：unknown=255, free=0, occ=100
            canvas = np.where(grid < 0, 255, grid).astype(np.uint8)
            gx0 = int(math.floor((rx - ox) / res))
            gy0 = int(math.floor((ry - oy) / res))
            if 0 <= gx0 < w and 0 <= gy0 < h:
                hit_cells: List[Tuple[int, int]] = []
                for hx, hy in scan_pts:
                    dx = hx - rx
                    dy = hy - ry
                    dist = math.hypot(dx, dy)
                    if dist < 0.08:
                        continue
                    # 射线只擦除到击中点前 1.5 格（约 0.075m），避免误擦真实墙体
                    clear_ratio = max(0.0, (dist - 1.5 * res) / dist)
                    cx = rx + dx * clear_ratio
                    cy = ry + dy * clear_ratio
                    gxc = max(0, min(w - 1, int(math.floor((cx - ox) / res))))
                    gyc = max(0, min(h - 1, int(math.floor((cy - oy) / res))))
                    cv2.line(canvas, (gx0, gy0), (gxc, gyc), 0, thickness=1)

                    gxh = int(math.floor((hx - ox) / res))
                    gyh = int(math.floor((hy - oy) / res))
                    if 0 <= gxh < w and 0 <= gyh < h:
                        hit_cells.append((gxh, gyh))

                # 实时注入当前帧激光击中障碍物
                for gxh, gyh in hit_cells:
                    canvas[gyh, gxh] = 100

                grid = np.where(canvas == 255, -1, canvas).astype(np.int8)

        # 渲染为轻量 PNG（未知=深底，空地=浅灰白，障碍=醒目红）
        if HAS_CV2 and cv2 is not None:
            img = np.empty((h, w, 3), dtype=np.uint8)
            img[:, :] = (42, 30, 22)
            free_mask = (grid >= 0) & (grid < 45)
            occ_mask = grid >= 50
            mid_mask = (grid >= 45) & (grid < 50)
            img[free_mask] = (232, 224, 215)
            img[mid_mask] = (140, 140, 140)
            img[occ_mask] = (68, 68, 239)
            img = np.flipud(img)
            ok, buf = cv2.imencode('.png', img, [int(cv2.IMWRITE_PNG_COMPRESSION), 6])
            if ok:
                self._grid_png_b64 = base64.b64encode(buf.tobytes()).decode('ascii')

        self._grid_seq += 1
        self._grid_meta['seq'] = self._grid_seq

        # 同步发布动态融合栅格给 astar_nav_node，保证所见即所规划
        out_grid = OccupancyGrid()
        out_grid.header.stamp = self.get_clock().now().to_msg()
        out_grid.header.frame_id = self.map_frame
        out_grid.info = self._grid_msg_info
        out_grid.data = grid.ravel().tolist()
        self.grid_pub.publish(out_grid)

    def _on_scan(self, msg: LaserScan) -> None:
        self._last_scan = msg
        self._last_scan_ts = time.time()

    def _on_ir(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self._ir_data = data
            self._ir_ts = time.time()

    def _on_vision_lane(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self._vision_lane_data = data
            self._vision_lane_ts = time.time()

    def _on_fusion(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self._fusion_data = data
            self._fusion_ts = time.time()

    def _on_fsm(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self._fsm_data = data

    def _on_nav(self, msg: String) -> None:
        data = loads_json(msg.data)
        if data:
            self._nav_data = data

    def _on_cmd(self, msg: String) -> None:
        data = loads_json(msg.data)
        cmd = str(data.get('cmd', '')).upper()
        if cmd == 'CLEAR':
            self._robot_path.clear()
            self._line_pts.clear()
            self._lane_cells.clear()
            self._lane_hits.clear()
            self._lane_ir_anchors.clear()
            self._lane_dirty = True
            self._last_fused_img_stamp = -1.0
            self._cached_lane_topology = {'points': [], 'segments': [], 'junctions': []}
            self._vision_lane_live_world.clear()
            self._markers.clear()
            self._next_marker_id = 1
            self._active_disinfect_marker_id = None
            self.get_logger().info('[综合地图] 已清空历史轨迹、全局黑线层与语义标记')
        elif cmd == 'ADD_MARKER':
            mx = float(data.get('x', 0.0))
            my = float(data.get('y', 0.0))
            mtype = str(data.get('type', 'DISINFECT')).upper()
            color = str(data.get('color', 'RED' if mtype == 'DISINFECT' else 'GREEN')).upper()
            label = str(data.get('label', '')).strip()
            item = self.add_semantic_marker(
                mtype=mtype,
                x=mx,
                y=my,
                status='PENDING',
                color=color,
                label=label,
                nav_xy=(mx, my),
                force_new=True,
            )
            self.get_logger().info(f'[综合地图] 手动添加语义地标: {item}')
        elif cmd == 'DELETE_MARKER':
            mid = int(data.get('id', -1))
            before = len(self._markers)
            self._markers = [m for m in self._markers if int(m.get('id', -1)) != mid]
            if self._active_disinfect_marker_id == mid:
                self._active_disinfect_marker_id = None
            if len(self._markers) != before:
                self.get_logger().info(f'[综合地图] 已删除语义地标 #{mid}')
        elif cmd == 'RESET_SLAM':
            self._raw_grid = None
            self._grid_msg_info = None
            self._grid_meta = None
            self._grid_png_b64 = ''
            self._grid_seq += 1
            self._robot_path.clear()
            self._line_pts.clear()
            self._lane_cells.clear()
            self._lane_hits.clear()
            self._lane_ir_anchors.clear()
            self._lane_dirty = True
            self._last_fused_img_stamp = -1.0
            self._cached_lane_topology = {'points': [], 'segments': [], 'junctions': []}
            self._vision_lane_live_world.clear()
            self._markers.clear()
            self._next_marker_id = 1
            self._active_disinfect_marker_id = None
            self.get_logger().info('[综合地图] 已清空 SLAM 栅格缓存与全局黑线层，等待重新建图')

    def _lookup_pose(
        self, stamp_sec: Optional[float] = None
    ) -> Tuple[str, float, float, float, bool]:
        """优先获取 map->base_footprint，不可用时回退 odom->base_footprint。

        支持传入图像采集时间戳 stamp_sec 查询精确历史 TF，消除运动延迟拖影。
        """
        query_times: List[Time] = []
        if stamp_sec is not None and stamp_sec > 1e8:
            sec = int(stamp_sec)
            nsec = max(0, min(999_999_999, int(round((stamp_sec - sec) * 1e9))))
            query_times.append(Time(seconds=sec, nanoseconds=nsec))
        query_times.append(Time())

        for target in (self.map_frame, self.odom_frame):
            for qt in query_times:
                try:
                    tf = self._tf_buffer.lookup_transform(
                        target, self.base_frame, qt, timeout=Duration(seconds=0.03)
                    )
                    tx = float(tf.transform.translation.x)
                    ty = float(tf.transform.translation.y)
                    q = tf.transform.rotation
                    yaw = _quat_to_yaw(q.z, q.w, q.x, q.y)
                    return target, tx, ty, yaw, True
                except TransformException:
                    continue
        return self.odom_frame, 0.0, 0.0, 0.0, False

    def _record_tracks(self, x: float, y: float, yaw: float, now: float) -> None:
        # 1) 小车轨迹
        if (
            not self._robot_path
            or math.hypot(x - self._robot_path[-1][0], y - self._robot_path[-1][1]) >= self.track_min_step
        ):
            self._robot_path.append([round(x, 3), round(y, 3)])
            if len(self._robot_path) > self.max_track_pts:
                self._robot_path = self._robot_path[-self.max_track_pts:]

        # 2) 红外黑线世界坐标投影
        if (now - self._ir_ts) <= 1.0 and self._ir_data:
            is_lost = bool(self._ir_data.get('is_lost', False))
            err = float(self._ir_data.get('err', 0.0))
            # err 左负右正；在车体坐标系(前+x, 左+y)中，黑线在左侧则 y 为正 -> y_local = -err * scale
            lx_local = self.ir_offset_x
            ly_local = -err * self.ir_lat_scale if not is_lost else 0.0
            cos_y, sin_y = math.cos(yaw), math.sin(yaw)
            wx = x + lx_local * cos_y - ly_local * sin_y
            wy = y + lx_local * sin_y + ly_local * cos_y
            on_line = 0 if is_lost else 1
            if (
                not self._line_pts
                or math.hypot(wx - self._line_pts[-1][0], wy - self._line_pts[-1][1]) >= self.track_min_step
            ):
                self._line_pts.append([round(wx, 3), round(wy, 3), on_line])
                if len(self._line_pts) > self.max_track_pts:
                    self._line_pts = self._line_pts[-self.max_track_pts:]
            # 红外压线时作为物理真值强锚点写入全局黑线置信度栅格
            if on_line == 1:
                gx = int(math.floor(wx / self._lane_res))
                gy = int(math.floor(wy / self._lane_res))
                cell = (gx, gy)
                self._lane_cells[cell] = min(10.0, self._lane_cells.get(cell, 0.0) + 2.5)
                self._lane_hits[cell] = max(self.lane_confirm_hits, self._lane_hits.get(cell, 0) + 1)
                self._lane_ir_anchors.add(cell)
                self._lane_dirty = True

    def _cam_fov_half_y(self, lx: float) -> float:
        """根据低头相机几何估算地面距离 lx 处保守可见半宽，保证写入区与擦除区完全对称。"""
        zc = max(0.05, (lx - 0.10) * 0.8572 + 0.135 * 0.5150)
        return min(self.lane_y_half, max(0.08, zc * 0.676 * 0.88))

    def _fuse_vision_lane(self, x: float, y: float, yaw: float, now: float) -> None:
        """将视觉 IPM 提取的单像素黑线按图像时间戳投影至全局 SLAM 坐标系，对称擦除误检。"""
        # 估算当前角速度（防急转时图像时间差造成地图拖影）
        if self._prev_pose_yaw is not None and (now - self._prev_pose_ts) > 1e-3:
            dyaw = math.atan2(math.sin(yaw - self._prev_pose_yaw), math.cos(yaw - self._prev_pose_yaw))
            self._est_wz = abs(dyaw) / (now - self._prev_pose_ts)
        self._prev_pose_yaw = yaw
        self._prev_pose_ts = now

        self._vision_lane_live_world = []
        if (now - self._vision_lane_ts) > 0.6 or not self._vision_lane_data:
            return
        if not bool(self._vision_lane_data.get('gimbal_ready', False)):
            return

        # 尽量使用图像采集时刻的精确 TF，显著消除运动滞后导致的双影/变粗
        img_stamp = float(self._vision_lane_data.get('img_stamp', 0.0))
        _, px, py, pyaw, img_tf_ok = self._lookup_pose(img_stamp if img_stamp > 1e8 else None)
        if not img_tf_ok:
            px, py, pyaw = x, y, yaw

        pts_base = self._vision_lane_data.get('pts_base', [])
        free_poly = self._vision_lane_data.get('free_poly', [])
        cos_y, sin_y = math.cos(pyaw), math.sin(pyaw)

        hit_weights: Dict[Tuple[int, int], float] = {}
        for pt in pts_base:
            if len(pt) < 2:
                continue
            xb, yb = float(pt[0]), float(pt[1])
            if xb < 0.14 or xb > 0.85:
                continue
            wx = px + xb * cos_y - yb * sin_y
            wy = py + xb * sin_y + yb * cos_y
            self._vision_lane_live_world.append([round(wx, 3), round(wy, 3)])

            # 仅把高精度可视区内的点写入全局地图（视觉为主，近距高权、远距适度衰减）
            if self.lane_x_min <= xb <= self.lane_x_max and abs(yb) <= self._cam_fov_half_y(xb):
                gx = int(math.floor(wx / self._lane_res))
                gy = int(math.floor(wy / self._lane_res))
                # 距离越近权重越高：0.15m -> 1.55，0.72m -> 0.85
                t_dist = (xb - self.lane_x_min) / max(1e-4, self.lane_x_max - self.lane_x_min)
                weight = 1.55 - 0.70 * max(0.0, min(1.0, t_dist))
                cell = (gx, gy)
                if weight > hit_weights.get(cell, 0.0):
                    hit_weights[cell] = weight

        # 若车身角速度极端过大或同一帧图像已被融合过，仅更新实时显示，不重复写入地图
        if self._est_wz > self.lane_max_write_wz:
            return
        if img_stamp > 0.0 and abs(img_stamp - self._last_fused_img_stamp) < 1e-4:
            return
        if img_stamp > 0.0:
            self._last_fused_img_stamp = img_stamp

        hit_cells = set(hit_weights.keys())
        # 1) 对当前视野命中的黑线格加分，并对 4 邻域做轻柔高斯扩展（解决细线 1 格抖动无法累积的问题；
        #    后续 Zhang-Suen 细化会自动压回严格 1 格宽中心线，绝不会变粗）
        for (gx, gy), w in hit_weights.items():
            cell = (gx, gy)
            self._lane_cells[cell] = min(10.0, self._lane_cells.get(cell, 0.0) + w)
            self._lane_hits[cell] = min(50, self._lane_hits.get(cell, 0) + 1)
            side_w = 0.55 * w
            for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb = (gx + ox, gy + oy)
                if nb in hit_weights:
                    continue
                prev_s = self._lane_cells.get(nb, 0.0)
                self._lane_cells[nb] = min(10.0, prev_s + side_w)
                if prev_s >= 0.6:
                    self._lane_hits[nb] = min(50, self._lane_hits.get(nb, 0) + 1)

        # 2) 温和对称视野 + 激光雷达自由空间负向擦除（保护命中点 2 格内不误擦，抗 2~4cm 帧间微抖）
        to_delete = []
        for cell, score in list(self._lane_cells.items()):
            if cell in hit_cells or cell in self._lane_ir_anchors:
                continue
            cwx = (cell[0] + 0.5) * self._lane_res
            cwy = (cell[1] + 0.5) * self._lane_res
            dx = cwx - px
            dy = cwy - py
            # 转回图像时刻的 base_footprint
            lx = dx * cos_y + dy * sin_y
            ly = -dx * sin_y + dy * cos_y
            if self.lane_x_min <= lx <= self.lane_x_max and abs(ly) <= self._cam_fov_half_y(lx):
                # 仅在激光雷达确认无遮挡的空地区域执行擦除，避免误擦障碍物后的真实道路
                if free_poly and not _point_in_polygon(lx, ly, free_poly):
                    continue
                near_hit = any(
                    (cell[0] + ox, cell[1] + oy) in hit_cells
                    for ox in (-2, -1, 0, 1, 2)
                    for oy in (-2, -1, 0, 1, 2)
                )
                if not near_hit:
                    new_score = score - self.lane_clear_decay
                    if new_score <= 0.0:
                        to_delete.append(cell)
                    else:
                        self._lane_cells[cell] = new_score
        for cell in to_delete:
            self._lane_cells.pop(cell, None)
            self._lane_hits.pop(cell, None)

        # 控制稀疏格上限（优先保留红外锚点与高分格）
        if len(self._lane_cells) > 4500:
            sorted_items = sorted(
                self._lane_cells.items(),
                key=lambda kv: (kv[0] in self._lane_ir_anchors, kv[1]),
                reverse=True,
            )[:3800]
            kept_keys = {k for k, _ in sorted_items}
            self._lane_cells = dict(sorted_items)
            self._lane_hits = {k: self._lane_hits.get(k, 1) for k in kept_keys}
            self._lane_ir_anchors.intersection_update(kept_keys)

        self._lane_dirty = True

    def _export_global_lane_topology(self) -> Dict[str, Any]:
        """导出经去孤岛、骨架细化、毛刺剪枝与路口识别净化后的全局道路层。"""
        if not self._lane_dirty:
            return self._cached_lane_topology

        confirmed: Dict[Tuple[int, int], float] = {}
        for cell, score in self._lane_cells.items():
            hits = self._lane_hits.get(cell, 0)
            if (cell in self._lane_ir_anchors and score >= 1.5) or (
                score >= self.lane_confirm_score and hits >= self.lane_confirm_hits
            ):
                confirmed[cell] = score

        self._cached_lane_topology = extract_clean_lane_topology(
            confirmed_cells=confirmed,
            res=self._lane_res,
            ir_anchors=self._lane_ir_anchors,
            min_component_span_m=self.lane_min_comp_span,
            min_component_pixels=self.lane_min_comp_px,
            spur_prune_length_m=self.lane_spur_prune_m,
            junction_cluster_radius_m=self.lane_junc_cluster_m,
            max_export_points=1200,
        )
        self._lane_dirty = False
        return self._cached_lane_topology

    @staticmethod
    def _default_marker_label(mid: int, mtype: str, color: str) -> str:
        cname_map = {'RED': '红球', 'BLUE': '蓝球', 'GREEN': '绿球'}
        cn = cname_map.get(color.upper(), '')
        if mtype == 'FINISH':
            return f'终点区({cn})' if cn else '终点区'
        return f'消杀区#{mid}({cn})' if cn else f'消杀区#{mid}'

    def add_semantic_marker(
        self,
        mtype: str,
        x: float,
        y: float,
        status: str = 'PENDING',
        color: str = '',
        label: str = '',
        nav_xy: Optional[Tuple[float, float]] = None,
        lock_nav: bool = False,
        force_new: bool = False,
    ) -> Dict[str, Any]:
        """写入或平滑融合 SLAM 语义地标（同时记录球体世界坐标与无碰停靠导航坐标）。"""
        mtype_u = str(mtype).upper()
        color_u = str(color).upper()
        nx = round(float(nav_xy[0]) if nav_xy is not None else float(x), 3)
        ny = round(float(nav_xy[1]) if nav_xy is not None else float(y), 3)

        if not force_new:
            best_m: Optional[Dict[str, Any]] = None
            best_d = float('inf')
            for m in self._markers:
                if m.get('type') != mtype_u:
                    continue
                d = math.hypot(x - float(m['x']), y - float(m['y']))
                m_color = str(m.get('color', '')).upper()
                # 同色或在同类型无色情况下用完整融合半径；异色球仅极近距(<0.18m)才合并，避免红/蓝球误合并
                merge_r = self.marker_merge_dist
                if color_u and m_color and color_u != m_color:
                    merge_r = min(0.18, self.marker_merge_dist)
                if d <= merge_r and d < best_d:
                    best_d = d
                    best_m = m

            if best_m is not None:
                best_m['x'] = round(0.70 * float(best_m['x']) + 0.30 * float(x), 3)
                best_m['y'] = round(0.70 * float(best_m['y']) + 0.30 * float(y), 3)
                if color_u and not best_m.get('color'):
                    best_m['color'] = color_u
                    best_m['label'] = label or self._default_marker_label(
                        int(best_m['id']), mtype_u, color_u
                    )
                if lock_nav:
                    best_m['nav_x'] = nx
                    best_m['nav_y'] = ny
                    best_m['nav_locked'] = True
                elif not best_m.get('nav_locked', False) and nav_xy is not None:
                    best_m['nav_x'] = round(0.70 * float(best_m.get('nav_x', nx)) + 0.30 * nx, 3)
                    best_m['nav_y'] = round(0.70 * float(best_m.get('nav_y', ny)) + 0.30 * ny, 3)
                if status == 'DONE':
                    best_m['status'] = 'DONE'
                elif status == 'DISINFECTING' and best_m.get('status') != 'DONE':
                    best_m['status'] = 'DISINFECTING'
                best_m['obs_count'] = int(best_m.get('obs_count', 1)) + 1
                best_m['ts'] = round(time.time(), 3)
                return best_m

        mid = self._next_marker_id
        self._next_marker_id += 1
        item: Dict[str, Any] = {
            'id': mid,
            'type': mtype_u,
            'color': color_u,
            'label': label or self._default_marker_label(mid, mtype_u, color_u),
            'x': round(float(x), 3),
            'y': round(float(y), 3),
            'nav_x': nx,
            'nav_y': ny,
            'nav_locked': bool(lock_nav),
            'status': status,
            'obs_count': 1,
            'ts': round(time.time(), 3),
        }
        self._markers.append(item)
        self.get_logger().info(
            f"[综合地图] 新增语义地标 {item['label']} @ ({item['x']:.2f}, {item['y']:.2f}) | 停靠位=({item['nav_x']:.2f}, {item['nav_y']:.2f})"
        )
        return item

    def _find_nearest_marker(
        self, x: float, y: float, mtype: str, color: str = '', max_dist: float = 0.85
    ) -> Optional[Dict[str, Any]]:
        color_u = color.upper()
        best: Optional[Dict[str, Any]] = None
        best_score = float('inf')
        for m in self._markers:
            if m.get('type') != mtype:
                continue
            d = math.hypot(x - float(m['x']), y - float(m['y']))
            if d > max_dist:
                continue
            m_color = str(m.get('color', '')).upper()
            # 同色优先
            penalty = 0.0 if (not color_u or not m_color or color_u == m_color) else 0.35
            if (d + penalty) < best_score:
                best_score = d + penalty
                best = m
        return best

    def _update_markers(self, x: float, y: float, yaw: float, now: float) -> None:
        """将视觉+雷达校核确认的红/蓝消杀区与绿球终点自动投影并标注到 SLAM 地图。"""
        if not self.enable_marker_mapping:
            return

        fsm_state = str(self._fsm_data.get('state', ''))
        fsm_color = str(self._fsm_data.get('target_color', '')).upper()

        # 1) 实时融合事件发现即标（过滤过远或未校核目标）
        if self._fusion_data and (now - self._fusion_ts) <= 0.8:
            ev_type = str(self._fusion_data.get('event_type', ''))
            verified = bool(self._fusion_data.get('verified', False))
            dist_m = float(self._fusion_data.get('dist_m', 9.99))
            ang_deg = float(self._fusion_data.get('angle_deg', 0.0))
            ev_color = str(self._fusion_data.get('target_color', '')).upper()

            if verified and ev_type in (EVENT_DISINFECT_TARGET, EVENT_FINISH_TARGET) and 0.05 <= dist_m <= 0.62:
                mtype = 'DISINFECT' if ev_type == EVENT_DISINFECT_TARGET else 'FINISH'
                # fusion angle_deg 为“左负右正”，转为标准 REP-103 逆时针角（左正右负）
                world_ang = yaw - math.radians(ang_deg)
                bx = x + dist_m * math.cos(world_ang)
                by = y + dist_m * math.sin(world_ang)
                # 若正处于实车停靠消杀/完工态，锁定当前车体位姿为无碰停靠点；否则取球前 0.28m 来向位姿
                in_dock = (
                    (mtype == 'DISINFECT' and fsm_state == STATE_DISINFECTING)
                    or (mtype == 'FINISH' and fsm_state == STATE_FINISHED)
                )
                if in_dock:
                    nav_xy = (x, y)
                else:
                    dock_d = max(0.0, dist_m - 0.28)
                    nav_xy = (x + dock_d * math.cos(world_ang), y + dock_d * math.sin(world_ang))
                init_status = 'DISINFECTING' if (mtype == 'DISINFECT' and fsm_state == STATE_DISINFECTING) else (
                    'DONE' if (mtype == 'FINISH' and fsm_state == STATE_FINISHED) else 'PENDING'
                )
                mk = self.add_semantic_marker(
                    mtype=mtype,
                    x=bx,
                    y=by,
                    status=init_status,
                    color=ev_color,
                    nav_xy=nav_xy,
                    lock_nav=in_dock,
                )
                if mtype == 'DISINFECT' and fsm_state == STATE_DISINFECTING:
                    self._active_disinfect_marker_id = int(mk['id'])

        # 2) 状态机进入 DISINFECTING：确保必有标记且锁定当前车体停靠点
        if fsm_state == STATE_DISINFECTING and self._prev_fsm_state != STATE_DISINFECTING:
            near = self._find_nearest_marker(x, y, 'DISINFECT', color=fsm_color, max_dist=0.85)
            if near is not None:
                near['nav_x'] = round(x, 3)
                near['nav_y'] = round(y, 3)
                near['nav_locked'] = True
                if near.get('status') != 'DONE':
                    near['status'] = 'DISINFECTING'
                self._active_disinfect_marker_id = int(near['id'])
            else:
                # 兜底：若刚完成绕障/恢复后直接进入消杀，在车头正前 0.30m 补建标记
                bx = x + 0.30 * math.cos(yaw)
                by = y + 0.30 * math.sin(yaw)
                mk = self.add_semantic_marker(
                    mtype='DISINFECT',
                    x=bx,
                    y=by,
                    status='DISINFECTING',
                    color=fsm_color if fsm_color in ('RED', 'BLUE') else '',
                    nav_xy=(x, y),
                    lock_nav=True,
                )
                self._active_disinfect_marker_id = int(mk['id'])

        # 3) 状态机离开 DISINFECTING（非故障急停）：将当前消杀点标记为 DONE
        if self._prev_fsm_state == STATE_DISINFECTING and fsm_state != STATE_DISINFECTING:
            if fsm_state != STATE_FAULT_STOP and self._active_disinfect_marker_id is not None:
                for m in self._markers:
                    if int(m.get('id', -1)) == self._active_disinfect_marker_id:
                        m['status'] = 'DONE'
                        m['ts'] = round(now, 3)
                        break
            self._active_disinfect_marker_id = None

        # 4) 状态机进入 FINISHED：锁定绿色终点区坐标与停靠位
        if fsm_state == STATE_FINISHED and self._prev_fsm_state != STATE_FINISHED:
            near = self._find_nearest_marker(x, y, 'FINISH', color='GREEN', max_dist=0.85)
            if near is not None:
                near['nav_x'] = round(x, 3)
                near['nav_y'] = round(y, 3)
                near['nav_locked'] = True
                near['status'] = 'DONE'
            else:
                bx = x + 0.30 * math.cos(yaw)
                by = y + 0.30 * math.sin(yaw)
                self.add_semantic_marker(
                    mtype='FINISH',
                    x=bx,
                    y=by,
                    status='DONE',
                    color='GREEN',
                    nav_xy=(x, y),
                    lock_nav=True,
                )

        self._prev_fsm_state = fsm_state

    def _project_scan(self, x: float, y: float, yaw: float, now: float) -> List[List[float]]:
        if self._last_scan is None or (now - self._last_scan_ts) > 1.5:
            return []
        scan = self._last_scan
        r_min = max(0.05, float(scan.range_min))
        r_max = min(5.0, float(scan.range_max) if scan.range_max > r_min else 5.0)
        pts: List[List[float]] = []
        for idx in range(0, len(scan.ranges), self.scan_step):
            dist = scan.ranges[idx]
            if not math.isfinite(dist) or dist <= r_min or dist >= r_max:
                continue
            raw_deg = math.degrees(scan.angle_min + idx * scan.angle_increment)
            aligned_deg = _normalize_deg(raw_deg + self.lidar_offset_deg)
            # 转为标准 REP-103 逆时针角（左正右负）
            ccw_rad = math.radians(aligned_deg if self.lidar_ccw_positive else -aligned_deg)
            world_ang = yaw + ccw_rad
            pts.append([round(x + dist * math.cos(world_ang), 3), round(y + dist * math.sin(world_ang), 3)])
        return pts

    def _on_timer(self) -> None:
        now = time.time()
        frame, x, y, yaw, tf_ok = self._lookup_pose()
        if tf_ok:
            self._record_tracks(x, y, yaw, now)
            self._fuse_vision_lane(x, y, yaw, now)
            self._update_markers(x, y, yaw, now)
        scan_pts = self._project_scan(x, y, yaw, now) if tf_ok else []
        if self._raw_grid is not None:
            self._build_dynamic_grid_and_png(x, y, scan_pts)

        lane_topo = self._export_global_lane_topology()
        global_lane_pts = lane_topo['points']
        lane_segments = lane_topo['segments']
        lane_junctions = lane_topo['junctions']
        payload = {
            'frame': frame,
            'tf_ok': tf_ok,
            'slam_ready': self._grid_meta is not None,
            'pose': {
                'x': round(x, 3),
                'y': round(y, 3),
                'yaw_deg': round(math.degrees(yaw), 1),
                'state': str(self._fsm_data.get('state', 'IDLE')),
                'led': str(self._fsm_data.get('led', 'OFF')),
            },
            'grid': self._grid_meta,
            'grid_png_b64': self._grid_png_b64,
            'scan_pts': scan_pts,
            'robot_path': self._robot_path,
            'line_pts': self._line_pts,
            'vision_lane_pts': global_lane_pts,
            'lane_segments': lane_segments,
            'lane_junctions': lane_junctions,
            'vision_lane_live': self._vision_lane_live_world,
            'vision_lane_meta': {
                'detected': bool(self._vision_lane_data.get('detected', False)),
                'gimbal_mode': str(self._vision_lane_data.get('gimbal_mode', 'UNKNOWN')),
                'gimbal_ready': bool(self._vision_lane_data.get('gimbal_ready', False)),
                'curve_type': str(self._vision_lane_data.get('curve_type', 'NONE')),
                'heading_deg': float(self._vision_lane_data.get('heading_deg', 0.0)),
                'lookahead_err_m': float(self._vision_lane_data.get('lookahead_err_m', 0.0)),
                'global_cells': len(global_lane_pts),
                'junction_count': len(lane_junctions),
            },
            'markers': self._markers,
            'nav': {
                'status': self._nav_data.get('status', 'IDLE'),
                'active': bool(self._nav_data.get('active', False)),
                'message': self._nav_data.get('message', ''),
                'goal': self._nav_data.get('goal', None),
                'goal_label': self._nav_data.get('goal_label', ''),
                'marker_id': self._nav_data.get('marker_id', None),
                'auto_disinfect': bool(self._nav_data.get('auto_disinfect', False)),
                'dist_to_goal_m': self._nav_data.get('dist_to_goal_m', 0.0),
                'path': self._nav_data.get('path', []),
            },
            'ts': round(now, 3),
        }
        msg = String()
        msg.data = dumps_json(payload)
        self.pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SemanticMapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
