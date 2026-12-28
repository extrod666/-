#!/usr/bin/env python3
"""独立视觉黑线 IPM 鸟瞰图识别与云台模式控制节点。

核心职责：
1. 管理云台 2-DOF 舵机模式（严格互斥）：
   - LINE（低头巡线角：id1_yaw=1500, id2_pitch=1800）：允许黑线 IPM 提取与 SLAM 地图投影。
   - SCAN（平视识别角：id1_yaw=1500, id2_pitch=1500）：暂停黑线提取与地图投影，供后续消杀标识识别使用。
2. 利用相机出厂内参 + 逆透视变换（IPM）将地面图像投影到车体坐标系（base_footprint）鸟瞰图（BEV）。
3. 融合 2D 激光雷达 /scan_raw 构建自由空间多边形，自动屏蔽前方障碍物及周边家具阴影。
4. 在鸟瞰图中使用局部背景除法（抗蓝紫 LED 灯光与反光）+ 物理宽度过滤（去除瓷砖缝）+ 行列双向扫描
   （兼容直道、弯道、90°直角弯与十字路口），输出车体系黑线点云、前瞻误差、切线角度与弯道类型。
"""

import math
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros_robot_controller_msgs.msg import PWMServoState, SetPWMServoState
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import String

from disinfect_car.lane_topology import zhang_suen_thinning
from disinfect_car.topics import (
    TOPIC_CAMERA_DEFAULT,
    TOPIC_GIMBAL_CMD,
    TOPIC_PWM_SERVO,
    TOPIC_SCAN_RAW,
    TOPIC_VISION_LANE,
    TOPIC_VISION_LANE_IMG,
    dumps_json,
    loads_json,
)


class VisionLaneNode(Node):
    def __init__(self) -> None:
        super().__init__('vision_lane_node')

        self.declare_parameter('camera_topic', TOPIC_CAMERA_DEFAULT)
        self.declare_parameter('camera_info_topic', '/ascamera/camera_publisher/rgb0/camera_info')
        self.declare_parameter('scan_topic', TOPIC_SCAN_RAW)

        self.declare_parameter('gimbal_yaw_id', 1)
        self.declare_parameter('gimbal_pitch_id', 2)
        self.declare_parameter('gimbal_yaw_center', 1500)
        self.declare_parameter('gimbal_pitch_line', 1800)
        self.declare_parameter('gimbal_pitch_scan', 1500)
        self.declare_parameter('gimbal_default_mode', 'LINE')
        self.declare_parameter('gimbal_settle_sec', 0.65)

        self.declare_parameter('cam_x_m', 0.10)
        self.declare_parameter('cam_h_m', 0.135)
        self.declare_parameter('cam_pitch_deg', 31.0)

        self.declare_parameter('bev_x_min_m', 0.15)
        self.declare_parameter('bev_x_max_m', 0.90)
        self.declare_parameter('bev_y_half_m', 0.38)
        self.declare_parameter('bev_res_m', 0.0025)

        self.declare_parameter('lidar_angle_offset_deg', 0.0)
        self.declare_parameter('lidar_ccw_positive', True)
        self.declare_parameter('lidar_x_offset_m', -0.02)
        self.declare_parameter('lidar_margin_m', 0.045)

        self.declare_parameter('dark_ratio_thresh', 0.56)
        self.declare_parameter('min_floor_bg_luma', 95.0)
        self.declare_parameter('tape_width_min_m', 0.007)
        self.declare_parameter('tape_width_max_m', 0.042)
        self.declare_parameter('min_component_span_m', 0.065)
        self.declare_parameter('lookahead_dist_m', 0.30)
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('debug_rate_hz', 3.0)

        self.camera_topic = str(self.get_parameter('camera_topic').value)
        self.camera_info_topic = str(self.get_parameter('camera_info_topic').value)
        self.scan_topic = str(self.get_parameter('scan_topic').value)

        self.yaw_id = int(self.get_parameter('gimbal_yaw_id').value)
        self.pitch_id = int(self.get_parameter('gimbal_pitch_id').value)
        self.yaw_center = int(self.get_parameter('gimbal_yaw_center').value)
        self.pitch_line = int(self.get_parameter('gimbal_pitch_line').value)
        self.pitch_scan = int(self.get_parameter('gimbal_pitch_scan').value)
        self.gimbal_mode = str(self.get_parameter('gimbal_default_mode').value).upper()
        self.gimbal_settle_sec = float(self.get_parameter('gimbal_settle_sec').value)

        self.cam_x = float(self.get_parameter('cam_x_m').value)
        self.cam_h = float(self.get_parameter('cam_h_m').value)
        self.cam_pitch_deg = float(self.get_parameter('cam_pitch_deg').value)

        self.x_min = float(self.get_parameter('bev_x_min_m').value)
        self.x_max = float(self.get_parameter('bev_x_max_m').value)
        self.y_half = float(self.get_parameter('bev_y_half_m').value)
        self.res = float(self.get_parameter('bev_res_m').value)
        self.bev_h = int(round((self.x_max - self.x_min) / self.res))
        self.bev_w = int(round((2.0 * self.y_half) / self.res))

        self.lidar_offset_rad = math.radians(float(self.get_parameter('lidar_angle_offset_deg').value))
        self.lidar_ccw = bool(self.get_parameter('lidar_ccw_positive').value)
        self.lidar_x_offset = float(self.get_parameter('lidar_x_offset_m').value)
        self.lidar_margin = float(self.get_parameter('lidar_margin_m').value)

        self.dark_ratio_thresh = float(self.get_parameter('dark_ratio_thresh').value)
        self.min_floor_bg = float(self.get_parameter('min_floor_bg_luma').value)
        self.w_min_px = max(2, int(round(float(self.get_parameter('tape_width_min_m').value) / self.res)))
        self.w_max_px = max(self.w_min_px + 2, int(round(float(self.get_parameter('tape_width_max_m').value) / self.res)))
        self.min_comp_span_m = float(self.get_parameter('min_component_span_m').value)
        self.lookahead_dist = float(self.get_parameter('lookahead_dist_m').value)
        self.publish_debug = bool(self.get_parameter('publish_debug_image').value)
        self.debug_interval = 1.0 / max(0.5, float(self.get_parameter('debug_rate_hz').value))

        # Camera intrinsics (defaults from factory MentorPi camera_info)
        self.fx = 473.4507
        self.fy = 474.2169
        self.cx = 323.5512
        self.cy = 238.6016
        self.img_w = 640
        self.img_h = 480
        self._intrinsics_updated = False

        # Precompute IPM remap tables
        self._map_u: Optional[np.ndarray] = None
        self._map_v: Optional[np.ndarray] = None
        self._valid_mask: Optional[np.ndarray] = None
        self._rebuild_ipm_lut()

        # Precompute morphology kernels
        self._bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bridge_k = max(5, min(11, (self.w_max_px // 2) * 2 + 1))
        self._junction_bridge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bridge_k, bridge_k))

        # Runtime state
        self._bridge = CvBridge()
        self._latest_scan: Optional[LaserScan] = None
        self._latest_scan_ts = 0.0
        self._gimbal_moved_ts = 0.0
        self._gimbal_inited = False
        self._cur_pitch = self.pitch_line if self.gimbal_mode == 'LINE' else self.pitch_scan
        self._cur_yaw = self.yaw_center
        self._last_debug_ts = 0.0
        self._last_proc_ts = 0.0
        self._last_heading_rad = 0.0
        self._last_heading_ts = 0.0
        self._frame_count = 0
        self._fps_t0 = time.monotonic()
        self._fps = 0.0

        self.pub_lane = self.create_publisher(String, TOPIC_VISION_LANE, 10)
        self.pub_debug = self.create_publisher(Image, TOPIC_VISION_LANE_IMG, 2)
        self.pub_servo = self.create_publisher(SetPWMServoState, TOPIC_PWM_SERVO, 10)

        self.create_subscription(Image, self.camera_topic, self._on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, self.camera_info_topic, self._on_cam_info, 5)
        self.create_subscription(LaserScan, self.scan_topic, self._on_scan, qos_profile_sensor_data)
        self.create_subscription(String, TOPIC_GIMBAL_CMD, self._on_gimbal_cmd, 10)

        # Ensure gimbal moves to default mode once ros_robot_controller subscriber connects
        self._init_timer = self.create_timer(0.5, self._ensure_gimbal_init)

        self.get_logger().info(
            f'vision_lane_node started: BEV={self.bev_w}x{self.bev_h} ({self.res*1000:.1f}mm/px), '
            f'default_gimbal={self.gimbal_mode} (pitch={self._cur_pitch}, yaw={self._cur_yaw})'
        )

    def _rebuild_ipm_lut(self) -> None:
        rs = np.arange(self.bev_h, dtype=np.float32)
        cs = np.arange(self.bev_w, dtype=np.float32)
        cc, rr = np.meshgrid(cs, rs)
        x_b = self.x_max - (rr + 0.5) * self.res
        y_b = self.y_half - (cc + 0.5) * self.res

        dx = x_b - self.cam_x
        dy = y_b
        p_rad = math.radians(self.cam_pitch_deg)
        cp, sp = math.cos(p_rad), math.sin(p_rad)

        zc = dx * cp + self.cam_h * sp
        yc = self.cam_h * cp - dx * sp
        xc = -dy

        u = (self.fx * (xc / np.maximum(zc, 1e-4)) + self.cx).astype(np.float32)
        v = (self.fy * (yc / np.maximum(zc, 1e-4)) + self.cy).astype(np.float32)
        valid = (u >= 0) & (u < self.img_w) & (v >= 0) & (v < self.img_h) & (zc > 0.05)

        self._map_u = u
        self._map_v = v
        self._valid_mask = valid

    def _send_gimbal(self, pitch: int, yaw: int, duration: float = 0.35) -> None:
        msg = SetPWMServoState()
        msg.duration = float(duration)
        s1 = PWMServoState()
        s1.id = [self.yaw_id]
        s1.position = [int(yaw)]
        s2 = PWMServoState()
        s2.id = [self.pitch_id]
        s2.position = [int(pitch)]
        msg.state = [s1, s2]
        self.pub_servo.publish(msg)
        self._cur_pitch = int(pitch)
        self._cur_yaw = int(yaw)
        self._gimbal_moved_ts = time.monotonic()

    def _ensure_gimbal_init(self) -> None:
        if self._gimbal_inited:
            return
        if self.pub_servo.get_subscription_count() > 0:
            self._send_gimbal(self._cur_pitch, self._cur_yaw, 0.4)
            self._gimbal_inited = True
            self.get_logger().info(
                f'Gimbal initialized to mode={self.gimbal_mode} (pitch={self._cur_pitch}, yaw={self._cur_yaw})'
            )

    def _on_gimbal_cmd(self, msg: String) -> None:
        data = loads_json(msg.data)
        mode = str(data.get('mode', '')).upper()
        if mode == 'LINE':
            if self.gimbal_mode != 'LINE' or not self._gimbal_inited:
                self.gimbal_mode = 'LINE'
                self._send_gimbal(self.pitch_line, self.yaw_center, 0.35)
                self._gimbal_inited = True
                self.get_logger().info(f'Gimbal switched -> LINE (pitch={self.pitch_line})')
        elif mode == 'SCAN':
            if self.gimbal_mode != 'SCAN' or not self._gimbal_inited:
                self.gimbal_mode = 'SCAN'
                self._send_gimbal(self.pitch_scan, self.yaw_center, 0.35)
                self._gimbal_inited = True
                self.get_logger().info(f'Gimbal switched -> SCAN (pitch={self.pitch_scan})')
        elif 'pitch' in data or 'yaw' in data:
            p = int(data.get('pitch', self._cur_pitch))
            y = int(data.get('yaw', self._cur_yaw))
            p = max(1100, min(2000, p))
            y = max(1000, min(2000, y))
            self.gimbal_mode = 'LINE' if abs(p - self.pitch_line) <= 25 and abs(y - self.yaw_center) <= 25 else 'CUSTOM'
            self._send_gimbal(p, y, 0.35)
            self._gimbal_inited = True
            self.get_logger().info(f'Gimbal manual -> mode={self.gimbal_mode} (pitch={p}, yaw={y})')

    def _on_cam_info(self, msg: CameraInfo) -> None:
        if self._intrinsics_updated:
            return
        if len(msg.k) >= 9 and msg.k[0] > 10.0 and msg.k[4] > 10.0:
            self.fx = float(msg.k[0])
            self.fy = float(msg.k[4])
            self.cx = float(msg.k[2])
            self.cy = float(msg.k[5])
            self.img_w = int(msg.width) if msg.width > 0 else 640
            self.img_h = int(msg.height) if msg.height > 0 else 480
            self._rebuild_ipm_lut()
            self._intrinsics_updated = True

    def _on_scan(self, msg: LaserScan) -> None:
        self._latest_scan = msg
        self._latest_scan_ts = time.monotonic()

    def _build_lidar_free_mask(self) -> Tuple[np.ndarray, List[List[float]]]:
        """利用实时 2D 激光雷达在 BEV 上生成自由空间多边形，屏蔽前方障碍物及其阴影。"""
        now = time.monotonic()
        if self._latest_scan is None or (now - self._latest_scan_ts) > 1.5:
            return np.ones((self.bev_h, self.bev_w), dtype=bool), []

        scan = self._latest_scan
        poly_px: List[List[int]] = []
        poly_base: List[List[float]] = []

        # Origin (robot lidar position) in BEV pixel coordinates
        orig_c = int(round((self.y_half - 0.0) / self.res))
        orig_r = int(round((self.x_max - self.lidar_x_offset) / self.res))
        poly_px.append([orig_c, orig_r])

        # Sweep from -85 deg (right) to +85 deg (left) in base_footprint frame
        n = len(scan.ranges)
        # Collect (angle_base, range_clamped)
        rays: List[Tuple[float, float]] = []
        for i, r in enumerate(scan.ranges):
            ang_raw = scan.angle_min + i * scan.angle_increment
            ang = ang_raw + self.lidar_offset_rad
            if not self.lidar_ccw:
                ang = -ang
            ang = math.atan2(math.sin(ang), math.cos(ang))
            if abs(ang) > math.radians(82.0):
                continue
            if not math.isfinite(r) or r <= scan.range_min:
                dist = 1.5
            else:
                dist = max(0.05, min(1.5, float(r) - self.lidar_margin))
            rays.append((ang, dist))

        if len(rays) < 8:
            return np.ones((self.bev_h, self.bev_w), dtype=bool), []

        rays.sort(key=lambda item: item[0])
        for ang, dist in rays:
            xb = self.lidar_x_offset + dist * math.cos(ang)
            yb = dist * math.sin(ang)
            c = int(round((self.y_half - yb) / self.res))
            r_px = int(round((self.x_max - xb) / self.res))
            poly_px.append([c, r_px])

        # Downsampled closed fan polygon in base_footprint for map negative clearing
        poly_base.append([round(self.lidar_x_offset, 3), 0.0])
        step = max(1, len(rays) // 16)
        for ang, dist in rays[::step]:
            d_clip = min(dist, self.x_max)
            xb = self.lidar_x_offset + d_clip * math.cos(ang)
            yb = d_clip * math.sin(ang)
            poly_base.append([round(xb, 3), round(yb, 3)])

        mask = np.zeros((self.bev_h, self.bev_w), dtype=np.uint8)
        pts_arr = np.array([poly_px], dtype=np.int32)
        cv2.fillPoly(mask, pts_arr, 255)
        return (mask > 0), poly_base

    def _extract_lane_points(self, clean_mask: np.ndarray) -> Tuple[List[Tuple[float, float]], np.ndarray]:
        """行列双向宽度过滤 + 路口中心受控桥接 + Zhang-Suen 单像素骨架提取。

        兼容直道、大弯、90° 直角弯、丁字路口与十字路口，同时剔除粗大阴影与短小杂斑。
        """
        cand_mask = np.zeros_like(clean_mask)

        # 1. Row-wise scan (captures vertical / longitudinal segments)
        for r in range(0, self.bev_h, 2):
            row = clean_mask[r, :]
            if not np.any(row):
                continue
            diff = np.diff(np.concatenate(([0], (row > 0).astype(np.int8), [0])))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            for s, e in zip(starts, ends):
                w = e - s
                if self.w_min_px <= w <= self.w_max_px:
                    cand_mask[r, s:e] = 255

        # 2. Column-wise scan (captures horizontal / 90-deg turn / intersection segments)
        for c in range(0, self.bev_w, 2):
            col = clean_mask[:, c]
            if not np.any(col):
                continue
            diff = np.diff(np.concatenate(([0], (col > 0).astype(np.int8), [0])))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            for s, e in zip(starts, ends):
                h = e - s
                if self.w_min_px <= h <= self.w_max_px:
                    cand_mask[s:e, c] = 255

        # 3. 先补 step=2 间隔，再用受 clean_mask 约束的闭运算无损桥接十字/丁字交点核心
        #    （大面积阴影周遭无细线，cand_mask 为空，因此绝不会被误桥接进来）
        cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_CLOSE, self._open_kernel)
        bridged = cv2.morphologyEx(cand_mask, cv2.MORPH_CLOSE, self._junction_bridge_kernel)
        cand_mask = cv2.bitwise_and(bridged, clean_mask)

        # 4. 连通域面积与物理跨度过滤（拒绝瓷砖暗斑、孤立短噪点）
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cand_mask, connectivity=8)
        filtered = np.zeros_like(cand_mask)
        min_area_px = max(45, self.w_min_px * 14)
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            span_m = math.hypot(bw, bh) * self.res
            if area >= min_area_px and span_m >= self.min_comp_span_m:
                filtered[labels == lbl] = 255

        if not np.any(filtered):
            return [], filtered

        # 5. 降采样至 5mm/px 后做 Zhang-Suen 单像素骨架化，彻底消除斜线/拐角处点云变厚
        ds = 2
        small_w = max(2, self.bev_w // ds)
        small_h = max(2, self.bev_h // ds)
        small_mask = cv2.resize(filtered, (small_w, small_h), interpolation=cv2.INTER_AREA)
        skel_small = zhang_suen_thinning((small_mask > 64).astype(np.uint8) * 255, max_iters=24)

        # 按 ~1.5cm 网格（3 个 5mm 像素）均匀采样单中心线点
        pts: List[Tuple[float, float]] = []
        seen_cells = set()
        ys, xs = np.nonzero(skel_small)
        for rs_i, cs_i in zip(ys.tolist(), xs.tolist()):
            key = (rs_i // 3, cs_i // 3)
            if key in seen_cells:
                continue
            seen_cells.add(key)
            r_full = (rs_i + 0.5) * ds
            c_full = (cs_i + 0.5) * ds
            xb = self.x_max - r_full * self.res
            yb = self.y_half - c_full * self.res
            pts.append((xb, yb))

        return pts, filtered

    def _analyze_lane_geometry(
        self, pts: List[Tuple[float, float]]
    ) -> Tuple[bool, float, float, float, float, str]:
        """根据车体系黑线点集计算前瞻目标点、切线航向角与弯道形态。"""
        if len(pts) < 4:
            return False, 0.0, 0.0, 0.0, 0.0, 'NONE'

        arr = np.array(pts, dtype=np.float64)  # columns: x, y
        xs = arr[:, 0]
        ys = arr[:, 1]

        # 1. Select lookahead target point near lookahead_dist_m
        # Prefer points close to lookahead_dist; if furthest point is closer, use furthest
        max_x = float(np.max(xs))
        min_x = float(np.min(xs))
        target_x = min(self.lookahead_dist, max_x)
        near_mask = np.abs(xs - target_x) <= 0.045
        if np.any(near_mask):
            cand = arr[near_mask]
            # Pick point closest to center y=0 if multiple branches exist (e.g. intersection)
            idx = int(np.argmin(np.abs(cand[:, 1])))
            x_look, y_look = float(cand[idx, 0]), float(cand[idx, 1])
        else:
            idx = int(np.argmin(np.abs(xs - target_x)))
            x_look, y_look = float(xs[idx]), float(ys[idx])

        # 2. Fit near heading (from lower half of visible lane) using ambiguity-free PCA
        mid_x = 0.5 * (min_x + max_x)
        near_pts = arr[xs <= max(mid_x, min_x + 0.12)]
        if len(near_pts) < 3:
            near_pts = arr
        raw_heading_rad = self._pca_heading(near_pts, y_hint=float(np.mean(ys)), prev_heading=self._last_heading_rad)
        now_m = time.monotonic()
        if (now_m - self._last_heading_ts) < 0.6:
            heading_rad = 0.65 * raw_heading_rad + 0.35 * self._last_heading_rad
        else:
            heading_rad = raw_heading_rad
        heading_rad = max(-math.radians(65.0), min(math.radians(65.0), heading_rad))
        self._last_heading_rad = heading_rad
        self._last_heading_ts = now_m

        # 3. Classify curve type (STRAIGHT / LEFT_CURVE / RIGHT_CURVE / LEFT_90 / RIGHT_90 / INTERSECTION)
        far_pts = arr[xs >= min(mid_x, max_x - 0.12)]
        y_span_far = float(np.max(far_pts[:, 1]) - np.min(far_pts[:, 1])) if len(far_pts) >= 3 else 0.0
        far_mean_y = float(np.mean(far_pts[:, 1])) if len(far_pts) > 0 else 0.0

        curve_type = 'STRAIGHT'
        if y_span_far >= 0.18:
            # Wide horizontal spread ahead -> intersection or 90-degree turn
            left_ext = float(np.max(far_pts[:, 1]))
            right_ext = float(-np.min(far_pts[:, 1]))
            if left_ext >= 0.10 and right_ext >= 0.10:
                curve_type = 'INTERSECTION'
            elif left_ext > right_ext:
                curve_type = 'LEFT_90'
            else:
                curve_type = 'RIGHT_90'
        elif abs(heading_rad) > math.radians(20.0) or abs(far_mean_y) > 0.08:
            curve_type = 'LEFT_CURVE' if (far_mean_y > 0.0 or heading_rad > 0.0) else 'RIGHT_CURVE'

        # Signed lateral error at lookahead (positive = line is to the left -> turn left, +angular_z)
        return True, x_look, y_look, heading_rad, float(y_look), curve_type

    @staticmethod
    def _pca_heading(pts: np.ndarray, y_hint: float = 0.0, prev_heading: float = 0.0) -> float:
        mean = np.mean(pts, axis=0)
        centered = pts - mean
        cov = np.cov(centered.T)
        if cov.ndim < 2:
            return 0.0
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal = eigvecs[:, int(np.argmax(eigvals))]
        # 防止在横向黑线 / 90° 弯道处 principal[0]≈0 引起 ±90° 符号剧烈翻转
        if abs(principal[0]) >= 0.25:
            if principal[0] < 0:
                principal = -principal
        else:
            # 近乎垂直于车头的横线：优先按黑线整体偏向（左正右负）定符号，居中则保持连续性
            if abs(y_hint) > 0.04:
                desired_sign = 1.0 if y_hint > 0.0 else -1.0
            elif abs(prev_heading) > math.radians(15.0):
                desired_sign = 1.0 if prev_heading > 0.0 else -1.0
            else:
                return 0.0
            if principal[1] * desired_sign < 0:
                principal = -principal
        return float(math.atan2(principal[1], principal[0]))

    def _on_image(self, msg: Image) -> None:
        now = time.monotonic()
        # Cap processing rate to ~12 Hz to leave ample CPU headroom on Pi 5
        if (now - self._last_proc_ts) < 0.08:
            return
        self._last_proc_ts = now

        # Update FPS
        self._frame_count += 1
        if now - self._fps_t0 >= 1.0:
            self._fps = self._frame_count / (now - self._fps_t0)
            self._frame_count = 0
            self._fps_t0 = now

        gimbal_settled = self._gimbal_inited and ((now - self._gimbal_moved_ts) >= self.gimbal_settle_sec)
        gimbal_ready = (self.gimbal_mode == 'LINE') and gimbal_settled

        if not gimbal_ready:
            # Strict mutual exclusion: do not extract/project lane when gimbal is in SCAN or moving
            payload = {
                'detected': False,
                'gimbal_mode': self.gimbal_mode,
                'gimbal_ready': False,
                'pitch': self._cur_pitch,
                'yaw': self._cur_yaw,
                'curve_type': 'PAUSED',
                'lookahead_x': 0.0,
                'lookahead_y': 0.0,
                'lookahead_err_m': 0.0,
                'heading_deg': 0.0,
                'point_count': 0,
                'pts_base': [],
                'free_poly': [],
                'fps': round(self._fps, 1),
                'img_stamp': float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9,
                'ts': round(time.time(), 3),
            }
            out = String()
            out.data = dumps_json(payload)
            self.pub_lane.publish(out)
            return

        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().warning(f'cv_bridge failed: {exc}')
            return

        if frame.shape[1] != self.img_w or frame.shape[0] != self.img_h:
            self.img_w = frame.shape[1]
            self.img_h = frame.shape[0]
            self._rebuild_ipm_lut()

        # 1. Warp to BEV
        bev = cv2.remap(
            frame,
            self._map_u,
            self._map_v,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(128, 128, 128),
        )

        # 2. LiDAR free-space polygon mask
        lidar_free, free_poly = self._build_lidar_free_mask()
        active_mask = self._valid_mask & lidar_free

        # 3. Illumination-invariant dark tape segmentation
        bev_gray = cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg = cv2.morphologyEx(bev_gray, cv2.MORPH_CLOSE, self._bg_kernel)
        ratio = bev_gray / np.maximum(bg, 1.0)
        dark = ((ratio < self.dark_ratio_thresh) & (bg >= self.min_floor_bg) & active_mask).astype(np.uint8) * 255
        clean = cv2.morphologyEx(dark, cv2.MORPH_OPEN, self._open_kernel)

        # 4. Extract black tape center points & geometry
        pts, filtered_mask = self._extract_lane_points(clean)
        detected, x_look, y_look, heading_rad, err_m, curve_type = self._analyze_lane_geometry(pts)

        # Downsample points for JSON transport (max 120 pts)
        step = max(1, len(pts) // 120)
        pts_json = [[round(p[0], 3), round(p[1], 3)] for p in pts[::step]]

        payload = {
            'detected': detected,
            'gimbal_mode': self.gimbal_mode,
            'gimbal_ready': True,
            'pitch': self._cur_pitch,
            'yaw': self._cur_yaw,
            'curve_type': curve_type,
            'lookahead_x': round(x_look, 3),
            'lookahead_y': round(y_look, 3),
            'lookahead_err_m': round(err_m, 3),
            'heading_deg': round(math.degrees(heading_rad), 1),
            'point_count': len(pts),
            'pts_base': pts_json,
            'free_poly': free_poly,
            'fps': round(self._fps, 1),
            'img_stamp': float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9,
            'ts': round(time.time(), 3),
        }
        out = String()
        out.data = dumps_json(payload)
        self.pub_lane.publish(out)

        # 5. Publish BEV + Camera Overlay side-by-side debug image at throttled rate
        if self.publish_debug and (now - self._last_debug_ts) >= self.debug_interval:
            self._last_debug_ts = now
            self._publish_debug_image(
                frame, bev, active_mask, filtered_mask, pts, detected, x_look, y_look, heading_rad, curve_type
            )

    def _base_to_cam_px(self, xb: float, yb: float) -> Optional[Tuple[int, int]]:
        """将车体地面坐标 (xb, yb, 0) 反投影回原始摄像头图像像素 (u, v)。"""
        dx = xb - self.cam_x
        dy = yb
        p_rad = math.radians(self.cam_pitch_deg)
        cp, sp = math.cos(p_rad), math.sin(p_rad)
        zc = dx * cp + self.cam_h * sp
        if zc <= 0.05:
            return None
        yc = self.cam_h * cp - dx * sp
        xc = -dy
        u = int(round(self.fx * (xc / zc) + self.cx))
        v = int(round(self.fy * (yc / zc) + self.cy))
        if 0 <= u < self.img_w and 0 <= v < self.img_h:
            return (u, v)
        return None

    def _build_ordered_centerline(self, pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """按距车体由近到远对黑线点分箱求中值，生成平滑连续的中心折线。"""
        if len(pts) < 2:
            return pts
        bins: dict = {}
        for xb, yb in pts:
            k = int(round(xb / 0.025))
            bins.setdefault(k, []).append((xb, yb))
        ordered: List[Tuple[float, float]] = []
        for k in sorted(bins.keys()):
            grp = bins[k]
            # 若遇到分叉取离上一中心最近的一支，避免折线左右乱跳
            if ordered:
                prev_y = ordered[-1][1]
                best = min(grp, key=lambda p: abs(p[1] - prev_y))
                ordered.append(best)
            else:
                mx = sum(p[0] for p in grp) / len(grp)
                my = sum(p[1] for p in grp) / len(grp)
                ordered.append((mx, my))
        return ordered

    def _publish_debug_image(
        self,
        frame: np.ndarray,
        bev: np.ndarray,
        active_mask: np.ndarray,
        filtered_mask: np.ndarray,
        pts: List[Tuple[float, float]],
        detected: bool,
        x_look: float,
        y_look: float,
        heading_rad: float,
        curve_type: str,
    ) -> None:
        ordered = self._build_ordered_centerline(pts)
        road_half_w = 0.095  # 可通行道路半宽 ~9.5cm（总宽约 19cm，略宽于车宽）

        # ========== 1) 左图：原始摄像头画面叠加【识别道路带 + 黑线轮廓】 ==========
        cam_vis = frame.copy()
        if len(ordered) >= 2:
            left_px: List[Tuple[int, int]] = []
            right_px: List[Tuple[int, int]] = []
            center_px: List[Tuple[int, int]] = []
            for i, (xb, yb) in enumerate(ordered):
                if i + 1 < len(ordered):
                    tx = ordered[i + 1][0] - xb
                    ty = ordered[i + 1][1] - yb
                else:
                    tx = xb - ordered[i - 1][0]
                    ty = yb - ordered[i - 1][1]
                norm = math.hypot(tx, ty)
                nx, ny = (-ty / norm, tx / norm) if norm > 1e-4 else (0.0, 1.0)
                lp = self._base_to_cam_px(xb + nx * road_half_w, yb + ny * road_half_w)
                rp = self._base_to_cam_px(xb - nx * road_half_w, yb - ny * road_half_w)
                cp_pt = self._base_to_cam_px(xb, yb)
                if lp is not None and rp is not None:
                    left_px.append(lp)
                    right_px.append(rp)
                if cp_pt is not None:
                    center_px.append(cp_pt)

            if len(left_px) >= 2 and len(right_px) >= 2:
                poly_road = np.array(left_px + right_px[::-1], dtype=np.int32)
                overlay = cam_vis.copy()
                cv2.fillPoly(overlay, [poly_road], (80, 210, 60))
                cv2.addWeighted(overlay, 0.32, cam_vis, 0.68, 0, cam_vis)
                cv2.polylines(cam_vis, [np.array(left_px, dtype=np.int32)], False, (100, 255, 140), 2)
                cv2.polylines(cam_vis, [np.array(right_px, dtype=np.int32)], False, (100, 255, 140), 2)

            if len(center_px) >= 2:
                cv2.polylines(cam_vis, [np.array(center_px, dtype=np.int32)], False, (255, 220, 0), 4)
                cv2.polylines(cam_vis, [np.array(center_px, dtype=np.int32)], False, (20, 20, 20), 2)

        if detected:
            lp_look = self._base_to_cam_px(x_look, y_look)
            if lp_look is not None:
                cv2.circle(cam_vis, lp_look, 8, (0, 200, 255), 2)

        # 缩放到与 BEV 同高（300px），方便并排展示
        target_h = self.bev_h
        cam_w = int(round(cam_vis.shape[1] * target_h / max(1, cam_vis.shape[0])))
        cam_small = cv2.resize(cam_vis, (cam_w, target_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(cam_small, (0, 0), (cam_w, 24), (15, 23, 42), -1)
        cv2.putText(
            cam_small,
            f'CAM ROAD+LANE | {curve_type}',
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (110, 231, 183),
            1,
        )

        # ========== 2) 右图：IPM 鸟瞰图叠加【激光遮罩 + 道路带 + 黑线折线】 ==========
        vis = bev.copy()
        occluded = self._valid_mask & (~active_mask)
        if np.any(occluded):
            vis[occluded] = (
                vis[occluded].astype(np.float32) * 0.45 + np.array([0, 0, 140], dtype=np.float32) * 0.55
            ).astype(np.uint8)

        # 道路走廊半透明绿色叠加
        if len(ordered) >= 2:
            left_bev: List[List[int]] = []
            right_bev: List[List[int]] = []
            center_bev: List[List[int]] = []
            for i, (xb, yb) in enumerate(ordered):
                if i + 1 < len(ordered):
                    tx = ordered[i + 1][0] - xb
                    ty = ordered[i + 1][1] - yb
                else:
                    tx = xb - ordered[i - 1][0]
                    ty = yb - ordered[i - 1][1]
                norm = math.hypot(tx, ty)
                nx, ny = (-ty / norm, tx / norm) if norm > 1e-4 else (0.0, 1.0)
                for arr_out, ox, oy in (
                    (left_bev, xb + nx * road_half_w, yb + ny * road_half_w),
                    (right_bev, xb - nx * road_half_w, yb - ny * road_half_w),
                    (center_bev, xb, yb),
                ):
                    r_px = int(round((self.x_max - ox) / self.res))
                    c_px = int(round((self.y_half - oy) / self.res))
                    arr_out.append([c_px, r_px])
            road_poly = np.array(left_bev + right_bev[::-1], dtype=np.int32)
            bev_ov = vis.copy()
            cv2.fillPoly(bev_ov, [road_poly], (70, 200, 60))
            cv2.addWeighted(bev_ov, 0.30, vis, 0.70, 0, vis)
            cv2.polylines(vis, [np.array(center_bev, dtype=np.int32)], False, (255, 220, 0), 3)

        # 距离网格
        for xm in np.arange(0.2, self.x_max, 0.1):
            rr = int(round((self.x_max - xm) / self.res))
            if 0 <= rr < self.bev_h:
                cv2.line(vis, (0, rr), (self.bev_w - 1, rr), (75, 75, 75), 1)
                cv2.putText(vis, f'{xm:.1f}m', (4, max(12, rr - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 220, 255), 1)
        for ym in (-0.2, 0.0, 0.2):
            cc = int(round((self.y_half - ym) / self.res))
            if 0 <= cc < self.bev_w:
                cv2.line(vis, (cc, 0), (cc, self.bev_h - 1), (75, 75, 75), 1)

        # 黑线点与前瞻箭头
        for xb, yb in pts:
            r_px = int(round((self.x_max - xb) / self.res))
            c_px = int(round((self.y_half - yb) / self.res))
            if 0 <= r_px < self.bev_h and 0 <= c_px < self.bev_w:
                cv2.circle(vis, (c_px, r_px), 2, (0, 255, 80), -1)

        if detected:
            rl = int(round((self.x_max - x_look) / self.res))
            cl = int(round((self.y_half - y_look) / self.res))
            cv2.circle(vis, (cl, rl), 6, (0, 200, 255), 2)
            dx_px = int(round(-32.0 * math.cos(heading_rad)))
            dy_px = int(round(-32.0 * math.sin(heading_rad)))
            cv2.arrowedLine(vis, (cl, rl), (cl + dy_px, rl + dx_px), (0, 200, 255), 2, tipLength=0.3)

        cv2.rectangle(vis, (0, 0), (self.bev_w, 24), (15, 23, 42), -1)
        hud = f'BEV {curve_type} | err={y_look*100:+.1f}cm | {math.degrees(heading_rad):+.0f}deg'
        cv2.putText(vis, hud, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (56, 189, 248), 1)

        # 左右拼接输出（左：摄像头实景叠加道路+黑线，右：鸟瞰图+激光遮罩）
        combined = np.hstack([cam_small, vis])
        try:
            img_msg = self._bridge.cv2_to_imgmsg(combined, encoding='bgr8')
            self.pub_debug.publish(img_msg)
        except Exception:
            pass


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VisionLaneNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
