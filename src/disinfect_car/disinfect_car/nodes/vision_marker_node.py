"""板块 B：单目摄像头 OpenCV 彩色目标识别节点（vision_marker_node）。

职责：
1. 订阅单目相机彩色图像（/ascamera/camera_publisher/rgb0/image），队列深度=1 确保零帧堆积低延迟。
2. 从 color_hsv.yaml 读取红 (RED)、绿 (GREEN)、蓝 (BLUE) 三色 HSV 阈值。
3. 针对赛道旁 10~15cm 偏移小球、运动模糊、画面边缘微裁切以及地面光泽倒影/远处消防箱干扰，采用：
   - ROI 裁剪与局部外接框光学校验（仅在候选框内计算 Sobel 梯度与内外环饱和度差，帧率恢复至 25~30 FPS）；
   - 3D 地面透视几何一致性校验（俯角 >= 10° + 理论像素半径匹配），彻底剔除远处大色块（消防箱）；
   - 光学反倒影校验（内部高饱和 + 内外环饱和度阶跃 + 轮廓锐利边缘梯度 + 主通道纯度）；
   - 蓝球采用距离变换提取球核 + 四角防矩形校验，兼容阴影截断与反光粘连；
   - 带滞回衰减的连续帧确认（单帧运动模糊不归零），避免高速/过弯漏检。
4. 按画面从左到右输出识别到的彩色小球列表至 /vision/marker，并按 4Hz 节流发布调试图至 /vision/image_result。
"""

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

from disinfect_car.topics import (
    MARKER_NONE,
    TOPIC_CAMERA_DEFAULT,
    TOPIC_VISION_DEBUG_IMG,
    TOPIC_VISION_MARKER,
    dumps_json,
)

COLOR_DRAW_BGR: Dict[str, Tuple[int, int, int]] = {
    'RED': (0, 0, 255),
    'GREEN': (0, 230, 0),
    'BLUE': (255, 140, 0),
}


class VisionMarkerNode(Node):
    """基于 HSV、距离变换与局部光学反倒影校验的高帧率多色小球视觉识别节点。"""

    def __init__(self) -> None:
        super().__init__('vision_marker_node')

        self.declare_parameter('camera_topic', TOPIC_CAMERA_DEFAULT)
        self.declare_parameter('camera_hfov_deg', 68.0)
        self.declare_parameter('ball_diameter_m', 0.042)
        self.declare_parameter('cam_x_m', 0.10)
        self.declare_parameter('cam_h_m', 0.135)
        self.declare_parameter('cam_pitch_deg', 31.0)
        self.declare_parameter('roi_top_ratio', 0.22)
        self.declare_parameter('max_detect_dist_m', 0.56)
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('debug_rate_hz', 4.0)
        self.declare_parameter('confirm_frames', 3)
        self.declare_parameter('min_area', 450)
        self.declare_parameter('max_area', 42000)
        self.declare_parameter('min_radius', 12)
        self.declare_parameter('red_hsv_low1', [0, 110, 65])
        self.declare_parameter('red_hsv_high1', [11, 255, 255])
        self.declare_parameter('red_hsv_low2', [158, 110, 65])
        self.declare_parameter('red_hsv_high2', [179, 255, 255])
        self.declare_parameter('green_hsv_low', [58, 100, 80])
        self.declare_parameter('green_hsv_high', [102, 255, 255])
        self.declare_parameter('blue_hsv_low', [98, 115, 75])
        self.declare_parameter('blue_hsv_high', [146, 255, 255])

        self.camera_topic = str(self.get_parameter('camera_topic').value)
        self.hfov_deg = float(self.get_parameter('camera_hfov_deg').value)
        self.ball_diameter_m = max(0.02, float(self.get_parameter('ball_diameter_m').value))
        self.cam_x_m = float(self.get_parameter('cam_x_m').value)
        self.cam_h_m = max(0.05, float(self.get_parameter('cam_h_m').value))
        self.cam_pitch_rad = math.radians(float(self.get_parameter('cam_pitch_deg').value))
        self.roi_top_ratio = max(0.0, min(0.7, float(self.get_parameter('roi_top_ratio').value)))
        self.max_detect_dist_m = max(0.20, float(self.get_parameter('max_detect_dist_m').value))
        self.pub_debug = bool(self.get_parameter('publish_debug_image').value)
        self.debug_interval = 1.0 / max(0.5, float(self.get_parameter('debug_rate_hz').value))
        self.confirm_frames = max(1, int(self.get_parameter('confirm_frames').value))
        self.min_area = float(self.get_parameter('min_area').value)
        self.max_area = float(self.get_parameter('max_area').value)
        self.min_radius = float(self.get_parameter('min_radius').value)

        self.red_l1 = np.array(self.get_parameter('red_hsv_low1').value, dtype=np.uint8)
        self.red_h1 = np.array(self.get_parameter('red_hsv_high1').value, dtype=np.uint8)
        self.red_l2 = np.array(self.get_parameter('red_hsv_low2').value, dtype=np.uint8)
        self.red_h2 = np.array(self.get_parameter('red_hsv_high2').value, dtype=np.uint8)
        self.green_l = np.array(self.get_parameter('green_hsv_low').value, dtype=np.uint8)
        self.green_h = np.array(self.get_parameter('green_hsv_high').value, dtype=np.uint8)
        self.blue_l = np.array(self.get_parameter('blue_hsv_low').value, dtype=np.uint8)
        self.blue_h = np.array(self.get_parameter('blue_hsv_high').value, dtype=np.uint8)

        self.bridge = CvBridge()
        self.k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

        self._last_frame_ts = 0.0
        self._last_debug_ts = 0.0
        self._fps = 0.0
        self._streaks: Dict[str, int] = {'RED': 0, 'GREEN': 0, 'BLUE': 0}

        self.marker_pub = self.create_publisher(String, TOPIC_VISION_MARKER, 10)
        self.debug_pub = self.create_publisher(Image, TOPIC_VISION_DEBUG_IMG, 2)
        cam_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.img_sub = self.create_subscription(
            Image, self.camera_topic, self._on_image, cam_qos
        )

        self.get_logger().info(
            f'vision_marker_node 已启动（高帧率侧边抗干扰校准版）| camera={self.camera_topic}'
        )

    def _angle_from_cx(self, cx: float, width: int) -> float:
        return ((cx - width * 0.5) / max(1.0, width * 0.5)) * (self.hfov_deg * 0.5)

    def _ground_geom_check(
        self,
        cx: float,
        cy: float,
        radius_px: float,
        width: int,
        height: int,
        is_inscribed: bool = False,
    ) -> Optional[float]:
        """地面透视几何一致性校验与测距：
        1. 球底触地点必须落在地面俯角 >= 10° 区域（剔除墙面/远处消防箱）；
        2. 实测像素半径 r 必须与 4.2cm 球体在该地面距离下的理论透视半径 r_exp 匹配，
           彻底剔除远处大色块（消防箱）与大面积地面倒影；
        3. 测距以地面投影为主（蓝球内切圆偏小，给予更高地面权重防高估距离），超 max_detect_dist_m 拒绝。
        """
        half_rad = math.radians(max(10.0, self.hfov_deg) * 0.5)
        f_px = (max(1.0, float(width)) * 0.5) / max(1e-3, math.tan(half_rad))

        eff_r = float(radius_px) * (1.12 if is_inscribed else 1.0)
        v_bot = min(float(height - 1), float(cy) + eff_r)
        alpha = math.atan((v_bot - height * 0.5) / max(1.0, f_px))
        theta = self.cam_pitch_rad + alpha
        if theta < math.radians(10.0):
            return None

        x_cam = self.cam_h_m / math.tan(theta)
        y_cam = x_cam * ((float(cx) - width * 0.5) / max(1.0, f_px))
        ground_dist = math.hypot(self.cam_x_m + x_cam, y_cam)
        d_3d_cam = math.sqrt(x_cam * x_cam + y_cam * y_cam + self.cam_h_m * self.cam_h_m)
        r_expected = (f_px * self.ball_diameter_m) / max(0.05, 2.0 * d_3d_cam)
        size_ratio = float(radius_px) / max(1.0, r_expected)
        min_sr = 0.38 if is_inscribed else 0.42
        if size_ratio < min_sr or size_ratio > 1.95:
            return None

        radius_dist = self.cam_x_m + (f_px * self.ball_diameter_m) / max(2.0, 2.0 * eff_r)
        w_ground = 0.82 if is_inscribed else 0.72
        dist = round(max(0.08, w_ground * ground_dist + (1.0 - w_ground) * radius_dist), 3)
        if dist > self.max_detect_dist_m:
            return None
        return dist

    def _verify_ball_optics_local(
        self,
        hsv_roi: np.ndarray,
        bgr_roi: np.ndarray,
        gray_roi: np.ndarray,
        inner_mask: np.ndarray,
        rim_mask: np.ndarray,
        outer_mask: np.ndarray,
        color: str,
    ) -> bool:
        """局部小框内的光学反倒影校验（比全图快 ~80x）：
        区分实体哑光 3D 泡沫小球与地面光泽倒影/低饱和杂色块。
        """
        in_pts = inner_mask > 0
        if int(np.count_nonzero(in_pts)) < 60:
            return False

        med_s = float(np.median(hsv_roi[:, :, 1][in_pts]))
        out_pts = outer_mask > 0
        out_s = float(np.median(hsv_roi[:, :, 1][out_pts])) if np.any(out_pts) else 0.0

        gx = cv2.Sobel(gray_roi, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_roi, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)
        rim_pts = rim_mask > 0
        rim_g = float(np.mean(grad[rim_pts])) if np.any(rim_pts) else 0.0

        b_v = bgr_roi[:, :, 0][in_pts].astype(np.int16)
        g_v = bgr_roi[:, :, 1][in_pts].astype(np.int16)
        r_v = bgr_roi[:, :, 2][in_pts].astype(np.int16)

        if color == 'RED':
            if med_s < 125.0 or (med_s - out_s) < 45.0 or rim_g < 16.0:
                return False
            if float(np.median(r_v - g_v)) < 55.0 or float(np.median(r_v - b_v)) < 30.0:
                return False
        elif color == 'GREEN':
            if med_s < 115.0 or (med_s - out_s) < 45.0 or rim_g < 15.0:
                return False
            if float(np.median(g_v - r_v)) < 30.0:
                return False
        elif color == 'BLUE':
            if med_s < 115.0 or (med_s - out_s) < 38.0 or rim_g < 14.0:
                return False
            if float(np.median(b_v - g_v)) < 20.0 or float(np.median(b_v - r_v)) < 35.0:
                return False
        return True

    def _verify_contour_optics(
        self,
        hsv: np.ndarray,
        bgr: np.ndarray,
        gray: np.ndarray,
        cnt: np.ndarray,
        x: int,
        y: int,
        bw: int,
        bh: int,
        color: str,
    ) -> bool:
        """裁出轮廓外扩 14px 的局部窗口执行光学反倒影校验。"""
        rh, rw = hsv.shape[:2]
        pad = 14
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(rw, x + bw + pad)
        y2 = min(rh, y + bh + pad)
        lh, lw = y2 - y1, x2 - x1
        if lh < 10 or lw < 10:
            return False

        cnt_local = cnt - np.array([[[x1, y1]]], dtype=cnt.dtype)
        cm = np.zeros((lh, lw), dtype=np.uint8)
        cv2.drawContours(cm, [cnt_local], -1, 255, -1)
        rm = np.zeros((lh, lw), dtype=np.uint8)
        cv2.drawContours(rm, [cnt_local], -1, 255, 3)
        outer = cv2.subtract(cv2.dilate(cm, self.k15), cv2.dilate(cm, self.k5))
        return self._verify_ball_optics_local(
            hsv[y1:y2, x1:x2], bgr[y1:y2, x1:x2], gray[y1:y2, x1:x2], cm, rm, outer, color
        )

    def _detect_red(
        self,
        hsv: np.ndarray,
        bgr: np.ndarray,
        gray: np.ndarray,
        y0: int,
        width: int,
        height: int,
    ) -> Optional[Dict[str, Any]]:
        """红球检测：严格红通道纯度 + 实心凸圆几何（兼容侧边微裁切）+ 3D透视校验 + 局部反倒影校验。"""
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, self.red_l1, self.red_h1),
            cv2.inRange(hsv, self.red_l2, self.red_h2),
        )
        b_ch, g_ch, r_ch = cv2.split(bgr)
        r16 = r_ch.astype(np.int16)
        red_dom = ((r16 - b_ch.astype(np.int16) >= 25) & (r16 - g_ch.astype(np.int16) >= 40)).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask, red_dom)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k7)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: Optional[Dict[str, Any]] = None
        for cnt in cnts:
            area = float(cv2.contourArea(cnt))
            if area < self.min_area or area > self.max_area:
                continue
            perim = float(cv2.arcLength(cnt, True))
            if perim <= 1e-3:
                continue
            hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
            solidity = area / max(1.0, hull_area)
            if solidity < 0.78:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            touch_side = (x <= 3) or (x + bw >= width - 3)
            aspect = bw / max(1.0, float(bh))
            min_asp = 0.45 if touch_side else 0.60
            if aspect < min_asp or aspect > 1.75:
                continue
            # 矩形占空比：圆约为 pi/4≈0.785，剔除 >0.89 的方形色块/消防箱及 <0.48 的散乱倒影
            extent = area / max(1.0, float(bw * bh))
            if extent < 0.48 or extent > 0.89:
                continue
            circ = (4.0 * math.pi * area) / (perim * perim)
            (cx, cy_roi), radius = cv2.minEnclosingCircle(cnt)
            if touch_side:
                radius = max(float(radius), float(bh) * 0.5)
            if radius < self.min_radius:
                continue
            if aspect > 1.35:
                cy_roi = y + radius * 0.90
            fill = area / (math.pi * radius * radius)
            if circ < (0.42 if touch_side else 0.48) or fill < (0.40 if touch_side else 0.46):
                continue

            cy_full = float(cy_roi) + float(y0)
            dist_m = self._ground_geom_check(cx, cy_full, radius, width, height, is_inscribed=False)
            if dist_m is None:
                continue
            if not self._verify_contour_optics(hsv, bgr, gray, cnt, x, y, bw, bh, 'RED'):
                continue

            score = area * (0.4 * circ + 0.3 * fill + 0.3 * solidity)
            if best is None or score > best['score']:
                best = {
                    'color': 'RED',
                    'cx': round(float(cx), 1),
                    'cy': round(cy_full, 1),
                    'r': round(float(radius), 1),
                    'angle_deg': round(self._angle_from_cx(cx, width), 2),
                    'dist_m': dist_m,
                    'area': int(area),
                    'conf': round(min(1.0, 0.4 * circ + 0.3 * fill + 0.3 * solidity), 3),
                    'score': score,
                }
        return best

    def _detect_green(
        self,
        hsv: np.ndarray,
        bgr: np.ndarray,
        gray: np.ndarray,
        y0: int,
        width: int,
        height: int,
    ) -> Optional[Dict[str, Any]]:
        """绿球检测：凸圆几何 + 3D透视一致性 + 局部光学反倒影校验。"""
        mask = cv2.inRange(hsv, self.green_l, self.green_h)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k7)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: Optional[Dict[str, Any]] = None
        for cnt in cnts:
            area = float(cv2.contourArea(cnt))
            if area < self.min_area or area > self.max_area:
                continue
            perim = float(cv2.arcLength(cnt, True))
            if perim <= 1e-3:
                continue
            hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
            solidity = area / max(1.0, hull_area)
            if solidity < 0.76:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            touch_side = (x <= 3) or (x + bw >= width - 3)
            aspect = bw / max(1.0, float(bh))
            min_asp = 0.45 if touch_side else 0.60
            if aspect < min_asp or aspect > 1.85:
                continue
            extent = area / max(1.0, float(bw * bh))
            if extent < 0.48 or extent > 0.89:
                continue
            circ = (4.0 * math.pi * area) / (perim * perim)
            (cx, cy_roi), radius = cv2.minEnclosingCircle(cnt)
            if touch_side:
                radius = max(float(radius), float(bh) * 0.5)
            if radius < self.min_radius:
                continue
            if aspect > 1.35:
                cy_roi = y + radius * 0.92
            fill = area / (math.pi * radius * radius)
            if circ < 0.38 or fill < (0.38 if touch_side else 0.44):
                continue

            cy_full = float(cy_roi) + float(y0)
            dist_m = self._ground_geom_check(cx, cy_full, radius, width, height, is_inscribed=False)
            if dist_m is None:
                continue
            if not self._verify_contour_optics(hsv, bgr, gray, cnt, x, y, bw, bh, 'GREEN'):
                continue

            score = area * (0.5 * solidity + 0.5 * fill)
            if best is None or score > best['score']:
                best = {
                    'color': 'GREEN',
                    'cx': round(float(cx), 1),
                    'cy': round(cy_full, 1),
                    'r': round(float(radius), 1),
                    'angle_deg': round(self._angle_from_cx(cx, width), 2),
                    'dist_m': dist_m,
                    'area': int(area),
                    'conf': round(min(1.0, area / max(1.0, math.pi * radius * radius * 0.55)), 3),
                    'score': score,
                }
        return best

    def _detect_blue(
        self,
        hsv: np.ndarray,
        bgr: np.ndarray,
        gray: np.ndarray,
        y0: int,
        width: int,
        height: int,
        green_ball: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """蓝球检测：ROI 内距离变换切分球体核心 + 四角防矩形 + 3D透视尺寸一致性 + 局部光学反倒影校验。"""
        mask = cv2.inRange(hsv, self.blue_l, self.blue_h)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k5)
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)

        rh, rw = mask.shape[:2]
        min_core_r = max(10.5, self.min_radius * 0.88)
        core = (dist >= min_core_r).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: Optional[Dict[str, Any]] = None
        for cnt in cnts:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            sub_core = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(sub_core, [cnt - np.array([[[bx, by]]], dtype=cnt.dtype)], -1, 255, -1)
            _, max_r, _, max_loc = cv2.minMaxLoc(dist[by:by + bh, bx:bx + bw], mask=sub_core)
            cx = float(bx + max_loc[0])
            cy_roi = float(by + max_loc[1])
            radius = float(max_r)
            if cx < 4 or cx > (rw - 4) or cy_roi < 4 or cy_roi > (rh - 6):
                continue

            cy_full = cy_roi + float(y0)
            if green_ball is not None:
                if math.hypot(cx - green_ball['cx'], cy_full - green_ball['cy']) < (green_ball['r'] + radius) * 0.95:
                    continue

            # 剔除方形蓝色色块：圆的外接正方形四个角点必在球外（若 >=3 个角在掩膜内则属矩形/大面片）
            corner_hits = 0
            off = radius * 0.92
            for dx, dy in ((-off, -off), (off, -off), (-off, off), (off, off)):
                px, py = int(round(cx + dx)), int(round(cy_roi + dy))
                if 0 <= px < rw and 0 <= py < rh and mask[py, px] > 0:
                    corner_hits += 1
            if corner_hits >= 3:
                continue

            dist_m = self._ground_geom_check(cx, cy_full, radius, width, height, is_inscribed=True)
            if dist_m is None:
                continue

            # 仅在局部外接框内构造内/环/外掩膜执行光学反倒影校验
            pad = int(round(radius * 1.48)) + 4
            x1 = max(0, int(round(cx)) - pad)
            y1 = max(0, int(round(cy_roi)) - pad)
            x2 = min(rw, int(round(cx)) + pad + 1)
            y2 = min(rh, int(round(cy_roi)) + pad + 1)
            lh, lw = y2 - y1, x2 - x1
            if lh < 10 or lw < 10:
                continue
            lcx = int(round(cx)) - x1
            lcy = int(round(cy_roi)) - y1
            ir = max(3, int(round(radius)))
            inner = np.zeros((lh, lw), dtype=np.uint8)
            cv2.circle(inner, (lcx, lcy), max(3, int(round(radius * 0.88))), 255, -1)
            rim = np.zeros((lh, lw), dtype=np.uint8)
            cv2.circle(rim, (lcx, lcy), ir, 255, 3)
            outer = np.zeros((lh, lw), dtype=np.uint8)
            cv2.circle(outer, (lcx, lcy), int(round(radius * 1.42)), 255, -1)
            cv2.circle(outer, (lcx, lcy), int(round(radius * 1.12)), 0, -1)
            if not self._verify_ball_optics_local(
                hsv[y1:y2, x1:x2], bgr[y1:y2, x1:x2], gray[y1:y2, x1:x2], inner, rim, outer, 'BLUE'
            ):
                continue

            score = radius
            if best is None or score > best['score']:
                best = {
                    'color': 'BLUE',
                    'cx': round(cx, 1),
                    'cy': round(cy_full, 1),
                    'r': round(radius, 1),
                    'angle_deg': round(self._angle_from_cx(cx, width), 2),
                    'dist_m': dist_m,
                    'area': int(math.pi * radius * radius),
                    'conf': round(min(1.0, radius / 40.0), 3),
                    'score': score,
                }
        return best

    def _detect_balls(
        self,
        hsv_roi: np.ndarray,
        bgr_roi: np.ndarray,
        gray_roi: np.ndarray,
        y0: int,
        width: int,
        height: int,
    ) -> List[Dict[str, Any]]:
        best_red = self._detect_red(hsv_roi, bgr_roi, gray_roi, y0, width, height)
        best_green = self._detect_green(hsv_roi, bgr_roi, gray_roi, y0, width, height)
        best_blue = self._detect_blue(hsv_roi, bgr_roi, gray_roi, y0, width, height, best_green)

        detected: List[Dict[str, Any]] = []
        max_streak = self.confirm_frames + 2
        for color, item in (('RED', best_red), ('GREEN', best_green), ('BLUE', best_blue)):
            if item is not None:
                self._streaks[color] = min(max_streak, self._streaks[color] + 1)
                if self._streaks[color] >= self.confirm_frames:
                    detected.append(item)
            else:
                # 滞回衰减：单帧运动模糊/反光抖动仅减 1 而不瞬间清零，防止侧边球短暂丢帧前功尽弃
                self._streaks[color] = max(0, self._streaks[color] - 1)

        # 按画面从左到右排序
        detected.sort(key=lambda b: b['cx'])
        return detected

    def _on_image(self, msg: Image) -> None:
        now = time.time()
        if self._last_frame_ts > 0.0:
            dt = now - self._last_frame_ts
            if dt > 1e-4:
                inst_fps = 1.0 / dt
                self._fps = inst_fps if self._fps <= 0.0 else (0.8 * self._fps + 0.2 * inst_fps)
        self._last_frame_ts = now

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f'图像转换失败: {exc}')
            return

        h, w = frame.shape[:2]
        y0 = int(h * self.roi_top_ratio)
        roi_bgr = cv2.GaussianBlur(frame[y0:, :], (5, 5), 0)
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        balls = self._detect_balls(roi_hsv, roi_bgr, roi_gray, y0, w, h)

        order_str = ' -> '.join(b['color'] for b in balls) if balls else MARKER_NONE
        primary = max(balls, key=lambda b: b['area']) if balls else None

        pub_balls = [
            {
                'color': b['color'],
                'cx': b['cx'],
                'cy': b['cy'],
                'r': b['r'],
                'angle_deg': b['angle_deg'],
                'dist_m': b['dist_m'],
                'area': b['area'],
                'conf': b['conf'],
            }
            for b in balls
        ]

        out = String()
        out.data = dumps_json({
            'detected': bool(balls),
            'marker_type': order_str,
            'primary_color': primary['color'] if primary else MARKER_NONE,
            'balls': pub_balls,
            'angle_deg': primary['angle_deg'] if primary else 0.0,
            'dist_m': primary['dist_m'] if primary else 9.99,
            'area': primary['area'] if primary else 0,
            'conf': primary['conf'] if primary else 0.0,
            'fps': round(self._fps, 1),
            'ts': round(now, 3),
        })
        self.marker_pub.publish(out)

        if self.pub_debug and (now - self._last_debug_ts) >= self.debug_interval:
            self._last_debug_ts = now
            vis = frame.copy()
            cv2.line(vis, (0, y0), (w, y0), (180, 180, 0), 1)
            for b in balls:
                bgr = COLOR_DRAW_BGR.get(b['color'], (255, 255, 255))
                cx, cy, r = int(b['cx']), int(b['cy']), int(b['r'])
                cv2.circle(vis, (cx, cy), r, bgr, 3)
                cv2.circle(vis, (cx, cy), 4, (255, 255, 255), -1)
                label = f"{b['color']} {b['dist_m']:.2f}m {b['angle_deg']:+.0f}deg"
                cv2.putText(
                    vis,
                    label,
                    (max(4, cx - r), max(22, cy - r - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    bgr,
                    2,
                )
            cv2.putText(
                vis,
                f'FPS:{self._fps:.1f} | {order_str}',
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 255, 0),
                2,
            )
            try:
                self.debug_pub.publish(self.bridge.cv2_to_imgmsg(vis, encoding='bgr8'))
            except Exception:  # noqa: BLE001
                pass


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VisionMarkerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
