"""板块 B：单目摄像头 OpenCV 彩色目标识别节点（vision_marker_node）。

职责：
1. 订阅单目相机彩色图像（/ascamera/camera_publisher/rgb0/image）。
2. 从 color_hsv.yaml 读取红 (RED)、绿 (GREEN)、蓝 (BLUE) 三色 HSV 阈值。
3. 针对实车发光超声波蓝灯干扰与桌面反光粘连，采用：
   - 红球：双区间 HSV + 圆形度/填充率过滤；
   - 绿球：高饱和高亮 HSV（过滤背景淡绿柜体）+ 拱顶轮廓外接圆定位（免疫下半截蓝光照射）；
   - 蓝球：高亮 HSV + 距离变换（Distance Transform）提取最大内切圆球心（自动断开桌面反光粘连、剔除绿球下方蓝光反光）。
4. 按画面从左到右输出识别到的彩色小球列表至 /vision/marker，并发布带圆框标注的调试图至 /vision/image_result。
"""

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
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
    """基于 HSV 与距离变换的抗干扰多色小球视觉识别节点。"""

    def __init__(self) -> None:
        super().__init__('vision_marker_node')

        self.declare_parameter('camera_topic', TOPIC_CAMERA_DEFAULT)
        self.declare_parameter('camera_hfov_deg', 68.0)
        self.declare_parameter('ball_diameter_m', 0.042)
        self.declare_parameter('cam_x_m', 0.10)
        self.declare_parameter('cam_h_m', 0.135)
        self.declare_parameter('cam_pitch_deg', 31.0)
        self.declare_parameter('roi_top_ratio', 0.22)
        self.declare_parameter('max_detect_dist_m', 0.45)
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('confirm_frames', 4)
        self.declare_parameter('min_area', 650)
        self.declare_parameter('max_area', 28000)
        self.declare_parameter('min_radius', 15)
        self.declare_parameter('red_hsv_low1', [0, 120, 75])
        self.declare_parameter('red_hsv_high1', [10, 255, 255])
        self.declare_parameter('red_hsv_low2', [162, 120, 75])
        self.declare_parameter('red_hsv_high2', [179, 255, 255])
        self.declare_parameter('green_hsv_low', [58, 105, 90])
        self.declare_parameter('green_hsv_high', [102, 255, 255])
        self.declare_parameter('blue_hsv_low', [102, 135, 100])
        self.declare_parameter('blue_hsv_high', [145, 255, 255])

        self.camera_topic = str(self.get_parameter('camera_topic').value)
        self.hfov_deg = float(self.get_parameter('camera_hfov_deg').value)
        self.ball_diameter_m = max(0.02, float(self.get_parameter('ball_diameter_m').value))
        self.cam_x_m = float(self.get_parameter('cam_x_m').value)
        self.cam_h_m = max(0.05, float(self.get_parameter('cam_h_m').value))
        self.cam_pitch_rad = math.radians(float(self.get_parameter('cam_pitch_deg').value))
        self.roi_top_ratio = max(0.0, min(0.7, float(self.get_parameter('roi_top_ratio').value)))
        self.max_detect_dist_m = max(0.20, float(self.get_parameter('max_detect_dist_m').value))
        self.pub_debug = bool(self.get_parameter('publish_debug_image').value)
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
        self.k17 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))

        self._last_frame_ts = 0.0
        self._fps = 0.0
        self._streaks: Dict[str, int] = {'RED': 0, 'GREEN': 0, 'BLUE': 0}

        self.marker_pub = self.create_publisher(String, TOPIC_VISION_MARKER, 10)
        self.debug_pub = self.create_publisher(Image, TOPIC_VISION_DEBUG_IMG, 5)
        self.img_sub = self.create_subscription(Image, self.camera_topic, self._on_image, 5)

        self.get_logger().info(
            f'vision_marker_node 已启动（RGB三色球抗干扰校准版）| camera={self.camera_topic}'
        )

    def _angle_from_cx(self, cx: float, width: int) -> float:
        return ((cx - width * 0.5) / max(1.0, width * 0.5)) * (self.hfov_deg * 0.5)

    def _ground_geom_check(
        self, cx: float, cy: float, radius_px: float, width: int, height: int
    ) -> Optional[float]:
        """地面透视几何一致性校验与测距：
        1. 球底触地点必须落在地面俯角 >= 10° 区域（剔除墙面/远处消防箱）；
        2. 实测像素半径 r 必须与 4.2cm 球体在该地面距离下的理论透视半径 r_exp 匹配（0.48~1.85 倍），
           彻底剔除远处大色块（消防箱）与大面积地面倒影；
        3. 测距以地面投影为主（禁止远处大色块凭大半径伪装近距），超过 max_detect_dist_m 直接拒绝。
        """
        half_rad = math.radians(max(10.0, self.hfov_deg) * 0.5)
        f_px = (max(1.0, float(width)) * 0.5) / max(1e-3, math.tan(half_rad))

        v_bot = min(float(height - 1), float(cy) + float(radius_px))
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
        if size_ratio < 0.48 or size_ratio > 1.85:
            return None

        radius_dist = self.cam_x_m + (f_px * self.ball_diameter_m) / max(2.0, 2.0 * float(radius_px))
        dist = round(max(0.08, 0.65 * ground_dist + 0.35 * radius_dist), 3)
        if dist > self.max_detect_dist_m:
            return None
        return dist

    def _verify_ball_optics(
        self,
        hsv: np.ndarray,
        bgr: np.ndarray,
        grad: np.ndarray,
        inner_mask: np.ndarray,
        rim_mask: np.ndarray,
        outer_mask: np.ndarray,
        color: str,
    ) -> bool:
        """光学反倒影校验：区分实体哑光 3D 泡沫小球与地面光泽倒影/色块。
        实体小球特征：内部高饱和、与周围瓷砖饱和度阶跃大、球体轮廓边缘锐利（高梯度）、主通道纯度高；
        地面倒影特征：混入地砖白光导致饱和度偏低、边缘模糊柔化（低梯度）、与周边色度差小。
        """
        in_pts = inner_mask > 0
        if int(np.count_nonzero(in_pts)) < 80:
            return False

        med_s = float(np.median(hsv[:, :, 1][in_pts]))
        out_pts = outer_mask > 0
        out_s = float(np.median(hsv[:, :, 1][out_pts])) if np.any(out_pts) else 0.0
        rim_pts = rim_mask > 0
        rim_g = float(np.mean(grad[rim_pts])) if np.any(rim_pts) else 0.0

        b_v = bgr[:, :, 0][in_pts].astype(np.int16)
        g_v = bgr[:, :, 1][in_pts].astype(np.int16)
        r_v = bgr[:, :, 2][in_pts].astype(np.int16)

        if color == 'RED':
            if med_s < 140.0 or (med_s - out_s) < 55.0 or rim_g < 24.0:
                return False
            if float(np.median(r_v - g_v)) < 65.0 or float(np.median(r_v - b_v)) < 45.0:
                return False
        elif color == 'GREEN':
            if med_s < 125.0 or (med_s - out_s) < 55.0 or rim_g < 18.0:
                return False
            if float(np.median(g_v - r_v)) < 35.0:
                return False
        elif color == 'BLUE':
            if med_s < 135.0 or (med_s - out_s) < 50.0 or rim_g < 18.0:
                return False
            if float(np.median(b_v - g_v)) < 45.0 or float(np.median(b_v - r_v)) < 25.0:
                return False
        return True

    def _detect_red(
        self, hsv: np.ndarray, bgr: np.ndarray, grad: np.ndarray, width: int, height: int
    ) -> Optional[Dict[str, Any]]:
        """红球检测：严格红通道纯度 + 实心凸圆几何 + 3D透视尺寸一致性 + 防地面倒影光学校验。"""
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, self.red_l1, self.red_h1),
            cv2.inRange(hsv, self.red_l2, self.red_h2),
        )
        b_ch, g_ch, r_ch = cv2.split(bgr)
        r16 = r_ch.astype(np.int16)
        red_dom = ((r16 - b_ch.astype(np.int16) >= 35) & (r16 - g_ch.astype(np.int16) >= 45)).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask, red_dom)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k7)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        roi_top_y = height * self.roi_top_ratio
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
            if solidity < 0.80:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / max(1.0, float(bh))
            if aspect < 0.65 or aspect > 1.65:
                continue
            # 矩形占空比：圆约为 pi/4≈0.785，剔除 >0.89 的方形色块/消防箱及 <0.52 的散乱倒影
            extent = area / max(1.0, float(bw * bh))
            if extent < 0.52 or extent > 0.89:
                continue
            circ = (4.0 * math.pi * area) / (perim * perim)
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            if radius < self.min_radius:
                continue
            if aspect > 1.35:
                cy = y + radius * 0.90
            if cy < roi_top_y:
                continue
            fill = area / (math.pi * radius * radius)
            if circ < 0.50 or fill < 0.50:
                continue
            dist_m = self._ground_geom_check(cx, cy, radius, width, height)
            if dist_m is None:
                continue

            cm = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(cm, [cnt], -1, 255, -1)
            rm = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(rm, [cnt], -1, 255, 3)
            outer = cv2.subtract(cv2.dilate(cm, self.k17), cv2.dilate(cm, self.k5))
            if not self._verify_ball_optics(hsv, bgr, grad, cm, rm, outer, 'RED'):
                continue

            score = area * (0.4 * circ + 0.3 * fill + 0.3 * solidity)
            if best is None or score > best['score']:
                best = {
                    'color': 'RED',
                    'cx': round(float(cx), 1),
                    'cy': round(float(cy), 1),
                    'r': round(float(radius), 1),
                    'angle_deg': round(self._angle_from_cx(cx, width), 2),
                    'dist_m': dist_m,
                    'area': int(area),
                    'conf': round(min(1.0, 0.4 * circ + 0.3 * fill + 0.3 * solidity), 3),
                    'score': score,
                }
        return best

    def _detect_green(
        self, hsv: np.ndarray, bgr: np.ndarray, grad: np.ndarray, width: int, height: int
    ) -> Optional[Dict[str, Any]]:
        """绿球检测：凸圆几何 + 透视尺寸一致性 + 光学反倒影校验。"""
        mask = cv2.inRange(hsv, self.green_l, self.green_h)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k7)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        roi_top_y = height * self.roi_top_ratio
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
            aspect = bw / max(1.0, float(bh))
            if aspect < 0.65 or aspect > 1.80:
                continue
            extent = area / max(1.0, float(bw * bh))
            if extent < 0.50 or extent > 0.89:
                continue
            circ = (4.0 * math.pi * area) / (perim * perim)
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            if radius < self.min_radius:
                continue
            if aspect > 1.35:
                cy = y + radius * 0.92
            if cy < roi_top_y:
                continue
            fill = area / (math.pi * radius * radius)
            if circ < 0.40 or fill < 0.45:
                continue
            dist_m = self._ground_geom_check(cx, cy, radius, width, height)
            if dist_m is None:
                continue

            cm = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(cm, [cnt], -1, 255, -1)
            rm = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(rm, [cnt], -1, 255, 3)
            outer = cv2.subtract(cv2.dilate(cm, self.k17), cv2.dilate(cm, self.k5))
            if not self._verify_ball_optics(hsv, bgr, grad, cm, rm, outer, 'GREEN'):
                continue

            score = area * (0.5 * solidity + 0.5 * fill)
            if best is None or score > best['score']:
                best = {
                    'color': 'GREEN',
                    'cx': round(float(cx), 1),
                    'cy': round(float(cy), 1),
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
        grad: np.ndarray,
        width: int,
        height: int,
        green_ball: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """蓝球检测：距离变换切分球体核心 + 四角防矩形 + 3D透视尺寸一致性 + 光学反倒影校验。"""
        mask = cv2.inRange(hsv, self.blue_l, self.blue_h)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k5)
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)

        min_core_r = max(14.0, self.min_radius)
        core = (dist >= min_core_r).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        roi_top_y = height * self.roi_top_ratio
        best: Optional[Dict[str, Any]] = None
        for cnt in cnts:
            cmask = np.zeros_like(core)
            cv2.drawContours(cmask, [cnt], -1, 255, -1)
            _, max_r, _, max_loc = cv2.minMaxLoc(dist, mask=cmask)
            cx, cy = float(max_loc[0]), float(max_loc[1])
            radius = float(max_r)
            if cx < 5 or cx > (width - 5) or cy < max(8.0, roi_top_y) or cy > (height - 8):
                continue
            if green_ball is not None:
                if math.hypot(cx - green_ball['cx'], cy - green_ball['cy']) < (green_ball['r'] + radius) * 0.95:
                    continue

            # 剔除方形蓝色色块：圆的外接正方形四个角点必在球外（若 >=3 个角在掩膜内则属矩形/大面片）
            corner_hits = 0
            off = radius * 0.92
            for dx, dy in ((-off, -off), (off, -off), (-off, off), (off, off)):
                px, py = int(round(cx + dx)), int(round(cy + dy))
                if 0 <= px < width and 0 <= py < height and mask[py, px] > 0:
                    corner_hits += 1
            if corner_hits >= 3:
                continue

            dist_m = self._ground_geom_check(cx, cy, radius, width, height)
            if dist_m is None:
                continue

            icx, icy, ir = int(round(cx)), int(round(cy)), max(3, int(round(radius)))
            inner = np.zeros((height, width), dtype=np.uint8)
            cv2.circle(inner, (icx, icy), max(3, int(round(radius * 0.88))), 255, -1)
            rim = np.zeros((height, width), dtype=np.uint8)
            cv2.circle(rim, (icx, icy), ir, 255, 3)
            outer = np.zeros((height, width), dtype=np.uint8)
            cv2.circle(outer, (icx, icy), int(round(radius * 1.42)), 255, -1)
            cv2.circle(outer, (icx, icy), int(round(radius * 1.12)), 0, -1)
            if not self._verify_ball_optics(hsv, bgr, grad, inner, rim, outer, 'BLUE'):
                continue

            score = radius
            if best is None or score > best['score']:
                best = {
                    'color': 'BLUE',
                    'cx': round(cx, 1),
                    'cy': round(cy, 1),
                    'r': round(radius, 1),
                    'angle_deg': round(self._angle_from_cx(cx, width), 2),
                    'dist_m': dist_m,
                    'area': int(math.pi * radius * radius),
                    'conf': round(min(1.0, radius / 45.0), 3),
                    'score': score,
                }
        return best

    def _detect_balls(
        self, hsv: np.ndarray, bgr: np.ndarray, grad: np.ndarray, width: int, height: int
    ) -> List[Dict[str, Any]]:
        best_red = self._detect_red(hsv, bgr, grad, width, height)
        best_green = self._detect_green(hsv, bgr, grad, width, height)
        best_blue = self._detect_blue(hsv, bgr, grad, width, height, best_green)

        detected: List[Dict[str, Any]] = []
        for color, item in (('RED', best_red), ('GREEN', best_green), ('BLUE', best_blue)):
            if item is not None:
                self._streaks[color] = min(100, self._streaks[color] + 1)
                if self._streaks[color] >= self.confirm_frames:
                    detected.append(item)
            else:
                self._streaks[color] = 0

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

        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)
        h, w = frame.shape[:2]
        balls = self._detect_balls(hsv, blurred, grad, w, h)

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

        if self.pub_debug:
            vis = frame.copy()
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
