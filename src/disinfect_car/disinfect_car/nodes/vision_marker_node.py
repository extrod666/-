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
        self.declare_parameter('camera_hfov_deg', 60.0)
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('confirm_frames', 2)
        self.declare_parameter('min_area', 1200)
        self.declare_parameter('max_area', 45000)
        self.declare_parameter('min_radius', 20)
        self.declare_parameter('red_hsv_low1', [0, 130, 55])
        self.declare_parameter('red_hsv_high1', [12, 255, 255])
        self.declare_parameter('red_hsv_low2', [158, 130, 55])
        self.declare_parameter('red_hsv_high2', [179, 255, 255])
        self.declare_parameter('green_hsv_low', [55, 115, 120])
        self.declare_parameter('green_hsv_high', [100, 255, 255])
        self.declare_parameter('blue_hsv_low', [115, 145, 200])
        self.declare_parameter('blue_hsv_high', [148, 255, 255])

        self.camera_topic = str(self.get_parameter('camera_topic').value)
        self.hfov_deg = float(self.get_parameter('camera_hfov_deg').value)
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

    def _detect_red(self, hsv: np.ndarray, width: int) -> Optional[Dict[str, Any]]:
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, self.red_l1, self.red_h1),
            cv2.inRange(hsv, self.red_l2, self.red_h2),
        )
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
            circ = (4.0 * math.pi * area) / (perim * perim)
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            if radius < self.min_radius:
                continue
            fill = area / (math.pi * radius * radius)
            if circ < 0.45 or fill < 0.45:
                continue
            score = area * (0.5 * circ + 0.5 * fill)
            if best is None or score > best['score']:
                best = {
                    'color': 'RED',
                    'cx': round(float(cx), 1),
                    'cy': round(float(cy), 1),
                    'r': round(float(radius), 1),
                    'angle_deg': round(self._angle_from_cx(cx, width), 2),
                    'area': int(area),
                    'conf': round(min(1.0, 0.5 * circ + 0.5 * fill), 3),
                    'score': score,
                }
        return best

    def _detect_green(self, hsv: np.ndarray, width: int) -> Optional[Dict[str, Any]]:
        """绿球检测：球体下半截可能受蓝灯照射，允许上半拱形轮廓定位整球。"""
        mask = cv2.inRange(hsv, self.green_l, self.green_h)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k7)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: Optional[Dict[str, Any]] = None
        for cnt in cnts:
            area = float(cv2.contourArea(cnt))
            if area < self.min_area or area > self.max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / max(1.0, float(bh))
            if aspect < 0.60 or aspect > 2.60:
                continue
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            if radius < self.min_radius:
                continue
            # 若绿球因下方蓝光呈半圆拱形，向下微调圆心以贴合整球
            if aspect > 1.35:
                cy = y + radius * 0.92
            score = area
            if best is None or score > best['score']:
                best = {
                    'color': 'GREEN',
                    'cx': round(float(cx), 1),
                    'cy': round(float(cy), 1),
                    'r': round(float(radius), 1),
                    'angle_deg': round(self._angle_from_cx(cx, width), 2),
                    'area': int(area),
                    'conf': round(min(1.0, area / max(1.0, math.pi * radius * radius * 0.5)), 3),
                    'score': score,
                }
        return best

    def _detect_blue(
        self, hsv: np.ndarray, width: int, height: int, green_ball: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """蓝球检测：使用距离变换找最大内切圆核心，自动断开桌面蓝光反光粘连。"""
        mask = cv2.inRange(hsv, self.blue_l, self.blue_h)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k5)
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)

        min_core_r = max(18.0, self.min_radius)
        core = (dist >= min_core_r).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: Optional[Dict[str, Any]] = None
        for cnt in cnts:
            cmask = np.zeros_like(core)
            cv2.drawContours(cmask, [cnt], -1, 255, -1)
            _, max_r, _, max_loc = cv2.minMaxLoc(dist, mask=cmask)
            cx, cy = float(max_loc[0]), float(max_loc[1])
            radius = float(max_r)
            # 过滤紧贴画面边缘的反光块
            if cx < 15 or cx > (width - 15) or cy < 15 or cy > (height - 15):
                continue
            # 过滤绿球下半截被蓝灯照出的蓝光区
            if green_ball is not None:
                if math.hypot(cx - green_ball['cx'], cy - green_ball['cy']) < (green_ball['r'] + radius) * 0.95:
                    continue
            score = radius
            if best is None or score > best['score']:
                best = {
                    'color': 'BLUE',
                    'cx': round(cx, 1),
                    'cy': round(cy, 1),
                    'r': round(radius, 1),
                    'angle_deg': round(self._angle_from_cx(cx, width), 2),
                    'area': int(math.pi * radius * radius),
                    'conf': round(min(1.0, radius / 45.0), 3),
                    'score': score,
                }
        return best

    def _detect_balls(self, hsv: np.ndarray, width: int, height: int) -> List[Dict[str, Any]]:
        best_red = self._detect_red(hsv, width)
        best_green = self._detect_green(hsv, width)
        best_blue = self._detect_blue(hsv, width, height, best_green)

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
        h, w = frame.shape[:2]
        balls = self._detect_balls(hsv, w, h)

        order_str = ' -> '.join(b['color'] for b in balls) if balls else MARKER_NONE
        primary = max(balls, key=lambda b: b['area']) if balls else None

        pub_balls = [
            {
                'color': b['color'],
                'cx': b['cx'],
                'cy': b['cy'],
                'r': b['r'],
                'angle_deg': b['angle_deg'],
                'area': b['area'],
                'conf': b['conf'],
            }
            for b in balls
        ]

        out = String()
        out.data = dumps_json({
            'detected': bool(balls),
            'marker_type': order_str,
            'balls': pub_balls,
            'angle_deg': primary['angle_deg'] if primary else 0.0,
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
                label = f"{b['color']} {b['angle_deg']:+.1f}deg"
                cv2.putText(
                    vis,
                    label,
                    (max(4, cx - r), max(22, cy - r - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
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
