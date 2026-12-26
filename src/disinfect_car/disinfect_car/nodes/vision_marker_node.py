"""板块 B：单目摄像头 OpenCV 立式标识牌识别节点（vision_marker_node）。

职责：
1. 订阅单目相机彩色图像（可在 params.yaml 配置话题前缀）。
2. 从 color_hsv.yaml 读取消杀立牌（蓝）与终点立牌（紫）HSV 阈值。
3. 执行 HSV 分割 + 轮廓面积/矩形度过滤，估算目标水平方位角 angle_deg（左负右正）。
4. 发布识别结果至 /vision/marker，可选发布带检测框的调试图像至 /vision/image_result。
"""

import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from disinfect_car.topics import (
    MARKER_DISINFECT,
    MARKER_FINISH,
    MARKER_NONE,
    TOPIC_CAMERA_DEFAULT,
    TOPIC_VISION_DEBUG_IMG,
    TOPIC_VISION_MARKER,
    dumps_json,
)


class VisionMarkerNode(Node):
    """基于 HSV 与矩形度的立式色块标识识别节点。"""

    def __init__(self) -> None:
        super().__init__('vision_marker_node')

        self.declare_parameter('camera_topic', TOPIC_CAMERA_DEFAULT)
        self.declare_parameter('camera_hfov_deg', 60.0)
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('min_area', 1200)
        self.declare_parameter('min_rectangularity', 0.55)
        self.declare_parameter('disinfect_hsv_low', [100, 100, 60])
        self.declare_parameter('disinfect_hsv_high', [128, 255, 255])
        self.declare_parameter('finish_hsv_low', [130, 80, 60])
        self.declare_parameter('finish_hsv_high', [165, 255, 255])

        self.camera_topic = str(self.get_parameter('camera_topic').value)
        self.hfov_deg = float(self.get_parameter('camera_hfov_deg').value)
        self.pub_debug = bool(self.get_parameter('publish_debug_image').value)
        self.min_area = float(self.get_parameter('min_area').value)
        self.min_rect = float(self.get_parameter('min_rectangularity').value)

        self.ranges: Dict[str, Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]] = {
            MARKER_DISINFECT: (
                np.array(self.get_parameter('disinfect_hsv_low').value, dtype=np.uint8),
                np.array(self.get_parameter('disinfect_hsv_high').value, dtype=np.uint8),
                (255, 120, 0),
            ),
            MARKER_FINISH: (
                np.array(self.get_parameter('finish_hsv_low').value, dtype=np.uint8),
                np.array(self.get_parameter('finish_hsv_high').value, dtype=np.uint8),
                (200, 0, 200),
            ),
        }

        self.bridge = CvBridge()
        self.kernel = np.ones((5, 5), np.uint8)

        self.marker_pub = self.create_publisher(String, TOPIC_VISION_MARKER, 10)
        self.debug_pub = self.create_publisher(Image, TOPIC_VISION_DEBUG_IMG, 5)
        self.img_sub = self.create_subscription(Image, self.camera_topic, self._on_image, 5)

        self.get_logger().info(f'vision_marker_node 已启动 | camera={self.camera_topic}')

    def _detect_best(
        self, hsv: np.ndarray, width: int
    ) -> Tuple[str, float, float, float, Optional[Tuple[int, int, int, int]]]:
        """在消杀/终点两种色块中选出面积最大的有效目标。"""
        best_type = MARKER_NONE
        best_angle = 0.0
        best_area = 0.0
        best_conf = 0.0
        best_box: Optional[Tuple[int, int, int, int]] = None

        for label, (low, high, _) in self.ranges.items():
            mask = cv2.inRange(hsv, low, high)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < self.min_area or area <= best_area:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                rect_area = float(max(1, w * h))
                rectangularity = area / rect_area
                if rectangularity < self.min_rect:
                    continue

                cx = x + w * 0.5
                angle_deg = ((cx - width * 0.5) / max(1.0, width * 0.5)) * (self.hfov_deg * 0.5)
                best_type = label
                best_area = area
                best_angle = angle_deg
                best_conf = min(1.0, rectangularity)
                best_box = (x, y, w, h)

        return best_type, best_angle, best_area, best_conf, best_box

    def _on_image(self, msg: Image) -> None:
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:  # noqa: BLE001
            self.get_logger().warn(f'图像转换失败: {exc}')
            return

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w = frame.shape[:2]
        m_type, angle_deg, area, conf, box = self._detect_best(hsv, w)

        out = String()
        out.data = dumps_json({
            'detected': m_type != MARKER_NONE,
            'marker_type': m_type,
            'angle_deg': round(angle_deg, 2),
            'area': int(area),
            'conf': round(conf, 3),
            'ts': round(time.time(), 3),
        })
        self.marker_pub.publish(out)

        if self.pub_debug:
            vis = frame.copy()
            if box is not None and m_type in self.ranges:
                x, y, bw, bh = box
                color = self.ranges[m_type][2]
                cv2.rectangle(vis, (x, y), (x + bw, y + bh), color, 2)
                text = f'{m_type} {angle_deg:+.1f}deg A={int(area)}'
                cv2.putText(vis, text, (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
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
