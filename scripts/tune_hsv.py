"""现场灯光下 HSV 颜色阈值滑动条标定工具（板块 B 专用）。

用法：
    python3 scripts/tune_hsv.py --image sample.jpg
    python3 scripts/tune_hsv.py --camera 0
调好后按 'p' 打印可直接复制进 src/disinfect_car/config/color_hsv.yaml 的数组，按 'q' 退出。
"""

import argparse
import sys

import cv2
import numpy as np


def _noop(_val: int) -> None:
    pass


def main() -> None:
    parser = argparse.ArgumentParser(description='HSV threshold tuner')
    parser.add_argument('--image', type=str, default='', help='静态样本图片路径')
    parser.add_argument('--camera', type=int, default=0, help='摄像头索引（默认 0）')
    args = parser.parse_args()

    static_img = None
    cap = None
    if args.image:
        static_img = cv2.imread(args.image)
        if static_img is None:
            print(f'无法读取图片: {args.image}')
            sys.exit(1)
    else:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            print(f'无法打开摄像头 {args.camera}，请改用 --image 传入样图。')
            sys.exit(1)

    win = 'HSV Tuner (p=print, q=quit)'
    cv2.namedWindow(win)
    cv2.createTrackbar('H_min', win, 100, 179, _noop)
    cv2.createTrackbar('S_min', win, 100, 255, _noop)
    cv2.createTrackbar('V_min', win, 60, 255, _noop)
    cv2.createTrackbar('H_max', win, 128, 179, _noop)
    cv2.createTrackbar('S_max', win, 255, 255, _noop)
    cv2.createTrackbar('V_max', win, 255, 255, _noop)

    try:
        while True:
            if static_img is not None:
                frame = static_img.copy()
            else:
                ok, frame = cap.read()
                if not ok:
                    continue

            h_min = cv2.getTrackbarPos('H_min', win)
            s_min = cv2.getTrackbarPos('S_min', win)
            v_min = cv2.getTrackbarPos('V_min', win)
            h_max = cv2.getTrackbarPos('H_max', win)
            s_max = cv2.getTrackbarPos('S_max', win)
            v_max = cv2.getTrackbarPos('V_max', win)

            low = np.array([h_min, s_min, v_min], dtype=np.uint8)
            high = np.array([h_max, s_max, v_max], dtype=np.uint8)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, low, high)
            masked = cv2.bitwise_and(frame, frame, mask=mask)

            preview = np.hstack([frame, masked])
            cv2.imshow(win, preview)

            key = cv2.waitKey(30) & 0xFF
            if key == ord('p'):
                print(f'hsv_low:  [{h_min}, {s_min}, {v_min}]')
                print(f'hsv_high: [{h_max}, {s_max}, {v_max}]')
            elif key == ord('q'):
                break
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
