"""板块 A：4 路红外循迹节点（ir_line_node）。

职责：
1. 抽象 4 路红外硬件读取（支持 sim / gpio / i2c 模式，屏蔽黑线电平极性）。
2. 将 [L2, L1, R1, R2] 映射为归一化偏差 err（左负右正）。
3. 多帧防抖判定十字/T 字路口（1111）与丢线（0000）。
4. 发布 JSON 状态至 /ir_line/state。
"""

import time
from typing import Dict, List, Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from disinfect_car.topics import TOPIC_IR_LINE_STATE, dumps_json

# 4 位组合（约定 1=黑线, 0=白地）到归一化偏差的映射（左负右正）
PATTERN_ERR_MAP: Dict[str, float] = {
    '0110': 0.0,
    '0100': -0.30,
    '1100': -0.65,
    '1000': -1.00,
    '0010': 0.30,
    '0011': 0.65,
    '0001': 1.00,
    '1110': -0.45,
    '0111': 0.45,
}


class IrLineNode(Node):
    """4 路红外巡线采集与预处理节点。"""

    def __init__(self) -> None:
        super().__init__('ir_line_node')

        self.declare_parameter('reader_mode', 'sim')
        self.declare_parameter('black_level', 1)
        self.declare_parameter('gpio_pins', [17, 27, 22, 23])
        self.declare_parameter('publish_rate_hz', 30.0)
        self.declare_parameter('cross_confirm_frames', 3)
        self.declare_parameter('lost_confirm_frames', 4)

        self.reader_mode = str(self.get_parameter('reader_mode').value).lower()
        self.black_level = int(self.get_parameter('black_level').value)
        self.gpio_pins: List[int] = list(self.get_parameter('gpio_pins').value)
        self.cross_confirm = int(self.get_parameter('cross_confirm_frames').value)
        self.lost_confirm = int(self.get_parameter('lost_confirm_frames').value)

        self._gpio = self._init_hardware()
        self._cross_streak = 0
        self._lost_streak = 0
        self._last_err = 0.0

        self.pub = self.create_publisher(String, TOPIC_IR_LINE_STATE, 10)
        rate = max(1.0, float(self.get_parameter('publish_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate, self._on_timer)

        self.get_logger().info(
            f'ir_line_node 已启动 | mode={self.reader_mode} | black_level={self.black_level}'
        )

    def _init_hardware(self) -> Optional[object]:
        """初始化红外硬件接口；Day 1 核查实车引脚/地址后在此补全驱动。"""
        if self.reader_mode == 'gpio':
            try:
                import RPi.GPIO as GPIO  # type: ignore

                GPIO.setmode(GPIO.BCM)
                for pin in self.gpio_pins:
                    GPIO.setup(pin, GPIO.IN)
                self.get_logger().info(f'GPIO 初始化成功，引脚: {self.gpio_pins}')
                return GPIO
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warn(f'GPIO 初始化失败，自动降级为 sim 模式: {exc}')
                self.reader_mode = 'sim'
                return None

        if self.reader_mode == 'i2c':
            # TODO(板块 A): Day 1 确认 I2C 地址与寄存器后，用 smbus2 初始化
            self.get_logger().warn('I2C 驱动尚未填写，当前使用 sim 模式占位')
            self.reader_mode = 'sim'
            return None

        return None

    def _read_bits(self) -> str:
        """读取 4 位归一化红外状态，统一约定 '1'=压黑线, '0'=白地。"""
        if self.reader_mode == 'gpio' and self._gpio is not None:
            raw = [self._gpio.input(pin) for pin in self.gpio_pins]
            norm = ['1' if val == self.black_level else '0' for val in raw]
            return ''.join(norm)

        # sim 模式默认居中压线（方便离线联调）
        return '0110'

    def _on_timer(self) -> None:
        bits = self._read_bits()

        if bits == '1111':
            self._cross_streak += 1
            self._lost_streak = 0
        elif bits == '0000':
            self._lost_streak += 1
            self._cross_streak = 0
        else:
            self._cross_streak = 0
            self._lost_streak = 0

        is_cross = self._cross_streak >= self.cross_confirm
        is_lost = self._lost_streak >= self.lost_confirm

        if bits in PATTERN_ERR_MAP:
            err = PATTERN_ERR_MAP[bits]
            self._last_err = err
        elif is_cross:
            err = 0.0
        else:
            err = self._last_err

        msg = String()
        msg.data = dumps_json({
            'bits': bits,
            'err': round(err, 3),
            'is_cross': is_cross,
            'is_lost': is_lost,
            'ts': round(time.time(), 3),
        })
        self.pub.publish(msg)

    def destroy_node(self) -> None:
        if self._gpio is not None:
            try:
                self._gpio.cleanup(self.gpio_pins)
            except Exception:  # noqa: BLE001
                pass
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = IrLineNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
