"""板块 A：4 路红外循迹节点（ir_line_node）。

职责：
1. 抽象 4 路红外硬件读取，支持 3 种模式：
   - ros_topic（推荐，实车默认）：订阅 MentorPi 官方 /ros_robot_controller/linefollow4ch
   - gpio：树莓派 GPIO 直连读取
   - sim：离线模拟模式（默认居中 0110，便于虚拟机联调）
2. 屏蔽黑线高低电平极性，统一输出 [L2, L1, R1, R2]（'1'=压黑线, '0'=白地）。
3. 将 4 位组合映射为归一化偏差 err（左负右正），多帧防抖判定路口（1111）与丢线（0000）。
4. 发布 JSON 状态至 /ir_line/state。
"""

import time
from typing import Dict, List, Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, UInt8

from disinfect_car.topics import TOPIC_IR_HARDWARE, TOPIC_IR_LINE_STATE, dumps_json

# 离线虚拟机必须显式选择 sim；实车缺少消息定义时停止发布数据
try:
    from ros_robot_controller_msgs.msg import LineFollow4CHState

    HAS_IR_RRC_MSG = True
except ImportError:
    LineFollow4CHState = None
    HAS_IR_RRC_MSG = False

# 4 位组合（约定 1=黑线, 0=白地）到归一化偏差的映射（左负右正）
PATTERN_ERR_MAP: Dict[str, float] = {
    '0110': 0.0,
    # 提高 0100/0010 单内侧微偏权重，跨过麦轮小角速度死区，第一时间拉回 L1/R1 双亮（0110）
    '0100': -0.45,
    '1100': -0.72,
    '1000': -1.00,
    '0010': 0.45,
    '0011': 0.72,
    '0001': 1.00,
    # 1110 / 0111 为左/右 3 路同时压黑线，实测是 90° 直角弯或 T 弯核心特征，必须高权重降速转向
    '1110': -0.90,
    '0111': 0.90,
}


class IrLineNode(Node):
    """4 路红外巡线采集与预处理节点。"""

    def __init__(self) -> None:
        super().__init__('ir_line_node')

        self.declare_parameter('reader_mode', 'ros_topic')
        self.declare_parameter('ir_topic', TOPIC_IR_HARDWARE)
        self.declare_parameter('black_level', 1)
        self.declare_parameter('reverse_bit_order', False)
        self.declare_parameter('gpio_pins', [17, 27, 22, 23])
        self.declare_parameter('publish_rate_hz', 30.0)
        self.declare_parameter('cross_confirm_frames', 1)
        self.declare_parameter('lost_confirm_frames', 1)

        self.reader_mode = str(self.get_parameter('reader_mode').value).lower()
        self.ir_topic = str(self.get_parameter('ir_topic').value)
        self.black_level = int(self.get_parameter('black_level').value)
        self.reverse_bit_order = bool(self.get_parameter('reverse_bit_order').value)
        self.gpio_pins: List[int] = list(self.get_parameter('gpio_pins').value)
        self.cross_confirm = int(self.get_parameter('cross_confirm_frames').value)
        self.lost_confirm = int(self.get_parameter('lost_confirm_frames').value)

        self._gpio: Optional[object] = None
        self._hw_bits: Optional[str] = None
        self._last_hw_ts = 0.0
        self._hw_seq = 0
        self._processed_seq = 0
        self._ir_sub = None

        self._init_hardware()
        self._cross_streak = 0
        self._lost_streak = 0
        self._last_valid_err = 0.0
        self._last_valid_bits = '0110'

        self.pub = self.create_publisher(String, TOPIC_IR_LINE_STATE, 10)
        rate = max(1.0, float(self.get_parameter('publish_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate, self._on_timer)

        self.get_logger().info(
            f'ir_line_node 已启动 | mode={self.reader_mode} | black_level={self.black_level}'
        )

    def _init_hardware(self) -> None:
        """初始化红外硬件接口；硬件失败时不发布模拟数据。"""
        if self.reader_mode == 'ros_topic':
            if HAS_IR_RRC_MSG and LineFollow4CHState is not None:
                self._ir_sub = self.create_subscription(
                    LineFollow4CHState, self.ir_topic, self._on_hw_ir, 10
                )
                self.get_logger().info(f'已订阅 MentorPi 4 路红外话题(LineFollow4CHState): {self.ir_topic}')
                return
            self._ir_sub = self.create_subscription(
                UInt8, self.ir_topic, self._on_hw_ir_u8, 10
            )
            self.get_logger().info(f'已订阅 MentorPi 4 路红外话题(UInt8 bitmask): {self.ir_topic}')
            return

        if self.reader_mode == 'gpio':
            try:
                import RPi.GPIO as GPIO  # type: ignore

                GPIO.setmode(GPIO.BCM)
                for pin in self.gpio_pins:
                    GPIO.setup(pin, GPIO.IN)
                self._gpio = GPIO
                self.get_logger().info(f'GPIO 初始化成功，引脚: {self.gpio_pins}')
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(f'GPIO 初始化失败，不发布数据: {exc}')
            return

        if self.reader_mode == 'i2c':
            self.get_logger().error('I2C 驱动未配置，不发布数据')

    def _on_hw_ir_u8(self, msg: UInt8) -> None:
        """接收 STM32 透传的 /ros_robot_controller/linefollow4ch（UInt8 低4位掩码）。"""
        mask = int(msg.data) & 0x0F
        raw = [(mask >> i) & 1 for i in range(4)]
        if self.reverse_bit_order:
            raw.reverse()
        norm = ['1' if val == self.black_level else '0' for val in raw]
        self._hw_bits = ''.join(norm)
        self._last_hw_ts = time.time()
        self._hw_seq += 1

    def _on_hw_ir(self, msg: object) -> None:
        """接收 MentorPi 底层 /ros_robot_controller/linefollow4ch 四路红外状态。"""
        try:
            raw = [
                int(bool(getattr(msg, 'ch1'))),
                int(bool(getattr(msg, 'ch2'))),
                int(bool(getattr(msg, 'ch3'))),
                int(bool(getattr(msg, 'ch4'))),
            ]
            norm = ['1' if val == self.black_level else '0' for val in raw]
            self._hw_bits = ''.join(norm)
            self._last_hw_ts = time.time()
            self._hw_seq += 1
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'解析四路红外消息失败: {exc}')

    def _read_bits(self) -> Optional[str]:
        """读取 4 位归一化红外状态，统一约定 '1'=压黑线, '0'=白地。"""
        if self.reader_mode == 'ros_topic':
            if self._hw_bits is None or (time.time() - self._last_hw_ts) > 1.0:
                return None
            return self._hw_bits

        if self.reader_mode == 'gpio' and self._gpio is not None:
            raw = [self._gpio.input(pin) for pin in self.gpio_pins]
            norm = ['1' if val == self.black_level else '0' for val in raw]
            self._last_hw_ts = time.time()
            self._hw_seq += 1
            return ''.join(norm)

        # 仅显式指定 sim 的离线环境才能发布模拟红外数据。
        if self.reader_mode == 'sim':
            self._last_hw_ts = time.time()
            self._hw_seq += 1
            return '0110'
        return None

    def _on_timer(self) -> None:
        now = time.time()
        bits = self._read_bits()
        if bits is None:
            # ros_topic 模式下尚未收到硬件消息时不发布虚假数据，交给主控看门狗监测
            return

        # 仅在真正收到新硬件样本时更新防抖计数，避免 30Hz 定时器把同一帧 4Hz 旧数据重复计数
        if self._hw_seq != self._processed_seq:
            self._processed_seq = self._hw_seq
            if bits == '1111':
                self._cross_streak += 1
                self._lost_streak = 0
            elif bits == '0000':
                self._lost_streak += 1
                self._cross_streak = 0
            else:
                self._cross_streak = 0
                self._lost_streak = 0
                if bits in PATTERN_ERR_MAP:
                    self._last_valid_err = PATTERN_ERR_MAP[bits]
                    self._last_valid_bits = bits

        is_cross = self._cross_streak >= max(1, self.cross_confirm)
        is_lost = self._lost_streak >= max(1, self.lost_confirm)

        if bits in PATTERN_ERR_MAP:
            err = PATTERN_ERR_MAP[bits]
        elif bits == '1111' or is_cross:
            err = 0.0
        elif bits == '0000':
            err = 0.0
        else:
            # 极少数非连续位型（如 1001 / 1010 / 0101）：保留最近有效偏差避免跳变
            err = self._last_valid_err

        hw_age_ms = round(max(0.0, (now - self._last_hw_ts) * 1000.0), 1)
        msg = String()
        msg.data = dumps_json({
            'bits': bits,
            'err': round(err, 3),
            'is_cross': is_cross,
            'is_lost': is_lost,
            'raw_seq': self._hw_seq,
            'hw_age_ms': hw_age_ms,
            'last_valid_bits': self._last_valid_bits,
            'last_valid_err': round(self._last_valid_err, 3),
            'mode': self.reader_mode,
            'ts': round(now, 3),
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
