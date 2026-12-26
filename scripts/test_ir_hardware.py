"""Day 1 实车核查工具：独立测试 4 路红外巡线模块 GPIO 电平与极性。

使用前请先按 docs/hardware_check_day1.md 核实实车引脚号，再修改下方 GPIO_PINS。
运行方式（在树莓派宿主机或带 GPIO 权限的容器内）：
    python3 scripts/test_ir_hardware.py
"""

import time

# TODO: 替换为实车核查到的 BCM 引脚号 [L2, L1, R1, R2]
GPIO_PINS = [17, 27, 22, 23]


def main() -> None:
    try:
        import RPi.GPIO as GPIO  # type: ignore
    except ImportError:
        print('未检测到 RPi.GPIO，请在树莓派环境运行本脚本。')
        return

    GPIO.setmode(GPIO.BCM)
    for pin in GPIO_PINS:
        GPIO.setup(pin, GPIO.IN)

    print(f'开始读取 4 路红外引脚 {GPIO_PINS} [L2, L1, R1, R2]，按 Ctrl+C 退出...')
    print('请依次用黑胶带遮挡每路探头，记录黑线时输出是 1 还是 0，填入 config/params.yaml 的 black_level。')
    try:
        while True:
            vals = [GPIO.input(p) for p in GPIO_PINS]
            print(f'raw={vals}  bits={"".join(str(v) for v in vals)}')
            time.sleep(0.15)
    except KeyboardInterrupt:
        print('\n已停止测试。')
    finally:
        GPIO.cleanup(GPIO_PINS)


if __name__ == '__main__':
    main()
