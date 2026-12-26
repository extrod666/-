#!/usr/bin/env python3
"""电脑上位机命令行遥控与信息读取客户端（纯 Python 标准库，Windows/Linux 通用）。

用法示例（默认连接树莓派 AP 热点 IP 192.168.149.1:8088）：
  python scripts/pc_remote_client.py status
  python scripts/pc_remote_client.py cmd START
  python scripts/pc_remote_client.py cmd ESTOP
  python scripts/pc_remote_client.py teleop --vx 0.20 --vy 0.0 --wz 0.0 --sec 1.0
  python scripts/pc_remote_client.py watch --host 192.168.149.1 --port 8088
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict


def _req(url: str, payload: Dict[str, Any] = None, timeout: float = 2.0) -> Dict[str, Any]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode('utf-8')
        headers['Content-Type'] = 'application/json'
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def _print_status(st: Dict[str, Any]) -> None:
    m = st.get('modules', {})
    fsm = m.get('fsm', {}).get('data', {})
    ir = m.get('ir', {}).get('data', {})
    vis = m.get('vision', {}).get('data', {})
    fus = m.get('fusion', {}).get('data', {})
    cmd = m.get('cmd_vel', {}).get('data', {})
    print(
        f"[FSM:{m.get('fsm',{}).get('health','?')}] state={fsm.get('state','-')} "
        f"LED={fsm.get('led','-')} disinfect={fsm.get('disinfect_done',0)}/{fsm.get('disinfect_goal',0)} | "
        f"[CMD] vx={cmd.get('linear_x',0):+.2f} vy={cmd.get('linear_y',0):+.2f} wz={cmd.get('angular_z',0):+.2f} | "
        f"[IR] bits={ir.get('bits','----')} err={ir.get('err',0):+.2f} | "
        f"[VIS] {vis.get('marker_type','NONE')} ({vis.get('angle_deg',0):+.1f}deg) | "
        f"[FUS] {fus.get('event_type','NONE')} d={fus.get('dist_m',9.99):.2f}m"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description='MentorPi 上位机远程控制与状态读取工具')
    parser.add_argument('--host', default='192.168.149.1', help='树莓派 IP（默认 192.168.149.1）')
    parser.add_argument('--port', type=int, default=8088, help='host_control_node 端口（默认 8088）')

    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('status', help='读取一次全车状态')
    sub.add_parser('watch', help='持续刷新全车状态（2Hz）')

    p_cmd = sub.add_parser('cmd', help='下发任务指令：START / ESTOP / RESET / MANUAL_ON / MANUAL_OFF')
    p_cmd.add_argument('name', choices=['START', 'ESTOP', 'RESET', 'MANUAL_ON', 'MANUAL_OFF'])

    p_tel = sub.add_parser('teleop', help='持续发送一段时间的麦轮遥控速度并自动停车')
    p_tel.add_argument('--vx', type=float, default=0.0, help='前后线速度 m/s')
    p_tel.add_argument('--vy', type=float, default=0.0, help='左右平移速度 m/s（正向左）')
    p_tel.add_argument('--wz', type=float, default=0.0, help='旋转角速度 rad/s（正左转）')
    p_tel.add_argument('--sec', type=float, default=0.8, help='持续时间（秒）')

    args = parser.parse_args()
    base = f'http://{args.host}:{args.port}'

    try:
        if args.action == 'status':
            _print_status(_req(f'{base}/api/status'))
        elif args.action == 'watch':
            while True:
                _print_status(_req(f'{base}/api/status'))
                time.sleep(0.5)
        elif args.action == 'cmd':
            res = _req(f'{base}/api/cmd', {'cmd': args.name})
            print('指令响应:', res)
        elif args.action == 'teleop':
            end_t = time.time() + max(0.1, args.sec)
            while time.time() < end_t:
                _req(f'{base}/api/teleop', {
                    'active': True,
                    'linear_x': args.vx,
                    'linear_y': args.vy,
                    'angular_z': args.wz,
                })
                time.sleep(0.1)
            _req(f'{base}/api/teleop', {'active': True, 'linear_x': 0.0, 'linear_y': 0.0, 'angular_z': 0.0})
            print('遥控动作已完成并停车。')
    except KeyboardInterrupt:
        return 0
    except urllib.error.URLError as exc:
        print(f'无法连接树莓派上位机服务 {base}: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
