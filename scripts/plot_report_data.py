"""从 docs/data/run_*.csv 一键生成课程设计报告高清曲线图到 docs/report_assets/。

用法：
    python3 scripts/plot_report_data.py docs/data/run_20261226_100000.csv
"""

import argparse
import csv
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description='Plot disinfection car CSV log for report')
    parser.add_argument('csv_file', type=str, help='CSV 日志文件路径')
    parser.add_argument('--out-dir', type=str, default='docs/report_assets', help='图表输出目录')
    args = parser.parse_args()

    if not os.path.isfile(args.csv_file):
        print(f'找不到 CSV 文件: {args.csv_file}')
        sys.exit(1)

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('未安装 matplotlib，请先执行: pip install matplotlib')
        sys.exit(1)

    ts_list, err_list, dist_list, vx_list, wz_list = [], [], [], [], []
    with open(args.csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ts_list.append(float(row['ts']))
                err_list.append(float(row['err']))
                dist_list.append(float(row['obstacle_dist_m']))
                vx_list.append(float(row['linear_x']))
                wz_list.append(float(row['angular_z']))
            except (KeyError, ValueError):
                continue

    if not ts_list:
        print('CSV 中无有效数据行。')
        sys.exit(1)

    t0 = ts_list[0]
    t = [x - t0 for x in ts_list]

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.csv_file))[0]
    out_path = os.path.join(args.out_dir, f'{stem}_curves.png')

    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)

    axes[0].plot(t, err_list, linewidth=1.4, color='#1E3A5F')
    axes[0].axhline(0.0, linestyle='--', linewidth=0.8, color='#94A3B8')
    axes[0].set_ylabel('Line Error (err)')
    axes[0].set_title(f'Run Telemetry: {stem}')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, dist_list, linewidth=1.4, color='#D97706')
    axes[1].set_ylabel('Front Dist (m)')
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, vx_list, linewidth=1.4, color='#16A34A', label='linear_x (m/s)')
    axes[2].plot(t, wz_list, linewidth=1.2, color='#DC2626', alpha=0.85, label='angular_z (rad/s)')
    axes[2].set_ylabel('Velocity')
    axes[2].set_xlabel('Time (s)')
    axes[2].legend(loc='upper right')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f'已生成图表: {out_path}')


if __name__ == '__main__':
    main()
