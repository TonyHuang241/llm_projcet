"""cross_firm_momentum 的唯一入口（从任意工作目录都能运行）：

    python cross_firm_momentum/run.py [--config 路径] [--step all|peers|momentum|double] [--frequency month|week]

peers：读逻辑链 → 因素向量 → 公司向量 → 同伴，写 output/peers.csv；只有逻辑链数据、嵌入参数或同伴参数变了才需要重跑。
momentum：读 output/peers.csv、日行情、因子文件 → 按 config 的 frequency（月度或周度）算 PR 信号、五分组、组合收益、时间序列 α，
写 output/alpha_table_<频率>.csv、output/alpha_details_<频率>.csv。
double：在 momentum 的基础上加行业表 → 行业动量 IND × PR 的 5 × 5 条件双重排序、组合收益、时间序列 α，写 output/double_sort_table_<频率>.csv、
output/double_sort_details_<频率>.csv。
--frequency 只在本次运行中覆盖 config 的 frequency。all（默认）依次跑 peers、momentum、double。"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cfm import Config  # noqa: E402

STEPS = ['peers', 'momentum', 'double']


def main(argv=None):
    ap = argparse.ArgumentParser(description='基于研报逻辑相似度的 cross-firm momentum：同伴、PR 五分组、多因子 α、行业动量双重排序')
    ap.add_argument('--config', default=None, help='配置文件，默认本目录的 config.json')
    ap.add_argument('--step', default='all', choices=['all'] + STEPS)
    ap.add_argument('--frequency', default=None, choices=['month', 'week'], help='覆盖 config 的 frequency')
    a = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):  # 输出重定向到文件时 Windows 默认 cp1252，写不了中文
        if hasattr(s, 'reconfigure'):
            s.reconfigure(encoding='utf-8')
    cfg = Config(a.config, a.frequency)
    cfg.out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    for s in STEPS if a.step == 'all' else [a.step]:
        t0 = time.perf_counter()
        print(f'[{s}] 开始')
        if s == 'peers':
            from cfm import peers
            peers.run(cfg)
        elif s == 'momentum':
            from cfm import momentum
            momentum.run(cfg)
        else:
            from cfm import double_sort
            double_sort.run(cfg)
        print(f'[{s}] 完成（{time.perf_counter() - t0:.1f} 秒）')
    print(f'全部完成（{time.perf_counter() - t_all:.1f} 秒），输出在 {cfg.out}')


if __name__ == '__main__':
    main()
