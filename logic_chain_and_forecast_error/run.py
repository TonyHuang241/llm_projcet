"""logic_chain_and_forecast_error 的唯一入口（从任意工作目录都能运行）：

    python logic_chain_and_forecast_error/run.py [--config 路径]

每次运行都从原始数据重新计算，不保存中间结果：
  1. sample：读逻辑链（reports、edges、nodes）、分析师预测 EST_COMP_TN、年报、日行情和预测误差文件 → 研究范围、本篇预测、基础样本、
     目标财年、同行时滞、六个控制变量、五类逻辑链变量（哑变量 D_c、影响因素个数 N_c）、被解释变量 → 缩尾，得到回归样本（只在内存里）。
  2. regress：各窗口（config 的 horizons，现为 H1、H2）× 两种逻辑链变量 × 六列（单独放入一类、五类同时放入）的回归，
     写 output/reg_long.csv 和 output/regression_tables.csv（表 1–4 自上而下放在这一个文件里，表与表之间空一行）。
全程不调用大模型。"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lcfe import Config  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description='五类财务逻辑链与分析师盈利预测误差：是否存在、影响因素个数两种口径的回归（公司 + 目标财年 + 券商固定效应）')
    ap.add_argument('--config', default=None, help='配置文件，默认本目录的 config.json')
    a = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):  # 输出重定向到文件时 Windows 默认 cp1252，写不了中文
        if hasattr(s, 'reconfigure'):
            s.reconfigure(encoding='utf-8')
    cfg = Config(a.config)
    cfg.out.mkdir(parents=True, exist_ok=True)
    from lcfe import regress, sample
    t_all = time.perf_counter()

    t0 = time.perf_counter()
    print('[sample] 开始')
    D = sample.build(cfg)
    print(f'[sample] 完成（{time.perf_counter() - t0:.1f} 秒）')

    t0 = time.perf_counter()
    print('[regress] 开始')
    regress.run(cfg, D)
    print(f'[regress] 完成（{time.perf_counter() - t0:.1f} 秒）')
    print(f'全部完成（{time.perf_counter() - t_all:.1f} 秒），输出在 {cfg.out}')


if __name__ == '__main__':
    main()
