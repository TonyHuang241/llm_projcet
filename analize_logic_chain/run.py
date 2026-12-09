"""analize_logic_chain 的唯一入口（从任意工作目录都能运行）：

    python analize_logic_chain/run.py [--config 路径] [--skip-explorer]

每次运行都从原始数据重新计算：
  1. data      读逻辑链数据集（reports、edges、queries、sentences），核对表间关系，算每篇研报五类的影响因素个数 N_ic，
               并做 D 占比自检（与 logic_chain_and_forecast_error 的 README 一致，不一致就报错退出）。
  2. describe  (A) 描述性统计：output/figures/ 的图 1、图 2（png 300dpi），output/tables/ 的四个 csv。
  3. explorer  (B) 逐篇逻辑链浏览页：output/explorer/index.html + data/（先删掉旧的 data/ 再重写）。
全程不调用大模型。"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from alc import Config  # noqa: E402


def main(argv=None):
    for s in (sys.stdout, sys.stderr):  # 输出重定向到文件时 Windows 默认 cp1252 / gbk，写不了中文
        if hasattr(s, 'reconfigure'):
            s.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description='财务逻辑链数据集的描述性统计图和逐篇逻辑链浏览页')
    ap.add_argument('--config', default=None, help='配置文件，默认本目录的 config.json')
    ap.add_argument('--skip-explorer', action='store_true', help='只做描述性统计，不生成浏览页')
    a = ap.parse_args(argv)
    cfg = Config(a.config)
    cfg.out.mkdir(parents=True, exist_ok=True)
    from alc import data, describe, explorer
    t_all = time.perf_counter()

    t0 = time.perf_counter()
    print('[data] 开始')
    D = data.load(cfg, with_text=not a.skip_explorer)
    counts = data.per_report_counts(D['reports'], D['edges'])
    print('[data] D 占比自检通过：')
    print('\n'.join(data.self_check(counts)))
    print(f'[data] 完成（{time.perf_counter() - t0:.1f} 秒）')

    t0 = time.perf_counter()
    print('[describe] 开始')
    share, stats = describe.run(cfg, counts)
    for _, r in share.iterrows():
        print(f'  {r.category}: {int(r.n_reports_with_chain):,} 篇，{100 * r.share:.1f}%')
    for _, s in stats.iterrows():
        print(f'  {s.category}: 均值 {s["mean"]:.3f}，标准差 {s.sd:.3f}，中位数 {s["median"]:g}，P75 {s.p75:g}，P90 {s.p90:g}，'
              f'P99 {s.p99:g}，最大 {s["max"]:g}，取 0 {100 * s.zero_share:.1f}%，N>0 时均值 {s.cond_mean:.3f}、中位数 {s.cond_median:g}')
    print(f'[describe] 完成（{time.perf_counter() - t0:.1f} 秒），图在 {cfg.figures}，表在 {cfg.tables}')

    if not a.skip_explorer:
        t0 = time.perf_counter()
        print('[explorer] 开始')
        info = explorer.build(cfg, D, counts)
        print(f'  研报 {info["n_reports"]:,} 篇（每篇一个数据文件），文件共 {info["n_files"]:,} 个，总大小 {info["size"]}')
        print(f'[explorer] 完成（{time.perf_counter() - t0:.1f} 秒），双击打开 {cfg.explorer / "index.html"}')
    print(f'全部完成（{time.perf_counter() - t_all:.1f} 秒），输出在 {cfg.out}')


if __name__ == '__main__':
    main()
