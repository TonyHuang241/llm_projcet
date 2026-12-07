"""category_describe 的两张论文用图（黑白打印风格，PNG），只读本研究已有的输出，不改动原有输出文件。

  图一  fig_presence.png：五个大类和“至少有一类”的逻辑链存在比例（柱状图，柱上标数值）。五类的比例取 summary.csv 的 share_mentioned；
        “至少有一类”= per_report.parquet 中五类 n_factors 至少一个 ≥ 1 的研报占全部研报的比例（与 manifest.json 的 n_nonempty 核对）。
  图二  fig_nfactors.png：五个大类各一个子图，影响因素个数 n_ic 的频数分布（frequency.csv：1–10 各一组、≥11 合并；纵轴为占该类有逻辑链研报的
        比例），子图内标出 summary.csv 的篇数、均值、中位数、上下四分位数、最大值。

在仓库根目录运行（默认样本 hs300_full、抽取版本 v3，要先有 python run.py study category_describe 的输出）：
    python -m src.studies.category_describe.figures
    python -m src.studies.category_describe.figures --sample hs300_full --version v3
"""
import argparse
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import study_dir  # noqa: E402

STUDY = 'category_describe'
INK, BAR, GRID = '#000000', '#7f7f7f', '#d9d9d9'
BINS = [str(k) for k in range(1, 11)] + ['≥11']


def setup():
    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'SimHei'], 'axes.unicode_minus': False, 'font.size': 9,
                         'axes.edgecolor': INK, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                         'xtick.color': INK, 'ytick.color': INK, 'axes.labelcolor': INK, 'savefig.dpi': 300})


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def load(out):
    sm = pd.read_csv(out / 'summary.csv', encoding='utf-8-sig').sort_values('order')
    fq = pd.read_csv(out / 'frequency.csv', encoding='utf-8-sig', dtype={'n_factors': str})
    per = pd.read_parquet(out / 'per_report.parquet')
    man = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    return sm, fq, per, man


def any_share(per, man):
    cols = [c for c in per.columns if c.startswith('n_factors')]
    if not cols:
        raise SystemExit(f'per_report.parquet 没有 n_factors 列：{list(per.columns)}')
    if len(cols) == 1:  # 长表：report_id × category
        anyc = per.groupby('report_id')[cols[0]].max() >= 1
    else:
        anyc = (per[cols] >= 1).any(axis=1)
    n_any = int(anyc.sum())
    if n_any != man['n_nonempty']:
        raise SystemExit(f'至少有一类的研报 {n_any} 篇，与 manifest 的 n_nonempty {man["n_nonempty"]} 不一致')
    return n_any / man['n_reports'], n_any


def fig_presence(sm, share_any, path):
    labels = list(sm.category) + ['至少有一类']
    vals = [100 * v for v in sm.share_mentioned] + [100 * share_any]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    xs = range(len(vals))
    ax.bar(xs, vals, width=0.6, color=[BAR] * 5 + ['#404040'], edgecolor=INK, linewidth=0.5)
    for x, v in zip(xs, vals):
        ax.text(x, v + 1.2, f'{v:.1f}%', ha='center', va='bottom', fontsize=8.5, color=INK)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)
    ax.set_ylabel('占全部研报的比例（%）')
    ax.set_ylim(0, max(vals) * 1.15)
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_nfactors(sm, fq, path):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharey=True)
    top = 100 * fq.share.max() * 1.12
    for ax, (_, r) in zip(axes.flat, sm.iterrows()):
        f = fq[fq.category == r.category].set_index('n_factors').reindex(BINS)
        if f.n_reports.isna().any():
            raise SystemExit(f'{r.category} 的频数表缺组')
        ax.bar(range(len(BINS)), 100 * f.share.to_numpy(), width=0.7, color=BAR, edgecolor=INK, linewidth=0.4)
        ax.set_xticks(range(len(BINS)))
        ax.set_xticklabels(BINS, fontsize=7)
        ax.set_ylim(0, top)
        ax.set_title(r.category, fontsize=9.5)
        txt = (f'篇数 {int(r.n_mentioned)}\n均值 {r["mean"]:.2f}\n中位数 {r["median"]:g}\n'
               f'四分位数 {r.q1:g}–{r.q3:g}\n最大值 {int(r["max"])}')
        ax.text(0.97, 0.95, txt, transform=ax.transAxes, ha='right', va='top', fontsize=7.5, linespacing=1.4, color=INK)
        style(ax)
    axes.flat[5].axis('off')
    for ax in axes[:, 0]:
        ax.set_ylabel('占该类有逻辑链研报（%）')
    for ax in list(axes[1, :2]) + [axes[0, 2]]:
        ax.set_xlabel('影响因素个数', fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(sample='hs300_full', version='v3'):
    out = study_dir(STUDY, sample, version)
    setup()
    sm, fq, per, man = load(out)
    share_any, n_any = any_share(per, man)
    fig_presence(sm, share_any, out / 'fig_presence.png')
    fig_nfactors(sm, fq, out / 'fig_nfactors.png')
    print(f'至少有一类 {n_any} 篇（{100 * share_any:.1f}%）；图已写到 {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='category_describe 的两张论文用图')
    ap.add_argument('--sample', default='hs300_full')
    ap.add_argument('--version', default='v3')
    a = ap.parse_args()
    main(a.sample, a.version)
