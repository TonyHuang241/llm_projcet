"""(A) 描述性统计：图 1、图 2（png 300dpi）和对应的 csv。

样本为全部研报（17748 篇，没有边的也在内，各类计 0）；N_ic、D_ic 的定义见 data.py。
  图 1 fig1_category_share     每类柱高 = D_ic 的均值（有该类逻辑链的研报占全部研报的比例），另加中性灰的参照柱“任一类”
                               （至少有一条边的研报占比）；柱顶标注占比和篇数。
  图 2 fig2_factor_count_dist  每类一个子图：N_ic 取各整数值的研报占比；尾部按该类 N_ic 的 99 分位数 k（向上取整）截断，
                               ≥ k 的合并成一根柱；文本框标注统计量。五个子图共用纵轴。
分位数（中位数、P75、P90、P99）用 numpy 默认的线性插值；标准差 ddof = 1。
"""
import math

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.patches import PathPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

from . import AXIS, CAT_KEYS, CAT_NAMES, COLORS_LIGHT, CSV_KW, GRID, INK, INK2, NEUTRAL, TAIL_Q  # noqa: E402

DPI = 300


def setup_fonts():
    """中文字体：Microsoft YaHei，找不到时用 SimHei；负号用 ASCII 减号，避免方框。"""
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    fam = [f for f in ('Microsoft YaHei', 'SimHei') if f in have]
    if not fam:
        raise SystemExit('找不到中文字体 Microsoft YaHei 或 SimHei，图上的中文会显示成方框')
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': fam + ['DejaVu Sans'], 'axes.unicode_minus': False,
        'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
        'text.color': INK, 'axes.linewidth': 0.8, 'xtick.major.size': 0, 'ytick.major.size': 0,
    })
    return fam[0]


# ---------------------------------------------------------------- 统计量
def count_stats(x):
    """一类 N_ic（整数数组，全部研报）的统计量。"""
    x = np.asarray(x, dtype=float)
    pos = x[x > 0]
    q = np.quantile(x, [0.5, 0.75, 0.9, TAIL_Q])
    return {
        'N': len(x), 'mean': x.mean(), 'sd': x.std(ddof=1), 'median': q[0], 'p75': q[1], 'p90': q[2], 'p99': q[3],
        'max': x.max(), 'zero_share': (x == 0).mean(), 'n_pos': len(pos),
        'cond_mean': pos.mean() if len(pos) else np.nan, 'cond_median': np.median(pos) if len(pos) else np.nan,
        'tail_k': max(1, int(math.ceil(q[3]))),
    }


def build_tables(counts, cfg):
    """写四个 csv，返回 (share 表, stats 表, freq 表)。"""
    n = len(counts)
    rows = []
    for c, k in zip(CAT_NAMES, CAT_KEYS):
        m = int((counts[f'N_{k}'] >= 1).sum())
        rows.append({'category': c, 'n_reports_with_chain': m, 'n_reports_total': n, 'share': m / n})
    m = int((counts.N_ALL >= 1).sum())
    rows.append({'category': '任一类', 'n_reports_with_chain': m, 'n_reports_total': n, 'share': m / n})
    share = pd.DataFrame(rows)
    share['share_pct'] = (100 * share.share).round(2)

    stats = pd.DataFrame([{'category': c, **count_stats(counts[f'N_{k}'])} for c, k in zip(CAT_NAMES, CAT_KEYS)])

    fr = []
    for c, k in zip(CAT_NAMES, CAT_KEYS):
        vc = counts[f'N_{k}'].value_counts().sort_index()
        for v, cnt in vc.items():
            fr.append({'category': c, 'value': int(v), 'n_reports': int(cnt), 'share': cnt / n})
    freq = pd.DataFrame(fr)

    cfg.tables.mkdir(parents=True, exist_ok=True)
    share.to_csv(cfg.tables / 'category_share.csv', **CSV_KW)
    stats.to_csv(cfg.tables / 'factor_count_stats.csv', **CSV_KW)
    freq.to_csv(cfg.tables / 'factor_count_freq.csv', **CSV_KW)
    counts.to_csv(cfg.tables / 'per_report_counts.csv', **CSV_KW)
    return share, stats, freq


# ---------------------------------------------------------------- 画图的小工具
def rounded_bar(ax, x, h, w, color, r_pt=3.0, zorder=2):
    """在 ax 上画一根从 0 长到 h 的柱：顶端两角圆角（半径 r_pt 磅），底端方角。须在坐标范围和版式固定之后调用。"""
    if h <= 0:
        return
    fig = ax.figure
    p0 = ax.transData.transform((0, 0))
    p1 = ax.transData.transform((1, 1))
    sx, sy = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])  # 每个数据单位多少像素
    r_px = r_pt * fig.dpi / 72
    rx, ry = min(r_px / sx, w / 2), r_px / sy
    if ry > h:
        rx, ry = rx * h / ry, h
    x0, x1 = x - w / 2, x + w / 2
    verts = [(x0, 0), (x0, h - ry), (x0, h), (x0 + rx, h), (x1 - rx, h), (x1, h), (x1, h - ry), (x1, 0), (x0, 0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CURVE3, MPath.CURVE3,
             MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor='none', zorder=zorder))


def style_axes(ax):
    """去掉上、右框线，左框线也去掉（只留水平网格线），底线用坐标轴灰。"""
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)
    ax.grid(axis='y', color=GRID, linewidth=0.8, linestyle='-')
    ax.set_axisbelow(True)


def save(fig, cfg, name):
    cfg.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.figures / f'{name}.png', dpi=DPI, facecolor='white')
    plt.close(fig)


def fmt_num(v):
    """统计量的显示：整数显示整数，否则 2 位小数。"""
    if pd.isna(v):
        return '—'
    return f'{int(round(v)):,}' if abs(v - round(v)) < 1e-9 else f'{v:.2f}'


# ---------------------------------------------------------------- 图 1
def fig1(share, cfg):
    n = int(share.n_reports_total.iloc[0])
    fig = plt.figure(figsize=(8.6, 5.0))
    ax = fig.add_axes([0.085, 0.11, 0.895, 0.70])
    xs = [0, 1, 2, 3, 4, 5.35]  # 参照柱“任一类”和五类之间多留一点空
    labels = list(share.category)
    colors = COLORS_LIGHT + [NEUTRAL]
    ax.set_xlim(-0.6, 5.95)
    ax.set_ylim(0, 0.85)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v * 100:.0f}%'))
    style_axes(ax)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=11, color=INK)
    ax.tick_params(axis='x', pad=6)
    ax.tick_params(axis='y', labelsize=9.5)
    ax.set_ylabel('占全部研报的比例', fontsize=10)
    ax.axvline(4.675, color=GRID, linewidth=0.8, ymax=0.92, zorder=1)  # 五类与参照柱之间的分隔细线
    for x, (_, r), col in zip(xs, share.iterrows(), colors):
        rounded_bar(ax, x, r.share, 0.5, col)
        ax.text(x, r.share + 0.012, f'{100 * r.share:.1f}%\n({int(r.n_reports_with_chain):,} 篇)', ha='center', va='bottom',
                fontsize=9.5, color=INK, linespacing=1.25)
    fig.text(0.085, 0.945, '图 1  五类财务逻辑链在全部研报中的占比', fontsize=14, fontweight='bold', color=INK, ha='left')
    fig.text(0.085, 0.905, f'分母为全部研报 N = {n:,} 篇（含没有抽出逻辑链的研报）。柱高 = 这一类至少有 1 个影响因素（$D_{{ic}}=1$）的研报占比；\n'
             '灰色参照柱“任一类” = 至少有一条边（任一类逻辑链）的研报占比。柱顶为占比和篇数。', fontsize=9, color=INK2, ha='left', va='top',
             linespacing=1.5)
    save(fig, cfg, 'fig1_category_share')


# ---------------------------------------------------------------- 图 2
def fig2(counts, stats, cfg):
    n = len(counts)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.855, bottom=0.075, wspace=0.16, hspace=0.42)
    ymax = 1.06
    for i, (c, k) in enumerate(zip(CAT_NAMES, CAT_KEYS)):
        ax = axes.flat[i]
        st = stats.iloc[i]
        x = counts[f'N_{k}'].to_numpy()
        kk = int(st.tail_k)
        mx = int(st['max'])
        vals = list(range(kk)) + [kk]
        shares = [(x == v).mean() for v in range(kk)] + [(x >= kk).mean()]
        ticklab = [str(v) for v in range(kk)] + [f'≥{kk}' if mx > kk else str(kk)]
        ax.set_xlim(-0.6, kk + 0.6)
        ax.set_ylim(0, ymax)
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v * 100:.0f}%' if v <= 1.0001 else ''))
        style_axes(ax)
        ax.set_xticks(vals)
        ax.set_xticklabels(ticklab, fontsize=9)
        ax.tick_params(axis='y', labelsize=9, labelleft=(i % 3 == 0))
        w = min(0.62, 0.62 * 8 / (kk + 1) + 0.1)
        for v, s in zip(vals, shares):
            rounded_bar(ax, v, s, w, NEUTRAL if v == 0 else COLORS_LIGHT[i], r_pt=2.5)
        # 只标两根柱：N = 0 和合并的尾部柱
        ax.text(0, shares[0] + 0.012, f'{100 * shares[0]:.1f}%', ha='center', va='bottom', fontsize=8.5, color=INK)
        ax.text(kk, shares[-1] + 0.012, f'{100 * shares[-1]:.1f}%', ha='center', va='bottom', fontsize=8.5, color=INK)
        # 标题：类名前加一个同色方块作为身份标记（文字本身用正文色）
        ax.set_title(f'{c}', loc='left', fontsize=12, fontweight='bold', color=INK, pad=8, x=0.045)
        ax.add_patch(FancyBboxPatch((0.0, 1.035), 0.028, 0.045, boxstyle='round,pad=0,rounding_size=0.006',
                                    transform=ax.transAxes, facecolor=COLORS_LIGHT[i], edgecolor='none', clip_on=False))
        ax.set_xlabel(f'影响因素个数 $N_{{ic}}$（最右柱合并 $N_{{ic}}\\geq {kk}$，{kk} = P99 向上取整）' if mx > kk else
                      f'影响因素个数 $N_{{ic}}$', fontsize=8.8)
        if i % 3 == 0:
            ax.set_ylabel('研报占比', fontsize=9.5)
        lab = ['N', '均值', '标准差', '中位数', 'P75', 'P90', 'P99', '最大值', '取 0 的占比', '$N_{ic}>0$ 时均值', '$N_{ic}>0$ 时中位数']
        val = [f'{int(st.N):,}', f'{st["mean"]:.2f}', f'{st.sd:.2f}', fmt_num(st['median']), fmt_num(st.p75), fmt_num(st.p90),
               fmt_num(st.p99), fmt_num(st['max']), f'{100 * st.zero_share:.1f}%', f'{st.cond_mean:.2f}', fmt_num(st.cond_median)]
        x_l, x_r, y0, dy = 0.52, 0.975, 0.955, 0.06
        ax.add_patch(FancyBboxPatch((x_l - 0.025, y0 - dy * len(lab) - 0.012), x_r - x_l + 0.04, dy * len(lab) + 0.04,
                                    boxstyle='round,pad=0,rounding_size=0.015', transform=ax.transAxes,
                                    facecolor='white', edgecolor=GRID, linewidth=0.8, zorder=3))
        for j, (a, b) in enumerate(zip(lab, val)):
            yy = y0 - dy * j
            ax.text(x_l, yy, a, transform=ax.transAxes, ha='left', va='top', fontsize=8.3, color=INK2, zorder=4)
            ax.text(x_r, yy, b, transform=ax.transAxes, ha='right', va='top', fontsize=8.3, color=INK, zorder=4)
    # 第六格：说明
    ax = axes.flat[5]
    ax.axis('off')
    note = ('口径\n\n'
            f'• 样本：全部研报 N = {n:,} 篇，没有抽出逻辑链的研报计 0。\n'
            '• $N_{ic}$：研报 $i$ 中结果端属于大类 $c$ 的边里，\n   不同影响因素（cause）的个数。同一因素连到同类\n'
            '   的几个财务词算 1 个；同一连接在几句里出现算 1 个。\n'
            '• 纵轴：$N_{ic}$ 取该值的研报占全部研报的比例，\n   五个子图共用纵轴。\n'
            '• 灰柱为 $N_{ic}=0$（这一类没有逻辑链）。\n'
            '• 最右一根柱合并了 $N_{ic}\\geq k$ 的研报，\n   $k$ = 该类 $N_{ic}$ 的 99 分位数向上取整。\n'
            '• 分位数用线性插值，标准差 ddof = 1。\n'
            '• 柱顶只标注 $N_{ic}=0$ 柱和尾部柱的占比；\n   每个取值的篇数和占比见 factor_count_freq.csv。')
    ax.text(0.03, 0.97, note, transform=ax.transAxes, ha='left', va='top', fontsize=9.2, color=INK2, linespacing=1.5)
    fig.text(0.06, 0.955, '图 2  每篇研报各类逻辑链的影响因素个数 $N_{ic}$ 的分布', fontsize=14, fontweight='bold', color=INK, ha='left')
    fig.text(0.06, 0.918, f'全部研报 N = {n:,} 篇；每个子图为一类，柱高 = 研报占比；文本框为该类 $N_{{ic}}$ 的统计量（含取 0 的研报）',
             fontsize=9, color=INK2, ha='left')
    save(fig, cfg, 'fig2_factor_count_dist')


def run(cfg, counts):
    setup_fonts()
    share, stats, freq = build_tables(counts, cfg)
    fig1(share, cfg)
    fig2(counts, stats, cfg)
    return share, stats
