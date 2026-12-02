"""category_describe 的计算和页面：按大类统计提到的研报和影响因素个数，生成内联 SVG 的静态页面（口径见本目录 __init__.py 开头）。"""
import html as H
import math

import numpy as np
import pandas as pd

# 页面配色（dataviz 技能的参考配色，浅色）：单一系列用第 1 色，平均数竖线用第 2 色
SURFACE = '#fcfcfb'
INK, INK2, MUTED = '#0b0b0b', '#52514e', '#898781'
GRID, AXIS = '#e1e0d9', '#c3c2b7'
BLUE, ORANGE = '#2a78d6', '#eb6834'
FONT = '"PingFang SC","Microsoft YaHei",system-ui,sans-serif'


# ---------------------------------------------------------------- 计算

def compute(sample, version):
    """返回 (大类 {名: [词]}, 每篇×每类表, 每类汇总表, 频数表（每类 TOP_BIN 行）, 图非空的研报数)。
    一篇研报“提到”某大类 = 抽取出的图里该类的财务词至少连到 1 个影响因素（n_factors ≥ 1）。"""
    from src.graph.load import read_table
    from src.graph.v3.rules import read_seed_categories
    cats = read_seed_categories()
    word2cat = {w: c for c, ws in cats.items() for w in ws}

    rids = read_table('reports', sample, columns=['report_id'], version=version).report_id
    if rids.duplicated().any():
        raise SystemExit('reports 表里有重复的 report_id')
    nodes = read_table('nodes', sample, columns=['node', 'is_seed', 'category'], version=version)
    seeds = nodes[nodes.is_seed.astype(bool)][['report_id', 'node', 'category']]
    if seeds.duplicated(['report_id', 'node']).any():
        raise SystemExit('nodes 表里同一篇研报的同一个种子词出现了多行')
    expect = seeds.node.map(word2cat)
    bad = seeds[expect.isna() | (expect != seeds.category)]
    if len(bad):
        raise SystemExit(f'nodes 表的 category 与 seed_terms.txt 的大类不一致（{len(bad)} 行），例如：\n'
                         + bad.head(10).to_string(index=False))
    if not set(seeds.report_id) <= set(rids):
        raise SystemExit('nodes 表里有不在 reports 表里的研报')

    edges = read_table('edges', sample, columns=['cause', 'effect', 'layer'], version=version)
    if not set(edges.report_id) <= set(rids):
        raise SystemExit('edges 表里有不在 reports 表里的研报')
    n_nonempty = edges.report_id.nunique()  # 图非空（至少 1 条边）的研报数
    edges = edges[edges.layer == 0]
    e = edges.merge(seeds.rename(columns={'node': 'effect'}), on=['report_id', 'effect'], how='left', validate='m:1')
    if e.category.isna().any():
        raise SystemExit(f'edges 表里有 {int(e.category.isna().sum())} 条边的 effect 不是同篇的种子词节点')
    nf = e.groupby(['report_id', 'category']).cause.nunique().rename('n_factors')

    per = pd.DataFrame({'report_id': np.repeat(rids.to_numpy(), len(cats)),
                        'category': np.tile(list(cats), len(rids))})
    per = per.merge(nf.reset_index(), on=['report_id', 'category'], how='left', validate='1:1')
    per['n_factors'] = per.n_factors.fillna(0).astype('int64')
    per.insert(2, 'mentioned', per.n_factors >= 1)

    rows, freq = [], []
    for i, c in enumerate(cats, 1):
        p = per[per.category == c]
        x = p.n_factors[p.mentioned].astype(float)
        q1, med, q3 = (float(x.quantile(q)) for q in (0.25, 0.5, 0.75))
        rows.append(dict(order=i, category=c, n_reports=len(p), n_mentioned=len(x), share_mentioned=len(x) / len(p),
                         mean=float(x.mean()), median=med, q1=q1, q3=q3, max=float(x.max())))
        counts = x.clip(upper=TOP_BIN).astype(int).value_counts()
        for k in range(1, TOP_BIN + 1):
            n = int(counts.get(k, 0))
            freq.append(dict(category=c, n_factors=bin_label(k), n_reports=n, share=n / len(x) if len(x) else float('nan')))
    return cats, per, pd.DataFrame(rows), pd.DataFrame(freq), n_nonempty


TOP_BIN = 11  # 直方图按整数分组：1–10 各一组，≥ 11 合并成最后一组


def bin_label(k):
    return f'≥{TOP_BIN}' if k >= TOP_BIN else str(k)


COMBO_SIZES = (2, 3)  # 统计三：两类组合、三类组合
COMBO_SEP = ' + '


def combinations(per, cats):
    """统计三：任意两类、三类组合各有多少篇研报同时提到组合里的每一类（不排除还提到其他类），分母是全部研报。
    返回 k、combo（组合内各类按清单顺序，用“ + ”连接）、n_reports、share；按 k 分组，组内按 share 降序（相同时按组合的生成顺序）。"""
    from itertools import combinations as combos
    m = per.pivot(index='report_id', columns='category', values='mentioned')[list(cats)].astype(bool)
    rows = []
    for k in COMBO_SIZES:
        for c in combos(list(cats), k):  # 按清单顺序生成，组合内各类也按清单顺序
            n = int(m[list(c)].all(axis=1).sum())
            rows.append(dict(k=k, combo=COMBO_SEP.join(c), n_reports=n, share=n / len(m), _order=len(rows)))
    t = pd.DataFrame(rows).sort_values(['k', 'share', '_order'], ascending=[True, False, True])
    return t.drop(columns='_order').reset_index(drop=True)


# 统计四：大类 → 变量名后缀（顺序同清单）；SD_MEAN 是五个 SD 的平均
CAT_SUFFIX = {'收入': 'REV', '成本与毛利': 'COST', '费用': 'EXP', '盈利与业绩': 'EARN', '公司估值': 'VAL'}
SD_MEAN, SD_MEAN_LABEL = 'SD_MEAN', '五类平均'
SD_BIN, SD_TOP = 0.05, 0.75  # 直方图：恰好为 0 单独一组，其余 (0, 0.05]、…、(0.70, 0.75]（n = 2 时 SD 最大 0.7071）


def sd_variables(cats):
    """统计四的六个指标 [(变量名, 中文名)]：SD_REV、SD_COST、SD_EXP、SD_EARN、SD_VAL（顺序同清单）和 SD_MEAN。"""
    if list(cats) != list(CAT_SUFFIX):
        raise SystemExit(f'统计四的变量名按五大类 {list(CAT_SUFFIX)} 定义，现在的清单大类是 {list(cats)}，要先改 CAT_SUFFIX')
    return [(f'SD_{CAT_SUFFIX[c]}', c) for c in cats] + [(SD_MEAN, SD_MEAN_LABEL)]


def half_label(dates):
    """YYYYMMDD -> “2024H1”（1–6 月）/“2024H2”（7–12 月）；格式不对就报错。"""
    d = dates.astype(str)
    month = pd.to_numeric(d.str[4:6], errors='coerce')
    ok = d.str.fullmatch(r'\d{8}').fillna(False).astype(bool) & month.between(1, 12)
    if not ok.all():
        raise SystemExit(f'reports 表的 date 有不是 YYYYMMDD 的值，例如：{d[~ok].head(5).tolist()}')
    return d.str[:4] + pd.Series(np.where(month <= 6, 'H1', 'H2'), index=d.index)


def company_half(sample, version, per, cats):
    """统计四：每个公司（stock_code）每个半年（reports 表 date 的 1–6 月为 H1、7–12 月为 H2）一行。
    D_c = 研报是否提到大类 c（per 的 mentioned，图为空的研报五类都是 0）；P_c 是公司半年内 D_c 的均值，SD_c 是 D_c 序列的样本
    标准差（ddof = 1，按 0/1 序列的公式 sqrt(k(n-k)/(n(n-1))) 算，k 是 1 的个数，全同时恰好为 0；与 pandas std 核对一次）；
    SD_MEAN 是五个 SD 的平均。n = 1 的公司半年也列出，SD 记为空。返回 (公司半年表, 六个指标的描述统计表)。"""
    from src.graph.load import read_table
    sds = sd_variables(cats)
    r = read_table('reports', sample, columns=['stock_code', 'company', 'date'], version=version)
    names = r.groupby('stock_code').company.nunique()
    if (names > 1).any():
        raise SystemExit(f'有 stock_code 对应多个公司名：{names[names > 1].index.tolist()[:10]}')
    r = r.assign(half=half_label(r.date))
    d = per.pivot(index='report_id', columns='category', values='mentioned')[list(cats)].astype(int)
    d.columns = [CAT_SUFFIX[c] for c in cats]
    x = r[['report_id', 'stock_code', 'company', 'half']].merge(d, left_on='report_id', right_index=True, how='left', validate='1:1')
    if x[d.columns].isna().any().any() or len(d) != len(r):
        raise SystemExit('per_report 和 reports 表的研报对不上')
    g = x.groupby(['stock_code', 'half'], sort=True)
    out = g.agg(company=('company', 'first'), n_reports=('report_id', 'size')).reset_index()
    out = out[['stock_code', 'company', 'half', 'n_reports']]
    k = g[list(d.columns)].sum().reset_index(drop=True)
    n = out.n_reports.to_numpy(dtype=float)
    for s in d.columns:
        out[f'P_{s}'] = k[s].to_numpy() / n
    for s in d.columns:
        kk = k[s].to_numpy(dtype=float)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[f'SD_{s}'] = np.where(n >= 2, np.sqrt(kk * (n - kk) / (n * (n - 1))), np.nan)
    sd_cols = [v for v, _ in sds[:-1]]
    out[SD_MEAN] = out[sd_cols].mean(axis=1, skipna=False)
    check = g[list(d.columns)].std(ddof=1).reset_index(drop=True)  # 核对：pandas std 与公式一致
    for s in d.columns:
        if not np.allclose(out[f'SD_{s}'], check[s], atol=1e-12, equal_nan=True):
            raise SystemExit(f'SD_{s} 与 pandas std 不一致')
    if (out[[v for v, _ in sds]].max() > SD_TOP + 1e-12).any():
        raise SystemExit(f'有 SD 超过 {SD_TOP}（0/1 序列的样本标准差在 n ≥ 2 时不超过 0.7071，不应发生）')

    rows = []
    for v, label in sds:
        s = out[v].dropna()
        rows.append(dict(variable=v, label=label, n=len(s), mean=s.mean(), sd=s.std(ddof=1), min=s.min(),
                         p25=s.quantile(0.25), p50=s.quantile(0.5), p75=s.quantile(0.75), max=s.max(),
                         share_zero=float((s == 0).mean())))
    return out, pd.DataFrame(rows)


def sd_bins():
    """统计四直方图的组：[(标签, 左端, 右端)]，第一组是恰好为 0，其余左开右闭、宽 SD_BIN。"""
    m = round(SD_TOP / SD_BIN)
    return [('0', 0.0, 0.0)] + [(f'({i * SD_BIN:.2f}, {(i + 1) * SD_BIN:.2f}]', i * SD_BIN, (i + 1) * SD_BIN) for i in range(m)]


def sd_frequency(values):
    """一组 SD 值（已去掉空值）-> 各组的个数（顺序同 sd_bins）。"""
    v = np.asarray(values, dtype=float)
    m = round(SD_TOP / SD_BIN)
    # (0, 0.05] -> 1，(0.05, 0.10] -> 2，…；减一个很小的数，防止恰好落在组界上的值因舍入被分到右边一组
    idx = np.where(v == 0, 0, np.clip(np.ceil(v / SD_BIN - 1e-9), 1, m)).astype(int)
    return np.bincount(idx, minlength=m + 1)


# ---------------------------------------------------------------- 画图（内联 SVG）

def esc(s):
    return H.escape(str(s), quote=True)


def num(v):
    """整数显示为整数，否则保留两位小数。"""
    return f'{int(round(v)):,}' if abs(v - round(v)) < 1e-9 else f'{v:,.2f}'


def nice_step(top, n=6):
    raw = top / n
    k = 10 ** math.floor(math.log10(raw))
    return next(s * k for s in (1, 2, 5, 10) if s * k >= raw)


def text(x, y, s, size=12, fill=INK2, anchor='middle', weight=None, extra=''):
    w = f' font-weight="{weight}"' if weight else ''
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{w}{extra}>'
            f'{esc(s)}</text>')


def top_rounded_bar(x, y, w, h, r=4):
    """顶端 4px 圆角、底端方角的柱子。"""
    r = min(r, h, w / 2)
    return (f'M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} H{x + w - r:.1f} '
            f'Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z')


def right_rounded_bar(x, y, w, h, r=4):
    """右端 4px 圆角、左端（基线）方角的横向柱子。"""
    r = min(r, w, h / 2)
    return (f'M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h - r:.1f} '
            f'Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z')


def combo_xmax(combos):
    """统计三两张图共用的横轴上限：比最大占比大的最近一个刻度。"""
    top = float(combos.share.max())
    step = nice_step(top, 5)
    return step * math.ceil(top / step - 1e-9), step


def combo_svg(t, title, xmax, step):
    """统计三的一张横向柱状图：每个组合一根柱（按 t 的行序，即占比从高到低），柱尾标“x.x%（n 篇）”；横轴 0–xmax。"""
    W = 828
    L, R, T, B = 236, 112, 30, 34  # 左侧放组合名，右侧留给柱尾标注
    row, bh = 32, 20
    pw = W - L - R
    Ht = T + row * len(t) + B
    x = lambda v: L + pw * v / xmax  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {Ht}" width="100%" role="img" aria-label="{esc(title)}的研报占比" '
           f'style="max-width:{W}px;font-family:{FONT}">',
           text(16, 16, title, 14, INK, 'start', weight='600')]
    yb = T + row * len(t)
    v = 0.0
    while v <= xmax + 1e-9:
        xx = x(v)
        out.append(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{T}" y2="{yb}" stroke="{AXIS if v == 0 else GRID}" stroke-width="1"/>')
        out.append(text(xx, yb + 16, f'{v * 100:.0f}%', 11, MUTED, extra=' style="font-variant-numeric:tabular-nums"'))
        v += step
    out.append(text(L + pw / 2, yb + 32, '占全部研报的比例', 11, MUTED))
    for i, r in enumerate(t.itertuples()):
        y0 = T + row * i
        cy = y0 + row / 2
        tip = f'同时提到 {r.combo}：{r.n_reports:,} 篇，占 {r.share:.1%}'
        g = [f'<g><title>{esc(tip)}</title>',
             f'<rect x="16" y="{y0 + 1}" width="{W - 32}" height="{row - 2}" fill="transparent"/>',
             text(L - 10, cy + 4, r.combo, 12, INK2, 'end')]
        if r.share > 0:
            g.append(f'<path d="{right_rounded_bar(L, cy - bh / 2, x(r.share) - L, bh)}" fill="{BLUE}"/>')
        g.append(text(x(r.share) + 6, cy + 4, f'{r.share * 100:.1f}%（{r.n_reports:,} 篇）', 11, INK, 'start'))
        g.append('</g>')
        out += g
    out.append('</svg>')
    return '\n'.join(out)


def bar_svg(summary):
    W, Ht = 640, 340
    L, R, T, B = 56, 16, 44, 40
    pw, ph = W - L - R, Ht - T - B
    n = len(summary)
    band, bw = pw / n, 24
    y = lambda v: T + ph * (1 - v)  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {Ht}" width="100%" role="img" aria-label="提到各大类的研报占比" '
           f'style="max-width:{W}px;font-family:{FONT}">']
    for t in range(0, 101, 20):
        yy = y(t / 100)
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{AXIS if t == 0 else GRID}" stroke-width="1"/>')
        out.append(text(L - 8, yy + 4, f'{t}%', 11, MUTED, 'end', extra=' style="font-variant-numeric:tabular-nums"'))
    for i, r in enumerate(summary.itertuples()):
        cx = L + band * (i + 0.5)
        top = y(r.share_mentioned)
        tip = f'{r.category}：提到的研报 {r.n_mentioned:,} 篇，占 {r.share_mentioned:.1%}（共 {r.n_reports:,} 篇）'
        out.append(f'<g><title>{esc(tip)}</title>'
                   f'<rect x="{cx - band / 2 + 4:.1f}" y="{T}" width="{band - 8:.1f}" height="{ph}" fill="transparent"/>'
                   f'<path d="{top_rounded_bar(cx - bw / 2, top, bw, T + ph - top)}" fill="{BLUE}"/>'
                   + text(cx, top - 22, f'{r.share_mentioned * 100:.1f}%', 13, INK, weight='600')
                   + text(cx, top - 7, f'{r.n_mentioned:,} 篇', 11, INK2) + '</g>')
        out.append(text(cx, T + ph + 22, r.category, 13, INK2))
    out.append('</svg>')
    return '\n'.join(out)


def hist_svg(summary, freq):
    """五个小图上下排列（small multiples）：横轴（因素个数 1–10、≥11）和纵轴（占该类提到篇数的比例）刻度都相同，
    横轴刻度只在最下面一行标出；大类名和篇数写在左侧；平均数画一条细竖线并标数值；柱顶只标比例 ≥ LABEL_MIN 的柱。"""
    LABEL_MIN = 0.05
    W = 828
    L, R = 156, 12  # 左侧放大类名、篇数和纵轴刻度
    row_top, ph, row_gap = 22, 92, 18  # 每行：上方留给平均数标注、绘图区高、行间距
    pw = W - L - R
    band = pw / TOP_BIN
    bw = 24
    top = float(freq.share.max())
    step = nice_step(top, 3)
    ymax = step * math.ceil(top / step - 1e-9)
    row_h = row_top + ph + row_gap
    n = len(summary)
    Ht = n * row_h + 40
    xc = lambda k: L + band * (k - 0.5)  # noqa: E731  第 k 组（1 起）的中心；平均数按同一条连续刻度定位
    out = [f'<svg viewBox="0 0 {W} {Ht}" width="100%" role="img" aria-label="各大类的词连到的影响因素个数的分布直方图" '
           f'style="max-width:{W}px;font-family:{FONT}">']
    for i, r in enumerate(summary.itertuples()):
        y0 = i * row_h + row_top  # 绘图区顶端
        y = lambda v: y0 + ph * (1 - v / ymax)  # noqa: E731
        f = freq[freq.category == r.category].reset_index(drop=True)
        out.append(text(16, y0 + ph / 2 - 4, r.category, 14, INK, 'start', weight='600'))
        out.append(text(16, y0 + ph / 2 + 15, f'{r.n_mentioned:,} 篇', 12, INK2, 'start'))
        t = 0.0
        while t <= ymax + 1e-9:
            yy = y(t)
            out.append(f'<line x1="{L}" x2="{W - R}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{AXIS if t == 0 else GRID}" stroke-width="1"/>')
            out.append(text(L - 8, yy + 4, f'{t * 100:.0f}%', 11, MUTED, 'end', extra=' style="font-variant-numeric:tabular-nums"'))
            t += step
        labels = []  # 柱顶数字画在平均数竖线之上，带底色描边，竖线穿过时不压字
        for k, fr in enumerate(f.itertuples(), 1):
            cx = xc(k)
            h = y0 + ph - y(fr.share)
            tip = f'{r.category}：{fr.n_factors} 个因素 {fr.n_reports:,} 篇，占 {fr.share:.1%}（共 {r.n_mentioned:,} 篇）'
            g = [f'<g><title>{esc(tip)}</title>',
                 f'<rect x="{cx - band / 2 + 2:.1f}" y="{y0}" width="{band - 4:.1f}" height="{ph}" fill="transparent"/>']
            if h > 0:
                g.append(f'<path d="{top_rounded_bar(cx - bw / 2, y(fr.share), bw, h)}" fill="{BLUE}"/>')
            g.append('</g>')
            out += g
            if fr.share >= LABEL_MIN:
                labels.append(text(cx, y(fr.share) - 4, f'{fr.share * 100:.1f}%', 10, INK2,
                                   extra=f' stroke="{SURFACE}" stroke-width="3" paint-order="stroke" pointer-events="none"'))
        mx = xc(r.mean)
        out.append(f'<line x1="{mx:.1f}" x2="{mx:.1f}" y1="{y0 - 14:.1f}" y2="{y0 + ph:.1f}" stroke="{ORANGE}" stroke-width="1.5" '
                   f'pointer-events="none"/>')
        out += labels
        out.append(text(mx + 4, y0 - 6, f'平均 {r.mean:.2f}', 11, INK, 'start', weight='600'))
    yb = (n - 1) * row_h + row_top + ph
    for k in range(1, TOP_BIN + 1):
        out.append(text(xc(k), yb + 16, bin_label(k), 11, MUTED, extra=' style="font-variant-numeric:tabular-nums"'))
    out.append(text(L + pw / 2, yb + 34, '每篇研报连到的因素个数', 11, MUTED))
    out.append('</svg>')
    return '\n'.join(out)


def sd_hist_svg(ch, sm):
    """统计四：六个指标的分布直方图上下排列（small multiples），横轴、纵轴刻度都相同，横轴刻度只在最下面一行标出。
    每行最左一根柱是恰好为 0 的公司半年（单独一格，和后面的连续刻度隔开半格），其余 15 根是 (0, 0.05]、…、(0.70, 0.75]；
    纵轴是占该指标公司半年数（n ≥ 2）的比例；平均数在连续刻度上画一条细竖线并标数值；柱顶只标比例 ≥ LABEL_MIN 的柱。"""
    LABEL_MIN = 0.10
    bins = sd_bins()
    nb = len(bins) - 1  # 连续部分的组数
    W = 828
    L, R = 156, 12
    row_top, ph, row_gap = 22, 100, 18
    pw = W - L - R
    band = pw / (nb + 1.5)  # 0 那一格 + 半格间隔 + nb 格
    bw = 24
    c0 = L + 1.5 * band  # 连续刻度的 0
    xv = lambda v: c0 + band * v / SD_BIN  # noqa: E731  连续刻度上的位置
    centers = [L + band / 2] + [c0 + band * (i - 0.5) for i in range(1, nb + 1)]
    freqs = {r.variable: sd_frequency(ch[r.variable].dropna()) for r in sm.itertuples()}
    top = max(float(f.max() / f.sum()) for f in freqs.values())
    step = nice_step(top, 5)
    ymax = step * math.ceil(top / step - 1e-9)
    row_h = row_top + ph + row_gap
    Ht = len(sm) * row_h + 40
    out = [f'<svg viewBox="0 0 {W} {Ht}" width="100%" role="img" aria-label="公司每半年各类逻辑结构有无的标准差的分布直方图" '
           f'style="max-width:{W}px;font-family:{FONT}">']
    for i, r in enumerate(sm.itertuples()):
        y0 = i * row_h + row_top
        y = lambda v: y0 + ph * (1 - v / ymax)  # noqa: E731
        f = freqs[r.variable]
        total = int(f.sum())
        out.append(text(16, y0 + ph / 2 - 4, r.label, 14, INK, 'start', weight='600'))
        out.append(text(16, y0 + ph / 2 + 15, r.variable, 12, INK2, 'start'))
        t = 0.0
        while t <= ymax + 1e-9:
            yy = y(t)
            out.append(f'<line x1="{L}" x2="{W - R}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{AXIS if t == 0 else GRID}" stroke-width="1"/>')
            out.append(text(L - 8, yy + 4, f'{t * 100:.0f}%', 11, MUTED, 'end', extra=' style="font-variant-numeric:tabular-nums"'))
            t += step
        labels = []
        for (lab, _, _), cx, cnt in zip(bins, centers, f):
            share = cnt / total
            name = '恰好为 0' if lab == '0' else f'区间 {lab}'
            tip = f'{r.label} {r.variable}：{name}，{int(cnt):,} 个公司半年，占 {share:.1%}（共 {total:,} 个）'
            g = [f'<g><title>{esc(tip)}</title>',
                 f'<rect x="{cx - band / 2 + 2:.1f}" y="{y0}" width="{band - 4:.1f}" height="{ph}" fill="transparent"/>']
            h = y0 + ph - y(share)
            if h > 0:
                g.append(f'<path d="{top_rounded_bar(cx - bw / 2, y(share), bw, h)}" fill="{BLUE}"/>')
            g.append('</g>')
            out += g
            if share >= LABEL_MIN:
                labels.append(text(cx, y(share) - 4, f'{share * 100:.1f}%', 10, INK2,
                                   extra=f' stroke="{SURFACE}" stroke-width="3" paint-order="stroke" pointer-events="none"'))
        mx = xv(r.mean)
        out.append(f'<line x1="{mx:.1f}" x2="{mx:.1f}" y1="{y0 - 14:.1f}" y2="{y0 + ph:.1f}" stroke="{ORANGE}" stroke-width="1.5" '
                   f'pointer-events="none"/>')
        out += labels
        out.append(text(mx + 4, y0 - 6, f'平均 {r.mean:.3f}', 11, INK, 'start', weight='600'))
    yb = (len(sm) - 1) * row_h + row_top + ph
    out.append(text(centers[0], yb + 16, '0', 11, MUTED, extra=' style="font-variant-numeric:tabular-nums"'))
    for j in range(2, nb + 1, 2):  # 连续刻度每 0.1 标一次
        xx = xv(j * SD_BIN)
        out.append(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{yb}" y2="{yb + 4}" stroke="{AXIS}" stroke-width="1"/>')
        out.append(text(xx, yb + 16, f'{j * SD_BIN:.1f}', 11, MUTED, extra=' style="font-variant-numeric:tabular-nums"'))
    out.append(text(c0 + band * nb / 2, yb + 34, '公司半年内的样本标准差（最左一根柱为恰好等于 0）', 11, MUTED))
    out.append('</svg>')
    return '\n'.join(out)


def sd_table_html(sm):
    head = ['指标', 'n', '平均', '标准差', '最小', 'P25', '中位数', 'P75', '最大', '等于 0 的比例']
    rows = []
    for r in sm.itertuples():
        cells = [f'{r.label} {r.variable}', f'{r.n:,}'] + [f'{v:.3f}' for v in (r.mean, r.sd, r.min, r.p25, r.p50, r.p75, r.max,
                                                                                   r.share_zero)]
        rows.append('<tr>' + ''.join(f'<td>{esc(c)}</td>' for c in cells) + '</tr>')
    return ('<div class="wrap"><table><thead><tr>' + ''.join(f'<th>{esc(h)}</th>' for h in head) + '</tr></thead><tbody>'
            + ''.join(rows) + '</tbody></table></div>')


# ---------------------------------------------------------------- 页面

CSS = f"""
:root {{ color-scheme: light; }}
body {{ margin: 0; background: {SURFACE}; color: {INK}; font-family: {FONT}; line-height: 1.6; }}
main {{ max-width: 860px; margin: 0 auto; padding: 32px 16px 56px; }}
h1 {{ font-size: 22px; font-weight: 600; margin: 0 0 4px; }}
h2 {{ font-size: 17px; font-weight: 600; margin: 40px 0 6px; }}
.meta {{ color: {INK2}; font-size: 13px; margin: 0; }}
p.note {{ color: {INK2}; font-size: 14px; margin: 0 0 16px; }}
figure {{ margin: 0 0 16px; }}
table {{ border-collapse: collapse; font-size: 13px; width: 100%; }}
th, td {{ padding: 6px 8px; border-bottom: 1px solid {GRID}; text-align: right; white-space: nowrap; }}
th {{ color: {INK2}; font-weight: 600; vertical-align: bottom; white-space: normal; }}
th:first-child, td:first-child {{ text-align: left; }}
td {{ font-variant-numeric: tabular-nums; }}
.wrap {{ overflow-x: auto; }}
"""


def table_html(summary):
    head = ['大类', '提到该类的研报', '平均因素数', '中位数', 'Q1', 'Q3', '最大值']
    rows = []
    for r in summary.itertuples():
        cells = [r.category, f'{r.n_mentioned:,}', f'{r.mean:.2f}', num(r.median), num(r.q1), num(r.q3), num(r.max)]
        rows.append('<tr>' + ''.join(f'<td>{esc(c)}</td>' for c in cells) + '</tr>')
    return ('<div class="wrap"><table><thead><tr>' + ''.join(f'<th>{esc(h)}</th>' for h in head) + '</tr></thead><tbody>'
            + ''.join(rows) + '</tbody></table></div>')


def page(summary, freq, combos, ch, sm, sample, version, n_reports, n_nonempty, generated):
    title = '五大类财务词的描述统计'
    ok = ch[ch.n_reports >= 2]
    halves = sorted(ch.half.unique())
    half_text = '、'.join(f'{h}（{"1–6" if h.endswith("H1") else "7–12"} 月）' for h in halves)
    n_drop = int((ch.n_reports < 2).sum())
    xmax, step = combo_xmax(combos)
    combo_figs = [combo_svg(combos[combos.k == k], name, xmax, step) for k, name in ((2, '两类组合'), (3, '三类组合'))]
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>{title}</h1>
<p class="meta">样本 {esc(sample)}（抽取版本 {esc(version)}），研报 {n_reports:,} 篇；生成时间 {esc(generated)}</p>

<h2>统计一：提到各大类的研报占比</h2>
<p class="note">一篇研报“提到”某大类，指抽取出的图里该类的财务词至少连到 1 个影响因素。分母是样本的全部 {n_reports:,} 篇研报，包括图为空的研报；其中图非空（至少 1 条边）的有 {n_nonempty:,} 篇。</p>
<figure>
{bar_svg(summary)}
</figure>

<h2>统计二：各大类的词连到的影响因素个数</h2>
<p class="note">每篇研报、每个大类，数该篇里连到该类财务词的不同影响因素的个数：同一个因素连到同一类的几个词只算 1 个，连到两个大类则各算 1 个；只用第一层的边。直方图和表都只含提到该类的研报：直方图按因素个数分组（1–10 各一组，11 个及以上合并为“≥11”），纵轴是占该类研报的比例，竖线为平均数；表中的分位数为线性插值。</p>
<figure>
{hist_svg(summary, freq)}
</figure>
{table_html(summary)}

<h2>统计三：同时提到几个大类的研报占比</h2>
<p class="note">“提到”的定义同统计一。每个组合数的是同时提到组合里每一类的研报，不排除这些研报还提到其他类；分母是样本的全部 {n_reports:,} 篇研报。</p>
<figure>
{combo_figs[0]}
</figure>
<figure>
{combo_figs[1]}
</figure>

<h2>统计四：公司每半年各类逻辑结构有无的标准差</h2>
<p class="note">每篇研报对每个大类记一个 0/1 值：提到该类（定义同统计一）记 1，否则记 0，图为空的研报五类都记 0。按研报日期分成 {half_text}，对每个公司半年内全部研报的 0/1 序列求样本标准差（ddof = 1），五类分别为 SD_REV、SD_COST、SD_EXP、SD_EARN、SD_VAL，SD_MEAN 是这五个的平均。只算研报数 n ≥ 2 的公司半年：纳入 {len(ok):,} 个公司半年、{ok.stock_code.nunique():,} 家公司，剔除 n = 1 的 {n_drop:,} 个。直方图最左一根柱是恰好等于 0 的公司半年，其余每 0.05 一组（左开右闭），纵轴是占该指标公司半年数的比例，竖线为平均数；表中的分位数为线性插值。</p>
<figure>
{sd_hist_svg(ch, sm)}
</figure>
{sd_table_html(sm)}
</main>
</body>
</html>
"""
