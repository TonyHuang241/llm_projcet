"""第二步 momentum：读 cache/peers.csv、日行情、因子文件，按 config 的 frequency（month 或 week）算 PR 信号、五分组、组合收益（只在
内存里）、时间序列 α，写 alpha_table_<频率>.csv（论文格式的展示表，每个 K 下每类 × 等权 / 市值加权各一张），
以及多空组合对六因子回归的 ff6_table_<频率>.csv（每个 K 一张）。
月、周共用同一条流程，只在期末日期列表（period_sequence）和因子取法（data.load_factor_files）两处按频率分支。读数据到算出信号这一段
（prepare）、分组（form_groups）、组合（portfolios）、回归（regress、records）和写文件（save）也给双重排序（double_sort.py）用。

期        month 为自然月，week 为周六至周五（W-FRI）；持有期 = 期末落在 [hold_start, hold_end] 内、且交易日历里有交易日的期，排序期为
          前一个有交易日的期；期末取价日 = 期末当天或之前最后一个交易日。
期收益    排序期 f 期末取价日有行情的股票：f 期末取价日当天或之前最后一个未停牌交易日的后复权收盘价到持有期 h 期末取价日当天或之前最后
          一个未停牌交易日的收盘价，ret = close_end ÷ close_form − 1（h 整期停牌或已退市时为 0）；mkcap_form 为 f 期末取价日的总市值。
信号      排序期 t：PR = K 家同伴过去 w 期（t − w + 1 … t，w = signal_periods：月度 1、周度 4）累计收益的等权均值，累计收益为各期
          收益连乘、要求 w 期都有收益；有累计收益的同伴至少 ceil(K/2) 家。w = 1 时就是同伴 t 期收益。
五分组    每个排序期按（PR 四舍五入到 round_digits 位，6 位代码）从小到大排序，第 k 名（从 0 数起，共 N 个）归入第 floor(5k/N) + 1 组。
组合      持有一期：EW = 组内简单平均，VW = 按 mkcap_form 加权；H-L = G5 − G1。
α         每个 类别 × K × 加权 × 组 × 模型，持有期的时间序列 OLS：G1…G5 为 R_p,m − RF_m = α + β'F_m + ε_m，H-L 为
          R_5,m − R_1,m = α + β'F_m + ε_m（左边不减 RF）；F = MKT − RF 和该模型其余因子，RF 取该模型文件的 RF。模型 MEAN 不含因子
          （α 即均值，RF 取 CAPM 文件的 RF）。明细表同时报普通 OLS t 和 NW t（滞后 nw_lag 阶）及各自的 p（自由度 n − k − 1）；展示表
          用哪种 t 由 t_stat 按频率指定，星号按同一种 t 的 p。
六因子    每个 类别 × K × 加权 的 H-L 序列（不减 RF）对 ff6_factors 指定的六个因子（FF5 文件的 MKT − RF、SMB、HML、RMW、CMA 和 Carhart
          文件的 UMD）做 OLS，t 和星号同上（自由度 n − 7），另报调整 R²、观测数。"""
import csv
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import data, stats
from .data import MKT_X, ymd

HL = 'H-L'
WEIGHTINGS = ('EW', 'VW')
MEAN = 'MEAN'
# 频率 -> 期的名称、计数量词、形容词
UNIT = {'month': ('月', '个月', '月度'), 'week': ('周', '周', '周度')}
T_COLS = {'nw': ('alpha_nw_t', 'alpha_p_nw'), 'ols': ('alpha_t', 'alpha_p')}


def period_sequence(cfg, cal):
    """有交易日的期序列 [信号窗口起点前一期, …, 第一个排序期, 持有期 …]（pd.Period，第一个持有期之前共 signal_periods + 1 期）
    及各期期末取价日（YYYYMMDD）；另返回 cfg.hold_periods 中因没有交易日而跳过的期。"""
    first = cfg.hold_periods[0]
    w = cfg.signal_periods
    ends, skipped = {}, []
    for p in pd.period_range(first - (w + 10), cfg.hold_periods[-1], freq=cfg.pfreq):
        i = int(np.searchsorted(cal, ymd(p.end_time), 'right')) - 1
        if i >= 0 and cal[i] >= ymd(p.start_time):
            ends[p] = cal[i]
        elif p >= first:
            skipped.append(p)
    ps = list(ends)
    i0 = next((i for i, p in enumerate(ps) if p >= first), None)
    if i0 is None or i0 < w + 1:
        raise SystemExit(f'日行情不够覆盖第一个持有期 {first} 之前的 {w + 1} 期')
    seq = ps[i0 - w - 1:]
    return seq, [ends[p] for p in seq], skipped


# ---------------------------------------------------------------- 期收益和信号
def stock_returns(d, labels, ends, codes):
    """相邻两期（排序期 f = labels[j]，持有期 h = labels[j + 1]）各一组：f 期末取价日 ends[j] 有行情的股票（限 codes）一行，
    code、period（= f）、hold（= h）、ret、mkcap_form。"""
    on = d[d.date.isin(set(ends))]
    t = d[d.traded & d.code.isin(codes)]
    by = {c: (g.date.to_numpy(), g.close.to_numpy(float), g.mkcap.to_numpy(float)) for c, g in t.groupby('code', sort=False)}
    rows = []
    for f, h, e0, e1 in zip(labels[:-1], labels[1:], ends[:-1], ends[1:]):
        for code in sorted(set(on.code[on.date == e0]) & codes):
            if code not in by:
                continue
            dt, cl, mk = by[code]
            i0 = int(np.searchsorted(dt, e0, 'right')) - 1
            i1 = int(np.searchsorted(dt, e1, 'right')) - 1
            if i0 >= 0:
                rows.append((code, f, h, cl[i1] / cl[i0] - 1 if i1 > i0 else 0.0, mk[i0]))
    return pd.DataFrame(rows, columns=['code', 'period', 'hold', 'ret', 'mkcap_form'])


def window_returns(sr, labels, forms, w):
    """{排序期 f: 各股票 f 及之前共 w 期收益的连乘（Series，index = 代码）}。sr 为 stock_returns 的结果，收益记在持有期 hold 上；
    w 期都要有收益，否则为缺失；w = 1 时直接用 f 期收益，不做 (1 + r) − 1 的换算。"""
    rlast = sr.pivot(index='code', columns='hold', values='ret')  # 列 = 收益所在期
    pos = {p: i for i, p in enumerate(labels)}
    return {f: rlast[f] if w == 1 else (1 + rlast[labels[pos[f] - w + 1:pos[f] + 1]]).prod(axis=1, skipna=False) - 1 for f in forms}


def peer_mean(pairs, win, forms, min_n, name):
    """pairs（code、peer 两列）每个排序期 m：各 code 的 peer 的窗口累计收益 win[m] 的等权均值，有累计收益的 peer 至少 min_n 家，
    否则该 code 该期没有值。返回 code、period、name 三列。"""
    rows = []
    for m in forms:
        pr = pairs.assign(r=pairs.peer.map(win[m])).groupby('code').r.agg(['mean', 'count'])
        pr = pr[pr['count'] >= min_n]
        rows.append(pd.DataFrame({'code': pr.index, 'period': m, name: pr['mean'].to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def signals(pe, win, forms):
    """{(类, K): 排序期 × 公司的 PR 表（code、period、PR）}：K 家同伴窗口累计收益的等权均值，至少 ceil(K/2) 家同伴有累计收益。"""
    return {(c, k): peer_mean(g, win, forms, math.ceil(k / 2), 'PR') for (c, k), g in pe.groupby(['cls', 'K'], sort=False)}


# ---------------------------------------------------------------- 分组和组合收益
def form_groups(cfg, s, scope, col='PR', by='period', out='group'):
    """分组样本 s（code、period、PR、hold、ret、mkcap_form 等）在 by 的每个取值内（默认每个排序期）按 col 五分组，加 out 列（1..ng）。"""
    ng = cfg.n_groups
    parts = []
    for m, g in s.groupby(by, sort=True):
        g = g.reset_index(drop=True)
        val = g[col].round(cfg.round_digits).to_numpy(float)
        if np.isnan(val).any():
            raise SystemExit(f'{scope} {m}：{col} 有缺失值')
        n = len(g)
        order = pd.DataFrame({'v': val, 'code': g.code.to_numpy()}).sort_values(['v', 'code'], kind='stable').index.to_numpy()
        rank = np.empty(n, dtype=int)
        rank[order] = np.arange(n)
        grp = rank * ng // n + 1
        cnt = np.bincount(grp, minlength=ng + 1)[1:]
        if cnt.sum() != n or not (cnt > 0).all():
            raise SystemExit(f'{scope} {m}：分组计数不对 {cnt.tolist()}')
        parts.append(g.assign(**{out: grp}))
    return pd.concat(parts, ignore_index=True)


def wide(a, col, ng, combine):
    """a 的 col 列（index 含 group 一层，其余为行）展开成 G1…G5 列，再加 H-L 列 = combine(G5, G1)。"""
    u = a[col].unstack('group')
    t = pd.DataFrame({f'G{i}': u[i] for i in range(1, ng + 1)})
    t[HL] = combine(u[ng], u[1])
    return t


def portfolios(mem, ng):
    """一组 类别 × K 的成分表 -> (组合持有期收益 {加权: 排序期 × 组}, 股票数 排序期 × 组（H-L 为两组之和）)。"""
    a = mem.assign(wr=mem.ret * mem.mkcap_form).groupby(['period', 'group']).agg(
        EW=('ret', 'mean'), wr=('wr', 'sum'), w=('mkcap_form', 'sum'), n=('ret', 'size'))
    a['VW'] = a.wr / a.w
    return {w: wide(a, w, ng, lambda hi, lo: hi - lo) for w in WEIGHTINGS}, wide(a, 'n', ng, lambda hi, lo: hi + lo)


# ---------------------------------------------------------------- 回归
def regress(cfg, r, hl, fm):
    """一条持有期的组合收益 r 对 MEAN 和每个模型回归，返回 {模型: 明细字段}。"""
    out = {}
    for m in [MEAN] + list(cfg.models):
        f = fm['CAPM' if m == MEAN else m]
        cols = [] if m == MEAN else [MKT_X] + cfg.models[m][1]
        y = r - (0.0 if hl else f.RF.to_numpy())
        o = stats.ols_nw(y, f[cols].to_numpy(), cfg.nw_lag)
        t_ols, t_nw = o['coef'] / o['se'], o['coef'] / o['nw_se']
        rec = dict(alpha_pct=o['coef'][0] * 100, alpha_se=o['se'][0] * 100, alpha_t=t_ols[0], alpha_nw_t=t_nw[0],
                   alpha_p=stats.t_pvalue(t_ols[0], o['n'] - o['k'] - 1),
                   alpha_p_nw=stats.t_pvalue(t_nw[0], o['n'] - o['k'] - 1), r2=o['r2'])
        for j, c in enumerate(cols, 1):
            rec.update({f'beta_{c}': o['coef'][j], f'beta_{c}_nw_t': t_nw[j]})
        out[m] = rec
    return out


def records(cfg, p, r, hl, n, **keys):
    """一条组合收益 r 的回归结果展开成明细行：keys（类别、K、加权、组等）、模型、频率等、平均股票数 n 和 regress 的字段。"""
    return [dict(**keys, model=m, frequency=cfg.frequency, signal_periods=cfg.signal_periods, n_periods=len(p.holds),
                 first_hold=p.holds[0], last_hold=p.holds[-1], mean_n_stocks=n, **rec) for m, rec in regress(cfg, r, hl, p.fm).items()]


def stars(p):
    return '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else ''


def xl_text(s):
    """写成 Excel 文本公式 ="…"：否则 Excel 打开 csv 时会把 (0.36) 当成会计格式的负数 −0.36，并把 0.160 显示成 0.16。"""
    return f'="{s}"'


def t_name(cfg):
    """展示表注里 t 的说法。"""
    return f' Newey-West t（滞后 {cfg.nw_lag} 阶）' if cfg.t_stat == 'nw' else '普通 OLS t'


def factor_name(cfg):
    """展示表注里因子数据的说法。"""
    return '月度因子' if cfg.frequency == 'month' else '周度因子（日度因子在持有周内连乘）'


def alpha_table(det, cfg, holds):
    """论文格式的展示表：ks 里每个 K 下每个 类别 × 加权 一张表，按 K（ks 的顺序）、类别、EW 在前上下排列，编号连续，表与表之间空一行
    （ks = [5, 10] 时表 1–10 为 K = 5，表 11–20 为 K = 10）。每张表：标题行、表头（组合、MEAN、各模型），G1 … G5、H-L 各占两行，
    上行为 α（%／期，3 位小数，按所选 t 的 p 加显著性星号），下行为括号里的所选 t（2 位小数；t_stat 为 nw 时用 NW t，ols 时用普通 t）；
    数值单元格写成 Excel 文本公式（xl_text）。表后一行表注。返回行的列表（每行一个字符串列表）。"""
    unit, count, adj = UNIT[cfg.frequency]
    tcol, pcol = T_COLS[cfg.t_stat]
    tname = t_name(cfg)
    fname = factor_name(cfg)
    w = cfg.signal_periods
    sname = (f'每{unit}末按同伴当{unit}收益的等权均值排序，持有下一{unit}。' if w == 1 else
             f'每{unit}末按同伴过去 {w} {count}累计收益的等权均值排序，持有下一{unit}。')
    models = [MEAN] + list(cfg.models)
    names = {g: g for g in cfg.groups} | {cfg.groups[0]: f'{cfg.groups[0]}（低）', cfg.groups[-1]: f'{cfg.groups[-1]}（高）', HL: HL}
    wname = {'EW': '等权', 'VW': '市值加权'}
    rows, n = [], 0
    for k in cfg.ks:
        d = det[det.K == k].set_index(['cls', 'weighting', 'group', 'model'])
        for c in cfg.cls:
            for w in WEIGHTINGS:
                n += 1
                rows.append([f'表 {n}  {cfg.cls_cat[c]}类（{c}）同伴动量五分组的{adj}超额收益与 α：{wname[w]}，K = {k}'])
                rows.append(['组合'] + models)
                for g in cfg.groups + [HL]:
                    r = [d.loc[(c, w, g, m)] for m in models]
                    rows.append([names[g]] + [xl_text(f'{x.alpha_pct:.3f}{stars(x[pcol])}') for x in r])
                    rows.append([''] + [xl_text(f'({x[tcol]:.2f})') for x in r])
                rows.append([f'注：持有{unit} {holds[0]} 至 {holds[-1]}（{len(holds)} {count}），单位为 %／{unit}。{sname}'
                             f'G1 … G5 为组合收益减 RF 的结果，{HL} 为 G5 − G1。MEAN 为{unit}均值，其余列为对各模型{fname}回归的截距 α。'
                             f'括号内为{tname}；***、**、* 分别表示在 1%、5%、10% 水平上显著。'])
                rows.append([])
    return rows


# ---------------------------------------------------------------- 多空组合的六因子回归
def ff6_factors(cfg, fm):
    """六因子表（持有期 × 因子，列按 ff6_factors 的书写顺序）：各列取自 ff6_factors 指定的模型文件，各文件的持有期标签要完全相同。"""
    parts = [fm[m][fs] for m, fs in cfg.ff6.items()]
    if any(not x.index.equals(parts[0].index) for x in parts):
        raise SystemExit(f'ff6_factors：{list(cfg.ff6)} 的因子表日期对不上')
    return pd.concat(parts, axis=1)


def ff6_regress(cfg, y, F):
    """H-L 序列 y 对六因子 F 的 OLS（左边不减 RF）：coef（α 在前，α 为 %／期）、所选 t（t_stat）、按该 t 的 p（自由度 n − k − 1）、调整 R²、n。"""
    o = stats.ols_nw(y, F.to_numpy(), cfg.nw_lag)
    n, k = o['n'], o['k']
    t = o['coef'] / (o['nw_se'] if cfg.t_stat == 'nw' else o['se'])
    return dict(coef=o['coef'] * np.r_[100, np.ones(k)], t=t, p=[stats.t_pvalue(x, n - k - 1) for x in t],
                adj_r2=1 - (1 - o['r2']) * (n - 1) / (n - k - 1), n=n)


def ff6_table(cfg, res, cols, holds):
    """多空组合六因子回归的展示表：每个 K 一张（ks 的顺序），列为五个类别，Panel A 等权、Panel B 市值加权；每个 Panel 内 α 和各因子
    系数各两行（系数加星号、括号 t），再加调整 R²、观测数。res = {(类, K, 加权): ff6_regress 的结果}，cols 为因子名。返回行的列表。"""
    unit, count, adj = UNIT[cfg.frequency]
    hl = f'{cfg.groups[-1]} − {cfg.groups[0]}'
    nf = '零一二三四五六七八九十'[len(cols)]
    show = {MKT_X: 'MKT − RF'}
    w = cfg.signal_periods
    window = f'当{unit}收益' if w == 1 else f'过去 {w} {count}累计收益'
    src = ' 与 '.join(f'{m} 文件的 {"、".join(show.get(f, f) for f in fs)}' for m, fs in cfg.ff6.items())
    freq = '月收益率' if cfg.frequency == 'month' else '日收益率，每个因子在持有周的交易日上逐日连乘，MKT − RF 为连乘后的 MKT 减连乘后的 RF'
    rows = []
    for i, k in enumerate(cfg.ks, 1):
        rows.append([f'表 {i}  逻辑链同伴动量多空组合（{hl}）对{nf}因子的回归：{adj}，K = {k}'])
        rows.append(['变量'] + [f'{cfg.cls_cat[c]}（{c}）' for c in cfg.cls])
        for panel, wt, wname in (('A', 'EW', '等权'), ('B', 'VW', '市值加权')):
            rows.append([f'Panel {panel}：{wname}'])
            r = [res[c, k, wt] for c in cfg.cls]
            for j, name in enumerate(['α'] + [show.get(f, f) for f in cols]):
                rows.append([name] + [xl_text(f'{x["coef"][j]:.3f}{stars(x["p"][j])}') for x in r])
                rows.append([''] + [xl_text(f'({x["t"][j]:.2f})') for x in r])
            rows.append(['调整 R²'] + [xl_text(f'{x["adj_r2"]:.2f}') for x in r])
            rows.append(['观测数'] + [xl_text(f'{x["n"]}') for x in r])
        rows.append([f'注：被解释变量为逻辑链同伴动量多空组合的{unit}收益（{hl}，不减 RF）：每{unit}末按 {k} 家逻辑链同伴{window}的等权均值'
                     f'将公司分为五组，持有下一{unit}，G{cfg.n_groups} 为最高组、G1 为最低组；持有{unit} {holds[0]} 至 {holds[-1]}'
                     f'（{len(holds)} {count}）。{nf}个因子取自 cn_market_factors（经典算法）中 {src}，{freq}。'
                     f'α 为截距，单位为 %／{unit}；因子系数无单位。括号内为{t_name(cfg)}；***、**、* 分别表示按该 t 在 1%、5%、10% 水平上显著'
                     f'（自由度 n − {len(cols) + 1}）。'])
        rows.append([])
    return rows


def ff6_run(cfg, p, hls):
    """hls = {(类, K, 加权): H-L 持有期收益}：做六因子回归、写 ff6_table_<频率>.csv。返回 (文件路径, 表的行, 回归结果)。"""
    F = ff6_factors(cfg, p.fm)
    if list(F.index) != p.holds:
        raise SystemExit('六因子表的日期与持有期对不上')
    res = {key: ff6_regress(cfg, y, F) for key, y in hls.items()}
    tab = ff6_table(cfg, res, list(F.columns), p.holds)
    f = cfg.out / f'ff6_table_{cfg.frequency}.csv'
    write_rows(f, tab)
    return f, tab, res


# ---------------------------------------------------------------- 主流程
def prepare(cfg, extra=()):
    """momentum 和 double 共用的准备：读 peers.csv、日行情 → 期序列 → 因子 → 期收益（同伴表里的公司和同伴，再加 extra 里的代码）
    → 窗口累计收益 → PR 信号。返回 SimpleNamespace：pe、skipped、forms（排序期）、holds（持有期）、fm、sr、win、sig，以及日行情 d、
    交易日历 cal（fm 用来算更长的月收益）。"""
    if not cfg.peers_csv.exists():
        raise SystemExit(f'缺少 {cfg.peers_csv}。请先运行 --step peers')
    if 'CAPM' not in cfg.models:
        raise SystemExit('factor_models 里要有 CAPM（MEAN 的 RF 取 CAPM 文件）')
    pe = pd.read_csv(cfg.peers_csv, encoding='utf-8-sig', dtype={'code': str, 'peer': str})
    d, cal = data.load_market(cfg)
    seq, ends, skipped = period_sequence(cfg, cal)
    labels = [str(p) for p in seq]
    nw = cfg.signal_periods
    forms = labels[nw:-1]
    fm = data.load_factor_files(cfg, seq[nw + 1:], cal)
    sr = stock_returns(d, labels, ends, set(pe.code) | set(pe.peer) | set(extra))
    win = window_returns(sr, labels, forms, nw)
    return SimpleNamespace(pe=pe, skipped=skipped, forms=forms, holds=labels[nw + 1:], fm=fm, sr=sr, win=win, sig=signals(pe, win, forms),
                           d=d, cal=cal)


def write_rows(f, rows):
    """展示表（行的列表）写成 utf-8-sig 的 csv。"""
    with open(f, 'w', encoding='utf-8-sig', newline='') as fh:
        csv.writer(fh).writerows(rows)


def save(cfg, name, tab):
    """展示表 tab（行的列表）写 <name>_table_<频率>.csv，返回文件路径。回归明细只在内存里用来生成展示表，不写文件。"""
    f = cfg.out / f'{name}_table_{cfg.frequency}.csv'
    write_rows(f, tab)
    return f


def run(cfg):
    p = prepare(cfg)
    rows, hls = [], {}
    for c in cfg.cls:
        for k in cfg.ks:
            mem = form_groups(cfg, p.sig[c, k].merge(p.sr, on=['code', 'period'], how='inner', validate='1:1'), c)
            pr, pn = portfolios(mem, cfg.n_groups)
            if list(pn.index) != p.forms or pn.isna().any().any():
                raise SystemExit(f'{c} K={k}：有排序期没有分组')
            for w in WEIGHTINGS:
                hls[c, k, w] = pr[w][HL].to_numpy()
                for g in cfg.groups + [HL]:
                    rows += records(cfg, p, pr[w][g].to_numpy(), g == HL, pn[g].mean(), cls=c, K=k, weighting=w, group=g)

    det = pd.DataFrame(rows)
    tab = alpha_table(det, cfg, p.holds)
    f_tab = save(cfg, 'alpha', tab)
    f_ff6, tab6, _ = ff6_run(cfg, p, hls)
    unit, count, _ = UNIT[cfg.frequency]
    print(f'  持有{unit} {p.holds[0]} … {p.holds[-1]}（{len(p.holds)} {count}）；跳过没有交易日的{unit}：'
          f'{[str(x) for x in p.skipped] or "无"}；{f_tab.name} {len(tab)} 行，'
          f'{f_ff6.name} {len(tab6)} 行')
