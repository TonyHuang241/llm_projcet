"""第四步 fm：逻辑链同伴动量的 Fama–MacBeth 回归，只做月度（不论 config 的 frequency 和 --frequency），写 fm_table_month.csv。
期序列、期收益、PR、五分组都用 momentum 的函数，口径与月度单排序完全相同。

样本      每个 类别 × K：月度单排序的股票月（PR 与持有月收益都有，即 form_groups 的分组样本），再去掉任一控制变量缺失的行，四个设定
          用同一样本。不另加价格、市值筛选；金融类公司没有营业成本，GP 缺失，自然不在样本内。
被解释    排序月 t 的下一月（持有月 t + 1）个股收益（小数，即 momentum.stock_returns 的 ret）。
解释变量  PR（K 家同伴 t 月收益的等权均值）；PR Rank = 分组样本上 PR 的五分组组号 1 … 5（与组合排序的 group 相同，不在缩减后的样本上
          重新分组）。控制变量都在 t 月末取价日（period_sequence 的期末取价日）计量：Size = ln(mkcap_form)；BM = 账面权益 ÷ mkcap_form，
          账面权益 = 总资产 − 总负债，≤ 0 时缺失；RVSL = t 月收益；MOM = t − 11 … t − 1 月收益连乘 − 1（11 个月都要有收益）；
          AG = 总资产 ÷ 上年同期（报告期早一年）总资产 − 1，上年同期缺失或 ≤ 0 时缺失；GP = (营业收入 TTM − 营业成本 TTM) ÷ 总资产，
          总资产 ≤ 0 时缺失。财务数据按公告日对齐：只用公告日 ≤ t 月末取价日的报告，取其中报告期最新的一期，上年同期报告也在这些报告里找。
          月收益（RVSL、MOM）用 period_sequence 把回看期数加到 12 个月、再用 stock_returns 算，规则同期收益。
缩尾      PR 和各控制变量每月在最终回归样本内按 fama_macbeth.winsor 的分位数（numpy.quantile 默认线性插值）截尾；PR Rank 和被解释变量不缩尾。
回归      每月截面 OLS（含截距，不报告）；系数为 T 个月截面系数的时间序列均值，t 按 t_stat.month：ols 为 均值 ÷（标准差 ÷ √T），nw 为
          对系数序列的 Newey-West t（滞后 nw_lag 阶）；p 的自由度 T − 1。观测数 = 全部股票月数；调整 R² = 各月 1 − (1 − R²)(n − 1)/(n − k − 1) 的均值。"""
import copy

import numpy as np
import pandas as pd

from . import FM_CONTROLS, Config, data, stats
from .momentum import form_groups, period_sequence, prepare, stars, stock_returns, t_name, window_returns, write_rows, xl_text

RANK = 'PR Rank'
MOM_W = 11  # MOM 用 t − 11 … t − 1 共 11 个月


def specs(xs):
    """四个设定（与参考表相同）：(1) PR；(2) PR + 控制变量；(3) PR Rank；(4) PR Rank + 控制变量。"""
    return [['PR'], ['PR'] + xs, [RANK], [RANK] + xs]


def month_returns(cfg, p):
    """RVSL、MOM 用的月收益：period_sequence 的回看期数改为 MOM_W + 1（从第一个排序月往前 12 个月的月末起，日行情不够时它会报错），
    再用 stock_returns 算样本公司的月收益。返回 (sr, labels, ends)；月份要连续，且末段要与 prepare 的排序月、持有月一致。"""
    c = copy.copy(cfg)
    c.signal_periods = MOM_W + 1
    seq, ends, _ = period_sequence(c, p.cal)
    labels = [str(x) for x in seq]
    if any(b != a + 1 for a, b in zip(seq, seq[1:])) or labels[MOM_W + 1:] != p.forms + p.holds[-1:]:
        raise SystemExit(f'月收益的月份序列不连续或与排序月对不上：{labels}')
    return stock_returns(p.d, labels, ends, set(p.pe.code)), labels, ends


def fin_point(fin, e):
    """公告日 ≤ e 的报告中各公司报告期最新的一期：code、BE（总资产 − 总负债）、AG、GP（定义见模块说明）。"""
    a = fin[fin.date <= e]
    last = a.sort_values(['code', 'report_date']).drop_duplicates('code', keep='last').reset_index(drop=True)
    lag = (last.report_date.str[:4].astype(int) - 1).astype(str) + last.report_date.str[4:]
    ta0 = pd.Series(a.set_index(['code', 'report_date']).total_assets.reindex(pd.MultiIndex.from_arrays([last.code, lag])).to_numpy())
    ta = last.total_assets
    return pd.DataFrame({'code': last.code, 'BE': ta - last.total_liability, 'AG': (ta / ta0 - 1).where(ta0 > 0),
                         'GP': ((last.operating_revenue_ttm - last.operating_cost_ttm) / ta).where(ta > 0)})


def controls(cfg, p, fin):
    """排序月 × 公司（p.sr 里排序月末有行情的公司）的全部控制变量：code、period 和 FM_CONTROLS 各列，缺失为 NaN。"""
    sr, labels, ends = month_returns(cfg, p)
    prev = {t: labels[labels.index(t) - 1] for t in p.forms}
    rvsl = window_returns(sr, labels, p.forms, 1)
    mom = window_returns(sr, labels, list(prev.values()), MOM_W)  # 截至 t − 1 月的 11 个月
    date = dict(zip(labels, ends))
    parts = []
    for t in p.forms:
        x = p.sr.loc[p.sr.period == t, ['code', 'period', 'mkcap_form']].merge(fin_point(fin, date[t]), on='code', how='left',
                                                                              validate='1:1')
        parts.append(x.assign(Size=np.log(x.mkcap_form), BM=(x.BE / x.mkcap_form).where(x.BE > 0),
                              RVSL=x.code.map(rvsl[t]), MOM=x.code.map(mom[prev[t]])))
    return pd.concat(parts, ignore_index=True)[['code', 'period', *FM_CONTROLS]]


def winsorize(s, cols, q):
    """s 的 cols 列在每个排序月内截到 q = (下, 上) 两个分位数之间（numpy.quantile，默认线性插值）。"""
    s = s.copy()
    for col in cols:
        g = s.groupby('period')[col]
        s[col] = s[col].clip(g.transform(lambda x: np.quantile(x, q[0])), g.transform(lambda x: np.quantile(x, q[1])))
    return s


def sample(cfg, p, ctl, c, k):
    """类别 c、K = k 的回归样本：分组样本（含 group = PR Rank）并上控制变量，去掉控制变量缺失的行，再按月缩尾 PR 和控制变量。"""
    base = form_groups(cfg, p.sig[c, k].merge(p.sr, on=['code', 'period'], how='inner', validate='1:1'), c)
    s = base.merge(ctl, on=['code', 'period'], how='left', validate='1:1').dropna(subset=cfg.fm_controls)
    return winsorize(s.rename(columns={'group': RANK}), ['PR'] + cfg.fm_controls, cfg.fm_winsor)


def fama_macbeth(cfg, s, xs, forms):
    """每个排序月截面 OLS ret = a + b'x + e（x 为 xs 各列），再对系数做时间序列检验。返回 coef、t、p（{变量: 值}）、n、adj_r2、T。"""
    b, ar2 = [], []
    for _, g in s.groupby('period', sort=True):
        o = stats.ols_nw(g.ret, g[xs], 0)
        b.append(o['coef'][1:])
        ar2.append(1 - (1 - o['r2']) * (o['n'] - 1) / (o['n'] - o['k'] - 1))
    if sorted(s.period.unique()) != list(forms):
        raise SystemExit(f'回归样本的月份 {sorted(s.period.unique())} 与排序月对不上')
    b = np.array(b)
    T = len(b)
    o = [stats.ols_nw(b[:, j], np.empty((T, 0)), cfg.nw_lag) for j in range(len(xs))]
    t = [x['coef'][0] / x['nw_se' if cfg.t_stat == 'nw' else 'se'][0] for x in o]
    return dict(coef=dict(zip(xs, b.mean(axis=0))), t=dict(zip(xs, t)), p={x: stats.t_pvalue(v, T - 1) for x, v in zip(xs, t)},
                n=len(s), adj_r2=float(np.mean(ar2)), T=T)


DEFS = {
    'Size': 'Size 为 t 月末取价日总市值的自然对数',
    'BM': 'BM 为账面权益（总资产 − 总负债）除以 t 月末取价日总市值，账面权益 ≤ 0 时缺失',
    'RVSL': 'RVSL 为个股 t 月收益',
    'MOM': 'MOM 为个股 t − 11 至 t − 1 月的累计收益（跳过 t 月，11 个月都要有收益）',
    'AG': 'AG 为总资产相对上年同期报告（报告期早一年）总资产的增长率，上年同期缺失或总资产 ≤ 0 时缺失',
    'GP': 'GP 为（营业收入 TTM − 营业成本 TTM）÷ 总资产',
}


def num(v, nd):
    """v 保留 nd 位小数；舍入后为 0 的负数写成 0（不出现 -0.000）。"""
    return f'{round(v, nd) + 0.0:.{nd}f}'


def fm_table(cfg, res, forms, holds):
    """论文格式的展示表（一张）：列 (1)–(4) 为 K = ks[0] 的四个设定，(5)–(8) 为 K = ks[1] 的四个设定；每个类别一个 Panel，行为 PR、
    PR Rank 和各控制变量（系数 4 位小数加星号，下一行括号 t 2 位小数，不在该设定的留空），再加观测数、调整 R²；表后一行表注。
    res = {(类, K, 设定序号): fama_macbeth 的结果}。数值单元格都写成 Excel 文本公式。返回行的列表。"""
    xs = cfg.fm_controls
    cols = [(k, j) for k in cfg.ks for j in range(4)]
    T = len(forms)
    lo, hi = (f'{q * 100:g}%' for q in cfg.fm_winsor)
    rows = [['表 1  逻辑链同伴动量的 Fama–MacBeth 回归：月度'],
            [''] + [f'K = {k}' if j == 0 else '' for k, j in cols],
            ['变量'] + [xl_text(f'({i})') for i in range(1, len(cols) + 1)]]
    for i, c in enumerate(cfg.cls):
        rows.append([f'Panel {chr(65 + i)}：{cfg.cls_cat[c]}（{c}）'])
        r = [res[c, k, j] for k, j in cols]
        for v in ['PR', RANK] + xs:
            rows.append([v] + [xl_text(f'{num(x["coef"][v], 4)}{stars(x["p"][v])}') if v in x['coef'] else '' for x in r])
            rows.append([''] + [xl_text(f'({num(x["t"][v], 2)})') if v in x['coef'] else '' for x in r])
        rows.append(['观测数'] + [xl_text(f'{x["n"]:,}') for x in r])
        rows.append(['调整 R²'] + [xl_text(num(x['adj_r2'], 3)) for x in r])
    tdesc = (f'{t_name(cfg)}（基于 {T} 个月度截面系数的时间序列，均值 ÷（标准差 ÷ √T））' if cfg.t_stat == 'ols' else
             f'基于 {T} 个月度截面系数时间序列的{t_name(cfg)}')
    w = cfg.signal_periods
    win = ' t 月收益' if w == 1 else f' t − {w - 1} 至 t 月的累计收益'
    rows.append([f'注：排序月 {forms[0]} 至 {forms[-1]}，持有月 {holds[0]} 至 {holds[-1]}（T = {T} 个截面）。被解释变量为持有月 t + 1 的个股收益'
                 f'（后复权收盘价计算，小数）。每个排序月 t 做截面 OLS（含截距，不报告），表中系数为 {T} 个月截面系数的时间序列均值。'
                 f'样本为月度单排序中有 PR 和持有月收益的股票月，再去掉任一控制变量缺失的观测，同一类别、同一 K 的四列样本相同；'
                 f'金融类公司没有营业成本，GP 缺失，因而不在样本内。PR 为 K 家逻辑链同伴{win}的等权均值（小数）；PR Rank 为每月按 PR '
                 f'五分组的组号（1 为最低、5 为最高，与组合排序的分组相同，在去掉控制变量缺失之前的分组样本上确定）；'
                 + '；'.join(DEFS[x] for x in xs) +
                 f'。财务数据按公告日对齐：只用公告日不晚于 t 月末取价日的报告，取其中报告期最新的一期（上年同期报告也须在此之前公告）。'
                 f'PR 与各控制变量每月在回归样本内按 {lo}、{hi} 分位数缩尾，PR Rank 和被解释变量不缩尾。观测数为全部股票月数，调整 R² 为'
                 f'各月截面调整 R² 的均值。括号内为{tdesc}；***、**、* 分别表示在'
                 f' 1%、5%、10% 水平上显著（自由度 T − 1）。'])
    rows.append([])
    return rows


def run(cfg):
    cfg = Config(cfg.path, 'month')  # 不论 config 的 frequency，fm 只做月度
    p = prepare(cfg)
    ctl = controls(cfg, p, data.load_financial(cfg))
    res, ns = {}, []
    for c in cfg.cls:
        for k in cfg.ks:
            s = sample(cfg, p, ctl, c, k)
            ns.append(len(s))
            for j, xs in enumerate(specs(cfg.fm_controls)):
                res[c, k, j] = fama_macbeth(cfg, s, xs, p.forms)
    tab = fm_table(cfg, res, p.forms, p.holds)
    f = cfg.out / 'fm_table_month.csv'
    write_rows(f, tab)
    print(f'  排序月 {p.forms[0]} … {p.forms[-1]}（{len(p.forms)} 个月）；回归样本每个 类别 × K {min(ns)} … {max(ns)} 个股票月；'
          f'{f.name} {len(tab)} 行')
