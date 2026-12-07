"""category_divergence_cos_outcomes 的独立核对（不 import 本研究和 category_divergence* 的计算代码，只读输出文件、原始日行情、财务表和预测表；
主流程最后自动调用，也可单独运行）：

  一  因子：RF；另法重算若干交易日的市场收益 RM / MKT（每只股票取该日之前最后一个未停牌行，不用 shift）和 SMB、HML（从原始行情和财务表重新
      分组：分组日、入池、中位数、30% / 70% 分位都重算）；三次分组的入池数和分位点；MKT 与 monthly_returns 的 market_daily.csv 逐日相同；
      六个组合每天都有股票；三个因子两两相关不过高。
  二  收益类变量另法重算：挑若干公司月，逐行循环原始行情算个股日收益，numpy.linalg.lstsq 估计 β，重算 AR_CAPM、AR_FF3、RAWEX、VOL、IVOL
      （下月和同期版本）。
  三  背离度另法重算：挑若干公司月，pyarrow 直接读原始预测文件，逐行判断，纯 Python 取每家券商的新旧预测，算 U、D、SAME、RD（主口径、
      回看 105 天、净利润，以及同期版本）；主样本中 RD_NEXT 有定义 1826 个。同一批公司月另用纯 Python 重算月 t−1、t、t+1 的 ln(1 + AFD) 和两个变化量。
  四  衔接：LN_AFD_NEXT、AFD_NEXT、LN_AFD 与 cos_afd 的 panel.parquet 逐格相同；VOL_CUR 与 100 × RET_SD_CUR 一致（最少天数规则的差别单列）。
  五  样本与变量构造：主样本、对数、RD 公式、缺失原因；预测离散度的变化 = 两期之差，上月 / 下月值与面板里相邻月那一行的当月值逐格相同。
  六  一致性：robust 第 1 行 = reg ④；LN_AFD_NEXT 的 reg ①②③④ 与 cos_afd 的 ①②③⑤ 相同（本研究的 ④ = cos_afd 的 ⑤），robust 各行与
      cos_afd 的同名行相同；D_LN_AFD 的设定④ = cos_afd 的 y_change 行；robust_alt 两个 RAWEX 行相同。
  七  回归手算：numpy 自建虚拟变量矩阵直接最小二乘，算每个被解释变量设定①、③、④和稳健性 B3、y_cur 行的系数、CR1 标准误、R²；
      先反复剔除单例、再在剔除后的样本内标准化。另对每个被解释变量的设定②、③、④，把每个基础控制变量（原始单位，不标准化）的
      系数和 CR1 标准误与 reg_controls.csv 对照。
  八  fe_r2.csv、fe_r2_decomp.csv 与 cos_afd 的同名输出逐格相同。
  九  desc_corr.csv 全部公司月一行另算。

    python -m src.studies.category_divergence_cos_outcomes.selfcheck
"""
import json
import math
import statistics

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import DAILY, EST_DIR, OUTPUT_DIR

OUT = OUTPUT_DIR / 'studies' / 'category_divergence_cos_outcomes' / 'hs300_full_v3'
TOL = 1e-9
BASE = ['LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']
YS = ['LN_AFD_NEXT', 'AR_CAPM_NEXT', 'AR_FF3_NEXT', 'LN_VOL_NEXT', 'LN_IVOL_NEXT', 'RD_NEXT', 'D_LN_AFD']
YCUR = dict(zip(YS, ['LN_AFD', 'AR_CAPM_CUR', 'AR_FF3_CUR', 'LN_VOL_CUR', 'LN_IVOL_CUR', 'RD_CUR', 'D_LN_AFD_CUR']))
RF = 1.015 ** (1 / 242) - 1
POOL = ('60', '00', '30', '68')


def check(name, a, b, res, tol=TOL):
    a, b = (np.nan if v is None else float(v) for v in (a, b))
    ok = (np.isnan(a) and np.isnan(b)) or (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(b)))
    res.append(dict(item=name, mine=a, output=b, ok=bool(ok)))


def add_months(m, k):
    t = int(m[:4]) * 12 + int(m[5:7]) - 1 + k
    return f'{t // 12:04d}-{t % 12 + 1:02d}'


def month_end(m):
    return pd.Period(m, 'M').end_time.normalize()


def nan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


# ---------------------------------------------------------------- 原始行情
def read_daily():
    d = pq.read_table(DAILY, columns=['date', 'code', 'close', 'is_suspended', 'mkcap'],
                      filters=[('date', '>=', '20200101'), ('date', '<=', '20250131')]).to_pandas()
    d = d[d.code.str[:2].isin(POOL)].reset_index(drop=True)
    d['tr'] = (~d.is_suspended.astype(bool)) & (d.close > 0) & (d.mkcap > 0)  # mkcap 缺失时比较为假
    return d


def prev_traded(T, day):
    """每只股票在 day 之前最后一个未停牌行（close、mkcap）。"""
    b = T[T.date < day].sort_values(['code', 'date'], kind='mergesort').drop_duplicates('code', keep='last')
    return b.set_index('code')[['close', 'mkcap']]


def day_returns(T, day):
    t = T[T.date == day].set_index('code')
    p = prev_traded(T, day).reindex(t.index)
    ok = p.close.notna()
    return pd.DataFrame({'ret': t.close[ok] / p.close[ok] - 1, 'w': p.mkcap[ok]})


def groups(d, fin, cal, Y):
    jun = max(c for c in cal if f'{Y}0601' <= c <= f'{Y}0630')
    dec = max(c for c in cal if f'{Y - 1}1201' <= c <= f'{Y - 1}1231')
    a = d[(d.date == jun) & (d.mkcap > 0)].set_index('code').mkcap
    b = d[(d.date == dec) & (d.mkcap > 0)].set_index('code').mkcap
    f = fin[fin.report_date == f'{Y - 1}1231'].set_index('code')
    be = (f.total_assets - f.total_liability)
    codes = [c for c in a.index if c in b.index and c in be.index and be[c] > 0]
    me = a[codes]
    bm = be[codes] / b[codes]
    med = statistics.median(me.tolist())
    p30, p70 = np.percentile(bm.to_numpy(), [30, 70])
    port = {c: ('S' if me[c] <= med else 'B') + ('L' if bm[c] <= p30 else 'H' if bm[c] > p70 else 'M') for c in codes}
    return jun, port, len(codes), med, p30, p70


# ---------------------------------------------------------------- 收益类另算
def stock_days(rows):
    """rows：一只股票按日期排好的 (date, close, tr)。逐行循环：traded 且有上一个 traded 行时记一天收益。"""
    out, last = [], None
    for date, close, tr in rows:
        if tr:
            if last is not None:
                out.append((date, close / last - 1))
            last = close
    return out


def hand_returns(days, fac, t, k):
    m = add_months(t, k)
    lo, hi = add_months(m, -12), add_months(m, -1)
    est = [(r, fac[dt]) for dt, r in days if lo <= f'{dt[:4]}-{dt[4:6]}' <= hi]
    cur = [(r, fac[dt]) for dt, r in days if f'{dt[:4]}-{dt[4:6]}' == m]
    o = {'NEST': len(est), 'NDAY': len(cur)}
    b1 = b3 = None
    if len(est) >= 120:
        y = np.array([r - RF for r, _ in est])
        Fm = np.array([f for _, f in est])
        b1 = np.linalg.lstsq(np.column_stack([np.ones(len(y)), Fm[:, 0]]), y, rcond=None)[0][1]
        b3 = np.linalg.lstsq(np.column_stack([np.ones(len(y)), Fm]), y, rcond=None)[0][1:]
        o.update(BETA_CAPM=b1, B_MKT=b3[0], B_SMB=b3[1], B_HML=b3[2])
    if len(cur) >= 10:
        rr = [r for r, _ in cur]
        ex = [r - RF for r in rr]
        o['RAWEX'] = 100 * sum(ex)
        o['VOL'] = 100 * statistics.stdev(rr)
        Fc = np.array([f for _, f in cur])
        Z = np.column_stack([np.ones(len(ex)), Fc])
        bb = np.linalg.lstsq(Z, np.array(ex), rcond=None)[0]
        e = np.array(ex) - Z @ bb
        o['IVOL'] = 100 * math.sqrt(float(e @ e) / (len(ex) - 4))
        if b1 is not None:
            o['AR_CAPM'] = 100 * sum(x - b1 * f[0] for x, f in zip(ex, Fc))
            o['AR_FF3'] = 100 * sum(x - b3[0] * f[0] - b3[1] * f[1] - b3[2] * f[2] for x, f in zip(ex, Fc))
    return o


# ---------------------------------------------------------------- 背离度另算
def last_by_broker(rows, lo, hi, year, col, flow_start=None):
    best = {}
    for r in rows:
        d = r['RPT_DT']
        if flow_start is not None:
            if not (flow_start <= d <= hi):
                continue
        elif not (lo < d <= hi):
            continue
        k = year - r['RPT_YR_T']
        if k not in (1, 2, 3) or nan(r[f'{col}{k}']) or nan(r['ORG_CL']):
            continue
        key = (d, r['CREAT_TM'], r['SEQ'])
        if r['ORG_CL'] not in best or key >= best[r['ORG_CL']][0]:
            best[r['ORG_CL']] = (key, float(r[f'{col}{k}']))
    return {o: v[1] for o, v in best.items()}


def hand_rd(rows, m1, lookback, col, minn):
    year = int(m1[:4])
    new = last_by_broker(rows, None, month_end(m1), year, col, flow_start=pd.Period(m1, 'M').start_time)
    me0 = month_end(add_months(m1, -1))
    old = last_by_broker(rows, me0 - pd.Timedelta(days=lookback), me0, year, col)
    U = D = S = 0
    for o, v in new.items():
        if o in old:
            U += v > old[o]
            D += v < old[o]
            S += v == old[o]
    rd = 1 - abs(2 * U / (U + D) - 1) if U + D >= minn else np.nan
    return U, D, S, rd


def hand_ln_afd(rows, m):
    """月 m 的 ln(1 + AFD)（主口径）：发布日在 (月末 − 105 天, 月末]、目标年度 = 月 m 所在日历年的 EPS 预测，每家券商取最新一条；
    至少 2 家、|均值| ≥ 0.10 元。"""
    me = month_end(m)
    v = list(last_by_broker(rows, me - pd.Timedelta(days=105), me, int(m[:4]), 'EPS_T').values())
    if len(v) < 2:
        return np.nan
    mean = sum(v) / len(v)
    if abs(mean) < 0.10:
        return np.nan
    return math.log1p(100 * statistics.stdev(v) / abs(mean))


# ---------------------------------------------------------------- 回归
def drop_singletons(s, fe):
    while True:
        bad = np.zeros(len(s), bool)
        for f in fe:
            bad |= (s.groupby(f)[f].transform('size') == 1).to_numpy()
        if not bad.any():
            return s
        s = s[~bad]


def lstsq_reg(d, y, x, ctrl, fe):
    s0 = d[list(dict.fromkeys([y, x] + ctrl + fe + ['stock_code']))].dropna().copy()
    s = drop_singletons(s0, fe).copy()
    s[x] = (s[x] - s[x].mean()) / s[x].std(ddof=1)
    cols = [np.ones(len(s)), s[x].to_numpy(float)] + [s[c].to_numpy(float) for c in ctrl]
    for f in fe:
        cols += [(s[f] == v).to_numpy(float) for v in sorted(s[f].unique())[1:]]
    X = np.column_stack(cols)
    yy = s[y].to_numpy(float)
    b = np.linalg.lstsq(X, yy, rcond=None)[0]
    e = yy - X @ b
    n, k = len(yy), np.linalg.matrix_rank(X)
    A = np.linalg.pinv(X.T @ X)
    g = pd.factorize(s.stock_code)[0]
    G = g.max() + 1
    Sg = np.zeros((G, X.shape[1]))
    np.add.at(Sg, g, X * e[:, None])
    V = A @ Sg.T @ Sg @ A * G / (G - 1) * (n - 1) / (n - k)
    r2 = 1 - (e @ e) / ((yy - yy.mean()) ** 2).sum()
    return float(b[1]), float(np.sqrt(V[1, 1])), n, float(r2)


def lstsq_terms(d, y, x, ctrl, fe):
    """同 lstsq_reg，但返回核心变量和每个控制变量的 (系数, CR1 标准误)：{列名: (coef, se)}，以及观测数。"""
    s0 = d[list(dict.fromkeys([y, x] + ctrl + fe + ['stock_code']))].dropna().copy()
    s = drop_singletons(s0, fe).copy()
    s[x] = (s[x] - s[x].mean()) / s[x].std(ddof=1)
    cols = [np.ones(len(s)), s[x].to_numpy(float)] + [s[c].to_numpy(float) for c in ctrl]
    for f in fe:
        cols += [(s[f] == v).to_numpy(float) for v in sorted(s[f].unique())[1:]]
    X = np.column_stack(cols)
    yy = s[y].to_numpy(float)
    b = np.linalg.lstsq(X, yy, rcond=None)[0]
    e = yy - X @ b
    n, k = len(yy), np.linalg.matrix_rank(X)
    A = np.linalg.pinv(X.T @ X)
    g = pd.factorize(s.stock_code)[0]
    G = g.max() + 1
    Sg = np.zeros((G, X.shape[1]))
    np.add.at(Sg, g, X * e[:, None])
    V = A @ Sg.T @ Sg @ A * G / (G - 1) * (n - 1) / (n - k)
    return {c: (float(b[i]), float(np.sqrt(V[i, i]))) for i, c in enumerate([x] + ctrl, 1)}, n


# ---------------------------------------------------------------- 主体
def main(out=OUT):
    sv = out.name
    COSAFD = OUTPUT_DIR / 'studies' / 'category_divergence_cos_afd' / sv
    MR = OUTPUT_DIR / 'studies' / 'category_divergence_monthly_returns' / sv
    res = []
    P = pd.read_parquet(out / 'panel.parquet')
    P5 = P[P.CD_S_B5.notna()]
    F = pd.read_csv(out / 'factors_daily.csv', dtype={'date': str})
    FP = pd.read_csv(out / 'factor_portfolios.csv', dtype={'form_date': str, 'dec_date': str})
    rng = np.random.default_rng(20261203)

    # 一 因子
    d = read_daily()
    T = d[d.tr]
    cal = sorted(d.date.unique())
    fin = pq.read_table('data/market_data/financial_data.parquet', columns=['code', 'report_date', 'total_assets', 'total_liability']).to_pandas()
    check('一 RF = 1.015^(1/242) − 1（全部天）', float((F.RF - RF).abs().max()), 0.0, res, tol=1e-15)
    ginfo = {}
    for Y in (2022, 2023, 2024):
        jun, port, n, med, p30, p70 = groups(d, fin, cal, Y)
        ginfo[Y] = (jun, port)
        o = FP[FP.year == Y].iloc[0]
        check(f'一 {Y} 年分组日', int(jun), int(o.form_date), res)
        check(f'一 {Y} 年入池股票数', n, o.n_eligible, res)
        check(f'一 {Y} 年规模中位数', med, o.size_median, res)
        check(f'一 {Y} 年账面市值比 30% 分位', p30, o.bm_p30, res)
        check(f'一 {Y} 年账面市值比 70% 分位', p70, o.bm_p70, res)
        for p in ('SL', 'SM', 'SH', 'BL', 'BM', 'BH'):
            check(f'一 {Y} 年组合 {p} 股票数', sum(v == p for v in port.values()), FP[(FP.year == Y) & (FP.portfolio == p)].n_stocks.iloc[0], res)
    picks = sorted(set(rng.choice(F.date.to_numpy(), 6, replace=False).tolist()) | {F.date.iloc[0], '20230703', '20240701', '20250127'})
    for day in picks:
        r = day_returns(T, day)
        rm = float((r.ret * r.w).sum() / r.w.sum())
        o = F[F.date == day].iloc[0]
        check(f'一 {day} 市场收益 RM（另法）', rm, o.RM, res, tol=1e-12)
        check(f'一 {day} MKT = RM − RF', rm - RF, o.MKT, res, tol=1e-12)
        check(f'一 {day} 市场收益股票数', len(r), o.n_market, res)
        Y = max(y for y in ginfo if ginfo[y][0] < day)
        port = ginfo[Y][1]
        pr = {}
        for p in ('SL', 'SM', 'SH', 'BL', 'BM', 'BH'):
            x = r[[port.get(c) == p for c in r.index]]
            pr[p] = float((x.ret * x.w).sum() / x.w.sum())
            check(f'一 {day} 组合 {p} 日收益（另法，{Y} 年分组）', pr[p], o[p], res, tol=1e-12)
        check(f'一 {day} SMB（另法）', (pr['SL'] + pr['SM'] + pr['SH']) / 3 - (pr['BL'] + pr['BM'] + pr['BH']) / 3, o.SMB, res, tol=1e-12)
        check(f'一 {day} HML（另法）', (pr['SH'] + pr['BH']) / 2 - (pr['SL'] + pr['BL']) / 2, o.HML, res, tol=1e-12)
    md = pd.read_csv(MR / 'market_daily.csv', dtype={'date': str}).merge(F, on='date', how='left')
    check(f'一 monthly_returns market_daily.csv 的 {len(md)} 天在因子表里都有（缺失天数）', int(md.MKT.isna().sum()), 0, res)
    check('一 market_daily.csv 的 rm 与本研究 RM 的最大绝对差', float((md.rm - md.RM).abs().max()), 0.0, res, tol=1e-15)
    check('一 market_daily.csv 的 rm − rf 与本研究 MKT 的最大绝对差', float((md.rm - md.rf - md.MKT).abs().max()), 0.0, res, tol=1e-15)
    nmin = int(F[[f'n_{p}' for p in ('SL', 'SM', 'SH', 'BL', 'BM', 'BH')]].min().min())
    check(f'一 六个组合每天有收益的股票数的最小值 {nmin} ≥ 100（1 = 是）', int(nmin >= 100), 1, res)
    check('一 因子表缺失格数（MKT、SMB、HML）', int(F[['MKT', 'SMB', 'HML']].isna().sum().sum()), 0, res)
    check('一 因子表交易日 = 原始行情在 2023-01-01 至 2025-01-31 的交易日', int(F.date.tolist() == [c for c in cal if '20230101' <= c <= '20250131']), 1, res)
    C = np.corrcoef(F[['MKT', 'SMB', 'HML']].to_numpy().T)
    for i, j, nm in ((0, 1, 'MKT-SMB'), (0, 2, 'MKT-HML'), (1, 2, 'SMB-HML')):
        check(f'一 因子相关 {nm} = {C[i, j]:.3f}，|r| < 0.8（1 = 是）', int(abs(C[i, j]) < 0.8), 1, res)
    yr = F[(F.date >= '20240101') & (F.date <= '20241231')]
    check(f'一 2024 年 MKT 年化波动 {yr.MKT.std() * math.sqrt(242) * 100:.1f}% 在 10%–40% 之间（1 = 是）',
          int(0.10 < yr.MKT.std() * math.sqrt(242) < 0.40), 1, res)

    # 二 收益类另算
    pick = set()
    for m, g in P5.groupby('month'):
        pick.update(rng.choice(g.index, 2, replace=False).tolist())
    for cond in (P.NEST_NEXT.between(100, 140), P.NDAY_NEXT < 10, P.NEST_CUR.between(100, 140), P.month == '2024-12'):
        idx = P.index[cond]
        pick.update(rng.choice(idx, min(3, len(idx)), replace=False).tolist())
    pick = sorted(pick)
    fac = {r.date: (r.MKT, r.SMB, r.HML) for r in F.itertuples()}
    codes = sorted(set(P.loc[pick, 'code']))
    dd = d[d.code.isin(codes)].sort_values(['code', 'date'])
    days_by = {c: stock_days(zip(g.date, g.close, g.tr)) for c, g in dd.groupby('code')}
    for i in pick:
        r = P.loc[i]
        for tag, k in (('NEXT', 1), ('CUR', 0)):
            o = hand_returns(days_by.get(r.code, []), fac, r.month, k)
            for key in ('NEST', 'NDAY'):
                check(f'二 {r.code} {r.month} {key}_{tag}（逐日循环）', o[key], r[f'{key}_{tag}'], res)
            for key in ('BETA_CAPM', 'B_MKT', 'B_SMB', 'B_HML', 'RAWEX', 'AR_CAPM', 'AR_FF3', 'VOL', 'IVOL'):
                check(f'二 {r.code} {r.month} {key}_{tag}（逐日循环 + lstsq）', o.get(key, np.nan), r[f'{key}_{tag}'], res)
    check('二 另法重算的公司月数（> 25）', int(len(pick) > 25), 1, res)
    check('二 LN_VOL_NEXT = ln(VOL_NEXT)（最大绝对差）', float(np.nanmax(np.abs(P.LN_VOL_NEXT - np.log(P.VOL_NEXT)))), 0.0, res, tol=1e-15)
    check('二 LN_IVOL_NEXT = ln(IVOL_NEXT)（最大绝对差）', float(np.nanmax(np.abs(P.LN_IVOL_NEXT - np.log(P.IVOL_NEXT)))), 0.0, res, tol=1e-15)

    # 三 背离度另算
    rp = set()
    for m, g in P5.groupby('month'):
        rp.update(rng.choice(g.index, 3, replace=False).tolist())
    for st in ('no_new', 'no_pair', 'all_same', 'ud_lt3'):
        idx = P5.index[P5.MISS_RD_NEXT == st]
        rp.update(rng.choice(idx, min(2, len(idx)), replace=False).tolist())
    rp = sorted(rp)
    rcodes = sorted(set(P.loc[rp, 'code']))
    parts = []
    for ym in [str(p) for p in pd.period_range('2023-07', '2025-01', freq='M')]:
        parts.append(pq.read_table(EST_DIR / ym[:4] / f'{ym}.parquet',
                                   columns=['SEQ', 'CREAT_TM', 'IS_VLD', 'SEC_CD', 'ORG_CL', 'RPT_DT', 'RPT_YR_T', 'EPS_T1', 'EPS_T2', 'EPS_T3',
                                            'PROFIT_T1', 'PROFIT_T2', 'PROFIT_T3'],
                                   filters=[('SEC_CD', 'in', rcodes), ('IS_VLD', '==', 1)]).to_pandas())
    E = pd.concat(parts, ignore_index=True)
    eby = {c: g.to_dict('records') for c, g in E.groupby('SEC_CD')}
    for i in rp:
        r = P.loc[i]
        rows = eby.get(r.code, [])
        for lab, m1, lb, col, suf, tag in (('主口径', add_months(r.month, 1), 180, 'EPS_T', '', 'NEXT'),
                                           ('回看 105 天', add_months(r.month, 1), 105, 'EPS_T', '_L105', 'NEXT'),
                                           ('净利润', add_months(r.month, 1), 180, 'PROFIT_T', '_NP', 'NEXT'),
                                           ('同期', r.month, 180, 'EPS_T', '', 'CUR')):
            U, D, S, rd = hand_rd(rows, m1, lb, col, 3)
            check(f'三 {r.code} {r.month} {lab} U（另法）', U, r[f'U_{tag}{suf}'], res)
            check(f'三 {r.code} {r.month} {lab} D（另法）', D, r[f'D_{tag}{suf}'], res)
            check(f'三 {r.code} {r.month} {lab} 不变家数（另法）', S, r[f'SAME_{tag}{suf}'], res)
            check(f'三 {r.code} {r.month} {lab} 背离度（另法）', rd, r[f'RD_{tag}{suf}'], res)
        U, D, _, _ = hand_rd(rows, add_months(r.month, 1), 180, 'EPS_T', 3)
        for minn, suf in ((2, '_M2'), (5, '_M5')):
            check(f'三 {r.code} {r.month} 门槛 {minn} 背离度（另法）', 1 - abs(2 * U / (U + D) - 1) if U + D >= minn else np.nan,
                  r[f'RD_NEXT{suf}'], res)
        la = {k: hand_ln_afd(rows, add_months(r.month, k)) for k in (-1, 0, 1)}
        check(f'三 {r.code} {r.month} 月 t−1 的 ln(1 + AFD)（另法）', la[-1], r.LN_AFD_PREV, res)
        check(f'三 {r.code} {r.month} 月 t 的 ln(1 + AFD)（另法）', la[0], r.LN_AFD, res)
        check(f'三 {r.code} {r.month} 月 t+1 的 ln(1 + AFD)（另法）', la[1], r.LN_AFD_NEXT, res)
        check(f'三 {r.code} {r.month} 预测离散度的变化 D_LN_AFD（另法）', la[1] - la[0], r.D_LN_AFD, res, tol=1e-8)
        check(f'三 {r.code} {r.month} 同期版本的变化 D_LN_AFD_CUR（另法）', la[0] - la[-1], r.D_LN_AFD_CUR, res, tol=1e-8)
    check('三 另法重算的公司月数（> 35）', int(len(rp) > 35), 1, res)
    check('三 主样本中 RD_NEXT 有定义的个数（用户试算 1826）', int(P5.RD_NEXT.notna().sum()), 1826, res)
    check('三 主样本 RD_NEXT 均值与用户试算 0.497 之差 < 0.0005（1 = 是）', int(abs(P5.RD_NEXT.mean() - 0.497) < 0.0005), 1, res)
    n = P.U_NEXT + P.D_NEXT
    rd = np.where(n >= 3, 1 - np.abs(2 * P.U_NEXT / n.where(n > 0) - 1), np.nan)
    check('三 RD_NEXT 由 U、D 按公式另算的最大绝对差', float(np.nanmax(np.abs(rd - P.RD_NEXT))), 0.0, res, tol=1e-15)
    check('三 RD_NEXT 有定义 ≠ U + D ≥ 3 的行数', int((P.RD_NEXT.notna() != (n >= 3)).sum()), 0, res)
    check('三 NPAIR ≠ U + D + 不变 的行数', int((P.NPAIR_NEXT != P.U_NEXT + P.D_NEXT + P.SAME_NEXT).sum()), 0, res)

    # 四 衔接
    A = pd.read_parquet(COSAFD / 'panel.parquet')
    j = P.merge(A[['stock_code', 'month', 'LN_AFD_NEXT', 'AFD_NEXT', 'LN_AFD']], on=['stock_code', 'month'], how='outer', suffixes=('', '_o'),
                indicator=True)
    check('四 与 cos_afd 面板对不上的行数', int((j._merge != 'both').sum()), 0, res)
    for c in ('LN_AFD_NEXT', 'AFD_NEXT', 'LN_AFD'):
        a, b = j[c].to_numpy(float), j[f'{c}_o'].to_numpy(float)
        check(f'四 {c} 与 cos_afd 面板不逐格相同的格数（共 {len(j)} 行）', int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum()), 0, res)
    both = P.VOL_CUR.notna() & P.RET_SD_CUR.notna()
    check(f'四 VOL_CUR 与 100 × RET_SD_CUR 的最大相对差（{int(both.sum())} 行两者都有定义）',
          float(((P.VOL_CUR - 100 * P.RET_SD_CUR).abs() / P.VOL_CUR)[both].max()), 0.0, res, tol=1e-14)
    check('四 VOL_CUR 有定义而 RET_SD_CUR 缺失的行数', int((P.VOL_CUR.notna() & P.RET_SD_CUR.isna()).sum()), 0, res)
    only = P.RET_SD_CUR.notna() & P.VOL_CUR.isna()
    check(f'四 RET_SD_CUR 有定义而 VOL_CUR 缺失的 {int(only.sum())} 行中，月 t 有效日不在 5–9 的行数', int((~P.NDAY_CUR[only].between(5, 9)).sum()), 0, res)
    check('四 RET_SD_CUR 缺失的行中月 t 有效日 ≥ 5 的行数', int((P.RET_SD_CUR.isna() & (P.NDAY_CUR >= 5)).sum()), 0, res)

    # 五 样本与变量构造
    check('五 主样本公司月数', len(P5), 2522, res)
    check('五 主样本公司数', P5.stock_code.nunique(), 297, res)
    est_ok, day_ok = P.NEST_NEXT >= 120, P.NDAY_NEXT >= 10
    check('五 AR_CAPM_NEXT 有定义 ≠ (NEST ≥ 120 且 NDAY ≥ 10) 的行数', int((P.AR_CAPM_NEXT.notna() != (est_ok & day_ok)).sum()), 0, res)
    check('五 AR_FF3_NEXT 有定义 ≠ AR_CAPM_NEXT 有定义 的行数', int((P.AR_FF3_NEXT.notna() != P.AR_CAPM_NEXT.notna()).sum()), 0, res)
    check('五 IVOL_NEXT 有定义 ≠ NDAY ≥ 10 的行数', int((P.IVOL_NEXT.notna() != day_ok).sum()), 0, res)
    st = np.where(est_ok & day_ok, 'defined', np.where(day_ok, 'est_days_lt120', np.where(est_ok, 'days_lt10', 'both')))
    check('五 MISS_AR_NEXT 另判不同的行数', int((st != P.MISS_AR_NEXT.to_numpy()).sum()), 0, res)
    st = np.where(n >= 3, 'defined', np.where(P.NNEW_NEXT == 0, 'no_new', np.where(P.NPAIR_NEXT == 0, 'no_pair', np.where(n == 0, 'all_same', 'ud_lt3'))))
    check('五 MISS_RD_NEXT 另判不同的行数', int((st != P.MISS_RD_NEXT.to_numpy()).sum()), 0, res)

    check('五 D_LN_AFD 与 LN_AFD_NEXT − LN_AFD 的最大绝对差', float(np.nanmax(np.abs(P.D_LN_AFD - (P.LN_AFD_NEXT - P.LN_AFD)))), 0.0, res, tol=1e-15)
    check('五 D_LN_AFD 有定义 ≠ 月 t+1 和月 t 的预测离散度都有定义 的行数',
          int((P.D_LN_AFD.notna() != (P.LN_AFD_NEXT.notna() & P.LN_AFD.notna())).sum()), 0, res)
    check('五 D_LN_AFD_CUR 与 LN_AFD − LN_AFD_PREV 的最大绝对差', float(np.nanmax(np.abs(P.D_LN_AFD_CUR - (P.LN_AFD - P.LN_AFD_PREV)))), 0.0, res, tol=1e-15)
    check('五 D_LN_AFD_CUR 有定义 ≠ 月 t 和月 t−1 的预测离散度都有定义 的行数',
          int((P.D_LN_AFD_CUR.notna() != (P.LN_AFD.notna() & P.LN_AFD_PREV.notna())).sum()), 0, res)
    check('五 LN_AFD_PREV 与 ln(1 + AFD_PREV) 的最大绝对差', float(np.nanmax(np.abs(P.LN_AFD_PREV - np.log1p(P.AFD_PREV)))), 0.0, res, tol=1e-15)
    for col, k, lab in (('LN_AFD_PREV', 1, '上一个月'), ('LN_AFD_NEXT', -1, '下一个月')):
        L = P[['stock_code', 'month', 'LN_AFD']].rename(columns={'LN_AFD': 'adj'})
        L['month'] = L.month.map(lambda m: add_months(m, k))
        jj = P[['stock_code', 'month', col]].merge(L, on=['stock_code', 'month'], how='inner')
        a, b = jj[col].to_numpy(float), jj.adj.to_numpy(float)
        check(f'五 {col} 与面板里同一公司{lab}那一行的 LN_AFD 不逐格相同的格数（{len(jj)} 行可比）',
              int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum()), 0, res)
        check(f'五 {col} 可与相邻月对照的行数 > 2000（1 = 是）', int(len(jj) > 2000), 1, res)
    check('五 主样本中 D_LN_AFD 有定义的个数 = LN_AFD_NEXT、LN_AFD 都有定义的个数',
          int(P5.D_LN_AFD.notna().sum()), int((P5.LN_AFD_NEXT.notna() & P5.LN_AFD.notna()).sum()), res)

    # 六 一致性
    reg = pd.read_csv(out / 'reg.csv', encoding='utf-8-sig')
    rob = pd.read_csv(out / 'robust.csv', encoding='utf-8-sig')
    alt = pd.read_csv(out / 'robust_alt.csv', encoding='utf-8-sig')
    check('六 reg.csv 行数（28）', len(reg), 28, res)
    check('六 robust.csv 行数（42）', len(rob), 42, res)
    check('六 robust.csv 不是公司+月份固定效应的行数', int((rob.fe != '公司+月份').sum()), 0, res)
    for y in YS:
        r4 = reg[(reg.outcome == y) & (reg.spec == 4)].iloc[0]
        r1 = rob[(rob.outcome == y) & (rob.no == 1)].iloc[0]
        for k in ('coef', 't', 'n'):
            check(f'六 {y} robust 第 1 行 {k} = reg 设定④', r1[k], r4[k], res)
        check(f'六 {y} robust y_cur 行的被解释变量是 {YCUR[y]}（1 = 是）', int(rob[(rob.outcome == y) & (rob.case == 'y_cur')].y.iloc[0] == YCUR[y]), 1, res)
    oreg = pd.read_csv(COSAFD / 'reg.csv', encoding='utf-8-sig')
    orob = pd.read_csv(COSAFD / 'robust.csv', encoding='utf-8-sig')
    for no, ono in ((1, 1), (2, 2), (3, 3), (4, 5)):  # 本研究的设定④ = cos_afd 的设定⑤
        a, b = reg[(reg.outcome == 'LN_AFD_NEXT') & (reg.spec == no)].iloc[0], oreg[oreg.spec == ono].iloc[0]
        for k in ('coef', 'se', 'n', 'r2'):
            check(f'六 LN_AFD_NEXT 设定{no} {k} = cos_afd reg.csv 设定{ono}', a[k], b[k], res)
    for case in ('B3', 'noQ1', 'drop_dec', 'no_ctrl', 'y_cur'):
        a, b = rob[(rob.outcome == 'LN_AFD_NEXT') & (rob.case == case)].iloc[0], orob[orob.case == case].iloc[0]
        for k in ('coef', 'se', 'n'):
            check(f'六 LN_AFD_NEXT 稳健性 {case} {k} = cos_afd robust.csv', a[k], b[k], res)
    a, b = reg[(reg.outcome == 'D_LN_AFD') & (reg.spec == 4)].iloc[0], orob[orob.case == 'y_change'].iloc[0]
    for k in ('coef', 'se', 'n'):
        check(f'六 D_LN_AFD 设定4 {k} = cos_afd robust.csv 的 y_change 行', a[k], b[k], res)
    a = alt[alt.y == 'RAWEX_NEXT']
    check('六 robust_alt 两个 RAWEX_NEXT 行系数相同', a.coef.iloc[0], a.coef.iloc[1], res)
    b = alt[alt.y == 'LN_AFD_NEXT_V2'].iloc[0]
    o = orob[orob.case == 'y_v2'].iloc[0]
    check('六 robust_alt LN_AFD_NEXT_V2 系数 = cos_afd robust y_v2', b.coef, o.coef, res)

    # 七 回归手算
    fe5 = ['stock_code', 'month']
    for y in YS:
        for no, ctrl, fe in ((1, [], ['month']), (3, BASE, ['month', 'sw']), (4, BASE, fe5)):
            bb, se, nn, r2 = lstsq_reg(P5, y, 'CD_S_B5', ctrl, fe)
            a = reg[(reg.outcome == y) & (reg.spec == no)].iloc[0]
            check(f'七 {y} 设定{no}：numpy 最小二乘系数', bb, a.coef, res, tol=1e-8)
            check(f'七 {y} 设定{no}：CR1 标准误', se, a.se, res, tol=1e-7)
            check(f'七 {y} 设定{no}：R²', r2, a.r2, res, tol=1e-8)
            check(f'七 {y} 设定{no}：观测数（剔除单例后）', nn, a.n, res)
        for case, d_, yy, x in (('B3', P, y, 'CD_S'), ('y_cur', P5, YCUR[y], 'CD_S_B5')):
            bb, se, nn, _ = lstsq_reg(d_, yy, x, BASE, fe5)
            a = rob[(rob.outcome == y) & (rob.case == case)].iloc[0]
            check(f'七 {y} 稳健性 {case}：numpy 最小二乘系数', bb, a.coef, res, tol=1e-8)
            check(f'七 {y} 稳健性 {case}：观测数', nn, a.n, res)
    rc = pd.read_csv(out / 'reg_controls.csv', encoding='utf-8-sig')
    check('七 reg_controls.csv 行数（7 × 设定②③④ × 5 = 105）', len(rc), 105, res)
    for y in YS:
        for no, fe in ((2, ['month']), (3, ['month', 'sw']), (4, fe5)):
            tm, nn = lstsq_terms(P5, y, 'CD_S_B5', BASE, fe)
            g = rc[(rc.outcome == y) & (rc.spec == no)].set_index('term')
            check(f'七 {y} 设定{no}：reg_controls.csv 的项 = CD_S_B5 + 基础控制变量（1 = 是）', int(list(g.index) == ['CD_S_B5'] + BASE), 1, res)
            check(f'七 {y} 设定{no}：reg_controls.csv 的 fe = reg.csv 的 fe（1 = 是）',
                  int((g.fe == reg[(reg.outcome == y) & (reg.spec == no)].fe.iloc[0]).all()), 1, res)
            for c in BASE:
                check(f'七 {y} 设定{no}：控制变量 {c} 系数（numpy 最小二乘）', tm[c][0], g.coef[c], res, tol=1e-8)
                check(f'七 {y} 设定{no}：控制变量 {c} CR1 标准误', tm[c][1], g.se[c], res, tol=1e-7)
                check(f'七 {y} 设定{no}：控制变量 {c} 观测数', nn, g.n[c], res)

    # 八 fe_r2 与 cos_afd 逐格相同
    for f in ('fe_r2.csv', 'fe_r2_decomp.csv'):
        a = pd.read_csv(out / f, encoding='utf-8-sig')
        b = pd.read_csv(COSAFD / f, encoding='utf-8-sig')
        check(f'八 {f} 形状和列名与 cos_afd 相同（1 = 是）', int(a.shape == b.shape and list(a.columns) == list(b.columns)), 1, res)
        if a.shape == b.shape:
            check(f'八 {f} 与 cos_afd 不同的格数', int((~((a == b) | (a.isna() & b.isna()))).to_numpy().sum()), 0, res)

    # 九 相关另算
    Cr = pd.read_csv(out / 'desc_corr.csv', encoding='utf-8-sig')
    for a_, b_ in [('CD_S_B5', y) for y in YS] + [('AR_CAPM_NEXT', 'AR_FF3_NEXT'), ('LN_VOL_NEXT', 'LN_IVOL_NEXT'), ('LN_AFD_NEXT', 'RD_NEXT')]:
        dd2 = P5[[a_, b_]].dropna()
        o = Cr[(Cr.var1 == a_) & (Cr.var2 == b_) & (Cr.group == '全部')].iloc[0]
        check(f'九 {a_} 与 {b_} Pearson（np.corrcoef）', np.corrcoef(dd2[a_], dd2[b_])[0, 1], o.pearson, res)
        check(f'九 {a_} 与 {b_} 秩相关（秩的 np.corrcoef）', np.corrcoef(dd2[a_].rank(), dd2[b_].rank())[0, 1], o.spearman, res)
        check(f'九 {a_} 与 {b_} 观测数', len(dd2), o.n, res)

    df = pd.DataFrame(res)
    bad = df[~df.ok]
    print(f'自检 {len(df)} 项，不一致 {len(bad)} 项')
    if len(bad):
        print(bad.to_string())
    df.to_csv(out / 'selfcheck.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    p = out / 'manifest.json'
    m = json.loads(p.read_text(encoding='utf-8'))
    m['selfcheck'] = dict(n_checks=len(df), n_mismatch=len(bad), mismatches=bad.to_dict('records'), file='selfcheck.csv',
                          n_company_months_returns=len(pick), n_company_months_rd=len(rp), factor_days_recomputed=picks)
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')
    return df


if __name__ == '__main__':
    from src.studies.category_divergence_cos_outcomes import docs
    main()
    docs.write_readme(OUT)
