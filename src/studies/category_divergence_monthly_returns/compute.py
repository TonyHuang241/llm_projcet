"""category_divergence_monthly_returns 的计算：行情、个股月收益、市场收益、五分组、组合月收益和日收益、均值检验和 CAPM
（口径见本目录 __init__.py 开头）。

行情读法直接用 src/accuracy/controls.py 的 load_daily、daily_returns（与 framework_divergence 的 load_market 相同）；Newey-West
的均值 t 值和滞后阶数规则直接用 framework_divergence.compute 的 nw_t、nw_lag；t 分布的 p 值用 src.ols.t_pvalue。"""
import math

import numpy as np
import pandas as pd

from src.ols import t_pvalue
from src.studies.framework_divergence import compute as fd

N_GROUPS = 5
GROUPS = [f'G{i}' for i in range(1, N_GROUPS + 1)]
HL = 'H-L'
WEIGHTINGS = ('EW', 'VW')
ROUND = 12  # 指标先四舍五入到 12 位小数再排序（同 framework_divergence），数学上相等的值不因浮点末位不同而分出先后
DAILY_START = fd.DAILY_START  # 日行情从 2023-01-01 读起（取排序月末之前最后一个未停牌价格时往前找）
ANNUAL_DAYS = fd.ANNUAL_DAYS  # 242：日度无风险利率按每年 242 个交易日折算
RF_ANNUAL = 0.015  # 一年期定期存款基准利率（项目数据里没有无风险利率序列）
RF_MONTH = (1 + RF_ANNUAL) ** (1 / 12) - 1
RF_DAY = (1 + RF_ANNUAL) ** (1 / ANNUAL_DAYS) - 1
NW_LAG_MONTH = 1  # 月度序列的 Newey-West 滞后阶数


# ---------------------------------------------------------------- 日期

def month_end(m):
    """'YYYY-MM' -> 该月最后一天 YYYYMMDD（自然日）。"""
    return pd.Period(m, 'M').end_time.strftime('%Y%m%d')


def next_month(m):
    return str(pd.Period(m, 'M') + 1)


def month_of(dates):
    """YYYYMMDD -> 'YYYY-MM'。"""
    d = pd.Series(dates).astype(str)
    return (d.str[:4] + '-' + d.str[4:6]).to_numpy()


# ---------------------------------------------------------------- 行情

def load_market(last_hold_month):
    """日行情 controls.load_daily(DAILY_START, …)：沪深 A 股（代码 0、3、6 开头），每个上市交易日一行（停牌日也有一行，
    is_suspended 为真），traded = 未停牌、收盘价 > 0、总市值非缺失且 > 0。多读到最后一个持有月之后 20 天，确认行情覆盖整个
    最后一个持有月，再截到该月月末。返回 (全部行 d, 交易日历 cal, 个股日收益 rets)。
    rets 的做法同 framework_divergence 的 load_market：controls.daily_returns（未停牌日相对同一股票上一个未停牌日的 close），
    mk_lag = 上一个未停牌日的总市值；每只股票第一行没有收益，已去掉。close 是后复权收盘价，直接用。"""
    from src.accuracy.controls import daily_returns, load_daily
    end = month_end(last_hold_month)
    d = load_daily(DAILY_START, (pd.Timestamp(end) + pd.Timedelta(days=20)).strftime('%Y%m%d'))
    if d.date.max() <= end:
        raise SystemExit(f'日行情只到 {d.date.max()}，不够覆盖最后一个持有月 {last_hold_month}')
    d = d[d.date <= end].reset_index(drop=True)
    cal = np.array(sorted(d.date.unique()))
    t = daily_returns(d)
    same = t.code.eq(t.code.shift())
    t['mk_lag'] = np.where(same, t.mkcap.shift(), np.nan)
    rets = t.loc[t.ret.notna(), ['code', 'date', 'ret', 'mk_lag']].reset_index(drop=True)
    return d, cal, rets


def last_trading_days(cal, months):
    """每个月：日历上月末当天或之前最后一个交易日。"""
    return {m: fd.trading_day_on_or_before(cal, month_end(m)) for m in months}


def stock_month_returns(d, cal, months):
    """每个排序月 f（months，须是连续的自然月）× 在 f 月末上市的沪深 A 股（f 月日历上最后一个交易日有一行）一行，持有月 h = f + 1：
    price_date_form / close_form / mkcap_form  f 月末当天或之前最后一个未停牌交易日及其后复权收盘价、总市值（has_price = 有这一天）
    n_traded_hold     h 月内的未停牌交易日数
    price_date_end / close_end   h 月末当天或之前最后一个未停牌交易日及其收盘价（h 月内没有未停牌日时就是 f 月的取价日）
    ret               close_end ÷ close_form − 1（h 月整月停牌或已退市时为 0）
    listed_end        h 月日历上最后一个交易日仍有一行（没有 = h 月内退市，delisted_in_hold）
    start_stale       f 月末取价日早于 f 月最后一个交易日（月末在停牌）
    end_stale         h 月内有未停牌日，但最后一个早于 h 月最后一个交易日（月末在停牌或月内退市）
    full_month_suspended   h 月末仍上市、h 月内没有未停牌日
    另返回各月的新上市数（h 月最后一个交易日有一行、f 月最后一个交易日没有：月初没有价格，不计入市场收益）。"""
    hold = [next_month(m) for m in months]
    if hold[:-1] != list(months[1:]):
        raise SystemExit(f'排序月不是连续的自然月：{months}')
    allm = list(months) + [hold[-1]]
    ends = [month_end(m) for m in allm]
    ltd = last_trading_days(cal, allm)
    on = d[d.date.isin(set(ltd.values()))]
    present = {m: set(on.code[on.date == ltd[m]]) for m in allm}
    t = d[d.traded]
    by = {c: (g.date.to_numpy(), g.close.to_numpy(float), g.mkcap.to_numpy(float)) for c, g in t.groupby('code', sort=False)}
    empty = (np.array([], dtype=object), np.array([]), np.array([]))
    rows = []
    for k, (f, h) in enumerate(zip(months, hold)):
        for code in sorted(present[f]):
            dt, cl, mk = by.get(code, empty)
            i0 = int(np.searchsorted(dt, ends[k], 'right')) - 1
            i1 = int(np.searchsorted(dt, ends[k + 1], 'right')) - 1
            rec = dict(code=code, month=f, hold_month=h, has_price=i0 >= 0, listed_end=code in present[h])
            if i0 >= 0:
                n = i1 - i0
                rec.update(price_date_form=dt[i0], close_form=cl[i0], mkcap_form=mk[i0], n_traded_hold=n,
                           price_date_end=dt[i1], close_end=cl[i1], ret=cl[i1] / cl[i0] - 1 if n > 0 else 0.0,
                           start_stale=dt[i0] < ltd[f], end_stale=n > 0 and dt[i1] < ltd[h],
                           full_month_suspended=n == 0 and rec['listed_end'])
            rows.append(rec)
    cols = ['code', 'month', 'hold_month', 'has_price', 'price_date_form', 'close_form', 'mkcap_form', 'n_traded_hold',
            'price_date_end', 'close_end', 'ret', 'listed_end', 'start_stale', 'end_stale', 'full_month_suspended']
    sr = pd.DataFrame(rows).reindex(columns=cols)
    sr['n_traded_hold'] = sr.n_traded_hold.astype('Int64')
    for c in ('start_stale', 'end_stale', 'full_month_suspended'):
        sr[c] = sr[c].astype('boolean')
    sr['delisted_in_hold'] = ~sr.listed_end
    new = {h: len(present[h] - present[f]) for f, h in zip(months, hold)}
    return sr, ltd, new


def market_monthly(sr, sample_codes):
    """持有月的市场收益：f 月末上市且有价格的全部沪深 A 股，以 mkcap_form 为权重的 ret 加权平均（rm）；同样方法只用样本公司
    （sample_codes）的 rm_sample；另有各月的股票数和特殊情况计数。"""
    rows = []
    for f, g in sr.groupby('month', sort=True):
        x = g[g.has_price]
        s = x[x.code.isin(sample_codes)]
        rows.append(dict(month=f, hold_month=g.hold_month.iloc[0], rm=vw(x.ret, x.mkcap_form), n=len(x),
                         rm_sample=vw(s.ret, s.mkcap_form), n_sample=len(s), rm_ew=float(x.ret.mean()),
                         n_listed_no_price=int((~g.has_price).sum()), n_start_stale=int(x.start_stale.sum()),
                         n_end_stale=int(x.end_stale.sum()), n_full_month_suspended=int(x.full_month_suspended.sum()),
                         n_delisted_in_hold=int(x.delisted_in_hold.sum())))
    return pd.DataFrame(rows)


def vw(r, w):
    r, w = np.asarray(r, float), np.asarray(w, float)
    return float((r * w).sum() / w.sum())


# ---------------------------------------------------------------- 分组

def assign_groups(g, var):
    """一个月的样本 g（code、var）：按（var 四舍五入到 12 位，6 位代码）从小到大排序，第 k 名（从 0 数起，共 N 个）归入第
    floor(5k/N) + 1 组。返回 (四舍五入后的值, 名次 1..N, 组号 1..5)，顺序同 g。"""
    val = g[var].round(ROUND).to_numpy(float)
    if np.isnan(val).any():
        raise SystemExit(f'{var} 在分组样本里有缺失值')
    n = len(g)
    order = pd.DataFrame({'v': val, 'code': g.code.to_numpy()}).sort_values(['v', 'code'], kind='stable').index.to_numpy()
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    return val, rank + 1, rank * N_GROUPS // n + 1


def form_groups(sample, variables, sr, scope):
    """一个口径的分组样本 sample（code、stock_code、month、各指标）每月按每个指标分五组，并上持有月收益和排序月末市值。
    返回成分表（每个 指标 × 月 × 公司 一行）、各组计数核对、并列情况。"""
    x = sample.merge(sr[['code', 'month', 'hold_month', 'has_price', 'ret', 'mkcap_form']], on=['code', 'month'], how='left',
                     validate='1:1')
    bad = x[~x.has_price.fillna(False).astype(bool)]
    if len(bad):
        raise SystemExit(f'{scope}：{len(bad)} 个公司月在排序月末没有上市或没有价格，例如 {bad[["code", "month"]].head().to_dict("records")}')
    parts, counts, ties = [], [], []
    for m, g in x.groupby('month', sort=True):
        g = g.reset_index(drop=True)
        n = len(g)
        for v in variables:
            val, rank, grp = assign_groups(g, v)
            parts.append(pd.DataFrame(dict(scope=scope, variable=v, month=m, hold_month=g.hold_month.to_numpy(), code=g.code.to_numpy(),
                                           stock_code=g.stock_code.to_numpy(), value=g[v].to_numpy(float), value_r12=val, rank=rank,
                                           n=n, group=grp, ret=g.ret.to_numpy(float), mkcap_form=g.mkcap_form.to_numpy(float))))
            cnt = np.bincount(grp, minlength=N_GROUPS + 1)[1:]
            counts.append(dict(scope=scope, variable=v, month=m, n=n, **{gn: int(c) for gn, c in zip(GROUPS, cnt)},
                               sum_ok=bool(cnt.sum() == n), all_nonempty=bool((cnt > 0).all()),
                               max_minus_min=int(cnt.max() - cnt.min())))
            ties.append(tie_stats(scope, v, m, val, grp))
    return pd.concat(parts, ignore_index=True), counts, ties


def tie_stats(scope, v, m, val, grp):
    """并列情况：不同取值个数、与别家取值相同的公司数（及这样的取值个数）、被组界拆开（同一取值落在不止一组）的取值个数和公司数。"""
    t = pd.DataFrame({'v': val, 'g': grp})
    c = t.groupby('v').agg(k=('g', 'size'), ng=('g', 'nunique'))
    tied, split = c[c.k > 1], c[c.ng > 1]
    return dict(scope=scope, variable=v, month=m, n=len(t), n_distinct=len(c), n_tie_values=len(tied), n_tied_companies=int(tied.k.sum()),
                n_split_values=len(split), n_split_companies=int(split.k.sum()))


# ---------------------------------------------------------------- 组合收益

def portfolio_monthly(members):
    """每个 口径 × 指标 × 排序月 × 加权方式 × 组（G1–G5、H-L）一行：ret（持有月收益，小数）、n_stocks。
    EW = 组内简单平均；VW = 以排序月末取价日的总市值为权重；H-L = G5 − G1（n_stocks 为两组之和）。"""
    x = members.assign(wr=members.ret * members.mkcap_form)
    a = x.groupby(['scope', 'variable', 'month', 'hold_month', 'group'], sort=False).agg(
        EW=('ret', 'mean'), wr=('wr', 'sum'), w=('mkcap_form', 'sum'), n_stocks=('ret', 'size')).reset_index()
    a['VW'] = a.wr / a.w
    a['group'] = 'G' + a.group.astype(str)
    long = a.melt(id_vars=['scope', 'variable', 'month', 'hold_month', 'group', 'n_stocks'], value_vars=list(WEIGHTINGS),
                  var_name='weighting', value_name='ret')
    key = ['scope', 'variable', 'month', 'hold_month', 'weighting']
    hi = long[long.group == GROUPS[-1]].set_index(key)
    lo = long[long.group == GROUPS[0]].set_index(key)
    hl = pd.DataFrame({'ret': hi.ret - lo.ret, 'n_stocks': hi.n_stocks + lo.n_stocks}).reset_index().assign(group=HL)
    out = pd.concat([long, hl], ignore_index=True)
    return sort_rows(out[key[:3] + ['hold_month', 'weighting', 'group', 'ret', 'n_stocks']], ['month'])


def sort_rows(t, rest):
    """按口径、指标（都按首次出现的顺序）、加权方式、组（G1…G5、H-L）的固定顺序，再按 rest 排序。"""
    so = {s: i for i, s in enumerate(t.scope.unique())} if 'scope' in t else {}
    vo = {v: i for i, v in enumerate(t.variable.unique())}
    go = {g: i for i, g in enumerate(GROUPS + [HL])}
    t = t.assign(_s=t.scope.map(so) if so else 0, _v=t.variable.map(vo), _w=t.weighting.map({w: i for i, w in enumerate(WEIGHTINGS)}),
                 _g=t.group.map(go))
    return t.sort_values(['_s', '_v', '_w', '_g'] + list(rest), kind='stable').drop(columns=['_s', '_v', '_w', '_g']).reset_index(drop=True)


def daily_portfolios(members, rets, cal, ltd):
    """日度：同样的分组、同样的持有月（排序月最后一个交易日之后到持有月最后一个交易日）。每个交易日、每组：组内当天有收益的股票
    等权平均（EW），或以 mk_lag（上一个未停牌交易日的总市值）加权（VW）；n_stocks 为当天参与计算的股票数；H-L = G5 − G1。
    返回每个 date × 指标 × 加权方式 × 组一行的表（month 为排序月），以及每个持有日的市场日收益（全部有收益的沪深 A 股按 mk_lag
    加权，n_market 为股票数）。"""
    out, mk = [], []
    for m, mm in members.groupby('month', sort=True):
        h = next_month(m)
        days = cal[(cal > ltd[m]) & (cal <= ltd[h])]
        rw = rets[(rets.date > ltd[m]) & (rets.date <= ltd[h])]
        w = rw.assign(wr=rw.ret * rw.mk_lag).groupby('date').agg(wr=('wr', 'sum'), w=('mk_lag', 'sum'), n=('ret', 'size'))
        mk.append(pd.DataFrame(dict(date=days, month=m, hold_month=h, rm=(w.wr / w.w).reindex(days).to_numpy(),
                                    n_market=w.n.reindex(days).fillna(0).astype(int).to_numpy())))
        for v, mv in mm.groupby('variable', sort=False):
            x = mv[['code', 'group']].merge(rw, on='code', how='inner')
            x['wr'] = x.ret * x.mk_lag
            a = x.groupby(['group', 'date']).agg(EW=('ret', 'mean'), wr=('wr', 'sum'), w=('mk_lag', 'sum'), n=('ret', 'size'))
            a['VW'] = a.wr / a.w
            a = a.reindex(pd.MultiIndex.from_product([range(1, N_GROUPS + 1), days], names=['group', 'date']))
            n = a.n.fillna(0).astype(int).unstack('group').reindex(days)
            for wt in WEIGHTINGS:
                s = a[wt].unstack('group').reindex(days)
                for gi in range(1, N_GROUPS + 1):
                    out.append(pd.DataFrame(dict(date=days, month=m, variable=v, weighting=wt, group=f'G{gi}', ret=s[gi].to_numpy(),
                                                 n_stocks=n[gi].to_numpy())))
                out.append(pd.DataFrame(dict(date=days, month=m, variable=v, weighting=wt, group=HL,
                                             ret=(s[N_GROUPS] - s[1]).to_numpy(), n_stocks=(n[N_GROUPS] + n[1]).to_numpy())))
    daily = pd.concat(out, ignore_index=True)
    return sort_rows(daily, ['date']), pd.concat(mk, ignore_index=True)


# ---------------------------------------------------------------- 统计

def mean_test(x):
    """均值、样本标准差（ddof = 1）、t = 均值 ÷ (标准差 ÷ √n)、p（t(n − 1)，双侧）、Newey-West（滞后 1 阶）t。"""
    x = np.asarray(x, float)
    n = len(x)
    m, sd = x.mean(), x.std(ddof=1)
    t = m / (sd / math.sqrt(n)) if sd > 0 else np.nan
    return dict(n=n, mean=m, sd=sd, t=t, p=t_pvalue(t, n - 1), nw1_t=fd.nw_t(x, lag=NW_LAG_MONTH)[2])


def ols_nw(y, x, lag):
    """y = a + b·x + e 的 OLS。普通标准误：σ² = e'e/(n − 2)，V = σ²(X'X)⁻¹；Newey-West 标准误：V = (X'X)⁻¹ S (X'X)⁻¹，
    S = Σ_t e_t² x_t x_t' + Σ_{l=1..L} (1 − l/(L+1)) Σ_t e_t e_{t−l} (x_t x_{t−l}' + x_{t−l} x_t')（Bartlett 核，不做小样本修正；
    只有常数项时与 framework_divergence 的 nw_t 相同）。返回 dict：a、b、se_a、se_b、nw_se_a、nw_se_b、r2、n。"""
    y, x = np.asarray(y, float), np.asarray(x, float)
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    se = np.sqrt(np.diag(XtX_inv) * (e @ e) / (n - 2))
    xe = X * e[:, None]
    S = xe.T @ xe
    for lg in range(1, lag + 1):
        G = xe[lg:].T @ xe[:-lg]
        S += (1 - lg / (lag + 1)) * (G + G.T)
    nw = np.sqrt(np.clip(np.diag(XtX_inv @ S @ XtX_inv), 0, None))
    tss = ((y - y.mean()) ** 2).sum()
    return dict(a=b[0], b=b[1], se_a=se[0], se_b=se[1], nw_se_a=nw[0], nw_se_b=nw[1], r2=1 - (e @ e) / tss if tss > 0 else np.nan, n=n)


def capm(r, rm, rf, hl, lag):
    """CAPM：组合 R_p − R_f = α + β(R_m − R_f) + ε；高减低 R_5 − R_1 = α + β(R_m − R_f) + ε（hl 为真时，左边不减 R_f）。"""
    y = np.asarray(r, float) - (0 if hl else rf)
    o = ols_nw(y, np.asarray(rm, float) - rf, lag)
    df = o['n'] - 2
    ta, tb = o['a'] / o['se_a'], o['b'] / o['se_b']
    return dict(alpha=o['a'], alpha_t=ta, alpha_p=t_pvalue(ta, df), alpha_nw_t=o['a'] / o['nw_se_a'], beta=o['b'], beta_t=tb,
                beta_nw_t=o['b'] / o['nw_se_b'], r2=o['r2'], df=df)


def summarize_monthly(pm, mkt, groups_tab):
    """每个 口径 × 指标 × 加权方式 × 组：月数、月均收益（%）、标准差、t、p、NW(1) t；CAPM α（%/月）、t、p、NW(1) t、β 及其 t、R²；
    组的平均公司数、指标均值、排序月末平均总市值（亿元）。rm 用 mkt 的 rm（按持有月对齐），R_f 为 RF_MONTH。"""
    rm = mkt.set_index('month').rm
    gt = groups_tab.groupby(['scope', 'variable', 'group']).agg(mean_value=('mean_value', 'mean'), mean_mkcap_yi=('mean_mkcap_yi', 'mean'))
    rows = []
    for (sc, v, w, g), s in pm.groupby(['scope', 'variable', 'weighting', 'group'], sort=False):
        s = s.sort_values('month')
        mt = mean_test(s.ret)
        c = capm(s.ret, rm.loc[s.month].to_numpy(), RF_MONTH, g == HL, NW_LAG_MONTH)
        rec = dict(scope=sc, variable=v, weighting=w, group=g, n_months=mt['n'], first_month=s.month.iloc[0], last_month=s.month.iloc[-1],
                   mean_pct=mt['mean'] * 100, sd_pct=mt['sd'] * 100, t=mt['t'], p=mt['p'], nw1_t=mt['nw1_t'],
                   alpha_pct=c['alpha'] * 100, alpha_t=c['alpha_t'], alpha_p=c['alpha_p'], alpha_nw1_t=c['alpha_nw_t'],
                   beta=c['beta'], beta_t=c['beta_t'], beta_nw1_t=c['beta_nw_t'], r2=c['r2'], mean_n_stocks=s.n_stocks.mean())
        if g != HL:
            rec.update(mean_value=gt.loc[(sc, v, g), 'mean_value'], mean_mkcap_yi=gt.loc[(sc, v, g), 'mean_mkcap_yi'])
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize_daily(daily, mkd):
    """日度：每个 指标 × 加权方式 × 组的整段日度序列：交易日数 T、日均收益（%）、NW t（滞后 L = floor(4·(T/100)^(2/9))）、p（正态
    近似）；日度 CAPM（R_m 为全部沪深 A 股按上一交易日总市值加权的日收益，R_f 为 RF_DAY）的 α（%/日）、NW t（同一 L）、p（正态
    近似）、普通 OLS t、β。组内某天没有收益的日子不计入该序列。"""
    rm = mkd.set_index('date').rm
    rows = []
    for (v, w, g), s in daily.groupby(['variable', 'weighting', 'group'], sort=False):
        s = s[s.ret.notna()].sort_values('date')
        T, m, t, p, L = fd.nw_t(s.ret)
        c = capm(s.ret, rm.loc[s.date].to_numpy(), RF_DAY, g == HL, L)
        pa = math.erfc(abs(c['alpha_nw_t']) / math.sqrt(2))
        rows.append(dict(variable=v, weighting=w, group=g, T=T, start=s.date.iloc[0], end=s.date.iloc[-1], mean_daily_pct=m * 100, nw_t=t,
                         p=p, nw_lag=L, alpha_daily_pct=c['alpha'] * 100, alpha_nw_t=c['alpha_nw_t'], alpha_p=pa, alpha_ols_t=c['alpha_t'],
                         beta=c['beta'], beta_nw_t=c['beta_nw_t'], r2=c['r2'], mean_n_stocks=s.n_stocks.mean()))
    return pd.DataFrame(rows)


def group_table(members):
    """每个 口径 × 指标 × 排序月 × 组：公司数、指标均值（四舍五入后的值）/ 最小 / 最大、排序月末总市值均值和中位数（亿元）。"""
    g = members.groupby(['scope', 'variable', 'month', 'group'], sort=False)
    t = g.agg(n_stocks=('code', 'size'), mean_value=('value_r12', 'mean'), min_value=('value_r12', 'min'), max_value=('value_r12', 'max'),
              mean_mkcap_yi=('mkcap_form', 'mean'), median_mkcap_yi=('mkcap_form', 'median')).reset_index()
    t[['mean_mkcap_yi', 'median_mkcap_yi']] /= 1e8
    so = {s: i for i, s in enumerate(members.scope.unique())}
    vo = {v: i for i, v in enumerate(members.variable.unique())}
    t = t.assign(_s=t.scope.map(so), _v=t.variable.map(vo)).sort_values(['_s', '_v', 'month', 'group']).drop(columns=['_s', '_v'])
    t['group'] = 'G' + t.group.astype(str)
    return t.reset_index(drop=True)


# ---------------------------------------------------------------- 核对

def compounding_check(sr, rets, keys=None):
    """持有月内个股日收益连乘 − 1 与月收益比较（只比有价格的股票月；keys（code、month）给定时只比这些公司月）；h 月内的日收益
    个数应等于 n_traded_hold。返回 dict：比较个数、其中持有月内有日收益的个数、最大绝对差、差超过 1e−10 的个数、日收益个数不符的个数。"""
    x = sr[sr.has_price]
    if keys is not None:
        x = x.merge(keys[['code', 'month']].drop_duplicates(), on=['code', 'month'], how='inner')
    r = rets.assign(hold_month=month_of(rets.date), g=1 + rets.ret)
    r = r[r.hold_month.isin(set(x.hold_month)) & r.code.isin(set(x.code))]
    g = r.groupby(['code', 'hold_month']).agg(prod=('g', 'prod'), k=('g', 'size')).reset_index()
    j = x[['code', 'hold_month', 'ret', 'n_traded_hold']].merge(g, on=['code', 'hold_month'], how='left', validate='1:1')
    comp = j['prod'].fillna(1.0) - 1
    k = j.k.fillna(0).astype(int)
    diff = (comp - j.ret).abs()
    return dict(n_compared=len(j), n_with_daily_returns=int((k > 0).sum()), max_abs_diff=float(diff.max()),
                n_diff_gt_1e10=int((diff > 1e-10).sum()), n_count_mismatch=int((k != j.n_traded_hold.astype(int)).sum()))
