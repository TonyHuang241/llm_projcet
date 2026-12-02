"""framework_divergence 的计算：公司 × 期的分歧度指标、五分位分组、组合日收益和 Newey-West t（口径见本目录 __init__.py 开头）。"""
import math

import numpy as np
import pandas as pd

from src.studies.category_describe import describe

FREQS = ('half', 'quarter')
SUFFIXES = list(describe.CAT_SUFFIX.values())  # REV、COST、EXP、EARN、VAL
VARS = [f'SD_{s}' for s in SUFFIXES] + [describe.SD_MEAN]
N_BINS = 5
MIN_N = 2  # SD 只在研报数 ≥ 2 的公司期上有定义
ROUND = 12  # SD 四舍五入到 12 位小数，使数学上相等、浮点数末位不同的并列值在分组时落在同一组
DAILY_START = '20230101'  # 日行情从这天读起（形成日之前取最后一个未停牌价格时往前找）


# ---------------------------------------------------------------- 分期

def period_label(dates, freq):
    """YYYYMMDD -> 半年“2024H1”/季度“2024Q1”。半年版直接用 category_describe 的 half_label。"""
    if freq == 'half':
        return describe.half_label(dates)
    d = dates.astype(str)
    month = pd.to_numeric(d.str[4:6], errors='coerce')
    ok = d.str.fullmatch(r'\d{8}').fillna(False).astype(bool) & month.between(1, 12)
    if not ok.all():
        raise SystemExit(f'reports 表的 date 有不是 YYYYMMDD 的值，例如：{d[~ok].head(5).tolist()}')
    return d.str[:4] + 'Q' + ((month - 1) // 3 + 1).astype(int).astype(str)


def period_end(label):
    """期标签 -> 期末日 YYYYMMDD。"""
    y, k = label[:4], label[4:]
    return y + {'H1': '0630', 'H2': '1231', 'Q1': '0331', 'Q2': '0630', 'Q3': '0930', 'Q4': '1231'}[k]


def next_period(label):
    """下一期的标签：2024H2 -> 2025H1，2024Q4 -> 2025Q1。"""
    y, kind, i = int(label[:4]), label[4], int(label[5])
    last = 2 if kind == 'H' else 4
    return f'{y + 1}{kind}1' if i == last else f'{y}{kind}{i + 1}'


# ---------------------------------------------------------------- 分歧度

def indicators(r, d, freq):
    """r：reports 表（report_id、stock_code、company、date）；d：每篇一行的 0/1 表（列 REV…VAL，索引 report_id）。
    返回每个公司期一行：stock_code、company、period、n_reports、P_*、SD_*、SD_MEAN（写法照 describe.company_half；五个 SD 和
    SD_MEAN 都四舍五入到 ROUND 位小数，SD_MEAN 用四舍五入前的五个值求平均，所以与它在 ROUND 位小数上逐值相同）。"""
    x = r.assign(period=period_label(r.date, freq))[['report_id', 'stock_code', 'company', 'period']]
    x = x.merge(d, left_on='report_id', right_index=True, how='left', validate='1:1')
    if x[SUFFIXES].isna().any().any() or len(d) != len(r):
        raise SystemExit('per_report 和 reports 表的研报对不上')
    g = x.groupby(['stock_code', 'period'], sort=True)
    out = g.agg(company=('company', 'first'), n_reports=('report_id', 'size')).reset_index()
    out = out[['stock_code', 'company', 'period', 'n_reports']]
    k = g[SUFFIXES].sum().reset_index(drop=True)
    n = out.n_reports.to_numpy(dtype=float)
    for s in SUFFIXES:
        out[f'P_{s}'] = k[s].to_numpy() / n
    for s in SUFFIXES:
        kk = k[s].to_numpy(dtype=float)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[f'SD_{s}'] = np.where(n >= MIN_N, np.sqrt(kk * (n - kk) / (n * (n - 1))), np.nan)
    # SD_MEAN 用未四舍五入的五个值求平均、再四舍五入。若先把五个值四舍五入再平均，不同组合的舍入误差可在第 12 位上差 1，
    # 数学上相等的 SD_MEAN 会变成两个值（本样本有 2 对，如 sqrt(2)/5 成了 0.282842712474 和 …475）
    out[describe.SD_MEAN] = out[VARS[:-1]].mean(axis=1, skipna=False).round(ROUND)
    for s in SUFFIXES:
        out[f'SD_{s}'] = out[f'SD_{s}'].round(ROUND)
    check = g[SUFFIXES].std(ddof=1).reset_index(drop=True)  # 核对：pandas std 与公式一致
    for s in SUFFIXES:
        if not np.allclose(out[f'SD_{s}'], check[s], atol=1e-12, equal_nan=True):
            raise SystemExit(f'{freq} 的 SD_{s} 与 pandas std 不一致')
    return out


def check_half(half, sample, version):
    """半年版与 category_describe 的 company_half.parquet 逐行核对（列名 half ↔ period）：两边的 SD 列都四舍五入到 ROUND 位小数后
    要求完全相等，其余列直接要求完全相等；不一致就报错退出。"""
    from src.config import study_dir
    path = study_dir('category_describe', sample, version) / 'company_half.parquet'
    if not path.exists():
        raise SystemExit(f'找不到 {path}，先运行 python run.py study category_describe --sample {sample} --version {version}')
    ref = pd.read_parquet(path).rename(columns={'half': 'period'})
    mine = half[ref.columns].copy()
    ref[VARS] = ref[VARS].round(ROUND)
    mine[VARS] = mine[VARS].round(ROUND)
    try:
        pd.testing.assert_frame_equal(mine.reset_index(drop=True), ref.reset_index(drop=True), check_exact=True, check_dtype=False)
    except AssertionError as e:
        raise SystemExit(f'半年版指标与 {path} 不一致：\n{e}') from None
    return len(ref)


# ---------------------------------------------------------------- 行情

def load_market(end):
    """日行情（controls.load_daily：沪深 A 股，traded = 未停牌）→ (交易日历, {code: (未停牌日期, mkcap)}, 个股日收益表)。
    个股日收益表每个未停牌交易日一行：code、date、ret（controls.daily_returns：相对同一股票上一个未停牌交易日的 close）、
    mk_lag（上一个未停牌交易日的 mkcap，市值加权用）；每只股票的第一行 ret 缺失，已去掉。"""
    from src.accuracy.controls import daily_returns, load_daily
    d = load_daily(DAILY_START, end)
    cal = np.array(sorted(d.date.unique()))
    t = daily_returns(d)
    same = t.code.eq(t.code.shift())
    t['mk_lag'] = np.where(same, t.mkcap.shift(), np.nan)
    by = {c: (g.date.to_numpy(), g.mkcap.to_numpy()) for c, g in t.groupby('code', sort=False)}
    rets = t.loc[t.ret.notna(), ['code', 'date', 'ret', 'mk_lag']].reset_index(drop=True)
    return cal, by, rets


def trading_day_on_or_before(cal, day):
    i = np.searchsorted(cal, day, 'right') - 1
    if i < 0:
        raise SystemExit(f'交易日历里没有 {day} 或之前的日期')
    return cal[i]


def add_holding(cp, cal, by, rets):
    """cp：某个版本的公司期表（含 period）。加形成日、形成日取价日和市值、持有期起止日、持有期内有日收益的天数。"""
    if cal[-1] < max(period_end(next_period(p)) for p in cp.period.unique()):
        raise SystemExit(f'日行情只到 {cal[-1]}，不够覆盖最后一个持有期')
    rdays = {c: g.date.to_numpy() for c, g in rets.groupby('code', sort=False)}
    rows = []
    for code6, p in zip(cp.stock_code.str[:6], cp.period):
        hp = next_period(p)
        f_day = trading_day_on_or_before(cal, period_end(p))
        e_day = trading_day_on_or_before(cal, period_end(hp))
        s_day = cal[np.searchsorted(cal, f_day, 'right')]  # 形成日之后的第一个交易日
        rec = dict(form_date=f_day, price_date_form=None, mkcap_form=np.nan, hold_period=hp, hold_start=s_day, hold_end=e_day,
                   n_hold_days=0)
        dt, mk = by.get(code6, (np.array([], dtype=object),) * 2)
        i = np.searchsorted(dt, f_day, 'right') - 1  # 形成日或之前最后一个未停牌交易日
        if i >= 0:
            rec.update(price_date_form=dt[i], mkcap_form=mk[i])
            rd = rdays.get(code6, np.array([], dtype=object))
            rec['n_hold_days'] = int(np.searchsorted(rd, e_day, 'right') - np.searchsorted(rd, f_day, 'right'))
        rows.append(rec)
    return pd.concat([cp.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


# ---------------------------------------------------------------- 汇总

def build(sample, version):
    """返回 (两个版本合在一起的公司期表, 个股日收益表, 交易日历, manifest 用的信息)。"""
    from src.config import study_dir
    from src.graph.load import read_table
    cats, per, summary, _, _ = describe.compute(sample, version)
    if list(cats) != list(describe.CAT_SUFFIX):
        raise SystemExit(f'变量名按五大类 {list(describe.CAT_SUFFIX)} 定义，现在的清单大类是 {list(cats)}')
    ref_path = study_dir('category_describe', sample, version) / 'per_report.parquet'
    per_same = None
    if ref_path.exists():  # 只提示，不退出：后面还有 company_half 的逐值核对
        ref = pd.read_parquet(ref_path)
        per_same = bool(len(ref) == len(per) and per.reset_index(drop=True).equals(ref.reset_index(drop=True)))
        print(f'D_c 用 describe.compute 重算；与 {ref_path.name} {"逐行相同" if per_same else "不一致（请检查）"}')

    r = read_table('reports', sample, columns=['stock_code', 'company', 'date'], version=version)
    names = r.groupby('stock_code').company.nunique()
    if (names > 1).any():
        raise SystemExit(f'有 stock_code 对应多个公司名：{names[names > 1].index.tolist()[:10]}')
    d = per.pivot(index='report_id', columns='category', values='mentioned')[list(cats)].astype(int)
    d.columns = SUFFIXES

    tabs = {f: indicators(r, d, f) for f in FREQS}
    n_half_checked = check_half(tabs['half'], sample, version)
    print(f'半年版指标与 category_describe 的 company_half.parquet 逐行一致（SD 两边都四舍五入到 {ROUND} 位小数后完全相等，{n_half_checked} 行）')

    last_end = max(period_end(next_period(p)) for t in tabs.values() for p in t.period.unique())
    cal, by, rets = load_market(last_end)
    parts = [add_holding(t, cal, by, rets).assign(freq=f) for f, t in tabs.items()]
    cp = pd.concat(parts, ignore_index=True)
    cp = cp[['freq'] + [c for c in cp.columns if c != 'freq']]
    info = dict(n_reports=len(r), n_companies=int(r.stock_code.nunique()), report_dates=[str(r.date.min()), str(r.date.max())],
                per_report_matches_category_describe=per_same, half_matches_company_half=True, n_half_rows_checked=n_half_checked,
                daily_loaded_until=str(cal[-1]), price='close（后复权收盘价，核实见文档第 2 节）')
    return cp, rets, cal, info


def form_groups(cp):
    """每个版本 × 期 × 指标五分位分组（分组样本：n ≥ 2 且持有期内至少有 1 个日收益）。
    返回 (成分表：freq、period、variable、code、group、n_groups, 各组特征表 groups, 各期计数列表)。"""
    mrows, grows, counts = [], [], []
    for f in FREQS:
        x = cp[cp.freq == f]
        for p in sorted(x.period.unique()):
            xp = x[x.period == p]
            ok = xp[xp.n_reports >= MIN_N]
            use = ok[ok.n_hold_days > 0]
            counts.append(dict(freq=f, period=p, hold_period=next_period(p), form_date=str(xp.form_date.iloc[0]),
                               hold_start=str(xp.hold_start.iloc[0]), hold_end=str(xp.hold_end.iloc[0]),
                               n_companies=len(xp), n_defined=len(ok), n_group_sample=len(use), n_dropped=len(ok) - len(use)))
            for v in VARS:
                q = pd.qcut(use[v], N_BINS, labels=False, duplicates='drop')
                bins = sorted(q.dropna().unique())  # 实际非空的组，从低到高
                k = len(bins)
                for gi, b in enumerate(bins, 1):
                    m = use[q == b]
                    mrows.append(pd.DataFrame(dict(freq=f, period=p, variable=v, code=m.stock_code.str[:6].to_numpy(),
                                                   group=f'G{gi}', n_groups=k)))
                    grows.append(dict(freq=f, variable=v, period=p, hold_period=next_period(p), n_groups=k, group=f'G{gi}',
                                      n_stocks=len(m), mean_value=m[v].mean(), mean_n_reports=m.n_reports.mean(),
                                      mean_mkcap_yi=m.mkcap_form.mean() / 1e8))
    members, groups = pd.concat(mrows, ignore_index=True), pd.DataFrame(grows)

    # 跨期均值（简单平均）
    gm = (groups.groupby(['freq', 'variable', 'group'], sort=False)
          .agg(n_periods=('period', 'size'), n_stocks=('n_stocks', 'mean'), mean_value=('mean_value', 'mean'),
               mean_n_reports=('mean_n_reports', 'mean'), mean_mkcap_yi=('mean_mkcap_yi', 'mean')).reset_index())
    gm['period'], gm['hold_period'] = 'mean', ''
    gk = groups.groupby(['freq', 'variable']).n_groups.agg(lambda s: '/'.join(str(i) for i in sorted(s.unique())))
    gm['n_groups'] = [gk[(f, v)] for f, v in zip(gm.freq, gm.variable)]
    groups['n_periods'] = 1
    groups = pd.concat([groups, gm[groups.columns]], ignore_index=True)
    groups = sort_rows(groups, ['period', 'group'])
    return members, groups, counts


def sort_rows(t, rest):
    """按版本（half、quarter）、指标（VARS 顺序）、period = mean 放最后、再按 rest 排序。"""
    order = {f: i for i, f in enumerate(FREQS)}
    vorder = {v: i for i, v in enumerate(VARS)}
    t = t.assign(_f=t.freq.map(order), _v=t.variable.map(vorder), _p=t.period.eq('mean'))
    keys = ['_f', '_v', '_p'] + list(rest)
    return t.sort_values(keys, kind='stable').drop(columns=['_f', '_v', '_p']).reset_index(drop=True)


# ---------------------------------------------------------------- 组合日收益

HL = 'H-L'
WEIGHTINGS = ('EW', 'VW')


def daily_portfolios(cp, members, rets, cal):
    """每个 date × freq × variable × weighting × group（含 H-L）一行：period（形成期）、ret、n_stocks。
    组内当天有收益的股票：EW 为简单平均，VW 以 mk_lag（上一个未停牌交易日的总市值）为权重；H-L = 当期最高组 − G1，
    n_stocks 为两组股票数之和。持有期的每个交易日都有一行，组内当天没有股票有收益时 ret 为空、n_stocks 为 0。"""
    out = []
    for (f, p), mp in members.groupby(['freq', 'period'], sort=False):
        w = cp[(cp.freq == f) & (cp.period == p)].iloc[0]
        days = cal[(cal > w.form_date) & (cal <= w.hold_end)]
        rw = rets[(rets.date > w.form_date) & (rets.date <= w.hold_end)]
        for v, mv in mp.groupby('variable', sort=False):
            k = int(mv.n_groups.iloc[0])
            x = mv[['code', 'group']].merge(rw, on='code', how='inner')
            x['wr'] = x.ret * x.mk_lag
            a = x.groupby(['group', 'date']).agg(ew=('ret', 'mean'), wr=('wr', 'sum'), w=('mk_lag', 'sum'), n=('ret', 'size'))
            a['vw'] = a.wr / a.w
            full = pd.MultiIndex.from_product([[f'G{i}' for i in range(1, k + 1)], days], names=['group', 'date'])
            a = a.reindex(full)
            a['n'] = a.n.fillna(0).astype(int)
            n = a.n.unstack('group')
            for wt, col in zip(WEIGHTINGS, ('ew', 'vw')):
                s = a[col].unstack('group')
                for g in s.columns:
                    out.append(pd.DataFrame(dict(date=days, freq=f, variable=v, weighting=wt, group=g, period=p,
                                                 ret=s[g].reindex(days).to_numpy(), n_stocks=n[g].reindex(days).to_numpy())))
                if k >= 2:
                    hi, lo = f'G{k}', 'G1'
                    out.append(pd.DataFrame(dict(date=days, freq=f, variable=v, weighting=wt, group=HL, period=p,
                                                 ret=(s[hi] - s[lo]).reindex(days).to_numpy(),
                                                 n_stocks=(n[hi] + n[lo]).reindex(days).to_numpy())))
    d = pd.concat(out, ignore_index=True)
    gorder = {f'G{i}': i for i in range(1, N_BINS + 1)}
    gorder[HL] = N_BINS + 1
    d = d.assign(_f=d.freq.map({f: i for i, f in enumerate(FREQS)}), _v=d.variable.map({v: i for i, v in enumerate(VARS)}),
                 _w=d.weighting.map({w: i for i, w in enumerate(WEIGHTINGS)}), _g=d.group.map(gorder))
    d = d.sort_values(['_f', '_v', '_w', '_g', 'date'], kind='stable').drop(columns=['_f', '_v', '_w', '_g'])
    return d.reset_index(drop=True)


# ---------------------------------------------------------------- 统计

ANNUAL_DAYS = 242


def nw_lag(T):
    """Newey and West (1994) 的滞后阶数规则：L = floor(4·(T/100)^(2/9))。"""
    return int(np.floor(4 * (T / 100) ** (2 / 9)))


def nw_t(x, lag=None):
    """均值的 Newey-West t 值（Bartlett 核）：S = γ0 + 2·Σ_{l=1..L} (1 − l/(L+1))·γl，γl = (1/T)·Σ_t (x_t − x̄)(x_{t−l} − x̄)，
    se = sqrt(S/T)。p 值用正态近似（双侧，math.erfc）。返回 (T, 均值, t, p, L)。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 2:
        return T, (x.mean() if T else np.nan), np.nan, np.nan, np.nan
    L = nw_lag(T) if lag is None else lag
    u = x - x.mean()
    S = u @ u / T
    for lg in range(1, L + 1):
        S += 2 * (1 - lg / (L + 1)) * (u[lg:] @ u[:-lg]) / T
    t = x.mean() / np.sqrt(S / T) if S > 0 else np.nan
    p = math.erfc(abs(t) / math.sqrt(2)) if np.isfinite(t) else np.nan  # = 2·(1 − Φ(|t|))
    return T, x.mean(), t, p, L


def summarize(daily):
    """portfolio_summary：每个 freq × variable × weighting × group 一行（整段日度序列）；subperiod_hl：每个持有期单独的 H-L。"""
    rows = []
    for (f, v, w, g), s in daily.groupby(['freq', 'variable', 'weighting', 'group'], sort=False):
        T, m, t, p, L = nw_t(s.ret)
        rows.append(dict(freq=f, variable=v, weighting=w, group=g, T=T, start=s.date.min(), end=s.date.max(),
                         mean_daily_pct=m * 100, annualized_pct=m * 100 * ANNUAL_DAYS, nw_t=t, p=p, nw_lag=L,
                         mean_n_stocks=s.n_stocks[s.ret.notna()].mean()))
    srows = []
    hl = daily[daily.group == HL]
    for (f, v, w, per), s in hl.groupby(['freq', 'variable', 'weighting', 'period'], sort=False):
        T, m, t, p, L = nw_t(s.ret)
        srows.append(dict(freq=f, variable=v, weighting=w, period=per, hold_period=next_period(per), start=s.date.min(),
                          end=s.date.max(), T=T, mean_daily_pct=m * 100, annualized_pct=m * 100 * ANNUAL_DAYS, nw_t=t, p=p,
                          nw_lag=L, mean_n_stocks=s.n_stocks[s.ret.notna()].mean()))
    return pd.DataFrame(rows), pd.DataFrame(srows)
