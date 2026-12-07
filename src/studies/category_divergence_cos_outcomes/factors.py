"""category_divergence_cos_outcomes 的日度因子：个股日收益、市场因子 MKT、Fama-French (1993) 2×3 分组的 SMB、HML（口径见本目录 __init__.py）。

个股日收益和市场收益照 category_divergence_monthly_returns.compute 的现成算法：行情用 src/accuracy/controls.py 的 load_daily（沪深 A 股，
代码 0、3、6 开头，即 60、00、30、68，不含北交所；traded = 未停牌、收盘价 > 0、总市值非缺失且 > 0）和 daily_returns（traded 日相对
同一股票上一个 traded 日的后复权收盘价），权重 mk_lag = 上一个 traded 日的总市值（与 monthly_returns.load_market 相同的两行）；
市场收益 = 当天有收益的全部股票按 mk_lag 加权（同 monthly_returns.daily_portfolios 的市场日收益），MKT = 市场收益 − RF_DAY，
RF_DAY 直接用 monthly_returns.compute.RF_DAY（年 1.5% 按 242 个交易日复利折算）。

唯一的不同：monthly_returns 从 2023-01-01 读行情（每只股票读入的第一行没有收益），本研究从 DATA_START = 2020-01-01 读起，
使 2023-01 的第一个交易日、以及停牌跨过 2023-01-01 的股票复牌日也有收益（“没有上一个未停牌日”只剩真正的上市首日）。"""
import numpy as np
import pandas as pd

from src.accuracy.controls import daily_returns, load_daily
from src.studies.category_divergence_monthly_returns import compute as MR

DATA_START = '20200101'
FACTOR_START, FACTOR_END = '20230101', '20250131'
FORM_YEARS = (2022, 2023, 2024)  # 每年 6 月最后一个交易日分组，持有到次年 6 月最后一个交易日
RF_DAY = MR.RF_DAY
PORTS = ['SL', 'SM', 'SH', 'BL', 'BM', 'BH']  # S/B = 小/大；L/M/H = 账面市值比低/中/高
FIN = 'data/market_data/financial_data.parquet'


def load_market(end=FACTOR_END):
    """返回 (全部行情行 d, 交易日历 cal, 个股日收益 rets：code、date、ret、mk_lag)。多读 20 天确认行情覆盖到 end，再截到 end。"""
    d = load_daily(DATA_START, (pd.Timestamp(end) + pd.Timedelta(days=20)).strftime('%Y%m%d'))
    if d.date.max() <= end:
        raise SystemExit(f'日行情只到 {d.date.max()}，不够覆盖 {end}')
    d = d[d.date <= end].reset_index(drop=True)
    cal = np.array(sorted(d.date.unique()))
    t = daily_returns(d)
    same = t.code.eq(t.code.shift())
    t['mk_lag'] = np.where(same, t.mkcap.shift(), np.nan)
    rets = t.loc[t.ret.notna(), ['code', 'date', 'ret', 'mk_lag']].reset_index(drop=True)
    return d, cal, rets


def vw_by(r, keys):
    """按 keys 分组的 mk_lag 加权日收益和股票数。"""
    x = r.assign(wr=r.ret * r.mk_lag)
    g = x.groupby(keys)
    return pd.DataFrame({'ret': g.wr.sum() / g.mk_lag.sum(), 'n': g.ret.size()})


def last_day(cal, lo, hi):
    c = cal[(cal >= lo) & (cal <= hi)]
    return str(c[-1])


def formation(d, cal, fin, Y):
    """Y 年 6 月最后一个交易日的分组。返回 (成员表 code、ME、BE、BM、size、bm、port, 分组信息 dict)。
    入池：该日有行情行且总市值 > 0；Y−1 年 12 月最后一个交易日有行情行且总市值 > 0；Y−1 年报账面净资产 = 总资产 − 总负债 > 0。
    规模：6 月最后一个交易日的总市值，≤ 全部入池股票的中位数记小（S），否则大（B）。账面市值比 = 账面净资产 ÷ 12 月最后一个交易日的总市值，
    ≤ 30% 分位记低（L），> 70% 分位记高（H），其余记中（M）（分位数用 numpy 默认的线性插值）。"""
    jun = last_day(cal, f'{Y}0601', f'{Y}0630')
    dec = last_day(cal, f'{Y - 1}1201', f'{Y - 1}1231')
    a = d.loc[(d.date == jun) & (d.mkcap > 0), ['code', 'mkcap']].rename(columns={'mkcap': 'ME'})
    b = d.loc[(d.date == dec) & (d.mkcap > 0), ['code', 'mkcap']].rename(columns={'mkcap': 'ME_DEC'})
    f = fin[fin.report_date == f'{Y - 1}1231'].copy()
    f['BE'] = f.total_assets - f.total_liability
    n_jun_rows = int((d.date == jun).sum())
    x = a.merge(b, on='code', how='inner')
    n_dec = len(x)
    x = x.merge(f[['code', 'BE']], on='code', how='left')
    n_be_missing = int(x.BE.isna().sum())
    n_be_nonpos = int((x.BE <= 0).sum())
    x = x[x.BE > 0].copy()
    x['BM'] = x.BE / x.ME_DEC
    med = float(np.median(x.ME))
    p30, p70 = (float(v) for v in np.quantile(x.BM, [0.3, 0.7]))
    x['size'] = np.where(x.ME <= med, 'S', 'B')
    x['bm'] = np.where(x.BM <= p30, 'L', np.where(x.BM > p70, 'H', 'M'))
    x['port'] = x['size'] + x['bm']
    nxt = [c for c in cal if c > jun]
    hold_end = last_day(cal, f'{Y + 1}0601', f'{Y + 1}0630') if str(cal[-1]) >= f'{Y + 1}0630' else str(cal[-1])
    info = dict(year=Y, form_date=jun, dec_date=dec, hold_start=str(nxt[0]) if nxt else None, hold_end=hold_end,
                n_june_rows=n_jun_rows, n_june_mkcap_pos=len(a), n_with_dec_mkcap_pos=n_dec, n_be_missing=n_be_missing,
                n_be_nonpositive=n_be_nonpos, n_eligible=len(x), size_median=med, bm_p30=p30, bm_p70=p70,
                financial_report_date=f'{Y - 1}1231')
    return x.reset_index(drop=True), info


def build_factors(d, cal, rets):
    """日度因子表（FACTOR_START 至 FACTOR_END 的每个交易日一行）和分组信息表（每次分组 × 组合一行）。"""
    fin = pd.read_parquet(FIN, columns=['code', 'report_date', 'total_assets', 'total_liability'])
    m = vw_by(rets, 'date')
    days = cal[(cal >= FACTOR_START) & (cal <= FACTOR_END)]
    F = pd.DataFrame({'date': days})
    F['RF'] = RF_DAY
    F['RM'] = m.ret.reindex(days).to_numpy()
    F['MKT'] = F.RM - RF_DAY
    F['n_market'] = m.n.reindex(days).fillna(0).astype(int).to_numpy()
    F['formation_year'] = 0
    port_ret = pd.DataFrame(index=days, columns=PORTS, dtype=float)
    port_n = pd.DataFrame(0, index=days, columns=PORTS, dtype=int)
    info_rows, members = [], []
    for Y in FORM_YEARS:
        x, info = formation(d, cal, fin, Y)
        hold = days[(days > info['form_date']) & (days <= info['hold_end'])]
        F.loc[F.date.isin(hold), 'formation_year'] = Y
        r = rets[rets.date.isin(set(hold))].merge(x[['code', 'port']], on='code', how='inner')
        pr = vw_by(r, ['date', 'port'])
        port_ret.loc[hold, :] = pr.ret.unstack('port').reindex(index=hold, columns=PORTS).to_numpy()
        port_n.loc[hold, :] = pr.n.unstack('port').reindex(index=hold, columns=PORTS).fillna(0).astype(int).to_numpy()
        for p in PORTS:
            g = x[x.port == p]
            nn = port_n.loc[hold, p]
            info_rows.append(dict(**info, portfolio=p, n_stocks=len(g), me_mean_yi=g.ME.mean() / 1e8, me_median_yi=g.ME.median() / 1e8,
                                  bm_mean=g.BM.mean(), bm_min=g.BM.min(), bm_max=g.BM.max(), n_hold_days_in_factor_range=len(hold),
                                  daily_n_min=int(nn.min()) if len(hold) else np.nan, daily_n_mean=float(nn.mean()) if len(hold) else np.nan,
                                  daily_n_max=int(nn.max()) if len(hold) else np.nan))
        members.append(x.assign(year=Y))
    for p in PORTS:
        F[p] = port_ret[p].to_numpy(float)
        F[f'n_{p}'] = port_n[p].to_numpy()
    F['SMB'] = F[['SL', 'SM', 'SH']].mean(axis=1, skipna=False) - F[['BL', 'BM', 'BH']].mean(axis=1, skipna=False)
    F['HML'] = F[['SH', 'BH']].mean(axis=1, skipna=False) - F[['SL', 'BL']].mean(axis=1, skipna=False)
    cols = ['date', 'formation_year', 'RF', 'RM', 'MKT', 'SMB', 'HML', 'n_market'] + PORTS + [f'n_{p}' for p in PORTS]
    return F[cols], pd.DataFrame(info_rows), pd.concat(members, ignore_index=True)
