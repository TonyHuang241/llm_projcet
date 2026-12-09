"""category_peer_momentum_export 的计算：同伴名单读 category_peer_momentum 的 peers.csv，月收益用 category_divergence_monthly_returns 的
stock_month_returns，都只调用、不修改。"""
import math

import numpy as np
import pandas as pd

from src.accuracy.controls import load_daily
from src.config import OUTPUT_DIR, study_dir
from src.studies.category_divergence_monthly_returns import compute as MR

UPSTREAM = 'category_peer_momentum'
CLS = 'COST'
KS = (5, 10)
FIRST_MONTH = '2024-12'
OUT = OUTPUT_DIR / 'factors' / 'peer_momentum_cost.parquet'


def month_returns(codes):
    """月 FIRST_MONTH 到日行情最新月的个股月收益表：index = 代码，列 = 月（'YYYY-MM'），值 = 月收益（小数）；只留 has_price 的行，
    与 category_peer_momentum 的 rlast 相同。最后一个月日行情不满一个月时，月末取价日就是最新交易日。"""
    d = load_daily(MR.DAILY_START, '29991231')
    last = d.date.max()
    cal = np.array(sorted(d.date.unique()))
    months = [str(p) for p in pd.period_range(pd.Period(FIRST_MONTH, 'M') - 1, MR.month_of([last])[0], freq='M')]
    sr, _, _ = MR.stock_month_returns(d, cal, months[:-1])
    sr = sr[sr.code.isin(set(codes))]
    rlast = sr[sr.has_price].pivot(index='code', columns='hold_month', values='ret')
    ltd = MR.last_trading_days(cal, months[1:])
    return rlast, ltd, last


def run(sample, version):
    up = study_dir(UPSTREAM, sample, version)
    pe = pd.read_csv(up / 'peers.csv', dtype={'code': str, 'peer': str})
    pe = pe[pe.cls == CLS]
    names = pd.read_parquet(up / 'members.parquet', columns=['code', 'stock_code']).drop_duplicates('code').set_index('code').stock_code
    rlast, ltd, last = month_returns(set(pe.code) | set(pe.peer))
    cols = {}
    for k in KS:
        g = pe[pe.K == k]
        parts = []
        for m in rlast.columns:
            pr = g.assign(r=g.peer.map(rlast[m])).groupby('code').r.agg(['mean', 'count'])
            pr = pr[pr['count'] >= math.ceil(k / 2)]
            parts.append(pd.Series(pr['mean'].to_numpy(), index=pd.MultiIndex.from_product([pr.index, [m]], names=['code', 'month'])))
        cols[f'PEERMOM_{CLS}_K{k}'] = pd.concat(parts)
    f = pd.DataFrame(cols).reset_index()

    # 核对：与 category_peer_momentum 的 signal.parquet 逐行相同
    sig = pd.read_parquet(up / 'signal.parquet')
    sig = sig[sig.cls == CLS]
    for k in KS:
        s = sig[sig.K == k].set_index(['code', 'month']).PR
        x = f.set_index(['code', 'month'])[f'PEERMOM_{CLS}_K{k}'].dropna()
        x = x[x.index.get_level_values('month').isin(set(s.index.get_level_values('month')))]
        if not (x.index.sort_values().equals(s.index.sort_values()) and np.allclose(x.loc[s.index], s, rtol=0, atol=1e-12)):
            raise SystemExit(f'K = {k} 与 signal.parquet 不一致')
        print(f'K = {k}：{len(s)} 行与 signal.parquet 相同')

    f['stock_code'] = f.code.map(names)
    if f.stock_code.isna().any():
        raise SystemExit(f'缺少 stock_code：{sorted(f.code[f.stock_code.isna()].unique())}')
    f['date'] = pd.to_datetime(f.month.map(ltd), format='%Y%m%d')
    f = f[['stock_code', 'date'] + list(cols)].sort_values(['date', 'stock_code']).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    f.to_parquet(OUT, index=False)
    print(f'输出 {OUT}：{len(f)} 行，{f.stock_code.nunique()} 只股票，{f.date.min().date()} 至 {f.date.max().date()}（日行情最新 {last}）')
