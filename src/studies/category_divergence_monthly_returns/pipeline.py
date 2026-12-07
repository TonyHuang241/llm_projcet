"""category_divergence_monthly_returns 的主流程：读月度存量口径的逻辑分歧指标，算个股和市场月收益，每月分五组，组合月收益、
均值检验和 CAPM，日度版本，稳健性，运行时核对，写输出（口径见本目录 __init__.py 开头）。"""
import time

import numpy as np
import pandas as pd

from src.config import ROOT_DIR
from src.studies.category_divergence_monthly_returns import compute as C

SRC_STUDY = 'category_divergence_monthly'
VARS = ['JS_S', 'EJS_S', 'SD_MEAN_S']
# 口径：名称 -> (存量口径的变体, 样本条件（该列非空）, 只用不早于这个月的排序月, 排序指标, 中文说明)
SCOPES = {
    'main': ('S', 'JS_S', None, VARS, '主口径'),
    'R2': ('S_R2', 'JS_S', None, ['JS_S', 'SD_MEAN_S'], '窗口 180 天'),
    'R3': ('S_R3', 'JS_S', None, ['JS_S', 'SD_MEAN_S'], '窗口不设上限'),
    'noQ1': ('S', 'JS_S', '2024-04', VARS, '去掉 1–3 月的排序时点'),
    'B5': ('S', 'JS_S_B5', None, VARS, '至少 5 家券商'),
}
MONTHS = [str(p) for p in pd.period_range('2024-01', '2024-12', freq='M')]
CSV_KW = dict(index=False, encoding='utf-8-sig', lineterminator='\n')


def load_indicators(sample, version):
    """读 category_divergence_monthly 输出的存量口径快照（不重算）；找不到就报错退出。"""
    from src.config import study_dir
    path = study_dir(SRC_STUDY, sample, version) / 'company_month_stock.parquet'
    if not path.exists():
        raise SystemExit(f'找不到 {path}，先运行 python run.py study {SRC_STUDY} --sample {sample} --version {version}')
    cols = ['variant', 'stock_code', 'code', 'company', 'month', 'n_sel', 'n_sel_nonempty', 'JS_S', 'EJS_S', 'SD_MEAN_S', 'JS_S_B5']
    return pd.read_parquet(path, columns=cols), path


def scope_samples(st):
    """各口径的分组样本：该变体下样本条件列非空的公司月（排序月不早于下限）；排序指标不能有缺失，同一公司月不能重复。"""
    out = {}
    for sc, (variant, cond, start, variables, _) in SCOPES.items():
        x = st[(st.variant == variant) & st[cond].notna()]
        if start:
            x = x[x.month >= start]
        na = x[variables].isna().sum()
        if na.any():
            raise SystemExit(f'口径 {sc}：样本里排序指标有缺失 {na[na > 0].to_dict()}')
        if x.duplicated(['code', 'month']).any():
            raise SystemExit(f'口径 {sc}：同一公司月出现多行')
        out[sc] = x.reset_index(drop=True)
    return out


def special_cases(members_main, sr):
    """主口径样本（2962 个公司月）里的特殊情况：排序月末在停牌、持有月末在停牌、持有月整月停牌、持有月内退市，逐个列出。"""
    keys = members_main[['code', 'stock_code', 'month']].drop_duplicates()
    x = keys.merge(sr, on=['code', 'month'], how='left', validate='1:1')
    out = {'n_company_months': len(x)}
    for c in ('start_stale', 'end_stale', 'full_month_suspended', 'delisted_in_hold'):
        s = x[x[c].fillna(False).astype(bool)]
        out[c] = dict(n=len(s), cases=s[['stock_code', 'month', 'hold_month', 'price_date_form', 'price_date_end', 'n_traded_hold',
                                         'ret']].to_dict('records'))
    return out


def run(sample, version, out):
    from src import samples
    t0 = time.perf_counter()
    st, src = load_indicators(sample, version)
    smp = scope_samples(st)
    months = sorted(smp['main'].month.unique())
    if months != MONTHS:
        raise SystemExit(f'主口径的排序月应为 {MONTHS[0]} 至 {MONTHS[-1]} 的 12 个月，实际 {months}')
    print('分组样本（公司月数）：' + '，'.join(f'{sc} {len(x)}' for sc, x in smp.items()))

    # ---------------- 行情、个股月收益、市场收益
    d, cal, rets = C.load_market(C.next_month(months[-1]))
    sr, ltd, new = C.stock_month_returns(d, cal, months)
    sample_codes = set(st.code)  # 样本公司：快照表里出现过的全部公司（326 家）
    sr['in_sample'] = sr.code.isin(sample_codes)
    mkt = C.market_monthly(sr, sample_codes)
    mkt['n_new_listing'] = mkt.hold_month.map(new)
    mkt['rf'] = C.RF_MONTH
    print(f'行情读到 {cal[-1]}；个股月收益 {len(sr)} 行（{time.perf_counter() - t0:.1f} 秒）')

    # ---------------- 分组、组合月收益、统计
    parts, counts, ties = [], [], []
    for sc, x in smp.items():
        m, c, t = C.form_groups(x, SCOPES[sc][3], sr, sc)
        parts.append(m)
        counts += c
        ties += t
    members = pd.concat(parts, ignore_index=True)
    counts, ties = pd.DataFrame(counts), pd.DataFrame(ties)
    ok = counts.sum_ok.all() and counts.all_nonempty.all() and (counts.max_minus_min <= 1).all()
    if not ok:
        raise SystemExit('分组核对不通过：\n' + counts[~(counts.sum_ok & counts.all_nonempty & (counts.max_minus_min <= 1))].to_string())
    pm = C.portfolio_monthly(members)
    pm = pm.merge(mkt[['month', 'rm']], on='month', how='left', validate='m:1').assign(rf=C.RF_MONTH)
    gtab = C.group_table(members)
    summary = C.summarize_monthly(pm, mkt, gtab)
    robust = summary[summary.group == C.HL].reset_index(drop=True)
    robust.insert(1, 'scope_label', robust.scope.map({k: v[4] for k, v in SCOPES.items()}))

    # ---------------- 日度版本（主口径）
    dm = members[members.scope == 'main']
    daily, mkd = C.daily_portfolios(dm, rets, cal, ltd)
    mkd['rf'] = C.RF_DAY
    daily = daily.merge(mkd[['date', 'rm']], on='date', how='left', validate='m:1').assign(rf=C.RF_DAY)
    dsum = C.summarize_daily(daily, mkd)
    print(f'分组、组合收益、日度版本完成（{time.perf_counter() - t0:.1f} 秒）')

    # ---------------- 运行时核对
    comp_all = C.compounding_check(sr, rets)
    comp_main = C.compounding_check(sr, rets, keys=smp['main'])
    for name, cc in (('全部沪深 A 股', comp_all), ('主口径样本', comp_main)):
        if cc['n_diff_gt_1e10'] or cc['n_count_mismatch']:
            raise SystemExit(f'日收益连乘与月收益不一致（{name}）：{cc}')
    spec = special_cases(dm, sr)
    corr = float(np.corrcoef(mkt.rm, mkt.rm_sample)[0, 1])

    # ---------------- 写输出
    out.mkdir(parents=True, exist_ok=True)
    sr.to_parquet(out / 'stock_returns.parquet', index=False)
    members.to_parquet(out / 'members.parquet', index=False)
    daily.to_parquet(out / 'daily_portfolios.parquet', index=False)
    for name, t in (('portfolio_monthly.csv', pm), ('summary.csv', summary), ('robust.csv', robust), ('groups.csv', gtab),
                    ('group_counts.csv', counts), ('ties.csv', ties), ('market_monthly.csv', mkt), ('market_daily.csv', mkd),
                    ('daily_summary.csv', dsum)):
        t.to_csv(out / name, **CSV_KW)
    tabs = doc_tables(smp, summary, robust, dsum, mkt, ties)
    (out / 'tables').mkdir(exist_ok=True)
    for name, t in tabs.items():
        t.to_csv(out / 'tables' / name, **CSV_KW)

    tie_sum = ties[ties.scope == 'main'].groupby('variable').agg(
        n_distinct_min=('n_distinct', 'min'), n_tied_companies=('n_tied_companies', 'sum'), n_split_values=('n_split_values', 'sum'),
        n_split_companies=('n_split_companies', 'sum')).reset_index()
    samples.write_manifest(
        out, study='category_divergence_monthly_returns', sample=sample, version=version, source=src.relative_to(ROOT_DIR).as_posix(),
        months_sort=months, months_hold=[C.next_month(m) for m in months],
        last_trading_days={m: str(v) for m, v in ltd.items()}, daily_loaded=[str(cal[0]), str(cal[-1])],
        scopes={sc: dict(variant=v[0], sample_condition=f'{v[1]} 非空', start=v[2], variables=v[3], label=v[4], n=len(smp[sc]),
                         by_month={m: int(k) for m, k in smp[sc].groupby('month').size().items()}) for sc, v in SCOPES.items()},
        n_sample_companies=len(sample_codes), n_sample_companies_main=int(smp['main'].code.nunique()),
        params=dict(n_groups=C.N_GROUPS, round=C.ROUND, grouping='按（指标四舍五入到 12 位，6 位代码）升序，第 k 名（从 0 数起）归入 floor(5k/N)+1 组',
                    rf_annual=C.RF_ANNUAL, rf_month=C.RF_MONTH, rf_day=C.RF_DAY, annual_days=C.ANNUAL_DAYS,
                    rf_source='项目数据里没有无风险利率序列（data/market_data 只有日行情、财务、指数成分、除权、行业和分钟线），用一年期定期存款基准利率 1.5%',
                    nw_lag_month=C.NW_LAG_MONTH, nw_lag_daily=sorted(int(v) for v in dsum.nw_lag.unique())),
        checks=dict(group_counts_ok=bool(ok), group_counts_rows=len(counts),
                    group_size_max_minus_min=int(counts.max_minus_min.max()),
                    compounding_all_a_shares=comp_all, compounding_main_sample=comp_main,
                    market_vs_sample_vw_corr=corr, market_monthly=mkt[['hold_month', 'rm', 'rm_sample', 'n', 'n_sample']].to_dict('records')),
        special_cases_main=spec,
        market_special_cases=mkt[['hold_month', 'n_listed_no_price', 'n_new_listing', 'n_start_stale', 'n_end_stale',
                                  'n_full_month_suspended', 'n_delisted_in_hold']].to_dict('records'),
        ties_main=tie_sum.to_dict('records'))
    print(f'输出在 {out}（{time.perf_counter() - t0:.1f} 秒）')
    return dict(summary=summary, robust=robust, daily=dsum, market=mkt, ties=ties, counts=counts, comp_all=comp_all, comp_main=comp_main,
                spec=spec, corr=corr)


def doc_tables(smp, summary, robust, dsum, mkt, ties):
    """tables/ 下写文档用的汇总表（doc_tables.py 读）。"""
    T = {}
    T['main.csv'] = summary[summary.scope == 'main'].reset_index(drop=True)
    T['daily.csv'] = dsum.reset_index(drop=True)
    T['robust.csv'] = robust.assign(n_company_months=robust.scope.map({sc: len(x) for sc, x in smp.items()})).reset_index(drop=True)
    rows = []
    for m in MONTHS + ['all']:
        rec = {'month': m}
        for sc, x in smp.items():
            rec[f'n_{sc}'] = len(x) if m == 'all' else int((x.month == m).sum())
        rows.append(rec)
    T['sample.csv'] = pd.DataFrame(rows)
    T['market.csv'] = mkt[['month', 'hold_month', 'rm', 'rm_sample', 'rm_ew', 'n', 'n_sample', 'rf']]
    T['ties.csv'] = ties[ties.scope == 'main'].reset_index(drop=True)
    return T
