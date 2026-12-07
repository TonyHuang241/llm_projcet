"""category_divergence_cos_afd_fy2025 的主流程：算目标年度固定为 2025 的预测离散度（月 t+1、t、t−1）→ 并进主样本面板 → 表 27–29 的全部回归、
逐月截面、描述统计 → 核对 → 写输出，最后运行独立自检（口径见本目录 __init__.py 开头）。

预测表的读法和计算调用 afd.py 的 load_est、months_needed、valid_rows、to_long、latest_by_broker、summarize、finish；面板构造调用 cos_afd 的
load_upstream、build_panel；回归和逐月截面调用 cos_abvol 的 reg_row、fama_macbeth；设定和稳健性各列取 cos_outcomes、cos_afd 的定义。都只调用、不修改。"""
import json
import time

import numpy as np
import pandas as pd

from src.studies.category_divergence_cos_abvol import pipeline as CA
from src.studies.category_divergence_cos_afd import compute as KA
from src.studies.category_divergence_cos_afd import pipeline as PA
from src.studies.category_divergence_cos_outcomes import pipeline as PO
from src.studies.category_divergence_monthly import afd as A

FY = 2025  # 全部 AFD 的目标年度
CSV_KW = CA.CSV_KW
X, X3, BASE, MKT, FE5 = CA.X, CA.X3, CA.BASE, CA.MKT, CA.FE5
NEXT = KA.NEXT_VARIANTS  # 月 t+1：MAIN、V2、V3、V7 -> 列名后缀（V7 不进文档，build_panel 要用）
STATS = KA.STATS  # AFD、N、MEAN、SDF、CUT
TABLE_Y = {'T27': ('LN_AFD_NEXT', 'LN_AFD'), 'T28': ('D_LN_AFD', 'D_LN_AFD_CUR')}  # 被解释变量, “月 t 的值”那一列的被解释变量
T29_ROBUST = ('add_mkt_ent', 'add_afd_cur', 'y_v2', 'y_v3')  # cos_afd 的稳健性行（公司 + 月份 FE）


def add_months(m, k):
    return str(pd.Period(m, 'M') + k)


# ---------------------------------------------------------------- 预测离散度
def afd_at(codes, months, offset, variants, year=FY):
    """codes × months（月末 t）的每一格：月 t+offset 的预测离散度，规则取 afd.py 的 VARIANTS[v]，目标年度 = year（固定）；
    year=None 时目标年度 = 月 t+offset 所在日历年（即原口径，只用于核对）。返回 (base 表 code、month, {口径: AFD/N/MEAN/SDF/CUT/LN_AFD 表}, 预测文件清单)。"""
    tm = [add_months(m, offset) for m in months]
    win = max(A.VARIANTS[v][1]['window'] for v in variants if A.VARIANTS[v][1]['window'] != 'flow')
    est, files = A.load_est(A.months_needed(tm, win))
    lg = A.to_long(A.valid_rows(est, codes), 'EPS')
    base = pd.DataFrame([(c, m) for c in sorted(codes) for m in months], columns=['code', 'month'])
    res = {}
    for v in variants:
        s = A.VARIANTS[v][1]
        assert s['metric'] == 'EPS' and s['target'] == 'Y' and s['source'] == 'all' and s['cut'] == 'eps'  # 只换目标年度
        parts = [A.summarize(A.latest_by_broker(lg, mm, s['window'], year or int(mm[:4])), 'SEC_CD').reset_index()
                 .rename(columns={'SEC_CD': 'code'}).assign(month=m) for m, mm in zip(months, tm)]
        t = base.merge(pd.concat(parts, ignore_index=True), on=['code', 'month'], how='left', validate='1:1')
        f = A.finish(t, s['minb'], s['cut']).reset_index(drop=True)
        f['LN_AFD'] = np.log1p(f.AFD)
        res[v] = f
    return base, res, files


def afd_all(codes, months, year=FY):
    """月 t+1（MAIN、V2、V3、V7）、月 t（MAIN）、月 t−1（MAIN）三张表，列名与 cos_afd / cos_outcomes 的面板相同。"""
    base, nx, f1 = afd_at(codes, months, 1, list(NEXT), year)
    _, cu, f0 = afd_at(codes, months, 0, ['MAIN'], year)
    _, pv, fp = afd_at(codes, months, -1, ['MAIN'], year)
    a_next = base.copy()
    a_next['month_t1'] = a_next.month.map(lambda m: add_months(m, 1))
    a_next['Y_NEXT'] = year if year else a_next.month_t1.str[:4].astype(int)
    for v, suf in NEXT.items():
        for c in STATS + ('LN_AFD',):
            a_next[f'{c}_NEXT{suf}'] = nx[v][c].to_numpy()
    cur = base.assign(AFD_MAIN=cu['MAIN'].AFD.to_numpy(), LN_AFD=cu['MAIN'].LN_AFD.to_numpy(), N_CUR=cu['MAIN'].N.to_numpy(),
                      MEAN_CUR=cu['MAIN'].MEAN.to_numpy(), CUT_CUR=cu['MAIN'].CUT.to_numpy())
    prev = base.assign(AFD_PREV=pv['MAIN'].AFD.to_numpy(), LN_AFD_PREV=pv['MAIN'].LN_AFD.to_numpy())
    return a_next, cur, prev, dict(next=f1, cur=f0, prev=fp)


# ---------------------------------------------------------------- 面板
def build_panel(U, a_next, cur, prev):
    """cos_abvol 面板里月 t 的 AFD_MAIN、LN_AFD 换成新口径（列位置不变），再走 cos_afd 的 build_panel（并上月 t+1 的值、D_LN_AFD、MISS_NEXT），
    最后照 cos_outcomes 并上月 t−1 的值和 D_LN_AFD_CUR。"""
    U = U.copy()
    m = U[['code', 'month']].merge(cur, on=['code', 'month'], how='left', validate='1:1')
    for c in ('AFD_MAIN', 'LN_AFD'):
        U[c] = m[c].to_numpy()
    for c in ('N_CUR', 'MEAN_CUR', 'CUT_CUR'):
        U[c] = m[c].to_numpy()
    P = PA.build_panel(U, a_next)
    P = P.merge(prev, on=['code', 'month'], how='left', validate='1:1')
    P['D_LN_AFD_CUR'] = P.LN_AFD - P.LN_AFD_PREV
    return P


# ---------------------------------------------------------------- 回归
def table_columns(P, P5):
    """[(表, 列号, 列标识, 说明, 样本, 被解释变量, 解释变量, 控制变量, 固定效应)]，表 27、28 各 9 列，表 29 共 6 列，表 35 第 (4) 列
    （控制变量里有 LN_AFD 的那一列；表 35 其余各列不含 AFD，不重跑）。"""
    data = {'P5': P5, 'P': P, 'noQ1': P5[P5.month >= '2024-04'], 'nodec': P5[P5.month != PO.DROP_DEC]}  # 同 cos_outcomes.robust
    cols = []
    for tb, (y, ycur) in TABLE_Y.items():
        i = 0
        for no, (fe, ctrl) in PO.SPECS.items():
            i += 1
            cols.append((tb, i, f'spec{no}', PO.SPEC_NOTE[no], P5, y, X, ctrl, fe))
        for key, lab, dk, x, yy, ctrl in PO.ROBUST_CASES[1:]:
            i += 1
            cols.append((tb, i, key, lab, data[dk], ycur if yy == 'cur' else y, x, ctrl, FE5))
    for i, no in enumerate((4, 6), 1):
        fe, ctrl = PA.SPECS[no]
        cols.append(('T29', i, f'cos_afd_spec{no}', PA.SPEC_NOTE[no], P5, PA.Y, X, ctrl, fe))
    rc = {c[0]: c for c in PA.ROBUST_CASES}
    for i, key in enumerate(T29_ROBUST, 3):
        _, lab, dk, x, y, ctrl = rc[key]
        assert dk == 'P5'
        cols.append(('T29', i, key, lab, P5, y, x, ctrl, FE5))
    fe, ctrl = CA.SPECS[4]  # 表 35 第 (4) 列 = cos_abvol 的设定④：AB_CUR ~ CD + 基础控制变量 + LN_AFD + ENT_POOL，月份 + 行业 FE
    assert 'LN_AFD' in ctrl
    cols.append(('T35', 4, 'cos_abvol_spec4', '设定③ + 当月预测离散度 LN_AFD + 大类分散度 ENT_POOL（被解释变量当月异常成交额 AB_CUR）',
                 P5, CA.Y, X, ctrl, fe))
    return cols


def regress(P, P5):
    rows, terms = [], []
    for tb, col, key, lab, d, y, x, ctrl, fe in table_columns(P, P5):
        r, tt, _ = CA.reg_row(d, y, x, ctrl, fe, table=tb, col=col, case=key, case_name=lab)
        r['fe_list'] = '+'.join(fe)
        r['controls_list'] = '+'.join(ctrl)
        rows.append(r)
        for t in tt:
            terms.append(dict(table=tb, col=col, case=key, y=y, term=t['X'], coef=t['coef'], se=t['se'], t=t['t'], p=t['p'], n=t['n']))
    return pd.DataFrame(rows), pd.DataFrame(terms)


def fama_macbeth(P5):
    return pd.concat([CA.fama_macbeth(P5, 3, X, y) for y in ('LN_AFD_NEXT', 'D_LN_AFD')], ignore_index=True)


# ---------------------------------------------------------------- 描述统计
DESC_VARS = ['LN_AFD_NEXT', 'LN_AFD', 'D_LN_AFD', 'LN_AFD_NEXT_V2', 'LN_AFD_NEXT_V3', 'LN_AFD_NEXT_V7', 'LN_AFD_PREV', 'D_LN_AFD_CUR',
             'AFD_NEXT', 'AFD_MAIN', 'AFD_PREV', 'N_NEXT', 'MEAN_NEXT', 'N_CUR', 'MEAN_CUR']
CORR_PAIRS = [(X, 'LN_AFD_NEXT'), (X, 'LN_AFD'), ('LN_AFD_NEXT', 'LN_AFD'), (X, 'D_LN_AFD'), ('LN_AFD', 'LN_AFD_PREV')]


def describe(P5):
    rows = []
    for var in DESC_VARS:
        for group, g in [('全部', P5)] + list(P5.groupby('month', sort=True)):
            v = g[var].astype(float)
            n_base, v = len(v), v.dropna()
            q = v.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_numpy()
            rows.append(dict(variable=var, group=group, n_base=n_base, n=len(v), mean=v.mean(), sd=v.std(ddof=1), min=v.min(), p01=q[0],
                             p05=q[1], p25=q[2], p50=q[3], p75=q[4], p95=q[5], p99=q[6], max=v.max(), skew=v.skew()))
    return pd.DataFrame(rows)


def corr(P5):
    rows = []
    for a, b in CORR_PAIRS:
        mon = []
        for group, g in [('全部', P5)] + list(P5.groupby('month', sort=True)):
            d = g[[a, b]].astype(float).dropna()
            r = dict(var1=a, var2=b, group=group, n=len(d), pearson=float(d[a].corr(d[b])), spearman=float(d[a].rank().corr(d[b].rank())))
            rows.append(r)
            if group != '全部':
                mon.append(r)
        mm = pd.DataFrame(mon)
        rows.append(dict(var1=a, var2=b, group='逐月平均', n=int(mm.n.sum()), pearson=mm.pearson.mean(), spearman=mm.spearman.mean()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 核对
def n_diff(a, b):
    """逐格比较（== 比较，两边都缺失算相同），返回不同的格数。"""
    a, b = pd.Series(a).reset_index(drop=True), pd.Series(b).reset_index(drop=True)
    return int((~((a == b) | (a.isna() & b.isna()))).sum())


def link_checks(P, codes, months, U, afd_up, old_afd, old_out):
    out = {}
    # 一 同一函数换回原口径（目标年度 = 该月所在日历年）：与现有研究的输出逐格相同，说明本研究只改了目标年度
    a0, c0, p0 = afd_all(codes, months, year=None)[:3]
    j = old_afd[['code', 'month']].merge(a0, on=['code', 'month'], how='left', validate='1:1')
    cols = ['Y_NEXT'] + [f'{c}_NEXT{s}' for s in NEXT.values() for c in STATS + ('LN_AFD',)]
    out['old_rule_next_vs_cos_afd'] = {c: n_diff(j[c], old_afd[c]) for c in cols}
    u = afd_up[['code', 'month', 'AFD_MAIN', 'N_MAIN', 'MEAN_MAIN', 'CUT_MAIN']].merge(c0, on=['code', 'month'], how='left', validate='1:1')
    out['old_rule_cur_vs_monthly_afd'] = dict(n_cells=len(u), AFD=n_diff(u.AFD_MAIN_x, u.AFD_MAIN_y), N=n_diff(u.N_MAIN, u.N_CUR),
                                              MEAN=n_diff(u.MEAN_MAIN, u.MEAN_CUR), CUT=n_diff(u.CUT_MAIN, u.CUT_CUR))
    k = U[['code', 'month', 'AFD_MAIN', 'LN_AFD']].merge(c0, on=['code', 'month'], how='left', validate='1:1')
    out['old_rule_cur_vs_cos_abvol_panel'] = dict(n_cells=len(k), AFD_MAIN=n_diff(k.AFD_MAIN_x, k.AFD_MAIN_y), LN_AFD=n_diff(k.LN_AFD_x, k.LN_AFD_y))
    q = old_out[['code', 'month', 'AFD_PREV', 'LN_AFD_PREV']].merge(p0, on=['code', 'month'], how='left', validate='1:1')
    out['old_rule_prev_vs_cos_outcomes'] = dict(n_cells=len(q), AFD_PREV=n_diff(q.AFD_PREV_x, q.AFD_PREV_y),
                                                LN_AFD_PREV=n_diff(q.LN_AFD_PREV_x, q.LN_AFD_PREV_y))
    # 二 月 t = 2024-12：原口径的月 t+1（2025-01）目标年度本来就是 2025，新口径应逐格相同
    dec = P[P.month == PO.DROP_DEC][['stock_code', 'month'] + cols].merge(old_afd[['stock_code', 'month'] + cols], on=['stock_code', 'month'],
                                                                        how='left', validate='1:1', suffixes=('', '_old'))
    out['dec_next_vs_cos_afd'] = dict(n_rows=len(dec), n_main_rows=int((P[P.month == PO.DROP_DEC].in_main).sum()),
                                      n_defined=int(dec.AFD_NEXT.notna().sum()), **{c: n_diff(dec[c], dec[f'{c}_old']) for c in cols})
    # 三 除 AFD 外的变量：与 cos_outcomes 面板逐格相同（行序也相同）
    same_order = bool((P.stock_code.to_numpy() == old_out.stock_code.to_numpy()).all() and (P.month.to_numpy() == old_out.month.to_numpy()).all()) \
        if len(P) == len(old_out) else False
    stat_cols = {f'{s}_NEXT{suf}' for s in STATS for suf in NEXT.values()}
    afd_like = [c for c in P.columns if 'AFD' in c or c in stat_cols
                or c in ('MISS_NEXT', 'Y_NEXT', 'N_CUR', 'MEAN_CUR', 'CUT_CUR')]
    common = [c for c in P.columns if c in old_out.columns and c not in afd_like]
    reg_vars = [X, X3] + BASE + MKT + ['ENT_POOL', 'sw', 'stock_code', 'month', 'in_main']
    diffs = {c: n_diff(P[c], old_out[c]) for c in common} if same_order else {}
    out['non_afd_vs_cos_outcomes'] = dict(n_rows=len(P), same_row_order=same_order, n_columns_compared=len(common),
                                          regression_vars={c: diffs.get(c, -1) for c in reg_vars},
                                          n_columns_not_identical=sum(v != 0 for v in diffs.values()),
                                          columns_not_identical=[c for c, v in diffs.items() if v != 0])
    out['target_year_counts'] = {str(k): int(v) for k, v in P.Y_NEXT.value_counts().items()}
    out['all_ok'] = bool(all(v == 0 for v in out['old_rule_next_vs_cos_afd'].values())
                         and all(v == 0 for k, v in out['old_rule_cur_vs_monthly_afd'].items() if k != 'n_cells')
                         and all(v == 0 for k, v in out['old_rule_cur_vs_cos_abvol_panel'].items() if k != 'n_cells')
                         and all(v == 0 for k, v in out['old_rule_prev_vs_cos_outcomes'].items() if k != 'n_cells')
                         and all(out['dec_next_vs_cos_afd'][c] == 0 for c in cols)
                         and same_order and out['non_afd_vs_cos_outcomes']['n_columns_not_identical'] == 0
                         and all(v == 0 for v in out['non_afd_vs_cos_outcomes']['regression_vars'].values()))
    return out


# ---------------------------------------------------------------- 输出说明
FILES = {
    'panel.parquet': 'cos_abvol 面板（2962 个 CD_S 有定义的公司月）+ 新口径的 AFD 列：AFD_NEXT{,_V2,_V3,_V7}、N_/MEAN_/SDF_/CUT_NEXT*、LN_AFD_NEXT*（月 t+1）；'
                     'AFD_MAIN、LN_AFD、N_CUR、MEAN_CUR、CUT_CUR（月 t，替换原口径）；AFD_PREV、LN_AFD_PREV（月 t−1）；D_LN_AFD、D_LN_AFD_CUR、MISS_NEXT、'
                     'Y_NEXT（目标年度，全为 2025）。in_main = 主样本。',
    'reg.csv': '表 27–29 和表 35 第 (4) 列每列一行：table、col（列号）、case、case_name、y、x、fe、controls、coef、se、t、p（CD 的，已标准化）、n、n_clusters、n_singletons、r2、adj_r2 等。',
    'reg_terms.csv': '表 27–29 和表 35 第 (4) 列每列的全部系数（含 CD 和每个控制变量；控制变量为原始单位）：table、col、case、y、term、coef、se、t、p、n。',
    'fm.csv': '逐月截面（设定③去掉月份固定效应），被解释变量 LN_AFD_NEXT 和 D_LN_AFD；每月一行，最后一行是 12 个月系数的均值和 t 值。',
    'desc_vars.csv': '主样本上各 AFD 变量的分布（全部、逐月）：n、mean、sd、min、分位数、max、skew。',
    'desc_corr.csv': '主样本上变量对的 Pearson 和秩相关（全部、逐月、逐月平均）。',
    'selfcheck.csv': '独立自检的逐项结果（selfcheck.py）。',
    'manifest.json': '参数、预测文件、核对结果 link_checks、自检汇总 selfcheck。',
}


def write_readme(out):
    lines = ['category_divergence_cos_afd_fy2025 输出说明（运行时自动生成）', '',
             '试算：汇总文档表 27–29 的回归重跑，所有预测离散度 AFD（月 t+1、t、t−1）的目标年度固定为 2025 财年；其余口径与 cos_afd / cos_outcomes 相同。',
             '口径见 src/studies/category_divergence_cos_afd_fy2025/__init__.py 开头。', '', '文件：']
    lines += [f'  {k}：{v}' for k, v in FILES.items()]
    (out / '说明.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples
    from src.config import study_dir
    from src.studies.category_divergence_cos_afd_fy2025 import selfcheck
    t0 = time.perf_counter()
    up, U, afd_up = KA.load_upstream(sample, version)
    old_afd = pd.read_parquet(study_dir('category_divergence_cos_afd', sample, version) / 'panel.parquet')
    old_out = pd.read_parquet(study_dir('category_divergence_cos_outcomes', sample, version) / 'panel.parquet')
    codes, months = sorted(afd_up.code.unique()), sorted(afd_up.month.unique())
    a_next, cur, prev, files = afd_all(codes, months)
    P = build_panel(U, a_next, cur, prev)
    P5 = P[P.in_main].reset_index(drop=True)
    print(f'面板 {len(P)} 行、主样本 {len(P5)} 行；目标年度 {FY}（{time.perf_counter() - t0:.1f} 秒）')
    res = {}
    res['reg'], res['reg_terms'] = regress(P, P5)
    res['fm'] = fama_macbeth(P5)
    res['desc_vars'] = describe(P5)
    res['desc_corr'] = corr(P5)
    link = link_checks(P, codes, months, U, afd_up, old_afd, old_out)
    print(f'核对 all_ok = {link["all_ok"]}（{time.perf_counter() - t0:.1f} 秒）')
    if not link['all_ok']:
        print(json.dumps(link, ensure_ascii=False, default=str)[:3000])

    out.mkdir(parents=True, exist_ok=True)
    P.to_parquet(out / 'panel.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    man = dict(study='category_divergence_cos_afd_fy2025', sample=sample, version=version,
               upstream=dict(panel=str((up / 'panel.parquet').as_posix()), afd_monthly='category_divergence_monthly/<样本>_<版本>/afd.parquet（核对用）',
                             cos_afd='category_divergence_cos_afd/<样本>_<版本>/panel.parquet（核对用）',
                             cos_outcomes='category_divergence_cos_outcomes/<样本>_<版本>/panel.parquet（核对用）', forecasts='src.config.EST_DIR'),
               runtime_seconds=round(time.perf_counter() - t0, 1), est_files=files, n_panel=len(P), n_main=len(P5),
               n_main_defined={v: int(P5[v].notna().sum()) for v in DESC_VARS},
               params=dict(target_year=FY, indicator=X, indicator_robust_b3=X3, base_controls=BASE, cur_market_vars=MKT,
                           afd_variants={k: dict(A.VARIANTS[k][1], target=FY, label=A.VARIANTS[k][0], suffix=f'_NEXT{s}') for k, s in NEXT.items()},
                           columns=[dict(table=c[0], col=c[1], case=c[2], label=c[3], y=c[5], x=c[6], controls=c[7], fe=c[8])
                                    for c in table_columns(P, P5)], fm_spec=3),
               link_checks=link, files=FILES)
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    samples.write_manifest(out, **man)
    selfcheck.main(out)
    write_readme(out)
    print(f'输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return res
