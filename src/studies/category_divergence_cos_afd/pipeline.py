"""category_divergence_cos_afd 的主流程：建面板（cos_abvol 面板 + 月 t+1 的预测离散度）、做全部回归和描述统计、固定效应解释力、
写输出和说明，最后运行独立自检（口径见本目录 __init__.py 开头）。

回归 reg_row、逐月截面 fama_macbeth、固定效应解释力 fe_r2 从 category_divergence_cos_abvol.pipeline import，只调用、不修改。"""
import io
import json
import time

import numpy as np
import pandas as pd

from src.studies.category_divergence_cos_abvol import pipeline as CA
from src.studies.category_divergence_cos_afd import compute as K
from src.studies.category_divergence_cos_afd import docs

CSV_KW = CA.CSV_KW
X = CA.X  # CD_S_B5：主口径（至少 5 份图非空入选研报）
X3 = CA.X3  # CD_S：稳健性至少 3 份
JS5 = CA.JS5
Y = 'LN_AFD_NEXT'  # 被解释变量：ln(1 + 下月预测离散度)
CUR = 'LN_AFD'  # 当月预测离散度 ln(1 + AFD_MAIN)，月 t（沿用 cos_abvol 面板）
DY = 'D_LN_AFD'  # LN_AFD_NEXT − LN_AFD
BASE = CA.BASE  # LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN
MKT = CA.MKT  # LN_TURN_CUR、RET_SD_CUR、RET_CUR、ABS_RET_CUR
FE5 = CA.FE5  # 公司 + 月份
SPECS = {1: (['month'], []),
         2: (['month'], BASE),
         3: (['month', 'sw'], BASE),
         4: (['month', 'sw'], BASE + MKT + ['ENT_POOL']),
         5: (FE5, BASE),
         6: (['month', 'sw'], BASE + [CUR])}
assert CA.SPECS[3] == SPECS[3]  # 逐月截面直接用 cos_abvol 的 fama_macbeth（它取 cos_abvol 的设定③，与本研究的③相同）
SPEC_NOTE = {4: '设定③ + 当月市场变量 + 大类分散度', 5: '公司 + 月份固定效应（稳健性各行的口径）',
             6: '设定③ + 当月预测离散度 LN_AFD（被解释变量滞后一期）'}
DROP_DEC = '2024-12'  # 月末为 2024-12 时下月是 2025-01，目标年度换成 2025
NAMES = {'LN_AFD_NEXT': 'ln(1+下月预测离散度)', 'AFD_NEXT': '下月预测离散度（原值）', 'N_NEXT': '下月预测离散度所用券商数',
         'MEAN_NEXT': '下月 EPS 预测均值（元）', 'LN_AFD_NEXT_V2': 'ln(1+下月预测离散度)，窗口 180 天',
         'LN_AFD_NEXT_V3': 'ln(1+下月预测离散度)，只用下月当月发布的预测', 'LN_AFD_NEXT_V7': 'ln(1+下月预测离散度)，至少 3 家券商',
         'LN_AFD': 'ln(1+当月预测离散度)', 'AFD_MAIN': '当月预测离散度（原值）', 'D_LN_AFD': '预测离散度的变化 LN_AFD_NEXT − LN_AFD',
         'ENT_POOL': '大类分散度'}


def vname(v):
    return NAMES.get(v, CA.vname(v))


def reg_row(d, y, x, ctrl, fe, **meta):
    r, terms, s = CA.reg_row(d, y, x, ctrl, fe, **meta)
    r['x_name'] = vname(x)
    r['y_name'] = vname(y)
    r['controls'] = '、'.join(vname(c) for c in ctrl) or '无'
    return r, terms, s


# ---------------------------------------------------------------- 面板
def build_panel(U, a_next):
    keep = ['code', 'month', 'month_t1', 'Y_NEXT'] + [f'{c}_NEXT{s}' for s in K.NEXT_VARIANTS.values() for c in K.STATS + ('LN_AFD',)]
    P = U.merge(a_next[keep], on=['code', 'month'], how='left', validate='1:1')
    P[DY] = P[Y] - P[CUR]
    P['MISS_NEXT'] = np.select([P.AFD_NEXT.notna(), P.N_NEXT < 2, P.CUT_NEXT == 1], ['defined', 'brokers_lt2', 'mean_cut'], 'other')
    return P


def main_sample(P):
    return P[P.in_main].reset_index(drop=True)


# ---------------------------------------------------------------- 回归
def main_regs(P5):
    rows, ctrl_rows = [], []
    for no, (fe, ctrl) in SPECS.items():
        r, terms, _ = reg_row(P5, Y, X, ctrl, fe, spec=no)
        r['note'] = SPEC_NOTE.get(no, '')
        rows.append(r)
        if no in (3, 4, 5, 6):
            for t in terms:
                ctrl_rows.append(dict(x=X, x_name=vname(X), spec=no, term=t['X'], term_name=vname(t['X']),
                                      coef=t['coef'], se=t['se'], t=t['t'], p=t['p'], n=t['n']))
    return pd.DataFrame(rows), pd.DataFrame(ctrl_rows)


def compare_js(P5):
    """主样本上 CD_S_B5 和 JS_S_B5 各跑设定③、⑤、⑥（只作参考）。"""
    rows = []
    for x in (X, JS5):
        for no in (3, 5, 6):
            fe, ctrl = SPECS[no]
            rows.append(reg_row(P5, Y, x, ctrl, fe, spec=no)[0])
    return pd.DataFrame(rows)


def fama_macbeth(P5):
    g = CA.fama_macbeth(P5, 3, X, Y)
    g['x_name'] = vname(X)
    g['y_name'] = vname(Y)
    return g


ROBUST_CASES = [  # (编号, 说明, 样本, 解释变量, 被解释变量, 控制变量)；全部用设定⑤的固定效应（公司 + 月份）
    ('main', '主设定（同 reg.csv 的设定⑤）', 'P5', X, Y, BASE),
    ('B3', '至少 3 份研报（CD_S 有定义的全部公司月，解释变量 CD_S）', 'P', X3, Y, BASE),
    ('noQ1', '去掉 2024 年 1–3 月末', 'noQ1', X, Y, BASE),
    ('drop_dec', '去掉月末为 2024-12 的公司月（下月 2025-01 的目标年度为 2025）', 'nodec', X, Y, BASE),
    ('no_ctrl', '不加控制变量（只有公司 + 月份固定效应）', 'P5', X, Y, []),
    ('add_mkt_ent', '⑤ + 当月市场变量和大类分散度（④ 多出来的 LN_TURN_CUR、RET_SD_CUR、RET_CUR、ABS_RET_CUR、ENT_POOL）', 'P5', X, Y,
     BASE + MKT + ['ENT_POOL']),
    ('add_afd_cur', '⑤ + 当月预测离散度 LN_AFD', 'P5', X, Y, BASE + [CUR]),
    ('y_cur', '被解释变量换成当月预测离散度 LN_AFD（同期关系）', 'P5', X, CUR, BASE),
    ('y_v2', '被解释变量换成窗口 180 天的下月预测离散度 LN_AFD_NEXT_V2', 'P5', X, 'LN_AFD_NEXT_V2', BASE),
    ('y_v3', '被解释变量换成只用下月当月新发布预测算的离散度 LN_AFD_NEXT_V3', 'P5', X, 'LN_AFD_NEXT_V3', BASE),
    ('y_v7', '被解释变量换成至少 3 家券商的下月预测离散度 LN_AFD_NEXT_V7', 'P5', X, 'LN_AFD_NEXT_V7', BASE),
    ('y_change', '被解释变量换成预测离散度的变化 D_LN_AFD = LN_AFD_NEXT − LN_AFD', 'P5', X, DY, BASE),
]


def robust(P, P5):
    data = {'P5': P5, 'P': P, 'noQ1': P5[P5.month >= '2024-04'], 'nodec': P5[P5.month != DROP_DEC]}
    rows = []
    for i, (key, lab, dk, x, y, ctrl) in enumerate(ROBUST_CASES, 1):
        rows.append(reg_row(data[dk], y, x, ctrl, FE5, no=i, case=key, case_name=lab, spec=5)[0])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 描述统计
DESC_VARS = ['LN_AFD_NEXT', 'AFD_NEXT', 'N_NEXT', 'MEAN_NEXT', 'CD_S_B5', 'LN_AFD', 'AFD_MAIN', 'D_LN_AFD',
             'LN_AFD_NEXT_V2', 'LN_AFD_NEXT_V3', 'LN_AFD_NEXT_V7', 'JS_S_B5']
CORR_PAIRS = [('CD_S_B5', 'LN_AFD_NEXT'), ('CD_S_B5', 'LN_AFD'), ('LN_AFD_NEXT', 'LN_AFD'), ('CD_S_B5', 'D_LN_AFD')]


def describe(P5):
    """主样本上各变量的分布（全部、逐月；n = 有定义个数）；AFD_NEXT 行另给缺失原因计数。"""
    rows = []
    for var in DESC_VARS:
        for group, g in [('全部', P5)] + list(P5.groupby('month', sort=True)):
            v = g[var].astype(float)
            n_base = len(v)
            v = v.dropna()
            q = v.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_numpy()
            r = dict(variable=var, name=vname(var), group=group, n_base=n_base, n=len(v), mean=v.mean(), sd=v.std(ddof=1), min=v.min(),
                     p01=q[0], p05=q[1], p25=q[2], p50=q[3], p75=q[4], p95=q[5], p99=q[6], max=v.max(), skew=v.skew(),
                     n_miss_brokers_lt2=np.nan, n_miss_mean_cut=np.nan)
            if var == 'AFD_NEXT':
                r.update(n_miss_brokers_lt2=int((g.MISS_NEXT == 'brokers_lt2').sum()), n_miss_mean_cut=int((g.MISS_NEXT == 'mean_cut').sum()))
            rows.append(r)
    return pd.DataFrame(rows)


def corr(P5):
    """两者都有定义的观测上的 Pearson 和秩相关（x.rank().corr(y.rank())）；全部、逐月、逐月平均。"""
    rows = []
    for a, b in CORR_PAIRS:
        mon = []
        for group, g in [('全部', P5)] + list(P5.groupby('month', sort=True)):
            d = g[[a, b]].astype(float).dropna()
            r = dict(var1=a, var1_name=vname(a), var2=b, var2_name=vname(b), group=group, n=len(d),
                     pearson=float(d[a].corr(d[b])), spearman=float(d[a].rank().corr(d[b].rank())))
            rows.append(r)
            if group != '全部':
                mon.append(r)
        mm = pd.DataFrame(mon)
        rows.append(dict(var1=a, var1_name=vname(a), var2=b, var2_name=vname(b), group='逐月平均', n=int(mm.n.sum()),
                         pearson=mm.pearson.mean(), spearman=mm.spearman.mean()))
    return pd.DataFrame(rows)


def sample_steps(P, P5, res):
    base = [Y, X] + BASE + ['sw']
    miss = P5[P5[Y].isna()]
    rows = [('1 上游 cos_abvol 面板（CD_S 有定义的公司月，月末 2024-01 至 2024-12）', len(P)),
            ('2 其中 CD_S_B5 有定义（图非空入选研报 ≥ 5 份）= 主样本', len(P5)),
            ('3 主样本的公司数', int(P5.stock_code.nunique())),
            ('4 主样本中下月预测离散度 AFD_NEXT 有定义', int(P5[Y].notna().sum())),
            ('5 主样本中 AFD_NEXT 缺失', len(miss)),
            ('6 其中 券商不足 2 家（N_NEXT < 2）', int((miss.MISS_NEXT == 'brokers_lt2').sum())),
            ('7 其中 6 里 N_NEXT = 0（窗口内没有任何券商对目标年度的 EPS 预测）', int((miss.N_NEXT == 0).sum())),
            ('8 其中 6 里 N_NEXT = 1', int((miss.N_NEXT == 1).sum())),
            ('9 其中 券商 ≥ 2 家但 |预测均值| < 0.10 元被剔除', int((miss.MISS_NEXT == 'mean_cut').sum())),
            ('10 其中 其他原因（应为 0）', int((miss.MISS_NEXT == 'other').sum())),
            ('11 主样本中月末 t = 2024-12（下月 2025-01，目标年度 2025）的公司月', int((P5.month == DROP_DEC).sum())),
            ('12 11 中 AFD_NEXT 有定义', int(((P5.month == DROP_DEC) & P5[Y].notna()).sum())),
            ('13 主样本中当月预测离散度 LN_AFD 有定义', int(P5[CUR].notna().sum())),
            ('14 主样本中 LN_AFD_NEXT 与 LN_AFD 都有定义（稳健性第 12 行 y_change 的被解释变量有定义）', int(P5[DY].notna().sum())),
            ('15 主样本中 LN_AFD_NEXT、CD_S_B5、基础控制变量、行业都有定义（设定②③⑤的回归样本，剔除单例前）', int(P5[base].notna().all(axis=1).sum())),
            ('16 15 且当月市场变量和 ENT_POOL 有定义（设定④，剔除单例前）', int(P5[base + MKT + ['ENT_POOL']].notna().all(axis=1).sum())),
            ('17 15 且 LN_AFD 有定义（设定⑥，剔除单例前）', int(P5[base + [CUR]].notna().all(axis=1).sum())),
            ('18 主样本中 LN_AFD_NEXT_V2（窗口 180 天）有定义', int(P5.LN_AFD_NEXT_V2.notna().sum())),
            ('19 主样本中 LN_AFD_NEXT_V3（只用下月当月发布）有定义', int(P5.LN_AFD_NEXT_V3.notna().sum())),
            ('20 主样本中 LN_AFD_NEXT_V7（至少 3 家券商）有定义', int(P5.LN_AFD_NEXT_V7.notna().sum())),
            ('21 至少 3 份面板（CD_S 有定义）中 AFD_NEXT 有定义', int(P[Y].notna().sum()))]
    i = len(rows) + 1
    for _, r in res['reg'].iterrows():
        rows.append((f'{i} 最终观测数：reg.csv 设定{int(r.spec)}（剔除单例 {int(r.n_singletons)} 个后）', int(r.n)))
        i += 1
    for _, r in res['robust'].iterrows():
        rows.append((f'{i} 最终观测数：稳健性第 {int(r.no)} 行 {r.case}（剔除单例 {int(r.n_singletons)} 个后）', int(r.n)))
        i += 1
    for _, r in res['compare_js'].iterrows():
        rows.append((f'{i} 最终观测数：compare_js {r.x} 设定{int(r.spec)}（剔除单例 {int(r.n_singletons)} 个后）', int(r.n)))
        i += 1
    rows.append((f'{i} 最终观测数：fm.csv 逐月截面（设定③）12 个月合计', int(res['fm'].iloc[-1].n)))
    i += 1
    for _, r in res['fe_r2'][res['fe_r2'].row == 1].iterrows():
        rows.append((f'{i} 最终观测数：fe_r2 {r["sample"]} {r.firms}（不剔除单例）', int(r.n)))
        i += 1
    return pd.DataFrame(rows, columns=['step', 'n'])


# ---------------------------------------------------------------- 衔接核对
def link_checks(P, P5, res, link_rows, link_info, up):
    out = {}
    out['afd_next_vs_monthly_afd'] = dict(n_cells=link_info[0], n_codes=link_info[1], months_t1=link_info[2], rows=link_rows,
                                          n_not_identical=int(sum(r['n_not_identical'] for r in link_rows)))
    out['month_t1_equals_panel_month_next'] = bool((P.month_t1 == P.month_next).all())
    out['target_year_counts_panel'] = {str(k): int(v) for k, v in P.Y_NEXT.value_counts().sort_index().items()}
    out['ln_afd_equals_log1p_afd_main_max_abs_diff'] = float((P[CUR] - np.log1p(P.AFD_MAIN)).abs().max())
    out['ln_afd_next_equals_log1p'] = bool(np.array_equal(P[Y].to_numpy(), np.log1p(P.AFD_NEXT).to_numpy(), equal_nan=True))
    out['n_miss_other'] = int((P.MISS_NEXT == 'other').sum())
    reg, cmp, rob = res['reg'], res['compare_js'], res['robust']
    out['compare_js_cd_rows_equal_reg'] = [dict(spec=int(r.spec), coef=r.coef, coef_reg=float(reg[reg.spec == r.spec].coef.iloc[0]))
                                           for _, r in cmp[cmp.x == X].iterrows()]
    m5 = reg[reg.spec == 5].iloc[0]
    out['robust_main_equals_reg_spec5'] = dict(coef=float(rob.coef.iloc[0]), coef_reg=float(m5.coef), n=int(rob.n.iloc[0]), n_reg=int(m5.n))
    fe = {}
    for f in ('fe_r2', 'fe_r2_decomp'):
        mine = res[f]
        old = pd.read_csv(up / f'{f}.csv', encoding='utf-8-sig')
        new = pd.read_csv(io.StringIO(mine.to_csv(index=False)))
        fe[f] = dict(same_shape=old.shape == new.shape, same_columns=list(old.columns) == list(new.columns),
                     n_cells_not_identical=int((~((old == new) | (old.isna() & new.isna()))).to_numpy().sum()) if old.shape == new.shape else -1)
    out['fe_r2_equals_cos_abvol'] = fe
    out['all_ok'] = bool(out['afd_next_vs_monthly_afd']['n_not_identical'] == 0 and out['month_t1_equals_panel_month_next']
                         and out['ln_afd_equals_log1p_afd_main_max_abs_diff'] < 1e-12 and out['ln_afd_next_equals_log1p']
                         and out['n_miss_other'] == 0
                         and all(r['coef'] == r['coef_reg'] for r in out['compare_js_cd_rows_equal_reg'])
                         and out['robust_main_equals_reg_spec5']['coef'] == out['robust_main_equals_reg_spec5']['coef_reg']
                         and out['robust_main_equals_reg_spec5']['n'] == out['robust_main_equals_reg_spec5']['n_reg']
                         and all(v['same_shape'] and v['same_columns'] and v['n_cells_not_identical'] == 0 for v in fe.values()))
    return out


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples
    from src.studies.category_divergence_cos_afd import selfcheck
    t0 = time.perf_counter()
    up, U, afd_up = K.load_upstream(sample, version)
    codes, months = sorted(afd_up.code.unique()), sorted(afd_up.month.unique())
    if not set(U.code) <= set(codes) or sorted(U.month.unique()) != months:
        raise SystemExit('cos_abvol 面板的公司或月份不在月度研究 afd.parquet 的范围内')
    a_next, files = K.afd_next(codes, months)
    link_rows, *link_info = K.link_monthly(a_next, afd_up)
    print(f'上游面板 {len(U)} 行；月 t+1 预测离散度 {len(a_next)} 格（{len(codes)} 家 × {len(months)} 个月），'
          f'与月度研究 afd.parquet 衔接 {link_info[0]} 格、不同 {sum(r["n_not_identical"] for r in link_rows)} 处（{time.perf_counter() - t0:.1f} 秒）')
    P = build_panel(U, a_next)
    P5 = main_sample(P)
    res = {}
    res['reg'], res['reg_controls'] = main_regs(P5)
    res['compare_js'] = compare_js(P5)
    res['fm'] = fama_macbeth(P5)
    res['robust'] = robust(P, P5)
    res['fe_r2'], res['fe_r2_decomp'] = CA.fe_r2(P)
    res['desc_vars'] = describe(P5)
    res['desc_corr'] = corr(P5)
    res['sample_steps'] = sample_steps(P, P5, res)
    link = link_checks(P, P5, res, link_rows, link_info, up)
    if not link['all_ok']:
        print(f'警告：衔接核对有不一致，见 manifest.json 的 link_checks：{json.dumps(link, ensure_ascii=False, default=str)[:2000]}')

    out.mkdir(parents=True, exist_ok=True)
    P.to_parquet(out / 'panel.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    secs = round(time.perf_counter() - t0, 1)
    man = dict(study='category_divergence_cos_afd', sample=sample, version=version,
               upstream=dict(panel=str((up / 'panel.parquet').as_posix()),
                             afd_monthly='category_divergence_monthly/<样本>_<版本>/afd.parquet（衔接核对）',
                             forecasts='src.config.EST_DIR（分析师盈利预测，按发布月分文件）'),
               runtime_seconds=secs, est_files=files, n_panel=len(P), n_main=len(P5), n_main_firms=int(P5.stock_code.nunique()),
               n_main_y_defined=int(P5[Y].notna().sum()), sample_steps=res['sample_steps'].to_dict('records'), link_checks=link,
               params=dict(indicator=X, indicator_robust_b3=X3, y=Y, y_rule='ln(1 + AFD_NEXT)；AFD_NEXT = afd.py 主口径 MAIN 用在月 t+1 上',
                           afd_variants={k: dict(K.A.VARIANTS[k][1], label=K.A.VARIANTS[k][0], suffix=f'_NEXT{s}')
                                         for k, s in K.NEXT_VARIANTS.items()},
                           target_year='月 t+1 所在日历年（t = 2024-12 时为 2025，其余 2024）', base_controls=BASE, cur_market_vars=MKT,
                           specs={k: dict(fe=v[0], controls=v[1]) for k, v in SPECS.items()}, robust_fe=FE5,
                           robust_cases=[dict(row=i, case=c[0], y=c[4], x=c[3], controls=c[5]) for i, c in enumerate(ROBUST_CASES, 1)],
                           fm_spec=3, drop_month=DROP_DEC),
               notes=docs.NOTES, files=docs.FILES)
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    samples.write_manifest(out, **man)
    selfcheck.main(out)
    docs.write_readme(out)
    print(f'输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return res
