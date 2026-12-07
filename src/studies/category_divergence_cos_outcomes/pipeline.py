"""category_divergence_cos_outcomes 的主流程：建日度因子、建面板（cos_afd 的面板构造 + 收益类变量 + 预测调整背离度 + 预测离散度的变化）、七个被解释变量 × 设定①–④、
稳健性、替代口径、逐月截面、固定效应解释力、描述统计、写输出和说明，最后运行独立自检（口径见本目录 __init__.py 开头）。

面板构造、下月预测离散度从 category_divergence_cos_afd import（compute.load_upstream、compute.afd_next、pipeline.build_panel）；
回归 reg_row、逐月截面 fama_macbeth、固定效应解释力 fe_r2 从 category_divergence_cos_abvol.pipeline import；都只调用、不修改。"""
import io
import json
import time

import numpy as np
import pandas as pd

from src.studies.category_divergence_cos_abvol import pipeline as CA
from src.studies.category_divergence_cos_afd import compute as KA
from src.studies.category_divergence_cos_afd import pipeline as PA
from src.studies.category_divergence_cos_outcomes import docs
from src.studies.category_divergence_cos_outcomes import factors as FA
from src.studies.category_divergence_cos_outcomes import outcomes as O

CSV_KW = CA.CSV_KW
X, X3 = CA.X, CA.X3  # CD_S_B5（主口径）、CD_S（至少 3 份）
BASE, FE5 = CA.BASE, CA.FE5  # 当月市场变量和大类分散度（cos_abvol 的 MKT、ENT_POOL）在所有回归里都不加
SPECS = {1: (['month'], []),
         2: (['month'], BASE),
         3: (['month', 'sw'], BASE),
         4: (FE5, BASE)}  # = cos_afd 的设定⑤
assert CA.SPECS[3] == SPECS[3]  # 逐月截面直接用 cos_abvol 的 fama_macbeth（设定③相同）
SPEC_NOTE = {1: '月份固定效应，无控制变量', 2: '设定① + 基础控制变量', 3: '设定② + 申万一级行业固定效应',
             4: '公司 + 月份固定效应 + 基础控制变量（稳健性各行的口径）'}
DROP_DEC = '2024-12'
# 七个被解释变量：(编号, 列名, 中文名, 同期版本列名)
OUTCOMES = [(1, 'LN_AFD_NEXT', '下月预测离散度 ln(1 + AFD)', 'LN_AFD'),
            (2, 'AR_CAPM_NEXT', '下月 CAPM 超额回报（%）', 'AR_CAPM_CUR'),
            (3, 'AR_FF3_NEXT', '下月 FF3 超额回报（%）', 'AR_FF3_CUR'),
            (4, 'LN_VOL_NEXT', '下月波动率 ln(VOL)', 'LN_VOL_CUR'),
            (5, 'LN_IVOL_NEXT', '下月 FF3 特质波动率 ln(IVOL)', 'LN_IVOL_CUR'),
            (6, 'RD_NEXT', '下月预测调整背离度', 'RD_CUR'),
            (7, 'D_LN_AFD', '预测离散度的变化（下月 − 当月，ln(1 + AFD) 之差）', 'D_LN_AFD_CUR')]
YS = [o[1] for o in OUTCOMES]
ONAME = {o[1]: o[2] for o in OUTCOMES}
# 替代口径（robust_alt.csv）：(被解释变量, 替代列, 说明)
ALT_CASES = [('LN_AFD_NEXT', 'LN_AFD_NEXT_V2', '预测离散度窗口 180 天（ln(1 + AFD_NEXT_V2)）'),
             ('AR_CAPM_NEXT', 'RAWEX_NEXT', '不做风险调整的下月超额收益 100 × Σ(日收益 − 无风险利率)'),
             ('AR_FF3_NEXT', 'RAWEX_NEXT', '不做风险调整的下月超额收益 100 × Σ(日收益 − 无风险利率)（与上一行同一回归）'),
             ('LN_VOL_NEXT', 'VOL_NEXT', '波动率原值（%，不取对数）'),
             ('LN_IVOL_NEXT', 'IVOL_NEXT', '特质波动率原值（%，不取对数）'),
             ('RD_NEXT', 'RD_NEXT_M2', '背离度门槛 U + D ≥ 2'),
             ('RD_NEXT', 'RD_NEXT_M5', '背离度门槛 U + D ≥ 5'),
             ('RD_NEXT', 'RD_NEXT_L105', '旧预测回看 105 天'),
             ('RD_NEXT', 'RD_NEXT_NP', '用净利润预测（PROFIT_T）判断调整方向')]
NAMES = {'LN_AFD': '当月预测离散度 ln(1 + AFD)', 'AFD_NEXT': '下月预测离散度（原值）', 'AFD_MAIN': '当月预测离散度（原值）',
         'LN_AFD_NEXT_V2': '下月预测离散度 ln(1 + AFD)，窗口 180 天',
         'AR_CAPM_CUR': '当月 CAPM 超额回报（%）', 'AR_FF3_CUR': '当月 FF3 超额回报（%）', 'LN_VOL_CUR': '当月波动率 ln(VOL)',
         'LN_IVOL_CUR': '当月 FF3 特质波动率 ln(IVOL)', 'RD_CUR': '当月预测调整背离度',
         'D_LN_AFD_CUR': '预测离散度的变化（当月 − 上月，ln(1 + AFD) 之差）', 'LN_AFD_PREV': '上月预测离散度 ln(1 + AFD)',
         'AFD_PREV': '上月预测离散度（原值）',
         'RAWEX_NEXT': '下月超额收益（%，未做风险调整）', 'RAWEX_CUR': '当月超额收益（%，未做风险调整）',
         'VOL_NEXT': '下月波动率（%）', 'IVOL_NEXT': '下月 FF3 特质波动率（%）', 'VOL_CUR': '当月波动率（%）', 'IVOL_CUR': '当月 FF3 特质波动率（%）',
         'RD_NEXT_M2': '下月预测调整背离度（U + D ≥ 2）', 'RD_NEXT_M5': '下月预测调整背离度（U + D ≥ 5）',
         'RD_NEXT_L105': '下月预测调整背离度（旧预测回看 105 天）', 'RD_NEXT_NP': '下月预测调整背离度（净利润预测）',
         'U_NEXT': '下月上调券商数 U', 'D_NEXT': '下月下调券商数 D', 'SAME_NEXT': '下月不变券商数',
         'BETA_CAPM_NEXT': 'CAPM β（月 t−11 至 t）', 'B_MKT_NEXT': 'FF3 的 MKT 系数（月 t−11 至 t）',
         'B_SMB_NEXT': 'FF3 的 SMB 系数（月 t−11 至 t）', 'B_HML_NEXT': 'FF3 的 HML 系数（月 t−11 至 t）',
         **ONAME}


def vname(v):
    return NAMES.get(v, CA.vname(v))


def reg_row(d, y, x, ctrl, fe, **meta):
    r, terms, s = CA.reg_row(d, y, x, ctrl, fe, **meta)
    r['x_name'] = vname(x)
    r['y_name'] = vname(y)
    r['controls'] = '、'.join(vname(c) for c in ctrl) or '无'
    return r, terms, s


def lead(meta_y):
    """把被解释变量编号和名称放在每行最前面。"""
    no = {o[1]: o[0] for o in OUTCOMES}[meta_y]
    return dict(outcome_no=no, outcome=meta_y, outcome_name=ONAME[meta_y])


# ---------------------------------------------------------------- 面板
def afd_prev(codes, months):
    """月 t−1 的预测离散度（主口径）：cos_afd 的 afd_next 算的是“下一个月”，所以对月 t−2 调用，再把月份改记为 t。
    返回 (表：code、month（= t）、AFD_PREV、LN_AFD_PREV, 读入的预测文件清单)。"""
    a, files = KA.afd_next(codes, [O.add_months(m, -2) for m in months])
    a = a.assign(month=a.month.map(lambda m: O.add_months(m, 2)))
    return a[['code', 'month', 'AFD_NEXT', 'LN_AFD_NEXT']].rename(columns={'AFD_NEXT': 'AFD_PREV', 'LN_AFD_NEXT': 'LN_AFD_PREV'}), files


def build_panel(U, a_next, a_prev, rd, rets, F):
    """cos_afd 的面板构造（cos_abvol 面板 + 月 t+1 的预测离散度，含 D_LN_AFD = LN_AFD_NEXT − LN_AFD）+ 月 t−1 的预测离散度和
    同期版本的变化 D_LN_AFD_CUR = LN_AFD − LN_AFD_PREV + 预测调整背离度 + 收益类变量 + 各被解释变量的缺失原因。"""
    P = PA.build_panel(U, a_next)
    P = P.merge(a_prev, on=['code', 'month'], how='left', validate='1:1')
    P['D_LN_AFD_CUR'] = P.LN_AFD - P.LN_AFD_PREV
    P = P.merge(rd, on=['code', 'month'], how='left', validate='1:1').reset_index(drop=True)
    P = P.join(O.return_vars(P[['code', 'month']], rets, F))
    for tag in ('NEXT', 'CUR'):
        est_ok, day_ok = P[f'NEST_{tag}'] >= O.MIN_EST_DAYS, P[f'NDAY_{tag}'] >= O.MIN_DAYS
        P[f'MISS_AR_{tag}'] = np.select([est_ok & day_ok, ~est_ok & day_ok, est_ok & ~day_ok], ['defined', 'est_days_lt120', 'days_lt10'],
                                        'both')
        P[f'MISS_VOL_{tag}'] = np.where(day_ok, 'defined', 'days_lt10')
        n = P[f'U_{tag}'] + P[f'D_{tag}']
        P[f'MISS_RD_{tag}'] = np.select([n >= 3, P[f'NNEW_{tag}'] == 0, P[f'NPAIR_{tag}'] == 0, n == 0],
                                        ['defined', 'no_new', 'no_pair', 'all_same'], 'ud_lt3')
    return P


def main_sample(P):
    return P[P.in_main].reset_index(drop=True)


# ---------------------------------------------------------------- 回归
def main_regs(P5):
    rows, ctrl_rows = [], []
    for y in YS:
        for no, (fe, ctrl) in SPECS.items():
            r, terms, _ = reg_row(P5, y, X, ctrl, fe, spec=no)
            r['note'] = SPEC_NOTE[no]
            rows.append({**lead(y), **r})
            for t in terms if ctrl else []:  # 设定②③④：核心变量 + 每个基础控制变量（控制变量为原始单位，不标准化）
                ctrl_rows.append(dict(**lead(y), x=X, spec=no, fe=r['fe'], term=t['X'], term_name=vname(t['X']), coef=t['coef'],
                                      se=t['se'], t=t['t'], p=t['p'], n=t['n']))
    return pd.DataFrame(rows), pd.DataFrame(ctrl_rows)


ROBUST_CASES = [  # (编号, 说明, 样本, 解释变量, 被解释变量（None = 本被解释变量；'cur' = 同期版本）, 控制变量)；全部用设定④的固定效应
    ('main', '主设定（同 reg.csv 的设定④）', 'P5', X, None, BASE),
    ('B3', '至少 3 份研报（CD_S 有定义的全部公司月，解释变量 CD_S）', 'P', X3, None, BASE),
    ('noQ1', '去掉 2024 年 1–3 月末', 'noQ1', X, None, BASE),
    ('drop_dec', '去掉月末为 2024-12 的公司月', 'nodec', X, None, BASE),
    ('no_ctrl', '不加控制变量（只有公司 + 月份固定效应）', 'P5', X, None, []),
    ('y_cur', '被解释变量换成同期（月 t）的值（同期关系）', 'P5', X, 'cur', BASE),
]


def robust(P, P5):
    data = {'P5': P5, 'P': P, 'noQ1': P5[P5.month >= '2024-04'], 'nodec': P5[P5.month != DROP_DEC]}
    rows = []
    for _, y0, _, ycur in OUTCOMES:
        for i, (key, lab, dk, x, yy, ctrl) in enumerate(ROBUST_CASES, 1):
            y = ycur if yy == 'cur' else y0
            rows.append({**lead(y0), **reg_row(data[dk], y, x, ctrl, FE5, no=i, case=key, case_name=lab, spec=4)[0]})
    return pd.DataFrame(rows)


def robust_alt(P5):
    rows = []
    for i, (y0, y, lab) in enumerate(ALT_CASES, 1):
        rows.append({**lead(y0), **reg_row(P5, y, X, BASE, FE5, no=i, case=y, case_name=lab, spec=4)[0]})
    return pd.DataFrame(rows)


def fama_macbeth(P5):
    parts = []
    for y in YS:
        g = CA.fama_macbeth(P5, 3, X, y)
        g['y_name'] = vname(y)
        parts.append(pd.concat([pd.DataFrame([lead(y)] * len(g)), g], axis=1))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- 描述统计
DESC_VARS = (['CD_S_B5'] + YS + ['AFD_NEXT', 'RAWEX_NEXT', 'VOL_NEXT', 'IVOL_NEXT', 'U_NEXT', 'D_NEXT', 'SAME_NEXT', 'NPAIR_NEXT',
                                 'BETA_CAPM_NEXT', 'B_MKT_NEXT', 'B_SMB_NEXT', 'B_HML_NEXT', 'NEST_NEXT', 'NDAY_NEXT']
             + [o[3] for o in OUTCOMES] + ['VOL_CUR', 'IVOL_CUR', 'RAWEX_CUR'] + [a[1] for a in ALT_CASES if a[1] not in ('RAWEX_NEXT', 'VOL_NEXT', 'IVOL_NEXT')])
DESC_VARS = list(dict.fromkeys(DESC_VARS))


def describe(P5):
    rows = []
    for var in DESC_VARS:
        for group, g in [('全部', P5)] + list(P5.groupby('month', sort=True)):
            v = g[var].astype(float)
            n_base = len(v)
            v = v.dropna()
            q = v.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_numpy()
            rows.append(dict(variable=var, name=vname(var), group=group, n_base=n_base, n=len(v), mean=v.mean(), sd=v.std(ddof=1),
                             min=v.min(), p01=q[0], p05=q[1], p25=q[2], p50=q[3], p75=q[4], p95=q[5], p99=q[6], max=v.max(), skew=v.skew()))
    return pd.DataFrame(rows)


CORR_PAIRS = [(X, y) for y in YS] + [(YS[i], YS[j]) for i in range(len(YS)) for j in range(i + 1, len(YS))]


def corr(P5):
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
    rows = [('全部', '1 上游面板（CD_S 有定义的公司月，月末 2024-01 至 2024-12）', len(P)),
            ('全部', '2 其中 CD_S_B5 有定义 = 主样本', len(P5)),
            ('全部', '3 主样本的公司数', int(P5.stock_code.nunique()))]
    base = BASE + ['sw', X]

    def add(y, lab, n):
        rows.append((y, lab, int(n)))
    for no, y, name, ycur in OUTCOMES:
        d = P5[y].notna()
        add(y, f'{no}.1 {name}：主样本中有定义', d.sum())
        add(y, f'{no}.2 {name}：主样本中缺失', (~d).sum())
        if y == 'LN_AFD_NEXT':
            for st, lab in (('brokers_lt2', '券商不足 2 家'), ('mean_cut', '券商 ≥ 2 家但 |预测均值| < 0.10 元')):
                add(y, f'{no}.3 缺失原因：{lab}', (P5.MISS_NEXT == st).sum())
        elif y in ('AR_CAPM_NEXT', 'AR_FF3_NEXT'):
            for st, lab in (('est_days_lt120', '估计窗口（月 t−11 至 t）有效日 < 120，月 t+1 有效日 ≥ 10'),
                            ('days_lt10', '月 t+1 有效日 < 10，估计窗口有效日 ≥ 120'), ('both', '两者都不满足')):
                add(y, f'{no}.3 缺失原因：{lab}', (P5.MISS_AR_NEXT == st).sum())
        elif y in ('LN_VOL_NEXT', 'LN_IVOL_NEXT'):
            add(y, f'{no}.3 缺失原因：月 t+1 有效日 < 10', (P5.MISS_VOL_NEXT == 'days_lt10').sum())
            add(y, f'{no}.4 其中月 t+1 有效日 = 0', ((P5.MISS_VOL_NEXT == 'days_lt10') & (P5.NDAY_NEXT == 0)).sum())
        elif y == 'D_LN_AFD':
            nx, cu = P5.LN_AFD_NEXT.isna(), P5.LN_AFD.isna()
            add(y, f'{no}.3 缺失原因：只有月 t+1 的预测离散度缺失', (nx & ~cu).sum())
            add(y, f'{no}.3 缺失原因：只有月 t 的预测离散度缺失', (~nx & cu).sum())
            add(y, f'{no}.3 缺失原因：月 t+1 和月 t 的预测离散度都缺失', (nx & cu).sum())
        else:
            for st, lab in (('no_new', '月 t+1 没有任何券商发布新预测（对目标年度）'),
                            ('no_pair', '有新预测，但没有券商同时有旧预测'),
                            ('all_same', '有新旧配对，但全部不变（U + D = 0）'), ('ud_lt3', 'U + D = 1 或 2')):
                add(y, f'{no}.3 缺失原因：{lab}', (P5.MISS_RD_NEXT == st).sum())
        add(y, f'{no}.5 {name}：同期版本 {ycur} 在主样本中有定义', P5[ycur].notna().sum())
        add(y, f'{no}.6 {name}：被解释变量、CD_S_B5、基础控制变量、行业都有定义（设定②③④剔除单例前）', P5[[y] + base].notna().all(axis=1).sum())
        for _, r in res['reg'][res['reg'].outcome == y].iterrows():
            add(y, f'{no}.7 最终观测数：reg.csv 设定{int(r.spec)}（剔除单例 {int(r.n_singletons)} 个后）', r.n)
        for _, r in res['robust'][res['robust'].outcome == y].iterrows():
            add(y, f'{no}.8 最终观测数：robust.csv 第 {int(r.no)} 行 {r.case}（剔除单例 {int(r.n_singletons)} 个后）', r.n)
        for _, r in res['robust_alt'][res['robust_alt'].outcome == y].iterrows():
            add(y, f'{no}.9 最终观测数：robust_alt.csv 第 {int(r.no)} 行 {r.case}', r.n)
    return pd.DataFrame(rows, columns=['outcome', 'step', 'n'])


# ---------------------------------------------------------------- 衔接核对
def link_checks(P, res, cos_afd_dir, cos_abvol_dir, F, mr_dir, a_prev, afd_up):
    out = {}
    # 月 t−1 仍属 2024 年时，LN_AFD_PREV 应与月度研究 afd.parquet 里该公司 t−1 月的主口径值逐格相同
    up = afd_up[['code', 'month', 'AFD_MAIN']].assign(month=afd_up.month.map(lambda m: O.add_months(m, 1)))
    jp = a_prev.merge(up, on=['code', 'month'], how='inner', validate='1:1')
    a, b = jp.AFD_PREV.to_numpy(float), jp.AFD_MAIN.to_numpy(float)
    out['afd_prev_vs_monthly'] = dict(n_cells=len(jp), n_defined=int((~np.isnan(b)).sum()),
                                      n_not_identical=int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum()))
    old = pd.read_parquet(cos_afd_dir / 'panel.parquet')
    j = P[['stock_code', 'month', 'LN_AFD_NEXT', 'AFD_NEXT', 'LN_AFD']].merge(
        old[['stock_code', 'month', 'LN_AFD_NEXT', 'AFD_NEXT', 'LN_AFD']], on=['stock_code', 'month'], how='outer', indicator=True,
        suffixes=('', '_old'))
    out['afd_vs_cos_afd'] = dict(n_rows=len(j), n_unmatched=int((j._merge != 'both').sum()),
                                 **{f'{c}_cells_not_identical': int((~((j[c] == j[f'{c}_old']) | (j[c].isna() & j[f'{c}_old'].isna()))).sum())
                                    for c in ('LN_AFD_NEXT', 'AFD_NEXT', 'LN_AFD')})
    fe = {}
    for f in ('fe_r2', 'fe_r2_decomp'):
        a = pd.read_csv(cos_afd_dir / f'{f}.csv', encoding='utf-8-sig')
        b = pd.read_csv(io.StringIO(res[f].to_csv(index=False)))
        fe[f] = dict(same_shape=a.shape == b.shape, n_cells_not_identical=int((~((a == b) | (a.isna() & b.isna()))).to_numpy().sum())
                     if a.shape == b.shape else -1)
    out['fe_r2_equals_cos_afd'] = fe
    md = pd.read_csv(mr_dir / 'market_daily.csv', dtype={'date': str})
    jm = md.merge(F[['date', 'RM', 'n_market']], on='date', how='left', suffixes=('', '_mine'))
    out['market_vs_monthly_returns'] = dict(n_days=len(jm), n_missing=int(jm.RM.isna().sum()), max_abs_diff=float((jm.rm - jm.RM).abs().max()),
                                            n_days_rm_not_identical=int((jm.rm != jm.RM).sum()),
                                            n_days_count_differs=int((jm.n_market != jm.n_market_mine).sum()),
                                            rf_equal=bool((md.rf == FA.RF_DAY).all()))
    out['all_ok'] = bool(out['afd_prev_vs_monthly']['n_not_identical'] == 0 and out['afd_vs_cos_afd']['n_unmatched'] == 0 and all(v == 0 for k, v in out['afd_vs_cos_afd'].items() if k.endswith('identical'))
                         and all(v['same_shape'] and v['n_cells_not_identical'] == 0 for v in fe.values())
                         and out['market_vs_monthly_returns']['n_missing'] == 0 and out['market_vs_monthly_returns']['max_abs_diff'] < 1e-12)
    return out


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples
    from src.config import study_dir
    from src.studies.category_divergence_cos_outcomes import selfcheck
    t0 = time.perf_counter()
    up, U, afd_up = KA.load_upstream(sample, version)
    cos_afd_dir = study_dir('category_divergence_cos_afd', sample, version)
    mr_dir = study_dir('category_divergence_monthly_returns', sample, version)
    for f in (cos_afd_dir / 'panel.parquet', cos_afd_dir / 'fe_r2.csv', mr_dir / 'market_daily.csv'):
        if not f.exists():
            raise SystemExit(f'缺少上游输出 {f}（核对用），请先运行对应研究')
    codes, months = sorted(afd_up.code.unique()), sorted(afd_up.month.unique())
    a_next, afd_files = KA.afd_next(codes, months)
    a_prev, afd_prev_files = afd_prev(codes, months)
    d, cal, rets = FA.load_market()
    F, FP, members = FA.build_factors(d, cal, rets)
    print(f'日行情 {len(d)} 行、个股日收益 {len(rets)} 个；因子 {len(F)} 天（{time.perf_counter() - t0:.1f} 秒）')
    rd, rd_files = O.revision_vars(codes, months)
    P = build_panel(U, a_next, a_prev, rd, rets, F)
    P5 = main_sample(P)
    print(f'面板 {len(P)} 行、主样本 {len(P5)} 行（{time.perf_counter() - t0:.1f} 秒）')
    res = {}
    res['reg'], res['reg_controls'] = main_regs(P5)
    res['robust'] = robust(P, P5)
    res['robust_alt'] = robust_alt(P5)
    res['fm'] = fama_macbeth(P5)
    res['fe_r2'], res['fe_r2_decomp'] = CA.fe_r2(P)
    res['desc_vars'] = describe(P5)
    res['desc_corr'] = corr(P5)
    res['sample_steps'] = sample_steps(P, P5, res)
    link = link_checks(P, res, cos_afd_dir, up, F, mr_dir, a_prev, afd_up)
    if not link['all_ok']:
        print(f'警告：衔接核对有不一致：{json.dumps(link, ensure_ascii=False, default=str)[:2000]}')

    out.mkdir(parents=True, exist_ok=True)
    P.to_parquet(out / 'panel.parquet', index=False)
    F.to_csv(out / 'factors_daily.csv', **CSV_KW)
    FP.to_csv(out / 'factor_portfolios.csv', **CSV_KW)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    f24 = F[(F.date >= '20240101') & (F.date <= '20241231')]
    fstats = {c: dict(mean_daily_pct=float(f24[c].mean() * 100), ann_vol_pct=float(f24[c].std(ddof=1) * np.sqrt(242) * 100)) for c in ('MKT', 'SMB', 'HML')}
    man = dict(study='category_divergence_cos_outcomes', sample=sample, version=version,
               upstream=dict(panel=str((up / 'panel.parquet').as_posix()), cos_afd=str(cos_afd_dir.as_posix()) + '（核对用）',
                             monthly_returns=str((mr_dir / 'market_daily.csv').as_posix()) + '（核对用）',
                             daily='src.config.DAILY（日行情）', financial=FA.FIN, forecasts='src.config.EST_DIR'),
               runtime_seconds=round(time.perf_counter() - t0, 1), est_files_afd=afd_files, est_files_afd_prev=afd_prev_files, est_files_rd=rd_files,
               n_panel=len(P), n_main=len(P5), n_main_firms=int(P5.stock_code.nunique()),
               n_main_defined={y: int(P5[y].notna().sum()) for y in YS},
               factors=dict(days=len(F), first=str(F.date.iloc[0]), last=str(F.date.iloc[-1]), stats_2024=fstats,
                            corr_2024=f24[['MKT', 'SMB', 'HML']].corr().round(6).to_dict(),
                            formations=FP.drop_duplicates('year')[['year', 'form_date', 'dec_date', 'hold_start', 'hold_end', 'n_eligible',
                                                                   'size_median', 'bm_p30', 'bm_p70']].to_dict('records')),
               link_checks=link,
               params=dict(indicator=X, indicator_robust_b3=X3, outcomes=[dict(no=o[0], y=o[1], name=o[2], same_period=o[3]) for o in OUTCOMES],
                           base_controls=BASE, cur_market_vars_and_ent_pool='不再使用（所有回归都不加）', specs={k: dict(fe=v[0], controls=v[1]) for k, v in SPECS.items()},
                           robust_fe=FE5, robust_cases=[dict(row=i, case=c[0], sample=c[2], x=c[3], y=c[4] or 'outcome', controls=c[5])
                                                        for i, c in enumerate(ROBUST_CASES, 1)],
                           alt_cases=[dict(row=i, outcome=a[0], y=a[1], label=a[2]) for i, a in enumerate(ALT_CASES, 1)],
                           rf_day=FA.RF_DAY, data_start=FA.DATA_START, factor_range=[FA.FACTOR_START, FA.FACTOR_END],
                           form_years=list(FA.FORM_YEARS), min_est_days=O.MIN_EST_DAYS, min_days=O.MIN_DAYS,
                           rd_variants={k: dict(metric=v[0], lookback_days=v[1], min_ud=v[2], suffix=v[3]) for k, v in O.RD_VARIANTS.items()},
                           fm_spec=3, drop_month=DROP_DEC),
               notes=docs.NOTES, files=docs.FILES)
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    samples.write_manifest(out, **man)
    selfcheck.main(out)
    docs.write_readme(out)
    print(f'输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return res
