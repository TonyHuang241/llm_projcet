"""category_divergence_cos_abvol 的主流程：建面板、做全部回归和描述统计、固定效应解释力、写输出和说明，最后运行独立自检（口径见本目录 __init__.py 开头）。

主口径 = 至少 5 份图非空入选研报（主样本 = CD_S_B5 有定义的公司月，解释变量 CD_S_B5）；被解释变量 = 当月异常成交额 AB_CUR（与解释变量同月）。
设定 ①–⑥ 在本文件定义（与 abvol 不同）；回归函数 reg_row 从 category_divergence_abvol.pipeline import（它又调用 category_divergence_volume.compute.reg）。"""
import json
import time

import numpy as np
import pandas as pd

from src.ols import fit, t_pvalue
from src.studies.category_divergence_abvol import pipeline as AP
from src.studies.category_divergence_cos_abvol import compute as K
from src.studies.category_divergence_cos_abvol import docs
from src.studies.category_divergence_volume import compute as V

CSV_KW = AP.CSV_KW
X = 'CD_S_B5'  # 主口径：至少 5 份图非空入选研报（主样本 = CD_S_B5 有定义的公司月）
X3 = 'CD_S'  # 稳健性：至少 3 份
JS5 = 'JS_S_B5'
Y = 'AB_CUR'  # 被解释变量：当月异常成交额（与解释变量同月 t）
PREV = 'AB_PREV'  # 上月异常成交额（稳健性第 10 行的控制变量）
BASE = ['LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']  # 基础控制变量
RET3 = ['RET_SD_CUR', 'RET_CUR', 'ABS_RET_CUR']  # 当月收益类变量
MKT = ['LN_TURN_CUR'] + RET3  # 当月市场变量（与被解释变量同时决定，只在 ⑥ 作对照）
FE5 = ['stock_code', 'month']
SPECS = {1: (['month'], []),
         2: (['month'], BASE),
         3: (['month', 'sw'], BASE),
         4: (['month', 'sw'], BASE + ['LN_AFD', 'ENT_POOL']),
         5: (FE5, BASE),
         6: (['month', 'sw'], BASE + MKT)}
SPEC_NOTE = {5: '公司 + 月份固定效应（稳健性各行的口径）',
             6: '设定③ + 当月市场变量（与被解释变量同时决定，只作对照；= 改动前 contemporaneous.csv 的完整版）'}
DROP_CUR = ('2024-09', '2024-10', '2024-11')  # 稳健性：去掉月末 t 在这三个月的公司月
XNAME = {'CD_S': '余弦分歧度（至少 3 份研报）', 'COS_S': '平均余弦相似度', 'CD_S_B5': '余弦分歧度（至少 5 份研报，主口径）',
         'JS_S': '逻辑分歧度（至少 3 份）', 'JS_S_B5': '逻辑分歧度（至少 5 份）', 'QD_S': '修正平方距离（至少 3 份）',
         'QD_S_B5': '修正平方距离（至少 5 份）', 'units_mean': '平均图大小', 'n_sel_nonempty': '入选研报数（图非空）',
         'n_sel': '入选研报数（含图为空）', 'AB_PREV': '上月异常成交额', 'LN_TURN_CUR': 'ln 当月换手率'}


def vname(v):
    return XNAME.get(v, AP.YNAME.get(v, AP.CNAME.get(v, v)))


def reg_row(d, y, x, ctrl, fe, **meta):
    r, terms, s = AP.reg_row(d, y, x, ctrl, fe, **meta)
    r['x_name'] = vname(x)
    r['y_name'] = vname(y)
    r['controls'] = '、'.join(vname(c) for c in ctrl) or '无'
    return r, terms, s


# ---------------------------------------------------------------- 面板
def build_panel(U, cd, mk):
    P = U.merge(cd, on=['stock_code', 'month'], how='left', validate='1:1')
    P['in_main'] = P[X].notna()
    return P.join(K.ab_prev(P, mk))


def main_sample(P):
    return P[P.in_main].reset_index(drop=True)


# ---------------------------------------------------------------- 回归
def main_regs(P5):
    rows, ctrl_rows = [], []
    for no, (fe, ctrl) in SPECS.items():
        r, terms, _ = reg_row(P5, Y, X, ctrl, fe, spec=no)
        r['note'] = SPEC_NOTE.get(no, '')
        rows.append(r)
        if no in (3, 5, 6):
            for t in terms:
                ctrl_rows.append(dict(x=X, x_name=vname(X), spec=no, term=t['X'], term_name=vname(t['X']),
                                      coef=t['coef'], se=t['se'], t=t['t'], p=t['p'], n=t['n']))
    return pd.DataFrame(rows), pd.DataFrame(ctrl_rows)


def compare_js(P5):
    """主样本（至少 5 份）上 CD_S_B5 和 JS_S_B5 各跑设定③、⑤（只作参考）。"""
    rows = []
    for x in (X, JS5):
        for no in (3, 5):
            fe, ctrl = SPECS[no]
            r, _, _ = reg_row(P5, Y, x, ctrl, fe, spec=no)
            rows.append(r)
    return pd.DataFrame(rows)


def fama_macbeth(P5, no=3, x=X, y=Y):
    """逐月截面：设定③ 去掉月份固定效应（行业固定效应 + 基础控制变量），指标在当月样本内标准化；最后一行是 12 个系数的均值。"""
    _, ctrl = SPECS[no]
    fe = [f for f in SPECS[no][0] if f != 'month']
    rows = []
    for m, g in P5.groupby('month', sort=True):
        r, _ = fit(g, y, [x], ctrl, fe, 'stock_code', standardize=True)
        r = r[0] if r else {}
        rows.append(dict(x=x, x_name=vname(x), y=y, spec=no, month=m, coef=r.get('coef', np.nan), se=r.get('se', np.nan),
                         t=r.get('t', np.nan), p=r.get('p', np.nan), n=r.get('n', np.nan), r2=r.get('r2', np.nan)))
    g = pd.DataFrame(rows)
    v = g.coef.dropna()
    se = v.std(ddof=1) / np.sqrt(len(v))
    tt = v.mean() / se
    summ = dict(x=x, x_name=vname(x), y=y, spec=no, month='均值（Fama-MacBeth）', coef=v.mean(), se=se, t=tt, p=t_pvalue(tt, len(v) - 1),
                n=int(g.n.sum()), n_months=len(v), n_pos=int((v > 0).sum()), n_sig_pos_5pct=int(((g.p < 0.05) & (g.coef > 0)).sum()),
                coef_median=float(v.median()))
    return pd.concat([g, pd.DataFrame([summ])], ignore_index=True)


ROBUST_CASES = [  # (编号, 说明, 样本, 解释变量, 被解释变量, 控制变量)；全部用设定⑤的固定效应（公司 + 月份）
    ('main', '主设定（同 reg.csv 的设定⑤）', 'P5', X, Y, BASE),
    ('B3', '至少 3 份研报（CD_S 有定义的全部 2962 个公司月，解释变量 CD_S）', 'P', X3, Y, BASE),
    ('noQ1', '去掉 2024 年 1–3 月末', 'noQ1', X, Y, BASE),
    ('drop_sep_nov', '去掉月末 t 为 2024 年 9–11 月的公司月', 'drop', X, Y, BASE),
    ('den6', '分母改为此前 6 个月：被解释变量 AB6_CUR', 'P5', X, 'AB6_CUR', BASE),
    ('y_turn', '被解释变量换成 ln 当月换手率 LN_TURN_CUR', 'P5', X, 'LN_TURN_CUR', BASE),
    ('no_ctrl', '不加控制变量（只有公司 + 月份固定效应）', 'P5', X, Y, []),
    ('add_ret', '⑤ + 当月收益类变量（当月日收益标准差、当月收益、当月收益绝对值；不加当月换手率）', 'P5', X, Y, BASE + RET3),
    ('add_mkt', '⑤ + 全部当月市场变量（含 ln 当月换手率）', 'P5', X, Y, BASE + MKT),
    ('add_ab_prev', '⑤ + 上月异常成交额 AB_PREV', 'P5', X, Y, BASE + [PREV]),
    ('y_next', '被解释变量换成下月异常成交额 AB_NEXT（与上一版的衔接）', 'P5', X, 'AB_NEXT', BASE),
]


def robust(P, P5):
    """稳健性：每行都是设定⑤的口径（公司 + 月份固定效应，按公司聚类）。"""
    data = {'P5': P5, 'P': P, 'noQ1': P5[P5.month >= '2024-04'], 'drop': P5[~P5.month.isin(DROP_CUR)]}
    rows = []
    for i, (key, lab, dk, x, y, ctrl) in enumerate(ROBUST_CASES, 1):
        r, _, _ = reg_row(data[dk], y, x, ctrl, FE5, no=i, case=key, case_name=lab, spec=5)
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 固定效应能解释多少余弦分歧度
FE_ROWS = [(1, ['month'], '月份'), (2, ['stock_code'], '公司'), (3, ['month', 'stock_code'], '月份 + 公司'),
           (4, ['sw'], '申万一级行业（参考）'), (5, ['month', 'sw'], '月份 + 申万一级行业（参考）')]
FE_SAMPLES = [('B5', X, '至少 5 份图非空入选研报（主样本）'), ('B3', X3, '至少 3 份图非空入选研报')]


def n_components(a, b):
    """两组固定效应的二部图连通分量数（虚拟变量矩阵 [1, D_a, D_b] 的秩 = G_a + G_b − 分量数）。"""
    ca, cb = pd.factorize(a)[0], pd.factorize(b)[0]
    ga = ca.max() + 1
    parent = list(range(ga + cb.max() + 1))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in zip(ca, cb + ga):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    return len({find(i) for i in range(len(parent))})


def fe_resid(y, groups, tol=1e-14, max_iter=100000):
    """y 扣除固定效应（含常数项）后的残差：一组时直接减组均值，两组时交替减组均值直到收敛（交替投影）。"""
    e = y - y.mean()
    codes = [pd.factorize(g)[0] for g in groups]
    for _ in range(max_iter):
        prev = e.copy()
        for c in codes:
            e = e - (np.bincount(c, weights=e) / np.bincount(c))[c]
        if len(codes) == 1 or np.max(np.abs(e - prev)) < tol:
            return e
    raise RuntimeError('交替投影未收敛')


def fe_r2(P):
    """被解释变量 = 余弦分歧度原值（不标准化），右边只有常数项和固定效应虚拟变量；不剔除单例。两套样本 × 两种公司筛选 × 五行。
    另返回方差分解表（公司间 / 公司内占比、两组固定效应的增量 R²）。"""
    rows, dec = [], []
    for skey, col, sname in FE_SAMPLES:
        d0 = P[P[col].notna()]
        cnt = d0.groupby('stock_code').stock_code.transform('size')
        n_single = int((d0.groupby('stock_code').size() == 1).sum())
        for fkey, fname, d in (('all', '全部公司（不剔除单例）', d0), ('min2', '只保留至少出现 2 个月的公司', d0[cnt >= 2])):
            y = d[col].to_numpy(float)
            n = len(y)
            sst = float(((y - y.mean()) ** 2).sum())
            G = {'month': d.month.nunique(), 'stock_code': d.stock_code.nunique(), 'sw': d.sw.nunique()}
            r2s = {}
            for no, fes, lab in FE_ROWS:
                e = fe_resid(y, [d[f].to_numpy() for f in fes])
                k = 1 + G[fes[0]] - 1 if len(fes) == 1 else G[fes[0]] + G[fes[1]] - n_components(d[fes[0]].to_numpy(), d[fes[1]].to_numpy())
                r2 = 1 - float((e ** 2).sum()) / sst
                r2s[no] = r2
                rows.append(dict(sample=skey, sample_name=sname, y=col, firms=fkey, firms_name=fname, row=no, fe=lab,
                                 n=n, n_months=G['month'], n_firms=G['stock_code'], n_industries=G['sw'],
                                 n_firms_single=n_single if fkey == 'all' else int((d.groupby('stock_code').size() == 1).sum()),
                                 n_params=int(k), r2=r2, adj_r2=1 - (1 - r2) * (n - 1) / (n - k), y_mean=float(y.mean()),
                                 y_var=sst / (n - 1)))
            fm_ = d.groupby('stock_code')[col].transform('mean').to_numpy(float)
            between = float(((fm_ - y.mean()) ** 2).sum()) / sst
            dec.append(dict(sample=skey, sample_name=sname, y=col, firms=fkey, firms_name=fname, n=n, n_firms=G['stock_code'],
                            n_firms_single=rows[-1]['n_firms_single'], var_total=sst / n,
                            share_between_firm=between, share_within_firm=1 - between,
                            r2_month=r2s[1], r2_firm=r2s[2], r2_month_firm=r2s[3],
                            incr_firm_given_month=r2s[3] - r2s[1], incr_month_given_firm=r2s[3] - r2s[2],
                            partial_firm_given_month=(r2s[3] - r2s[1]) / (1 - r2s[1]),
                            partial_month_given_firm=(r2s[3] - r2s[2]) / (1 - r2s[2])))
    return pd.DataFrame(rows), pd.DataFrame(dec)


# ---------------------------------------------------------------- 描述统计
DESC_VARS = ['CD_S_B5', 'COS_S', 'JS_S_B5', 'QD_S_B5', 'units_mean', 'n_sel_nonempty', 'n_sel', 'AB_CUR', 'AB_PREV', 'AB_NEXT',
             'AB6_CUR', 'LN_TURN_CUR']
CORR_PAIRS = [('CD_S_B5', 'AB_CUR'), ('CD_S_B5', 'AB_PREV'), ('CD_S_B5', 'AB_NEXT'), ('CD_S_B5', 'LN_TURN_CUR'), ('CD_S_B5', 'JS_S_B5'),
              ('CD_S_B5', 'QD_S_B5'), ('CD_S_B5', 'units_mean'), ('CD_S_B5', 'n_sel_nonempty'), ('CD_S_B5', 'n_sel'),
              ('AB_CUR', 'AB_PREV'), ('AB_CUR', 'LN_TURN_CUR'), ('JS_S_B5', 'QD_S_B5'), ('JS_S_B5', 'units_mean')]


def describe(P, P5):
    """主样本（至少 5 份）上各变量的分布；另给至少 3 份全部面板上 CD_S 的分布（group 以“至少 3 份：”开头）。"""
    rows = []

    def one(v, var, group):
        v = pd.to_numeric(v, errors='coerce').astype(float)
        n_base = len(v)
        v = v.dropna()
        q = v.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_numpy() if len(v) else np.full(7, np.nan)
        return dict(variable=var, name=vname(var), group=group, n_base=n_base, n=len(v), mean=v.mean(), sd=v.std(ddof=1), min=v.min(),
                    p01=q[0], p05=q[1], p25=q[2], p50=q[3], p75=q[4], p95=q[5], p99=q[6], max=v.max(), skew=v.skew(),
                    share_zero=float((v == 0).mean()) if len(v) else np.nan)
    for var in DESC_VARS:
        rows.append(one(P5[var], var, '全部'))
        for m, g in P5.groupby('month', sort=True):
            rows.append(one(g[var], var, m))
    rows.append(one(P[X3], X3, '至少 3 份：全部'))
    for m, g in P.groupby('month', sort=True):
        rows.append(one(g[X3], X3, f'至少 3 份：{m}'))
    return pd.DataFrame(rows)


def corr(P5):
    """主样本上每一对变量：两者都有定义的观测上的 Pearson 和秩相关（x.rank().corr(y.rank())，并列取平均秩）；全部、逐月、逐月平均。"""
    rows = []
    for a, b in CORR_PAIRS:
        def one(d, group):
            d = d[[a, b]].astype(float).dropna()
            if len(d) < 3:
                return dict(var1=a, var2=b, group=group, n=len(d), pearson=np.nan, spearman=np.nan)
            return dict(var1=a, var2=b, group=group, n=len(d), pearson=float(d[a].corr(d[b])), spearman=float(d[a].rank().corr(d[b].rank())))
        rows.append(one(P5, '全部'))
        mon = [one(g, m) for m, g in P5.groupby('month', sort=True)]
        rows += mon
        mm = pd.DataFrame(mon)
        rows.append(dict(var1=a, var2=b, group='逐月平均', n=int(mm.n.sum()), pearson=mm.pearson.mean(), spearman=mm.spearman.mean()))
    t = pd.DataFrame(rows)
    t['var1_name'] = t.var1.map(vname)
    t['var2_name'] = t.var2.map(vname)
    return t[['var1', 'var1_name', 'var2', 'var2_name', 'group', 'n', 'pearson', 'spearman']]


def sample_steps(U, cd, P, P5, res):
    key = lambda d: set(zip(d.stock_code, d.month))  # noqa: E731
    cd_def, js_def = key(cd[cd.CD_S.notna()]), key(U[U.JS_S.notna()])
    base = [Y, X] + BASE + ['sw']
    rows = [('1 上游 abvol 面板（逻辑分歧度 JS_S 有定义的公司月，2024-01 至 2024-12 月末）', len(U)),
            ('2 入选研报表（variant == S）中的公司月', len(cd)),
            ('3 其中余弦分歧度 CD_S 有定义（图非空研报 ≥ 3 份）', len(cd_def)),
            ('4 3 与 1 的交集（应等于 1 和 3）', len(cd_def & js_def)),
            ('5 CD_S 有定义而 JS_S 无定义（应为 0）', len(cd_def - js_def)),
            ('6 JS_S 有定义而 CD_S 无定义（应为 0）', len(js_def - cd_def)),
            ('7 面板中 CD_S 有定义（至少 3 份：稳健性 B3 的样本）', int(P.CD_S.notna().sum())),
            ('8 其中 CD_S_B5 有定义（图非空研报 ≥ 5 份）= 主样本', len(P5)),
            ('9 7 → 8 剔除的公司月（图非空研报 3–4 份）', int(P.CD_S.notna().sum()) - len(P5)),
            ('10 主样本的公司数', int(P5.stock_code.nunique())),
            ('11 CD_S_B5 与 JS_S_B5 有定义的公司月逐个相同（1 = 是）', int(P.CD_S_B5.notna().equals(P.JS_S_B5.notna()))),
            ('12 主样本中被解释变量 AB_CUR 有定义', int(P5[Y].notna().sum())),
            ('13 主样本中 AB_CUR、基础控制变量、行业都有定义（设定②③⑤的回归样本，剔除单例前）', int(P5[base].notna().all(axis=1).sum())),
            ('14 13 且 LN_AFD、ENT_POOL 有定义（设定④，剔除单例前）', int(P5[base + ['LN_AFD', 'ENT_POOL']].notna().all(axis=1).sum())),
            ('15 13 且当月市场变量都有定义（设定⑥，剔除单例前）', int(P5[base + MKT].notna().all(axis=1).sum())),
            ('16 面板中上月异常成交额 AB_PREV 有定义', int(P[PREV].notna().sum())),
            ('17 主样本中 AB_PREV 有定义', int(P5[PREV].notna().sum())),
            ('18 13 且 AB_PREV 有定义（稳健性 add_ab_prev，剔除单例前）', int(P5[base + [PREV]].notna().all(axis=1).sum())),
            ('19 主样本中月末 t 为 2024 年 9–11 月的公司月（稳健性 drop_sep_nov 中剔除）', int(P5.month.isin(DROP_CUR).sum()))]
    i = len(rows) + 1
    for _, r in res['reg'].iterrows():
        rows.append((f'{i} 最终观测数：reg.csv 设定{int(r.spec)}（剔除单例 {int(r.n_singletons)} 个后）', int(r.n)))
        i += 1
    for _, r in res['robust'].iterrows():
        rows.append((f'{i} 最终观测数：稳健性第 {int(r.no)} 行 {r.case}（剔除单例 {int(r.n_singletons)} 个后）', int(r.n)))
        i += 1
    for _, r in res['compare_js'].iterrows():
        rows.append((f'{i} 最终观测数：compare_js {r.x} 设定{int(r.spec)}', int(r.n)))
        i += 1
    s = res['fm'].iloc[-1]
    rows.append((f'{i} 最终观测数：fm.csv 逐月截面（设定③）12 个月合计', int(s.n)))
    i += 1
    for _, r in res['fe_r2'][res['fe_r2'].row == 1].iterrows():
        rows.append((f'{i} 最终观测数：fe_r2 {r["sample"]} {r.firms}（不剔除单例）', int(r.n)))
        i += 1
    return pd.DataFrame(rows, columns=['step', 'n'])


# ---------------------------------------------------------------- 衔接核对
def link_checks(U, cd, P, P5, reg, cmp, rob):
    out = {}
    d = (P.CD_S - P.CD_S_SHARE).abs()
    out['count_vs_share_max_abs_diff'] = float(d.max())
    out['count_vs_share_n_compared'] = int(d.notna().sum())
    out['cd_defined_equals_js_defined'] = bool(P.CD_S.notna().equals(P.JS_S.notna())) and \
        int(cd.CD_S.notna().sum()) == int(P.CD_S.notna().sum())
    out['cd_b5_defined_equals_js_b5_defined'] = bool(P.CD_S_B5.notna().equals(P.JS_S_B5.notna()))
    out['n_cd_defined'] = int(P.CD_S.notna().sum())
    out['n_main_sample'] = len(P5)
    out['n_cd_equals_n_sel_nonempty'] = bool((P.n_cd == P.n_sel_nonempty).all())
    # 上月异常成交额：同一公司 t−1 月也在面板里时，AB_PREV(t) 应等于该行的 AB_CUR（同一函数、窗口整体前移一个月）
    Q = P[['stock_code', 'month', 'AB_CUR', 'n_CUR', 'n_P12L']].copy()
    Q['month'] = [str(pd.Period(m, 'M') + 1) for m in Q.month]
    j = P[['stock_code', 'month', PREV, 'n_PREV', 'n_P12LL']].merge(Q, on=['stock_code', 'month'], how='inner')
    a, b = j[PREV].to_numpy(float), j.AB_CUR.to_numpy(float)
    out['ab_prev_vs_ab_cur_of_prev_row'] = dict(
        n_pairs=len(j), n_cells_not_identical=int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum()),
        n_days_not_identical=int(((j.n_PREV != j.n_CUR) | (j.n_P12LL != j.n_P12L)).sum()))
    out['ab_prev_n_defined_panel'] = int(P[PREV].notna().sum())
    out['ab_prev_n_defined_main'] = int(P5[PREV].notna().sum())
    out['ab_prev_n_defined_with_prev_month_days_lt_10'] = int((P[PREV].notna() & (P.n_PREV < 10)).sum())
    out['compare_js_cd_rows_equal_reg'] = [dict(spec=int(r.spec), coef=r.coef, coef_reg=float(reg[reg.spec == r.spec].coef.iloc[0]))
                                           for _, r in cmp[cmp.x == X].iterrows()]
    m5 = reg[reg.spec == 5].iloc[0]
    out['robust_main_equals_reg_spec5'] = dict(coef=float(rob.coef.iloc[0]), coef_reg=float(m5.coef), n=int(rob.n.iloc[0]), n_reg=int(m5.n))
    out['all_ok'] = bool(out['count_vs_share_max_abs_diff'] < 1e-10 and out['cd_defined_equals_js_defined'] and out['n_cd_equals_n_sel_nonempty']
                         and out['cd_b5_defined_equals_js_b5_defined']
                         and out['ab_prev_vs_ab_cur_of_prev_row']['n_cells_not_identical'] == 0
                         and out['ab_prev_vs_ab_cur_of_prev_row']['n_days_not_identical'] == 0
                         and all(r['coef'] == r['coef_reg'] for r in out['compare_js_cd_rows_equal_reg'])
                         and out['robust_main_equals_reg_spec5']['coef'] == out['robust_main_equals_reg_spec5']['coef_reg']
                         and out['robust_main_equals_reg_spec5']['n'] == out['robust_main_equals_reg_spec5']['n_reg'])
    return out


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples
    from src.studies.category_divergence_cos_abvol import selfcheck
    t0 = time.perf_counter()
    up, U, sel = K.load_upstream(sample, version)
    cd = K.month_cd(sel)
    print(f'上游面板 {len(U)} 行；入选研报 {len(sel)} 份、{len(cd)} 个公司月，其中 CD_S 有定义 {int(cd.CD_S.notna().sum())} 个、'
          f'CD_S_B5 有定义 {int(cd.CD_S_B5.notna().sum())} 个')
    mk = V.Market()
    print(f'日行情 {mk.n_rows} 行（{time.perf_counter() - t0:.1f} 秒）')
    P = build_panel(U, cd, mk)
    P5 = main_sample(P)
    res = {}
    res['reg'], res['reg_controls'] = main_regs(P5)
    res['compare_js'] = compare_js(P5)
    res['fm'] = fama_macbeth(P5)
    res['robust'] = robust(P, P5)
    res['fe_r2'], res['fe_r2_decomp'] = fe_r2(P)
    res['desc_vars'] = describe(P, P5)
    res['desc_corr'] = corr(P5)
    res['sample_steps'] = sample_steps(U, cd, P, P5, res)
    link = link_checks(U, cd, P, P5, res['reg'], res['compare_js'], res['robust'])
    if not link['all_ok']:
        print(f'警告：衔接核对有不一致，见 manifest.json 的 link_checks：{json.dumps(link, ensure_ascii=False, default=str)[:2000]}')

    out.mkdir(parents=True, exist_ok=True)
    stale = out / 'contemporaneous.csv'  # 改口径后不再输出（同期关系已并入主回归）
    if stale.exists():
        stale.unlink()
    P.to_parquet(out / 'panel.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    secs = round(time.perf_counter() - t0, 1)
    man = dict(study='category_divergence_cos_abvol', sample=sample, version=version,
               upstream=dict(panel=str((up / 'panel.parquet').as_posix()),
                             stock_selected='category_divergence_monthly/<样本>_<版本>/stock_selected.parquet（variant == S）',
                             daily='src.config.DAILY（日行情，算上月异常成交额 AB_PREV）'),
               runtime_seconds=secs, market=dict(rows=mk.n_rows, codes=mk.n_codes, days=len(mk.cal), first=mk.cal[0], last=mk.cal[-1]),
               n_panel=len(P), n_cd=int(P.CD_S.notna().sum()), n_main=len(P5),
               n_main_firms=int(P5.stock_code.nunique()), sample_steps=res['sample_steps'].to_dict('records'),
               link_checks=link,
               params=dict(indicator=X, indicator_robust_b3=X3, main_sample='CD_S_B5 有定义（图非空入选研报 ≥ 5 份）',
                           vector='五大类影响因素数量 ' + '、'.join(K.C.MCOLS) + '（不归一化）', min_reports=K.MIN_N_HIGH,
                           min_reports_robust=K.MIN_N, y=Y, base_controls=BASE, cur_market_vars=MKT, cur_return_vars=RET3,
                           ab_prev=dict(col=PREV, rule='= AB_CUR 整体前移一个月：ln(月 t−1 有效日日均成交额 ÷ t−13 至 t−2 有效日日均成交额)，'
                                                       '月 t−1 有效日 ≥ 1、分母有效日 ≥ 60（abvol 的 AB_CUR 规则）'),
                           drop_cur_months=list(DROP_CUR), specs={k: dict(fe=v[0], controls=v[1]) for k, v in SPECS.items()},
                           robust_fe=FE5, robust_cases=[dict(row=i, case=c[0], y=c[4], x=c[3], controls=c[5]) for i, c in enumerate(ROBUST_CASES, 1)],
                           fm_spec=3, fe_r2_rows={no: lab for no, _, lab in FE_ROWS}),
               notes=docs.NOTES, files=docs.FILES)
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    samples.write_manifest(out, **man)
    selfcheck.main(out)
    docs.write_readme(out)
    print(f'输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return res
