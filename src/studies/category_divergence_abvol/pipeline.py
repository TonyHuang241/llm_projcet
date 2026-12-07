"""category_divergence_abvol 的主流程：建面板、做全部回归和描述统计、写输出和说明（口径见本目录 __init__.py 开头）。"""
import json
import time

import numpy as np
import pandas as pd

from src.ols import fit, t_pvalue
from src.studies.category_divergence_abvol import compute as K
from src.studies.category_divergence_abvol import docs
from src.studies.category_divergence_volume import compute as V
from src.studies.category_divergence_volume import pipeline as VP

CSV_KW = dict(index=False, encoding='utf-8-sig', lineterminator='\n')

XS = ['QD_S', 'JS_S']  # 每个回归只放其中一个；各自在自己有定义的公司月上回归
XNAME = {'QD_S': '修正平方距离', 'JS_S': '逻辑分歧度'}
Y = 'AB_NEXT'
CUR = 'AB_CUR'
CTRL = list(VP.CTRL_M)  # LN_TURN_CUR、RET_SD_CUR、RET_CUR、ABS_RET_CUR、LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN
SPECS = {**{k: v for k, v in VP.SPECS_M.items()}, 6: (['month', 'sw'], CTRL + [CUR])}
SIMPLE_CTRL = ['LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']
CNAME = {**VP.CNAME, 'AB_CUR': '当月异常成交额', 'AB6_CUR': '当月异常成交额（分母此前 6 个月）'}
YNAME = {'AB_NEXT': '下月异常成交额', 'AB_CUR': '当月异常成交额', 'AB6_NEXT': '下月异常成交额（分母此前 6 个月）',
         'AB_NEXT2': '下下月（t+2）异常成交额', 'LN_TURN_NEXT': 'ln 下月换手率'}
FE_NAME = VP.FE_NAME
SPEC_NOTE = {5: '公司固定效应 + 滞后被解释变量（当月换手率），T 只有 12，存在动态面板（Nickell）偏误，只作参考',
             6: '设定③ + 当月异常成交额（滞后被解释变量）'}
ROBUST_KEYS = ['main', 'B5', 'noQ1', 'den6', 'y_t2', 'y_turn', 'drop_next_sep_nov', 'spec3_on_spec6_sample']
DROP_NEXT = ('2024-09', '2024-10', '2024-11')


def spec_desc(fe, ctrl):
    return '+'.join(FE_NAME[f] for f in fe) or '无', '、'.join(CNAME.get(c, c) for c in ctrl) or '无'


def reg_row(d, y, x, ctrl, fe, **meta):
    core, rows, s = V.reg(d, y, x, ctrl, fe, 'stock_code')
    fe_d, c_d = spec_desc(fe, ctrl)
    out = dict(**meta, x=x, x_name=XNAME.get(x, x), y=y, y_name=YNAME.get(y, y), fe=fe_d, controls=c_d)
    keys = ['coef', 'se', 't', 'p', 'n', 'n_firms', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd',
            'se_hc1', 't_hc1']
    out.update({k: core.get(k, np.nan) for k in keys})
    return out, rows, s


# ---------------------------------------------------------------- 面板
def build_panel(U, mk):
    P = U[K.KEEP].copy().reset_index(drop=True)
    P = P.join(K.money_vars(P, mk))
    P = K.add_ab(P)
    P['in_qd_sample'] = P.QD_S.notna()
    return P


# ---------------------------------------------------------------- 回归
def main_regs(P):
    rows, ctrl_rows = [], []
    for x in XS:
        for no, (fe, ctrl) in SPECS.items():
            r, terms, _ = reg_row(P, Y, x, ctrl, fe, spec=no)
            r['note'] = SPEC_NOTE.get(no, '')
            rows.append(r)
            if no in (3, 6):
                for t in terms:
                    ctrl_rows.append(dict(x=x, x_name=XNAME[x], spec=no, term=t['X'], term_name=XNAME.get(t['X'], CNAME.get(t['X'], t['X'])),
                                          coef=t['coef'], se=t['se'], t=t['t'], p=t['p'], n=t['n']))
    return pd.DataFrame(rows), pd.DataFrame(ctrl_rows)


def same_sample(P):
    d = P[P.QD_S.notna()]
    rows = []
    for x in XS:
        for no in (3, 6):
            fe, ctrl = SPECS[no]
            r, _, _ = reg_row(d, Y, x, ctrl, fe, sample='QD_S 有定义的公司月', spec=no)
            rows.append(r)
    return pd.DataFrame(rows)


def fama_macbeth(P):
    """逐月截面：设定③ / ⑥ 去掉月份固定效应（申万一级行业固定效应 + 控制变量），指标在当月样本内标准化，按公司聚类（一家公司一个观测，
    即 HC1 型）。每 指标 × 设定 再给 12 个系数的均值（Fama-MacBeth）。"""
    rows = []
    for x in XS:
        for no in (3, 6):
            _, ctrl = SPECS[no]
            for m, g in P.groupby('month', sort=True):
                r, _ = fit(g, Y, [x], ctrl, ['sw'], 'stock_code', standardize=True)
                r = r[0] if r else {}
                rows.append(dict(x=x, x_name=XNAME[x], spec=no, month=m, coef=r.get('coef', np.nan), se=r.get('se', np.nan),
                                 t=r.get('t', np.nan), p=r.get('p', np.nan), n=r.get('n', np.nan), r2=r.get('r2', np.nan)))
    t = pd.DataFrame(rows)
    summ = []
    for (x, no), g in t.groupby(['x', 'spec'], sort=False):
        v = g.coef.dropna()
        se = v.std(ddof=1) / np.sqrt(len(v))
        tt = v.mean() / se
        summ.append(dict(x=x, x_name=XNAME[x], spec=no, month='均值（Fama-MacBeth）', coef=v.mean(), se=se, t=tt, p=t_pvalue(tt, len(v) - 1),
                         n=int(g.n.sum()), n_months=len(v), n_pos=int((v > 0).sum()), n_sig_pos_5pct=int(((g.p < 0.05) & (g.coef > 0)).sum()),
                         coef_median=float(v.median())))
    return pd.concat([t, pd.DataFrame(summ)], ignore_index=True)


def contemporaneous(P):
    fe = ['month', 'sw']
    rows = []
    for x in XS:
        for key, lab, ctrl in (('full', '完整版：设定③的固定效应和控制变量（当月换手率、当月收益类与被解释变量同期）', CTRL),
                               ('simple', '简化版：月份 + 行业固定效应 + ln 市值、ln 券商数、ln 图大小、研报年龄', SIMPLE_CTRL)):
            r, _, _ = reg_row(P, CUR, x, ctrl, fe, case=key, case_name=lab)
            rows.append(r)
    return pd.DataFrame(rows)


def robust(P):
    fe = SPECS[3][0]
    nxt = P.month_next
    cases = [('main', '主设定（同 reg.csv）', lambda x: P, Y, CUR),
             ('B5', '至少 5 份研报（逻辑分歧度：JS_S_B5 有定义；修正平方距离：QD_S_B5 有定义）',
              lambda x: P[P.JS_S_B5.notna()] if x == 'JS_S' else P[P.QD_S_B5.notna()], Y, CUR),
             ('noQ1', '去掉 2024 年 1–3 月末', lambda x: P[P.month >= '2024-04'], Y, CUR),
             ('den6', '分母改为此前 6 个月：被解释变量 AB6_NEXT，⑥ 的当月异常成交额也换成 AB6_CUR', lambda x: P, 'AB6_NEXT', 'AB6_CUR'),
             ('y_t2', '被解释变量改为下下月（t+2）异常成交额 AB_NEXT2（分母仍为 t−11 至 t）', lambda x: P, 'AB_NEXT2', CUR),
             ('y_turn', '被解释变量换回 ln 下月换手率 LN_TURN_NEXT（原研究乙的主设定，作对照）', lambda x: P, 'LN_TURN_NEXT', CUR),
             ('drop_next_sep_nov', '去掉下月为 2024 年 9–11 月的公司月（月末 t = 2024-08 至 2024-10）', lambda x: P[~nxt.isin(DROP_NEXT)], Y, CUR),
             ('spec3_on_spec6_sample', '设定③限定在 ⑥ 的样本上（当月异常成交额有定义），只报 ③，用来区分 ⑥ 的变化来自控制变量还是样本',
              lambda x: P[P[CUR].notna()], Y, CUR)]
    rows = []
    for key, lab, dfun, y, cur in cases:
        for x in XS:
            for no in (3, 6):
                if key == 'spec3_on_spec6_sample' and no == 6:
                    continue
                ctrl = CTRL + ([cur] if no == 6 else [])
                r, _, _ = reg_row(dfun(x), y, x, ctrl, fe, case=key, case_name=lab, spec=no)
                rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 描述统计
DESC_VARS = ['AB_NEXT', 'AB_CUR', 'QD_S', 'JS_S', 'AB6_NEXT', 'AB6_CUR', 'AB_NEXT2', 'LN_TURN_NEXT', 'LN_TURN_CUR']


def describe(P):
    rows = []

    def one(v, var, group):
        v = pd.to_numeric(v, errors='coerce').astype(float)
        n_base = len(v)
        v = v.dropna()
        q = v.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_numpy() if len(v) else np.full(7, np.nan)
        return dict(variable=var, name=YNAME.get(var, XNAME.get(var, CNAME.get(var, var))), group=group, n_base=n_base, n=len(v),
                    mean=v.mean(), sd=v.std(ddof=1), min=v.min(), p01=q[0], p05=q[1], p25=q[2], p50=q[3], p75=q[4], p95=q[5], p99=q[6],
                    max=v.max(), skew=v.skew(), share_neg=float((v < 0).mean()) if len(v) else np.nan)
    for var in DESC_VARS:
        rows.append(one(P[var], var, '全部'))
        for m, g in P.groupby('month', sort=True):
            rows.append(one(g[var], var, m))
    return pd.DataFrame(rows)


CORR_PAIRS = [('AB_NEXT', 'AB_CUR'), ('QD_S', 'AB_CUR'), ('JS_S', 'AB_CUR'), ('QD_S', 'LN_TURN_CUR'), ('JS_S', 'LN_TURN_CUR'),
              ('QD_S', 'JS_S'), ('QD_S', 'AB_NEXT'), ('JS_S', 'AB_NEXT'), ('AB_NEXT', 'LN_TURN_CUR'), ('AB_CUR', 'LN_TURN_CUR')]


def corr(P):
    """每一对变量：全部公司月（两者都有定义）的 Pearson、Spearman（先在这批观测内取秩，平均秩处理并列，再算 Pearson），逐月的同样两种，
    以及 12 个月逐月相关的平均（group = 逐月平均）。"""
    rows = []
    for a, b in CORR_PAIRS:
        def one(d, group):
            d = d[[a, b]].astype(float).dropna()
            if len(d) < 3:
                return dict(var1=a, var2=b, group=group, n=len(d), pearson=np.nan, spearman=np.nan)
            r = d.rank()
            return dict(var1=a, var2=b, group=group, n=len(d), pearson=float(np.corrcoef(d[a], d[b])[0, 1]),
                        spearman=float(np.corrcoef(r[a], r[b])[0, 1]))
        rows.append(one(P, '全部'))
        mon = [one(g, m) for m, g in P.groupby('month', sort=True)]
        rows += mon
        mm = pd.DataFrame(mon)
        rows.append(dict(var1=a, var2=b, group='逐月平均', n=int(mm.n.sum()), pearson=mm.pearson.mean(), spearman=mm.spearman.mean()))
    t = pd.DataFrame(rows)
    t['var1_name'] = [YNAME.get(v, XNAME.get(v, CNAME.get(v, v))) for v in t.var1]
    t['var2_name'] = [YNAME.get(v, XNAME.get(v, CNAME.get(v, v))) for v in t.var2]
    return t[['var1', 'var1_name', 'var2', 'var2_name', 'group', 'n', 'pearson', 'spearman']]


def sample_steps(U, P):
    rows = [('1 上游面板：月度研究主口径中逻辑分歧度 JS_S 有定义的公司月（2024-01 至 2024-12 月末）', len(U)),
            ('2 下月有效交易日 ≥ 10', int((P.n_NEXT >= K.MIN_NEXT_DAYS).sum())),
            ('3 下月异常成交额 AB_NEXT 有定义（2 且此前 12 个月有效日 ≥ 60）', int(P.AB_NEXT.notna().sum())),
            ('4 当月异常成交额 AB_CUR 有定义（t−12 至 t−1 有效日 ≥ 60）', int(P.AB_CUR.notna().sum())),
            ('4a 其中当月有效交易日 < 10（AB_CUR 仍有定义，未剔除）', int((P.AB_CUR.notna() & (P.n_CUR < 10)).sum())),
            ('5 AB_NEXT 和设定②的控制变量都有定义（逻辑分歧度 ③ 的回归样本，剔除单例前）', int(P[[Y, 'JS_S'] + CTRL + ['sw']].notna().all(axis=1).sum())),
            ('6 5 且 AB_CUR 有定义（逻辑分歧度 ⑥ 的回归样本，剔除单例前）', int(P[[Y, 'JS_S', CUR] + CTRL + ['sw']].notna().all(axis=1).sum())),
            ('7 修正平方距离 QD_S 有定义（在 1 之内）', int(P.QD_S.notna().sum())),
            ('8 QD_S 有定义且 AB_NEXT 和设定②控制变量都有定义（修正平方距离 ③ 的回归样本，剔除单例前）', int(P[[Y, 'QD_S'] + CTRL + ['sw']].notna().all(axis=1).sum())),
            ('9 8 且 AB_CUR 有定义（修正平方距离 ⑥ 的回归样本，剔除单例前）', int(P[[Y, 'QD_S', CUR] + CTRL + ['sw']].notna().all(axis=1).sum())),
            ('10 JS_S_B5 有定义', int(P.JS_S_B5.notna().sum())), ('11 QD_S_B5 有定义', int(P.QD_S_B5.notna().sum())),
            ('12 AB6_NEXT 有定义', int(P.AB6_NEXT.notna().sum())), ('13 AB6_CUR 有定义', int(P.AB6_CUR.notna().sum())),
            ('14 AB_NEXT2 有定义', int(P.AB_NEXT2.notna().sum())),
            ('15 下月为 2024 年 9–11 月的公司月（稳健性中剔除）', int(P.month_next.isin(DROP_NEXT).sum()))]
    return pd.DataFrame(rows, columns=['step', 'n'])


# ---------------------------------------------------------------- 衔接核对
def link_checks(U, P, reg, rob, up):
    out = {'money_recheck_vs_upstream_panel': K.recheck_upstream(P, U)}
    rm = pd.read_csv(up / 'robust_month.csv', encoding='utf-8-sig')
    rm = rm[rm.case == 'y_AB_NEXT'].set_index('x')
    rc = []
    for x in XS:
        a = reg[(reg.x == x) & (reg.spec == 3)].iloc[0]
        b = rm.loc[x]
        rc.append(dict(x=x, coef=a.coef, coef_upstream=b.coef, t=a.t, t_upstream=b.t, n=int(a.n), n_upstream=int(b.n),
                       coef_abs_diff=abs(a.coef - b.coef), t_abs_diff=abs(a.t - b.t), n_equal=int(a.n) == int(b.n)))
    out['spec3_vs_upstream_robust_month_y_AB_NEXT'] = rc
    mm = pd.read_csv(up / 'reg_month.csv', encoding='utf-8-sig')
    mm = mm[mm.spec == 3].set_index('x')
    tc = []
    for x in XS:
        a = rob[(rob.case == 'y_turn') & (rob.x == x) & (rob.spec == 3)].iloc[0]
        b = mm.loc[x]
        tc.append(dict(x=x, coef=a.coef, coef_upstream=b.coef, t=a.t, t_upstream=b.t, n=int(a.n), n_upstream=int(b.n),
                       coef_abs_diff=abs(a.coef - b.coef)))
    out['robust_y_turn_spec3_vs_upstream_reg_month_spec3'] = tc
    tol = 1e-10
    out['all_ok'] = bool(all(r['coef_abs_diff'] < tol and r['t_abs_diff'] < 1e-8 and r['n_equal'] for r in rc)
                         and all(r['coef_abs_diff'] < tol and r['n'] == r['n_upstream'] for r in tc)
                         and all(v == 0 for k, v in out['money_recheck_vs_upstream_panel'].items() if k.endswith('not_close_1e-12')))
    return out


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples
    t0 = time.perf_counter()
    up, U = K.load_upstream(sample, version)
    mk = V.Market()
    print(f'上游面板 {len(U)} 行；日行情 {mk.n_rows} 行（{time.perf_counter() - t0:.1f} 秒）')
    P = build_panel(U, mk)
    res = {}
    res['reg'], res['reg_controls'] = main_regs(P)
    res['same_sample'] = same_sample(P)
    res['fm'] = fama_macbeth(P)
    res['contemporaneous'] = contemporaneous(P)
    res['robust'] = robust(P)
    res['desc_vars'] = describe(P)
    res['desc_corr'] = corr(P)
    res['sample_steps'] = sample_steps(U, P)
    link = link_checks(U, P, res['reg'], res['robust'], up)
    if not link['all_ok']:
        print(f'警告：衔接核对有不一致，见 manifest.json 的 link_checks：{json.dumps(link, ensure_ascii=False, default=str)[:2000]}')

    out.mkdir(parents=True, exist_ok=True)
    P.to_parquet(out / 'panel.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    secs = round(time.perf_counter() - t0, 1)
    man = dict(study='category_divergence_abvol', sample=sample, version=version, upstream=str((up / K.UP_FILE).as_posix()),
               runtime_seconds=secs, market=dict(rows=mk.n_rows, codes=mk.n_codes, days=len(mk.cal), first=mk.cal[0], last=mk.cal[-1]),
               n_panel=len(P), n_qd=int(P.QD_S.notna().sum()), sample_steps=res['sample_steps'].to_dict('records'),
               link_checks=link,
               params=dict(indicators=XS, y=Y, cur_control=CUR, min_next_days=K.MIN_NEXT_DAYS, min_prev12_days=K.MIN_P12,
                           min_prev6_days=K.MIN_P6, controls=CTRL, simple_controls=SIMPLE_CTRL, drop_next_months=list(DROP_NEXT),
                           specs={k: dict(fe=v[0], controls=v[1]) for k, v in SPECS.items()}),
               notes=docs.NOTES, files=docs.FILES)
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    samples.write_manifest(out, **man)
    docs.write_readme(out)
    print(f'输出在 {out}（{secs} 秒）')
    return res
