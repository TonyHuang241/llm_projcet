"""category_semdiv_monthly 的计算（口径见本目录 __init__.py）。

入选研报用 category_earnsem_monthly_h12.pipeline 的 load_reports、select_month；研报向量用 category_earnsem_event 的 load_factors、
report_sets（按类别）、pair_mean 和 embed.factor_vectors（读事件版缓存）；研报向量用本模块的 report_vectors（因素去中心、不单位化）；被解释变量、LN_MKCAP、sw、CD
读 h12 的 panel.parquet；回归用 category_divergence_volume.compute.reg，逐月截面用 src.ols.fit（与 h12 相同）。都只调用、不修改。

每一类的回归在“通用列名”的面板上做（DIV_K3、LN_K、LN_NF、AGE 等换成该类的列），再把输出里的列名换回带类别后缀的名字。"""
import json
import time

import numpy as np
import pandas as pd

from src.ols import fit, stars, t_pvalue
from src.studies.category_divergence_volume import compute as V
from src.studies.category_earnsem_monthly_h12 import pipeline as H

STUDY = 'category_semdiv_monthly'
UP_H12 = 'category_earnsem_monthly_h12'
UP_EVENT = H.UP_EVENT
CSV_KW = H.CSV_KW
MONTHS = H.MONTHS
CLS = ['REV', 'COST', 'EXP', 'EARN', 'VAL']
CLS_CAT = {'REV': '收入', 'COST': '成本与毛利', 'EXP': '费用', 'EARN': '盈利与业绩', 'VAL': '公司估值'}
YS, CUR, ALT_AFD, SPECS, SPEC_NOTE, Y_NAME, CASE_NAME = H.YS, H.CUR, H.ALT_AFD, H.SPECS, H.SPEC_NOTE, H.Y_NAME, H.CASE_NAME
CTRL = H.CTRL  # ['LN_MKCAP', 'LN_K', 'LN_NF', 'AGE']（通用名）
XS = H.XS  # {'K3': 'DIV_K3', 'K2': 'DIV_K2', 'K5': 'DIV_K5'}
FM_MIN = H.FM_MIN
GEN = ['SIM', 'DIV', 'DIV_K2', 'DIV_K3', 'DIV_K5', 'K', 'NF', 'AGE', 'LN_K', 'LN_NF', 'SEL_DATE_MIN', 'SEL_DATE_MAX']
H12_CLASS_COLS = ['K', 'NF', 'AGE', 'SEL_DATE_MIN', 'SEL_DATE_MAX', 'SIM', 'SIM_C100', 'SIM_SOFT', 'DIV', 'DIV_SOFT', 'DIV_C100', 'DIV_K2',
                  'DIV_K3', 'DIV_K5', 'DIV_SOFT_K3', 'DIV_C100_K3', 'LN_K', 'LN_NF']
NOT_EST = '不可估计：src.ols.fit 返回空（去缺失、剔除单例后观测数 < 解释变量数 + 5，或 n ≤ 设计矩阵的秩，或聚类数 < 2，或 DIV 在样本内无变化）'


def cname(g, c):
    """通用列名 -> 类别 c 的列名：DIV_K3 -> DIV_REV_K3，SIM -> SIM_REV，LN_K -> LN_K_REV。"""
    return f'DIV_{c}_{g[4:]}' if g.startswith('DIV_K') else f'{g}_{c}'


# ---------------------------------------------------------------- 研报向量与分歧度
def vectors(sample, version):
    """五类各自的研报向量：{类: dict(sets, pos, vec, mu_n)}，因素向量读事件版缓存（文本清单不同就停止）。"""
    from src.config import study_dir
    from src.studies.category_earnsem_event import embed as EM
    from src.studies.category_earnsem_event import pipeline as EV
    cache = study_dir(UP_EVENT, sample, version)
    fac = EV.load_factors(sample, version)
    if set(fac.category.unique()) != set(CLS_CAT.values()):
        raise SystemExit(f'因素表的大类 {sorted(fac.category.unique())} 不是五类')
    texts = sorted(fac.cause.unique())
    ft, fv = cache / 'factor_texts.parquet', cache / 'factor_vectors.npy'
    if not (ft.exists() and fv.exists()):
        raise SystemExit(f'缺少事件版的向量缓存 {ft} / {fv}')
    if pd.read_parquet(ft).text.tolist() != texts:
        raise SystemExit('因素文本清单与事件版的缓存不同，停止（不重新计算向量）')
    V0, info = EM.factor_vectors(texts, cache)
    if info.get('cached') is not True:
        raise SystemExit(f'因素向量没有从缓存读取：{info}')
    ix = {t: i for i, t in enumerate(texts)}
    out = {}
    for c in CLS:
        sets = EV.report_sets(fac, ix, CLS_CAT[c])
        rids, vec = report_vectors(sets, V0)
        out[c] = dict(sets=sets, pos={r: i for i, r in enumerate(rids)}, vec=vec, n_reports=len(sets),
                      n_occ=int(sum(len(s) for s in sets.values())), n_texts=int(len(np.unique(np.concatenate(list(sets.values()))))))
    return out, dict(info=info, n_texts=len(texts), cache=cache)


def report_vectors(sets, V0):
    """研报向量：q_j = 研报 j 各因素 (a_x − mu_c) 的均值，因素和研报两层都不单位化（与 category_peer_momentum 同一口径）。
    返回 (研报顺序, q_j 化为单位长度后的矩阵)；单位化只为直接用内积算余弦相似度，不改变方向。"""
    rids = sorted(sets)
    mu = V0[np.concatenate([sets[r] for r in rids])].mean(axis=0)
    Q = np.vstack([(V0[sets[r]] - mu).mean(axis=0) for r in rids])
    return rids, Q / np.linalg.norm(Q, axis=1, keepdims=True)


def class_measures(sel, R, keys):
    """类别 c 在 326 × 12 每格：n_sel、K、NF、AGE、SEL_DATE_MIN / MAX、SIM（K ≥ 2），以及 DIV、DIV_K2 / K3 / K5、LN_K、LN_NF（通用列名）。
    与 h12 的 firm_month 同一写法（不算 SOFT、C100、CD）。"""
    from src.studies.category_earnsem_event import pipeline as EV
    sets, pos, vec = R['sets'], R['pos'], R['vec']
    sel = sel.assign(_has=sel.report_id.isin(set(pos)))  # 先整体标出 F_i^c 非空的研报（同 h12 的 isin(pos.keys())，只是更快）
    rows = []
    for (sc, m), g in sel.groupby(['stock_code', 'month'], sort=True):
        rec = dict(stock_code=sc, month=m, n_sel=len(g))
        ge = g[g._has]
        k = len(ge)
        rec['K'] = k
        if k:
            rec['NF'] = float(np.mean([len(sets[r]) for r in ge.report_id]))
            rec['AGE'] = float(ge.age.mean())
            rec['SEL_DATE_MIN'], rec['SEL_DATE_MAX'] = ge.date.min(), ge.date.max()
        if k >= 2:
            idx = [pos[r] for r in ge.report_id]
            rec['SIM'] = EV.pair_mean(vec[idx] @ vec[idx].T)
        rows.append(rec)
    fm = pd.DataFrame(rows)
    out = keys.merge(fm, on=['stock_code', 'month'], how='left', validate='1:1')
    if len(fm) != int(out.n_sel.notna().sum()):
        raise SystemExit('有入选研报的公司月不在 326 × 12 里')
    for c in ('n_sel', 'K'):
        out[c] = out[c].fillna(0).astype('int64')
    for c in ('NF', 'AGE', 'SIM'):
        if c not in out:
            out[c] = np.nan
    for c in ('SEL_DATE_MIN', 'SEL_DATE_MAX'):
        if c not in out:
            out[c] = None
    out['DIV'] = -out.SIM
    for th, n in (('K2', 2), ('K3', 3), ('K5', 5)):
        out[f'DIV_{th}'] = out.DIV.where(out.K >= n)
    out['LN_K'] = np.log(out.K.where(out.K > 0))
    out['LN_NF'] = np.log(out.NF)
    return out


def generic(P, c):
    """类别 c 的回归面板：共用列 + 该类的列换回通用名。"""
    return P.assign(**{g: P[cname(g, c)] for g in GEN})


# ---------------------------------------------------------------- 回归
def reg_list():
    """与 h12 的 reg_list 相同，去掉对照指标（measure）一组。"""
    out = []

    def add(group, th, case, no, y, x, sub=None, add_term='', outcome=None):
        fe, _ = SPECS[no]
        out.append(dict(group=group, measure='EMB', threshold=th, case=case, spec=no, y=y, outcome=outcome or y, x=x,
                        ctrl=list(CTRL) + ([add_term] if add_term else []), fe=fe, sub=sub, add_term=add_term))

    for th, x in XS.items():
        for y in YS:
            for no in SPECS:
                add('main' if th == 'K3' else 'threshold', th, 'main', no, y, x)
    for th in ('K3', 'K2'):
        for y in ('EXRET_RF_NEXT', 'EXRET_MKT_NEXT'):
            for no in SPECS:
                add('identity', th, 'identity', no, y, XS[th], outcome='RET_NEXT')
    x = XS['K3']
    for y in YS:
        for case, sub, term in (('add_cur', None, CUR[y]), ('drop_dec', 'drop_dec', ''), ('drop_q1', 'drop_q1', ''), ('add_cd', None, 'CD')):
            for no in (3, 4):
                add('robust', 'K3', case, no, y, x, sub=sub, add_term=term)
        for case, yy in ALT_AFD.get(y, []):
            for no in (3, 4):
                add('robust', 'K3', case, no, yy, x, outcome=y)
    return out


REG_COLS = ['cls', 'group', 'measure', 'threshold', 'case', 'case_name', 'spec', 'outcome', 'y', 'y_name', 'x', 'coef', 'se', 't', 'p', 'stars',
            'n', 'n_firms', 'n_months', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd', 'controls_list', 'fe_list',
            'add_term', 'add_coef', 'add_t', 'add_p', 'estimable', 'n_complete', 'note']


def regress(G, c):
    ren = {g: cname(g, c) for g in GEN}
    rows, terms = [], []
    for q in reg_list():
        d = H.subset(G, q['sub'])
        n_complete = int(d[list(dict.fromkeys([q['y'], q['x']] + q['ctrl'] + q['fe'] + ['stock_code']))].notna().all(axis=1).sum())
        note = ''
        try:
            core, trows, s = V.reg(d, q['y'], q['x'], q['ctrl'], q['fe'], 'stock_code')
        except Exception as e:  # 不退出：记一行不可估计
            core, trows, s, note = {}, [], None, f'不可估计：回归报错 {type(e).__name__}: {e}'
        est = bool(core) and np.isfinite(core.get('coef', np.nan)) and np.isfinite(core.get('t', np.nan))
        if not est and not note:
            note = NOT_EST
        r = dict(cls=c, **{k: q[k] for k in ('group', 'measure', 'threshold', 'case', 'spec', 'outcome', 'y', 'add_term')})
        r.update(x=ren[q['x']], case_name=CASE_NAME[q['case']], y_name=Y_NAME.get(q['y'], q['y']),
                 controls_list='+'.join(ren.get(k, k) for k in q['ctrl']), fe_list='+'.join(q['fe']))
        for k in ('coef', 'se', 't', 'p', 'n', 'n_firms', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd'):
            r[k] = core.get(k, np.nan) if est else np.nan
        r['stars'] = stars(r['p']) if est and np.isfinite(r['p']) else ''
        r['n_months'] = int(s.month.nunique()) if (s is not None and est) else 0
        tmap = {t['X']: t for t in trows} if est else {}
        for k in ('coef', 't', 'p'):
            r[f'add_{k}'] = tmap[q['add_term']][k] if q['add_term'] in tmap else np.nan
        r.update(estimable=est, n_complete=n_complete, note=note)
        rows.append(r)
        if est:
            terms += [dict(cls=c, group=q['group'], measure=q['measure'], threshold=q['threshold'], case=q['case'], spec=q['spec'], outcome=q['outcome'],
                           y=q['y'], x=ren[q['x']], term=ren.get(t['X'], t['X']), is_core=int(t['X'] == q['x']), coef=t['coef'], se=t['se'], t=t['t'],
                           p=t['p'], stars=stars(t['p']), n=t['n']) for t in trows]
    return pd.DataFrame(rows)[REG_COLS], pd.DataFrame(terms)


def fama_macbeth(G, c, x='DIV_K3'):
    """与 h12 的 fama_macbeth 相同（③ 去掉月份 FE，DIV 月内标准化，公司聚类；汇总只用当月回归观测数 ≥ FM_MIN 的月份），另处理可用月份 < 2 的情形。"""
    xn = cname(x, c)
    out = []
    for y in YS:
        rows = []
        for m, g in G.groupby('month', sort=True):
            try:
                r, _ = fit(g, y, [x], CTRL, ['sw'], 'stock_code', standardize=True)
            except Exception:
                r = []
            r = r[0] if r else {}
            rows.append(dict(cls=c, x=xn, y=y, y_name=Y_NAME[y], row='month', month=m, coef=r.get('coef', np.nan), se=r.get('se', np.nan),
                             t=r.get('t', np.nan), p=r.get('p', np.nan), n=r.get('n', np.nan),
                             n_obs_month=int(g[[y, x] + CTRL + ['sw']].notna().all(axis=1).sum())))
        g = pd.DataFrame(rows)
        g['used'] = (g.n >= FM_MIN) & g.coef.notna()
        out.append(g)
        u = g[g.used]
        v = u.coef
        k = len(v)
        se = v.std(ddof=1) / np.sqrt(k) if k >= 2 else np.nan
        tt = v.mean() / se if k >= 2 else np.nan
        out.append(pd.DataFrame([dict(cls=c, x=xn, y=y, y_name=Y_NAME[y], row='summary', month=f'回归观测数 ≥ {FM_MIN} 的月份',
                                      coef=v.mean() if k else np.nan, se=se, t=tt, p=t_pvalue(tt, k - 1) if k >= 2 else np.nan,
                                      n=int(u.n.sum()), n_months=k, n_pos=int((v > 0).sum()), n_neg=int((v < 0).sum()),
                                      n_sig_pos_10pct=int(((u.p < 0.1) & (u.coef > 0)).sum()), n_sig_neg_10pct=int(((u.p < 0.1) & (u.coef < 0)).sum()),
                                      n_min=int(u.n.min()) if k else np.nan, n_max=int(u.n.max()) if k else np.nan,
                                      months_dropped='、'.join(g.month[~g.used]),
                                      estimable=k >= 2, note='' if k >= 2 else f'不可估计：观测数 ≥ {FM_MIN} 的月份只有 {k} 个')]))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- 描述
DESC_SHARED = ['CD', 'n_sel', 'n_cd', 'LN_MKCAP'] + YS + ['EXRET_RF_NEXT', 'EXRET_MKT_NEXT', 'RM_NEXT', 'AFD_H1_NEXT', 'AFD_H2_NEXT', 'LN_AFD_H1_NEXT',
                                                    'LN_AFD_H2_NEXT', 'AFD_H1_NEXT_FLOW_W', 'AFD_H2_NEXT_FLOW_W', 'AFD_H1_NEXT_B3_W', 'AFD_H2_NEXT_B3_W'] + list(CUR.values())
DESC_CLS = ['SIM', 'DIV', 'K', 'NF', 'AGE', 'LN_K', 'LN_NF']


def describe(P):
    rows = []
    for c in CLS:
        for th in XS:
            x = cname(f'DIV_{th}', c)
            d = P[P[x].notna()]
            lab = f'{x} 有定义（K ≥ {th[1]}）'
            for v in [cname(g, c) for g in DESC_CLS] + DESC_SHARED:
                rows.append(dict(cls=c, **H.dist_row(v, lab, d[v], int(d.loc[d[v].notna(), 'stock_code'].nunique()))))
        x = cname('DIV_K3', c)
        k3 = P[P[x].notna()]
        for m, g in k3.groupby('month', sort=True):
            for v in [cname('DIV', c), cname('K', c), 'AFD_H1_NEXT_W', 'AFD_H2_NEXT_W', 'RET_NEXT']:
                rows.append(dict(cls=c, **H.dist_row(v, f'{x} 有定义 {m}', g[v], int(g.loc[g[v].notna(), 'stock_code'].nunique()))))
    return pd.DataFrame(rows)


CORR_GEN = ['DIV_K3', 'SIM', 'CD', 'AFD_H1_NEXT_W', 'AFD_H2_NEXT_W', 'AFD_H1_CUR_W', 'AFD_H2_CUR_W', 'RET_NEXT', 'EXRET_MKT_NEXT', 'AR_CAPM_NEXT',
            'AR_FF3_NEXT', 'LN_VOL_NEXT', 'LN_IVOL_NEXT', 'AB_NEXT', 'LN_MKCAP', 'LN_K', 'LN_NF', 'AGE']


def pair_corr(a, b):
    m = a.notna() & b.notna()
    n = int(m.sum())
    if n < 3:
        return np.nan, np.nan, n
    return float(a[m].corr(b[m])), float(a[m].corr(b[m], method='spearman')), n


def correlations(P):
    """长表：section = within（各类主样本内变量两两相关）、cross_class（五类 DIV 两两之间，在两类都有定义的公司月上）、div_cd（各类 DIV 与 CD）。"""
    rows = []
    for c in CLS:
        G = generic(P, c)
        k3 = G[G.DIV_K3.notna()]
        for i, a in enumerate(CORR_GEN):
            for b in CORR_GEN[i + 1:]:
                pe, sp, n = pair_corr(k3[a], k3[b])
                na, nb = (cname(v, c) if v in GEN else v for v in (a, b))
                rows += [dict(section='within', cls=c, sample=f'{cname("DIV_K3", c)} 有定义（主样本）', method=mth, var1=na, var2=nb, corr=val, n_pairs=n)
                         for mth, val in (('pearson', pe), ('spearman', sp))]
    for th in ('K3', 'K2', 'K5'):
        for i, a in enumerate(CLS):
            for b in CLS[i + 1:]:
                xa, xb = cname(f'DIV_{th}', a), cname(f'DIV_{th}', b)
                pe, sp, n = pair_corr(P[xa], P[xb])
                rows += [dict(section='cross_class', cls=f'{a}-{b}', sample=f'两类 DIV_{th} 都有定义', method=mth, var1=xa, var2=xb, corr=val, n_pairs=n)
                         for mth, val in (('pearson', pe), ('spearman', sp))]
        for c in CLS:
            x = cname(f'DIV_{th}', c)
            pe, sp, n = pair_corr(P[x], P.CD)
            rows += [dict(section='div_cd', cls=c, sample=f'{x} 与 CD 都有定义', method=mth, var1=x, var2='CD', corr=val, n_pairs=n)
                     for mth, val in (('pearson', pe), ('spearman', sp))]
    return pd.DataFrame(rows)


def sample_steps(P, reg):
    rows = []

    def add(c, section, step, month, mask):
        x = P[mask]
        rows.append(dict(cls=c, section=section, step=step, month=month, n=int(len(x)), n_firms=int(x.stock_code.nunique())))

    allm = pd.Series(True, index=P.index)
    for c in CLS:
        K = P[cname('K', c)]
        add(c, '样本形成', '326 家公司 × 12 个月', '全部', allm)
        add(c, '样本形成', '当月有样本研报（n_sel ≥ 1）', '全部', P.n_sel >= 1)
        for n in (1, 2, 3, 5):
            add(c, '样本形成', f'有{CLS_CAT[c]}类因素的当月入选研报 K ≥ {n}', '全部', K >= n)
        add(c, '样本形成', 'K ≥ 3 且 CD 缺失', '全部', (K >= 3) & P.CD.isna())
        add(c, '样本形成', 'K ≥ 2 且 LN_MKCAP 缺失', '全部', (K >= 2) & P.LN_MKCAP.isna())
        add(c, '样本形成', 'K ≥ 2 且 sw 缺失', '全部', (K >= 2) & P.sw.isna())
        add(c, '样本形成', 'K ≥ 2 且不在 h12 面板的 K ≥ 2 样本（被解释变量取自 h12 对 326 × 12 的补算）', '全部', (K >= 2) & (P.K_EARN < 2))
        add(c, '样本形成', 'K ≥ 2 且不在 cos_outcomes 面板（市场变量为 h12 补算）', '全部', (K >= 2) & ~P.in_cos_panel)
        for th in XS:
            x = cname(f'DIV_{th}', c)
            for y in YS + ['EXRET_RF_NEXT', 'EXRET_MKT_NEXT', 'LN_AFD_H1_NEXT', 'LN_AFD_H2_NEXT', 'AFD_H1_NEXT_FLOW_W', 'AFD_H2_NEXT_FLOW_W',
                           'AFD_H1_NEXT_B3_W', 'AFD_H2_NEXT_B3_W', 'CD'] + list(CUR.values()):
                add(c, f'变量非缺失（{x}）', y, '全部', P[x].notna() & P[y].notna())
        x3 = cname('DIV_K3', c)
        for m in MONTHS:
            mm = P.month == m
            add(c, '各月公司月数', '当月有样本研报', m, mm & (P.n_sel >= 1))
            for n in (1, 2, 3, 5):
                add(c, '各月公司月数', f'K ≥ {n}', m, mm & (K >= n))
            for y in YS:
                add(c, '各月公司月数', f'{x3} 且 {y} 有定义', m, mm & P[x3].notna() & P[y].notna())
    out = pd.DataFrame(rows)
    mr = reg[reg.group.isin(['main', 'threshold'])][['cls', 'threshold', 'spec', 'y', 'n', 'n_firms', 'n_singletons', 'estimable']]
    mr = mr.assign(section='最终回归观测数（剔除单例后）', step=lambda t: t.threshold + '、设定' + t.spec.astype(str) + '：' + t.y, month='全部')
    return pd.concat([out, mr[['cls', 'section', 'step', 'month', 'n', 'n_firms', 'n_singletons', 'estimable']]], ignore_index=True)


# ---------------------------------------------------------------- 说明
def write_notes(out, man):
    nd = man['n_defined']
    lines = [
        'category_semdiv_monthly：五个大类各自的当月研报语义分歧度 DIV^c 与月 t+1 的预测离散度（H1 / H2）、收益等（公司 × 月）',
        '',
        '一、解释变量（类别 c = REV 收入、COST 成本与毛利、EXP 费用、EARN 盈利与业绩、VAL 公司估值；326 家公司 × 12 个月）',
        '  因素集合 F_i^c：研报 i 中 layer = 0、effect 为类别 c 种子词的边的不同 cause（个数即 reports.parquet 的 m_REV … m_VAL）。',
        '  研报向量：因素的 bge-base-zh-v1.5 向量（category_earnsem_event 的缓存，只读）减去该类自己的 mu_c（全样本每一次“研报 × 类别 c 因素”出现各计一次的均值）',
        '    后不单位化，研报内取均值（也不单位化）；两篇研报的相似度为研报向量的余弦。',
        '  入选研报：公司 f、月 t 发布日在月 t 当月内的样本研报，每家券商最新一份（与 h12 同一选法），其中 F_i^c 非空的为入选研报，篇数 K^c（列 K_c）。',
        '  SIM_c = 入选研报向量两两余弦相似度的均值（K^c ≥ 2）；DIV_c = −SIM_c；DIV_c_K2 / DIV_c_K3（主）/ DIV_c_K5 = K^c ≥ 2 / 3 / 5 时的 DIV_c。',
        '  控制变量：LN_MKCAP（各类相同）、LN_K_c = ln K^c、LN_NF_c = ln(入选研报类别 c 因素个数的均值)、AGE_c = 入选研报发布日距月 t 月末的平均天数。',
        '  CD：与 h12 相同（同一批当月研报中图非空的 ≥ 3 篇，五类因素个数向量两两余弦均值被 1 减），各类共用。',
        '  EARN 一类与 category_earnsem_monthly_h12 的 K、NF、AGE、LN_K、LN_NF 逐格相同（selfcheck.csv）；SIM、DIV 因向量口径不同（h12 因素单位化）而不同。',
        '',
        '二、被解释变量：全部读 category_earnsem_monthly_h12 的 panel.parquet（AFD_H1 / H2 的下月值、缩尾、当月值、替代版本，RET、AR_CAPM、AR_FF3、',
        '  LN_VOL、LN_IVOL、AB 及当月值，EXRET），以及 LN_MKCAP、sw、CD；h12 对 326 × 12 全部公司月都算了这些变量。',
        '',
        '三、回归（与 h12 相同，每一类各一套；category_divergence_volume.compute.reg：DIV 在回归样本内标准化，公司聚类 CR1，先反复剔除单例）',
        '  ② 月份 FE + 控制变量；③ ② + 申万一级行业 FE；④ 公司 + 月份 FE + 控制变量。',
        '  reg.csv：cls = 类别；group = main（DIV_c_K3）、threshold（DIV_c_K2、DIV_c_K5）、identity（EXRET 恒等核对）、robust（DIV_c_K3，③④）；',
        '    case = main、add_cur、drop_dec、drop_q1、add_cd、b3、ln_afd、flow、identity；estimable = False 的行是无法估计的回归（note 写原因，',
        '    n_complete = 去缺失后、剔除单例前的观测数）。不做对照指标 SOFT、C100。',
        f'  fm.csv：逐月截面（③ 去掉月份 FE，DIV 月内标准化），汇总只用当月回归观测数 ≥ {FM_MIN} 的月份；可用月份 < 2 时 estimable = False。',
        '  desc_corr.csv：长表，section = within（各类主样本内）、cross_class（五类 DIV 两两，在两类都有定义的公司月上，n_pairs 为重合公司月数）、div_cd（各类 DIV 与 CD）。',
        '',
        '四、主样本（DIV_c_K3 有定义）公司月数：' + '、'.join(f'{c} {nd[c]["K3"]}' for c in CLS) + '；K ≥ 2：' + '、'.join(f'{c} {nd[c]["K2"]}' for c in CLS)
        + '；K ≥ 5：' + '、'.join(f'{c} {nd[c]["K5"]}' for c in CLS) + '。',
        '',
        '五、文件：panel.parquet（326 × 12 = 3912 行，五类各一组带后缀的列）、reg.csv、reg_terms.csv（含全部控制变量）、fm.csv、sample_steps.csv、',
        '  desc_vars.csv、desc_corr.csv、selfcheck.csv、manifest.json。',
        '',
        f"运行时间 {man['runtime_seconds']} 秒；自检 {man['selfcheck']['n_ok']}/{man['selfcheck']['n']} 项通过。",
    ]
    (out / '说明.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.config import study_dir
    from src.studies.category_semdiv_monthly import selfcheck as SC
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    fh = study_dir(UP_H12, sample, version) / 'panel.parquet'
    if not fh.exists():
        raise SystemExit(f'缺少 {fh}。请先运行 python run.py study {UP_H12}')
    h12 = pd.read_parquet(fh)
    xr, codes, scode, frep = H.load_reports(sample, version)
    if sorted(h12.code.unique()) != codes or len(h12) != 3912 or h12.duplicated(['code', 'month']).any():
        raise SystemExit('h12 面板不是同样的 326 家公司 × 12 个月')
    sel = H.select_month(xr)
    R, vinfo = vectors(sample, version)
    keys = h12[['code', 'stock_code', 'month']]
    P = h12.drop(columns=H12_CLASS_COLS).copy()
    for c in CLS:
        f = class_measures(sel, R[c], keys)
        if not (f.n_sel.to_numpy() == P.n_sel.to_numpy()).all():
            raise SystemExit(f'{c}：n_sel 与 h12 面板不同')
        for g in GEN:
            P[cname(g, c)] = f[g].to_numpy()
        print(f'{c}：K ≥ 2 / 3 / 5 = {int((f.K >= 2).sum())} / {int((f.K >= 3).sum())} / {int((f.K >= 5).sum())}')
    print(f'入选研报 {len(sel)} 篇；五类分歧度完成（{time.perf_counter() - t0:.1f} 秒）')
    regs, terms, fms = [], [], []
    for c in CLS:
        G = generic(P, c)
        r, tm = regress(G, c)
        regs.append(r)
        terms.append(tm)
        fms.append(fama_macbeth(G, c))
        print(f'{c}：回归 {len(r)} 个（不可估计 {int((~r.estimable).sum())} 个）（{time.perf_counter() - t0:.1f} 秒）')
    reg, terms, fm_tab = pd.concat(regs, ignore_index=True), pd.concat(terms, ignore_index=True), pd.concat(fms, ignore_index=True)
    res = dict(reg=reg, reg_terms=terms, fm=fm_tab, sample_steps=sample_steps(P, reg), desc_vars=describe(P), desc_corr=correlations(P))
    for f in out.iterdir():  # 覆盖本研究自己的输出目录
        if f.is_file():
            f.unlink()
    P.to_parquet(out / 'panel.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    t_main = round(time.perf_counter() - t0, 1)
    chk = SC.run_checks(out, sample, version)
    chk.to_csv(out / 'selfcheck.csv', **CSV_KW)
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1), runtime_before_selfcheck=t_main,
               upstream=dict(reports=frep.as_posix(), factor_vector_cache=vinfo['cache'].as_posix(), h12_panel=fh.as_posix()),
               embedding=vinfo['info'], n_factor_texts=vinfo['n_texts'], n_selected=len(sel), n_panel=len(P), n_codes=len(codes),
               classes={c: dict(category=CLS_CAT[c], n_reports_with_factors=R[c]['n_reports'], n_occurrences_for_mu=R[c]['n_occ'],
                                n_distinct_factors=R[c]['n_texts']) for c in CLS},
               n_defined={c: {th: int(P[cname(f'DIV_{th}', c)].notna().sum()) for th in XS} for c in CLS},
               n_regressions=len(reg), n_not_estimable=int((~reg.estimable).sum()),
               params=dict(specs={k: dict(fe=v[0], note=SPEC_NOTE[k]) for k, v in SPECS.items()}, ys=YS, cur=CUR, alt_afd=ALT_AFD, xs=XS,
                           controls=CTRL, drop_dec=H.DROP_DEC, q1=list(H.Q1), fm_min=FM_MIN),
               selfcheck=dict(n=len(chk), n_ok=int(chk.ok.sum()), failed=chk.loc[~chk.ok, 'item'].tolist()))
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    write_notes(out, man)
    print(f'自检 {int(chk.ok.sum())}/{len(chk)} 项通过；输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return res
