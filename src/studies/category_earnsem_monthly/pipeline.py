"""category_earnsem_monthly 的计算（口径见本目录 __init__.py）。

研报向量、两两相似度直接用 category_earnsem_event.pipeline 的 load_factors、report_sets、report_vectors、bigram_vectors、pair_mean、
soft_sim，因素向量用 category_earnsem_event.embed.factor_vectors 读事件版输出目录里的缓存；回归用 category_divergence_volume.compute.reg；
分组组合用 category_divergence_monthly_returns.compute 的函数。都只调用、不修改。"""
import json
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd

from src.ols import drop_singletons, fit, stars, t_pvalue, winsor, within
from src.studies.category_divergence_monthly_returns import compute as MR
from src.studies.category_divergence_volume import compute as V
from src.studies.category_earnsem_event import embed as EM
from src.studies.category_earnsem_event import pipeline as EV

STUDY = 'category_earnsem_monthly'
UP_EVENT = 'category_earnsem_event'
UP_PANEL = 'category_divergence_cos_outcomes'
UP_SEL = 'category_divergence_monthly'
CSV_KW = EV.CSV_KW
EARN = EV.EARN
MONTHS = [str(p) for p in pd.period_range('2024-01', '2024-12', freq='M')]
Q1 = ('2024-01', '2024-02', '2024-03')
DROP_DEC = '2024-12'
FM_MIN = 30
KM = (100,)
SPECS = {1: (['month'], False), 2: (['month'], True), 3: (['month', 'sw'], True), 4: (['stock_code', 'month'], True)}
SPEC_NOTE = {1: '月份 FE，无控制变量', 2: '① + 控制变量', 3: '② + 申万一级行业 FE', 4: '公司 + 月份 FE + 控制变量'}
YS = ['AFD_NEXT_W', 'AR_CAPM_NEXT', 'AR_FF3_NEXT', 'LN_VOL_NEXT', 'LN_IVOL_NEXT', 'AB_NEXT']
Y_NAME = {'AFD_NEXT_W': '下月预测离散度（缩尾）', 'AR_CAPM_NEXT': '下月 CAPM 累计超额回报（%）', 'AR_FF3_NEXT': '下月 FF3 累计超额回报（%）',
          'LN_VOL_NEXT': '下月波动率 ln(VOL)', 'LN_IVOL_NEXT': '下月特质波动率 ln(IVOL)', 'AB_NEXT': '下月异常成交额',
          'LN_AFD_NEXT': '下月预测离散度 ln(1 + AFD)'}
CUR = {'AFD_NEXT_W': 'AFD_CUR_W', 'AR_CAPM_NEXT': 'AR_CAPM_CUR', 'AR_FF3_NEXT': 'AR_FF3_CUR', 'LN_VOL_NEXT': 'LN_VOL_CUR',
       'LN_IVOL_NEXT': 'LN_IVOL_CUR', 'AB_NEXT': 'AB_CUR'}
CTRL_S = ['LN_MKCAP', 'LN_NB_E', 'LN_UNITS_E', 'AGE_E']
CTRL_NEW = ['LN_MKCAP', 'LN_NB_E_NEW', 'LN_UNITS_E_NEW', 'AGE_E_NEW']
CTRL_ALL = ['LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']
MEAS_S = ['EMB', 'RAW', 'C100', 'BIG', 'SOFT']
CONTRAST = ['SOFT', 'C100', 'BIG', 'RAW', 'EMB_ALLCAT']
UP_COLS = ['stock_code', 'code', 'month', 'sw', 'n_sel', 'n_sel_nonempty', 'LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN', 'CD_S', 'CD_S_B5',
           'AFD_NEXT', 'LN_AFD_NEXT', 'AFD_MAIN', 'LN_AFD', 'AR_CAPM_NEXT', 'AR_FF3_NEXT', 'LN_VOL_NEXT', 'LN_IVOL_NEXT', 'AB_NEXT',
           'AR_CAPM_CUR', 'AR_FF3_CUR', 'LN_VOL_CUR', 'LN_IVOL_CUR', 'AB_CUR']
SEL_COLS = ['report_id', 'stock_code', 'month', 'broker', 'date', 'age', 'm_EARN', 'm']
CASE_NAME = {'main': '主设定', 'add_cd': '加控制 CD_S（五大类数量向量的余弦分歧度）', 'add_cur': '加控制被解释变量的当月值（只做 ③）',
             'drop_dec': '去掉月末 2024-12', 'drop_q1': '去掉 1–3 月末', 'ln_afd': 'AFD 换成 LN_AFD_NEXT'}


# ---------------------------------------------------------------- 读入
def load_inputs(sample, version):
    from src.config import study_dir
    fp = study_dir(UP_PANEL, sample, version) / 'panel.parquet'
    fs = study_dir(UP_SEL, sample, version) / 'stock_selected.parquet'
    for f, s in ((fp, UP_PANEL), (fs, UP_SEL)):
        if not f.exists():
            raise SystemExit(f'缺少 {f}。请先运行 python run.py study {s}')
    up = pd.read_parquet(fp, columns=UP_COLS)
    if up.duplicated(['stock_code', 'month']).any():
        raise SystemExit('上游面板的 stock_code × month 有重复')
    st = pd.read_parquet(fs)
    sel = st[st.variant == 'S'][SEL_COLS].reset_index(drop=True)
    if sel.duplicated(['stock_code', 'month', 'broker']).any():
        raise SystemExit('stock_selected（variant == S）同一公司月同一券商出现多行')
    if sorted(sel.month.unique()) != MONTHS:
        raise SystemExit(f'stock_selected 的月份不是 {MONTHS[0]} 至 {MONTHS[-1]}')
    return up, sel, fp, fs


def vectors(sample, version):
    """研报向量（与事件版逐格相同）：因素向量读事件版的缓存，文本清单不同就报错退出（不重新计算、不覆盖缓存）。"""
    from src.config import study_dir
    cache = study_dir(UP_EVENT, sample, version)
    fac = EV.load_factors(sample, version)
    texts = sorted(fac.cause.unique())
    ft, fv = cache / 'factor_texts.parquet', cache / 'factor_vectors.npy'
    if not (ft.exists() and fv.exists()):
        raise SystemExit(f'缺少事件版的向量缓存 {ft} / {fv}。请先运行 python run.py study {UP_EVENT}')
    if pd.read_parquet(ft).text.tolist() != texts:
        raise SystemExit('因素文本清单与事件版的缓存不同，停止（不重新计算向量）')
    V0, info = EM.factor_vectors(texts, cache)
    if info.get('cached') is not True:
        raise SystemExit(f'因素向量没有从缓存读取：{info}')
    ix = {t: i for i, t in enumerate(texts)}
    sets = EV.report_sets(fac, ix, EARN)
    sets_all = EV.report_sets(fac, ix)
    rids, vec, Cc, labels = EV.report_vectors(sets, V0, KM)
    big = EV.bigram_vectors(sets, texts, rids)
    rids_a, vec_a, _, _ = EV.report_vectors(sets_all, V0)
    return dict(fac=fac, texts=texts, V0=V0, info=info, sets=sets, sets_all=sets_all, rids=rids, pos={r: i for i, r in enumerate(rids)},
                vec=vec, Cc=Cc, big=big, rids_a=rids_a, pos_a={r: i for i, r in enumerate(rids_a)}, vec_a=vec_a, cache=cache)


# ---------------------------------------------------------------- 公司月的分歧度
def firm_month_measures(sel, R):
    """每个出现在 stock_selected（S）里的公司月：口径 S 的 KE、UNITS_E、AGE_E 和各指标的 ED（KE ≥ 2 时）；口径 NEW 的同类量（只算 EMB）；
    全部因素口径的 KA 和 ED_EMB_ALLCAT。另返回口径 S、NEW 的入选研报表（只含有盈利类因素的研报）。"""
    sets, pos, vec, big, Cc, pos_a, vec_a = R['sets'], R['pos'], R['vec'], R['big'], R['Cc'], R['pos_a'], R['vec_a']
    has, has_a = set(pos), set(pos_a)
    cache = {}

    def soft(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in cache:
            cache[k] = EV.soft_sim(Cc[sets[k[0]]], Cc[sets[k[1]]])
        return cache[k]

    rows, used = [], []
    sel = sel.assign(_e=np.array([r in has for r in sel.report_id]), _a=np.array([r in has_a for r in sel.report_id]))
    for (sc, m), g in sel.groupby(['stock_code', 'month'], sort=True):
        ym = m.replace('-', '')
        rec = dict(stock_code=sc, month=m, n_sel_S=len(g))
        ge = g[g._e]
        gn = ge[ge.date.str[:6] == ym]
        for suf, gg, ms in (('', ge, MEAS_S), ('_NEW', gn, ['EMB'])):
            k = len(gg)
            rec[f'KE{suf}'] = k
            if k:
                rec[f'UNITS_E{suf}'] = float(np.mean([len(sets[x]) for x in gg.report_id]))
                rec[f'AGE_E{suf}'] = float(gg.age.mean())
            if k >= 2:
                idx = [pos[x] for x in gg.report_id]
                for mm in ms:
                    if mm in vec:
                        rec[f'ED_{mm}{suf}'] = 1 - EV.pair_mean(vec[mm][idx] @ vec[mm][idx].T)
                    elif mm == 'BIG':
                        rec[f'ED_BIG{suf}'] = 1 - EV.pair_mean((big[idx] @ big[idx].T).toarray())
                    else:
                        r = gg.report_id.tolist()
                        rec[f'ED_SOFT{suf}'] = 1 - float(np.mean([soft(r[a], r[b]) for a in range(k) for b in range(a + 1, k)]))
            used.append(gg[['report_id', 'stock_code', 'month', 'broker', 'date', 'age']].assign(scheme='S' if suf == '' else 'NEW'))
        ga = g[g._a]
        rec['KA'] = len(ga)
        if len(ga) >= 2:
            idx = [pos_a[x] for x in ga.report_id]
            rec['ED_EMB_ALLCAT'] = 1 - EV.pair_mean(vec_a['EMB'][idx] @ vec_a['EMB'][idx].T)
        rows.append(rec)
    out = pd.DataFrame(rows)
    for c in ('KE', 'KE_NEW', 'KA'):
        out[c] = out[c].fillna(0).astype('int64')
    return out, pd.concat(used, ignore_index=True)


def build_panel(up, fm):
    """上游 2962 行面板 1:1 合并公司月的分歧度；被解释变量缩尾；控制变量和带门槛的 ED 列。返回 (面板, 合并核对 dict)。"""
    P = up.copy()
    lo, hi = P.AFD_NEXT.dropna().quantile([0.01, 0.99])
    P['AFD_NEXT_W'] = winsor(P.AFD_NEXT, 0.01)
    P['AFD_CUR_W'] = P.AFD_MAIN.clip(lo, hi)
    j = fm.merge(up[['stock_code', 'month']], on=['stock_code', 'month'], how='left', indicator=True, validate='1:1')
    outside = j[j._merge == 'left_only']
    link = dict(n_firm_months_in_selected=len(fm), n_outside_panel=len(outside),
                n_outside_panel_KE_ge3=int((outside.KE >= 3).sum()), n_outside_panel_KA_ge3=int((outside.KA >= 3).sum()),
                afd_winsor=dict(p01=float(lo), p99=float(hi), n_defined=int(P.AFD_NEXT.notna().sum())))
    P = P.merge(fm, on=['stock_code', 'month'], how='left', validate='1:1')
    link['n_panel_not_in_selected'] = int(P.n_sel_S.isna().sum())
    for c in ('KE', 'KE_NEW', 'KA'):
        P[c] = P[c].fillna(0).astype('int64')
    new = {}
    for suf in ('', '_NEW'):
        new[f'LN_NB_E{suf}'] = np.log(P[f'KE{suf}'].where(P[f'KE{suf}'] > 0))
        new[f'LN_UNITS_E{suf}'] = np.log(P[f'UNITS_E{suf}'])
    for th, n in (('K3', 3), ('K5', 5)):
        for m in MEAS_S:
            new[f'ED_{m}_{th}'] = P[f'ED_{m}'].where(P.KE >= n)
        new[f'ED_EMB_ALLCAT_{th}'] = P.ED_EMB_ALLCAT.where(P.KA >= n)
    new['ED_EMB_NEW_K3'] = P.ED_EMB_NEW.where(P.KE_NEW >= 3)
    P = pd.concat([P, pd.DataFrame(new, index=P.index)], axis=1)
    return P, link


# ---------------------------------------------------------------- 回归
def reg_list():
    out = []

    def add(group, measure, scheme, th, case, no, y, x, ctrl, sub=None, add_term='', outcome=None):
        fe, has_c = SPECS[no]
        out.append(dict(group=group, measure=measure, scheme=scheme, threshold=th, case=case, spec=no, y=y, outcome=outcome or y, x=x,
                        ctrl=(list(ctrl) if has_c else []) + ([add_term] if add_term else []), fe=fe, sub=sub, add_term=add_term))

    for y in YS:
        for no in SPECS:
            add('main', 'EMB', 'S', 'K3', 'main', no, y, 'ED_EMB_K3', CTRL_S)
    for y in YS:
        for no in SPECS:
            add('parallel', 'EMB', 'S', 'K5', 'main', no, y, 'ED_EMB_K5', CTRL_S)
    for y in YS:
        for no in SPECS:
            add('parallel', 'EMB', 'NEW', 'K3', 'main', no, y, 'ED_EMB_NEW_K3', CTRL_NEW)
    x = 'ED_EMB_K3'
    for y in YS:
        for no in (3, 4):
            add('robust', 'EMB', 'S', 'K3', 'add_cd', no, y, x, CTRL_S, add_term='CD_S')
        add('robust', 'EMB', 'S', 'K3', 'add_cur', 3, y, x, CTRL_S, add_term=CUR[y])
        for no in (3, 4):
            add('robust', 'EMB', 'S', 'K3', 'drop_dec', no, y, x, CTRL_S, sub='drop_dec')
        for no in (3, 4):
            add('robust', 'EMB', 'S', 'K3', 'drop_q1', no, y, x, CTRL_S, sub='drop_q1')
        if y == 'AFD_NEXT_W':
            for no in (3, 4):
                add('robust', 'EMB', 'S', 'K3', 'ln_afd', no, 'LN_AFD_NEXT', x, CTRL_S, outcome=y)
    for m in CONTRAST:
        for y in YS:
            for no in (3, 4):
                add('measure', m, 'S', 'K3', 'main', no, y, f'ED_{m}_K3', CTRL_ALL if m == 'EMB_ALLCAT' else CTRL_S)
    return out


def subset(P, sub):
    if sub == 'drop_dec':
        return P[P.month != DROP_DEC]
    if sub == 'drop_q1':
        return P[~P.month.isin(Q1)]
    return P


def regress(P):
    rows, terms = [], []
    for q in reg_list():
        core, trows, s = V.reg(subset(P, q['sub']), q['y'], q['x'], q['ctrl'], q['fe'], 'stock_code')
        r = {k: q[k] for k in ('group', 'measure', 'scheme', 'threshold', 'case', 'spec', 'outcome', 'y', 'x', 'add_term')}
        r.update(case_name=CASE_NAME[q['case']], y_name=Y_NAME[q['y']], controls_list='+'.join(q['ctrl']) or '无', fe_list='+'.join(q['fe']))
        for k in ('coef', 'se', 't', 'p', 'n', 'n_firms', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd'):
            r[k] = core.get(k, np.nan)
        r['stars'] = stars(r['p']) if np.isfinite(r['p']) else ''
        r['n_months'] = int(s.month.nunique()) if s is not None else 0
        tmap = {t['X']: t for t in trows}
        for k in ('coef', 't', 'p'):
            r[f'add_{k}'] = tmap[q['add_term']][k] if q['add_term'] in tmap else np.nan
        rows.append(r)
        terms += [dict(group=q['group'], measure=q['measure'], scheme=q['scheme'], threshold=q['threshold'], case=q['case'], spec=q['spec'],
                       outcome=q['outcome'], y=q['y'], x=q['x'], term=t['X'], is_core=int(t['X'] == q['x']), coef=t['coef'], se=t['se'],
                       t=t['t'], p=t['p'], stars=stars(t['p']), n=t['n']) for t in trows]
    cols = ['group', 'measure', 'scheme', 'threshold', 'case', 'case_name', 'spec', 'outcome', 'y', 'y_name', 'x', 'coef', 'se', 't', 'p', 'stars',
            'n', 'n_firms', 'n_months', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd', 'controls_list', 'fe_list',
            'add_term', 'add_coef', 'add_t', 'add_p']
    return pd.DataFrame(rows)[cols], pd.DataFrame(terms)


def fama_macbeth(P, x='ED_EMB_K3'):
    """逐月截面：设定 ③ 去掉月份 FE（行业 FE + 控制变量），ED 在当月样本内标准化，按公司聚类；汇总行给全部月份和剔除样本 < 30 的月份两版。"""
    out = []
    for y in YS:
        rows = []
        for m, g in P.groupby('month', sort=True):
            r, _ = fit(g, y, [x], CTRL_S, ['sw'], 'stock_code', standardize=True)
            r = r[0] if r else {}
            rows.append(dict(y=y, y_name=Y_NAME[y], x=x, row='month', month=m, coef=r.get('coef', np.nan), se=r.get('se', np.nan),
                             t=r.get('t', np.nan), p=r.get('p', np.nan), n=r.get('n', np.nan), r2=r.get('r2', np.nan)))
        g = pd.DataFrame(rows)
        out.append(g)
        for lab, gg in (('全部月份', g), (f'剔除样本 < {FM_MIN} 的月份', g[g.n >= FM_MIN])):
            v = gg.coef.dropna()
            se = v.std(ddof=1) / np.sqrt(len(v))
            tt = v.mean() / se
            out.append(pd.DataFrame([dict(y=y, y_name=Y_NAME[y], x=x, row='summary', month=lab, coef=v.mean(), se=se, t=tt,
                                          p=t_pvalue(tt, len(v) - 1), n=int(gg.n.sum()), n_months=len(v), n_pos=int((v > 0).sum()),
                                          n_sig_pos_10pct=int(((gg.p < 0.1) & (gg.coef > 0)).sum()),
                                          n_sig_neg_10pct=int(((gg.p < 0.1) & (gg.coef < 0)).sum()),
                                          n_min=int(gg.n.min()), n_max=int(gg.n.max()), months_dropped='、'.join(g.month[g.n < FM_MIN]) if gg is not g else '')]))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- 分组组合
@contextmanager
def n_groups(k):
    """在本进程内临时把 monthly_returns.compute 的组数设为 k（调用它的分组、组合收益、汇总函数），结束后恢复。"""
    old = MR.N_GROUPS, MR.GROUPS
    MR.N_GROUPS, MR.GROUPS = k, [f'G{i}' for i in range(1, k + 1)]
    try:
        yield
    finally:
        MR.N_GROUPS, MR.GROUPS = old


def portfolios(P, x='ED_EMB_K3'):
    d, cal, rets = MR.load_market(MR.next_month(MONTHS[-1]))
    sr, ltd, _ = MR.stock_month_returns(d, cal, MONTHS)
    mkt = MR.market_monthly(sr, set(P.code))
    mkt['rf'] = MR.RF_MONTH
    base = P.loc[P[x].notna(), ['code', 'stock_code', 'month', x]].reset_index(drop=True)
    sums, pms, cnts, mems = [], [], [], []
    for k in (3, 5):
        with n_groups(k):
            for tag, smp in (('all', base), ('noQ1', base[~base.month.isin(Q1)].reset_index(drop=True))):
                scope = f'Q{k}_{tag}'
                mem, cnt, _ = MR.form_groups(smp, [x], sr, scope)
                pm = MR.portfolio_monthly(mem).merge(mkt[['month', 'rm']], on='month', how='left', validate='m:1').assign(rf=MR.RF_MONTH)
                sm = MR.summarize_monthly(pm, mkt, MR.group_table(mem))
                for t in (sm, pm, mem):
                    t.insert(0, 'n_groups', k)
                    t.insert(1, 'sample', '全部 12 个月末' if tag == 'all' else '去掉 1–3 月末')
                sums.append(sm)
                pms.append(pm)
                mems.append(mem)
                cnts += cnt
    return dict(summary=pd.concat(sums, ignore_index=True), monthly=pd.concat(pms, ignore_index=True), members=pd.concat(mems, ignore_index=True),
                counts=pd.DataFrame(cnts), sr=sr, mkt=mkt, d=d)


# ---------------------------------------------------------------- 描述
def dist_row(name, sample, v):
    v = pd.Series(v, dtype=float).dropna()
    q = v.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_numpy()
    return dict(variable=name, sample=sample, n=len(v), n_firms=np.nan, mean=v.mean(), sd=v.std(ddof=1), min=v.min(), p01=q[0], p05=q[1],
                p25=q[2], p50=q[3], p75=q[4], p95=q[5], p99=q[6], max=v.max(), skew=v.skew())


def describe(P):
    rows = []
    for c in [f'ED_{m}_K3' for m in MEAS_S] + ['ED_EMB_ALLCAT_K3', 'ED_EMB_K5', 'ED_EMB_ALLCAT_K5', 'ED_EMB_NEW_K3']:
        r = dist_row(c, '该指标有定义', P[c])
        r['n_firms'] = int(P.loc[P[c].notna(), 'stock_code'].nunique())
        rows.append(r)
    k3 = P[P.ED_EMB_K3.notna()]
    for c in ['KE', 'UNITS_E', 'AGE_E', 'LN_NB_E', 'LN_UNITS_E', 'LN_MKCAP', 'CD_S', 'n_sel_nonempty'] + YS + ['LN_AFD_NEXT', 'AFD_NEXT'] + list(CUR.values()):
        rows.append(dist_row(c, 'ED_EMB_K3 有定义（主样本）', k3[c]))
    new = P[P.ED_EMB_NEW_K3.notna()]
    for c in ['KE_NEW', 'UNITS_E_NEW', 'AGE_E_NEW']:
        rows.append(dist_row(c, 'ED_EMB_NEW_K3 有定义', new[c]))
    for m, g in k3.groupby('month', sort=True):
        rows.append(dist_row('ED_EMB_K3', f'主样本 {m}', g.ED_EMB_K3))
    return pd.DataFrame(rows)


CORR_COLS = [f'ED_{m}_K3' for m in ['EMB', 'SOFT', 'C100', 'BIG', 'RAW']] + ['ED_EMB_ALLCAT_K3', 'ED_EMB_K5', 'ED_EMB_NEW_K3', 'CD_S', 'KE',
                                                                              'AGE_E', 'LN_UNITS_E', 'LN_MKCAP']


def correlations(P):
    """主样本（ED_EMB_K3 有定义）内的两两相关（成对删除缺失）：Pearson 和 Spearman。"""
    k3 = P[P.ED_EMB_K3.notna()]
    out = []
    for meth in ('pearson', 'spearman'):
        c = k3[CORR_COLS].corr(method=meth, min_periods=30)
        c.insert(0, 'variable', c.index)
        c.insert(0, 'method', meth)
        out.append(c)
    n = k3[CORR_COLS].notna().astype(int)
    nn = (n.T @ n)
    nn.insert(0, 'variable', nn.index)
    nn.insert(0, 'method', 'n_pairs')
    out.append(nn)
    return pd.concat(out, ignore_index=True)


def fe_r2(d, col, fes):
    z = within(d, [col], fes)[:, 0]
    tss = float(((d[col] - d[col].mean()) ** 2).sum())
    return 1 - float((z ** 2).sum()) / tss


def persistence(P, used):
    rows = []

    def add(item, n, value, note=''):
        rows.append(dict(item=item, n=n, value=value, note=note))

    k3 = P.loc[P.ED_EMB_K3.notna(), ['stock_code', 'month', 'ED_EMB_K3', 'ED_EMB_K5', 'ED_EMB_NEW_K3', 'CD_S']].copy()
    k3['prev_month'] = k3.month.map(lambda m: str(pd.Period(m, 'M') - 1))
    j = k3.merge(k3[['stock_code', 'month', 'ED_EMB_K3', 'CD_S']], left_on=['stock_code', 'prev_month'], right_on=['stock_code', 'month'],
                 suffixes=('', '_prev'), validate='1:1')
    add('ED_EMB_K3 与同一公司上月 ED_EMB_K3 的 Pearson 相关', len(j), float(j.ED_EMB_K3.corr(j.ED_EMB_K3_prev)), '两个月都在主样本的公司月')
    add('ED_EMB_K3 与同一公司上月 ED_EMB_K3 的 Spearman 相关', len(j), float(j.ED_EMB_K3.corr(j.ED_EMB_K3_prev, method='spearman')))
    add('对照：CD_S 与同一公司上月 CD_S 的 Pearson 相关（同一批公司月）', len(j), float(j.CD_S.corr(j.CD_S_prev)))
    pn = P.loc[P.ED_EMB_NEW_K3.notna(), ['stock_code', 'month', 'ED_EMB_NEW_K3']].copy()
    pn['prev_month'] = pn.month.map(lambda m: str(pd.Period(m, 'M') - 1))
    jn = pn.merge(pn[['stock_code', 'month', 'ED_EMB_NEW_K3']], left_on=['stock_code', 'prev_month'], right_on=['stock_code', 'month'],
                  suffixes=('', '_prev'), validate='1:1')
    add('ED_EMB_NEW_K3 与同一公司上月 ED_EMB_NEW_K3 的 Pearson 相关', len(jn), float(jn.ED_EMB_NEW_K3.corr(jn.ED_EMB_NEW_K3_prev)) if len(jn) > 2 else np.nan)
    for lab, d in (('主样本全部公司月', k3), ('主样本剔除公司、月份单例后', drop_singletons(k3, ['stock_code', 'month'])[0])):
        for fl, fes in (('只含公司 FE', ['stock_code']), ('只含月份 FE', ['month']), ('公司 + 月份 FE', ['stock_code', 'month'])):
            add(f'ED_EMB_K3 对固定效应的 R²：{fl}（{lab}）', len(d), fe_r2(d, 'ED_EMB_K3', fes), f'公司数 {d.stock_code.nunique()}')
        z = within(d, ['ED_EMB_K3'], ['stock_code', 'month'])[:, 0]
        add(f'ED_EMB_K3 扣除公司 + 月份 FE 后的标准差 ÷ 原标准差（{lab}）', len(d), float(z.std(ddof=1) / d.ED_EMB_K3.std(ddof=1)))
    # 相邻两个月入选研报的重合比例
    for lab, u, keys in (('口径 S 全部入选研报（不论有无盈利类因素），相邻两个月都有入选研报的公司', used['S_all'], None),
                         ('口径 S 有盈利类因素的入选研报，相邻两个月都在主样本（K_E ≥ 3）的公司', used['S'], k3[['stock_code', 'month']]),
                         ('口径 NEW 有盈利类因素的入选研报，相邻两个月都 K_E_NEW ≥ 3 的公司', used['NEW'], pn[['stock_code', 'month']])):
        if keys is not None:
            u = u.merge(keys, on=['stock_code', 'month'])
        s = u.groupby(['stock_code', 'month']).report_id.agg(set)
        sh, jac = [], []
        for (sc, m), a in s.items():
            pm = str(pd.Period(m, 'M') - 1)
            b = s.get((sc, pm))
            if b is None:
                continue
            sh.append(len(a & b) / len(a))
            jac.append(len(a & b) / len(a | b))
        add(f'当月入选研报中上月也入选的比例的均值：{lab}', len(sh), float(np.mean(sh)) if sh else np.nan, '|A_t ∩ A_t−1| ÷ |A_t|')
        add(f'相邻两个月入选研报的 Jaccard 均值：{lab}', len(jac), float(np.mean(jac)) if jac else np.nan, '|A_t ∩ A_t−1| ÷ |A_t ∪ A_t−1|')
    return pd.DataFrame(rows)


def sample_steps(P, reg):
    rows = []

    def add(section, step, month, mask):
        d = P[mask]
        rows.append(dict(section=section, step=step, month=month, n=int(len(d)), n_firms=int(d.stock_code.nunique())))

    allm = pd.Series(True, index=P.index)
    add('样本形成', '上游面板（图非空入选研报 ≥ 3 的公司月）', '全部', allm)
    for n in (1, 2, 3, 5):
        add('样本形成', f'口径 S：有盈利类因素的入选研报 K_E ≥ {n}', '全部', P.KE >= n)
    for n in (1, 2, 3, 5):
        add('样本形成', f'口径 NEW：当月新发布、有盈利类因素的入选研报 K_E_NEW ≥ {n}', '全部', P.KE_NEW >= n)
    add('样本形成', 'EMB_ALLCAT：图非空入选研报 K_A ≥ 3', '全部', P.ED_EMB_ALLCAT_K3.notna())
    add('样本形成', 'EMB_ALLCAT：图非空入选研报 K_A ≥ 5', '全部', P.ED_EMB_ALLCAT_K5.notna())
    for y in YS + ['LN_AFD_NEXT']:
        add('被解释变量非缺失（口径 S、K3）', y, '全部', P.ED_EMB_K3.notna() & P[y].notna())
        add('被解释变量非缺失（口径 S、K5）', y, '全部', P.ED_EMB_K5.notna() & P[y].notna())
        add('被解释变量非缺失（口径 NEW、K3）', y, '全部', P.ED_EMB_NEW_K3.notna() & P[y].notna())
    for m in MONTHS:
        mm = P.month == m
        add('各月样本数', '上游面板', m, mm)
        add('各月样本数', '口径 S、K3', m, mm & P.ED_EMB_K3.notna())
        add('各月样本数', '口径 S、K5', m, mm & P.ED_EMB_K5.notna())
        add('各月样本数', '口径 NEW、K3', m, mm & P.ED_EMB_NEW_K3.notna())
    out = pd.DataFrame(rows)
    mr = reg[reg.group.isin(['main', 'parallel'])][['scheme', 'threshold', 'spec', 'y', 'n', 'n_firms', 'n_singletons']]
    mr = mr.assign(section='最终回归观测数（剔除单例后）', step=lambda t: '口径 ' + t.scheme + '、' + t.threshold + '、设定' + t.spec.astype(str) + '：' + t.y,
                   month='全部')
    return pd.concat([out, mr[['section', 'step', 'month', 'n', 'n_firms', 'n_singletons']]], ignore_index=True)


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.studies.category_earnsem_monthly import selfcheck as SC
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    up, sel, fp, fs = load_inputs(sample, version)
    R = vectors(sample, version)
    print(f'不同因素 {len(R["texts"])} 个；有盈利类因素的研报 {len(R["sets"])} 篇；向量读自缓存 {R["cache"]}（{time.perf_counter() - t0:.1f} 秒）')
    fm, used = firm_month_measures(sel, R)
    used = {'S': used[used.scheme == 'S'], 'NEW': used[used.scheme == 'NEW'], 'S_all': sel}
    P, link = build_panel(up, fm)
    if link['n_outside_panel_KE_ge3'] or link['n_outside_panel_KA_ge3']:
        raise SystemExit(f'有 K_E ≥ 3 或 K_A ≥ 3 的公司月不在上游面板里：{link}')
    print(f'面板 {len(P)} 行；口径 S：K_E ≥ 3 的 {int(P.ED_EMB_K3.notna().sum())} 个、≥ 5 的 {int(P.ED_EMB_K5.notna().sum())} 个；'
          f'口径 NEW ≥ 3 的 {int(P.ED_EMB_NEW_K3.notna().sum())} 个（{time.perf_counter() - t0:.1f} 秒）')
    reg, terms = regress(P)
    fm_tab = fama_macbeth(P)
    print(f'回归 {len(reg)} 个、逐月截面完成（{time.perf_counter() - t0:.1f} 秒）')
    port = portfolios(P)
    print(f'分组组合完成（{time.perf_counter() - t0:.1f} 秒）')
    chk = SC.run_checks(P, reg, port, sel, used, R, sample, version)
    res = dict(reg=reg, reg_terms=terms, fm=fm_tab, portfolios=port['summary'], portfolio_monthly=port['monthly'], desc_vars=describe(P),
               desc_corr=correlations(P), desc_persist=persistence(P, used), sample_steps=sample_steps(P, reg), selfcheck=chk)
    P.to_parquet(out / 'panel.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1),
               upstream=dict(panel=fp.as_posix(), stock_selected=fs.as_posix() + "（variant == 'S'）",
                             factor_vector_cache=R['cache'].as_posix()),
               embedding=R['info'], n_factor_texts=len(R['texts']), n_reports_with_earn=len(R['sets']), n_panel=len(P),
               n_S_K3=int(P.ED_EMB_K3.notna().sum()), n_S_K5=int(P.ED_EMB_K5.notna().sum()), n_NEW_K3=int(P.ED_EMB_NEW_K3.notna().sum()),
               link=link, n_regressions=len(reg), kmeans=list(KM),
               params=dict(specs={k: dict(fe=v[0], controls=v[1], note=SPEC_NOTE[k]) for k, v in SPECS.items()}, ys=YS, cur=CUR,
                           ctrl_S=CTRL_S, ctrl_NEW=CTRL_NEW, ctrl_ALLCAT=CTRL_ALL, contrast=CONTRAST, fm_min=FM_MIN, drop_dec=DROP_DEC, q1=list(Q1),
                           portfolio_groups=[3, 5], rf_month=MR.RF_MONTH),
               portfolio_counts_ok=bool(port['counts'].sum_ok.all()),
               selfcheck=dict(n=len(chk), n_ok=int(chk.ok.sum()), failed=chk.loc[~chk.ok, 'item'].tolist()))
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    print(f'自检 {int(chk.ok.sum())}/{len(chk)} 项通过；输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return res
