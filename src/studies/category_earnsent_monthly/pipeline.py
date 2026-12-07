"""category_earnsent_monthly 的计算（口径见本目录 __init__.py）。

只读调用（不修改）：category_earnsem_monthly_h12.pipeline 的 load_reports、select_month（= category_divergence_monthly.compute.select_latest，
窗口取当月天数）、returns、market_vars、mkcap_industry；category_divergence_monthly.compute.select_latest（S105，窗口 105 天）；
category_earnsem_event.pipeline 的 load_factors、report_sets、report_vectors、pair_mean 和事件版因素向量缓存（FAC）；
category_divergence_volume.compute.reg（回归）、src.ols.fit（逐月截面）。AFD 直接读 category_earnsem_monthly_h12 的 afd_h12.parquet。"""
import json
import time

import numpy as np
import pandas as pd

from src.ols import fit, stars, t_pvalue
from src.studies.category_divergence_volume import compute as V
from src.studies.category_earnsem_monthly_h12 import pipeline as H
from src.studies.category_earnsent_monthly import embed as EB

STUDY = 'category_earnsent_monthly'
UP_EVENT = 'category_earnsem_event'
UP_SEL = 'category_divergence_monthly'
UP_H12 = 'category_earnsem_monthly_h12'
UP_EM = 'category_earnsem_monthly'          # 2962 个公司月的现有面板（ED_EMB、ED_EMB_NEW、CD_S，只用于对照和标记）
UP_MKT = 'category_divergence_cos_outcomes'  # 只用于核对补算的市场变量
EARN = '盈利与业绩'
CSV_KW = dict(index=False, encoding='utf-8-sig', lineterminator='\n')
MONTHS = H.MONTHS
DROP_DEC = '2024-12'
FM_MIN = 30
WIN105 = 105
SEED = 20241205
SPECS = {2: ['month'], 3: ['month', 'sw'], 4: ['stock_code', 'month']}
SPEC_NOTE = {2: '月份 FE + 控制变量', 3: '② + 申万一级行业 FE', 4: '公司 + 月份 FE + 控制变量'}
YS = H.YS
Y_NAME = {k: H.Y_NAME[k] for k in YS}
CUR = H.CUR
CTRL = ['LN_MKCAP', 'LN_NB', 'LN_LEN', 'AGE']
CTRL_S105 = ['LN_MKCAP', 'LN_NB_S105', 'LN_LEN_S105', 'AGE_S105']
MEAS = ['SENT', 'SENT_RAW', 'SENT_AVG', 'FAC']
MEAS_NAME = {'SENT': '拼接原句向量（去中心）', 'SENT_RAW': '拼接原句向量（不去中心）', 'SENT_AVG': '逐句向量取均值（去中心）',
             'FAC': '因素短语向量（category_earnsem_event 的 EMB）'}
CASE_NAME = {'main': '主设定', 'add_cur': '加控制被解释变量的当月值', 'with_fac': '同时放入 ED_FAC_K3（两者都标准化）',
             'drop_dec': '去掉月 t = 2024-12', 'add_nf': '加控制 LN_NF', 'lag': 'LAG：被解释变量取月 t+2',
             's105': 'S105：月末往前 105 天入选口径'}
MKT_COLS = H.MKT_COLS


def month_end(m):
    return pd.Period(m, 'M').end_time.normalize()


def unit(M):
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.where(n == 0, 1, n)


# ---------------------------------------------------------------- 原句文本
def earn_edges(sample, version):
    """盈利与业绩类的边（layer == 0 且 effect 是同篇 category == 盈利与业绩 的种子词；合并方式同 category_earnsem_event.load_factors）。"""
    from src.graph.load import read_table
    nodes = read_table('nodes', sample, columns=['node', 'is_seed', 'category'], version=version)
    seeds = nodes[nodes.is_seed.astype(bool)][['report_id', 'node', 'category']].rename(columns={'node': 'effect'})
    edges = read_table('edges', sample, columns=['stock_code', 'cause', 'effect', 'layer', 'sent_id', 'sentence', 'factor_sent_id', 'factor_sentence'],
                       version=version)
    e = edges[edges.layer == 0].merge(seeds, on=['report_id', 'effect'], how='left', validate='m:1')
    if e.category.isna().any():
        raise SystemExit('edges 表里有边的 effect 不是同篇的种子词节点')
    return e[e.category == EARN].reset_index(drop=True)


def join_sentences(sents):
    """按序拼接；句末不是“。”的句子（最后一句除外）后面补一个“。”。"""
    out = []
    for k, s in enumerate(sents):
        out.append(s)
        if k < len(sents) - 1 and not s.endswith('。'):
            out.append('。')
    return ''.join(out)


def report_texts(e):
    """每篇研报：去重后的 (句子序号, 原句) 按序号排序拼接。返回 (研报表, 句子表 report_id × sid × sentence)。"""
    s = pd.concat([e[['report_id', 'stock_code', 'sent_id', 'sentence']].rename(columns={'sent_id': 'sid'}),
                   e[['report_id', 'stock_code', 'factor_sent_id', 'factor_sentence']].rename(columns={'factor_sent_id': 'sid', 'factor_sentence': 'sentence'})],
                  ignore_index=True).drop_duplicates()
    if s.duplicated(['report_id', 'sid']).any():
        raise SystemExit('同一篇研报同一句子序号对应不同原句')
    s = s.sort_values(['report_id', 'sid'], kind='mergesort').reset_index(drop=True)
    rows = []
    for rid, g in s.groupby('report_id', sort=True):
        sents = g.sentence.tolist()
        rows.append(dict(report_id=rid, stock_code=g.stock_code.iloc[0], n_sent=len(sents), sent_ids=','.join(map(str, g.sid)),
                         n_sent_no_period=int(sum(not x.endswith('。') for x in sents)), text=join_sentences(sents)))
    t = pd.DataFrame(rows)
    t['n_char'] = t.text.str.len()
    return t, s


def build_vectors(t, s, out, sample, version):
    """四种研报向量（行顺序 = t.report_id，已排序）：SENT、SENT_RAW、SENT_AVG、FAC。另返回词元数、各项说明。"""
    from src.config import study_dir
    from src.studies.category_earnsem_event import embed as EM
    from src.studies.category_earnsem_event import pipeline as EV
    tok = EB.tokenizer()
    t['n_tok'] = EB.n_tokens(t.text, tok)
    t['truncated'] = t.n_tok > EB.MAX_LEN
    A, info_r = EB.cached_vectors(t.text.tolist(), out, 'concat')
    uniq = sorted(s.sentence.unique())
    Sv, info_s = EB.cached_vectors(uniq, out, 'sentence')
    sent_tok = EB.n_tokens(uniq, tok)
    ix = {x: i for i, x in enumerate(uniq)}
    pos = {r: i for i, r in enumerate(t.report_id)}
    M = np.zeros((len(t), Sv.shape[1]), dtype='float64')
    cnt = np.zeros(len(t))
    ri = s.report_id.map(pos).to_numpy()
    np.add.at(M, ri, Sv[s.sentence.map(ix).to_numpy()].astype('float64'))
    np.add.at(cnt, ri, 1)
    M /= cnt[:, None]
    A64 = A.astype('float64')
    vec = {'SENT_RAW': A64, 'SENT': unit(A64 - A64.mean(axis=0)), 'SENT_AVG': unit(M - M.mean(axis=0))}
    # FAC：事件版的因素向量缓存（文本清单不同就停止，不重算、不写缓存）
    cache = study_dir(UP_EVENT, sample, version)
    fac = EV.load_factors(sample, version)
    texts = sorted(fac.cause.unique())
    ft, fv = cache / 'factor_texts.parquet', cache / 'factor_vectors.npy'
    if not (ft.exists() and fv.exists()) or pd.read_parquet(ft).text.tolist() != texts:
        raise SystemExit('因素文本清单与事件版的缓存不同或缓存缺失，停止（不重新计算向量）')
    V0, info_f = EM.factor_vectors(texts, cache)
    if info_f.get('cached') is not True:
        raise SystemExit(f'因素向量没有从缓存读取：{info_f}')
    sets = EV.report_sets(fac, {x: i for i, x in enumerate(texts)}, EV.EARN)
    rids, fvec, _, _ = EV.report_vectors(sets, V0, ())
    if rids != t.report_id.tolist():
        raise SystemExit(f'有盈利类因素的研报（{len(rids)}）与有盈利类边原句的研报（{len(t)}）不是同一批')
    vec['FAC'] = fvec['EMB'].astype('float64')
    t['n_fac'] = [len(sets[r]) for r in t.report_id]
    info = dict(report=info_r, sentence=info_s, factor=dict(**info_f, cache=cache.as_posix()),
                n_sentences_unique_text=len(uniq), n_sentence_truncated=int((sent_tok > EB.MAX_LEN).sum()),
                sentence_tok_max=int(sent_tok.max()))
    return vec, pos, info


# ---------------------------------------------------------------- 公司月
def firm_month(sel, t, vec, pos, suffix=''):
    """sel：入选研报（stock_code、month、report_id、broker、date、age）。每个有入选研报的公司月：n_sel、K（有盈利类边的入选研报数）、
    AGE、LEN（拼接原句字数均值）、NF（m_EARN 均值）、四种 ED（K ≥ 2）、入选研报发布日最早 / 最晚。返回 (公司月表, 入选研报表)。"""
    nch = t.set_index('report_id').n_char
    rows, used = [], []
    has = set(pos)
    sel = sel.assign(_has=np.array([r in has for r in sel.report_id]))  # 逐组 isin 很慢（字符串列），先算好
    for (sc, m), g in sel.groupby(['stock_code', 'month'], sort=True):
        ge = g[g._has.to_numpy()]
        k = len(ge)
        rec = dict(stock_code=sc, month=m, n_sel=len(g), K=k)
        if k:
            rec.update(AGE=float(ge.age.mean()), LEN=float(nch.reindex(ge.report_id).mean()), NF=float(ge.m_EARN.mean()),
                       SEL_DATE_MIN=ge.date.min(), SEL_DATE_MAX=ge.date.max())
        if k >= 2:
            idx = [pos[r] for r in ge.report_id]
            for mm in MEAS:
                U = vec[mm][idx]
                rec[f'ED_{mm}'] = 1 - float((U @ U.T)[np.triu_indices(k, 1)].mean())
        rows.append(rec)
        used.append(ge[['report_id', 'stock_code', 'month', 'broker', 'date', 'age']])
    fm = pd.DataFrame(rows)
    if suffix:
        fm = fm.rename(columns={c: f'{c}{suffix}' for c in fm.columns if c not in ('stock_code', 'month')})
    return fm, pd.concat(used, ignore_index=True)


# ---------------------------------------------------------------- 回归
def reg_list():
    out = []

    def add(group, measure, th, case, no, y, x, ctrl=CTRL, sub=None, add_term='', xs_extra=(), outcome=None):
        out.append(dict(group=group, measure=measure, threshold=th, case=case, spec=no, y=y, outcome=outcome or y, x=x,
                        ctrl=list(ctrl) + ([add_term] if add_term else []), fe=SPECS[no], sub=sub, add_term=add_term or (xs_extra[0] if xs_extra else ''),
                        xs_extra=list(xs_extra)))

    for y in YS:
        for no in SPECS:
            add('main', 'SENT', 'K3', 'main', no, y, 'ED_SENT_K3')
    for m, th in (('SENT', 'K2'), ('SENT_RAW', 'K3'), ('SENT_AVG', 'K3'), ('FAC', 'K3')):
        for y in YS:
            for no in SPECS:
                add('parallel', m, th, 'main', no, y, f'ED_{m}_{th}')
    for y in YS:
        for no in (3, 4):
            add('robust', 'SENT', 'K3', 'add_cur', no, y, 'ED_SENT_K3', add_term=CUR[y])
            add('robust', 'SENT', 'K3', 'with_fac', no, y, 'ED_SENT_K3', xs_extra=('ED_FAC_K3',))
            add('robust', 'SENT', 'K3', 'drop_dec', no, y, 'ED_SENT_K3', sub='drop_dec')
            add('robust', 'SENT', 'K3', 'add_nf', no, y, 'ED_SENT_K3', add_term='LN_NF')
    for y in YS:
        for no in SPECS:
            add('lag', 'SENT', 'K3', 'lag', no, f'{y}_LAG', 'ED_SENT_K3', outcome=y)
    for y in YS:
        for no in SPECS:
            add('s105', 'SENT', 'K3', 's105', no, y, 'ED_SENT_S105_K3', ctrl=CTRL_S105)
    return out


def regress(P):
    rows, terms = [], []
    for q in reg_list():
        d = P[P.month != DROP_DEC] if q['sub'] == 'drop_dec' else P
        core, trows, s = V.reg(d, q['y'], q['x'], q['ctrl'], q['fe'], 'stock_code', xs_extra=q['xs_extra'])
        r = {k: q[k] for k in ('group', 'measure', 'threshold', 'case', 'spec', 'outcome', 'y', 'x', 'add_term')}
        r.update(case_name=CASE_NAME[q['case']], y_name=Y_NAME[q['outcome']], controls_list='+'.join(q['ctrl']), fe_list='+'.join(q['fe']))
        for k in ('coef', 'se', 't', 'p', 'n', 'n_firms', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd'):
            r[k] = core.get(k, np.nan)
        r['stars'] = stars(r['p']) if np.isfinite(r['p']) else ''
        r['n_months'] = int(s.month.nunique()) if s is not None else 0
        tmap = {tt['X']: tt for tt in trows}
        for k in ('coef', 't', 'p'):
            r[f'add_{k}'] = tmap[q['add_term']][k] if q['add_term'] in tmap else np.nan
        r['add_stars'] = stars(r['add_p']) if np.isfinite(r['add_p']) else ''
        rows.append(r)
        terms += [dict(group=q['group'], measure=q['measure'], threshold=q['threshold'], case=q['case'], spec=q['spec'], outcome=q['outcome'],
                       y=q['y'], x=q['x'], term=tt['X'], is_core=int(tt['X'] == q['x']), coef=tt['coef'], se=tt['se'], t=tt['t'], p=tt['p'],
                       stars=stars(tt['p']), n=tt['n']) for tt in trows]
    cols = ['group', 'measure', 'threshold', 'case', 'case_name', 'spec', 'outcome', 'y', 'y_name', 'x', 'coef', 'se', 't', 'p', 'stars',
            'n', 'n_firms', 'n_months', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd', 'controls_list', 'fe_list',
            'add_term', 'add_coef', 'add_t', 'add_p', 'add_stars']
    return pd.DataFrame(rows)[cols], pd.DataFrame(terms)


def fama_macbeth(P, x):
    """逐月截面（同 h12）：设定 ③ 去掉月份 FE（行业 FE + 控制变量），ED 在当月样本内标准化，按公司聚类；汇总只用当月回归观测数 ≥ FM_MIN 的月份。"""
    out = []
    for y in YS:
        rows = []
        for m, g in P.groupby('month', sort=True):
            r, _ = fit(g, y, [x], CTRL, ['sw'], 'stock_code', standardize=True)
            r = r[0] if r else {}
            rows.append(dict(x=x, y=y, y_name=Y_NAME[y], row='month', month=m, coef=r.get('coef', np.nan), se=r.get('se', np.nan),
                             t=r.get('t', np.nan), p=r.get('p', np.nan), n=r.get('n', np.nan),
                             n_obs_month=int(g[[y, x] + CTRL + ['sw']].notna().all(axis=1).sum())))
        g = pd.DataFrame(rows)
        g['used'] = (g.n >= FM_MIN) & g.coef.notna()
        out.append(g)
        u = g[g.used]
        v = u.coef
        se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
        tt = v.mean() / se if len(v) > 1 else np.nan
        out.append(pd.DataFrame([dict(x=x, y=y, y_name=Y_NAME[y], row='summary', month=f'回归观测数 ≥ {FM_MIN} 的月份', coef=v.mean(), se=se, t=tt,
                                      p=t_pvalue(tt, len(v) - 1) if len(v) > 1 else np.nan, n=int(u.n.sum()), n_months=len(v),
                                      n_pos=int((v > 0).sum()), n_neg=int((v < 0).sum()),
                                      n_sig_pos_10pct=int(((u.p < 0.1) & (u.coef > 0)).sum()), n_sig_neg_10pct=int(((u.p < 0.1) & (u.coef < 0)).sum()),
                                      n_min=int(u.n.min()) if len(u) else np.nan, n_max=int(u.n.max()) if len(u) else np.nan,
                                      months_dropped='、'.join(g.month[~g.used]))]))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- 效度
def validity(used, P, vec, pos):
    """同一公司月（当月口径、K ≥ 2）内两家券商的研报对 (i, j)，对比 i 与“同月另一家公司”的随机入选研报、i 与“同月同行业另一家公司”
    的随机入选研报（固定种子；随机对照在全部当月入选、有盈利类边的研报中抽）。返回 (效度表, 研报对表)。"""
    rng = np.random.default_rng(SEED)
    sw = P.drop_duplicates('stock_code').set_index('stock_code').sw
    u = used.assign(sw=used.stock_code.map(sw))
    pool = {m: g[['report_id', 'stock_code', 'sw']].to_numpy() for m, g in u.groupby('month')}
    k = u.groupby(['stock_code', 'month']).report_id.transform('size')
    I, J, JX, JS, FM = [], [], [], [], []
    for (sc, m), g in u[k >= 2].groupby(['stock_code', 'month'], sort=True):
        p = pool[m]
        other = p[p[:, 1] != sc]
        same_ind = other[other[:, 2] == g.sw.iloc[0]]
        rid = g.report_id.tolist()
        for a in range(len(rid)):
            for b in range(a + 1, len(rid)):
                I.append(pos[rid[a]])
                J.append(pos[rid[b]])
                JX.append(pos[other[rng.integers(len(other)), 0]])
                JS.append(pos[same_ind[rng.integers(len(same_ind)), 0]] if len(same_ind) else -1)
                FM.append((sc, m))
    I, J, JX, JS = (np.array(v) for v in (I, J, JX, JS))
    ok = JS >= 0
    rows = []
    pairs = pd.DataFrame({'stock_code': [f[0] for f in FM], 'month': [f[1] for f in FM], 'i': I, 'j': J})
    for mm in MEAS:
        W = vec[mm]
        same = np.einsum('ij,ij->i', W[I], W[J])
        cross = np.einsum('ij,ij->i', W[I], W[JX])
        ind = np.einsum('ij,ij->i', W[I[ok]], W[JS[ok]])
        pairs[f'sim_{mm}'] = same
        rows.append(dict(measure=mm, measure_name=MEAS_NAME[mm], n_pairs=len(I), mean_same_firm_month=same.mean(), sd_same=same.std(ddof=1),
                         mean_other_firm=cross.mean(), sd_other_firm=cross.std(ddof=1), std_diff=(same.mean() - cross.mean()) / cross.std(ddof=1),
                         share_same_gt_other=float((same > cross).mean()), n_pairs_same_industry=int(ok.sum()), mean_same_industry=ind.mean(),
                         std_diff_industry=(same[ok].mean() - ind.mean()) / ind.std(ddof=1), share_same_gt_industry=float((same[ok] > ind).mean())))
    return pd.DataFrame(rows), pairs


# ---------------------------------------------------------------- 描述
def dist_row(name, sample, v, firms=None):
    v = pd.Series(v, dtype=float).dropna()
    q = v.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_numpy()
    return dict(variable=name, sample=sample, n=len(v), n_firms=firms, mean=v.mean(), sd=v.std(ddof=1), min=v.min(), p01=q[0], p05=q[1],
                p25=q[2], p50=q[3], p75=q[4], p95=q[5], p99=q[6], max=v.max(), skew=v.skew())


DESC_COLS = ['ED_SENT', 'ED_SENT_RAW', 'ED_SENT_AVG', 'ED_FAC', 'ED_EMB_NEW', 'ED_EMB', 'CD_S', 'K', 'LEN', 'NF', 'AGE', 'n_sel'] + \
            CTRL + ['LN_NF'] + YS + list(CUR.values())


def describe(P, t):
    rows = []
    for x, lab in (('ED_SENT_K3', 'ED_SENT_K3 有定义（K ≥ 3，主样本）'), ('ED_SENT_K2', 'ED_SENT_K2 有定义（K ≥ 2）')):
        d = P[P[x].notna()]
        for c in DESC_COLS:
            rows.append(dist_row(c, lab, d[c], int(d.loc[d[c].notna(), 'stock_code'].nunique())))
    k3 = P[P.ED_SENT_K3.notna()]
    for m, g in k3.groupby('month', sort=True):
        rows.append(dist_row('ED_SENT', f'K ≥ 3，月 {m}', g.ED_SENT, int(g.stock_code.nunique())))
    for c in ('ED_SENT', 'K', 'LEN', 'AGE'):
        rows.append(dist_row(f'{c}_S105', 'S105：ED_SENT_S105_K3 有定义', P.loc[P.ED_SENT_S105_K3.notna(), f'{c}_S105']))
    for c in ('n_sent', 'n_char', 'n_tok', 'n_fac'):
        rows.append(dist_row(c, '研报层面：有盈利类边的全部研报', t[c]))
    return pd.DataFrame(rows)


CORR_COLS = ['ED_SENT', 'ED_SENT_RAW', 'ED_SENT_AVG', 'ED_FAC', 'ED_EMB_NEW', 'ED_EMB', 'CD_S', 'K', 'LEN', 'LN_LEN', 'AGE', 'NF', 'LN_MKCAP',
             'ED_SENT_S105']


def correlations(P, pairs):
    out = []
    for x, lab in (('ED_SENT_K3', '公司月：ED_SENT_K3 有定义（K ≥ 3）'), ('ED_SENT_K2', '公司月：ED_SENT_K2 有定义（K ≥ 2）')):
        d = P[P[x].notna()][CORR_COLS]
        for meth in ('pearson', 'spearman'):
            c = d.corr(method=meth, min_periods=30)
            c.insert(0, 'variable', c.index)
            c.insert(0, 'method', meth)
            c.insert(0, 'sample', lab)
            out.append(c.reset_index(drop=True))
        n = d.notna().astype(int)
        nn = n.T @ n
        nn.insert(0, 'variable', nn.index)
        nn.insert(0, 'method', 'n_pairs')
        nn.insert(0, 'sample', lab)
        out.append(nn.reset_index(drop=True))
    pc = [f'sim_{m}' for m in MEAS]
    for meth in ('pearson', 'spearman'):
        c = pairs[pc].corr(method=meth)
        c.insert(0, 'variable', c.index)
        c.insert(0, 'method', meth)
        c.insert(0, 'sample', f'研报对：同一公司月两家券商（K ≥ 2，{len(pairs)} 对）')
        out.append(c.reset_index(drop=True))
    return pd.concat(out, ignore_index=True)


def sample_steps(P, reg, t):
    rows = []

    def add(section, step, month, mask):
        x = P[mask]
        rows.append(dict(section=section, step=step, month=month, n=int(len(x)), n_firms=int(x.stock_code.nunique())))

    rows.append(dict(section='文本', step='有盈利类边的研报（有原句）', month='全部', n=len(t), n_firms=int(t.stock_code.nunique())))
    rows.append(dict(section='文本', step='拼接原句超过 512 个词元（被截断）', month='全部', n=int(t.truncated.sum()), n_firms=np.nan))
    add('样本形成', '326 家公司 × 12 个月', '全部', pd.Series(True, index=P.index))
    add('样本形成', '当月有样本研报（n_sel ≥ 1）', '全部', P.n_sel >= 1)
    for n in (1, 2, 3, 5):
        add('样本形成', f'当月入选研报中有盈利类边的 K ≥ {n}', '全部', P.K >= n)
    for n in (2, 3):
        add('样本形成', f'K ≥ {n} 且不在现有 2962 个公司月面板', '全部', (P.K >= n) & ~P.in_panel2962)
        add('样本形成', f'K ≥ {n} 且不在 cos_outcomes 面板（市场变量为补算）', '全部', (P.K >= n) & ~P.in_cos_panel)
        add('样本形成', f'K ≥ {n} 且 LN_MKCAP 缺失', '全部', (P.K >= n) & P.LN_MKCAP.isna())
        add('样本形成', f'K ≥ {n} 且 sw 缺失', '全部', (P.K >= n) & P.sw.isna())
    add('样本形成', 'S105：K_S105 ≥ 3', '全部', P.ED_SENT_S105_K3.notna())
    add('样本形成', 'S105：K_S105 ≥ 3 且当月口径 K ≥ 3', '全部', P.ED_SENT_S105_K3.notna() & P.ED_SENT_K3.notna())
    for x in ('ED_SENT_K3', 'ED_SENT_K2', 'ED_SENT_S105_K3'):
        for y in YS + list(CUR.values()) + [f'{y}_LAG' for y in YS]:
            add(f'变量非缺失（{x}）', y, '全部', P[x].notna() & P[y].notna())
    for m in MONTHS:
        mm = P.month == m
        add('各月公司月数', '当月有样本研报', m, mm & (P.n_sel >= 1))
        for x in ('ED_SENT_K3', 'ED_SENT_K2', 'ED_SENT_S105_K3'):
            add('各月公司月数', x, m, mm & P[x].notna())
        add('各月公司月数', 'ED_SENT_K3 且不在现有 2962 面板', m, mm & P.ED_SENT_K3.notna() & ~P.in_panel2962)
        add('各月公司月数', 'ED_SENT_K2 且不在现有 2962 面板', m, mm & P.ED_SENT_K2.notna() & ~P.in_panel2962)
    out = pd.DataFrame(rows)
    mr = reg[reg.case.isin(['main', 'lag', 's105'])][['group', 'measure', 'threshold', 'spec', 'y', 'n', 'n_firms', 'n_singletons']]
    mr = mr.assign(section='最终回归观测数（剔除单例后）',
                   step=lambda d: d.group + '、' + d.measure + '、' + d.threshold + '、设定' + d.spec.astype(str) + '：' + d.y, month='全部')
    return pd.concat([out, mr[['section', 'step', 'month', 'n', 'n_firms', 'n_singletons']]], ignore_index=True)


def examples(P, used, t, company, n=5):
    d = P[P.ED_SENT_K3.notna()].sort_values('ED_SENT_K3')
    txt = t.set_index('report_id').text
    lines = ['ED_SENT（K ≥ 3，当月口径）最高和最低的各 5 个公司月：各券商入选研报的拼接原句（盈利与业绩类边的 sentence / factor_sentence）', '']
    for title, part in (('===== ED_SENT 最低（各家原句最像）=====', d.head(n)), ('===== ED_SENT 最高（各家原句最不像）=====', d.tail(n).iloc[::-1])):
        lines.append(title)
        for r in part.itertuples(index=False):
            s = used[(used.stock_code == r.stock_code) & (used.month == r.month)].sort_values(['date', 'broker'])
            lines.append(f'\n{r.stock_code} {company.get(r.stock_code, "")}　月 {r.month}　K = {r.K}　ED_SENT = {r.ED_SENT:.3f}　ED_SENT_RAW = {r.ED_SENT_RAW:.3f}　'
                         f'ED_SENT_AVG = {r.ED_SENT_AVG:.3f}　ED_FAC = {r.ED_FAC:.3f}　平均字数 = {r.LEN:.0f}')
            for x in s.itertuples(index=False):
                lines.append(f'  {x.date} {x.broker}：{txt[x.report_id]}')
        lines.append('')
    return '\n'.join(lines)


# ---------------------------------------------------------------- 衔接核对
def link_checks(P, sel105, sample, version):
    from src.config import study_dir
    out = {}
    em = pd.read_parquet(study_dir(UP_EM, sample, version) / 'panel.parquet', columns=['stock_code', 'month', 'KE_NEW', 'ED_EMB_NEW'])
    j = em.merge(P[['stock_code', 'month', 'K', 'ED_FAC']], on=['stock_code', 'month'], how='left', validate='1:1')
    m = j.ED_EMB_NEW.notna()
    d = (j.ED_FAC - j.ED_EMB_NEW).abs()
    out['ed_fac_vs_ed_emb_new'] = dict(n_upstream_rows=len(j), n_defined=int(m.sum()), max_abs_diff=float(d[m].max()),
                                       n_diff_gt_1e10=int((d[m] > 1e-10).sum()), n_diff_gt_1e6=int((d[m] > 1e-6).sum()), n_fac_defined_where_upstream_missing=int((~m & j.ED_FAC.notna()).sum()),
                                       n_k_ne_ke_new=int((j.K != j.KE_NEW).sum()))
    st = pd.read_parquet(study_dir(UP_SEL, sample, version) / 'stock_selected.parquet', columns=['variant', 'report_id', 'stock_code', 'month'])
    st = st[st.variant == 'S']
    a = set(zip(st.stock_code, st.month, st.report_id))
    b = set(zip(sel105.stock_code, sel105.month, sel105.report_id))
    out['s105_selection_vs_stock_selected_S'] = dict(n_mine=len(b), n_upstream=len(a), n_only_mine=len(b - a), n_only_upstream=len(a - b))
    cp = pd.read_parquet(study_dir(UP_MKT, sample, version) / 'panel.parquet', columns=['code', 'month'] + MKT_COLS)
    jj = P[['code', 'month'] + MKT_COLS].merge(cp.rename(columns={c: f'{c}_up' for c in MKT_COLS}), on=['code', 'month'], how='inner', validate='1:1')

    def nbad(a, b):
        return int((~(((a - b).abs() <= 1e-10) | (a.isna() & b.isna()))).sum())

    out['market_vars_vs_cos_outcomes'] = dict(n_overlap=len(jj), **{c: nbad(jj[c], jj[f'{c}_up']) for c in MKT_COLS})
    hcols = MKT_COLS + ['RET_NEXT', 'RET_CUR', 'LN_MKCAP', 'sw']
    hp = pd.read_parquet(study_dir(UP_H12, sample, version) / 'panel.parquet', columns=['code', 'month'] + hcols)
    jh = P[['code', 'month'] + hcols].merge(hp.rename(columns={c: f'{c}_up' for c in hcols}), on=['code', 'month'], how='inner', validate='1:1')
    out['vars_vs_h12_panel'] = dict(n_overlap=len(jh), **{c: (nbad(jh[c], jh[f'{c}_up']) if c != 'sw' else int((jh.sw.fillna('') != jh.sw_up.fillna('')).sum()))
                                                         for c in hcols})
    return out, set(zip(cp.code, cp.month)), set(zip(em.stock_code, em.month))


def mtime(p):
    from pathlib import Path
    p = Path(p)
    return dict(path=p.as_posix(), mtime=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(p.stat().st_mtime)), size=p.stat().st_size) if p.exists() else dict(path=p.as_posix(), missing=True)


def upstream_files(sample, version):
    from src.config import DAILY, FINANCIAL, study_dir
    from src.graph.load import data_dir
    from src.studies.forecast_accuracy.sample import INDUSTRY
    fs = [data_dir(version) / 'edges.parquet', data_dir(version) / 'nodes.parquet',
          study_dir(UP_SEL, sample, version) / 'reports.parquet', study_dir(UP_SEL, sample, version) / 'stock_selected.parquet',
          study_dir(UP_SEL, sample, version) / 'afd.parquet',
          study_dir(UP_EVENT, sample, version) / 'factor_texts.parquet', study_dir(UP_EVENT, sample, version) / 'factor_vectors.npy',
          study_dir(UP_H12, sample, version) / 'afd_h12.parquet', study_dir(UP_H12, sample, version) / 'panel.parquet',
          study_dir(UP_EM, sample, version) / 'panel.parquet', study_dir(UP_MKT, sample, version) / 'panel.parquet',
          FINANCIAL, DAILY, INDUSTRY]
    return [mtime(f) for f in fs]


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.config import study_dir
    from src.studies.category_divergence_monthly import compute as C
    from src.studies.category_earnsent_monthly import selfcheck as SC
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    ups = upstream_files(sample, version)
    xr, codes, scode, frep = H.load_reports(sample, version)
    xr = xr.merge(pd.read_parquet(frep, columns=['report_id', 'company']), on='report_id', how='left', validate='1:1')
    company = xr.drop_duplicates('stock_code').set_index('stock_code').company.to_dict()

    e = earn_edges(sample, version)
    t, s = report_texts(e)
    vec, pos, emb_info = build_vectors(t, s, out, sample, version)
    mE = xr.set_index('report_id').m_EARN
    if not (mE.reindex(t.report_id).to_numpy() == t.n_fac.to_numpy()).all():
        raise SystemExit('m_EARN 与盈利类因素个数不一致')
    print(f'有原句的研报 {len(t)} 篇；句数均值 {t.n_sent.mean():.2f}、字数均值 {t.n_char.mean():.1f}；截断 {int(t.truncated.sum())} 篇；'
          f'向量 {emb_info["report"]}（{time.perf_counter() - t0:.1f} 秒）')

    base = pd.DataFrame([(c, scode[c], m) for c in codes for m in MONTHS], columns=['code', 'stock_code', 'month'])
    sel = H.select_month(xr)
    fm, used = firm_month(sel, t, vec, pos)
    sel105 = C.select_latest(xr, MONTHS, WIN105)
    if sel105.duplicated(['stock_code', 'month', 'broker']).any():
        raise SystemExit('S105 同一公司月同一券商入选多份')
    fm105, used105 = firm_month(sel105, t, vec, pos, suffix='_S105')
    P = base.merge(fm, on=['stock_code', 'month'], how='left', validate='1:1')
    if P.n_sel.notna().sum() != len(fm):
        raise SystemExit('有入选研报的公司月不在 326 × 12 里')
    P = P.merge(fm105[['stock_code', 'month', 'n_sel_S105', 'K_S105', 'AGE_S105', 'LEN_S105', 'NF_S105', 'ED_SENT_S105']],
                on=['stock_code', 'month'], how='left', validate='1:1')
    for c in ('n_sel', 'K', 'n_sel_S105', 'K_S105'):
        P[c] = P[c].fillna(0).astype('int64')
    for mm in MEAS:
        P[f'ED_{mm}_K3'] = P[f'ED_{mm}'].where(P.K >= 3)
    P['ED_SENT_K2'] = P.ED_SENT.where(P.K >= 2)
    P['ED_SENT_S105_K3'] = P.ED_SENT_S105.where(P.K_S105 >= 3)
    P['LN_NB'] = np.log(P.K.where(P.K > 0))
    P['LN_LEN'] = np.log(P.LEN)
    P['LN_NF'] = np.log(P.NF)
    P['LN_NB_S105'] = np.log(P.K_S105.where(P.K_S105 > 0))
    P['LN_LEN_S105'] = np.log(P.LEN_S105)
    print(f'当月口径 K ≥ 2 / 3：{int((P.K >= 2).sum())} / {int((P.K >= 3).sum())}；S105 K ≥ 3：{int(P.ED_SENT_S105_K3.notna().sum())}'
          f'（{time.perf_counter() - t0:.1f} 秒）')

    # 被解释变量、控制变量（调用 h12 的上游函数，对 326 × 12 全部格计算）
    fa = study_dir(UP_H12, sample, version) / 'afd_h12.parquet'
    a12 = pd.read_parquet(fa)
    akeep = ['code', 'month', 'Y1', 'Y2', 'AFD_H1_NEXT', 'AFD_H2_NEXT', 'AFD_H1_NEXT_W', 'AFD_H2_NEXT_W', 'AFD_H1_CUR_W', 'AFD_H2_CUR_W',
             'N_H1_NEXT', 'N_H2_NEXT']
    mi = H.mkcap_industry(base)
    rets = H.returns(codes)
    mv = H.market_vars(base)
    P = P.merge(mi, on=['code', 'month'], how='left', validate='1:1').merge(a12[akeep], on=['code', 'month'], how='left', validate='1:1')
    P = P.merge(rets, on=['code', 'month'], how='left', validate='1:1').merge(mv, on=['code', 'month'], how='left', validate='1:1')
    # LAG：月 t 的行取月 t+1 行的 _NEXT（即月 t+2 的值）
    nxt = P[['code', 'month'] + YS].copy()
    nxt['month'] = nxt.month.map(lambda m: str(pd.Period(m, 'M') - 1))
    P = P.merge(nxt.rename(columns={y: f'{y}_LAG' for y in YS}), on=['code', 'month'], how='left', validate='1:1')
    em = pd.read_parquet(study_dir(UP_EM, sample, version) / 'panel.parquet', columns=['stock_code', 'month', 'ED_EMB', 'ED_EMB_NEW', 'CD_S'])
    P = P.merge(em, on=['stock_code', 'month'], how='left', validate='1:1')
    link, cos_keys, em_keys = link_checks(P, sel105, sample, version)
    P['in_cos_panel'] = [k in cos_keys for k in zip(P.code, P.month)]
    P['in_panel2962'] = [k in em_keys for k in zip(P.stock_code, P.month)]
    print(f'衔接核对：{json.dumps(link, ensure_ascii=False)}（{time.perf_counter() - t0:.1f} 秒）')

    reg, terms = regress(P)
    fm_tab = pd.concat([fama_macbeth(P, 'ED_SENT_K3'), fama_macbeth(P, 'ED_SENT_K2')], ignore_index=True)
    val, pairs = validity(used, P, vec, pos)
    print(f'回归 {len(reg)} 个、逐月截面、效度完成（{time.perf_counter() - t0:.1f} 秒）')
    res = dict(reg=reg, reg_terms=terms, fm=fm_tab, validity=val, desc_vars=describe(P, t), desc_corr=correlations(P, pairs),
               sample_steps=sample_steps(P, reg, t))
    keep_cache = {'concat_texts.parquet', 'concat_vectors.npy', 'sentence_texts.parquet', 'sentence_vectors.npy'}
    for f in out.iterdir():  # 覆盖本研究自己的输出目录：清掉上一版的结果文件（保留向量缓存）
        if f.is_file() and f.name not in keep_cache:
            f.unlink()
    P.to_parquet(out / 'panel.parquet', index=False)
    t.to_parquet(out / 'report_texts.parquet', index=False)
    used.to_parquet(out / 'selected.parquet', index=False)
    for k, tb in res.items():
        tb.to_csv(out / f'{k}.csv', **CSV_KW)
    (out / 'examples.txt').write_text(examples(P, used, t, company), encoding='utf-8')
    chk = SC.run_checks(out, sample, version)
    chk.to_csv(out / 'selfcheck.csv', **CSV_KW)
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1),
               upstream_files=ups, embedding=emb_info,
               n_reports_with_text=len(t), n_truncated=int(t.truncated.sum()), share_truncated=float(t.truncated.mean()),
               n_selected_month=len(sel), n_selected_month_with_text=len(used), n_selected_s105=len(sel105), n_panel=len(P),
               n_defined={x: int(P[x].notna().sum()) for x in ['ED_SENT_K3', 'ED_SENT_K2', 'ED_SENT_RAW_K3', 'ED_SENT_AVG_K3', 'ED_FAC_K3', 'ED_SENT_S105_K3']},
               link=link, n_regressions=len(reg),
               params=dict(specs={k: dict(fe=v, note=SPEC_NOTE[k]) for k, v in SPECS.items()}, ys=YS, cur=CUR, controls=CTRL, controls_s105=CTRL_S105,
                           measures=MEAS_NAME, max_length=EB.MAX_LEN, drop_dec=DROP_DEC, fm_min=FM_MIN, seed=SEED, window_s105=WIN105),
               selfcheck=dict(n=len(chk), n_ok=int(chk.ok.sum()), failed=chk.loc[~chk.ok, 'item'].tolist()))
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    write_notes(out, man)
    print(f'自检 {int(chk.ok.sum())}/{len(chk)} 项通过；输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return res


def write_notes(out, man):
    lines = [
        'category_earnsent_monthly：盈利与业绩类逻辑链原句的语义分歧度（当月研报，公司 × 月）与月 t+1 的预测离散度、收益、波动率、异常成交额',
        '',
        '一、研报向量',
        '  原句：研报全部盈利与业绩类边（layer == 0 且 effect 为同篇 category == 盈利与业绩 的种子词）的 sentence、factor_sentence，',
        '    按 (report_id, 句子序号 sent_id / factor_sent_id) 去重，按序号从小到大直接拼接；句末不是“。”的句子（最后一句除外）后补一个“。”。',
        f"  向量：bge-base-zh-v1.5 的 [CLS] 向量，单位化，max_length = {EB.MAX_LEN}（超长截断；被截断 {man['n_truncated']} 篇，"
        f"占 {100 * man['share_truncated']:.2f}%）。",
        '  SENT（主）= 拼接原句向量 a_i 减去全部有原句研报的均值 mu 后单位化；SENT_RAW = a_i；',
        '  SENT_AVG = 每个句子单独过模型（单位化），研报内取均值，再减去全部研报的均值后单位化；',
        '  FAC = category_earnsem_event 的因素短语向量 EMB（事件版缓存，只读）。',
        '',
        '二、公司月（月 t = 2024-01 至 2024-12）',
        '  入选研报：发布日在月 t 自然月内的样本研报，每家券商取最新一份（category_divergence_monthly.compute.select_latest，窗口 = 当月天数；',
        '    同日按 CREAT_TM、SEQ、report_id 取最后，缺失排最前），只留有盈利类边的，篇数 K。',
        '  ED_m = 1 − 入选研报向量两两余弦相似度的均值（K ≥ 2）；_K3 / _K2 为门槛。',
        '  S105（备查）：月末往前 105 天内每家券商最新一份（select_latest，窗口 105），只留有盈利类边的，K_S105 ≥ 3，ED_SENT_S105_K3，',
        '    控制变量 LN_NB_S105、LN_LEN_S105、AGE_S105 用 S105 的入选研报算。',
        '  控制变量（月 t 月末）：LN_MKCAP（h12 的 mkcap_industry = category_divergence_monthly.compute.month_end_mkcap）、LN_NB = ln K、',
        '    LN_LEN = ln(入选研报拼接原句字数的均值)、AGE = 入选研报发布日距月末的平均天数；稳健性另加 LN_NF = ln(m_EARN 的均值)。sw = 申万一级行业。',
        '',
        '三、被解释变量（月 t+1，定义同 category_earnsem_monthly_h12）',
        '  AFD_H1_NEXT_W、AFD_H2_NEXT_W：直接读 h12 的 afd_h12.parquet（326 × 12，缩尾分位沿用）；当月值 AFD_Hk_CUR_W。',
        '  RET_NEXT、AR_CAPM_NEXT、AR_FF3_NEXT、LN_VOL_NEXT、LN_IVOL_NEXT、AB_NEXT 及 _CUR：调用 h12 的 returns、market_vars（即 monthly_returns、',
        '    cos_outcomes、abvol 的上游函数）对 326 × 12 全部格计算；与 cos_outcomes 面板、h12 面板重合格逐格核对（manifest 的 link）。',
        '  LAG（备查）：被解释变量取月 t+2（= 月 t+1 那一行的 _NEXT），列名 <变量>_LAG；月 t = 2024-12 时没有（月 t+2 = 2025-02 不在数据里）。',
        '',
        '四、回归（category_divergence_volume.compute.reg：核心解释变量在回归样本内标准化，公司聚类 CR1，先反复剔除固定效应单例）',
        '  ② 月份 FE + 控制变量；③ ② + 申万一级行业 FE；④ 公司 + 月份 FE + 控制变量。',
        '  reg.csv 的 group：main（ED_SENT_K3）、parallel（ED_SENT_K2、ED_SENT_RAW_K3、ED_SENT_AVG_K3、ED_FAC_K3）、robust（③④：add_cur、',
        '    with_fac、drop_dec、add_nf）、lag、s105。add_term / add_coef / add_t 为附加项（with_fac 时是 ED_FAC_K3 的标准化系数）。',
        f'  fm.csv：逐月截面（③ 去掉月份 FE，ED 月内标准化），汇总只用当月回归观测数 ≥ {FM_MIN} 的月份。',
        '',
        '五、文件：panel.parquet（326 × 12）、report_texts.parquet（拼接原句、句数、字数、词元数、是否截断）、concat_texts.parquet / concat_vectors.npy',
        '  （拼接原句向量缓存，float32）、sentence_texts.parquet / sentence_vectors.npy（逐句向量缓存）、',
        '  selected.parquet（当月口径入选、有盈利类边的研报）、reg.csv、reg_terms.csv、fm.csv、validity.csv、desc_vars.csv、desc_corr.csv、',
        '  sample_steps.csv、examples.txt、selfcheck.csv、manifest.json。',
        '',
        f"运行时间 {man['runtime_seconds']} 秒；自检 {man['selfcheck']['n_ok']}/{man['selfcheck']['n']} 项通过。",
    ]
    (out / '说明.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
