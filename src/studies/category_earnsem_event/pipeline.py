"""category_earnsem_event 的计算（口径见本目录 __init__.py）。"""
import json
import time

import numpy as np
import pandas as pd

from src.ols import stars
from src.studies.category_divergence_cos_event import pipeline as E
from src.studies.category_divergence_monthly import compute as C
from src.studies.category_divergence_volume import compute as V
from src.studies.category_earnsem_event import embed as EM

STUDY = 'category_earnsem_event'
UP_EVENT = 'category_divergence_cos_event'
CSV_KW = E.CSV_KW
EARN = '盈利与业绩'
KS = (30, 100, 300)
DENSE = ['EMB', 'RAW'] + [f'C{k}' for k in KS]
MEASURES = DENSE + ['BIG', 'SOFT']
MEASURE_NAME = {'EMB': '语义向量取平均（去中心）', 'RAW': '语义向量取平均（不去中心）', 'C30': '30 个簇上的因素个数', 'C100': '100 个簇上的因素个数',
                'C300': '300 个簇上的因素个数', 'BIG': '字符二元组 TF-IDF', 'SOFT': '因素两两软匹配'}
SCHEMES = {'': 'ALL', '_PREV': 'PREV'}
THS = {'K3': 3, 'K5': 5}
SPECS, YS = E.SPECS, E.YS
UP_COLS = ['event_id', 'stock_code', 'etype', 'd', 'c', 'prev_lo', 'is_annual', 'sw', 'n_sel_nonempty', 'CD_B5', 'AFD_PRE_W'] + YS + E.CTRL
SEED = 20241205


def unit(M):
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.where(n == 0, 1, n)


# ---------------------------------------------------------------- 因素集合与向量
def load_factors(sample, version):
    """每篇研报每个大类的不同影响因素：report_id、category、cause（口径同 category_describe）。"""
    from src.graph.load import read_table
    nodes = read_table('nodes', sample, columns=['node', 'is_seed', 'category'], version=version)
    seeds = nodes[nodes.is_seed.astype(bool)][['report_id', 'node', 'category']].rename(columns={'node': 'effect'})
    edges = read_table('edges', sample, columns=['cause', 'effect', 'layer'], version=version)
    e = edges[edges.layer == 0].merge(seeds, on=['report_id', 'effect'], how='left', validate='m:1')
    if e.category.isna().any():
        raise SystemExit('edges 表里有边的 effect 不是同篇的种子词节点')
    return e[['report_id', 'category', 'cause']].drop_duplicates().reset_index(drop=True)


def report_sets(fac, ix, cat=None):
    """{report_id: 因素下标数组}；cat 给出时只用该大类的因素。"""
    f = (fac if cat is None else fac[fac.category == cat])[['report_id', 'cause']].drop_duplicates()
    f = f.assign(i=f.cause.map(ix)).sort_values(['report_id', 'cause'])
    return {rid: s.to_numpy() for rid, s in f.groupby('report_id', sort=True).i}


def report_vectors(sets, V0, ks=()):
    """各口径的研报向量（都已单位化）：{名: 矩阵}，以及研报顺序、去中心后的因素向量。"""
    from sklearn.cluster import KMeans
    rids = sorted(sets)
    occ = np.concatenate([sets[r] for r in rids])
    mu = V0[occ].mean(axis=0)
    Cc = unit(V0 - mu)
    vec = {'EMB': unit(np.vstack([Cc[sets[r]].mean(axis=0) for r in rids])), 'RAW': unit(np.vstack([V0[sets[r]].mean(axis=0) for r in rids]))}
    used = np.unique(occ)
    labels = {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=5, random_state=0).fit(Cc[used])
        lab = np.full(len(V0), -1)
        lab[used] = km.labels_
        M = np.zeros((len(rids), k), dtype='float32')
        for a, r in enumerate(rids):
            np.add.at(M[a], lab[sets[r]], 1)
        vec[f'C{k}'] = unit(M)
        labels[k] = lab
    return rids, vec, Cc, labels


def bigram_vectors(sets, texts, rids):
    from sklearn.feature_extraction.text import TfidfVectorizer
    docs = [[texts[i] for i in sets[r]] for r in rids]
    tv = TfidfVectorizer(analyzer=lambda fs: [f[i:i + 2] for f in fs for i in range(len(f) - 1)])
    return tv.fit_transform(docs).tocsr()  # 每行已 L2 单位化


# ---------------------------------------------------------------- 事件层面
def pair_mean(S):
    return float(S[np.triu_indices(len(S), 1)].mean())


def soft_sim(A, B):
    S = A @ B.T
    return 0.5 * (S.max(axis=1).mean() + S.max(axis=0).mean())


def event_measures(xr, ev, sets, pos, vec, big=None, Cc=None, light=False):
    """每个事件、每种入选口径：有该类因素的入选研报篇数 KE、因素个数均值、平均年龄，以及各指标的分歧度（KE ≥ 2 时）。
    light=True 时只算口径 ALL 的 EMB。返回 (事件表, 口径 ALL 的入选研报表)。"""
    xs = xr.sort_values(C.SEL_SORT, kind='mergesort', na_position='first')
    by = {sc: g for sc, g in xs.groupby('stock_code', sort=False)}
    has = set(pos)
    rows, sels = [], []
    for r in ev.itertuples(index=False):
        g = by.get(r.stock_code, xs.iloc[:0])
        rec = {'event_id': r.event_id}
        for suf, kind in SCHEMES.items():
            if light and kind != 'ALL':
                continue
            sel = E.select_event(g, r.c) if kind == 'ALL' else E.select_event(g, r.c, lo=r.prev_lo)
            sel = sel[sel.report_id.isin(has)]
            k = len(sel)
            rec[f'KE{suf}'] = k
            if k:
                rec[f'UNITS_E{suf}'] = float(np.mean([len(sets[x]) for x in sel.report_id]))
                rec[f'AGE_E{suf}'] = float(sel.age.mean())
            if k >= 2:
                idx = [pos[x] for x in sel.report_id]
                for m in (['EMB'] if light else DENSE):
                    rec[f'ED_{m}{suf}'] = 1 - pair_mean(vec[m][idx] @ vec[m][idx].T)
                if not light:
                    rec[f'ED_BIG{suf}'] = 1 - pair_mean((big[idx] @ big[idx].T).toarray())
                    fs = [Cc[sets[x]] for x in sel.report_id]
                    rec[f'ED_SOFT{suf}'] = 1 - float(np.mean([soft_sim(fs[a], fs[b]) for a in range(k) for b in range(a + 1, k)]))
            if kind == 'ALL':
                sels.append(sel[['report_id', 'broker', 'date', 'age']].assign(event_id=r.event_id))
        rows.append(rec)
    out = pd.DataFrame(rows)
    for c in [c for c in out.columns if c.startswith('KE')]:
        out[c] = out[c].fillna(0).astype('int64')
    return out, pd.concat(sels, ignore_index=True)


# ---------------------------------------------------------------- 效度检验
def validity(sel, ev, sets, pos, vec, big, Cc):
    """同一事件内的研报对 (i, j) 的相似度，对比 i 与另一家公司同类型事件的入选研报、i 与同行业另一家公司同类型事件的入选研报。"""
    rng = np.random.default_rng(SEED)
    s = sel.merge(ev[['event_id', 'stock_code', 'etype', 'sw']], on='event_id', validate='m:1')
    pool = {t: g[['report_id', 'stock_code', 'sw']].drop_duplicates().to_numpy() for t, g in s.groupby('etype')}
    pairs = set()
    I, J, JX, JS = [], [], [], []
    for (eid, stock, et, sw), g in s.groupby(['event_id', 'stock_code', 'etype', 'sw'], sort=True):
        rid = g.report_id.tolist()
        p = pool[et]
        other = p[p[:, 1] != stock]
        same_ind = other[other[:, 2] == sw]
        for a in range(len(rid)):
            for b in range(a + 1, len(rid)):
                key = (rid[a], rid[b])
                if key in pairs:
                    continue
                pairs.add(key)
                I.append(pos[rid[a]])
                J.append(pos[rid[b]])
                JX.append(pos[other[rng.integers(len(other)), 0]])
                JS.append(pos[same_ind[rng.integers(len(same_ind)), 0]] if len(same_ind) else -1)
    I, J, JX, JS = (np.array(v) for v in (I, J, JX, JS))
    ok = JS >= 0
    rids = sorted(sets)
    rows = []

    def sims(m, A, B):
        if m in vec:
            return np.einsum('ij,ij->i', vec[m][A], vec[m][B])
        if m == 'BIG':
            return np.asarray(big[A].multiply(big[B]).sum(axis=1)).ravel()
        return np.array([soft_sim(Cc[sets[rids[a]]], Cc[sets[rids[b]]]) for a, b in zip(A, B)])

    for m in MEASURES:
        same, cross = sims(m, I, J), sims(m, I, JX)
        ind = sims(m, I[ok], JS[ok])
        rows.append(dict(measure=m, measure_name=MEASURE_NAME[m], n_pairs=len(I), mean_same_event=same.mean(), mean_other_firm=cross.mean(),
                         sd_other_firm=cross.std(ddof=1), std_diff=(same.mean() - cross.mean()) / cross.std(ddof=1),
                         share_same_gt_other=float((same > cross).mean()), n_pairs_same_industry=int(ok.sum()),
                         mean_same_industry=ind.mean(), share_same_gt_industry=float((same[ok] > ind).mean())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 回归
def ctrl_of(suf):
    return ['LN_MKCAP', f'LN_NB_E{suf}', f'LN_UNITS_E{suf}', f'AGE_E{suf}']


def reg_list():
    out = []

    def add(group, measure, scheme, th, case, no, y, x, ctrl, drop_annual=False, add_term=''):
        fe, has_c = SPECS[no]
        out.append(dict(group=group, measure=measure, scheme=scheme, threshold=th, case=case, spec=no, y=y, x=x,
                        ctrl=(list(ctrl) if has_c else []) + ([add_term] if add_term else []), fe=fe, drop_annual=drop_annual, add_term=add_term))

    for m in MEASURES:
        for suf, kind in SCHEMES.items():
            for th in THS:
                for y in YS:
                    for no in SPECS:
                        add('main', m, kind, th, 'main', no, y, f'ED_{m}{suf}_{th}', ctrl_of(suf))
    for th in THS:
        x = f'ED_EMB_{th}'
        for y in YS:
            for no in (3, 4):
                add('robust', 'EMB', 'ALL', th, 'add_cd', no, y, x, ctrl_of(''), add_term='CD_B5')
                add('robust', 'EMB', 'ALL', th, 'no_annual', no, y, x, ctrl_of(''), drop_annual=True)
        for no in (3, 4):
            add('robust', 'EMB', 'ALL', th, 'add_pre', no, 'AFD_W', x, ctrl_of(''), add_term='AFD_PRE_W')
    for y in YS:
        for no in SPECS:
            add('allcat', 'EMB_ALLCAT', 'ALL', 'K5', 'main', no, y, 'ED_EMB_ALLCAT_K5', E.CTRL)
        for no in (3, 4):
            add('allcat', 'EMB_ALLCAT', 'ALL', 'K5', 'add_cd', no, y, 'ED_EMB_ALLCAT_K5', E.CTRL, add_term='CD_B5')
    return out


def regress(P):
    rows, terms = [], []
    for q in reg_list():
        d = P[~P.is_annual] if q['drop_annual'] else P
        core, trows, s = V.reg(d, q['y'], q['x'], q['ctrl'], q['fe'], 'stock_code')
        r = {k: q[k] for k in ('group', 'measure', 'scheme', 'threshold', 'case', 'spec', 'y', 'x', 'add_term')}
        r.update(controls_list='+'.join(q['ctrl']) or '无', fe_list='+'.join(q['fe']), drop_annual=int(q['drop_annual']))
        for k in ('coef', 'se', 't', 'p', 'n', 'n_firms', 'n_clusters', 'n_singletons', 'r2', 'adj_r2'):
            r[k] = core.get(k, np.nan)
        r['stars'] = stars(r['p']) if np.isfinite(r['p']) else ''
        tmap = {t['X']: t for t in trows}
        for k in ('coef', 't'):
            r[f'add_{k}'] = tmap[q['add_term']][k] if q['add_term'] in tmap else np.nan
        rows.append(r)
        terms += [dict(group=q['group'], measure=q['measure'], scheme=q['scheme'], threshold=q['threshold'], case=q['case'], spec=q['spec'],
                       y=q['y'], term=t['X'], is_core=int(t['X'] == q['x']), coef=t['coef'], se=t['se'], t=t['t'], p=t['p'], stars=stars(t['p']),
                       n=t['n']) for t in trows]
    return pd.DataFrame(rows), pd.DataFrame(terms)


# ---------------------------------------------------------------- 描述
def describe(P):
    rows = []
    cols = [f'ED_{m}{suf}_{th}' for th in THS for suf in SCHEMES for m in MEASURES] + ['ED_EMB_ALLCAT_K5', 'CD_B5', 'KE', 'KE_PREV', 'UNITS_E', 'AGE_E']
    for c in cols:
        v = P[c].dropna() if not c.startswith('KE') else P.loc[P[c] >= 1, c]
        q = v.quantile([0.25, 0.5, 0.75])
        rows.append(dict(variable=c, n=len(v), mean=v.mean(), sd=v.std(ddof=1), min=v.min(), p25=q[0.25], p50=q[0.5], p75=q[0.75], max=v.max()))
    return pd.DataFrame(rows)


def correlations(P):
    cols = [f'ED_{m}_K3' for m in MEASURES] + ['ED_EMB_PREV_K3', 'ED_EMB_ALLCAT_K5', 'CD_B5', 'LN_MKCAP', 'LN_NB_E', 'LN_UNITS_E', 'AGE_E', 'AFD_W']
    c = P[cols].corr(min_periods=30)
    c.insert(0, 'variable', c.index)
    return c


def sample_steps(P):
    rows = []
    for lab, m in [('全部事件', pd.Series(True, index=P.index))] + \
                  [(f'{kind} 口径：有盈利类因素的入选研报 ≥ {n} 篇', P[f'KE{suf}'] >= n) for suf, kind in SCHEMES.items() for n in (2, 3, 5)] + \
                  [(f'ALL 口径 ≥ {n} 篇且 AFD_W 有定义', (P.KE >= n) & P.AFD_W.notna()) for n in (3, 5)] + \
                  [('CD_B5 有定义（对照）', P.CD_B5.notna())]:
        rec = {'step': lab}
        rec.update({t: int((m & (P.etype == t)).sum()) for t in E.ETYPES})
        rec['合计'] = int(m.sum())
        rows.append(rec)
    return pd.DataFrame(rows)


def examples(P, sel, xr, sets, texts, n=6):
    """口径 ALL、K_E ≥ 5 的事件中 ED_EMB 最高和最低的各 n 个：各券商的盈利类因素清单。"""
    d = P[P.KE >= 5].sort_values('ED_EMB')
    info = xr.set_index('report_id')[['company']]
    lines = []
    for title, part in (('ED_EMB 最低（各家讲的最像）', d.head(n)), ('ED_EMB 最高（各家讲的最不像）', d.tail(n).iloc[::-1])):
        lines.append(f'===== {title} =====')
        for r in part.itertuples(index=False):
            s = sel[sel.event_id == r.event_id].sort_values('date')
            lines.append(f'\n{r.stock_code} {info.company.get(s.report_id.iloc[0], "")}　{r.etype}　披露日 {r.d}　K_E = {r.KE}　ED_EMB = {r.ED_EMB:.3f}　'
                         f'ED_SOFT = {r.ED_SOFT:.3f}　ED_BIG = {r.ED_BIG:.3f}　CD_B5 = {r.CD_B5:.3f}')
            for x in s.itertuples(index=False):
                lines.append(f'  {x.date} {x.broker}：' + '；'.join(texts[i] for i in sets[x.report_id]))
        lines.append('')
    return '\n'.join(lines)


# ---------------------------------------------------------------- 自检
def selfcheck(P, reg, xr, sets, sets_all, pos, vec, sel):
    rows = []

    def chk(name, ok, note=''):
        rows.append(dict(check=name, ok=bool(ok), note=str(note)))

    m = xr.set_index('report_id')
    n_e = pd.Series({r: len(v) for r, v in sets.items()})
    chk('每篇研报盈利类因素个数等于 reports.parquet 的 m_EARN', (m.m_EARN.reindex(n_e.index) == n_e).all() and int((m.m_EARN > 0).sum()) == len(n_e),
        f'{len(n_e)} 篇有盈利类因素')
    n_a = pd.Series({r: len(v) for r, v in sets_all.items()})
    chk('有因素的研报集合等于 m ≥ 1 的研报集合', set(n_a.index) == set(m.index[m.m > 0]), f'{len(n_a)} 篇图非空')
    chk('ALLCAT 口径的入选篇数等于上游 n_sel_nonempty', (P.KA == P.n_sel_nonempty).all())
    # ED_EMB 另一条路径：逐对点积
    diff = 0.0
    for eid, g in sel.groupby('event_id'):
        if len(g) < 2:
            continue
        U = vec['EMB'][[pos[x] for x in g.report_id]]
        tot = [float(np.dot(U[a], U[b])) for a in range(len(U)) for b in range(a + 1, len(U))]
        diff = max(diff, abs(1 - np.mean(tot) - P.loc[P.event_id == eid, 'ED_EMB'].iloc[0]))
    chk('ED_EMB 逐对点积重算一致', diff < 1e-5, f'最大差 {diff:.2e}')
    chk('入选研报都不晚于截止日 c', (sel.merge(P[['event_id', 'c']], on='event_id').eval('date <= c')).all())
    # 设定 ① 的系数用 numpy 直接重算
    for th in THS:
        for y in ('AFD_W', 'AB_E'):
            x = f'ED_EMB_{th}'
            d = P[P[x].notna() & P[y].notna()]
            z = (d[x] - d[x].mean()) / d[x].std(ddof=1)
            X = np.column_stack([z, pd.get_dummies(d.etype).to_numpy(float)])
            b = np.linalg.lstsq(X, d[y].to_numpy(float), rcond=None)[0][0]
            r = reg[(reg.group == 'main') & (reg.x == x) & (reg.y == y) & (reg.spec == 1)].iloc[0]
            chk(f'设定 ① {y} ~ {x} 的系数 numpy 重算一致', abs(b - r.coef) < 1e-6 and len(d) == r.n, f'{b:.6f} vs {r.coef:.6f}，N = {len(d)}')
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.config import study_dir
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    xr, rep_file = E.load_reports(sample, version)
    f = study_dir(UP_EVENT, sample, version) / 'panel.parquet'
    if not f.exists():
        raise SystemExit(f'缺少 {f}。请先运行 python run.py study {UP_EVENT}')
    ev = pd.read_parquet(f)[UP_COLS].copy()

    fac = load_factors(sample, version)
    texts = sorted(fac.cause.unique())
    ix = {t: i for i, t in enumerate(texts)}
    V0, emb_info = EM.factor_vectors(texts, out)
    sets = report_sets(fac, ix, EARN)
    sets_all = report_sets(fac, ix)
    rids, vec, Cc, labels = report_vectors(sets, V0, KS)
    pos = {r: i for i, r in enumerate(rids)}
    big = bigram_vectors(sets, texts, rids)
    rids_a, vec_a, _, _ = report_vectors(sets_all, V0)
    pos_a = {r: i for i, r in enumerate(rids_a)}
    print(f'不同因素 {len(texts)} 个（盈利类 {len(np.unique(np.concatenate(list(sets.values()))))} 个）；有盈利类因素的研报 {len(sets)} 篇'
          f'（{time.perf_counter() - t0:.1f} 秒）')

    em, sel = event_measures(xr, ev, sets, pos, vec, big, Cc)
    ea, _ = event_measures(xr, ev, sets_all, pos_a, vec_a, light=True)
    ea = ea.rename(columns={'KE': 'KA', 'UNITS_E': 'UNITS_A', 'AGE_E': 'AGE_A', 'ED_EMB': 'ED_EMB_ALLCAT'})
    P = ev.merge(em, on='event_id', how='left', validate='1:1').merge(ea, on='event_id', how='left', validate='1:1')
    new = {}
    for suf in SCHEMES:
        new[f'LN_NB_E{suf}'] = np.log(P[f'KE{suf}'].where(P[f'KE{suf}'] > 0))
        new[f'LN_UNITS_E{suf}'] = np.log(P[f'UNITS_E{suf}'])
        for th, n in THS.items():
            for m in MEASURES:
                new[f'ED_{m}{suf}_{th}'] = P[f'ED_{m}{suf}'].where(P[f'KE{suf}'] >= n)
    new['ED_EMB_ALLCAT_K5'] = P.ED_EMB_ALLCAT.where(P.KA >= 5)
    P = pd.concat([P, pd.DataFrame(new)], axis=1)
    print(f'事件 {len(P)} 个；ALL 口径 K_E ≥ 3 的 {int((P.KE >= 3).sum())} 个、≥ 5 的 {int((P.KE >= 5).sum())} 个（{time.perf_counter() - t0:.1f} 秒）')

    val = validity(sel, ev, sets, pos, vec, big, Cc)
    reg, terms = regress(P)
    chk = selfcheck(P, reg, xr, sets, sets_all, pos, vec, sel)
    res = dict(reg=reg, reg_terms=terms, validity=val, desc_vars=describe(P), desc_corr=correlations(P), sample_steps=sample_steps(P), selfcheck=chk)
    P.to_parquet(out / 'panel.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    (out / 'examples.txt').write_text(examples(P, sel, xr, sets, texts), encoding='utf-8')
    cl = pd.DataFrame({'text': texts, **{f'cluster_{k}': labels[k] for k in KS}})
    cl[cl.cluster_100 >= 0].to_parquet(out / 'factor_clusters.parquet', index=False)
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1),
               upstream=dict(reports=rep_file.as_posix(), event_panel=f.as_posix()), embedding=emb_info, n_factor_texts=len(texts),
               n_reports_with_earn=len(sets), n_events=len(P), n_regressions=len(reg), kmeans=list(KS), seed=SEED,
               selfcheck=dict(n=len(chk), n_ok=int(chk.ok.sum())))
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    print(f'自检 {int(chk.ok.sum())}/{len(chk)} 项一致；输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return res
