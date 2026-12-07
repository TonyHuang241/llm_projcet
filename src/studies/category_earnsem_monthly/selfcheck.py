"""category_earnsem_monthly 的自检（由 pipeline.run 调用，结果写 selfcheck.csv）。

ED_EMB 的独立重算、回归系数的 numpy 重算、分组收益的手算都不调用事件版和 monthly_returns 的函数，只用 numpy / pandas 和原始表。"""
import numpy as np
import pandas as pd

SEED = 20241206
N_ED = 300
EARN = '盈利与业绩'
CHECK_MONTH = '2024-06'


def _unit(M):
    return M / np.linalg.norm(M, axis=1, keepdims=True)


def indep_ed(P, sel, cache, sample, version, dtype=np.float32):
    """从 factor_vectors.npy、edges / nodes 表和 stock_selected 独立重算随机公司月的 ED_EMB（自己算 mu）。
    dtype = float32 时与缓存读入后的精度相同（主比较）；float64 时另报与双精度结果的差（只作说明）。"""
    from src.graph.load import read_table
    texts = pd.read_parquet(cache / 'factor_texts.parquet').text.tolist()
    Vf = _unit(np.load(cache / 'factor_vectors.npy').astype(dtype))
    nodes = read_table('nodes', sample, columns=['node', 'is_seed', 'category'], version=version)
    seeds = nodes[nodes.is_seed.astype(bool) & (nodes.category == EARN)][['report_id', 'node']].drop_duplicates()
    edges = read_table('edges', sample, columns=['cause', 'effect', 'layer'], version=version)
    e = edges[edges.layer == 0].merge(seeds.rename(columns={'node': 'effect'}), on=['report_id', 'effect'])
    e = e[['report_id', 'cause']].drop_duplicates().sort_values(['report_id', 'cause']).reset_index(drop=True)
    ti = {t: i for i, t in enumerate(texts)}
    e['i'] = e.cause.map(ti)
    if e.i.isna().any():
        return np.inf, 0, 0, '有盈利类因素不在向量缓存的文本清单里'
    mu = Vf[e.i.to_numpy(int)].mean(axis=0)
    Cc = _unit(Vf - mu)
    rv = {r: g.to_numpy(int) for r, g in e.groupby('report_id').i}
    k3 = P[P.ED_EMB_K3.notna()]
    pick = k3.iloc[np.random.default_rng(SEED).choice(len(k3), size=min(N_ED, len(k3)), replace=False)]
    by = {k: g for k, g in sel.groupby(['stock_code', 'month'])}
    md, nke = 0.0, 0
    for r in pick.itertuples(index=False):
        g = by[(r.stock_code, r.month)]
        ids = [x for x in g.report_id if x in rv]
        nke += int(len(ids) != r.KE)
        U = np.vstack([Cc[rv[x]].mean(axis=0) for x in ids])
        U = _unit(U)
        S = U @ U.T
        ed = 1 - S[np.triu_indices(len(ids), 1)].mean()
        md = max(md, abs(ed - r.ED_EMB_K3))
    return md, len(pick), nke, ''


def own_reg(P, y, x, ctrl, fe):
    """y ~ 标准化 x + ctrl + 固定效应：自己剔除单例、交替投影去均值、OLS、按公司聚类的 CR1（K 计入常数项和全部虚拟变量）。"""
    d = P[list(dict.fromkeys([y, x] + ctrl + fe + ['stock_code']))].dropna()
    while True:
        bad = np.zeros(len(d), dtype=bool)
        for c in fe:
            bad |= d.groupby(c)[c].transform('size').to_numpy() == 1
        if not bad.any():
            break
        d = d[~bad]
    z = (d[x] - d[x].mean()) / d[x].std(ddof=1)
    M = np.column_stack([z.to_numpy(float)] + [d[c].to_numpy(float) for c in ctrl])
    Y = d[y].to_numpy(float)[:, None]
    A = np.hstack([Y, M])
    codes = [pd.factorize(d[c])[0] for c in fe]
    for _ in range(5000):
        old = A.copy()
        for g in codes:
            s = np.zeros((g.max() + 1, A.shape[1]))
            np.add.at(s, g, A)
            A = A - (s / np.bincount(g)[:, None])[g]
        if np.abs(A - old).max() < 1e-14:
            break
    Yt, Xt = A[:, 0], A[:, 1:]
    XtX_inv = np.linalg.inv(Xt.T @ Xt)
    b = XtX_inv @ Xt.T @ Yt
    e = Yt - Xt @ b
    n = len(d)
    k = 1 + Xt.shape[1] + sum(len(np.unique(g)) - 1 for g in codes)
    cl = pd.factorize(d.stock_code)[0]
    G = cl.max() + 1
    S = np.zeros((G, Xt.shape[1]))
    np.add.at(S, cl, Xt * e[:, None])
    Vm = XtX_inv @ (S.T @ S) @ XtX_inv * G / (G - 1) * (n - 1) / (n - k)
    se = np.sqrt(Vm[0, 0])
    return b[0], se, b[0] / se, n


def run_checks(P, reg, port, sel, used, R, sample, version):
    from src.studies.category_divergence_cos_event import pipeline as E
    from src.studies.category_earnsem_event import pipeline as EV
    from src.studies.category_earnsem_monthly import pipeline as PL
    rows = []

    def chk(item, ok, detail=''):
        rows.append(dict(item=item, ok=bool(ok), detail=str(detail)))
        print(f'  自检 {"通过" if ok else "不通过"}：{item}（{detail}）')

    sets, sets_all = R['sets'], R['sets_all']
    # 1 盈利类因素个数与 m_EARN 逐篇一致
    ne = sel.report_id.map(lambda r: len(sets[r]) if r in sets else 0)
    na = sel.report_id.map(lambda r: len(sets_all[r]) if r in sets_all else 0)
    chk('入选研报（口径 S 全部）的盈利类因素个数等于 stock_selected 的 m_EARN', (ne == sel.m_EARN).all(),
        f'{len(sel)} 行，{int((ne != sel.m_EARN).sum())} 行不一致')
    chk('入选研报有因素（全部大类）当且仅当 stock_selected 的 m > 0（m 是五类连接数之和，一个因素连到两类计两次，故只比有无）',
        ((na > 0) == (sel.m > 0)).all() and (na <= sel.m).all(), f'{int(((na > 0) != (sel.m > 0)).sum())} 行不一致；不同因素数 > m 的 {int((na > sel.m).sum())} 行')
    chk('EMB_ALLCAT 的入选篇数 K_A 等于上游 n_sel_nonempty（全部 2962 行）', (P.KA == P.n_sel_nonempty).all(),
        f'{int((P.KA != P.n_sel_nonempty).sum())} 行不一致')
    # 2 独立重算 ED_EMB
    md, n, nke, note = indep_ed(P, sel, R['cache'], sample, version)
    md64, _, _, _ = indep_ed(P, sel, R['cache'], sample, version, np.float64)
    chk(f'独立重算 {n} 个随机公司月（口径 S、K3）的 ED_EMB（自己算 mu，不用事件版函数，float32 同缓存精度）与面板一致', md <= 1e-6 and nke == 0 and not note,
        f'最大差 {md:.2e}，K_E 不一致 {nke} 个；另用 float64 重算的最大差 {md64:.2e}（单精度舍入误差量级） {note}')
    # 3 研报向量与事件版一致：用本研究的研报向量重算事件版全部事件的 ED_EMB（口径 ALL），与事件版 panel 比较
    from src.config import study_dir
    evp = pd.read_parquet(study_dir(PL.UP_EVENT, sample, version) / 'panel.parquet')
    xr, _ = E.load_reports(sample, version)
    em, _ = EV.event_measures(xr, evp[['event_id', 'stock_code', 'c', 'prev_lo']], sets, R['pos'], R['vec'], light=True)
    j = evp[['event_id', 'KE', 'ED_EMB']].merge(em[['event_id', 'KE', 'ED_EMB']], on='event_id', suffixes=('', '_mine'), validate='1:1')
    a, b = j.ED_EMB.to_numpy(float), j.ED_EMB_mine.to_numpy(float)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    chk('用本研究的 EMB 研报向量重算事件版全部事件的 ED_EMB，与事件版 panel 逐格相同（研报向量、mu 相同）',
        same.all() and (j.KE == j.KE_mine).all(),
        f'{len(j)} 个事件、{int(np.isfinite(a).sum())} 个有 ED_EMB；不完全相同 {int((~same).sum())} 个，最大差 {np.nanmax(np.abs(a - b)):.2e}')
    # 4 回归系数、t 值 numpy 重算
    bad = []
    for y in PL.YS:
        for no in (1, 3):
            fe, has_c = PL.SPECS[no]
            b0, se0, t0, n0 = own_reg(P, y, 'ED_EMB_K3', PL.CTRL_S if has_c else [], fe)
            r = reg[(reg.group == 'main') & (reg.y == y) & (reg.spec == no)].iloc[0]
            if not (abs(b0 - r.coef) < 1e-8 * max(1, abs(r.coef)) and abs(t0 - r.t) < 1e-6 and n0 == r.n):
                bad.append(f'{y} 设定{no}: {b0:.8f}/{t0:.6f}/{n0} vs {r.coef:.8f}/{r.t:.6f}/{r.n}')
    chk('主回归（S、K3）六个被解释变量设定 ① 和 ③ 的系数、t 值、N 用 numpy 独立重算一致（12 个回归）', not bad, '；'.join(bad) or '最大差 < 1e−8（系数）、< 1e−6（t）')
    # 5 合并与子集
    k3 = P[P.ED_EMB_K3.notna()]
    chk('有 ED（口径 S、K3）的公司月都在上游面板内（1:1 合并、无落在面板外的）', (k3.KE >= 3).all() and len(k3) == int((P.KE >= 3).sum()),
        f'{len(k3)} 个公司月')
    s_keys = set(map(tuple, used['S'][['stock_code', 'month', 'report_id']].to_numpy()))
    n_keys = list(map(tuple, used['NEW'][['stock_code', 'month', 'report_id']].to_numpy()))
    in_month = (used['NEW'].date.str[:6] == used['NEW'].month.str.replace('-', '')).all()
    chk('口径 NEW 的入选研报是口径 S 的子集，且研报日期都在当月', all(k in s_keys for k in n_keys) and in_month,
        f'NEW {len(n_keys)} 行、S {len(s_keys)} 行')
    chk('口径 S 的入选研报都在 (月末 − 105 天, 月末] 内', ((used['S'].age >= 0) & (used['S'].age < 105)).all(),
        f'age 范围 {used["S"].age.min()}–{used["S"].age.max()}')
    # 6 分组组合
    cnt = port['counts']
    chk('分组组合：每月各组公司数之和 = 样本数、各组非空、相差不超过 1', cnt.sum_ok.all() and cnt.all_nonempty.all() and (cnt.max_minus_min <= 1).all(),
        f'{len(cnt)} 个（组数 × 样本 × 月）')
    d = port['d']
    t = d[d.traded].sort_values(['code', 'date'])
    m0, m1 = CHECK_MONTH, str(pd.Period(CHECK_MONTH, 'M') + 1)
    e0, e1 = pd.Period(m0, 'M').end_time.strftime('%Y%m%d'), pd.Period(m1, 'M').end_time.strftime('%Y%m%d')
    c0 = t[t.date <= e0].groupby('code').close.last()
    c1 = t[t.date <= e1].groupby('code').close.last()
    g = P.loc[(P.month == m0) & P.ED_EMB_K3.notna(), ['code', 'ED_EMB_K3']].copy()
    g['ret'] = (c1.reindex(g.code).to_numpy() / c0.reindex(g.code).to_numpy()) - 1
    g = g.assign(v=g.ED_EMB_K3.round(12)).sort_values(['v', 'code']).reset_index(drop=True)
    diffs = []
    for k in (3, 5):
        g['grp'] = np.arange(len(g)) * k // len(g) + 1
        mine = g.groupby('grp').ret.mean()
        pm = port['monthly']
        o = pm[(pm.n_groups == k) & (pm['sample'] == '全部 12 个月末') & (pm.month == m0) & (pm.weighting == 'EW') & (pm.group != 'H-L')]
        o = o.set_index(o.group.str[1:].astype(int)).ret
        diffs.append(float((mine - o.reindex(mine.index)).abs().max()))
    chk(f'分组组合：独立手算 {m0} 月末三组、五组的下月等权收益（从日行情收盘价）与输出一致', max(diffs) < 1e-12, f'最大差 {max(diffs):.2e}，样本 {len(g)} 家')
    mr = study_dir('category_divergence_monthly_returns', sample, version) / 'market_monthly.csv'
    if mr.exists():
        u = pd.read_csv(mr, dtype={'month': str})
        jj = u[['month', 'rm']].merge(port['mkt'][['month', 'rm']], on='month', suffixes=('', '_mine'))
        dd = float((jj.rm - jj.rm_mine).abs().max())
        chk('市场月收益与 category_divergence_monthly_returns 的 market_monthly.csv 一致', len(jj) == 12 and dd < 1e-12, f'{len(jj)} 个月，最大差 {dd:.2e}')
    return pd.DataFrame(rows)
