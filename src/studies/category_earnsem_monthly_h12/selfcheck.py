"""category_earnsem_monthly_h12 的独立自检（pipeline.run 最后调用，结果写 selfcheck.csv；也可单独运行）。

不 import 本研究的 pipeline，也不调用 category_divergence_monthly / afd.py、monthly_returns、cos_abvol、earnsem 各研究里算这些量的函数；
只读输出文件（panel.parquet、afd_h12.parquet、reg.csv）和原始成品（financial_data、EST_COMP_TN 原始预测文件、日行情、edges / nodes 表、
category_divergence_monthly 的 reports.parquet、category_earnsem_event 的向量缓存），用 numpy / pandas 重算：
  一  各公司各月末的 Y1、Y2；
  二  AFD_H1 / H2 的下月版、流量版、至少 3 家版、当月版和原口径（326 × 12 全部格）与缩尾；
  三  RET_NEXT、RET_CUR、市场月收益、EXRET_RF、EXRET_MKT；
  四  326 × 12 全部公司月的入选研报（当月发布、每家券商最新一份）、K、SIM、DIV、SOFT、LN_K、LN_NF、AGE、CD（五类数量向量余弦）、LN_MKCAP；
      入选研报发布日都在月 t 内；DIV = −SIM；与上游 category_earnsem_monthly 的 ED_EMB_NEW − 1 比对；
  五  EXRET_RF、EXRET_MKT 与 RET_NEXT 在含月份 FE 的回归里系数相同；补算的市场变量与 cos_outcomes 面板一致（衔接，非独立重算）；
  六  主回归 DIV_K3 和门槛 DIV_K2 × 8 个被解释变量 × ②③④ 的系数、t 值、观测数用 numpy 独立重算。

    python -m src.studies.category_earnsem_monthly_h12.selfcheck
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import DAILY, EST_DIR, FINANCIAL

EARN = '盈利与业绩'
MONTHS = [f'2024-{i:02d}' for i in range(1, 13)]
RF_M = 1.015 ** (1 / 12) - 1
YS = ['AFD_H1_NEXT_W', 'AFD_H2_NEXT_W', 'RET_NEXT', 'AR_CAPM_NEXT', 'AR_FF3_NEXT', 'LN_VOL_NEXT', 'LN_IVOL_NEXT', 'AB_NEXT']
FES = {2: ['month'], 3: ['month', 'sw'], 4: ['stock_code', 'month']}


def add_m(m, k):
    t = int(m[:4]) * 12 + int(m[5:7]) - 1 + k
    return f'{t // 12:04d}-{t % 12 + 1:02d}'


def mend(m):
    y, mo = int(m[:4]), int(m[5:7])
    return pd.Timestamp(y, mo, 1) + pd.offsets.MonthEnd(0)


def same(a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= tol * np.maximum(1.0, np.abs(b)))
    return ok, (float(np.nanmax(np.abs(a - b))) if np.isfinite(a - b).any() else 0.0)


# ---------------------------------------------------------------- 一 Y1
def my_y1(codes, months):
    t = pq.read_table(FINANCIAL, columns=['report_date', 'code', 'date']).to_pandas()
    t = t[t.code.isin(set(codes)) & t.report_date.isin(['20231231', '20241231'])]
    d23 = dict(zip(t.code[t.report_date == '20231231'], pd.to_datetime(t.date[t.report_date == '20231231'], format='%Y%m%d')))
    d24 = dict(zip(t.code[t.report_date == '20241231'], pd.to_datetime(t.date[t.report_date == '20241231'], format='%Y%m%d')))
    out = {}
    for m in months:
        e = mend(m)
        for c in codes:
            a = c in d23 and d23[c] <= e
            b = a and c in d24 and d24[c] <= e
            out[(c, m)] = 2023 + int(a) + int(b)
    return out


# ---------------------------------------------------------------- 二 AFD
def read_est(codes):
    months = [add_m('2023-10', i) for i in range(16)]  # 2023-10 至 2025-01（最早窗口起点 2024-01-31 − 105 天 = 2023-10-18）
    parts = []
    for ym in months:
        f = EST_DIR / ym[:4] / f'{ym}.parquet'
        parts.append(pq.read_table(f, columns=['SEQ', 'CREAT_TM', 'IS_VLD', 'SEC_CD', 'ORG_CL', 'RPT_DT', 'RPT_YR_T', 'EPS_T1', 'EPS_T2', 'EPS_T3'],
                                   filters=[('SEC_CD', 'in', list(codes)), ('IS_VLD', '==', 1)]).to_pandas())
    e = pd.concat(parts, ignore_index=True)
    rows = []
    for k in (1, 2, 3):
        x = e[e[f'EPS_T{k}'].notna()]
        ct = x.CREAT_TM.to_numpy('datetime64[ns]')
        cti = np.where(np.isnat(ct), np.iinfo(np.int64).max, ct.view('int64'))  # 缺失排在最后（同 pandas 排序的缺失值位置）
        rows.append(pd.DataFrame(dict(code=x.SEC_CD.to_numpy(), org=x.ORG_CL.to_numpy(), dt=x.RPT_DT.to_numpy('datetime64[ns]'), ct=cti,
                                      seq=x.SEQ.to_numpy(float), ty=(x.RPT_YR_T + k).to_numpy(), F=x[f'EPS_T{k}'].to_numpy(float))))
    lg = pd.concat(rows, ignore_index=True)
    info = dict(n_rows=len(e), n_creat_missing=int(e.CREAT_TM.isna().sum()), n_seq_missing=int(e.SEQ.isna().sum()))
    by = {}
    for c, g in lg.groupby('code', sort=False):
        by[c] = {k: g[k].to_numpy() for k in ('org', 'dt', 'ct', 'seq', 'ty', 'F')}
    return by, info


def one_afd(g, lo, hi, incl_lo, ty, minb):
    """g：一家公司的预测数组；发布日在 [lo, hi]（incl_lo）或 (lo, hi]、目标年度 = ty；每家券商按 (发布日, 创建时间, SEQ) 最大的一条（并列取
    文件中靠后的）。返回 (N, MEAN, SDF, AFD)。"""
    if g is None:
        return 0, np.nan, np.nan, np.nan
    dt = g['dt']
    m = (dt <= hi) & ((dt >= lo) if incl_lo else (dt > lo)) & (g['ty'] == ty)
    idx = np.flatnonzero(m)
    if not len(idx):
        return 0, np.nan, np.nan, np.nan
    o = idx[np.lexsort((g['seq'][idx], g['ct'][idx], dt[idx]))]
    best = {}
    for i in o:
        best[g['org'][i]] = g['F'][i]
    f = np.array(list(best.values()), float)
    n = len(f)
    mean = f.mean()
    sd = f.std(ddof=1) if n >= 2 else np.nan
    afd = 100 * sd / abs(mean) if n >= minb and abs(mean) >= 0.10 else np.nan
    return n, mean, sd, afd


def my_afd(codes, y1, by):
    rows = []
    for c in codes:
        g = by.get(c)
        for t in MONTHS:
            mn = add_m(t, 1)
            e1, e0 = np.datetime64(mend(mn)), np.datetime64(mend(t))
            d105 = np.timedelta64(105, 'D')
            s1 = np.datetime64(pd.Timestamp(int(mn[:4]), int(mn[5:7]), 1))
            rec = dict(code=c, month=t)
            for k in (1, 2):
                ty = y1[(c, mn)] + k - 1
                for name, (lo, hi, incl, minb) in {'NEXT': (e1 - d105, e1, False, 2), 'NEXT_FLOW': (s1, e1, True, 2),
                                                   'NEXT_B3': (e1 - d105, e1, False, 3), 'CUR': (e0 - d105, e0, False, 2)}.items():
                    n, mean, sd, afd = one_afd(g, lo, hi, incl, ty, minb)
                    rec.update({f'N_H{k}_{name}': n, f'MEAN_H{k}_{name}': mean, f'SDF_H{k}_{name}': sd, f'AFD_H{k}_{name}': afd})
            rec['AFD_NEXT_CAL'] = one_afd(g, e1 - np.timedelta64(105, 'D'), e1, False, int(mn[:4]), 2)[3]
            rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 三 收益
def my_returns(codes):
    d = pq.read_table(DAILY, columns=['date', 'code', 'close', 'is_suspended', 'mkcap'],
                      filters=[('date', '>=', '20230101'), ('date', '<=', '20250131')]).to_pandas()
    d = d[d.code.str[0].isin(['0', '3', '6'])]
    tr = d[(~d.is_suspended) & (d.close > 0) & d.mkcap.notna() & (d.mkcap > 0)].sort_values(['code', 'date'])
    dates = np.array(sorted(d.date.unique()))
    ms = [add_m('2023-12', i) for i in range(14)]  # 2023-12 至 2025-01
    last, present = {}, {}
    for m in ms:
        e = mend(m).strftime('%Y%m%d')
        ltd = dates[dates <= e][-1]  # dates 已升序
        present[m] = set(d.code[d.date == ltd])
        last[m] = tr[tr.date <= e].groupby('code').tail(1).set_index('code')[['date', 'close', 'mkcap']]
    rets, rm = {}, {}
    for f in ms[:-1]:
        h = add_m(f, 1)
        uni = sorted(present[f] & set(last[f].index))
        c0 = last[f].close.reindex(uni).to_numpy(float)
        c1 = last[h].close.reindex(uni).to_numpy(float)
        r = c1 / c0 - 1
        w = last[f].mkcap.reindex(uni).to_numpy(float)
        rm[f] = float((r * w).sum() / w.sum())
        rets[f] = pd.Series(r, index=uni)
    mk = {m: last[m].mkcap for m in MONTHS}
    return rets, rm, mk




# ---------------------------------------------------------------- 四 入选研报与分歧度
def unit(M):
    return M / np.linalg.norm(M, axis=1, keepdims=True)


MC = ['m_REV', 'm_COST', 'm_EXP', 'm_EARN', 'm_VAL']


def my_measures(P, sample, version):
    """自己选研报（发布日在月 t、每家公司每家券商按 date、CREAT_TM、SEQ、report_id 取最后一份，缺失排最前），自己算 mu、研报向量、SIM、
    软匹配相似度、K、NF、AGE、CD。返回 (每个有入选研报的公司月一行, 盈利类因素不在缓存文本里的个数)。"""
    from src.config import study_dir
    from src.graph.load import read_table
    cache = study_dir('category_earnsem_event', sample, version)
    texts = pd.read_parquet(cache / 'factor_texts.parquet').text.tolist()
    Vf = unit(np.load(cache / 'factor_vectors.npy').astype(np.float32))
    nodes = read_table('nodes', sample, columns=['node', 'is_seed', 'category'], version=version)
    seeds = nodes[nodes.is_seed.astype(bool) & (nodes.category == EARN)][['report_id', 'node']].drop_duplicates()
    edges = read_table('edges', sample, columns=['cause', 'effect', 'layer'], version=version)
    e = edges[edges.layer == 0].merge(seeds.rename(columns={'node': 'effect'}), on=['report_id', 'effect'])
    e = e[['report_id', 'cause']].drop_duplicates()
    ti = {t: i for i, t in enumerate(texts)}
    e['i'] = e.cause.map(ti)
    n_missing_text = int(e.i.isna().sum())
    e = e.dropna(subset=['i'])
    mu = Vf[e.i.to_numpy(int)].mean(axis=0)
    Cc = unit(Vf - mu)
    rv = {r: g.to_numpy(int) for r, g in e.groupby('report_id').i}
    rvec = {r: Cc[ix].mean(axis=0) for r, ix in rv.items()}
    xr = pd.read_parquet(study_dir('category_divergence_monthly', sample, version) / 'reports.parquet',
                         columns=['report_id', 'stock_code', 'date', 'broker', 'CREAT_TM', 'SEQ'] + MC)
    xr = xr.sort_values(['stock_code', 'broker', 'date', 'CREAT_TM', 'SEQ', 'report_id'], kind='mergesort', na_position='first')
    xr['ym'] = xr.date.str[:4] + '-' + xr.date.str[4:6]
    sel = xr.groupby(['stock_code', 'ym', 'broker'], sort=False).tail(1)
    rows = []
    for (sc, m), g in sel.groupby(['stock_code', 'ym'], sort=False):
        e1 = mend(m)
        rec = dict(stock_code=sc, month=m, n_sel=len(g))
        M = g[MC].to_numpy(float)
        M = M[M.sum(axis=1) > 0]
        rec['n_cd'] = len(M)
        if len(M) >= 3:
            U = M / np.linalg.norm(M, axis=1, keepdims=True)
            S = U @ U.T
            rec['CD'] = 1 - S[np.triu_indices(len(M), 1)].mean()
        ge = g[g.report_id.isin(rv.keys())]
        k = len(ge)
        rec['K'] = k
        if k:
            dts = pd.to_datetime(ge.date, format='%Y%m%d')
            rec['AGE'] = float((e1 - dts).dt.days.mean())
            rec['NF'] = float(np.mean([len(rv[r]) for r in ge.report_id]))
            rec['dmin'], rec['dmax'] = ge.date.min(), ge.date.max()
        if k >= 2:
            ids = ge.report_id.tolist()
            U = unit(np.vstack([rvec[r] for r in ids]))
            S = U @ U.T
            iu = np.triu_indices(k, 1)
            rec['SIM'] = float(S[iu].mean())
            soft = []
            for a, b in zip(*iu):
                X = Cc[rv[ids[a]]] @ Cc[rv[ids[b]]].T
                soft.append(0.5 * (X.max(axis=1).mean() + X.max(axis=0).mean()))
            rec['SIM_SOFT'] = float(np.mean(soft))
        rows.append(rec)
    return pd.DataFrame(rows), n_missing_text


# ---------------------------------------------------------------- 六 回归
def own_reg(P, y, x, ctrl, fe):
    d = P[list(dict.fromkeys([y, x] + ctrl + fe + ['stock_code']))].dropna()
    while True:
        bad = np.zeros(len(d), dtype=bool)
        for c in fe:
            bad |= d.groupby(c)[c].transform('size').to_numpy() == 1
        if not bad.any():
            break
        d = d[~bad]
    z = (d[x] - d[x].mean()) / d[x].std(ddof=1)
    A = np.column_stack([d[y].to_numpy(float), z.to_numpy(float)] + [d[c].to_numpy(float) for c in ctrl])
    codes = [pd.factorize(d[c])[0] for c in fe]
    for _ in range(10000):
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
    return b[0], b[0] / np.sqrt(Vm[0, 0]), n, G


# ---------------------------------------------------------------- 汇总
def run_checks(out, sample='hs300_full', version='v3'):
    from src.config import study_dir
    rows = []

    def chk(item, ok, detail=''):
        rows.append(dict(item=item, ok=bool(ok), detail=str(detail)))
        print(f'  自检 {"通过" if ok else "不通过"}：{item}（{detail}）')

    P = pd.read_parquet(out / 'panel.parquet')
    A12 = pd.read_parquet(out / 'afd_h12.parquet')
    reg = pd.read_csv(out / 'reg.csv', encoding='utf-8-sig')
    codes = sorted(A12.code.unique())
    chk('afd_h12 与 panel 都是 326 家公司 × 12 个月、无重复', len(codes) == 326 and len(A12) == 3912 and len(P) == 3912
        and not P.duplicated(['code', 'month']).any() and set(P.code) == set(codes), f'{len(codes)} 家、afd_h12 {len(A12)} 行、panel {len(P)} 行')

    # 一 Y1、Y2
    ends = [add_m('2024-01', i) for i in range(13)]
    y1 = my_y1(codes, ends)
    a = np.array([y1[(c, m)] for c, m in zip(A12.code, A12.month_t1)])
    b = np.array([y1[(c, m)] for c, m in zip(A12.code, A12.month)])
    chk("一 Y1(f, e') 从财务表重算与 afd_h12.Y1 一致（326 × 12）", (a == A12.Y1.to_numpy()).all(), f'不一致 {int((a != A12.Y1.to_numpy()).sum())} 格')
    chk('一 Y2 = Y1 + 1', (A12.Y2 == A12.Y1 + 1).all(), '')
    chk('一 Y1(f, e_t) 重算与 afd_h12.Y1_AT_T 一致', (b == A12.Y1_AT_T.to_numpy()).all(), f'不一致 {int((b != A12.Y1_AT_T.to_numpy()).sum())} 格')

    # 二 AFD
    by, info = read_est(codes)
    M = my_afd(codes, y1, by)
    j = A12.merge(M, on=['code', 'month'], suffixes=('', '_mine'), validate='1:1')
    bad, md, ncells = [], 0.0, 0
    for k in (1, 2):
        for name in ('NEXT', 'NEXT_FLOW', 'NEXT_B3', 'CUR'):
            for s in ('N', 'MEAN', 'SDF', 'AFD'):
                c = f'{s}_H{k}_{name}'
                ok, d = same(j[f'{c}_mine'], j[c].astype(float))
                ncells += len(ok)
                md = max(md, d)
                if not ok.all():
                    bad.append(f'{c}: {int((~ok).sum())}')
    chk('二 从原始预测文件独立重算 AFD_H1 / H2 的下月、流量、至少 3 家、当月版（326 × 12 全部格，券商数、均值、标准差、AFD）与输出一致',
        not bad, f'比较 {ncells} 格，最大差 {md:.2e}；不一致：{"；".join(bad) or "无"}；有效预测行 {info["n_rows"]}，CREAT_TM 缺失 {info["n_creat_missing"]}、SEQ 缺失 {info["n_seq_missing"]}')
    ok, d = same(j.AFD_NEXT_CAL_mine, j.AFD_NEXT_CAL)
    chk('二 原口径 AFD_NEXT_CAL（目标年度 = 月 t+1 所在日历年）独立重算一致', ok.all(), f'不一致 {int((~ok).sum())}，最大差 {d:.2e}')
    wd, wbad = [], False
    for k in (1, 2):
        for name in ('NEXT', 'NEXT_FLOW', 'NEXT_B3', 'CUR'):
            v = j[f'AFD_H{k}_{name}_mine'].to_numpy(float)
            vv = v[~np.isnan(v)]
            lo, hi = np.quantile(vv, 0.01), np.quantile(vv, 0.99)
            ok, d = same(np.clip(v, lo, hi), j[f'AFD_H{k}_{name}_W'])
            wd.append(f'H{k}_{name}: n={len(vv)} [{lo:.4f}, {hi:.4f}] 不一致 {int((~ok).sum())}')
            wbad |= not ok.all()
    chk('二 缩尾：用独立重算的 AFD 在 326 × 12 有定义格上取 1%、99% 分位（np.quantile 线性插值）截断，与输出 _W 列一致', not wbad, '；'.join(wd))
    ok, d = same(np.log1p(j.AFD_H1_NEXT_mine), j.LN_AFD_H1_NEXT)
    ok2, d2 = same(np.log1p(j.AFD_H2_NEXT_mine), j.LN_AFD_H2_NEXT)
    chk('二 LN_AFD_Hk_NEXT = ln(1 + 独立重算的 AFD_Hk_NEXT)', ok.all() and ok2.all(), f'最大差 {max(d, d2):.2e}')
    cols = [c for c in P.columns if c.startswith(('AFD_H', 'N_H', 'MEAN_H', 'SDF_H', 'LN_AFD_H'))] + ['Y1', 'Y2']
    pa = P[['code', 'month'] + cols].merge(A12[['code', 'month'] + cols], on=['code', 'month'], suffixes=('', '_a'))
    nb = sum(int((~same(pa[c], pa[f'{c}_a'], 0)[0]).sum()) for c in cols)
    chk('二 面板里的 AFD 各列、Y1、Y2 与 afd_h12 同一公司月逐格相同', nb == 0 and len(pa) == 3912, f'{len(cols)} 列，不同 {nb} 格')

    # 三 收益
    rets, rm, mk = my_returns(codes)
    rn = np.array([100 * rets[m].get(c, np.nan) for c, m in zip(P.code, P.month)])
    rc = np.array([100 * rets[add_m(m, -1)].get(c, np.nan) for c, m in zip(P.code, P.month)])
    ok, d = same(rn, P.RET_NEXT, 1e-10)
    chk('三 RET_NEXT 从日行情独立重算（月末最后一个未停牌日收盘价之比）一致（3912 行）', ok.all(), f'不一致 {int((~ok).sum())}，最大差 {d:.2e}，缺失 {int(np.isnan(rn).sum())}')
    ok, d = same(rc, P.RET_CUR, 1e-10)
    chk('三 RET_CUR 独立重算一致', ok.all(), f'不一致 {int((~ok).sum())}，最大差 {d:.2e}')
    rmn = P.month.map(lambda m: 100 * rm[m])
    ok, d = same(rmn, P.RM_NEXT, 1e-10)
    chk('三 市场月收益 RM_NEXT（全部沪深 A 股按月初市值加权）独立重算一致', ok.all(), f'最大差 {d:.2e}；各月 ' + '、'.join(f'{m}:{100 * rm[m]:.3f}' for m in MONTHS))
    ok1, d1 = same(rn - 100 * RF_M, P.EXRET_RF_NEXT, 1e-10)
    ok2, d2 = same(rn - rmn, P.EXRET_MKT_NEXT, 1e-10)
    chk('三 EXRET_RF_NEXT、EXRET_MKT_NEXT 独立重算一致', ok1.all() and ok2.all(), f'最大差 {max(d1, d2):.2e}')

    # 四 入选研报与分歧度
    E, nmt = my_measures(P, sample, version)
    jj = P.merge(E, on=['stock_code', 'month'], how='left', suffixes=('', '_mine'), validate='1:1')
    chk('四 自选研报的公司月都在 326 × 12 里', len(E) == int(jj.n_sel_mine.notna().sum()), f'{len(E)} 个有当月研报的公司月')
    for c in ('n_sel_mine', 'n_cd_mine', 'K_mine'):
        jj[c] = jj[c].fillna(0)
    det, allok = [], nmt == 0
    for c, tol in (('n_sel', 0), ('n_cd', 0), ('K', 0), ('AGE', 1e-12), ('NF', 1e-12)):
        ok, _ = same(jj[f'{c}_mine'], jj[c], tol)
        allok &= ok.all()
        det.append(f'{c} 不一致 {int((~ok).sum())}')
    for c, mine in (('LN_K', np.log(jj.K_mine.where(jj.K_mine > 0))), ('LN_NF', np.log(jj.NF_mine))):
        ok, _ = same(mine, jj[c], 1e-12)
        allok &= ok.all()
        det.append(f'{c} 不一致 {int((~ok).sum())}')
    chk('四 全部 3912 个公司月从研报表自选当月入选研报（每家券商最新一份）重算 n_sel、n_cd、K、AGE、NF、LN_K、LN_NF，与面板一致',
        allok, '；'.join(det) + f'；盈利类因素不在缓存文本里的 {nmt} 个')
    m2 = jj.K >= 2
    ok, d = same(jj.loc[m2, 'SIM_mine'], jj.loc[m2, 'SIM'], 1e-6)
    oks, ds = same(jj.loc[m2, 'SIM_SOFT_mine'], jj.loc[m2, 'SIM_SOFT'], 1e-6)
    chk('四 K ≥ 2 的公司月独立重算 SIM（向量缓存 + 边表 + 自算 mu，float32）和软匹配相似度 SIM_SOFT，与面板一致（差 ≤ 1e−6）；K < 2 时缺失',
        ok.all() and oks.all() and jj.loc[~m2, 'SIM'].isna().all() and jj.loc[~m2, 'SIM_SOFT'].isna().all(),
        f'{int(m2.sum())} 个；SIM 最大差 {d:.2e}、不一致 {int((~ok).sum())}；SIM_SOFT 最大差 {ds:.2e}、不一致 {int((~oks).sum())}')
    dok = (same(P.DIV, -P.SIM, 0)[0].all() and same(P.DIV_SOFT, -P.SIM_SOFT, 0)[0].all() and same(P.DIV_C100, -P.SIM_C100, 0)[0].all())
    for c, n in (('DIV_K2', 2), ('DIV_K3', 3), ('DIV_K5', 5)):
        dok &= same(P[c], P.DIV.where(P.K >= n), 0)[0].all()
    for c in ('DIV_SOFT_K3', 'DIV_C100_K3'):
        dok &= same(P[c], P[c.replace('_K3', '')].where(P.K >= 3), 0)[0].all()
    chk('四 DIV = −SIM（含 SOFT、C100）；DIV_K2 / K3 / K5、DIV_SOFT_K3、DIV_C100_K3 的门槛构造正确', dok,
        f'DIV_K2 {int(P.DIV_K2.notna().sum())}、DIV_K3 {int(P.DIV_K3.notna().sum())}、DIV_K5 {int(P.DIV_K5.notna().sum())} 个')
    up = pd.read_parquet(study_dir('category_earnsem_monthly', sample, version) / 'panel.parquet', columns=['stock_code', 'month', 'KE_NEW', 'ED_EMB_NEW'])
    ju = up.merge(jj[['stock_code', 'month', 'K', 'DIV', 'SIM_mine']], on=['stock_code', 'month'], how='left', validate='1:1')
    mm = ju.ED_EMB_NEW.notna()
    ok, d = same(ju.loc[mm, 'DIV'], ju.loc[mm, 'ED_EMB_NEW'] - 1, 1e-12)
    ok2, d2 = same(-ju.loc[mm, 'SIM_mine'], ju.loc[mm, 'ED_EMB_NEW'] - 1, 1e-6)
    chk('四 在上游 category_earnsem_monthly 面板 ED_EMB_NEW 有定义的公司月上，DIV = ED_EMB_NEW − 1（输出差 ≤ 1e−12；独立重算的 −SIM 差 ≤ 1e−6）；K = KE_NEW',
        ok.all() and ok2.all() and (ju.K == ju.KE_NEW).all() and ju.loc[~mm, 'DIV'].isna().all(),
        f'{int(mm.sum())} 个；输出最大差 {d:.2e}、独立重算最大差 {d2:.2e}；K ≠ KE_NEW {int((ju.K != ju.KE_NEW).sum())} 个（共 {len(ju)} 行）')
    k1 = P.K >= 1
    ym = P.month.str.replace('-', '')
    inm = (P.SEL_DATE_MIN.str[:6] == ym) & (P.SEL_DATE_MAX.str[:6] == ym)
    chk('四 入选研报发布日都在月 t 内（面板记录的最早 / 最晚发布日，及独立选出的研报）', inm[k1].all() and (jj.loc[k1, 'dmin'] == P.loc[k1, 'SEL_DATE_MIN']).all()
        and (jj.loc[k1, 'dmax'] == P.loc[k1, 'SEL_DATE_MAX']).all(), f'K ≥ 1 的 {int(k1.sum())} 个公司月；不在月内 {int((~inm[k1]).sum())} 个')
    ok, d = same(jj.CD_mine, jj.CD, 1e-12)
    k3 = P.K >= 3
    chk('四 CD（同一批当月研报中图非空的 ≥ 3 篇，五类数量向量两两余弦均值被 1 减）独立重算一致；K ≥ 3 的公司月 CD 都有定义', ok.all() and P.loc[k3, 'CD'].notna().all(),
        f'CD 有定义 {int(P.CD.notna().sum())} 个、不一致 {int((~ok).sum())}、最大差 {d:.2e}；K ≥ 3 中 CD 缺失 {int(P.loc[k3, "CD"].isna().sum())} 个')
    lm = np.array([np.log(mk[m].get(c, np.nan)) for c, m in zip(P.code, P.month)])
    ok, d = same(lm, P.LN_MKCAP, 1e-12)
    chk('四 LN_MKCAP = ln(月 t 月末当日或之前最后一个未停牌交易日的总市值)，全部 3912 个公司月', ok.all(), f'不一致 {int((~ok).sum())}，缺失 {int(P.LN_MKCAP.isna().sum())}，最大差 {d:.2e}')

    # 五 恒等与衔接
    det, iok = [], True
    for x in ('DIV_K3', 'DIV_K2'):
        base = reg[(reg.group.isin(['main', 'threshold'])) & (reg.x == x) & (reg.y == 'RET_NEXT')].set_index('spec')
        for y in ('EXRET_RF_NEXT', 'EXRET_MKT_NEXT'):
            r = reg[(reg.group == 'identity') & (reg.x == x) & (reg.y == y)].set_index('spec')
            for no in (2, 3, 4):
                ok = abs(r.coef[no] - base.coef[no]) < 1e-9 * max(1, abs(base.coef[no])) and abs(r.t[no] - base.t[no]) < 1e-7 and r.n[no] == base.n[no]
                iok &= bool(ok)
                det.append(f'{x} {y} 设定{no}: {r.coef[no] - base.coef[no]:.1e}')
    s1 = (P.EXRET_RF_NEXT - P.RET_NEXT).groupby(P.month).agg(lambda s: s.max() - s.min()).max()
    s2 = (P.EXRET_MKT_NEXT - P.RET_NEXT).groupby(P.month).agg(lambda s: s.max() - s.min()).max()
    chk('五 EXRET − RET 月内为常数；EXRET_RF_NEXT、EXRET_MKT_NEXT 对 DIV 的系数、t、N 与 RET_NEXT 相同（DIV_K3、DIV_K2 × ②③④）',
        iok and s1 < 1e-10 and s2 < 1e-10, f'月内极差 {s1:.1e}、{s2:.1e}；系数差 ' + '；'.join(det))
    mcols = ['AR_CAPM_NEXT', 'AR_FF3_NEXT', 'LN_VOL_NEXT', 'LN_IVOL_NEXT', 'AB_NEXT', 'AR_CAPM_CUR', 'AR_FF3_CUR', 'LN_VOL_CUR', 'LN_IVOL_CUR', 'AB_CUR']
    cp = pd.read_parquet(study_dir('category_divergence_cos_outcomes', sample, version) / 'panel.parquet', columns=['code', 'month'] + mcols)
    jc = P[['code', 'month', 'K'] + mcols].merge(cp, on=['code', 'month'], suffixes=('', '_up'))
    nbad = {c: int((~same(jc[c], jc[f'{c}_up'], 1e-10)[0]).sum()) for c in mcols}
    out3 = int(((P.K >= 3) & ~P.set_index(['code', 'month']).index.isin(cp.set_index(['code', 'month']).index)).sum())
    out2 = P[(P.K == 2) & ~P.set_index(['code', 'month']).index.isin(cp.set_index(['code', 'month']).index)]
    chk('五 补算的市场变量（AR_CAPM、AR_FF3、LN_VOL、LN_IVOL、AB 的 _NEXT / _CUR）在与 cos_outcomes 面板重合的公司月上逐格一致；K ≥ 3 都在该面板（衔接核对，非独立重算）',
        not any(nbad.values()) and out3 == 0,
        f'重合 {len(jc)} 个，不一致 {nbad}；K ≥ 3 不在面板 {out3} 个；K = 2 不在面板 {len(out2)} 个（其中 AR_CAPM_NEXT 缺失 {int(out2.AR_CAPM_NEXT.isna().sum())}、AB_NEXT 缺失 {int(out2.AB_NEXT.isna().sum())}）')

    # 六 回归重算
    ctrl = ['LN_MKCAP', 'LN_K', 'LN_NF', 'AGE']
    bad, n, mb, mt = [], 0, 0.0, 0.0
    for x in ('DIV_K3', 'DIV_K2'):
        for y in YS:
            for no, fe in FES.items():
                b0, t0, n0, g0 = own_reg(P, y, x, ctrl, fe)
                r = reg[(reg.group.isin(['main', 'threshold'])) & (reg.x == x) & (reg.y == y) & (reg.spec == no)].iloc[0]
                n += 1
                mb, mt = max(mb, abs(b0 - r.coef)), max(mt, abs(t0 - r.t))
                if not (abs(b0 - r.coef) < 1e-8 * max(1, abs(r.coef)) and abs(t0 - r.t) < 1e-6 and n0 == r.n and g0 == r.n_clusters):
                    bad.append(f'{x} {y} {no}: {b0:.8f}/{t0:.6f}/{n0}/{g0} vs {r.coef:.8f}/{r.t:.6f}/{r.n}/{r.n_clusters}')
    chk(f'六 主回归 DIV_K3 和门槛 DIV_K2 × 8 × ②③④ 共 {n} 个的系数、t 值、观测数、聚类数用 numpy 独立重算一致', not bad,
        '；'.join(bad) or f'系数最大差 {mb:.1e}，t 最大差 {mt:.1e}')
    return pd.DataFrame(rows)


if __name__ == '__main__':
    from src.config import study_dir
    o = study_dir('category_earnsem_monthly_h12', 'hs300_full', 'v3')
    c = run_checks(o)
    c.to_csv(o / 'selfcheck.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    print(f'{int(c.ok.sum())}/{len(c)} 通过')
