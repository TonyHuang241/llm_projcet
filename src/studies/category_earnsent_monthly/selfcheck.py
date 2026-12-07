"""category_earnsent_monthly 的独立自检（pipeline.run 最后调用，结果写 selfcheck.csv；也可单独运行）。

不 import 本研究的 pipeline / embed，也不调用 h12、category_divergence_monthly、afd.py、monthly_returns、earnsem 各研究里算这些量的函数；
只读输出文件（panel.parquet、report_texts.parquet、向量缓存、reg.csv）和原始成品（edges / nodes 表、reports.parquet、因素向量缓存、
financial_data、EST_COMP_TN 原始预测文件、日行情），用 numpy / pandas / transformers 重算：
  一  每篇研报的拼接原句、句数、字数、词元数、是否截断；
  二  抽 200 篇研报（和 100 个句子）逐条单独过模型（不分批、不填充），向量与缓存一致；
  三  326 × 12 全部公司月从研报表独立重选当月入选研报（每家券商最新一份）和 S105 入选研报，重算 K、AGE、LEN、NF 及对数；
  四  从向量缓存独立重算全部公司月的 ED_SENT / SENT_RAW / SENT_AVG / FAC 和 ED_SENT_S105；入选研报发布日都在月 t 内；
  五  AFD_H1 / H2（K ≥ 2 的全部公司月）从原始预测文件重算，缩尾用 afd_h12 全表分位；RET_NEXT 从日行情重算；LAG 列的构造；
  六  主回归 ED_SENT_K3 × 8 × ②③④ 的系数、t 值、观测数、聚类数用 numpy 独立重算；
  七  衔接（非独立）：ED_FAC 与现有面板 ED_EMB_NEW；市场变量与 cos_outcomes 面板重合格。

    python -m src.studies.category_earnsent_monthly.selfcheck
"""
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import DAILY, EST_DIR, FINANCIAL

EARN = '盈利与业绩'
MONTHS = [f'2024-{i:02d}' for i in range(1, 13)]
YS = ['AFD_H1_NEXT_W', 'AFD_H2_NEXT_W', 'RET_NEXT', 'AR_CAPM_NEXT', 'AR_FF3_NEXT', 'LN_VOL_NEXT', 'LN_IVOL_NEXT', 'AB_NEXT']
FES = {2: ['month'], 3: ['month', 'sw'], 4: ['stock_code', 'month']}
CTRL = ['LN_MKCAP', 'LN_NB', 'LN_LEN', 'AGE']
MODEL = 'BAAI/bge-base-zh-v1.5'


def add_m(m, k):
    t = int(m[:4]) * 12 + int(m[5:7]) - 1 + k
    return f'{t // 12:04d}-{t % 12 + 1:02d}'


def mend(m):
    return pd.Timestamp(int(m[:4]), int(m[5:7]), 1) + pd.offsets.MonthEnd(0)


def same(a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= tol * np.maximum(1.0, np.abs(b)))
    d = np.abs(a - b)
    return ok, (float(np.nanmax(d)) if np.isfinite(d).any() else 0.0)


def unit(M):
    return M / np.linalg.norm(M, axis=1, keepdims=True)


# ---------------------------------------------------------------- 一 文本
def my_texts(sample, version):
    from src.graph.load import read_table
    nd = read_table('nodes', sample, columns=['node', 'is_seed', 'category'], version=version)
    sd = nd[nd.is_seed.astype(bool) & (nd.category == EARN)][['report_id', 'node']].drop_duplicates()
    ed = read_table('edges', sample, columns=['layer', 'effect', 'sent_id', 'sentence', 'factor_sent_id', 'factor_sentence'], version=version)
    ed = ed[ed.layer == 0]
    keep = set(zip(sd.report_id, sd.node))
    ed = ed[[(r, x) in keep for r, x in zip(ed.report_id, ed.effect)]]
    d = {}
    for r, a, sa, b, sb in zip(ed.report_id, ed.sent_id, ed.sentence, ed.factor_sent_id, ed.factor_sentence):
        d.setdefault(r, {})[int(a)] = sa
        d[r][int(b)] = sb
    out = {}
    for r, m in d.items():
        ks = sorted(m)
        txt = ''
        for i, k in enumerate(ks):
            txt += m[k]
            if i < len(ks) - 1 and m[k][-1:] != '。':
                txt += '。'
        out[r] = (txt, len(ks))
    return out


# ---------------------------------------------------------------- 二 向量
def my_embed(texts):
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModel.from_pretrained(MODEL).eval()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    try:
        mdl.to(dev)
    except Exception:
        dev = 'cpu'
        mdl.to(dev)
    out = []
    with torch.no_grad():
        for x in texts:
            b = tok([x], truncation=True, max_length=512, return_tensors='pt').to(dev)
            h = mdl(**b).last_hidden_state[0, 0].float().cpu().numpy()
            out.append(h / np.linalg.norm(h))
    return np.vstack(out), dev, tok


# ---------------------------------------------------------------- 三 / 四 入选研报与分歧度
def my_select(sample, version, window):
    """window = None：发布日在月 t 当月；否则发布日在 (月末 − window 天, 月末]。每家公司每家券商按 date、CREAT_TM、SEQ、report_id 取最后一份。"""
    from src.config import study_dir
    xr = pd.read_parquet(study_dir('category_divergence_monthly', sample, version) / 'reports.parquet',
                         columns=['report_id', 'stock_code', 'date', 'broker', 'CREAT_TM', 'SEQ', 'm_EARN'])
    xr = xr.sort_values(['stock_code', 'broker', 'date', 'CREAT_TM', 'SEQ', 'report_id'], kind='mergesort', na_position='first')
    dts = pd.to_datetime(xr.date, format='%Y%m%d')
    parts = []
    for m in MONTHS:
        e = mend(m)
        ok = (dts.dt.strftime('%Y-%m') == m) if window is None else ((dts <= e) & (dts > e - pd.Timedelta(days=window)))
        g = xr[ok.to_numpy()].groupby(['stock_code', 'broker'], sort=False).tail(1)
        parts.append(g.assign(month=m, age=(e - pd.to_datetime(g.date, format='%Y%m%d')).dt.days))
    return pd.concat(parts, ignore_index=True)


def my_fm(sel, texts, vecs):
    rows = []
    sel = sel.assign(_t=np.array([r in texts for r in sel.report_id]))
    for (sc, m), g in sel.groupby(['stock_code', 'month']):
        ge = g[g._t.to_numpy()]
        k = len(ge)
        rec = dict(stock_code=sc, month=m, n_sel=len(g), K=k)
        if k:
            rec.update(AGE=ge.age.mean(), LEN=np.mean([len(texts[r][0]) for r in ge.report_id]), NF=ge.m_EARN.mean(),
                       dmin=ge.date.min(), dmax=ge.date.max(), in_month=bool((ge.date.str[:6] == m.replace('-', '')).all()))
        if k >= 2:
            for name, (W, pos) in vecs.items():
                U = W[[pos[r] for r in ge.report_id]]
                S = U @ U.T
                rec[f'ED_{name}'] = 1 - S[np.triu_indices(k, 1)].mean()
        rows.append(rec)
    return pd.DataFrame(rows)


def my_vectors(out, texts, sample, version):
    """自己从缓存算四种研报向量：返回 {名: (矩阵, {report_id: 行})}。"""
    from src.config import study_dir
    from src.graph.load import read_table
    rt = pd.read_parquet(out / 'report_texts.parquet', columns=['report_id', 'text'])
    A = np.load(out / 'concat_vectors.npy').astype(np.float64)
    ct = pd.read_parquet(out / 'concat_texts.parquet').text.tolist()
    pos = {r: i for i, r in enumerate(rt.report_id)}
    res = {'SENT_RAW': (A, pos), 'SENT': (unit(A - A.mean(axis=0)), pos)}
    st = pd.read_parquet(out / 'sentence_texts.parquet').text.tolist()
    Sv = np.load(out / 'sentence_vectors.npy').astype(np.float64)
    si = {x: i for i, x in enumerate(st)}
    # 逐句：用自己从边表重建的 {report: {sid: 句子}}
    rtb = read_table
    nd = rtb('nodes', sample, columns=['node', 'is_seed', 'category'], version=version)
    sd = set(zip(*nd[nd.is_seed.astype(bool) & (nd.category == EARN)][['report_id', 'node']].to_numpy().T))
    ed = rtb('edges', sample, columns=['layer', 'effect', 'sent_id', 'sentence', 'factor_sent_id', 'factor_sentence'], version=version)
    ed = ed[(ed.layer == 0).to_numpy() & np.array([(r, x) in sd for r, x in zip(ed.report_id, ed.effect)])]
    dd = {}
    for r, a, sa, b, sb in zip(ed.report_id, ed.sent_id, ed.sentence, ed.factor_sent_id, ed.factor_sentence):
        dd.setdefault(r, {})[a] = sa
        dd[r][b] = sb
    M = np.vstack([np.mean([Sv[si[x]] for x in dd[r].values()], axis=0) for r in rt.report_id])
    res['SENT_AVG'] = (unit(M - M.mean(axis=0)), pos)
    # FAC：事件版因素向量缓存 + 自算 mu
    cache = study_dir('category_earnsem_event', sample, version)
    ftx = pd.read_parquet(cache / 'factor_texts.parquet').text.tolist()
    Vf = unit(np.load(cache / 'factor_vectors.npy').astype(np.float32))
    ed2 = read_table('edges', sample, columns=['cause', 'effect', 'layer'], version=version)
    ed2 = ed2[(ed2.layer == 0).to_numpy() & np.array([(r, x) in sd for r, x in zip(ed2.report_id, ed2.effect)])][['report_id', 'cause']].drop_duplicates()
    ti = {t: i for i, t in enumerate(ftx)}
    ed2['i'] = ed2.cause.map(ti)
    n_missing = int(ed2.i.isna().sum())
    mu = Vf[ed2.i.dropna().to_numpy(int)].mean(axis=0)
    Cc = unit(Vf - mu)
    fv = {r: Cc[g.to_numpy(int)].mean(axis=0) for r, g in ed2.dropna().groupby('report_id').i}
    fids = sorted(fv)
    res['FAC'] = (unit(np.vstack([fv[r] for r in fids]).astype(np.float64)), {r: i for i, r in enumerate(fids)})
    return res, ct == rt.text.tolist(), n_missing, set(fids) == set(rt.report_id)


# ---------------------------------------------------------------- 五 AFD 与收益
def my_y1(codes, months):
    t = pq.read_table(FINANCIAL, columns=['report_date', 'code', 'date']).to_pandas()
    t = t[t.code.isin(set(codes))]
    dis = {(c, int(r[:4])): pd.to_datetime(d, format='%Y%m%d') for c, r, d in zip(t.code, t.report_date, t.date) if r in ('20231231', '20241231')}
    out = {}
    for m in months:
        e = mend(m)
        for c in codes:
            y = 2023
            while (c, y) in dis and dis[(c, y)] <= e:
                y += 1
            out[(c, m)] = y
    return out


def my_est(codes):
    ms = [add_m('2023-10', i) for i in range(16)]
    parts = []
    for ym in ms:
        parts.append(pq.read_table(EST_DIR / ym[:4] / f'{ym}.parquet',
                                   columns=['SEQ', 'CREAT_TM', 'IS_VLD', 'SEC_CD', 'ORG_CL', 'RPT_DT', 'RPT_YR_T', 'EPS_T1', 'EPS_T2', 'EPS_T3'],
                                   filters=[('SEC_CD', 'in', list(codes)), ('IS_VLD', '==', 1)]).to_pandas())
    e = pd.concat(parts, ignore_index=True)
    rows = []
    for k in (1, 2, 3):
        x = e[e[f'EPS_T{k}'].notna()]
        rows.append(pd.DataFrame(dict(code=x.SEC_CD.to_numpy(), org=x.ORG_CL.to_numpy(), dt=pd.to_datetime(x.RPT_DT).to_numpy(),
                                      ct=pd.to_datetime(x.CREAT_TM).to_numpy(), seq=x.SEQ.to_numpy(float), ty=(x.RPT_YR_T + k).to_numpy(),
                                      F=x[f'EPS_T{k}'].to_numpy(float), row=np.arange(len(x)) + k * 10 ** 8)))
    return {c: g for c, g in pd.concat(rows, ignore_index=True).groupby('code')}


def afd_one(g, end, ty):
    """月末 end 往前 105 天 (end − 105, end]、目标年度 ty；每家券商最新一条（发布日、创建时间、SEQ，缺失排最后的同序；并列取靠后）。"""
    if g is None:
        return np.nan
    x = g[(g.dt <= end) & (g.dt > end - pd.Timedelta(days=105)) & (g.ty == ty)]
    if x.empty:
        return np.nan
    x = x.sort_values(['dt', 'ct', 'seq'], kind='mergesort', na_position='last')
    f = x.groupby('org', sort=False).F.last().to_numpy()
    if len(f) < 2 or abs(f.mean()) < 0.10:
        return np.nan
    return 100 * f.std(ddof=1) / abs(f.mean())


def my_ret(codes):
    d = pq.read_table(DAILY, columns=['date', 'code', 'close', 'is_suspended', 'mkcap'],
                      filters=[('date', '>=', '20231201'), ('date', '<=', '20250131')]).to_pandas()
    d = d[d.code.isin(set(codes))]
    tr = d[(~d.is_suspended) & (d.close > 0) & d.mkcap.notna() & (d.mkcap > 0)].sort_values(['code', 'date'])
    last = {}
    for m in [add_m('2024-01', i) for i in range(13)]:
        last[m] = tr[tr.date <= mend(m).strftime('%Y%m%d')].groupby('code').close.last()
    return {m: (last[add_m(m, 1)] / last[m] - 1) * 100 for m in MONTHS}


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
    D = [pd.get_dummies(d[c], drop_first=True).to_numpy(float) for c in fe]
    X = np.column_stack([np.ones(len(d)), z.to_numpy(float)] + [d[c].to_numpy(float) for c in ctrl] + D)
    Y = d[y].to_numpy(float)
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ Y
    e = Y - X @ b
    n, k = len(d), np.linalg.matrix_rank(X)
    cl = pd.factorize(d.stock_code)[0]
    G = cl.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, cl, X * e[:, None])
    Vm = XtX_inv @ (S.T @ S) @ XtX_inv * G / (G - 1) * (n - 1) / (n - k)
    return b[1], b[1] / np.sqrt(Vm[1, 1]), n, G


# ---------------------------------------------------------------- 汇总
def run_checks(out, sample='hs300_full', version='v3'):
    from src.config import study_dir
    rows = []

    def chk(item, ok, detail=''):
        rows.append(dict(item=item, ok=bool(ok), detail=str(detail)))
        print(f'  自检 {"通过" if ok else "不通过"}：{item}（{detail}）')

    P = pd.read_parquet(out / 'panel.parquet')
    T = pd.read_parquet(out / 'report_texts.parquet')
    reg = pd.read_csv(out / 'reg.csv', encoding='utf-8-sig')
    codes = sorted(P.code.unique())
    chk('面板是 326 家公司 × 12 个月、无重复', len(codes) == 326 and len(P) == 3912 and not P.duplicated(['code', 'month']).any(), f'{len(P)} 行')

    # 一 文本
    tx = my_texts(sample, version)
    tm = T.set_index('report_id')
    okset = set(tx) == set(tm.index)
    nb_text = sum(tx[r][0] != tm.text.get(r) for r in tx)
    nb_ns = sum(tx[r][1] != tm.n_sent.get(r) for r in tx)
    nb_nc = sum(len(tx[r][0]) != tm.n_char.get(r) for r in tx)
    chk('一 从边表独立重建每篇研报的拼接原句，与 report_texts 逐篇比对（研报集合、文本、句数、字数）', okset and nb_text == 0 and nb_ns == 0 and nb_nc == 0,
        f'重建 {len(tx)} 篇、输出 {len(tm)} 篇；文本不同 {nb_text}、句数不同 {nb_ns}、字数不同 {nb_nc}')

    # 二 向量
    rng = np.random.default_rng(7)
    pick = rng.choice(len(T), 200, replace=False)
    A = np.load(out / 'concat_vectors.npy').astype(np.float64)
    ct = pd.read_parquet(out / 'concat_texts.parquet').text.tolist()
    # 抽样偏向长文本：一半随机、一半从被截断的研报里抽（若有）
    tr_idx = np.flatnonzero(T.truncated.to_numpy())
    if len(tr_idx):
        pick = np.unique(np.concatenate([pick[:150], rng.choice(tr_idx, min(50, len(tr_idx)), replace=False)]))
    texts = [tx[T.report_id.iloc[i]][0] for i in pick]
    Vm, dev, tok = my_embed(texts)
    cos = np.einsum('ij,ij->i', Vm, A[pick])
    mad = float(np.abs(Vm - A[pick]).max())
    chk('二 抽研报（150 篇随机 + 50 篇被截断的）逐条单独过模型（不分批），向量与缓存一致（余弦 ≥ 0.9999），缓存文本与 report_texts 文本顺序一致',
        cos.min() >= 0.9999 and ct == T.text.tolist(), f'{len(pick)} 篇；最小余弦 {cos.min():.7f}，最大分量差 {mad:.2e}；设备 {dev}')
    ntk = np.array([len(tok(x)['input_ids']) for x in T.text])
    chk('二 词元数（不截断，含 [CLS]、[SEP]）和是否截断（> 512）独立重算一致', (ntk == T.n_tok.to_numpy()).all() and ((ntk > 512) == T.truncated.to_numpy()).all(),
        f'被截断 {int((ntk > 512).sum())} 篇，占 {100 * (ntk > 512).mean():.2f}%')
    st = pd.read_parquet(out / 'sentence_texts.parquet').text.tolist()
    Sv = np.load(out / 'sentence_vectors.npy').astype(np.float64)
    sp = rng.choice(len(st), 100, replace=False)
    Vs, _, _ = my_embed([st[i] for i in sp])
    cs = np.einsum('ij,ij->i', Vs, Sv[sp])
    chk('二 抽 100 个句子逐条过模型，与逐句向量缓存一致（余弦 ≥ 0.9999）', cs.min() >= 0.9999, f'最小余弦 {cs.min():.7f}')

    # 三 / 四
    vecs, ct_ok, nmiss, fac_ok = my_vectors(out, tx, sample, version)
    sel = my_select(sample, version, None)
    E = my_fm(sel, tx, vecs)
    j = P.merge(E, on=['stock_code', 'month'], how='left', suffixes=('', '_mine'), validate='1:1')
    j['K_mine'] = j.K_mine.fillna(0)
    j['n_sel_mine'] = j.n_sel_mine.fillna(0)
    det, allok = [], True
    for c, tol in (('n_sel', 0), ('K', 0), ('AGE', 1e-12), ('LEN', 1e-12), ('NF', 1e-12)):
        ok, _ = same(j[f'{c}_mine'], j[c], tol)
        allok &= ok.all()
        det.append(f'{c} 不一致 {int((~ok).sum())}')
    for c, mine in (('LN_NB', np.log(j.K_mine.where(j.K_mine > 0))), ('LN_LEN', np.log(j.LEN_mine)), ('LN_NF', np.log(j.NF_mine))):
        ok, _ = same(mine, j[c], 1e-12)
        allok &= ok.all()
        det.append(f'{c} 不一致 {int((~ok).sum())}')
    chk('三 全部 3912 个公司月从研报表独立重选当月入选研报（每家券商最新一份），重算 n_sel、K、AGE、LEN、NF、LN_NB、LN_LEN、LN_NF 与面板一致',
        allok and len(E) == int((P.n_sel > 0).sum()), '；'.join(det) + f'；有当月研报的公司月 {len(E)}')
    det, eok = [], True
    for mm in ('SENT', 'SENT_RAW', 'SENT_AVG', 'FAC'):
        m2 = j.K >= 2
        ok, d = same(j.loc[m2, f'ED_{mm}_mine'], j.loc[m2, f'ED_{mm}'], 1e-6)
        eok &= ok.all() and j.loc[~m2, f'ED_{mm}'].isna().all()
        det.append(f'{mm} 最大差 {d:.1e}、不一致 {int((~ok).sum())}')
    thr = all(same(P[f'ED_{mm}_K3'], P[f'ED_{mm}'].where(P.K >= 3), 0)[0].all() for mm in ('SENT', 'SENT_RAW', 'SENT_AVG', 'FAC')) \
        and same(P.ED_SENT_K2, P.ED_SENT.where(P.K >= 2), 0)[0].all()
    chk('四 K ≥ 2 的全部公司月从向量缓存独立重算 ED_SENT、ED_SENT_RAW、ED_SENT_AVG（自算 mu）、ED_FAC（因素缓存 + 自算 mu），与面板一致（差 ≤ 1e−6）；门槛列构造正确',
        eok and thr and ct_ok and fac_ok and nmiss == 0, '；'.join(det) + f'；K ≥ 2 {int((P.K >= 2).sum())}、K ≥ 3 {int((P.K >= 3).sum())}；因素文本缺失 {nmiss}')
    k1 = j.K >= 1
    ym = j.month.str.replace('-', '')
    inm = (j.SEL_DATE_MIN.str[:6] == ym) & (j.SEL_DATE_MAX.str[:6] == ym)
    chk('四 入选研报发布日都在月 t 内（面板的最早 / 最晚发布日，及独立选出的研报）', inm[k1].all() and j.loc[k1, 'in_month'].astype(bool).all()
        and (j.loc[k1, 'dmin'] == j.loc[k1, 'SEL_DATE_MIN']).all() and (j.loc[k1, 'dmax'] == j.loc[k1, 'SEL_DATE_MAX']).all(),
        f'K ≥ 1 的 {int(k1.sum())} 个公司月；不在月内 {int((~inm[k1]).sum())}')
    sel5 = my_select(sample, version, 105)
    E5 = my_fm(sel5, tx, {'SENT': vecs['SENT']})
    j5 = P.merge(E5, on=['stock_code', 'month'], how='left', suffixes=('', '_m'), validate='1:1')
    j5['K_m'] = j5['K_m'].fillna(0)
    det, ok5 = [], True
    for c, mine, tol in (('K_S105', j5.K_m, 0), ('AGE_S105', j5.AGE_m, 1e-12), ('LEN_S105', j5.LEN_m, 1e-12),
                         ('ED_SENT_S105_K3', j5.ED_SENT_m.where(j5.K_m >= 3), 1e-6), ('LN_NB_S105', np.log(j5.K_m.where(j5.K_m > 0)), 1e-12)):
        ok, d = same(mine, j5[c], tol)
        ok5 &= ok.all()
        det.append(f'{c} 不一致 {int((~ok).sum())}')
    chk('四 S105（月末往前 105 天、每家券商最新一份）独立重选，K_S105、AGE_S105、LEN_S105、LN_NB_S105、ED_SENT_S105_K3 与面板一致', ok5,
        '；'.join(det) + f'；S105 K ≥ 3 {int(P.ED_SENT_S105_K3.notna().sum())}')

    # 五 AFD、收益、LAG
    k2 = P[P.K >= 2]
    y1 = my_y1(codes, [add_m('2024-01', i) for i in range(13)])
    by = my_est(codes)
    a12 = pd.read_parquet(study_dir('category_earnsem_monthly_h12', sample, version) / 'afd_h12.parquet', columns=['code', 'month', 'AFD_H1_NEXT', 'AFD_H2_NEXT'])
    res, nb = {}, {}
    for k in (1, 2):
        mine = np.array([afd_one(by.get(c), mend(add_m(m, 1)), y1[(c, add_m(m, 1))] + k - 1) for c, m in zip(k2.code, k2.month)])
        ok, d = same(mine, k2[f'AFD_H{k}_NEXT'], 1e-9)
        v = a12[f'AFD_H{k}_NEXT'].dropna().to_numpy()
        lo, hi = np.quantile(v, 0.01), np.quantile(v, 0.99)
        okw, dw = same(np.clip(mine, lo, hi), k2[f'AFD_H{k}_NEXT_W'], 1e-9)
        res[k] = (ok.all() and okw.all(), d, dw, int(np.isfinite(mine).sum()))
        nb[k] = (int((~ok).sum()), int((~okw).sum()))
    chk('五 K ≥ 2 的全部公司月从原始预测文件独立重算 AFD_H1_NEXT、AFD_H2_NEXT（Y1 从财务表重算），缩尾用 afd_h12 全表 1%/99% 分位，与面板一致',
        res[1][0] and res[2][0], f'{len(k2)} 个公司月；H1 有定义 {res[1][3]}、不一致 {nb[1]}；H2 有定义 {res[2][3]}、不一致 {nb[2]}；最大差 {max(res[1][1], res[2][1]):.1e}')
    rr = my_ret(codes)
    rn = np.array([rr[m].get(c, np.nan) for c, m in zip(P.code, P.month)])
    ok, d = same(rn, P.RET_NEXT, 1e-9)
    chk('五 RET_NEXT 从日行情独立重算（月末最后一个未停牌日收盘价之比，3912 行）', ok.all(), f'不一致 {int((~ok).sum())}，最大差 {d:.1e}，缺失 {int(np.isnan(rn).sum())}')
    nx = P[['code', 'month'] + YS].copy()
    nx['month'] = nx.month.map(lambda m: add_m(m, -1))
    jl = P[['code', 'month'] + [f'{y}_LAG' for y in YS]].merge(nx, on=['code', 'month'], how='left')
    lok = all(same(jl[f'{y}_LAG'], jl[y], 0)[0].all() for y in YS) and P.loc[P.month == '2024-12', [f'{y}_LAG' for y in YS]].isna().all().all()
    chk('五 LAG 列 = 同一公司月 t+1 那一行的 _NEXT（即月 t+2 的值）；月 t = 2024-12 全部缺失', lok, '')

    # 六 回归
    bad, mb, mt = [], 0.0, 0.0
    for y in YS:
        for no, fe in FES.items():
            b0, t0, n0, g0 = own_reg(P, y, 'ED_SENT_K3', CTRL, fe)
            r = reg[(reg.group == 'main') & (reg.y == y) & (reg.spec == no)].iloc[0]
            mb, mt = max(mb, abs(b0 - r.coef)), max(mt, abs(t0 - r.t))
            if not (abs(b0 - r.coef) < 1e-7 * max(1, abs(r.coef)) and abs(t0 - r.t) < 1e-5 and n0 == r.n and g0 == r.n_clusters):
                bad.append(f'{y} {no}: {b0:.6f}/{t0:.4f}/{n0}/{g0} vs {r.coef:.6f}/{r.t:.4f}/{r.n}/{r.n_clusters}')
    chk('六 主回归 ED_SENT_K3 × 8 × ②③④ 共 24 个的系数、t 值、观测数、聚类数用 numpy（虚拟变量 + 伪逆）独立重算一致', not bad,
        '；'.join(bad) or f'系数最大差 {mb:.1e}，t 最大差 {mt:.1e}')

    # 七 衔接
    em = pd.read_parquet(study_dir('category_earnsem_monthly', sample, version) / 'panel.parquet', columns=['stock_code', 'month', 'ED_EMB_NEW'])
    je = em.merge(P[['stock_code', 'month', 'ED_FAC']], on=['stock_code', 'month'], how='left')
    mm = je.ED_EMB_NEW.notna()
    ok, d = same(je.loc[mm, 'ED_FAC'], je.loc[mm, 'ED_EMB_NEW'], 1e-6)
    ok10, _ = same(je.loc[mm, 'ED_FAC'], je.loc[mm, 'ED_EMB_NEW'], 1e-10)
    chk('七 （衔接）现有面板 ED_EMB_NEW 有定义的公司月上 ED_FAC = ED_EMB_NEW（差 ≤ 1e−6：上游在 float32 下算余弦，本研究在 float64 下算），且 ED_EMB_NEW 缺失处 ED_FAC 也缺失',
        ok.all() and je.loc[~mm, 'ED_FAC'].isna().all(),
        f'{int(mm.sum())} 个，最大差 {d:.1e}，差 > 1e−6 的 {int((~ok).sum())} 个（差 > 1e−10 的 {int((~ok10).sum())} 个，均为 float32 舍入）')
    mcols = ['AR_CAPM_NEXT', 'AR_FF3_NEXT', 'LN_VOL_NEXT', 'LN_IVOL_NEXT', 'AB_NEXT', 'AR_CAPM_CUR', 'AR_FF3_CUR', 'LN_VOL_CUR', 'LN_IVOL_CUR', 'AB_CUR']
    cp = pd.read_parquet(study_dir('category_divergence_cos_outcomes', sample, version) / 'panel.parquet', columns=['code', 'month'] + mcols)
    jc = P[['code', 'month'] + mcols].merge(cp, on=['code', 'month'], suffixes=('', '_up'))
    nbad = {c: int((~same(jc[c], jc[f'{c}_up'], 1e-10)[0]).sum()) for c in mcols}
    out2 = P[(P.K >= 2) & ~P.in_cos_panel]
    chk('七 （衔接，非独立重算）补算的市场变量在与 cos_outcomes 面板重合的公司月上逐格一致', not any(nbad.values()),
        f'重合 {len(jc)} 个，不一致 {nbad}；K ≥ 2 不在该面板 {len(out2)} 个（其中 AR_CAPM_NEXT 缺失 {int(out2.AR_CAPM_NEXT.isna().sum())}、AB_NEXT 缺失 {int(out2.AB_NEXT.isna().sum())}）')
    return pd.DataFrame(rows)


if __name__ == '__main__':
    from src.config import study_dir
    o = study_dir('category_earnsent_monthly', 'hs300_full', 'v3')
    c = run_checks(o)
    c.to_csv(o / 'selfcheck.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    print(f'{int(c.ok.sum())}/{len(c)} 通过')
