"""category_earnsem_event_w20 的独立自检：不 import 本研究的 pipeline、任何 category_* 研究的计算代码和 src.ols；只读原始文件
（研报表 reports.parquet、概念表和边表（经 src.graph.load.read_table）、因素向量缓存、财务表、原始预测文件、日行情、
category_divergence_cos_outcomes 输出的 factors_daily.csv、category_divergence_cos_event 的 panel.parquet）和本研究的输出，另写一遍后逐格比对。

  一  事件与窗口：事件编号、类型、披露日与 category_divergence_cos_event 的面板相同；全部事件的 d − 30、c = d − 10、d − 9、d − 2、c − 105、
      d − 1、d + 30 用 datetime 重算。
  二  入选研报：逐篇纯 Python 判断是否在 [d − 30, d − 10] 内，每家券商按 (日期, CREAT_TM, SEQ, report_id)（缺失排最前）取最大的一份，
      重算全部事件的 n_sel、n_sel_nonempty、units_mean、AGE_MEAN、CD_B3、CD_B5、KE（m_EARN > 0）、UNITS_E、AGE_E 和对数控制变量。
  三  ED_EMB：从边表重建每篇研报的盈利类因素集合，从缓存向量重算去中心、单位化的研报向量，用二里自选的研报逐对点积重算全部 ED_EMB。
  四  预测：逐行读原始预测文件，重算 AFD、AFD_PRE（含缩尾分位）和修正方向 REV、SIGN_REV。
  五  市场：日行情重算第 0 天、CAR_RAW、CAR_RAW_02、CAR_MKT（factors_daily.csv 的 RM）、c 日总市值；CAR_CAPM 等与 cos_event 面板一致。
  六  SIGN_UE：财务表纯 Python 重算（含合并事件）；SCAR、SCAR_REV、ACAR 恒等式。
  七  时点：解释变量、控制变量用到的研报都 ≤ d − 10；市值取值日 ≤ c。
  八  回归：numpy 独立重算主指标两档门槛 × 七个被解释变量 × 设定②③④ 的系数、聚类标准误、t、p、n、聚类数、单例数，和全部控制变量的系数。

    python -m src.studies.category_earnsem_event_w20.selfcheck
"""
import datetime as dt
import json
import math
import statistics
import sys

import mpmath
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import DAILY, EST_DIR, OUTPUT_DIR

ST = OUTPUT_DIR / 'studies'
OUT = ST / 'category_earnsem_event_w20' / 'hs300_full_v3'
REPORTS = ST / 'category_divergence_monthly' / 'hs300_full_v3' / 'reports.parquet'
FACTORS = ST / 'category_divergence_cos_outcomes' / 'hs300_full_v3' / 'factors_daily.csv'
EMB_DIR = ST / 'category_earnsem_event' / 'hs300_full_v3'
COS_EVENT = ST / 'category_divergence_cos_event' / 'hs300_full_v3' / 'panel.parquet'
FIN = 'data/market_data/financial_data.parquet'
TOL = 1e-9
TOL_EMB = 2e-5  # 管线用 float32 向量，这里用 float64
TOL_REG = 1e-7
TOL_TERMS = 1e-6
MC = ['m_REV', 'm_COST', 'm_EXP', 'm_EARN', 'm_VAL']
RF = (1 + 0.015) ** (1 / 242) - 1
YS = ['AFD_W', 'SCAR_RAW', 'SCAR_CAPM', 'SCAR_FF3', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E']
CTRL = ['LN_MKCAP', 'LN_NB_E', 'LN_UNITS_E', 'AGE_E']
USER_COUNTS = {'KE2': 193, 'KE3': 132, 'KE5': 79, 'NE2': 232, 'NE3': 166, 'NE5': 113}
PREV_Q = {'20231231': '20221231', '20240331': '20230331', '20240630': '20230630', '20240930': '20230930'}


def D(s):
    return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def S(d):
    return d.strftime('%Y%m%d')


def plus(s, k):
    return S(D(s) + dt.timedelta(days=k))


class Res:
    def __init__(self):
        self.rows = []

    def add(self, item, expected, actual, ok, note=''):
        self.rows.append(dict(item=item, expected=expected, actual=actual, ok=bool(ok), note=note))

    def eq(self, item, expected, actual, note=''):
        self.add(item, expected, actual, expected == actual, note)

    def cells(self, item, mine, out, tol=TOL, note=''):
        a = np.asarray(pd.to_numeric(pd.Series(list(mine)), errors='coerce'), float)
        b = np.asarray(pd.to_numeric(pd.Series(list(out)), errors='coerce'), float)
        both_nan = np.isnan(a) & np.isnan(b)
        okv = both_nan | (np.isfinite(a) & np.isfinite(b) & (np.abs(a - b) <= tol * np.maximum(1.0, np.abs(a))))
        bad = int((~okv).sum())
        md = float(np.nanmax(np.abs(a - b))) if np.isfinite(a - b).any() else 0.0
        self.add(f'{item}：不一致格数（共 {len(a)} 格，有值 {int(np.isfinite(a).sum())} 格；最大绝对差 {md:.3g}）', 0, bad, bad == 0, note)


# ---------------------------------------------------------------- 一 事件与窗口
def check_events(P, R):
    up = pd.read_parquet(COS_EVENT, columns=['event_id', 'etype', 'd', 'report_dates'])
    m = up.merge(P[['event_id', 'etype', 'd', 'report_dates']], on='event_id', how='outer', suffixes=('_up', ''), indicator=True)
    R.eq('事件：与 cos_event 面板的事件编号差异个数', 0, int((m._merge != 'both').sum()), f'共 {len(P)} 个事件')
    R.eq('事件：类型、d、报告期与 cos_event 面板不一致的个数', 0,
         int(((m.etype != m.etype_up) | (m.d != m.d_up) | (m.report_dates != m.report_dates_up)).sum()))
    bad = {}
    for col, k, base in (('sel_lo', -30, 'd'), ('c', -10, 'd'), ('w_lo', -9, 'd'), ('w_hi', -2, 'd'), ('post_lo', -1, 'd'), ('post_hi', 30, 'd')):
        bad[col] = sum(plus(d, k) != v for d, v in zip(P[base], P[col]))
    bad['pre_lo_excl'] = sum(plus(c, -105) != v for c, v in zip(P.c, P.pre_lo_excl))
    r0 = P.iloc[0]
    R.eq('窗口端点：d − 30、c = d − 10、d − 9、d − 2、c − 105、d − 1、d + 30 与 datetime 重算不一致的格数', {k: 0 for k in bad}, bad,
         f'例 {r0.event_id}：d = {r0.d}，d − 30 = {r0.sel_lo}，c = {r0.c}，W = [{r0.w_lo}, {r0.w_hi}]，c − 105 = {r0.pre_lo_excl}，'
         f'后窗 = [{r0.post_lo}, {r0.post_hi}]')
    R.eq('窗口顺序：d − 30 ≤ c < W 起点 ≤ W 终点 < d − 1 不满足的事件数', 0,
         int(sum(not (D(a) <= D(c) < D(wl) <= D(wh) < D(pl)) for a, c, wl, wh, pl in zip(P.sel_lo, P.c, P.w_lo, P.w_hi, P.post_lo))))


# ---------------------------------------------------------------- 二 入选研报
def cos_mean(vs):
    tot, n = 0.0, 0
    for i in range(len(vs)):
        for j in range(i + 1, len(vs)):
            a, b = vs[i], vs[j]
            tot += sum(p * q for p, q in zip(a, b)) / (math.sqrt(sum(p * p for p in a)) * math.sqrt(sum(q * q for q in b)))
            n += 1
    return tot / n


def check_selection(x, P, R):
    by_code = {}
    for r in P.itertuples(index=False):
        by_code.setdefault(r.code, []).append((r.event_id, r.sel_lo, r.c))
    best = {}
    for r in x.itertuples(index=False):
        ct = (0,) if pd.isna(r.CREAT_TM) else (1, pd.Timestamp(r.CREAT_TM).value)
        sq = (0,) if pd.isna(r.SEQ) else (1, float(r.SEQ))
        key = (r.date, ct, sq, r.report_id)
        for eid, lo, c in by_code.get(r.stock_code[:6], []):
            if lo <= r.date <= c:
                kk = (eid, r.broker)
                if kk not in best or key > best[kk][0]:
                    best[kk] = (key, r)
    groups = {}
    for (eid, _), (_, r) in best.items():
        groups.setdefault(eid, []).append(r)
    tab, sel = [], {}
    for eid, c in zip(P.event_id, P.c):
        rs = groups.get(eid, [])
        ne = [r for r in rs if r.m > 0]
        ee = [r for r in rs if r.m_EARN > 0]
        sel[eid] = rs
        vs = [[getattr(r, m) for m in MC] for r in ne]
        cm = cos_mean(vs) if len(vs) >= 3 else np.nan
        tab.append(dict(n_sel=len(rs), n_sel_nonempty=len(ne), units_mean=statistics.fmean([r.m for r in ne]) if ne else np.nan,
                        AGE_MEAN=statistics.fmean([(D(c) - D(r.date)).days for r in rs]) if rs else np.nan,
                        LN_NB=math.log(len(ne)) if ne else np.nan, LN_UNITS=math.log(statistics.fmean([r.m for r in ne])) if ne else np.nan,
                        CD_B3=1 - cm if len(vs) >= 3 else np.nan, CD_B5=1 - cm if len(vs) >= 5 else np.nan, KE=len(ee),
                        UNITS_E=statistics.fmean([r.m_EARN for r in ee]) if ee else np.nan,
                        AGE_E=statistics.fmean([(D(c) - D(r.date)).days for r in ee]) if ee else np.nan,
                        LN_NB_E=math.log(len(ee)) if ee else np.nan, LN_UNITS_E=math.log(statistics.fmean([r.m_EARN for r in ee])) if ee else np.nan,
                        max_date=max((r.date for r in rs), default=None)))
    mine = pd.DataFrame(tab)
    for col in ['n_sel', 'n_sel_nonempty', 'units_mean', 'AGE_MEAN', 'LN_NB', 'LN_UNITS', 'CD_B3', 'CD_B5', 'KE', 'UNITS_E', 'AGE_E', 'LN_NB_E',
                'LN_UNITS_E']:
        R.cells(f'入选研报 {col} 全部事件从 reports.parquet 重算', mine[col], P[col], tol=1e-12)
    cnt = dict(KE2=int((mine.KE >= 2).sum()), KE3=int((mine.KE >= 3).sum()), KE5=int((mine.KE >= 5).sum()),
               NE2=int((mine.n_sel_nonempty >= 2).sum()), NE3=int((mine.n_sel_nonempty >= 3).sum()), NE5=int((mine.n_sel_nonempty >= 5).sum()))
    k2 = P[mine.KE.to_numpy() >= 2].etype.value_counts().to_dict()
    R.add('对账：KE ≥ 2/3/5、图非空 ≥ 2/3/5 的事件数（用户粗数 193/132/79、232/166/113）', USER_COUNTS, cnt, True,
          f'差异 {dict((k, cnt[k] - USER_COUNTS[k]) for k in cnt)}；KE ≥ 2 按类型 {k2}（用户：一季报 132、三季报 20、中报 20、年报 12、合并 9）')
    R.eq('时点：自选入选研报晚于 c = d − 10 的事件数', 0, int(sum(isinstance(md, str) and md > c for md, c in zip(mine.max_date, P.c))))
    return mine, sel


# ---------------------------------------------------------------- 三 ED_EMB
def check_emb(P, sel, R):
    from src.graph.load import read_table
    nodes = read_table('nodes', 'hs300_full', columns=['node', 'is_seed', 'category'], version='v3')
    edges = read_table('edges', 'hs300_full', columns=['cause', 'effect', 'layer'], version='v3')
    seed = {(r, n): c for r, n, s, c in zip(nodes.report_id, nodes.node, nodes.is_seed, nodes.category) if bool(s)}
    allc, earn = set(), {}
    for r, ca, ef, ly in zip(edges.report_id, edges.cause, edges.effect, edges.layer):
        if ly != 0:
            continue
        allc.add(ca)
        if seed.get((r, ef)) == '盈利与业绩':
            earn.setdefault(r, set()).add(ca)
    texts = pd.read_parquet(EMB_DIR / 'factor_texts.parquet').text.tolist()
    R.eq('向量缓存：文本清单 = 边表全部 layer 0 的不同 cause（排序后）', sorted(allc), texts)
    ix = {t: i for i, t in enumerate(texts)}
    Vv = np.load(EMB_DIR / 'factor_vectors.npy').astype(np.float64)
    Vv /= np.linalg.norm(Vv, axis=1, keepdims=True)
    rids = sorted(earn)
    occ = [ix[t] for r in rids for t in sorted(earn[r])]
    mu = Vv[occ].mean(axis=0)
    Cc = Vv - mu
    Cc /= np.linalg.norm(Cc, axis=1, keepdims=True)
    emb = {}
    for r in rids:
        v = Cc[[ix[t] for t in earn[r]]].mean(axis=0)
        emb[r] = v / np.linalg.norm(v)
    x = pd.read_parquet(REPORTS, columns=['report_id', 'm_EARN'])
    R.eq('盈利类因素：有盈利类因素的研报集合 = m_EARN > 0 的研报集合（差异篇数）', 0, len(set(rids) ^ set(x.report_id[x.m_EARN > 0])))
    vals = []
    for eid in P.event_id:
        rs = [r.report_id for r in sel[eid] if r.m_EARN > 0]
        if len(rs) < 2:
            vals.append(np.nan)
            continue
        s = [float(emb[a] @ emb[b]) for i, a in enumerate(rs) for b in rs[i + 1:]]
        vals.append(1 - sum(s) / len(s))
    R.cells('ED_EMB 全部 KE ≥ 2 事件从向量逐对重算（float64 对 float32，容差 2e-5）', vals, P.ED_EMB, tol=TOL_EMB)
    for th, n in (('K2', 2), ('K3', 3)):
        R.cells(f'ED_EMB_{th} = ED_EMB 只在 KE ≥ {n} 时有值', np.where(P.KE >= n, P.ED_EMB, np.nan), P[f'ED_EMB_{th}'], tol=0)


# ---------------------------------------------------------------- 四 预测
def check_forecasts(P, R):
    codes = set(P.code)
    lo = min(min(P.pre_lo_excl), min(P.w_lo))
    hi = max(P.post_hi)
    months, y, m = [], int(lo[:4]), int(lo[4:6])
    while f'{y}{m:02d}' <= hi[:6]:
        months.append(f'{y}-{m:02d}')
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    by_code = {}
    for r in P.itertuples(index=False):
        by_code.setdefault(r.code, []).append(r)
    cols = ['IS_VLD', 'SEC_CD', 'ORG_CL', 'RPT_DT', 'CREAT_TM', 'SEQ', 'RPT_YR_T', 'EPS_T1', 'EPS_T2', 'EPS_T3']
    best = {}
    for ym in months:
        t = pq.read_table(EST_DIR / ym[:4] / f'{ym}.parquet', columns=cols).to_pydict()
        for i in range(len(t['IS_VLD'])):
            c = t['SEC_CD'][i]
            if t['IS_VLD'][i] != 1 or c not in codes:
                continue
            k = 2024 - t['RPT_YR_T'][i]
            if k not in (1, 2, 3):
                continue
            v = t[f'EPS_T{k}'][i]
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            ds = S(t['RPT_DT'][i])
            key = (t['RPT_DT'][i], t['CREAT_TM'][i], t['SEQ'][i])
            for e in by_code.get(c, []):
                for name, inside in (('AFD', e.w_lo <= ds <= e.w_hi), ('AFD_PRE', e.pre_lo_excl < ds <= e.c),
                                     ('PRE_REV', e.pre_lo_excl < ds <= e.w_hi), ('POST_REV', e.post_lo <= ds <= e.post_hi)):
                    if inside:
                        kk = (e.event_id, name, t['ORG_CL'][i])
                        if kk not in best or key >= best[kk][0]:
                            best[kk] = (key, float(v))
    vals = {}
    for (eid, name, org), (_, v) in best.items():
        vals.setdefault((eid, name), {})[org] = v
    tab = []
    for eid in P.event_id:
        rec = {}
        for name in ('AFD', 'AFD_PRE'):
            v = list(vals.get((eid, name), {}).values())
            n = len(v)
            mean = statistics.fmean(v) if n else np.nan
            sd = statistics.stdev(v) if n >= 2 else np.nan
            rec[f'N_{name}'], rec[f'MEAN_{name}'], rec[f'SDF_{name}'] = n, mean, sd
            rec[name] = 100 * sd / abs(mean) if n >= 2 and abs(mean) >= 0.10 else np.nan
        pre, post = vals.get((eid, 'PRE_REV'), {}), vals.get((eid, 'POST_REV'), {})
        both = sorted(set(pre) & set(post))
        rec['N_REV'] = len(both)
        rec['REV'] = statistics.fmean([post[o] - pre[o] for o in both]) if both else np.nan
        rec['SIGN_REV'] = (1.0 if rec['REV'] > 0 else -1.0) if both and rec['REV'] != 0 else np.nan
        tab.append(rec)
    mine = pd.DataFrame(tab)
    for col in mine.columns:
        R.cells(f'预测 {col} 全部事件从原始预测文件重算', mine[col], P[col])
    for name in ('AFD', 'AFD_PRE'):
        base = mine[name].dropna().to_numpy(float)
        q1, q99 = np.quantile(base, 0.01), np.quantile(base, 0.99)
        wv = np.where(mine[name].isna(), np.nan, np.clip(mine[name].to_numpy(float), q1, q99))
        R.cells(f'缩尾 {name}_W（有定义的 {len(base)} 个事件的 1%、99% 分位 {q1:.6g}、{q99:.6g}）', wv, P[f'{name}_W'])
    R.add('预测：读入的原始文件', '记录', len(months), True, '、'.join(months))
    return mine


# ---------------------------------------------------------------- 五 市场
def check_market(P, R):
    t = pq.read_table(DAILY, columns=['date', 'code', 'close', 'is_suspended', 'mkcap'],
                      filters=[('date', '>=', '20221201'), ('date', '<=', '20250630')]).to_pandas()
    t = t[t.code.isin(set(P.code))]
    t = t[(~t.is_suspended.astype(bool)) & (t.close > 0) & t.mkcap.notna() & (t.mkcap > 0)].sort_values(['code', 'date'])
    F = pd.read_csv(FACTORS, dtype={'date': str}, encoding='utf-8-sig').set_index('date')
    by = {}
    for c, g in t.groupby('code'):
        close = g.close.to_numpy(float)
        by[c] = dict(date=g.date.to_numpy(), ret=np.r_[np.nan, close[1:] / close[:-1] - 1], mkcap=g.mkcap.to_numpy(float))
    rows = []
    for r in P.itertuples(index=False):
        s = by[r.code]
        rec = {}
        j = int(np.searchsorted(s['date'], r.c, 'right')) - 1
        rec['mkcap'] = s['mkcap'][j] if j >= 0 else np.nan
        rec['mkcap_date'] = s['date'][j] if j >= 0 else None
        i0 = int(np.searchsorted(s['date'], r.d, 'left'))
        rec['day0'] = s['date'][i0]
        if r.mkt_status == 'ok':
            for tag, (a, b) in (('', (-1, 1)), ('_02', (0, 2))):
                w = list(range(i0 + a, i0 + b + 1))
                if w[0] >= 0 and w[-1] < len(s['date']) and all(np.isfinite(s['ret'][i]) for i in w):
                    rec[f'CAR_RAW{tag}'] = 100 * math.fsum(s['ret'][i] for i in w)
                    rm = [F.RM.get(s['date'][i], np.nan) for i in w]
                    if all(np.isfinite(rm)):
                        rec[f'CAR_MKT{tag}'] = 100 * math.fsum(s['ret'][i] - q for i, q in zip(w, rm))
        rows.append(rec)
    mine = pd.DataFrame(rows).reindex(columns=['mkcap', 'mkcap_date', 'day0', 'CAR_RAW', 'CAR_RAW_02', 'CAR_MKT', 'CAR_MKT_02'])
    R.eq('市场：第 0 天与重算不一致的事件数', 0, int((mine.day0.to_numpy() != P.day0.to_numpy()).sum()))
    for col in ['mkcap', 'CAR_RAW', 'CAR_RAW_02', 'CAR_MKT', 'CAR_MKT_02']:
        R.cells(f'市场 {col} 全部事件从日行情重算', mine[col], P[col])
    R.cells('LN_MKCAP = ln(c 日总市值)', np.log(mine.mkcap.astype(float)), P.LN_MKCAP)
    R.eq('时点：总市值取值日晚于 c 的事件数', 0, int(sum(isinstance(m, str) and m > c for m, c in zip(mine.mkcap_date, P.c))))
    up = pd.read_parquet(COS_EVENT).set_index('event_id').reindex(P.event_id)
    for col in ['CAR_CAPM', 'CAR_FF3', 'CAR_CAPM_02', 'CAR_FF3_02', 'VOL_E', 'IVOL_E', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E']:
        R.cells(f'市场 {col} 与 cos_event 面板（窗口未变）一致', up[col], P[col], tol=1e-12)
    return mine


# ---------------------------------------------------------------- 六 SIGN_UE 与恒等式
def check_sign(P, mine_mkt, R):
    t = pq.read_table(FIN, columns=['code', 'report_date', 'np_parent_company_owners_q']).to_pydict()
    npq = {(c, p): v for c, p, v in zip(t['code'], t['report_date'], t['np_parent_company_owners_q'])}
    ue, sg = [], []
    for r in P.itertuples(index=False):
        parts = []
        for p in r.report_dates.split('+'):
            a, b = npq.get((r.code, p)), npq.get((r.code, PREV_Q[p]))
            parts.append(None if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b))
                         else a - b)
        u = None if any(v is None for v in parts) else sum(parts)
        ue.append(np.nan if u is None else u)
        sg.append(np.nan if u is None or u == 0 else (1.0 if u > 0 else -1.0))
    R.cells('UE 全部事件从财务表重算（合并事件两季相加）', ue, P.UE)
    R.cells('SIGN_UE 全部事件从财务表重算', sg, P.SIGN_UE, tol=0)
    mg = P.etype == '年报和一季报合并'
    R.add('SIGN_UE：合并事件个数、其中有定义的个数', '记录', f'{int(mg.sum())} / {int(P.SIGN_UE[mg].notna().sum())}', True)
    sgv = np.asarray(sg)
    R.cells('SCAR_RAW = 自算 SIGN_UE × 自算 CAR_RAW（日行情）', sgv * mine_mkt.CAR_RAW.to_numpy(float), P.SCAR_RAW)
    bad = {}
    for x in ['RAW', 'CAPM', 'FF3', 'MKT']:
        for suf in ('', '_02'):
            c = P[f'CAR_{x}{suf}']
            for name, want in ((f'SCAR_{x}{suf}', P.SIGN_UE * c), (f'SCAR_REV_{x}{suf}', P.SIGN_REV * c), (f'ACAR_{x}{suf}', c.abs())):
                a, b = want.to_numpy(float), P[name].to_numpy(float)
                bad[name] = int((~((np.isnan(a) & np.isnan(b)) | (a == b))).sum())
    R.eq('恒等式：SCAR_x = SIGN_UE × CAR_x、SCAR_REV_x = SIGN_REV × CAR_x、ACAR_x = |CAR_x| 不成立的格数（24 列）', 0, sum(bad.values()),
         '、'.join(f'{k}:{v}' for k, v in bad.items() if v))


# ---------------------------------------------------------------- 八 回归
def t_p(t, df):
    if not np.isfinite(t) or df < 1:
        return np.nan
    return float(mpmath.betainc(df / 2, 0.5, 0, df / (df + t * t), regularized=True))


def my_reg(d, y, x, ctrl, fe):
    s = d[list(dict.fromkeys([y, x] + ctrl + fe + ['stock_code']))].dropna()
    n0 = len(s)
    while True:
        keep = np.ones(len(s), bool)
        for f in fe:
            keep &= s[f].map(s[f].value_counts()).to_numpy() > 1
        if keep.all():
            break
        s = s[keep]
    xs = (s[x] - s[x].mean()) / s[x].std(ddof=1)
    cols = [np.ones(len(s)), xs.to_numpy(float)] + [s[c].to_numpy(float) for c in ctrl]
    for f in fe:
        for lv in sorted(s[f].astype(str).unique())[1:]:
            cols.append((s[f].astype(str) == lv).to_numpy(float))
    Xm = np.column_stack(cols)
    yv = s[y].to_numpy(float)
    b, *_ = np.linalg.lstsq(Xm, yv, rcond=None)
    e = yv - Xm @ b
    n, k = len(yv), int(np.linalg.matrix_rank(Xm))
    bread = np.linalg.pinv(Xm.T @ Xm)
    g = pd.factorize(s.stock_code)[0]
    G = g.max() + 1
    meat = np.zeros((Xm.shape[1], Xm.shape[1]))
    for j in range(G):
        u = Xm[g == j].T @ e[g == j]
        meat += np.outer(u, u)
    Vc = bread @ meat @ bread * G / (G - 1) * (n - 1) / (n - k)
    se = np.sqrt(np.diag(Vc))
    r2 = 1 - (e @ e) / ((yv - yv.mean()) @ (yv - yv.mean()))
    terms = {nm: dict(coef=b[i + 1], se=se[i + 1], t=b[i + 1] / se[i + 1], p=t_p(b[i + 1] / se[i + 1], G - 1)) for i, nm in enumerate([x] + ctrl)}
    return dict(n=n, G=G, n_firms=s.stock_code.nunique(), n_single=n0 - n, r2=r2, terms=terms)


def check_regs(P, reg, terms, R):
    specs = {2: ['etype'], 3: ['etype', 'sw'], 4: ['stock_code', 'etype']}
    worst = dict(coef=0.0, se=0.0, t=0.0)
    n_bad, n_bad_terms, n_done = 0, 0, 0
    bad_list = []
    for th in ('K2', 'K3'):
        x = f'ED_EMB_{th}'
        for y in YS:
            for no, fe in specs.items():
                r = reg[(reg.case == 'main') & (reg.threshold == th) & (reg.y == y) & (reg.spec == no)]
                if len(r) != 1:
                    n_bad += 1
                    bad_list.append(f'{th}/{y}/{no}: reg.csv 行数 {len(r)}')
                    continue
                r = r.iloc[0]
                m = my_reg(P, y, x, CTRL, fe)
                c = m['terms'][x]
                ok = (r.x == x and r.controls_list == '+'.join(CTRL) and r.fe_list == '+'.join(fe) and m['n'] == r.n and m['G'] == r.n_clusters
                      and m['n_firms'] == r.n_firms and m['n_single'] == r.n_singletons and abs(m['r2'] - r.r2) <= TOL_REG)
                for k, tol in (('coef', TOL_REG), ('se', TOL_REG), ('t', TOL_REG), ('p', 1e-6)):
                    rel = abs(c[k] - r[k]) / max(1.0, abs(c[k]))
                    ok &= rel <= tol
                    if k in worst:
                        worst[k] = max(worst[k], rel)
                n_done += 1
                if not ok:
                    n_bad += 1
                    bad_list.append(f'{th}/{y}/{no}')
                tt = terms[(terms.case == 'main') & (terms.threshold == th) & (terms.y == y) & (terms.spec == no)].set_index('term')
                for nm, v in m['terms'].items():
                    if nm not in tt.index:
                        n_bad_terms += 1
                        continue
                    q = tt.loc[nm]
                    if abs(v['coef'] - q.coef) / max(1.0, abs(v['coef'])) > TOL_TERMS or abs(v['se'] - q.se) / max(1.0, abs(v['se'])) > TOL_TERMS:
                        n_bad_terms += 1
    R.eq(f'回归：主指标 ED_EMB 两档 × 7 个被解释变量 × 设定②③④ 共 {n_done} 个回归的系数、标准误、t、p、n、公司数、单例数、R² numpy 重算不一致的个数',
         0, n_bad, f'最大相对差 系数 {worst["coef"]:.2e}、标准误 {worst["se"]:.2e}、t {worst["t"]:.2e}' + ('；不一致：' + '、'.join(bad_list) if bad_list else ''))
    R.eq('回归：上述回归 reg_terms.csv 全部系数（含每个控制变量）的系数和标准误不一致的项数', 0, n_bad_terms)
    m = reg[reg.case == 'main']
    nu = m.groupby('threshold')[['x', 'controls_list']].nunique()
    R.eq('时点：主回归 7 个被解释变量用同一解释变量列和同一组控制变量（每档门槛 x、controls_list 各只有 1 种）', {'K2': [1, 1], 'K3': [1, 1]},
         {k: [int(v.x), int(v.controls_list)] for k, v in nu.iterrows()})


# ---------------------------------------------------------------- 主程序
def main(out=None):
    out = OUT if out is None else out
    R = Res()
    P = pd.read_parquet(out / 'panel.parquet')
    reg = pd.read_csv(out / 'reg.csv', encoding='utf-8-sig')
    terms = pd.read_csv(out / 'reg_terms.csv', encoding='utf-8-sig')
    x = pd.read_parquet(REPORTS)
    R.eq('样本：研报篇数、公司数、事件数', (17748, 326, 1168), (len(x), x.stock_code.str[:6].nunique(), len(P)))
    check_events(P, R)
    _, sel = check_selection(x, P, R)
    R.eq('时点：panel 记录的入选研报最晚发布日（整图、盈利类）晚于 c 的事件数', 0,
         int(((P.sel_last_date.notna() & (P.sel_last_date > P.c)) | (P.sel_e_last_date.notna() & (P.sel_e_last_date > P.c))).sum()))
    R.eq('时点：panel 记录的入选研报最早发布日早于 d − 30 的事件数', 0, int((P.sel_first_date.notna() & (P.sel_first_date < P.sel_lo)).sum()))
    check_emb(P, sel, R)
    check_forecasts(P, R)
    mm = check_market(P, R)
    check_sign(P, mm, R)
    check_regs(P, reg, terms, R)
    df = pd.DataFrame(R.rows)
    df['expected'] = df.expected.astype(str)
    df['actual'] = df.actual.astype(str)
    df.to_csv(out / 'selfcheck.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    summ = dict(n_items=len(df), n_ok=int(df.ok.sum()), all_ok=bool(df.ok.all()), failed=df[~df.ok].item.tolist())
    mf = out / 'manifest.json'
    if mf.exists():
        man = json.loads(mf.read_text(encoding='utf-8'))
        man['selfcheck'] = summ
        mf.write_text(json.dumps(man, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'自检 {summ["n_ok"]}/{summ["n_items"]} 项一致' + ('' if summ['all_ok'] else f'；不一致：{summ["failed"]}'))
    return summ


if __name__ == '__main__':
    main()
    sys.exit(0)
