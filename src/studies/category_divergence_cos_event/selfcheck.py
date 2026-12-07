"""category_divergence_cos_event 的独立自检（不 import 本研究和任何 category_divergence* 研究的计算代码，也不用 src.ols；只读原始文件、
category_divergence_cos_outcomes 输出的日度因子表 factors_daily.csv 和本研究的输出，用另一种写法重算后逐格比对；主流程最后自动调用，也可单独运行）。

  一  披露与事件：四个报告期 × 公司齐全无重复；用 datetime.date 重新按“相隔不超过 8 个日历日”合并，与 panel 的事件、类型、d、c、各窗口逐格比对；
      合并规则的计数（一季报与年报同日、相隔 1–8 天、相隔 9 天以上）；截止日、预测窗口、披露期（含 d − 1）互不重叠；入选研报都不晚于 c；
      β 估计窗口和基准期都在第 −1 天之前。
  二  余弦分歧度：逐篇研报用纯 Python 判断是否入选（三种口径），每家券商按 (日期, CREAT_TM, SEQ, report_id)（缺失排最前）取最大的一份，
      math 逐对算余弦，重算全部事件的 n_sel、n_sel_nonempty、units_mean、AGE_MEAN 和 CD_B3、CD_B5、CD_PREV、CD_105 及两种回看口径的控制变量。
  三  预测离散度：pyarrow 直接读原始预测文件，逐行判断（IS_VLD == 1、样本公司、发布日在窗口内、RPT_YR_T + k = 目标年度、EPS 非缺失），
      每家券商（ORG_CL）按 (发布日, CREAT_TM, SEQ) 取最大的一条，statistics 算全部事件六个口径的 N、均值、标准差、AFD；numpy.quantile 重做缩尾。
  四  市场变量：pyarrow 另读日行情，自己判断 traded、算日收益和市场交易日历，用 category_divergence_cos_outcomes 输出的 factors_daily.csv 的因子，
      numpy 正规方程估计 β，重算全部事件的第 0 天、gap、CAR（两个窗口）、VOL、IVOL（两个窗口）、事件前 VOL、IVOL、AB（两个窗口）和 c 日总市值。
  五  回归：自己列出全部回归，numpy 建虚拟变量矩阵、反复剔除单例、CD 在样本内标准化、numpy.linalg.lstsq，CR1 聚类标准误（K = 设计矩阵的秩），
      与 reg.csv（核心变量）和 reg_terms.csv（全部系数）比对。
  容差：计数和日期要求完全相同；浮点数相对误差 ≤ 1e-9（max(1, |值|) 为分母）；核心变量的回归系数和标准误相对误差 ≤ 1e-7，reg_terms 的全部系数 ≤ 1e-6（设定④中 LN_MKCAP 在公司内变化很小）。

    python -m src.studies.category_divergence_cos_event.selfcheck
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

OUT = OUTPUT_DIR / 'studies' / 'category_divergence_cos_event' / 'hs300_full_v3'
REPORTS = OUTPUT_DIR / 'studies' / 'category_divergence_monthly' / 'hs300_full_v3' / 'reports.parquet'
FACTORS = OUTPUT_DIR / 'studies' / 'category_divergence_cos_outcomes' / 'hs300_full_v3' / 'factors_daily.csv'
FIN = 'data/market_data/financial_data.parquet'
TOL = 1e-9
TOL_REG = 1e-7
TOL_TERMS = 1e-6  # reg_terms 的控制变量系数：设定④里 LN_MKCAP 在公司内变化很小、条件数大，两种最小二乘解法的相对差可到 1.5e-7
MC = ['m_REV', 'm_COST', 'm_EXP', 'm_EARN', 'm_VAL']
CTRL = ['LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']
RF = (1 + 0.015) ** (1 / 242) - 1
NAME = {'20231231': '年报', '20240331': '一季报', '20240630': '中报', '20240930': '三季报'}


def D(s):
    return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def S(d):
    return d.strftime('%Y%m%d')


class Res:
    def __init__(self):
        self.rows = []

    def add(self, item, expected, actual, ok, note=''):
        self.rows.append(dict(item=item, expected=expected, actual=actual, ok=bool(ok), note=note))

    def eq(self, item, expected, actual, note=''):
        self.add(item, expected, actual, expected == actual, note)

    def close(self, item, expected, actual, tol=TOL, note=''):
        a, b = (np.nan if v is None else float(v) for v in (expected, actual))
        ok = (np.isnan(a) and np.isnan(b)) or (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(a)))
        self.add(item, a, b, ok, note)

    def cells(self, item, mine, out, tol=TOL, note=''):
        a = np.asarray(pd.to_numeric(pd.Series(list(mine)), errors='coerce'), float)
        b = np.asarray(pd.to_numeric(pd.Series(list(out)), errors='coerce'), float)
        both_nan = np.isnan(a) & np.isnan(b)
        okv = both_nan | (np.isfinite(a) & np.isfinite(b) & (np.abs(a - b) <= tol * np.maximum(1.0, np.abs(a))))
        bad = int((~okv).sum())
        md = float(np.nanmax(np.abs(a - b))) if np.isfinite(a - b).any() else 0.0
        self.add(f'{item}：不一致格数（共 {len(a)} 格，其中有值 {int(np.isfinite(a).sum())} 格；最大绝对差 {md:.3g}）', 0, bad, bad == 0, note)


# ---------------------------------------------------------------- 一 披露与事件
def events(codes, P, x, R):
    t = pq.read_table(FIN, columns=['code', 'report_date', 'date']).to_pandas()
    t = t[t.code.isin(codes) & t.report_date.isin(NAME)]
    R.eq('披露日：四个报告期 × 公司无重复（重复行数）', 0, int(t.duplicated(['code', 'report_date']).sum()))
    R.eq('披露日：四个报告期 × 公司齐全（行数）', 4 * len(codes), len(t))
    w = {}
    for r in t.itertuples(index=False):
        w.setdefault(r.code, []).append((r.date, r.report_date))
    same = sum(1 for c in codes if dict((p, d) for d, p in w[c])['20240331'] == dict((p, d) for d, p in w[c])['20231231'])
    gaps = [(D(dict((p, d) for d, p in w[c])['20240331']) - D(dict((p, d) for d, p in w[c])['20231231'])).days for c in codes]
    R.eq('合并规则：一季报与年报同日披露的公司数（用户核对为 110）', 110, same)
    R.eq('合并规则：一季报比年报晚 1–8 天的公司数（用户核对为 26）', 26, sum(1 <= g <= 8 for g in gaps))
    R.add('合并规则：一季报比年报晚 9 天以上 / 早于年报的公司数', '记录', f'{sum(g >= 9 for g in gaps)} / {sum(g < 0 for g in gaps)}', True)
    one = dt.timedelta(days=1)
    ev = {}
    for c in codes:
        lst = sorted(w[c])
        groups = []
        for d, p in lst:
            if groups and (D(d) - D(groups[-1][0][0])).days <= 8:
                groups[-1].append((d, p))
            else:
                groups.append([(d, p)])
        prev = None
        for g in groups:
            names = sorted(NAME[p] for _, p in g)
            tp = names[0] if len(g) == 1 else ('年报和一季报合并' if names == ['一季报', '年报'] else '+'.join(names))
            d0 = D(min(d for d, _ in g))
            eid = f'{c}_{min(p for _, p in g)}'
            ev[eid] = dict(etype=tp, d=S(d0), c=S(d0 - 9 * one), w_lo=S(d0 - 8 * one), w_hi=S(d0 - 2 * one), w14_lo=S(d0 - 15 * one),
                           wl_lo=S(d0 - 7 * one), wl_hi=S(d0 - one), prev_lo=S(D(prev) - one) if prev else None)
            prev = max(d for d, _ in g)
    R.eq(f'事件：panel 的事件编号集合与自算（{len(ev)} 个）的差异个数', 0, len(set(ev) ^ set(P.event_id)) + int(P.event_id.duplicated().sum()))
    cnt = pd.Series([v['etype'] for v in ev.values()]).value_counts().to_dict()
    R.eq('事件：各类型事件数（自算 = panel）', cnt, P.etype.value_counts().to_dict())
    bad = 0
    for r in P.itertuples(index=False):
        e = ev.get(r.event_id)
        if e is None:
            bad += 1
            continue
        bad += any([e['etype'] != r.etype, e['d'] != r.d, e['c'] != r.c, e['w_lo'] != r.w_lo, e['w_hi'] != r.w_hi, e['w14_lo'] != r.w14_lo,
                    e['wl_lo'] != r.wl_lo, e['wl_hi'] != r.wl_hi, (e['prev_lo'] or None) != (r.prev_lo if isinstance(r.prev_lo, str) else None)])
    R.eq('事件：类型、d、c、各窗口、上次披露期下限与自算不一致的事件数', 0, bad)
    ov = sum(not (D(e['c']) < D(e['w_lo']) <= D(e['w_hi']) < D(e['d']) - one) for e in ev.values())
    R.eq('时点：c < W 起点 ≤ W 终点 < d − 1（截止日、预测窗口、披露期互不重叠）不满足的事件数', 0, ov)
    ov2 = sum(e['prev_lo'] is not None and not (D(e['prev_lo']) <= D(e['c'])) for e in ev.values())
    R.eq('时点：上次披露期下限 d_prev − 1 ≤ c 不满足的事件数', 0, ov2)
    late = int(((P.sel_last_date.notna()) & (P.sel_last_date > P.c)).sum())
    R.eq('时点：入选研报晚于截止日 c 的事件数', 0, late)
    ok = P[P.mkt_status == 'ok']
    R.eq('时点：β 估计窗口最后一天不早于第 −1 天的事件数', 0, int((ok.est_last.notna() & (ok.est_last >= ok.date_m1)).sum()))
    R.add('时点：14 天窗口 [d − 15, d − 2] 与截止日之前的时段重叠（d − 15 ≤ c）的事件数（设计如此，记录）', '记录',
          sum(D(e['w14_lo']) <= D(e['c']) for e in ev.values()), True)
    return ev


# ---------------------------------------------------------------- 二 余弦分歧度
def cos_mean(vs):
    tot, n = 0.0, 0
    for i in range(len(vs)):
        for j in range(i + 1, len(vs)):
            a, b = vs[i], vs[j]
            tot += sum(p * q for p, q in zip(a, b)) / (math.sqrt(sum(p * p for p in a)) * math.sqrt(sum(q * q for q in b)))
            n += 1
    return tot / n


def check_cd(x, ev, P, R):
    by_code = {}
    for eid, e in ev.items():
        by_code.setdefault(eid[:6], []).append((eid, e))
    best = {}
    for r in x.itertuples(index=False):
        ct = (0,) if pd.isna(r.CREAT_TM) else (1, pd.Timestamp(r.CREAT_TM).value)
        sq = (0,) if pd.isna(r.SEQ) else (1, float(r.SEQ))
        key = (r.date, ct, sq, r.report_id)
        for eid, e in by_code.get(r.stock_code[:6], []):
            if r.date > e['c']:
                continue
            kinds = ['']
            if e['prev_lo'] is None or r.date >= e['prev_lo']:
                kinds.append('_PREV')
            if D(r.date) > D(e['c']) - dt.timedelta(days=105):
                kinds.append('_105')
            for k in kinds:
                kk = (eid, k, r.broker)
                if kk not in best or key > best[kk][0]:
                    best[kk] = (key, r)
    groups = {}
    for (eid, k, _), (_, r) in best.items():
        groups.setdefault((eid, k), []).append(r)
    tab = []
    for eid, c in zip(P.event_id, P.c):
        rec = {}
        for k in ('', '_PREV', '_105'):
            rs = groups.get((eid, k), [])
            ne = [r for r in rs if r.m > 0]
            vs = [[getattr(r, m) for m in MC] for r in ne]
            cm = cos_mean(vs) if len(vs) >= 3 else np.nan
            rec[f'n_sel{k}'] = len(rs)
            rec[f'n_sel_nonempty{k}'] = len(ne)
            rec[f'units_mean{k}'] = statistics.fmean([r.m for r in ne]) if ne else np.nan
            rec[f'AGE_MEAN{k}'] = statistics.fmean([(D(c) - D(r.date)).days for r in rs]) if rs else np.nan
            rec[f'LN_NB{k}'] = math.log(len(ne)) if ne else np.nan
            rec[f'LN_UNITS{k}'] = math.log(rec[f'units_mean{k}']) if ne else np.nan
            if k == '':
                rec['CD_B3'] = 1 - cm if len(vs) >= 3 else np.nan
                rec['CD_B5'] = 1 - cm if len(vs) >= 5 else np.nan
            else:
                rec['CD' + k] = 1 - cm if len(vs) >= 5 else np.nan
        tab.append(rec)
    mine = pd.DataFrame(tab)
    for c in mine.columns:
        R.cells(f'分歧度 {c} 全部事件重算', mine[c], P[c], tol=1e-12)
    return mine


# ---------------------------------------------------------------- 三 预测离散度
def check_afd(codes, ev, P, R):
    months = sorted({f'{y}-{m:02d}' for y, m in [(D(e['c']) - dt.timedelta(days=105)).timetuple()[:2] for e in ev.values()]}
                    | {f'{y}-{m:02d}' for y, m in [D(e['wl_hi']).timetuple()[:2] for e in ev.values()]})
    lo = min(months)
    hi = max(months)
    allm, y, m = [], int(lo[:4]), int(lo[5:])
    while f'{y}-{m:02d}' <= hi:
        allm.append(f'{y}-{m:02d}')
        m += 1
        if m > 12:
            y, m = y + 1, 1
    cols = ['IS_VLD', 'SEC_CD', 'ORG_CL', 'RPT_DT', 'CREAT_TM', 'SEQ', 'RPT_YR_T', 'EPS_T1', 'EPS_T2', 'EPS_T3']
    by_code = {}
    for eid, e in ev.items():
        by_code.setdefault(eid[:6], []).append((eid, e))
    spec = {'AFD': ('w', 2024, 2), 'AFD_B3': ('w', 2024, 3), 'AFD25': ('w', 2025, 2), 'AFD14': ('w14', 2024, 2), 'AFDL': ('wl', 2024, 2),
            'AFD_PRE': ('pre', 2024, 2)}
    best = {}
    for ym in allm:
        t = pq.read_table(EST_DIR / ym[:4] / f'{ym}.parquet', columns=cols).to_pydict()
        for i in range(len(t['IS_VLD'])):
            c = t['SEC_CD'][i]
            if t['IS_VLD'][i] != 1 or c not in codes:
                continue
            d = t['RPT_DT'][i].date() if hasattr(t['RPT_DT'][i], 'date') else t['RPT_DT'][i]
            key = (t['RPT_DT'][i], t['CREAT_TM'][i], t['SEQ'][i])
            for eid, e in by_code.get(c, []):
                for name, (wk, year, _) in spec.items():
                    k = year - t['RPT_YR_T'][i]
                    if k not in (1, 2, 3):
                        continue
                    v = t[f'EPS_T{k}'][i]
                    if v is None or (isinstance(v, float) and math.isnan(v)):
                        continue
                    if wk == 'pre':
                        inside = D(e['c']) - dt.timedelta(days=105) < d <= D(e['c'])
                    elif wk == 'w':
                        inside = D(e['w_lo']) <= d <= D(e['w_hi'])
                    elif wk == 'w14':
                        inside = D(e['w14_lo']) <= d <= D(e['w_hi'])
                    else:
                        inside = D(e['wl_lo']) <= d <= D(e['wl_hi'])
                    if inside:
                        kk = (eid, name, t['ORG_CL'][i])
                        if kk not in best or key >= best[kk][0]:
                            best[kk] = (key, float(v))
    vals = {}
    for (eid, name, _), (_, v) in best.items():
        vals.setdefault((eid, name), []).append(v)
    tab = []
    for eid in P.event_id:
        rec = {}
        for name, (_, _, minb) in spec.items():
            v = vals.get((eid, name), [])
            n = len(v)
            mean = statistics.fmean(v) if n else np.nan
            sd = statistics.stdev(v) if n >= 2 else np.nan
            rec[f'N_{name}'] = n
            rec[f'MEAN_{name}'] = mean
            rec[f'SDF_{name}'] = sd
            rec[name] = 100 * sd / abs(mean) if n >= minb and abs(mean) >= 0.10 else np.nan
        tab.append(rec)
    mine = pd.DataFrame(tab)
    for c in mine.columns:
        R.cells(f'预测离散度 {c} 全部事件从原始预测文件重算', mine[c], P[c])
    R.add('预测表：读入的原始文件', '记录', len(allm), True, '、'.join(allm))
    for name in spec:
        base = mine[name].dropna().to_numpy(float)
        q1, q99 = np.quantile(base, 0.01), np.quantile(base, 0.99)
        wv = np.where(mine[name].isna(), np.nan, np.clip(mine[name].to_numpy(float), q1, q99))
        R.cells(f'缩尾 {name}_W（有定义的 {len(base)} 个事件的 1%、99% 分位 {q1:.4g}、{q99:.4g}）', wv, P[f'{name}_W'])
    R.cells('LN_AFD = ln(1 + AFD)', np.log1p(mine.AFD.to_numpy(float)), P.LN_AFD)
    return mine


# ---------------------------------------------------------------- 四 市场变量
def check_market(codes, P, R):
    t = pq.read_table(DAILY, columns=['date', 'code', 'close', 'is_suspended', 'mkcap', 'money', 'volume'],
                      filters=[('date', '>=', '20221201'), ('date', '<=', '20250630')]).to_pandas()
    t = t[t.code.str[0].isin(['0', '3', '6'])]
    cal = np.array(sorted(t.date.unique()))
    t = t[t.code.isin(codes)]
    t = t[(~t.is_suspended.astype(bool)) & (t.close > 0) & t.mkcap.notna() & (t.mkcap > 0)].sort_values(['code', 'date'])
    F = pd.read_csv(FACTORS, dtype={'date': str}, encoding='utf-8-sig').set_index('date')
    R.close('因子：factors_daily.csv 的 RF 与 (1 + 1.5%)^(1/242) − 1', RF, float(F.RF.iloc[0]))
    by = {}
    for c, g in t.groupby('code'):
        close = g.close.to_numpy(float)
        ret = np.r_[np.nan, close[1:] / close[:-1] - 1]
        by[c] = dict(date=g.date.to_numpy(), ret=ret, money=g.money.to_numpy(float), volume=g.volume.to_numpy(float),
                     mkcap=g.mkcap.to_numpy(float), fac=F.reindex(g.date)[['MKT', 'SMB', 'HML']].to_numpy(float))
    rows = []
    for r in P.itertuples(index=False):
        s = by[r.code]
        rec = {}
        j = int(np.searchsorted(s['date'], r.c, 'right')) - 1
        rec['mkcap'] = s['mkcap'][j] if j >= 0 else np.nan
        i0 = int(np.searchsorted(s['date'], r.d, 'left'))
        first_mkt = int(np.searchsorted(cal, r.d, 'left'))
        gap = int(np.searchsorted(cal, s['date'][i0], 'left')) - first_mkt
        rec['day0'], rec['gap'] = s['date'][i0], gap
        rec['status'] = 'ok' if gap <= 5 else 'gap_gt5'
        if gap > 5:
            rows.append(rec)
            continue
        idx = [i for i in range(max(i0 - 250, 0), i0 - 10) if np.isfinite(s['ret'][i]) and np.isfinite(s['fac'][i]).all()]
        b1 = b3 = None
        if len(idx) >= 120:
            y = s['ret'][idx] - RF
            X1 = np.column_stack([np.ones(len(idx)), s['fac'][idx, 0]])
            X3 = np.column_stack([np.ones(len(idx)), s['fac'][idx]])
            b1 = np.linalg.solve(X1.T @ X1, X1.T @ y)
            b3 = np.linalg.solve(X3.T @ X3, X3.T @ y)
            e3 = y - X3 @ b3
            rec['BETA_CAPM'] = b1[1]
            rec['VOL_PRE'] = 100 * statistics.stdev(s['ret'][idx].tolist())
            rec['IVOL_PRE'] = 100 * math.sqrt(float(e3 @ e3) / (len(idx) - 4))
        n = len(s['date'])
        for tag, (a, b) in (('', (-1, 1)), ('_02', (0, 2))):
            w = list(range(i0 + a, i0 + b + 1))
            if b1 is not None and w[0] >= 0 and w[-1] < n and np.isfinite(s['ret'][w]).all():
                y = s['ret'][w] - RF
                rec[f'CAR_CAPM{tag}'] = 100 * float(np.sum(y - b1[1] * s['fac'][w, 0]))
                rec[f'CAR_FF3{tag}'] = 100 * float(np.sum(y - s['fac'][w] @ b3[1:]))
        for tag, (a, b) in (('', (-1, 1)), ('_04', (0, 4))):
            w = list(range(i0 + a, i0 + b + 1))
            if w[0] >= 0 and w[-1] < n and np.isfinite(s['ret'][w]).all():
                rec[f'VOL_E{tag}'] = 100 * math.sqrt(float(np.mean(s['ret'][w] ** 2)))
                if b3 is not None:
                    ar = s['ret'][w] - RF - s['fac'][w] @ b3[1:]
                    rec[f'IVOL_E{tag}'] = 100 * math.sqrt(float(np.mean(ar ** 2)))
        base = [i for i in range(max(i0 - 60, 0), i0 - 10) if s['money'][i] > 0 and s['volume'][i] > 0]
        for tag, (a, b) in (('', (-1, 1)), ('02', (0, 2))):
            w = list(range(i0 + a, i0 + b + 1))
            if len(base) >= 30 and w[0] >= 0 and w[-1] < n and all(s['money'][i] > 0 and s['volume'][i] > 0 for i in w):
                rec[f'AB_E{tag}'] = math.log(statistics.fmean(s['money'][w].tolist()) / statistics.fmean(s['money'][base].tolist()))
        rows.append(rec)
    mine = pd.DataFrame(rows)
    R.eq('市场：第 0 天与重算不一致的事件数', 0, int((mine.day0.to_numpy() != P.day0.to_numpy()).sum()))
    R.eq('市场：gap 与重算不一致的事件数', 0, int((mine.gap.to_numpy() != P.gap.to_numpy()).sum()))
    R.eq('市场：status 与重算不一致的事件数', 0, int((mine.status.to_numpy() != P.mkt_status.to_numpy()).sum()))
    R.add('市场：gap > 5 个交易日而不算市场变量的事件数', '记录', int((mine.status != 'ok').sum()), True,
          '、'.join(P.event_id[(mine.status != 'ok').to_numpy()]))
    for c in ['mkcap', 'BETA_CAPM', 'VOL_PRE', 'IVOL_PRE', 'CAR_CAPM', 'CAR_FF3', 'CAR_CAPM_02', 'CAR_FF3_02', 'VOL_E', 'IVOL_E', 'VOL_E_04',
              'IVOL_E_04', 'AB_E', 'AB_E02']:
        R.cells(f'市场变量 {c} 全部事件重算', mine[c] if c in mine else np.full(len(P), np.nan), P[c])
    for a, b in (('VOL_E', 'LN_VOL_E'), ('IVOL_E', 'LN_IVOL_E'), ('VOL_E_04', 'LN_VOL_E04'), ('IVOL_E_04', 'LN_IVOL_E04'),
                 ('VOL_PRE', 'LN_VOL_PRE'), ('IVOL_PRE', 'LN_IVOL_PRE'), ('mkcap', 'LN_MKCAP')):
        v = mine[a].astype(float)
        R.cells(f'{b} = ln({a})（{a} ≤ 0 记缺失）', np.log(v.where(v > 0)), P[b])
    return mine


# ---------------------------------------------------------------- 五 回归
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
    return dict(n=n, G=G, n_single=n0 - n, r2=r2, adj_r2=1 - (1 - r2) * (n - 1) / (n - k), terms=terms)


def reg_list():
    specs = {1: (['etype'], False), 2: (['etype'], True), 3: (['etype', 'sw'], True), 4: (['stock_code', 'etype'], True)}
    ctrl_of = {'CD_B5': CTRL, 'CD_B3': CTRL, 'CD_PREV': ['LN_MKCAP', 'LN_NB_PREV', 'LN_UNITS_PREV', 'AGE_MEAN_PREV'],
               'CD_105': ['LN_MKCAP', 'LN_NB_105', 'LN_UNITS_105', 'AGE_MEAN_105']}
    gen = [('B3', 'CD_B3', None, [], False), ('PREV', 'CD_PREV', None, [], False), ('L105', 'CD_105', None, [], False),
           ('no_annual', 'CD_B5', None, [], True)]
    spc = {'AFD_W': [('minb3', 'CD_B5', 'AFD_B3_W', [], False), ('ln', 'CD_B5', 'LN_AFD', [], False), ('raw', 'CD_B5', 'AFD', [], False),
                     ('fy2025', 'CD_B5', 'AFD25_W', [], False), ('w14', 'CD_B5', 'AFD14_W', [], False), ('wlit', 'CD_B5', 'AFDL_W', [], False),
                     ('add_pre', 'CD_B5', None, ['AFD_PRE_W'], False)],
           'CAR_CAPM': [('win', 'CD_B5', 'CAR_CAPM_02', [], False)], 'CAR_FF3': [('win', 'CD_B5', 'CAR_FF3_02', [], False)],
           'LN_VOL_E': [('win', 'CD_B5', 'LN_VOL_E04', [], False), ('add_pre', 'CD_B5', None, ['LN_VOL_PRE'], False)],
           'LN_IVOL_E': [('win', 'CD_B5', 'LN_IVOL_E04', [], False), ('add_pre', 'CD_B5', None, ['LN_IVOL_PRE'], False)],
           'AB_E': [('win', 'CD_B5', 'AB_E02', [], False)]}
    out = []
    for yb in ['AFD_W', 'CAR_CAPM', 'CAR_FF3', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E']:
        for no, (fe, hc) in specs.items():
            out.append((yb, 'main', no, yb, 'CD_B5', CTRL if hc else [], fe, False))
        for key, x, y, add, drop in gen + spc[yb]:
            for no in (3, 4):
                out.append((yb, key, no, y or yb, x, ctrl_of[x] + add, specs[no][0], drop))
    return out


def check_regs(P, reg, terms, R):
    lst = reg_list()
    R.eq('回归：reg.csv 的回归个数 = 自己列出的个数', len(lst), len(reg))
    worst = dict(coef=0.0, se=0.0)
    n_bad_core = n_bad_terms = n_bad_meta = 0
    bad_terms = []
    for yb, cs, no, y, x, ctrl, fe, drop in lst:
        r = reg[(reg.y_group == yb) & (reg.case == cs) & (reg.spec == no)]
        if len(r) != 1:
            n_bad_meta += 1
            continue
        r = r.iloc[0]
        n_bad_meta += not (r.y == y and r.x == x and r.controls_list == ('+'.join(ctrl) or '无') and r.fe_list == '+'.join(fe)
                           and int(r.drop_annual) == int(drop))
        d = P[~P.etype.isin(['年报', '年报和一季报合并'])] if drop else P
        m = my_reg(d, y, x, ctrl, fe)
        c = m['terms'][x]
        ok = (m['n'] == r.n and m['G'] == r.n_clusters and m['n_single'] == r.n_singletons)
        for k, tol in (('coef', TOL_REG), ('se', TOL_REG), ('t', TOL_REG), ('p', 1e-6)):
            rel = abs(c[k] - r[k]) / max(1.0, abs(c[k]))
            ok &= rel <= tol
            if k in worst:
                worst[k] = max(worst[k], rel)
        ok &= abs(m['r2'] - r.r2) <= TOL_REG and abs(m['adj_r2'] - r.adj_r2) <= TOL_REG
        n_bad_core += not ok
        if cs == 'main' and no == 1:
            R.close(f'回归 {yb} 设定①：CD 系数（numpy 直接重算）', c['coef'], r.coef, TOL_REG)
            R.close(f'回归 {yb} 设定①：CD 聚类标准误', c['se'], r.se, TOL_REG)
            R.eq(f'回归 {yb} 设定①：观测数 / 聚类数 / 单例数', (int(m['n']), int(m['G']), int(m['n_single'])),
                 (int(r.n), int(r.n_clusters), int(r.n_singletons)))
        tt = terms[(terms.y_group == yb) & (terms.case == cs) & (terms.spec == no)].set_index('term')
        for nm, v in m['terms'].items():
            if nm not in tt.index:
                n_bad_terms += 1
                continue
            q = tt.loc[nm]
            rc = abs(v['coef'] - q.coef) / max(1.0, abs(v['coef']))
            rs = abs(v['se'] - q.se) / max(1.0, abs(v['se']))
            worst['coef'], worst['se'] = max(worst['coef'], rc), max(worst['se'], rs)
            if not (rc <= TOL_TERMS and rs <= TOL_TERMS):
                n_bad_terms += 1
                bad_terms.append(f'{yb}/{cs}/{no}/{nm}: 系数相对差 {rc:.2e}，标准误相对差 {rs:.2e}')
        n_bad_terms += len(set(tt.index) - set(m['terms']))
    R.eq('回归：设定口径（y、x、控制变量、固定效应、是否去年报类）与自己列出的不一致的回归数', 0, n_bad_meta)
    R.eq(f'回归：全部 {len(lst)} 个回归的核心变量（系数、标准误、t、p、n、聚类数、单例数、R²、调整 R²）不一致的个数', 0, n_bad_core)
    R.eq('回归：reg_terms.csv 全部系数（含每个控制变量）的系数和标准误不一致的项数', 0, n_bad_terms,
         f'最大相对差：系数 {worst["coef"]:.2e}，标准误 {worst["se"]:.2e}' + ('；不一致：' + '；'.join(bad_terms) if bad_terms else ''))


# ---------------------------------------------------------------- 主程序
def main(out=None):
    out = OUT if out is None else out
    R = Res()
    P = pd.read_parquet(out / 'panel.parquet')
    reg = pd.read_csv(out / 'reg.csv', encoding='utf-8-sig')
    terms = pd.read_csv(out / 'reg_terms.csv', encoding='utf-8-sig')
    x = pd.read_parquet(REPORTS)
    codes = set(x.stock_code.str[:6])
    R.eq('样本：研报篇数、公司数', (17748, 326), (len(x), len(codes)))
    ev = events(codes, P, x, R)
    check_cd(x, ev, P, R)
    check_afd(codes, ev, P, R)
    check_market(codes, P, R)
    R.cells('LN_NB = ln(n_sel_nonempty)', np.log(P.n_sel_nonempty.astype(float).where(P.n_sel_nonempty > 0)), P.LN_NB)
    miss = sorted(set(P.code[P.sw.isna()]))
    R.add('行业 sw 缺失的事件数（记录；这些事件不进设定③）', '记录', int(P.sw.isna().sum()), True, f'公司 {miss}')
    check_regs(P, reg, terms, R)
    st = pd.read_csv(out / 'sample_steps.csv', encoding='utf-8-sig')
    for yb in ['AFD_W', 'CAR_CAPM', 'CAR_FF3', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E']:
        for no in (1, 2, 3, 4):
            row = st[st.step == f'11 {yb} 设定{"①②③④"[no - 1]} 回归样本']
            n_reg = int(reg[(reg.y_group == yb) & (reg.case == 'main') & (reg.spec == no)].n.iloc[0])
            R.eq(f'样本步骤：{yb} 设定{no} 的合计 = reg.csv 的 n = panel 标记数', (n_reg, n_reg), (int(row['合计'].iloc[0]), int(P[f'in_{yb}_spec{no}'].sum())))
    df = pd.DataFrame(R.rows)
    df['expected'] = df.expected.astype(str)
    df['actual'] = df.actual.astype(str)
    df.to_csv(out / 'selfcheck.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    summ = dict(n_items=len(df), n_ok=int(df.ok.sum()), all_ok=bool(df.ok.all()), failed=df[~df.ok].item.tolist(),
                tolerance=dict(float=TOL, regression=TOL_REG, terms=TOL_TERMS, p_value=1e-6))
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
