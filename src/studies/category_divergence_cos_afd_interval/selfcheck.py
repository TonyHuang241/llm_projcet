"""category_divergence_cos_afd_interval 的独立自检（不 import 本研究和任何 category_divergence* 研究的计算代码，也不用 src.ols；只读原始文件和本研究的
输出，用另一种写法重算后逐格比对；主流程最后自动调用，也可单独运行）。

  一  披露日：四个报告期 × 326 家公司齐全、无重复；披露日晚于报告期末；不晚于法定截止日（晚于的逐个列出）；年报 ≤ 一季报 < 中报 < 三季报 ≤ 2024-12-31。
  二  区间：用 datetime.date 重新切区间，与 panel 的 start、end、days 逐格比对；P0–P3 首尾相接、互不重叠、覆盖 2024 全年；P1a ∪ P1b = P1；
      每篇样本研报恰好落入 P0–P3 中的一个（因而至多落入一个主口径区间 P1–P3）。
  三  余弦分歧度：逐篇研报用纯 Python 分到区间，每家券商按 (日期, CREAT_TM, SEQ, report_id)（缺失排最前）取最大的一份，math 逐对算余弦，
      重算全部公司区间的 n_sel、n_sel_nonempty、units_mean、AGE_MEAN、COS、CD_B3、CD_B5。
  四  预测离散度：pyarrow 直接读原始预测文件 2024-01 至 2024-12，逐行判断（IS_VLD == 1、样本公司、发布日在区间内、RPT_YR_T + k = 目标年度、EPS 非缺失），
      每家券商（ORG_CL）按 (发布日, CREAT_TM, SEQ) 取最大的一条，statistics 算 N、均值、标准差、AFD（2024、2025 财年；至少 3 家的版本）；
      同一批研报（三 的入选研报本篇 F）；日行情另读，算总市值、未复权收盘价（close ÷ adj_factor）和除以股价的离散度。
  五  变量构造：缩尾分位（numpy.quantile）与 clip、ln(1 + AFD)、LN_* 控制变量、*_NEXT 与下一区间行的值。
  六  回归：自己列出全部回归（表甲、表乙的设定①–④ 和稳健性 1–12 的设定③、④），numpy 建虚拟变量矩阵、反复剔除单例、CD 在样本内标准化、
      numpy.linalg.lstsq 最小二乘，CR1 聚类标准误（K = 设计矩阵的秩），与 reg.csv（核心变量）和 reg_terms.csv（全部系数）比对。
  容差：计数类和日期要求完全相同；浮点数相对误差 ≤ 1e-9（max(1, |值|) 为分母）；回归系数和标准误相对误差 ≤ 1e-7（两种最小二乘解法的数值误差）。

    python -m src.studies.category_divergence_cos_afd_interval.selfcheck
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

OUT = OUTPUT_DIR / 'studies' / 'category_divergence_cos_afd_interval' / 'hs300_full_v3'
REPORTS = OUTPUT_DIR / 'studies' / 'category_divergence_monthly' / 'hs300_full_v3' / 'reports.parquet'
FIN = 'data/market_data/financial_data.parquet'
TOL = 1e-9
TOL_REG = 1e-7
MC = ['m_REV', 'm_COST', 'm_EXP', 'm_EARN', 'm_VAL']
BASE = ['LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']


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
        """两列逐格比较（两边都缺失算相同）：expected = 0 个不一致格，actual = 不一致格数。"""
        a = np.asarray(pd.to_numeric(pd.Series(mine), errors='coerce'), float)
        b = np.asarray(pd.to_numeric(pd.Series(out), errors='coerce'), float)
        both_nan = np.isnan(a) & np.isnan(b)
        okv = both_nan | (np.isfinite(a) & np.isfinite(b) & (np.abs(a - b) <= tol * np.maximum(1.0, np.abs(a))))
        bad = int((~okv).sum())
        md = float(np.nanmax(np.abs(a - b))) if np.isfinite(a - b).any() else 0.0
        self.add(f'{item}：不一致格数（共 {len(a)} 格，其中有值 {int(np.isfinite(a).sum())} 格；最大绝对差 {md:.3g}）', 0, bad, bad == 0, note)


# ---------------------------------------------------------------- 一 披露日、二 区间
def disclosures(codes, R):
    t = pq.read_table(FIN, columns=['code', 'report_date', 'date']).to_pandas()
    per = {'A': '20231231', 'Q1': '20240331', 'H': '20240630', 'Q3': '20240930'}
    ddl = {'A': '20240430', 'Q1': '20240430', 'H': '20240831', 'Q3': '20241031'}
    t = t[t.code.isin(codes) & t.report_date.isin(per.values())]
    R.eq('披露日：四个报告期 × 公司无重复行（重复行数）', 0, int(t.duplicated(['code', 'report_date']).sum()))
    R.eq('披露日：四个报告期 × 公司齐全（行数）', 4 * len(codes), len(t))
    w = {}
    for r in t.itertuples(index=False):
        w.setdefault(r.code, {})[{v: k for k, v in per.items()}[r.report_date]] = r.date
    for k, p in per.items():
        ds = [w[c][k] for c in codes]
        R.eq(f'披露日 {k}（{p}）：不晚于报告期末的个数', 0, sum(d <= p for d in ds))
        late = sorted((c, w[c][k]) for c in codes if w[c][k] > ddl[k])
        R.add(f'披露日 {k}（{p}）：晚于法定截止日 {ddl[k]} 的个数', '只允许 688981（中芯国际，红筹、按港股节奏披露）', len(late),
              all(c == '688981' for c, _ in late), '; '.join(f'{c}:{d}' for c, d in late))
    R.eq('披露日：年报 > 2024-01-01、年报 ≤ 一季报 < 中报 < 三季报 ≤ 2024-12-31 的公司数', len(codes),
         sum(w[c]['A'] > '20240101' and w[c]['A'] <= w[c]['Q1'] < w[c]['H'] < w[c]['Q3'] <= '20241231' for c in codes))
    R.add('披露日：一季报与年报同日披露的公司数（这些公司没有 P1a）', '记录', sum(w[c]['Q1'] == w[c]['A'] for c in codes), True)
    return w


def intervals(w):
    one = dt.timedelta(days=1)
    iv = {}
    for c, x in w.items():
        a, q1, h, q3 = D(x['A']), D(x['Q1']), D(x['H']), D(x['Q3'])
        b = {'P0': (dt.date(2024, 1, 1), a - one), 'P1': (a, h - one), 'P2': (h, q3 - one), 'P3': (q3, dt.date(2024, 12, 31)),
             'P1b': (q1 if q1 > a else a, h - one)}
        if q1 > a:
            b['P1a'] = (a, q1 - one)
        iv[c] = b
    return iv


def check_intervals(iv, P, x, R):
    keys = list(zip(P.code, P.period))
    mine = {(c, p) for c in iv for p in iv[c]}
    R.eq(f'区间：panel 的公司区间（{len(keys)} 行）与自算（{len(mine)} 个）的差异个数（对称差）', 0, len(mine ^ set(keys)) + len(keys) - len(set(keys)))
    bad = sum(S(iv[c][p][0]) != s or S(iv[c][p][1]) != e or (iv[c][p][1] - iv[c][p][0]).days + 1 != n
              for c, p, s, e, n in zip(P.code, P.period, P.start, P.end, P.days))
    R.eq('区间：start、end、days 与自算不一致的行数', 0, bad)
    one = dt.timedelta(days=1)
    n_bad = 0
    for c, b in iv.items():
        seq = [b['P0'], b['P1'], b['P2'], b['P3']]
        ok = seq[0][0] == dt.date(2024, 1, 1) and seq[-1][1] == dt.date(2024, 12, 31) and all(s <= e for s, e in seq)
        ok &= all(seq[i][1] + one == seq[i + 1][0] for i in range(3))
        if 'P1a' in b:
            ok &= b['P1a'][0] == b['P1'][0] and b['P1a'][1] + one == b['P1b'][0] and b['P1b'][1] == b['P1'][1] and b['P1a'][0] <= b['P1a'][1]
        else:
            ok &= b['P1b'] == b['P1']
        n_bad += not ok
    R.eq('区间：P0–P3 首尾相接、互不重叠、覆盖 2024 全年，P1a ∪ P1b = P1（不满足的公司数）', 0, n_bad)
    cnt = []
    for c, d in zip(x.stock_code.str[:6], x.date):
        dd = D(d)
        cnt.append(sum(s <= dd <= e for p, (s, e) in iv[c].items() if p in ('P0', 'P1', 'P2', 'P3')))
    cnt = np.array(cnt)
    R.eq('区间：落入 P0–P3 恰好一个区间的研报数', len(x), int((cnt == 1).sum()))
    main = np.array([sum(s <= D(d) <= e for p, (s, e) in iv[c].items() if p in ('P1', 'P2', 'P3'))
                     for c, d in zip(x.stock_code.str[:6], x.date)])
    R.eq('区间：落入不止一个主口径区间（P1–P3）的研报数', 0, int((main > 1).sum()))


# ---------------------------------------------------------------- 三 余弦分歧度
def select(x, iv):
    best = {}
    for r in x.itertuples(index=False):
        c = r.stock_code[:6]
        d = D(r.date)
        ct = (0,) if pd.isna(r.CREAT_TM) else (1, pd.Timestamp(r.CREAT_TM).value)
        sq = (0,) if pd.isna(r.SEQ) else (1, float(r.SEQ))
        key = (r.date, ct, sq, r.report_id)
        for p, (s, e) in iv[c].items():
            if s <= d <= e:
                k = (r.stock_code, p, r.broker)
                if k not in best or key > best[k][0]:
                    best[k] = (key, r)
    groups = {}
    for (sc, p, _), (_, r) in best.items():
        groups.setdefault((sc, p), []).append(r)
    return groups


def cos_mean(vs):
    tot, n = 0.0, 0
    for i in range(len(vs)):
        for j in range(i + 1, len(vs)):
            a, b = vs[i], vs[j]
            tot += sum(p * q for p, q in zip(a, b)) / (math.sqrt(sum(p * p for p in a)) * math.sqrt(sum(q * q for q in b)))
            n += 1
    return tot / n


def check_cd(groups, iv, P, R):
    rec = {}
    for (sc, p), rs in groups.items():
        end = iv[sc[:6]][p][1]
        ne = [r for r in rs if r.m > 0]
        vs = [[getattr(r, m) for m in MC] for r in ne]
        cm = cos_mean(vs) if len(vs) >= 3 else np.nan
        rec[(sc, p)] = dict(n_sel=len(rs), n_sel_nonempty=len(ne), units_mean=statistics.fmean([r.m for r in ne]) if ne else np.nan,
                            AGE_MEAN=statistics.fmean([(end - D(r.date)).days for r in rs]), COS=cm, CD_B3=1 - cm if len(vs) >= 3 else np.nan,
                            CD_B5=1 - cm if len(vs) >= 5 else np.nan)
    empty = dict(n_sel=0, n_sel_nonempty=0, units_mean=np.nan, AGE_MEAN=np.nan, COS=np.nan, CD_B3=np.nan, CD_B5=np.nan)
    mine = pd.DataFrame([rec.get((sc, p), empty) for sc, p in zip(P.stock_code, P.period)])
    for c in ['n_sel', 'n_sel_nonempty', 'units_mean', 'AGE_MEAN', 'COS', 'CD_B3', 'CD_B5']:
        R.cells(f'分歧度 {c} 全部公司区间重算', mine[c], P[c], tol=1e-12)
    b5 = {p: int(mine[(P.period == p).to_numpy()].CD_B5.notna().sum()) for p in ['P0', 'P1', 'P2', 'P3', 'P1a', 'P1b']}
    R.add('分歧度：CD_B5 有定义的公司数（P0、P1、P2、P3、P1a、P1b；用户粗算 74、290、241、209、167、239）', '记录',
          '、'.join(str(b5[p]) for p in b5), True, 'P1a 差 1 家（601211.SH）：国泰君安对其 2024-04-29 有两篇，按 CREAT_TM 取后一篇（图非空），按 report_id 则取图为空的一篇')
    return mine


# ---------------------------------------------------------------- 四 预测离散度、行情
def est_rows(codes):
    cols = ['IS_VLD', 'SEC_CD', 'ORG_CL', 'RPT_DT', 'CREAT_TM', 'SEQ', 'RPT_YR_T', 'EPS_T1', 'EPS_T2', 'EPS_T3']
    rows = []
    files = []
    for m in range(1, 13):
        f = EST_DIR / '2024' / f'2024-{m:02d}.parquet'
        t = pq.read_table(f, columns=cols).to_pydict()
        files.append(f.name)
        for i in range(len(t['IS_VLD'])):
            if t['IS_VLD'][i] == 1 and t['SEC_CD'][i] in codes:
                rows.append({k: t[k][i] for k in cols})
    return rows, files


def stats_of(vals, minb, cut=True):
    n = len(vals)
    mean = statistics.fmean(vals) if n else np.nan
    sd = statistics.stdev(vals) if n >= 2 else np.nan
    ok = n >= minb and (abs(mean) >= 0.10 if cut else True)
    return n, mean, sd, (100 * sd / abs(mean) if ok else np.nan)


def check_afd(rows, iv, P, R):
    out = {}
    for year in (2024, 2025):
        best = {}
        for r in rows:
            k = year - r['RPT_YR_T']
            if k not in (1, 2, 3):
                continue
            v = r[f'EPS_T{k}']
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            d = r['RPT_DT'].date() if hasattr(r['RPT_DT'], 'date') else r['RPT_DT']
            key = (r['RPT_DT'], r['CREAT_TM'], r['SEQ'])
            for p, (s, e) in iv[r['SEC_CD']].items():
                if s <= d <= e:
                    kk = (r['SEC_CD'], p, r['ORG_CL'])
                    if kk not in best or key >= best[kk][0]:
                        best[kk] = (key, float(v))
        vals = {}
        for (c, p, _), (_, v) in best.items():
            vals.setdefault((c, p), []).append(v)
        out[year] = vals
    tab = []
    for c, p in zip(P.code, P.period):
        v24, v25 = out[2024].get((c, p), []), out[2025].get((c, p), [])
        n, m, s, a = stats_of(v24, 2)
        n5, m5, s5, a5 = stats_of(v25, 2)
        tab.append(dict(N24=n, MEAN24=m, SDF24=s, AFD24=a, N25=n5, MEAN25=m5, SDF25=s5, AFD25=a5, AFD24B3=stats_of(v24, 3)[3]))
    mine = pd.DataFrame(tab)
    for col in mine.columns:
        R.cells(f'预测离散度 {col} 全部公司区间从原始预测文件重算', mine[col], P[col])
    return mine


def check_same_batch(groups, P, R):
    tab = []
    for sc, p in zip(P.stock_code, P.period):
        f = [float(r.F) for r in groups.get((sc, p), []) if not pd.isna(r.F)]
        n, m, s, a = stats_of(f, 2)
        tab.append(dict(NSB24=n if n else np.nan, MEANSB24=m, SDFSB24=s, SB24=a))
    mine = pd.DataFrame(tab)
    out_n = P.NSB24.where(P.NSB24 > 0)
    R.cells('同一批研报 NSB24 重算（0 记缺失）', mine.NSB24, out_n)
    for col in ('MEANSB24', 'SDFSB24', 'SB24'):
        R.cells(f'同一批研报 {col} 重算', mine[col], P[col])


def check_market(P, R):
    codes = sorted(set(P.code))
    t = pq.read_table(DAILY, columns=['date', 'code', 'close', 'is_suspended', 'mkcap', 'adj_factor'],
                      filters=[('date', '>=', '20231201'), ('date', '<=', '20241231'), ('code', 'in', codes)]).to_pandas()
    t = t[(~t.is_suspended.astype(bool)) & (t.close > 0) & t.mkcap.notna() & (t.mkcap > 0)]
    by = {}
    for r in t.sort_values(['code', 'date']).itertuples(index=False):
        by.setdefault(r.code, []).append((r.date, r.mkcap, r.close / r.adj_factor))
    mk, pr, md = [], [], []
    for c, e in zip(P.code, P.end):
        last = None
        for row in by.get(c, []):
            if row[0] <= e:
                last = row
        mk.append(last[1] if last else np.nan)
        pr.append(last[2] if last else np.nan)
        md.append(last[0] if last else None)
    R.cells('总市值 mkcap 重算', mk, P.mkcap)
    R.eq('总市值取值日 mkcap_date 与重算不一致的行数', 0, int(sum(a != b for a, b in zip(md, P.mkcap_date))))
    R.cells('未复权收盘价 PRICE = close ÷ adj_factor 重算', pr, P.PRICE)
    pr = np.array(pr)
    afdp = np.where((P.N24 >= 2) & P.SDF24.notna() & (pr > 0), 100 * P.SDF24.to_numpy(float) / pr, np.nan)
    R.cells('除以股价的离散度 AFDP24 重算', afdp, P.AFDP24)
    ex = t[(t.code == '600519') & (t.date == '20241231')]
    if len(ex):
        R.add('行情 close 为后复权价：600519 在 2024-12-31 的 close ÷ adj_factor（应为当日实际收盘价 1524 元）', 1524.0,
              float(ex.close.iloc[0] / ex.adj_factor.iloc[0]), abs(float(ex.close.iloc[0] / ex.adj_factor.iloc[0]) - 1524.0) < 0.01,
              f'close = {float(ex.close.iloc[0]):.2f}')


# ---------------------------------------------------------------- 五 变量构造
def check_vars(P, R):
    m = P.period.isin(['P1', 'P2', 'P3']).to_numpy()
    for v in ('AFD24', 'AFD25', 'AFD24B3', 'AFDP24', 'SB24'):
        base = P.loc[m, v].dropna().to_numpy(float)
        lo, hi = np.quantile(base, 0.01), np.quantile(base, 0.99)
        w = np.where(P[v].isna(), np.nan, np.minimum(np.maximum(P[v].to_numpy(float), lo), hi))
        R.cells(f'缩尾 {v}_W（P1–P3 合并的 1%、99% 分位 {lo:.4g}、{hi:.4g}）', w, P[f'{v}_W'])
    R.cells('LN_AFD24 = ln(1 + AFD24)', np.log1p(P.AFD24.to_numpy(float)), P.LN_AFD24)
    R.cells('LN_AFD25 = ln(1 + AFD25)', np.log1p(P.AFD25.to_numpy(float)), P.LN_AFD25)
    R.cells('LN_MKCAP = ln(mkcap)', np.log(P.mkcap.to_numpy(float)), P.LN_MKCAP)
    R.cells('LN_NB = ln(n_sel_nonempty)', np.log(P.n_sel_nonempty.astype(float).where(P.n_sel_nonempty > 0)), P.LN_NB)
    R.cells('LN_UNITS = ln(units_mean)', np.log(P.units_mean.astype(float)), P.LN_UNITS)
    R.cells('LN_LEN = ln(days)', np.log(P.days.astype(float)), P.LN_LEN)
    nxt = {'P0': 'P1', 'P1': 'P2', 'P2': 'P3', 'P1a': 'P1b', 'P1b': 'P2'}
    idx = {(s, p): i for i, (s, p) in enumerate(zip(P.stock_code, P.period))}
    for v in ('AFD24_W', 'AFD25_W', 'AFD24', 'LN_AFD24', 'AFDP24_W', 'AFD24B3_W', 'SB24_W'):
        col = P[v].to_numpy(float)
        mine = [col[idx[(s, nxt[p])]] if p in nxt and (s, nxt[p]) in idx else np.nan for s, p in zip(P.stock_code, P.period)]
        R.cells(f'{v}_NEXT = 下一区间行的 {v}', mine, P[f'{v}_NEXT'])
    miss = sorted(set(P.code[P.sw.isna()]))
    R.add('行业 sw 缺失的公司区间数（记录；这些行不进设定③）', '记录', int(P.sw.isna().sum()), True,
          f'公司 {miss}；其中 CD_B5 有定义的公司区间 {int((P.sw.isna() & P.CD_B5.notna()).sum())} 个')


# ---------------------------------------------------------------- 六 回归
def t_p(t, df):
    if not np.isfinite(t) or df < 1:
        return np.nan
    return float(mpmath.betainc(df / 2, 0.5, 0, df / (df + t * t), regularized=True))


def my_reg(d, y, x, ctrl, fe):
    s = d[list(dict.fromkeys([y, x] + ctrl + fe + ['stock_code']))].dropna()
    n0 = len(s)
    while True:  # 反复剔除任一固定效应里只有一个观测的组
        keep = np.ones(len(s), bool)
        for f in fe:
            keep &= s[f].map(s[f].value_counts()).to_numpy() > 1
        if keep.all():
            break
        s = s[keep]
    xs = (s[x] - s[x].mean()) / s[x].std(ddof=1)
    cols = [np.ones(len(s)), xs.to_numpy(float)] + [s[c].to_numpy(float) for c in ctrl]
    for f in fe:
        levels = sorted(s[f].astype(str).unique())
        for lv in levels[1:]:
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
    V = bread @ meat @ bread * G / (G - 1) * (n - 1) / (n - k)
    se = np.sqrt(np.diag(V))
    r2 = 1 - (e @ e) / ((yv - yv.mean()) @ (yv - yv.mean()))
    names = [x] + ctrl
    terms = {nm: dict(coef=b[i + 1], se=se[i + 1], t=b[i + 1] / se[i + 1], p=t_p(b[i + 1] / se[i + 1], G - 1)) for i, nm in enumerate(names)}
    return dict(n=n, G=G, n_single=n0 - n, r2=r2, adj_r2=1 - (1 - r2) * (n - 1) / (n - k), terms=terms)


def reg_list():
    """自己列出的全部回归：(表, case, spec, 区间, 被解释变量, 解释变量, 控制变量, 固定效应)。"""
    specs = {1: (['period'], []), 2: (['period'], BASE), 3: (['period', 'sw'], BASE), 4: (['stock_code', 'period'], BASE)}
    per = {'A': ['P1', 'P2'], 'B': ['P1', 'P2', 'P3']}
    per4 = {'A': ['P1a', 'P1b', 'P2'], 'B': ['P1a', 'P1b', 'P2', 'P3']}
    yb = {'B3': 'AFD24_W', 'fy2025': 'AFD25_W', 'ln': 'LN_AFD24', 'raw': 'AFD24', 'price': 'AFDP24_W', 'minb3': 'AFD24B3_W', 'same': 'SB24_W'}
    out = []
    for tb in ('A', 'B'):
        Y = (lambda v: v + '_NEXT') if tb == 'A' else (lambda v: v)
        for no, (fe, ctrl) in specs.items():
            out.append((tb, 'main', no, per[tb], Y('AFD24_W'), 'CD_B5', ctrl, fe))
        cases = ['B3', 'fy2025', 'ln', 'raw', 'price', 'minb3', 'same', 'no_ctrl', 'add_len', 'four'] + (['add_afd_cur', 'add_p0'] if tb == 'A' else [])
        for cs in cases:
            for no in (3, 4):
                fe, ctrl = specs[no]
                ps, y, x = per[tb], Y(yb.get(cs, 'AFD24_W')), 'CD_B3' if cs == 'B3' else 'CD_B5'
                if cs == 'no_ctrl':
                    ctrl = []
                elif cs == 'add_len':
                    ctrl = ctrl + ['LN_LEN']
                elif cs == 'add_afd_cur':
                    ctrl = ctrl + ['AFD24_W']
                elif cs == 'four':
                    ps = per4[tb]
                elif cs == 'add_p0':
                    ps = ['P0', 'P1', 'P2']
                out.append((tb, cs, no, ps, y, x, ctrl, fe))
    return out


def check_regs(P, reg, terms, R):
    lst = reg_list()
    R.eq('回归：reg.csv 的回归个数 = 自己列出的个数', len(lst), len(reg))
    worst = dict(coef=0.0, se=0.0)
    n_bad_core = n_bad_terms = n_bad_meta = 0
    for tb, cs, no, ps, y, x, ctrl, fe in lst:
        r = reg[(reg.table == tb) & (reg.case == cs) & (reg.spec == no)]
        if len(r) != 1:
            n_bad_meta += 1
            continue
        r = r.iloc[0]
        meta_ok = (r.y == y and r.x == x and r.controls_list == ('+'.join(ctrl) or '无') and r.fe_list == '+'.join(fe)
                   and r.periods == '+'.join(ps))
        n_bad_meta += not meta_ok
        m = my_reg(P[P.period.isin(ps)], y, x, ctrl, fe)
        tag = f'表{"甲" if tb == "A" else "乙"} {cs} 设定{no}'
        c = m['terms'][x]
        ok = (m['n'] == r.n and m['G'] == r.n_clusters and m['n_single'] == r.n_singletons)
        for k, tol in (('coef', TOL_REG), ('se', TOL_REG), ('t', TOL_REG), ('p', 1e-6)):
            rel = abs(c[k] - r[k]) / max(1.0, abs(c[k]))
            ok &= rel <= tol
            if k in worst:
                worst[k] = max(worst[k], rel)
        ok &= abs(m['r2'] - r.r2) <= TOL_REG and abs(m['adj_r2'] - r.adj_r2) <= TOL_REG
        n_bad_core += not ok
        if no in (3, 4) and cs == 'main':
            R.close(f'回归 {tag}：CD 系数', c['coef'], r.coef, TOL_REG)
            R.close(f'回归 {tag}：CD 聚类标准误', c['se'], r.se, TOL_REG)
            R.eq(f'回归 {tag}：观测数 / 公司数 / 单例数', (int(m['n']), int(m['G']), int(m['n_single'])), (int(r.n), int(r.n_clusters), int(r.n_singletons)))
        tt = terms[(terms.table == tb) & (terms.case == cs) & (terms.spec == no)].set_index('term')
        for nm, v in m['terms'].items():
            if nm not in tt.index:
                n_bad_terms += 1
                continue
            q = tt.loc[nm]
            rel_c = abs(v['coef'] - q.coef) / max(1.0, abs(v['coef']))
            rel_s = abs(v['se'] - q.se) / max(1.0, abs(v['se']))
            worst['coef'] = max(worst['coef'], rel_c)
            worst['se'] = max(worst['se'], rel_s)
            n_bad_terms += not (rel_c <= TOL_REG and rel_s <= TOL_REG)
        n_bad_terms += len(set(tt.index) - set(m['terms']))
    R.eq('回归：设定口径（y、x、控制变量、固定效应、区间）与自己列出的不一致的回归数', 0, n_bad_meta)
    R.eq(f'回归：全部 {len(lst)} 个回归的核心变量（系数、标准误、t、p、n、聚类数、单例数、R²、调整 R²）不一致的个数', 0, n_bad_core)
    R.eq('回归：reg_terms.csv 全部系数（含每个控制变量）的系数和标准误不一致的项数', 0, n_bad_terms,
         f'最大相对差：系数 {worst["coef"]:.2e}，标准误 {worst["se"]:.2e}')


# ---------------------------------------------------------------- 主程序
def main(out=None):
    out = OUT if out is None else out
    R = Res()
    P = pd.read_parquet(out / 'panel.parquet')
    reg = pd.read_csv(out / 'reg.csv', encoding='utf-8-sig')
    terms = pd.read_csv(out / 'reg_terms.csv', encoding='utf-8-sig')
    x = pd.read_parquet(REPORTS)
    codes = sorted(set(x.stock_code.str[:6]))
    R.eq('样本：研报篇数、公司数', (17748, 326), (len(x), len(codes)))
    w = disclosures(set(codes), R)
    iv = intervals(w)
    check_intervals(iv, P, x, R)
    groups = select(x, iv)
    R.eq('入选研报总数（全部公司区间，每家券商一份）', int(P.n_sel.sum()), sum(len(v) for v in groups.values()))
    check_cd(groups, iv, P, R)
    rows, files = est_rows(set(codes))
    R.add('预测表：读入的原始文件', '2024-01 至 2024-12 共 12 个', len(files), len(files) == 12, '、'.join(files))
    check_afd(rows, iv, P, R)
    check_same_batch(groups, P, R)
    check_market(P, R)
    check_vars(P, R)
    check_regs(P, reg, terms, R)
    st = pd.read_csv(out / 'sample_steps.csv', encoding='utf-8-sig')
    for tb, nm in (('A', '表甲'), ('B', '表乙')):
        for no in (1, 2, 3, 4):
            row = st[st.step.str.startswith(f'{nm} 设定{"①②③④"[no - 1]}')]
            n_reg = int(reg[(reg.table == tb) & (reg.case == 'main') & (reg.spec == no)].n.iloc[0])
            R.eq(f'样本步骤：{nm} 设定{no} 各区间之和 = reg.csv 的 n；panel 的 in_{tb}_spec{no} 标记数', (n_reg, n_reg),
                 (int(row['回归观测数合计'].iloc[0]), int(P[f'in_{tb}_spec{no}'].sum())))
    df = pd.DataFrame(R.rows)
    df['expected'] = df.expected.astype(str)
    df['actual'] = df.actual.astype(str)
    df.to_csv(out / 'selfcheck.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    summ = dict(n_items=len(df), n_ok=int(df.ok.sum()), all_ok=bool(df.ok.all()), failed=df[~df.ok].item.tolist(),
                tolerance=dict(float=TOL, regression=TOL_REG, p_value=1e-6))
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
