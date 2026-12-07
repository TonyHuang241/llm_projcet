"""category_divergence_monthly 的独立手算核对（不经过主流程）：直接读 output/graph/v3/data/ 的 reports、edges 和
src/graph/v3/seed_terms.txt（自己解析“词 → 大类”），以及 data/EST_COMP_TN 的原始月份文件，用纯 Python（math.log2、逐对循环、
statistics.stdev）重算若干公司月，与主流程的输出逐个比较。不 import 本研究和 category_divergence、category_describe、
framework_divergence 的代码。

流量口径（当月全部研报）：JS_X、JS_ALL、JS_POOL、AFD 主口径、V3（只用当月发布的预测）、V4（同批研报）。
存量口径（每家券商截至月末最新的一份）：JS_S、AFD_SAME_S（以及同一公司月的 AFD 主口径）。

公司月按条件从输出里挑（挑选读输出，计算不读）：流量口径挑券商数恰为 3 的、同券商当月多篇的、1 月的（基准年 2022，取 T2）、
4 月的、贵州茅台；存量口径挑有入选研报来自上个月或更早的、有券商最新一篇图为空的、非空券商恰为 3 家的、1 月的、贵州茅台。

    python -m src.studies.category_divergence_monthly.selfcheck
"""
import math
import statistics
from itertools import combinations

import pandas as pd
import pyarrow.parquet as pq

from src.config import EST_DIR, OUTPUT_DIR, ROOT_DIR

DATA = OUTPUT_DIR / 'graph' / 'v3' / 'data'
SEEDS = ROOT_DIR / 'src' / 'graph' / 'v3' / 'seed_terms.txt'
OUT = OUTPUT_DIR / 'studies' / 'category_divergence_monthly' / 'hs300_full_v3'
ORDER = ['收入', '成本与毛利', '费用', '盈利与业绩', '公司估值']
TOL = 1e-12


def word_category():
    cat, out = None, {}
    for line in SEEDS.read_text(encoding='utf-8').splitlines():
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        if s.startswith('[') and s.endswith(']'):
            cat = s[1:-1]
        else:
            out[s] = cat
    return out


def H(p):
    return -sum(x * math.log2(x) for x in p if x > 0)


def JS(p, q):
    return H([(a + b) / 2 for a, b in zip(p, q)]) - (H(p) + H(q)) / 2


def norm(m):
    s = sum(m)
    return [v / s for v in m]


class Data:
    def __init__(self):
        self.w2c = word_category()
        self.rep = pd.read_parquet(DATA / 'reports.parquet', columns=['report_id', 'stock_code', 'date', 'broker'])
        e = pd.read_parquet(DATA / 'edges.parquet', columns=['report_id', 'cause', 'effect', 'layer'])
        e = e[e.layer == 0]
        self.units = {}
        for rid, cause, eff in zip(e.report_id, e.cause, e.effect):
            self.units.setdefault(rid, {}).setdefault(self.w2c[eff], set()).add(cause)
        self.est = {}

    def m(self, rid):
        return [len(self.units.get(rid, {}).get(c, ())) for c in ORDER]

    def est_rows(self, code, ym_list):
        """原始文件里该公司的有效行（IS_VLD == 1）。"""
        out = []
        for ym in ym_list:
            key = (code, ym)
            if key not in self.est:
                t = pq.read_table(EST_DIR / ym[:4] / f'{ym}.parquet').to_pandas()
                for c, g in t[t.IS_VLD == 1].groupby('SEC_CD'):
                    self.est[(c, ym)] = g
                for c in set(t.SEC_CD):
                    self.est.setdefault((c, ym), t.iloc[0:0])
            out.append(self.est.get(key, pd.DataFrame()))
        return pd.concat(out, ignore_index=True)


def month_end(ym):
    y, m = int(ym[:4]), int(ym[5:7])
    nxt = pd.Timestamp(y + (m == 12), m % 12 + 1, 1)
    return nxt - pd.Timedelta(days=1)


def months_back(ym, n):
    p = pd.Period(ym, 'M')
    return [str(p - i) for i in range(n, -1, -1)]


def eps_for(row, year):
    k = year - int(row['RPT_YR_T'])
    if k in (1, 2, 3):
        v = row[f'EPS_T{k}']
        return None if pd.isna(v) else float(v)
    return None


def afd_from(values):
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    if abs(mean) < 0.10:
        return None
    return 100 * statistics.stdev(values) / abs(mean)


def afd_table(D, code, ym, window):
    """window = 天数（发布日在 (月末 − window, 月末]）或 'flow'（发布日在当月）。每家 ORG_CL 取 (RPT_DT, CREAT_TM, SEQ) 最大的
    一条有目标年度 2024 的 EPS 的行。"""
    me = month_end(ym)
    rows = D.est_rows(code, months_back(ym, 7))
    best = {}
    for _, r in rows.iterrows():
        if window == 'flow':
            ok = r.RPT_DT.strftime('%Y-%m') == ym
        else:
            ok = me - pd.Timedelta(days=window) < r.RPT_DT <= me
        if not ok:
            continue
        f = eps_for(r, int(ym[:4]))
        if f is None:
            continue
        key = (r.RPT_DT, r.CREAT_TM, r.SEQ)
        if r.ORG_CL not in best or key > best[r.ORG_CL][0]:
            best[r.ORG_CL] = (key, f)
    return afd_from([v for _, v in best.values()]), len(best)


def own(D, code, rid, ym):
    """研报本身的预测行（RPT_ID 不分大小写、SEC_CD = code，有效行，多行取 (RPT_DT, CREAT_TM, SEQ) 最大的）。"""
    rows = D.est_rows(code, [ym])
    rows = rows[rows.RPT_ID.str.upper() == rid.upper()]
    if not len(rows):
        return None
    return rows.sort_values(['RPT_DT', 'CREAT_TM', 'SEQ']).iloc[-1]


def flow_hand(D, code, ym):
    rep = D.rep[(D.rep.stock_code.str[:6] == code) & (D.rep.date.str[:6] == ym.replace('-', ''))]
    docs = [(r.broker, D.m(r.report_id), r) for r in rep.itertuples() if sum(D.m(r.report_id))]
    allp, cross = [], []
    for (b1, m1, _), (b2, m2, _) in combinations(docs, 2):
        v = JS(norm(m1), norm(m2))
        allp.append(v)
        if b1 != b2:
            cross.append(v)
    pool = {}
    for b, m, _ in docs:
        pool[b] = [a + x for a, x in zip(pool.get(b, [0] * 5), m)]
    poolv = [JS(norm(p), norm(q)) for p, q in combinations([v for _, v in sorted(pool.items())], 2)]
    # V4：当月图非空的样本研报自己的 EPS，每家券商（broker）取最新一篇（研报日期，再按 CREAT_TM、SEQ）
    best = {}
    for b, _, r in docs:
        o = own(D, code, r.report_id, ym)
        if o is None:
            continue
        f = eps_for(o, int(ym[:4]))
        if f is None:
            continue
        key = (r.date, o.CREAT_TM, o.SEQ)
        if b not in best or key > best[b][0]:
            best[b] = (key, f)
    out = dict(n_brokers=len(pool), JS_X=math.fsum(cross) / len(cross), JS_ALL=math.fsum(allp) / len(allp),
               JS_POOL=math.fsum(poolv) / len(poolv))
    out['AFD_MAIN'] = afd_table(D, code, ym, 105)[0]
    out['AFD_V3'] = afd_table(D, code, ym, 'flow')[0]
    out['AFD_V4'] = afd_from([v for _, v in best.values()])
    return out


def stock_hand(D, code, ym):
    """存量口径：(月末 − 105 天, 月末] 内每家券商最新的一份样本研报（研报日期，再按预测表的 CREAT_TM、SEQ（对应不到时最小），
    再按 report_id）。"""
    me = month_end(ym)
    rep = D.rep[D.rep.stock_code.str[:6] == code]
    chosen = {}
    for r in rep.itertuples():
        d = pd.Timestamp(r.date)
        if not (me - pd.Timedelta(days=105) < d <= me):
            continue
        o = own(D, code, r.report_id, f'{r.date[:4]}-{r.date[4:6]}')
        key = (r.date, o.CREAT_TM if o is not None else pd.Timestamp.min, o.SEQ if o is not None else -1, r.report_id)
        if r.broker not in chosen or key > chosen[r.broker][0]:
            chosen[r.broker] = (key, r, o)
    ne = [(b, D.m(r.report_id)) for b, (_, r, _) in chosen.items() if sum(D.m(r.report_id))]
    vals = [JS(norm(p), norm(q)) for (_, p), (_, q) in combinations(ne, 2)]
    fs = [eps_for(o, int(ym[:4])) for _, (_, _, o) in chosen.items() if o is not None]
    fs = [f for f in fs if f is not None]
    early = sum(1 for _, (k, _, _) in chosen.items() if k[0][:6] != ym.replace('-', ''))
    empty = sum(1 for _, (_, r, _) in chosen.items() if not sum(D.m(r.report_id)))
    return dict(n_sel=len(chosen), n_sel_nonempty=len(ne), n_earlier=early, n_empty=empty,
                JS_S=math.fsum(vals) / len(vals) if len(ne) >= 3 else None, AFD_SAME_S=afd_from(fs),
                AFD_MAIN=afd_table(D, code, ym, 105)[0])


def same(a, b):
    if a is None or (isinstance(a, float) and math.isnan(a)):
        return b is None or (isinstance(b, float) and math.isnan(b))
    return b is not None and not (isinstance(b, float) and math.isnan(b)) and abs(a - b) <= TOL * max(1, abs(a))


def pick_flow(cm):
    j = cm[cm.JS_X.notna()].sort_values(['stock_code', 'month'])
    cases = [j[j.n_brokers == 3].iloc[0], j[(j.n_nonempty > j.n_brokers) & (j.n_brokers == 3)].iloc[0],
             j[j.month == '2024-01'].iloc[0], j[j.month == '2024-04'].iloc[len(j[j.month == '2024-04']) // 2],
             j[j.code == '600519'].iloc[0]]
    return [(r.code, r.month) for r in cases]


def pick_stock(st):
    j = st[(st.variant == 'S') & st.JS_S.notna()].sort_values(['stock_code', 'month'])
    cases = [j[(j.n_new < j.n_sel) & (j.n_new > 0)].iloc[0], j[j.n_sel_empty > 0].iloc[0], j[j.n_sel_nonempty == 3].iloc[0],
             j[j.month == '2024-01'].iloc[0], j[j.code == '600519'].iloc[-1], j[j.n_new == 0].iloc[0]]
    return [(r.code, r.month) for r in cases]


def main():
    D = Data()
    cm = pd.read_parquet(OUT / 'company_month_flow.parquet')
    st = pd.read_parquet(OUT / 'company_month_stock.parquet')
    a = pd.read_parquet(OUT / 'afd.parquet').set_index(['code', 'month'])
    n_cmp = n_bad = 0
    log = []
    print('[流量口径]')
    for code, ym in pick_flow(cm):
        h = flow_hand(D, code, ym)
        row = cm[(cm.code == code) & (cm.month == ym)].iloc[0]
        print(f'{row.company}（{code}）{ym}：券商 {row.n_brokers} 家、非空研报 {row.n_nonempty} 篇')
        for k, v in h.items():
            o = row[k] if k in row.index else a.loc[(code, ym), k]
            ok = same(v, None if pd.isna(o) else float(o))
            n_cmp += 1
            n_bad += not ok
            log.append(dict(caliber='flow', code=code, month=ym, item=k, hand=v, output=None if pd.isna(o) else float(o), same=bool(ok)))
            print(f'  {k:<10} 手算 {v!r:<24} 输出 {o!r:<24} {"一致" if ok else "不一致"}')
    print('[存量口径]')
    for code, ym in pick_stock(st):
        h = stock_hand(D, code, ym)
        row = st[(st.variant == 'S') & (st.code == code) & (st.month == ym)].iloc[0]
        print(f'{row.company}（{code}）{ym}：入选 {h["n_sel"]} 家券商（来自上个月或更早 {h["n_earlier"]} 家、最新一篇图为空 '
              f'{h["n_empty"]} 家），非空 {h["n_sel_nonempty"]} 家')
        for k in ('n_sel', 'n_sel_nonempty', 'JS_S', 'AFD_SAME_S', 'AFD_MAIN'):
            o = row[k] if k in row.index else a.loc[(code, ym), k]
            v = h[k]
            ok = same(float(v) if v is not None else None, None if pd.isna(o) else float(o))
            n_cmp += 1
            n_bad += not ok
            log.append(dict(caliber='stock', code=code, month=ym, item=k, hand=None if v is None else float(v),
                            output=None if pd.isna(o) else float(o), same=bool(ok), n_earlier=h['n_earlier'], n_empty=h['n_empty']))
            print(f'  {k:<14} 手算 {v!r:<24} 输出 {o!r:<24} {"一致" if ok else "不一致"}')
    print(f'合计比较 {n_cmp} 项，不一致 {n_bad} 项（容差：相对 {TOL}）')
    record(OUT, 'selfcheck', dict(n_compared=n_cmp, n_mismatch=n_bad, tol=TOL, items=log))
    return n_bad


def record(out, key, value):
    """把核对结果写进输出目录的 manifest.json（键 key；主流程重跑会覆盖 manifest，需要重新运行核对）。"""
    import json
    import time
    p = out / 'manifest.json'
    m = json.loads(p.read_text(encoding='utf-8'))
    m[key] = {**value, 'run_at': time.strftime('%Y-%m-%d %H:%M:%S')}
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')


if __name__ == '__main__':
    raise SystemExit(1 if main() else 0)
