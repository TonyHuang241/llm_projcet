"""category_divergence 的独立手算核对（不经过主流程）：直接读 output/graph/v3/data/ 的 edges.parquet、reports.parquet 和
src/graph/v3/seed_terms.txt（自己解析“词 → 大类”），用纯 Python（math.log2、逐对循环）重算指定公司期的 JS_X、JS_ALL、JS_POOL，
与 category_divergence 输出的 company_period.parquet 逐位比较。不 import 本研究和 category_describe、framework_divergence 的代码。

    python -m src.studies.category_divergence.selfcheck                       默认 600519（贵州茅台）的 2024Q2 和 2024H1
    python -m src.studies.category_divergence.selfcheck --code 000858 --period 2024Q3
"""
import argparse
import math
from itertools import combinations

import pandas as pd

from src.config import OUTPUT_DIR, ROOT_DIR

DATA = OUTPUT_DIR / 'graph' / 'v3' / 'data'
SEEDS = ROOT_DIR / 'src' / 'graph' / 'v3' / 'seed_terms.txt'
OUT = OUTPUT_DIR / 'studies' / 'category_divergence' / 'hs300_full_v3' / 'company_period.parquet'
ORDER = ['收入', '成本与毛利', '费用', '盈利与业绩', '公司估值']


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
    m = [(a + b) / 2 for a, b in zip(p, q)]
    return H(m) - (H(p) + H(q)) / 2


def in_period(date, period):
    y, k, i = period[:4], period[4], int(period[5])
    if date[:4] != y:
        return False
    mon = int(date[4:6])
    return (mon - 1) // 3 + 1 == i if k == 'Q' else (mon <= 6) == (i == 1)


def hand(code, period):
    w2c = word_category()
    rep = pd.read_parquet(DATA / 'reports.parquet', columns=['report_id', 'stock_code', 'date', 'broker'])
    keep = [c[:6] == code and in_period(d, period) for c, d in zip(rep.stock_code, rep.date)]
    rep = rep[keep]
    # 样本 hs300_full 用 v3 库时取库里全部研报（库就是 hs300_full 的 17,748 篇），这里不再按样本清单筛
    e = pd.read_parquet(DATA / 'edges.parquet', columns=['report_id', 'cause', 'effect', 'layer'])
    e = e[e.report_id.isin(set(rep.report_id)) & (e.layer == 0)]
    units = {}  # report_id -> {大类: set(cause)}
    for rid, cause, eff in zip(e.report_id, e.cause, e.effect):
        units.setdefault(rid, {}).setdefault(w2c[eff], set()).add(cause)
    docs = []  # (broker, [m_c])
    for rid, br in zip(rep.report_id, rep.broker):
        m = [len(units.get(rid, {}).get(c, ())) for c in ORDER]
        if sum(m):
            docs.append((br, m))
    dist = [(b, [x / sum(m) for x in m]) for b, m in docs]
    allp, cross = [], []
    for (b1, p), (b2, q) in combinations(dist, 2):
        v = JS(p, q)
        allp.append(v)
        if b1 != b2:
            cross.append(v)
    pool = {}
    for b, m in docs:
        pool[b] = [a + x for a, x in zip(pool.get(b, [0] * 5), m)]
    pd_ = [[x / sum(m) for x in m] for _, m in sorted(pool.items())]
    poolv = [JS(p, q) for p, q in combinations(pd_, 2)]
    return dict(n_reports=len(rep), n_nonempty=len(docs), n_brokers=len(pool), n_pairs_x=len(cross), n_pairs_all=len(allp),
                JS_X=math.fsum(cross) / len(cross), JS_ALL=math.fsum(allp) / len(allp), JS_POOL=math.fsum(poolv) / len(poolv))


def compare(code, period):
    freq = 'quarter' if period[4] == 'Q' else 'half'
    h = hand(code, period)
    cp = pd.read_parquet(OUT)
    row = cp[(cp.freq == freq) & (cp.stock_code.str[:6] == code) & (cp.period == period)].iloc[0]
    print(f'\n{row.company}（{code}）{period}：')
    for k, v in h.items():
        o = row[k]
        same = v == o
        print(f'  {k:<12} 手算 {v!r:<24} 输出 {o!r:<24} {"逐位相同" if same else f"差 {abs(v - o):.3e}"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', default=None)
    ap.add_argument('--period', default=None)
    a = ap.parse_args()
    cases = [(a.code, a.period)] if a.code else [('600519', '2024Q2'), ('600519', '2024H1')]
    for code, period in cases:
        compare(code, period)


if __name__ == '__main__':
    main()
