"""读逻辑链数据集（config.json 的 data_root / logic_chain_dir，只读），核对表间关系，算每篇研报五类的影响因素个数。

口径（与 logic_chain_and_forecast_error 的 N_c、D_c 相同）：
  样本     reports.parquet 的全部研报（17748 篇），没有任何边的研报也在内，各类计 0。
  N_ic    研报 i 中 effect_category = c 的边证据里不同 cause 的个数：同一因素连到同一类的几个财务词只算 1 个，
          同一连接 (cause, effect) 在几句里出现也只算 1 个。
  D_ic    = 1{N_ic ≥ 1}。
  N_i     研报 i 全部边证据里不同 cause 的个数（不分大类；一个因素连到两类时只算 1 个，所以 N_i ≤ Σ_c N_ic）。
"""
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

from . import (CAT_KEYS, CAT_NAMES, CATEGORIES, EXPECTED_D_COUNT, EXPECTED_D_SHARE, EXPECTED_N_REPORTS,
               EXPECTED_N_WITH_EDGES)

REPORT_COLS = ['report_id', 'stock_code', 'company', 'date', 'broker', 'report_type', 'n_sentences', 'n_queries', 'n_edges', 'model']


def load(cfg, with_text=False):
    """读入各表，返回 dict：reports、edges（with_text 时另有 queries、sentences）。会做表间关系的核对，不通过就报错退出。"""
    d = cfg.logic_dir
    for t in ('reports', 'edges', 'nodes', 'queries', 'sentences'):
        if not (d / f'{t}.parquet').exists():
            raise SystemExit(f'找不到 {d / f"{t}.parquet"}')
    r = pd.read_parquet(d / 'reports.parquet', columns=REPORT_COLS)
    e = pd.read_parquet(d / 'edges.parquet')
    if r.report_id.duplicated().any():
        raise SystemExit('reports.parquet 的 report_id 有重复')
    if not set(e.report_id) <= set(r.report_id):
        raise SystemExit('edges.parquet 里有不在 reports.parquet 里的研报')
    bad = set(e.effect_category) - set(CAT_NAMES)
    if bad:
        raise SystemExit(f'edges.effect_category 有本项目没有登记的大类 {sorted(bad)}，请更新 alc.CATEGORIES')
    seed_cat = {w: c for c, ws in CATEGORIES.items() for w in ws}
    wrong = e[e.effect.map(seed_cat) != e.effect_category]
    if len(wrong):
        raise SystemExit(f'有 {len(wrong)} 条边证据的 effect 不是其 effect_category 的种子词，例如：\n{wrong.head().to_string(index=False)}')
    # 每篇的去重连接数应等于 reports.n_edges
    ne = e.drop_duplicates(['report_id', 'cause', 'effect']).groupby('report_id').size()
    chk = r.set_index('report_id').n_edges.sub(ne.reindex(r.report_id).fillna(0).astype(int).to_numpy())
    if (chk != 0).any():
        raise SystemExit(f'有 {int((chk != 0).sum())} 篇研报的 reports.n_edges 与 edges 去重后的连接数不一致')
    out = {'reports': r, 'edges': e}
    if with_text:
        q = pd.read_parquet(d / 'queries.parquet', columns=['report_id', 'target', 'sent_id', 'logic_words'])
        s = pd.read_parquet(d / 'sentences.parquet', columns=['report_id', 'sent_id', 'text'])
        out['queries'] = q
        out['sentences'] = s
    return out


def per_report_counts(reports, edges):
    """每篇一行（行序同 reports）：report_id、stock_code、company、date、broker、五类 N_ic（列 N_REV … N_VAL）、N_ALL（不同 cause 总数）。"""
    nf = edges.groupby(['report_id', 'effect_category']).cause.nunique().unstack('effect_category')
    nf = nf.reindex(index=reports.report_id.to_numpy(), columns=CAT_NAMES).fillna(0).astype(int)
    tot = edges.groupby('report_id').cause.nunique().reindex(reports.report_id.to_numpy()).fillna(0).astype(int)
    out = reports[['report_id', 'stock_code', 'company', 'date', 'broker']].reset_index(drop=True).copy()
    for c, k in zip(CAT_NAMES, CAT_KEYS):
        out[f'N_{k}'] = nf[c].to_numpy()
    out['N_ALL'] = tot.to_numpy()
    return out


def self_check(counts):
    """D 占比自检，不通过就报错退出：每类 D_ic = 1 的篇数须等于 EXPECTED_D_COUNT（严格）；占比须与 logic_chain_and_forecast_error
    的 README 给出的 1 位小数一致（接受直接四舍五入，或先到 2 位再到 1 位，见 alc.EXPECTED_D_SHARE 的注释）。返回日志用的几行文字。"""
    n = len(counts)
    if n != EXPECTED_N_REPORTS:
        raise SystemExit(f'研报数 {n} ≠ {EXPECTED_N_REPORTS}')
    n_any = int((counts.N_ALL > 0).sum())
    if n_any != EXPECTED_N_WITH_EDGES:
        raise SystemExit(f'至少有一条边的研报 {n_any} 篇 ≠ {EXPECTED_N_WITH_EDGES}')
    lines, bad = [], []
    for c, k in zip(CAT_NAMES, CAT_KEYS):
        m = int((counts[f'N_{k}'] >= 1).sum())
        p = Decimal(100 * m) / Decimal(n)  # 精确的百分数
        r1 = p.quantize(Decimal('0.1'), ROUND_HALF_UP)  # 直接四舍五入到 1 位
        r21 = p.quantize(Decimal('0.01'), ROUND_HALF_UP).quantize(Decimal('0.1'), ROUND_HALF_UP)  # 先到 2 位再到 1 位
        exp = Decimal(str(EXPECTED_D_SHARE[c]))
        ok_n = m == EXPECTED_D_COUNT[c]
        ok_p = exp in (r1, r21)
        how = '直接舍入' if r1 == exp else '先取 2 位再取 1 位' if r21 == exp else '不一致'
        lines.append(f'  {c}: D=1 {m:,} 篇（应为 {EXPECTED_D_COUNT[c]:,}）{"通过" if ok_n else "不一致"}；'
                     f'占比 {p:.4f}%，与 README 的 {exp}% 比较：{how}')
        if not (ok_n and ok_p):
            bad.append(c)
    if bad:
        raise SystemExit('D 占比自检不通过：\n' + '\n'.join(lines))
    return [f'  研报 {n} 篇，至少有一条边的 {n_any} 篇'] + lines
