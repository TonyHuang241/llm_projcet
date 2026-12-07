"""抽取版本 v3 的研报逻辑链浏览页面：覆盖库里全部研报，只读库的成品（<库>/data/ 的 reports、nodes、edges.parquet），
不调用大模型。和 view.py 不同，数据不写进 HTML：页面模板 explorer.html 是纯静态的（不含任何研报数据、不引用外部资源），
在页面里选中某篇研报时才加载那一篇的数据文件。

页面内容（模板见同目录的 explorer.html，构建时原样复制成输出目录的 index.html）：
  顶栏     标题、研报总数、有逻辑链的篇数、往回找几层（DEPTH）、数据生成时间
  左侧栏   选研报：公司（输入名称或代码筛选）、券商 / 月份 / 只看有逻辑链 / 排序，研报列表（每行日期、券商、因素总数 m 和
           按五大类占比分段的小横条），粘贴 report_id 跳转；地址栏 hash 同步为 #<report_id>
  主区域   研报抬头；逻辑链图（SVG 二分图，因素在左、财务词在右；“按大类”（默认）/“按具体的词”两种视图，悬停高亮、点击
           固定选中）；证据区（没有选中时按大类列出全部证据，选中时只列相关的；句中标出因素、结果词、逻辑词）
  右侧栏   五维话题向量：v = (m_收入, …)、按占比画的横向条形图（竖线 = 同公司有逻辑链研报的平均占比）、各大类的因素清单；
           点一行只看这一大类
  图只画 layer = 0 的边；库里出现更深层的边时照常写进数据文件，页面上提示“有 N 条更深层的边没有画”。

五维话题向量（与 src/studies/category_divergence 的“每篇的分布”、category_describe 的 n_factors 同一口径）：研报 i、大类 c，
  m_ic = 该篇 layer = 0、effect 属于大类 c 的边里不同 cause 的个数（同一因素连到同一类的几个词算 1 个，连到两个大类各算 1 个；
  cause 是种子词时也算）；effect 的大类取同篇种子节点的 category。v_i = (m_收入, m_成本与毛利, m_费用, m_盈利与业绩, m_公司估值)，
  m_i = 五项之和，占比 w_ic = m_ic / m_i（m_i = 0 时没有占比）。大类和顺序取自 rules.read_seed_categories()（seed_terms.txt）。
  构建时独立算一遍；output/studies/category_describe/hs300_full_v3/per_report.parquet 存在时，对两边共有的研报逐篇逐类比较，
  不完全相等就报错退出。

输出（默认 output/graph/v3/explorer/；每次运行先删掉上次写的 data/ 再重写，只动这个输出目录里面的东西）：
  index.html                                  模板的副本（双击用 file:// 打开即可，也可以通过 http 服务打开）
  data/index.js                               window.__EXPLORER_INDEX__({...});
      meta       生成时间、版本、DEPTH、研报数、有边的研报数、去重后的边数、证据条数、更深层的边数、
                 大类清单 [{name, terms}]（按清单顺序）
      companies  [{code, name, n}]，按代码排序；name 取该代码下出现最多的公司名
      brokers    券商名数组
      reports    列式：id、company（companies 的下标）、broker（brokers 的下标）、date（YYYYMMDD）、n_sentences、
                 n_edges（去重后的边数，含更深层）、vector（每篇五个整数）；按公司、日期、report_id 排序
  data/reports/<report_id 前两位>/<report_id>.js   每篇一个（没有边的研报也写）：
      window.__EXPLORER_REPORT__("<report_id>", {...});
      meta       report_id、company、stock_code、date、broker、report_type、quarter、n_sentences、n_calls、n_empty_replies、
                 n_failed_calls、n_pending_calls、capped、model、reasoning_effort
      vector     五个整数
      nodes      [{node, is_seed, category, layer, status, n_sentences, n_calls}]
      edges      按 (cause, effect) 去重聚合：[{cause, effect, layer, evidence: [{sent_id, logic_words, raw_factor,
                 factor_sent_id}]}]，证据按 sent_id 排序，边按第一条证据的句号排序
      sentences  {句号: 原文}：edges 的 sentence（目标句）和 factor_sentence（因素所在句）去重存一份，evidence 里只引用句号
  用 .js + 回调而不是 fetch，是为了双击 index.html（file://）就能用；页面动态插入 <script src=…> 加载，加载完移除。

在仓库根目录运行：
    python -m src.graph.v3.explorer
    加 --data-dir <目录> 读别处的成品（默认库的 data/），--out-dir <目录> 写到别处（默认 output/graph/v3/explorer/）
"""
import argparse
import json
import math
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import ROOT_DIR, graph_dir

VERSION = 'v3'
TEMPLATE = Path(__file__).resolve().parent / 'explorer.html'
PER_REPORT = ROOT_DIR / 'output' / 'studies' / 'category_describe' / 'hs300_full_v3' / 'per_report.parquet'
ID_RE = re.compile(r'[A-Za-z0-9-]+')
META_COLS = ['company', 'stock_code', 'date', 'broker', 'report_type', 'quarter', 'n_sentences', 'n_calls',
             'n_empty_replies', 'n_failed_calls', 'n_pending_calls', 'capped', 'model', 'reasoning_effort']


def plain(v):
    """numpy / pandas 的标量转成合法 JSON 的 Python 值：NaN、None → None，整数 → int，布尔 → bool。"""
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if hasattr(v, 'item') and not isinstance(v, str):
        v = v.item()
    if isinstance(v, float):
        if math.isnan(v):
            return None
        return int(v) if v.is_integer() else v
    if v is pd.NA or v is pd.NaT:
        return None
    return v


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def text(v):
    v = plain(v)
    return '' if v is None else str(v)


def compute_vectors(edges, nodes, cats, rids):
    """独立算每篇的五维向量：{report_id: [m_c, …]}（按清单顺序，全部研报都有，没有边的是全零）。
    同时核对每条 layer = 0 的边的 effect 都能在同篇的种子节点里找到大类。"""
    seeds = nodes[nodes.is_seed.astype(bool)][['report_id', 'node', 'category']]
    if seeds.duplicated(['report_id', 'node']).any():
        raise SystemExit('nodes 表里同一篇研报的同一个种子词出现了多行')
    e0 = edges[edges.layer == 0][['report_id', 'cause', 'effect']]
    e = e0.merge(seeds.rename(columns={'node': 'effect'}), on=['report_id', 'effect'], how='left', validate='m:1')
    bad = e[e.category.isna() | ~e.category.isin(list(cats))]
    if len(bad):
        raise SystemExit(f'edges 表里有 {len(bad)} 条 layer = 0 的边的 effect 在同篇的种子节点里找不到大类（或大类不在清单里），'
                         f'例如：\n{bad.head(10).to_string(index=False)}')
    nf = e.groupby(['report_id', 'category']).cause.nunique()
    vec = {rid: [0] * len(cats) for rid in rids}
    pos = {c: i for i, c in enumerate(cats)}
    for (rid, c), n in nf.items():
        if rid not in vec:
            raise SystemExit(f'edges 表里有不在 reports 表里的研报：{rid}')
        vec[rid][pos[c]] = int(n)
    return vec


def check_against_describe(vec, cats):
    """与 category_describe 的 per_report.parquet 逐篇逐类比较（文件不在时跳过）。返回日志用的一句话。"""
    if not PER_REPORT.exists():
        return f'没有 {PER_REPORT.relative_to(ROOT_DIR)}，跳过与 category_describe 的核对'
    p = pd.read_parquet(PER_REPORT, columns=['report_id', 'category', 'n_factors'])
    p = p[p.report_id.isin(vec.keys())]
    pos = {c: i for i, c in enumerate(cats)}
    unknown = set(p.category) - set(cats)
    if unknown:
        raise SystemExit(f'{PER_REPORT} 里有清单之外的大类：{sorted(unknown)}')
    mine = [vec[r][pos[c]] for r, c in zip(p.report_id, p.category)]
    diff = p.assign(mine=mine)
    diff = diff[diff.mine != diff.n_factors.astype('int64')]
    if len(diff):
        raise SystemExit(f'五维向量与 {PER_REPORT} 不一致（{len(diff)} 格），例如：\n{diff.head(10).to_string(index=False)}')
    return (f'五维向量与 category_describe 的 per_report.parquet 核对通过：共有研报 {p.report_id.nunique()} 篇，'
            f'比较 {len(p)} 格，全部相等')


def build_report(rid, r, vector, n_rows, e_rows):
    """一篇研报的数据（见文件开头的 data/reports/…）。n_rows、e_rows 是这篇的节点、边证据的记录列表。"""
    meta = {'report_id': rid}
    for k in META_COLS:
        v = plain(r.get(k))
        if k == 'capped':
            v = bool(v) if v is not None else False
        elif k in ('company', 'stock_code', 'date', 'broker', 'report_type', 'quarter', 'model', 'reasoning_effort'):
            v = '' if v is None else str(v)
        meta[k] = v
    nodes = [{'node': text(x['node']), 'is_seed': bool(x['is_seed']), 'category': text(x['category']),
              'layer': plain(x['layer']), 'status': text(x['status']), 'n_sentences': plain(x['n_sentences']),
              'n_calls': plain(x['n_calls'])} for x in n_rows]
    sentences, groups, order = {}, {}, []
    for x in e_rows:
        sid = int(x['sent_id'])
        fsid = plain(x.get('factor_sent_id'))
        fsid = sid if fsid is None else int(fsid)
        sentences.setdefault(sid, text(x['sentence']))
        if fsid != sid:
            ft = text(x.get('factor_sentence'))
            if ft or fsid not in sentences:
                sentences.setdefault(fsid, ft)
        key = (text(x['cause']), text(x['effect']))
        if key not in groups:
            groups[key] = {'cause': key[0], 'effect': key[1], 'layer': int(x['layer']), 'evidence': []}
            order.append(key)
        g = groups[key]
        g['layer'] = min(g['layer'], int(x['layer']))
        g['evidence'].append({'sent_id': sid, 'logic_words': text(x['logic_words']), 'raw_factor': text(x['raw_factor']),
                              'factor_sent_id': fsid})
    edges = []
    for key in order:
        g = groups[key]
        g['evidence'].sort(key=lambda ev: (ev['sent_id'], ev['factor_sent_id']))
        edges.append(g)
    edges.sort(key=lambda g: (g['layer'], g['evidence'][0]['sent_id']))
    return {'meta': meta, 'vector': vector, 'nodes': nodes, 'edges': edges,
            'sentences': {str(k): sentences[k] for k in sorted(sentences)}}


def dir_size(d):
    return sum(p.stat().st_size for p in d.rglob('*') if p.is_file())


def human(n):
    for u in ('B', 'KB', 'MB', 'GB'):
        if n < 1024 or u == 'GB':
            return f'{n:.0f} {u}' if u == 'B' else f'{n:.1f} {u}'
        n /= 1024


def main(argv=None):
    from . import DEPTH
    from .rules import read_seed_categories
    ap = argparse.ArgumentParser(description='生成抽取版本 v3 的研报逻辑链浏览页面（全部研报，按篇加载）')
    ap.add_argument('--data-dir', type=Path, default=graph_dir(VERSION) / 'data', help='库的成品目录（默认库的 data/）')
    ap.add_argument('--out-dir', type=Path, default=graph_dir(VERSION) / 'explorer', help='输出目录（默认 output/graph/v3/explorer/）')
    args = ap.parse_args(argv)
    t0 = time.time()
    data_dir, out_dir = args.data_dir, args.out_dir
    for t in ('reports', 'nodes', 'edges'):
        if not (data_dir / f'{t}.parquet').exists():
            raise SystemExit(f'找不到 {data_dir / f"{t}.parquet"}')
    if not TEMPLATE.exists():
        raise SystemExit(f'找不到页面模板 {TEMPLATE}')
    cats = {str(k): [str(w) for w in v] for k, v in read_seed_categories().items()}

    reports = pd.read_parquet(data_dir / 'reports.parquet')
    nodes = pd.read_parquet(data_dir / 'nodes.parquet',
                            columns=['report_id', 'node', 'is_seed', 'category', 'layer', 'status', 'n_sentences', 'n_calls'])
    edges = pd.read_parquet(data_dir / 'edges.parquet')
    print(f'读入 {data_dir}：reports {len(reports)} 行、nodes {len(nodes)} 行、edges {len(edges)} 行（{time.time() - t0:.1f} 秒）')
    if reports.report_id.duplicated().any():
        raise SystemExit('reports 表里有重复的 report_id')
    bad_ids = [x for x in reports.report_id if not ID_RE.fullmatch(str(x))]
    if bad_ids:
        raise SystemExit(f'有 {len(bad_ids)} 个 report_id 含字母、数字、连字符以外的字符，不能当文件名，例如：{bad_ids[:5]}')
    rids = set(reports.report_id)
    for name, t in (('nodes', nodes), ('edges', edges)):
        extra = set(t.report_id) - rids
        if extra:
            raise SystemExit(f'{name} 表里有 {len(extra)} 篇不在 reports 表里的研报，例如：{sorted(extra)[:5]}')
    if 'factor_sent_id' not in edges.columns:
        edges['factor_sent_id'] = edges.sent_id
    if 'factor_sentence' not in edges.columns:
        edges['factor_sentence'] = edges.sentence

    n_deep = int((edges.layer >= 1).sum())
    if n_deep:
        print(f'警告：edges 表里有 {n_deep} 条 layer ≥ 1 的边证据；照常写进每篇的数据文件，页面只画 layer = 0 的边')
    # 更深层的边：effect 是因素节点而不是种子词，只要求在同篇的节点里
    deep = edges[edges.layer >= 1]
    if len(deep):
        known = set(zip(nodes.report_id, nodes.node))
        miss = [(r, e) for r, e in zip(deep.report_id, deep.effect) if (r, e) not in known]
        if miss:
            raise SystemExit(f'有 {len(miss)} 条更深层的边的 effect 不在同篇的节点里，例如：{miss[:5]}')

    vec = compute_vectors(edges, nodes, cats, reports.report_id)
    print(check_against_describe(vec, cats))

    # 公司（按代码）、券商
    reports = reports.copy()
    reports['company'] = reports.company.fillna('').astype(str)
    reports['broker'] = reports.broker.fillna('').astype(str)
    reports['stock_code'] = reports.stock_code.fillna('').astype(str)
    reports['date'] = reports.date.fillna('').astype(str)
    names = (reports.groupby(['stock_code', 'company']).size().rename('k').reset_index()
             .sort_values(['stock_code', 'k', 'company'], ascending=[True, False, True])
             .drop_duplicates('stock_code').set_index('stock_code').company)
    counts = reports.stock_code.value_counts()
    codes = sorted(counts.index)
    code_pos = {c: i for i, c in enumerate(codes)}
    companies = [{'code': c, 'name': str(names[c]), 'n': int(counts[c])} for c in codes]
    brokers = sorted(set(reports.broker))
    broker_pos = {b: i for i, b in enumerate(brokers)}
    reports['_ci'] = reports.stock_code.map(code_pos)
    reports = reports.sort_values(['_ci', 'date', 'report_id'], kind='stable').reset_index(drop=True)

    dedup = edges.drop_duplicates(['report_id', 'cause', 'effect'])
    n_edges_by = dedup.groupby('report_id').size()
    n_edges_total = int(len(dedup))
    n_with_edges = int(edges.report_id.nunique())

    # 一次分好组（整表转成记录后按 report_id 归堆，比逐组 to_dict 快得多）
    edges = edges.sort_values(['report_id', 'sent_id'], kind='stable')
    e_by, n_by = {}, {}
    for x in edges.to_dict('records'):
        e_by.setdefault(x['report_id'], []).append(x)
    for x in nodes.to_dict('records'):
        n_by.setdefault(x['report_id'], []).append(x)
    print(f'分组完成（{time.time() - t0:.1f} 秒）')

    # 清掉上次写的 data/（只删输出目录里面的）
    out_dir.mkdir(parents=True, exist_ok=True)
    data_out = out_dir / 'data'
    if data_out.exists():
        if data_out.resolve().parent != out_dir.resolve():
            raise SystemExit(f'不删 {data_out}：不在输出目录 {out_dir} 里')
        shutil.rmtree(data_out)
    (data_out / 'reports').mkdir(parents=True)

    cols = {'id': [], 'company': [], 'broker': [], 'date': [], 'n_sentences': [], 'n_edges': [], 'vector': []}
    n_files, made_dirs = 0, set()
    for r in reports.to_dict('records'):
        rid = str(r['report_id'])
        v = vec[rid]
        e_rows = e_by.get(rid, [])
        data = build_report(rid, r, v, n_by.get(rid, []), e_rows)
        # 自查：每篇文件里的边按大类数不同 cause，应与独立算的向量相同
        cat_of = {n['node']: n['category'] for n in data['nodes'] if n['is_seed']}
        sets = {c: set() for c in cats}
        for g in data['edges']:
            if g['layer'] == 0:
                sets[cat_of[g['effect']]].add(g['cause'])
        if [len(sets[c]) for c in cats] != v:
            raise SystemExit(f'{rid}：数据文件里的边数出的向量与独立算的不一致')
        sub = data_out / 'reports' / rid[:2]
        if sub not in made_dirs:
            sub.mkdir(exist_ok=True)
            made_dirs.add(sub)
        (sub / f'{rid}.js').write_text(f'window.__EXPLORER_REPORT__({dumps(rid)},{dumps(data)});\n', encoding='utf-8')
        n_files += 1
        cols['id'].append(rid)
        cols['company'].append(int(r['_ci']))
        cols['broker'].append(broker_pos[r['broker']])
        cols['date'].append(r['date'])
        cols['n_sentences'].append(plain(r.get('n_sentences')))
        cols['n_edges'].append(int(n_edges_by.get(rid, 0)))
        cols['vector'].append(v)

    index = {
        'meta': {'generated': datetime.now().strftime('%Y-%m-%d %H:%M'), 'version': VERSION, 'depth': DEPTH,
                 'n_reports': int(len(reports)), 'n_reports_with_edges': n_with_edges, 'n_edges': n_edges_total,
                 'n_evidence': int(len(edges)), 'n_deep_evidence': n_deep,
                 'categories': [{'name': c, 'terms': ws} for c, ws in cats.items()]},
        'companies': companies,
        'brokers': brokers,
        'reports': cols,
    }
    idx_path = data_out / 'index.js'
    idx_path.write_text(f'window.__EXPLORER_INDEX__({dumps(index)});\n', encoding='utf-8')
    n_files += 1
    shutil.copyfile(TEMPLATE, out_dir / 'index.html')
    n_files += 1

    print(f'研报 {len(reports)} 篇（有边的 {n_with_edges} 篇；去重后的边 {n_edges_total} 条、证据 {len(edges)} 条），'
          f'写了 {n_files} 个文件（每篇一个 + index.js + index.html），输出目录共 {human(dir_size(out_dir))}，'
          f'index.js {human(idx_path.stat().st_size)}，用时 {time.time() - t0:.1f} 秒')
    print(f'打开：{(out_dir / "index.html").resolve()}')


if __name__ == '__main__':
    main()
