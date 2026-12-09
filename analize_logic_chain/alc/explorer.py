"""(B) 逐篇逻辑链浏览页：output/explorer/。

页面模板 explorer.html（本包里，不含任何研报数据、不引用外部资源）原样复制成 output/explorer/index.html；数据不写进 HTML，
在页面里选中某篇研报时才用动态插入的 <script src=…> 加载那一篇的数据文件（不用 fetch：双击 index.html 用 file:// 打开时 fetch 会被拦）。
每次运行先删掉旧的 output/explorer/data/ 再重写，只动 output/explorer/ 里面的东西。

data/index.js：window.__ALC_INDEX__({...});
  meta       n_reports（研报数）、n_reports_with_edges（至少有一条边的篇数）、n_links（按 (report_id, cause, effect) 去重的连接数）、
             n_evidence（边证据条数）、generated（生成时间）、categories [{name, terms}]（五大类及其种子词，按固定顺序）、
             mean_n（全部研报五类 N_ic 的均值，浏览页右侧小条形图的参照线）
  companies  [{code, name, n}]：按代码排序；name 取该代码下出现最多的公司简称，n = 研报篇数
  brokers    券商名数组（按篇数降序）
  reports    列式：id、company（companies 的下标）、broker（brokers 的下标）、date（YYYYMMDD）、n（每篇五个整数 N_ic）、
             t（不同 cause 总数，不分大类）；按公司、日期、report_id 排序
data/reports/<report_id 前两位>/<report_id>.js：window.__ALC_REPORT__("<report_id>", {...});（每篇一个，没有边的也写）
  meta       report_id、company、stock_code、date、broker、report_type、n_sentences（全文句数）、n_queries（提问次数）、
             n_edges（去重连接数）、model
  n          五类 N_ic；t 为不同 cause 总数
  edges      按 (cause, effect) 聚合：[{cause, effect, effect_category, evidence: [{sent_id, factor_sent_id, logic_words, raw_factor}]}]，
             证据按句号排序，边按第一条证据的句号排序。logic_words 通过 (report_id, effect, sent_id) ↔ queries 的
             (report_id, target, sent_id) 取（逻辑词列表）。
  sentences  {句号: 原文}：只存证据用到的目标句和因素所在句（去重）。
"""
import json
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import CAT_KEYS, CAT_NAMES, CATEGORIES

TEMPLATE = Path(__file__).resolve().parent / 'explorer.html'


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def s(v):
    """字符串字段：缺失记成空串。"""
    return '' if v is None or (isinstance(v, float) and pd.isna(v)) or v is pd.NA else str(v)


def human(n):
    for u in ('B', 'KB', 'MB', 'GB'):
        if n < 1024 or u == 'GB':
            return f'{n:.0f} {u}' if u == 'B' else f'{n:.1f} {u}'
        n /= 1024


def evidence_table(D):
    """边证据 + 逻辑词 + 目标句 / 因素句原文，按 report_id、sent_id 排序。核对每条证据都能找到提问和原句。"""
    e = D['edges']
    q = D['queries'].rename(columns={'target': 'effect'})
    if q.duplicated(['report_id', 'effect', 'sent_id']).any():
        raise SystemExit('queries 的 (report_id, target, sent_id) 有重复')
    x = e.merge(q, on=['report_id', 'effect', 'sent_id'], how='left', validate='m:1', indicator=True)
    if (x._merge != 'both').any():
        raise SystemExit(f'有 {int((x._merge != "both").sum())} 条边证据在 queries 里找不到对应的提问')
    x = x.drop(columns='_merge')
    st = D['sentences']
    keys = pd.concat([x[['report_id', 'sent_id']], x[['report_id', 'factor_sent_id']].rename(columns={'factor_sent_id': 'sent_id'})])
    need = st.merge(keys.drop_duplicates(), on=['report_id', 'sent_id'], how='inner')
    if len(need) != len(keys.drop_duplicates()):
        raise SystemExit('有证据引用的句子在 sentences.parquet 里找不到')
    return x.sort_values(['report_id', 'sent_id', 'factor_sent_id', 'cause', 'effect'], kind='stable'), need


def build_report(meta, nvec, t, rows, sent_text):
    """一篇研报的数据。rows：这篇的证据记录（dict 列表，已按句号排序）；sent_text：{句号: 原文}。"""
    groups, order, used = {}, [], set()
    for x in rows:
        key = (x['cause'], x['effect'])
        if key not in groups:
            groups[key] = {'cause': key[0], 'effect': key[1], 'effect_category': x['effect_category'], 'evidence': []}
            order.append(key)
        lw = x['logic_words']
        groups[key]['evidence'].append({'sent_id': int(x['sent_id']), 'factor_sent_id': int(x['factor_sent_id']),
                                        'logic_words': [str(w) for w in lw] if lw is not None else [],
                                        'raw_factor': s(x['raw_factor'])})
        used.add(int(x['sent_id']))
        used.add(int(x['factor_sent_id']))
    edges = [groups[k] for k in order]
    for g in edges:
        g['evidence'].sort(key=lambda ev: (ev['sent_id'], ev['factor_sent_id']))
    edges.sort(key=lambda g: (g['evidence'][0]['sent_id'], g['cause'], g['effect']))
    return {'meta': meta, 'n': nvec, 't': t, 'edges': edges, 'sentences': {str(k): sent_text[k] for k in sorted(used)}}


def build(cfg, D, counts):
    """生成浏览页。返回 {n_reports, n_files, size}。"""
    if not TEMPLATE.exists():
        raise SystemExit(f'找不到页面模板 {TEMPLATE}')
    out = cfg.explorer
    data_dir = out / 'data'
    if data_dir.exists():
        shutil.rmtree(data_dir)
    (data_dir / 'reports').mkdir(parents=True)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TEMPLATE, out / 'index.html')

    r = D['reports'].reset_index(drop=True)
    c = counts.set_index('report_id')
    nk = [f'N_{k}' for k in CAT_KEYS]
    ev, sents = evidence_table(D)

    # 句子原文：{report_id: {句号: 原文}}
    sent_map = defaultdict(dict)
    for rid, sid, tx in zip(sents.report_id, sents.sent_id, sents.text):
        sent_map[rid][int(sid)] = s(tx)
    # 证据：{report_id: [记录]}
    ev_map = defaultdict(list)
    cols = ['cause', 'effect', 'effect_category', 'sent_id', 'factor_sent_id', 'logic_words', 'raw_factor']
    for rid, *vals in zip(ev.report_id, *(ev[k] for k in cols)):
        ev_map[rid].append(dict(zip(cols, vals)))

    # ---- 每篇一个文件
    made = set()
    for row in r.itertuples(index=False):
        rid = row.report_id
        meta = {'report_id': rid, 'company': s(row.company), 'stock_code': s(row.stock_code), 'date': s(row.date),
                'broker': s(row.broker), 'report_type': s(row.report_type), 'n_sentences': int(row.n_sentences),
                'n_queries': int(row.n_queries), 'n_edges': int(row.n_edges), 'model': s(row.model)}
        nvec = [int(c.at[rid, k]) for k in nk]
        rep = build_report(meta, nvec, int(c.at[rid, 'N_ALL']), ev_map.get(rid, []), sent_map.get(rid, {}))
        if len(rep['edges']) != int(row.n_edges):
            raise SystemExit(f'{rid}：聚合后的边数 {len(rep["edges"])} ≠ reports.n_edges {row.n_edges}')
        sub = data_dir / 'reports' / rid[:2]
        if sub not in made:
            sub.mkdir(exist_ok=True)
            made.add(sub)
        (sub / f'{rid}.js').write_text(f'window.__ALC_REPORT__({dumps(rid)},{dumps(rep)});\n', encoding='utf-8')

    # ---- 索引
    comp = (r.groupby(['stock_code', 'company']).size().rename('k').reset_index()
            .sort_values(['stock_code', 'k', 'company'], ascending=[True, False, True]))
    names = comp.drop_duplicates('stock_code').set_index('stock_code').company
    n_by_code = r.stock_code.value_counts()
    codes = sorted(names.index)
    companies = [{'code': cd, 'name': s(names[cd]), 'n': int(n_by_code[cd])} for cd in codes]
    cpos = {cd: i for i, cd in enumerate(codes)}
    bc = r.broker.fillna('').value_counts()
    brokers = sorted(bc.index, key=lambda b: (-bc[b], b))
    bpos = {b: i for i, b in enumerate(brokers)}
    ri = r.assign(cidx=r.stock_code.map(cpos)).sort_values(['cidx', 'date', 'report_id'], kind='stable')
    reports = {'id': [], 'company': [], 'broker': [], 'date': [], 'n': [], 't': []}
    for row in ri.itertuples(index=False):
        reports['id'].append(row.report_id)
        reports['company'].append(int(row.cidx))
        reports['broker'].append(bpos[s(row.broker)])
        reports['date'].append(s(row.date))
        reports['n'].append([int(c.at[row.report_id, k]) for k in nk])
        reports['t'].append(int(c.at[row.report_id, 'N_ALL']))
    meta = {
        'n_reports': len(r), 'n_reports_with_edges': int((counts.N_ALL > 0).sum()),
        'n_links': int(len(D['edges'].drop_duplicates(['report_id', 'cause', 'effect']))), 'n_evidence': int(len(D['edges'])),
        'generated': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'categories': [{'name': cn, 'terms': CATEGORIES[cn]} for cn in CAT_NAMES],
        'mean_n': [round(float(counts[k].mean()), 4) for k in nk],
    }
    idx = {'meta': meta, 'companies': companies, 'brokers': brokers, 'reports': reports}
    (data_dir / 'index.js').write_text(f'window.__ALC_INDEX__({dumps(idx)});\n', encoding='utf-8')

    files = [p for p in out.rglob('*') if p.is_file()]
    return {'n_reports': len(r), 'n_files': len(files), 'size': human(sum(p.stat().st_size for p in files))}
