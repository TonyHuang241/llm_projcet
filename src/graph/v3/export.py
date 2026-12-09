"""抽取版本 v3 的逻辑链导出成精简的数据集：只读库的成品（<库>/data/reports.parquet 定研报范围、cache/reports/ 下各篇存档）
和文本版本 v4 的句子表，不调用大模型、不改库。去掉 token、耗时、失败记录、指纹、削词尾的中间步骤、层数和展开过程的诊断信息，
只留画连接、看原文、看交给模型的目标词和逻辑词需要的内容。数据字典和抽取规则写在输出目录的 README.md（手写，不由本脚本生成）。

输出（默认 C:/Users/win11/projects/academic_research/academic_data/cn_analyst_reports_logic_chain/，只覆盖下面五个文件）：
  reports.parquet    每篇一行：report_id、stock_code、company、date、broker、report_type、n_sentences、n_queries、
                     n_edges（不同的 (cause, effect) 数）、model
  queries.parquet    每次提问一行（一个（目标词, 目标句）调用一次大模型）：report_id、target、category、sent_id、
                     logic_words（list<string>）、factors（list<string>：模型原样返回的因素，未经核对；调用最终失败的为空值）
  edges.parquet      每条边证据一行：report_id、cause、effect、effect_category、sent_id、factor_sent_id、raw_factor
  nodes.parquet      每篇每个概念一行：report_id、node、is_seed、category、n_sentences、n_queries、n_in_edges、n_out_edges
  （库的 reports 表有 title 列，但文本版本 v4 的元数据表不记标题、全是空字符串，不导出）
  sentences.parquet  发给模型的句子（每次提问的目标句和它的上一句、下一句，去重）：report_id、sent_id、para_id、text
各表按 report_id 排序，篇内保持存档里的顺序（句子按 sent_id）。

写之前逐项核对（不通过就报错退出、不写文件）：存档的边、节点、调用条数和库的 parquet 一致；边全是第 0 层；每条边能在
queries 里找到对应的提问；每个用到的 sent_id 都在 sentences 里；sentences 的 text 和存档记的目标句、因素所在句逐字相同；
raw_factor 规范化后是因素所在句的连续片段。

在仓库根目录运行：python -m src.graph.v3.export [--out-dir <目录>]
"""
import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.config import graph_dir
from src.text.load import load_sentences

from . import TEXT_VERSION
from .common import DagOut, squash
from .extract import archive_path
from .rules import read_seed_categories

VERSION = 'v3'
DEFAULT_OUT = Path(r'C:\Users\win11\projects\academic_research\academic_data\cn_analyst_reports_logic_chain')

SCHEMAS = {
    'reports': pa.schema([('report_id', pa.string()), ('stock_code', pa.string()), ('company', pa.string()),
                          ('date', pa.string()), ('broker', pa.string()),
                          ('report_type', pa.string()), ('n_sentences', pa.int32()), ('n_queries', pa.int32()),
                          ('n_edges', pa.int32()), ('model', pa.string())]),
    'queries': pa.schema([('report_id', pa.string()), ('target', pa.string()), ('category', pa.string()),
                          ('sent_id', pa.int32()), ('logic_words', pa.list_(pa.string())),
                          ('factors', pa.list_(pa.string()))]),
    'edges': pa.schema([('report_id', pa.string()), ('cause', pa.string()), ('effect', pa.string()),
                        ('effect_category', pa.string()), ('sent_id', pa.int32()), ('factor_sent_id', pa.int32()),
                        ('raw_factor', pa.string())]),
    'nodes': pa.schema([('report_id', pa.string()), ('node', pa.string()), ('is_seed', pa.bool_()),
                        ('category', pa.string()), ('n_sentences', pa.int32()), ('n_queries', pa.int32()),
                        ('n_in_edges', pa.int32()), ('n_out_edges', pa.int32())]),
    'sentences': pa.schema([('report_id', pa.string()), ('sent_id', pa.int32()), ('para_id', pa.int32()),
                            ('text', pa.string())]),
}


def show(text):
    """句子的显示写法（同 rules.Doc 的 show）：连续空白压成一个空格、去首尾空白。发给模型的、存档里记的都是这个写法。"""
    return re.sub(r'\s+', ' ', text or '').strip()


def factor_text(f):
    """模型返回的一项因素转成字符串：本来是字符串的原样；偶尔不是字符串（核对时被拒）的按 JSON 写出。"""
    return f if isinstance(f, str) else json.dumps(f, ensure_ascii=False)


def read_archives(lib, rids):
    """库里各篇的存档结果（result）。库的 reports.parquet 里的研报都有有效存档（写输出时只写有效存档的研报）。"""
    out = {}
    for rid in rids:
        path = archive_path(lib, rid)
        if not path.exists():
            raise SystemExit(f'找不到 {rid} 的存档 {path}')
        obj = json.loads(path.read_text(encoding='utf-8'))
        if obj['report_id'] != rid:
            raise SystemExit(f'存档 {path} 记的 report_id 是 {obj["report_id"]}，不是 {rid}')
        out[rid] = obj['result']
    return out


def build(reports, results, cat_of):
    """存档 → 五张表的行（句子表先只给需要的 (report_id, sent_id)，文字之后再填）。"""
    rows = {k: [] for k in SCHEMAS}
    need = set()  # 要存的句子 (report_id, sent_id)
    for r in reports.itertuples(index=False):
        res = results[r.report_id]
        n_sent = int(res['stats']['n_sentences'])
        for c in res['calls']:
            sid = int(c['sent_id'])
            rows['queries'].append({'report_id': r.report_id, 'target': c['target'], 'category': cat_of.get(c['target']),
                                    'sent_id': sid, 'logic_words': list(c['logic_words']),
                                    'factors': None if c['failed'] else [factor_text(f) for f in (c['result'] or [])]})
            need.update((r.report_id, s) for s in (sid - 1, sid, sid + 1) if 1 <= s <= n_sent)
        for e in res['edges']:
            if e['layer'] != 0:
                raise SystemExit(f'{r.report_id} 有第 {e["layer"]} 层的边：导出只按 DEPTH = 1（全是第 0 层）设计，'
                                 f'加深后要先补上 layer 列')
            rows['edges'].append({'report_id': r.report_id, 'cause': e['cause'], 'effect': e['effect'],
                                  'effect_category': cat_of.get(e['effect']), 'sent_id': int(e['sent_id']),
                                  'factor_sent_id': int(e['factor_sent_id']), 'raw_factor': e['raw_factor'],
                                  '_sentence': e['sentence'], '_factor_sentence': e['factor_sentence']})
        for n in res['nodes']:
            rows['nodes'].append({'report_id': r.report_id, 'node': n['node'], 'is_seed': bool(n['is_seed']),
                                  'category': cat_of.get(n['node']) if n['is_seed'] else None,
                                  'n_sentences': n['n_sentences'], 'n_queries': n['n_calls'],
                                  'n_in_edges': n['n_in_edges'], 'n_out_edges': n['n_out_edges']})
        rows['reports'].append({'report_id': r.report_id, 'stock_code': r.stock_code, 'company': r.company,
                                'date': r.date, 'broker': r.broker, 'report_type': r.report_type,
                                'n_sentences': n_sent, 'n_queries': len(res['calls']),
                                'n_edges': int(res['stats']['n_edges']), 'model': r.model or None})
    return rows, need


def check(lib_data, rows, text_of):
    """导出前的核对，不通过就报错退出。"""
    errs = []
    for name, lib_name in (('edges', 'edges'), ('nodes', 'nodes'), ('queries', 'calls'), ('reports', 'reports')):
        n_lib = pq.ParquetFile(lib_data / f'{lib_name}.parquet').metadata.num_rows
        if n_lib != len(rows[name]):
            errs.append(f'{name} 有 {len(rows[name])} 行，库的 {lib_name}.parquet 有 {n_lib} 行')
    asked = {(q['report_id'], q['target'], q['sent_id']) for q in rows['queries']}
    no_q = [e for e in rows['edges'] if (e['report_id'], e['effect'], e['sent_id']) not in asked]
    if no_q:
        errs.append(f'{len(no_q)} 条边在 queries 里找不到对应的提问')
    miss = {(e['report_id'], s) for e in rows['edges'] for s in (e['sent_id'], e['factor_sent_id'])} - text_of.keys()
    if miss:
        errs.append(f'{len(miss)} 个边用到的句子不在 sentences 里')
    diff = [e for e in rows['edges'] if (e['report_id'], e['sent_id']) in text_of and
            (text_of[e['report_id'], e['sent_id']] != e['_sentence'] or
             text_of.get((e['report_id'], e['factor_sent_id'])) != e['_factor_sentence'])]
    if diff:
        errs.append(f'{len(diff)} 条边的目标句或因素所在句和句子表的文字不同，例如 {diff[0]["report_id"]} 第 {diff[0]["sent_id"]} 句')
    notin = [e for e in rows['edges'] if squash(e['raw_factor']) not in squash(text_of.get((e['report_id'], e['factor_sent_id']), ''))]
    if notin:
        errs.append(f'{len(notin)} 条边的 raw_factor 不在因素所在句里')
    no_cat = sum(e['effect_category'] is None for e in rows['edges']) + sum(q['category'] is None for q in rows['queries'])
    if no_cat:
        errs.append(f'{no_cat} 个目标词在种子词清单里找不到大类')
    if errs:
        raise SystemExit('核对没有通过：\n  ' + '\n  '.join(errs))


def main(argv=None):
    ap = argparse.ArgumentParser(description='把抽取版本 v3 的逻辑链导出成精简的五张表')
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_OUT, help=f'输出目录（默认 {DEFAULT_OUT}）')
    args = ap.parse_args(argv)
    t0 = time.time()
    lib = DagOut(graph_dir(VERSION))
    cat_of = {w: c for c, ws in read_seed_categories().items() for w in ws}

    reports = pd.read_parquet(lib.data / 'reports.parquet',
                              columns=['report_id', 'stock_code', 'company', 'date', 'broker', 'report_type', 'model'])
    reports = reports.sort_values('report_id', kind='stable').reset_index(drop=True)
    results = read_archives(lib, reports.report_id)
    print(f'读入库的 {len(reports)} 篇存档（{time.time() - t0:.0f} 秒）')
    rows, need = build(reports, results, cat_of)

    sents = load_sentences(TEXT_VERSION, report_ids=set(reports.report_id))
    sents = sents[[k in need for k in zip(sents.report_id, sents.sent_id)]]
    if len(sents) != len(need):
        raise SystemExit(f'要存 {len(need)} 句，句子表里只找到 {len(sents)} 句')
    rows['sentences'] = [{'report_id': a, 'sent_id': int(b), 'para_id': int(c), 'text': show(d)}
                         for a, b, c, d in zip(sents.report_id, sents.sent_id, sents.para_id, sents.text)]
    text_of = {(x['report_id'], x['sent_id']): x['text'] for x in rows['sentences']}
    print(f'句子表取出 {len(sents)} 句（{time.time() - t0:.0f} 秒）')

    check(lib.data, rows, text_of)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, schema in SCHEMAS.items():
        table = pa.Table.from_pylist([{k: x[k] for k in schema.names} for x in rows[name]], schema=schema)
        pq.write_table(table, args.out_dir / f'{name}.parquet', compression='zstd')
        size = (args.out_dir / f'{name}.parquet').stat().st_size / 1024 / 1024
        print(f'  {name}.parquet：{table.num_rows} 行，{size:.1f} MB')
    print(f'写到 {args.out_dir}（{time.time() - t0:.0f} 秒）')


if __name__ == '__main__':
    main()
