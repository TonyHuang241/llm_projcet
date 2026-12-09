"""第三步 export：把还不在最终数据集里的有效存档，按最终数据集的格式追加进五张表。从仓库的 src/graph/v3/export.py 移植：
表结构（SCHEMAS）、各列的取法（build）、句子的显示写法（show）、导出前的核对（check）都与它相同，不同的只是数据从哪里来、
怎么写：读本子项目 output/extract/reports/ 下的各篇存档和 output/text/ 的元数据表、句子分片，和最终数据集里已有的五张表合并后写回。
不调用大模型。最终数据集的数据字典和抽取规则见它目录里手写的 README.md（本步骤从不写它）。

做法：
  1. 最终数据集目录 = config.json 的 data_root + data.logic_chain_dir（命令行 --out-dir 换成别的目录：读那个目录里已有的表、
     也只写那个目录；测试时先把最终数据集复制一份，再用 --out-dir 指向副本）。读 reports.parquet 里已有的 report_id。
  2. 存档目录里 report_id 不在最终数据集里的存档，用当前的规则和 text 步骤的句子重算指纹，对得上的才导出（对不上的、元数据表里
     已经没有这篇的跳过并说明）。--report-ids 只导出这些研报，--limit N 只导出按 report_id 排序的前 N 篇。一篇都没有时什么都不写。
  3. 按 build 生成新研报的行：reports（元数据取自 text 步骤的元数据表，model 取存档 stats 的 model，空字符串记为空值）、
     queries（factors 为模型原样返回的数组，非字符串的项按 JSON 写出，调用最终失败的为空值）、edges、nodes、sentences（只存发给
     过模型的句子：每次提问的目标句和它的上一句、下一句，去重；文字用 show 的写法）。
  4. 核对（不通过就报错退出、不写文件）：各篇的提问数、节点数、不同的 (cause, effect) 数和存档 stats 一致；边全是第 0 层；每条边能在
     queries 里找到对应的提问；每个用到的 sent_id 都在 sentences 里；sentences 的文字和存档记的目标句、因素所在句逐字相同；
     raw_factor 规范化后是因素所在句的连续片段；目标词都有大类。
  5. 合并：读出已有的五张表（列名、类型要和 SCHEMAS 一致），确认新研报的 report_id 和已有的不重叠，上下拼接后按 report_id 稳定排序
     （已有各篇的篇内顺序不变，新研报篇内保持存档里的顺序，句子按 sent_id），五张表先各写一个临时文件（同一目录下的
     <表名>.parquet.tmp），五个都写成功后再逐个改名替换原文件。目录里一张表都没有时当作空数据集（新建）；只有一部分表时报错。
     写完在 output/export_history.jsonl 记一行（时间、目录、篇数、report_id）。
"""
import json
import os
import re
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import DEPTH
from .common import squash
from .extract import Report, archive_base, archive_sig, archived_ids, final_report_ids, listing, read_archive
from .rules import Rules, read_seed_categories
from .text import load_sentences, read_reports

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
META_KEYS = ('company', 'stock_code', 'date', 'broker', 'report_type')  # reports 表里取自元数据表的列（缺失记空字符串，同 v3）


def show(text):
    """句子的显示写法（同 rules.Doc 的 show）：连续空白压成一个空格、去首尾空白。发给模型的、存档里记的都是这个写法。"""
    return re.sub(r'\s+', ' ', text or '').strip()


def factor_text(f):
    """模型返回的一项因素转成字符串：本来是字符串的原样；偶尔不是字符串（核对时被拒）的按 JSON 写出。"""
    return f if isinstance(f, str) else json.dumps(f, ensure_ascii=False)


def build(reports, results, cat_of):
    """存档 → 五张表的行（同 v3 export.py 的 build；句子表先只给需要的 (report_id, sent_id)，文字之后再填）。
    reports：按 report_id 排序的 [(report_id, 元数据行 dict)]；results：{report_id: 存档的 result}。"""
    rows = {k: [] for k in SCHEMAS}
    need = set()  # 要存的句子 (report_id, sent_id)
    for rid, meta in reports:
        res = results[rid]
        meta = {k: meta.get(k) or '' for k in META_KEYS}
        n_sent = int(res['stats']['n_sentences'])
        for c in res['calls']:
            sid = int(c['sent_id'])
            rows['queries'].append({'report_id': rid, 'target': c['target'], 'category': cat_of.get(c['target']),
                                    'sent_id': sid, 'logic_words': list(c['logic_words']),
                                    'factors': None if c['failed'] else [factor_text(f) for f in (c['result'] or [])]})
            need.update((rid, s) for s in (sid - 1, sid, sid + 1) if 1 <= s <= n_sent)
        for e in res['edges']:
            if e['layer'] != 0:
                raise SystemExit(f'{rid} 有第 {e["layer"]} 层的边：导出只按 DEPTH = 1（全是第 0 层）设计，加深后要先补上 layer 列')
            rows['edges'].append({'report_id': rid, 'cause': e['cause'], 'effect': e['effect'],
                                  'effect_category': cat_of.get(e['effect']), 'sent_id': int(e['sent_id']),
                                  'factor_sent_id': int(e['factor_sent_id']), 'raw_factor': e['raw_factor'],
                                  '_sentence': e['sentence'], '_factor_sentence': e['factor_sentence']})
        for n in res['nodes']:
            rows['nodes'].append({'report_id': rid, 'node': n['node'], 'is_seed': bool(n['is_seed']),
                                  'category': cat_of.get(n['node']) if n['is_seed'] else None,
                                  'n_sentences': n['n_sentences'], 'n_queries': n['n_calls'],
                                  'n_in_edges': n['n_in_edges'], 'n_out_edges': n['n_out_edges']})
        rows['reports'].append({'report_id': rid, 'stock_code': meta['stock_code'], 'company': meta['company'],
                                'date': meta['date'], 'broker': meta['broker'], 'report_type': meta['report_type'],
                                'n_sentences': n_sent, 'n_queries': len(res['calls']),
                                'n_edges': int(res['stats']['n_edges']), 'model': res['stats']['model'] or None})
    return rows, need


def check(rows, text_of, results):
    """导出前的核对，不通过就报错退出（同 v3 export.py 的 check；和库里四张表比行数的那一项换成和各篇存档的 stats 比）。"""
    errs = []
    by = {k: {} for k in ('queries', 'nodes')}
    pairs = {}
    for k in by:
        for x in rows[k]:
            by[k][x['report_id']] = by[k].get(x['report_id'], 0) + 1
    for e in rows['edges']:
        pairs.setdefault(e['report_id'], set()).add((e['cause'], e['effect']))
    for rid, res in results.items():
        st = res['stats']
        if by['queries'].get(rid, 0) != st['n_calls'] or by['nodes'].get(rid, 0) != st['n_nodes'] \
                or len(pairs.get(rid, ())) != st['n_edges']:
            errs.append(f'{rid} 的提问数、节点数或不同的 (cause, effect) 数和存档的 stats 不一致')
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
        raise SystemExit('核对没有通过：\n  ' + '\n  '.join(errs[:20]))


def same_schema(a, b):
    """两个表结构的列名、类型是否一致（list 的子字段名不算：pyarrow 写 list<item>，读回来是 list<element>）。"""
    norm = lambda t: pa.list_(norm(t.value_type)) if pa.types.is_list(t) else t
    return a.names == b.names and all(norm(x.type) == norm(y.type) for x, y in zip(a, b))


def read_existing(final_dir):
    """最终数据集里已有的五张表：{表名: pyarrow.Table}（按 SCHEMAS 转好类型）；一张都没有时为 None（空数据集）。"""
    paths = {k: final_dir / f'{k}.parquet' for k in SCHEMAS}
    have = [k for k, p in paths.items() if p.exists()]
    if not have:
        return None
    if len(have) != len(SCHEMAS):
        raise SystemExit(f'{final_dir} 里只有 {have}，缺 {[k for k in SCHEMAS if k not in have]}：五张表要么都有、要么都没有')
    out = {}
    for k, p in paths.items():
        t = pq.read_table(p)
        if not same_schema(t.schema, SCHEMAS[k]):
            raise SystemExit(f'{p} 的列或类型和导出格式不同：\n{t.schema}\n应为：\n{SCHEMAS[k]}')
        out[k] = t.cast(SCHEMAS[k])
    return out


def run(cfg, report_ids=None, limit=None, dry_run=False, out_dir=None):
    """export 步骤。out_dir：最终数据集目录（默认 config 的；命令行 --out-dir 覆盖，读和写都在那里）。report_ids、limit：只导出这些
    研报 / 前 N 篇。dry_run：只统计、核对，不写文件。返回导出的篇数。"""
    t0 = time.time()
    final_dir = Path(out_dir) if out_dir else cfg.final_dir
    existing_ids = final_report_ids(final_dir)
    cand = sorted(archived_ids(cfg.archives) - existing_ids)
    if report_ids:
        want = {x.upper() for x in report_ids}
        cand = [rid for rid in cand if rid.upper() in want]
    print(f'最终数据集 {final_dir}：已有 {len(existing_ids)} 篇；存档目录里不在其中的存档 {len(cand)} 篇'
          + ('（按 --report-ids 筛过）' if report_ids else ''))
    if not cand:
        print('没有要导出的研报，什么都没有写')
        return 0
    meta = read_reports(cfg)
    info = {r['report_id']: r for r in meta.to_dict('records')}
    gone = [rid for rid in cand if rid not in info]
    cand = [rid for rid in cand if rid in info]
    df = load_sentences(cfg, cand, {rid: info[rid]['shard'] for rid in cand})
    rows_of = {}
    for rid, sid, pid, idx, text in zip(df['report_id'], df['sent_id'], df['para_id'], df['sent_in_para'], df['text']):
        rows_of.setdefault(rid, []).append((int(sid), int(pid), int(idx), text))
    rules = Rules()
    base = archive_base(rules, DEPTH)
    results, invalid = {}, []
    for rid in cand:
        r = Report(rid, info[rid], rows_of.get(rid, []))
        if read_archive(cfg.archives, r, archive_sig(r, base)):
            results[rid] = r.result
        else:
            invalid.append(rid)
    if gone:
        print(f'跳过 {len(gone)} 篇：text 步骤的元数据表里已经没有这篇（原始文件删了或改了还没重新处理）：{listing(gone)}')
    if invalid:
        print(f'跳过 {len(invalid)} 篇：存档的指纹和当前的规则、句子对不上（句子文字变了，或规则改了），要重新 extract：{listing(invalid)}')
    ids = sorted(results)
    if limit is not None:
        ids = ids[:limit]
        results = {rid: results[rid] for rid in ids}
    if not ids:
        print('没有要导出的有效存档，什么都没有写')
        return 0
    cat_of = {w: c for c, ws in read_seed_categories().items() for w in ws}
    rows, need = build([(rid, info[rid]) for rid in ids], results, cat_of)
    sents = df[[k in need for k in zip(df.report_id, df.sent_id)]]
    if len(sents) != len(need):
        raise SystemExit(f'要存 {len(need)} 句，句子分片里只找到 {len(sents)} 句')
    rows['sentences'] = [{'report_id': a, 'sent_id': int(b), 'para_id': int(c), 'text': show(d)}
                         for a, b, c, d in zip(sents.report_id, sents.sent_id, sents.para_id, sents.text)]
    text_of = {(x['report_id'], x['sent_id']): x['text'] for x in rows['sentences']}
    check(rows, text_of, results)
    new = {k: pa.Table.from_pylist([{c: x[c] for c in s.names} for x in rows[k]], schema=s) for k, s in SCHEMAS.items()}
    print(f'新导出 {len(ids)} 篇：' + '，'.join(f'{k} {t.num_rows} 行' for k, t in new.items()) + '；核对通过')
    if dry_run:
        print('只做了统计和核对（--dry-run），没有写文件')
        return 0
    old = read_existing(final_dir)
    if old is not None:
        overlap = set(old['reports']['report_id'].to_pylist()) & set(ids)
        if overlap:
            raise SystemExit(f'新研报和最终数据集已有的重叠（不应发生）：{listing(sorted(overlap))}')
    final_dir.mkdir(parents=True, exist_ok=True)
    tmps = {k: final_dir / f'{k}.parquet.tmp' for k in SCHEMAS}
    try:
        for k in SCHEMAS:
            t = new[k] if old is None else pa.concat_tables([old[k], new[k]])
            t = t.take(pc.sort_indices(t, sort_keys=[('report_id', 'ascending')]))  # 稳定排序：篇内顺序不变
            pq.write_table(t, tmps[k], compression='zstd')
        for k in SCHEMAS:  # 五个临时文件都写好了才替换
            os.replace(tmps[k], final_dir / f'{k}.parquet')
    finally:
        for p in tmps.values():
            p.unlink(missing_ok=True)
    for k in SCHEMAS:
        n_old = 0 if old is None else old[k].num_rows
        n = pq.ParquetFile(final_dir / f'{k}.parquet').metadata.num_rows
        if n != n_old + new[k].num_rows:
            raise SystemExit(f'{k}.parquet 写完有 {n} 行，应为 {n_old} + {new[k].num_rows}')
        print(f'  {k}.parquet：{n_old} + {new[k].num_rows} = {n} 行')
    cfg.out.mkdir(parents=True, exist_ok=True)
    with cfg.export_history.open('a', encoding='utf-8') as f:
        f.write(json.dumps({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'final_dir': str(final_dir), 'n_reports': len(ids),
                            'rows': {k: new[k].num_rows for k in SCHEMAS}, 'report_ids': ids}, ensure_ascii=False) + '\n')
    print(f'写到 {final_dir}（{time.time() - t0:.0f} 秒）')
    return len(ids)
