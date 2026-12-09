"""第一步 text：原始研报 txt → 句子表分片和元数据表。可以断点接续、只处理新增或改动过的文件。

输入：config.json 的 raw_dir（academic_data/cn_analyst_reports/）下每个年份目录 <YYYY>/ 里的全部 *.txt（<YYYY>/<MM>/<DD>/<GUID>.txt，
report_id = 文件名）。每个年份目录各自当作一个根目录（同仓库文本版本 v4 的 TXT_DIR）：元数据的 file 是相对年份目录的路径
（MM/DD/<GUID>.txt），发布日期取年份目录名里的年份加月、日两级子目录（meta.parse_meta、report_row）。raw_dir 下不是四位数字的
目录和直接放在 raw_dir 里的文件不读。

做法：
  1. 扫描全部 txt，记下每个文件相对 raw_dir 的路径（src_file，如 2024/01/02/<GUID>.txt）、大小、修改时间（mtime_ns）。
  2. 和已处理的记录比（记录就是 output/text/meta/ 下各分片的行：每个处理过的文件一行，含 src_file、size、mtime_ns，同一个文件
     有几条时以编号最大的分片为准）：没有记录、大小或修改时间变了、上次读取失败的文件要处理，其余跳过。
  3. 要处理的文件按路径排序，多进程逐篇清洗（clean.process_file，规则同 v4），主进程按原顺序收结果、逐篇切句并核对
     （clean.report_sentences：各句相连等于去空白后的整篇文字，对不上直接报错、整个步骤停下，同 v4）。每攒够 text_shard_files 篇
     写一个分片：先写句子分片 sentences/part-NNNNN.parquet，再写元数据分片 meta/part-NNNNN.parquet（都先写临时文件再改名）；
     元数据分片在才算这个分片完成。中断时最多丢掉正在攒的那一片，重跑同一条命令接着做。
  4. 合并：对当前存在、且已按当前内容处理过的全部文件（不只是这次处理的），按路径顺序取各自最新的元数据行，再在整个语料上
     依次调用 meta.fill_analysts（有编号没有姓名的分析师）、meta.fill_stocks（统一公司名、给没认出代码的个股研报补代码），和 v4 的
     clean.main 完全一样（这两步依赖全部研报，所以每次都从各分片里补之前的原始值重新算），写 output/text/reports.parquet。
     不同路径下有同名文件（同一个 report_id）时报错停下。

产物（output/text/）：
  sentences/part-NNNNN.parquet  句子分片，列同 v4 的句子表：report_id、sent_id、para_id、para_to、sent_in_para、section、text
  meta/part-NNNNN.parquet       元数据分片：v4 元数据表的各列（补之前的原始值）+ src_file、size、mtime_ns、analyst_pairs
                                （{执业证书编号: 姓名} 的 JSON，供 fill_analysts 用）；这就是“已处理文件清单”
  reports.parquet               合并、补全后的元数据表：v4 元数据表的各列 + src_file、shard（这篇当前的句子在哪个分片）
  failed_files.jsonl            读取或清洗出错的文件（下次运行重试）
v4 的段落表、预览 txt 不写（下游用不到）。
"""
import json
import multiprocessing as mp
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .clean import REPORT_SCHEMA, SENTENCE_SCHEMA, nchars, process_file, read_text, report_sentences
from .llm import append_jsonl
from .meta import META_COLUMNS, fill_analysts, fill_stocks

YEAR_DIR_RE = re.compile(r'\d{4}')
SHARD_RE = re.compile(r'part-(\d{5,})\.parquet')
FILE_COLS = [('src_file', pa.string()), ('size', pa.int64()), ('mtime_ns', pa.int64())]
META_SCHEMA = pa.schema(list(REPORT_SCHEMA) + FILE_COLS + [('analyst_pairs', pa.string())])
MERGED_SCHEMA = pa.schema(list(REPORT_SCHEMA) + [('src_file', pa.string()), ('shard', pa.int64())])
MAX_POOL = 60  # Windows 上一个进程池最多等待 63 个句柄，进程数超过约 60 会报错
CHUNK = 16  # 每次交给一个进程的文件数


# ==================== 扫描和已处理记录 ====================

def scan(cfg):
    """raw_dir 下各年份目录里的全部 txt，按路径排序：[(路径, 年份目录, src_file, 大小, mtime_ns)]。"""
    if not cfg.raw_dir.exists():
        raise SystemExit(f'找不到原始研报目录 {cfg.raw_dir}（config.json 的 data_root + data.raw_dir）')
    years = sorted(d for d in cfg.raw_dir.iterdir() if d.is_dir() and YEAR_DIR_RE.fullmatch(d.name))
    out = []
    for root in years:
        for f in sorted(root.rglob('*.txt')):
            st = f.stat()
            out.append((f, root, f.relative_to(cfg.raw_dir).as_posix(), st.st_size, st.st_mtime_ns))
    return out


def shard_ids(d):
    return sorted(int(m.group(1)) for p in d.glob('part-*.parquet') if (m := SHARD_RE.fullmatch(p.name))) if d.exists() else []


def shard_name(i):
    return f'part-{i:05d}.parquet'


def read_records(cfg):
    """已处理的记录：{src_file: 元数据行（dict，含 shard）}，同一个文件有几条时取编号最大的分片里的。只认句子分片也在的分片。"""
    rec = {}
    for i in shard_ids(cfg.meta_shards):
        if not (cfg.sent_shards / shard_name(i)).exists():
            continue
        for r in pq.read_table(cfg.meta_shards / shard_name(i)).to_pylist():
            r['shard'] = i
            rec[r['src_file']] = r
    return rec


def write_atomic(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    pq.write_table(table, tmp)
    os.replace(tmp, path)


# ==================== 逐篇处理（多进程） ====================

def report_row(f, root, status, meta=None, n_paragraphs=0, n_chars=0, n_sentences=0):
    """元数据表的一行；没有正文或读取失败的文件只有 report_id、file、date、status。（同 v4 clean.py 的 report_row）"""
    meta = meta or {}
    parts = f.relative_to(root).parts[:-1]
    year = re.search(r'(?:19|20)\d{2}', root.name)
    date = year.group(0) + parts[-2] + parts[-1] if year and len(parts) >= 2 and parts[-2].isdigit() and parts[-1].isdigit() else ''
    return {'report_id': f.stem, 'file': f.relative_to(root).as_posix(), 'date': meta.get('date') or date,
            **{k: meta.get(k, False if k == 'is_stock_report' else '') for k in META_COLUMNS if k != 'date'},
            'status': status, 'n_paragraphs': n_paragraphs, 'n_chars': n_chars,
            'n_sentences': n_sentences}


def _work(job):
    """在子进程里处理一篇，返回 (process_file 的结果, 错误信息)；单个文件出错只记下来，不影响其他文件（同 v4）。"""
    path, root = job
    try:
        return process_file(path, root), None
    except Exception as e:  # noqa: BLE001
        return None, f'{type(e).__name__}: {e}'


def run_files(jobs, workers):
    """按 jobs 的顺序逐篇给出 (结果, 错误信息)；workers > 1 时用进程池并行，结果仍按原顺序返回。"""
    if workers <= 1:
        for j in jobs:
            yield _work(j)
        return
    with mp.Pool(workers) as pool:
        yield from pool.imap(_work, jobs, chunksize=CHUNK)


def default_text_workers():
    n = os.cpu_count() or 1
    return min(n, MAX_POOL) if os.name == 'nt' else n


def progress(total):
    try:
        from tqdm import tqdm
        return tqdm(total=total, unit='篇', dynamic_ncols=True, smoothing=0.05, file=sys.stderr)
    except ImportError:
        return None


# ==================== 主流程 ====================

def select(files, rec, report_ids=None):
    """要处理的文件和分类计数：没有记录的（new）、大小或修改时间变了的（changed）、上次读取失败的（failed）；其余 unchanged。"""
    want = {x.upper() for x in report_ids} if report_ids else None
    todo, cnt = [], Counter()
    for item in files:
        f, _, src, size, mtime = item
        if want is not None and f.stem.upper() not in want:
            continue
        r = rec.get(src)
        kind = ('new' if r is None else 'changed' if (r['size'], r['mtime_ns']) != (size, mtime)
                else 'failed' if r['status'] == 'failed' else 'unchanged')
        cnt[kind] += 1
        if kind != 'unchanged':
            todo.append(item)
    return todo, cnt


def run(cfg, report_ids=None, limit=None, dry_run=False):
    """text 步骤。report_ids：只看文件名（report_id）在其中的文件；limit：这次最多处理多少个待处理文件（按路径顺序取前 limit 个）；
    dry_run：只统计要处理的文件数，不写任何东西。"""
    t0 = time.time()
    files = scan(cfg)
    if not files:
        raise SystemExit(f'{cfg.raw_dir} 的年份目录下没有 .txt 文件')
    rec = read_records(cfg)
    todo, cnt = select(files, rec, report_ids)
    if report_ids:
        found = {f.stem.upper() for f, *_ in files}
        miss = [x for x in report_ids if x.upper() not in found]
        if miss:
            print(f'注意：{len(miss)} 个 report_id 在原始目录里找不到对应的 txt：{"、".join(miss[:10])}')
    n_todo = len(todo)
    if limit is not None:
        todo = todo[:limit]
    years = Counter(src.split('/')[0] for _, _, src, _, _ in files)
    print(f'原始目录 {cfg.raw_dir}：{len(files)} 个 txt（' + '，'.join(f'{y} 年 {n} 个' for y, n in sorted(years.items())) + '）'
          + (f'；按 --report-ids 只看 {sum(cnt.values())} 个' if report_ids else ''))
    print(f'已处理且没变 {cnt["unchanged"]} 个；待处理 {n_todo} 个（新文件 {cnt["new"]}、改动过 {cnt["changed"]}、上次出错 {cnt["failed"]}）'
          + (f'，按 --limit 这次只处理前 {len(todo)} 个' if limit is not None and n_todo > len(todo) else ''))
    if dry_run:
        print('只做了统计（--dry-run），没有清洗、没有写文件')
        return
    if todo:
        process(cfg, todo, rec)
        rec = read_records(cfg)
    merge(cfg, files, rec)
    print(f'text 用时 {time.time() - t0:.0f} 秒')


def process(cfg, todo, rec):
    """逐篇清洗、切句，每 text_shard_files 篇写一个分片。"""
    workers = cfg.text_workers or default_text_workers()
    workers = max(1, min(workers, MAX_POOL if os.name == 'nt' else workers, len(todo) // CHUNK or 1))
    print(f'清洗 {len(todo)} 个文件，' + (f'{workers} 个进程并行' if workers > 1 else '单进程')
          + f'，每 {cfg.text_shard_files} 篇写一个分片')
    next_id = max(shard_ids(cfg.meta_shards) + shard_ids(cfg.sent_shards) + [0]) + 1
    meta_rows, sent_rows, status, n_cross, n_written = [], [], Counter(), 0, 0
    bar = progress(len(todo))

    def flush():
        nonlocal next_id, meta_rows, sent_rows, n_written
        if not meta_rows:
            return
        name = shard_name(next_id)
        write_atomic(pa.Table.from_pylist(sent_rows, SENTENCE_SCHEMA), cfg.sent_shards / name)
        write_atomic(pa.Table.from_pylist(meta_rows, META_SCHEMA), cfg.meta_shards / name)  # 元数据分片写完，这个分片才算完成
        n_written += len(meta_rows)
        msg = f'分片 {name}：{len(meta_rows)} 篇、{len(sent_rows)} 句；本次已写 {n_written}/{len(todo)} 篇'
        if bar is not None:
            bar.write(msg)
        else:
            print(msg, flush=True)
        next_id += 1
        meta_rows, sent_rows = [], []

    try:
        for (f, root, src, size, mtime), (res, err) in zip(todo, run_files([(f, root) for f, root, *_ in todo], workers)):
            file_cols = {'src_file': src, 'size': size, 'mtime_ns': mtime}
            if err:  # 单个文件出错（读不了、格式异常）记下来继续，下次运行重试
                status['failed'] += 1
                append_jsonl(cfg.text_failed, {'src_file': src, 'error': err, 'time': time.strftime('%Y-%m-%d %H:%M:%S')})
                meta_rows.append({**report_row(f, root, 'failed'), **file_cols, 'analyst_pairs': ''})
            else:
                st, meta, paras, _, _ = res
                sents = report_sentences(f.stem, paras)  # 整篇去空白后切句并核对（对不上时抛错，整个步骤停下，同 v4）
                st = st if paras or st != 'ok' else 'empty'
                status[st] += 1
                n_cross += sum(r['para_to'] != r['para_id'] for r in sents)
                row = report_row(f, root, st, meta, len(paras), sum(nchars(p['text']) for p in paras), len(sents))
                pairs = meta.get('analyst_pairs') or {}
                meta_rows.append({**row, **file_cols, 'analyst_pairs': json.dumps(pairs, ensure_ascii=False) if pairs else ''})
                sent_rows += sents
            if bar is not None:
                bar.update()
            if len(meta_rows) >= cfg.text_shard_files:
                flush()
        flush()
    finally:
        if bar is not None:
            bar.close()
    print(f'本次清洗 {len(todo)} 个文件：有正文 {status["ok"]}、空文件/扫描件/乱码/外文 {status["empty"]}、读取失败 {status["failed"]}'
          + (f'（记在 {cfg.text_failed.name}）' if status['failed'] else '') + f'；跨段落的句子 {n_cross} 句；'
          '每篇的句子相连都等于去空白后的整篇文字')


def merge(cfg, files, rec):
    """对当前存在、且已按当前内容处理过的全部文件重建元数据表：按路径顺序取各自的原始元数据行，在整个语料上 fill_analysts、
    fill_stocks（同 v4 clean.main），写 output/text/reports.parquet。"""
    rows, stale, pairs = [], 0, {}
    for f, root, src, size, mtime in files:
        r = rec.get(src)
        if r is None:
            continue
        if (r['size'], r['mtime_ns']) != (size, mtime):  # 改动过、还没重新处理的文件：等处理了再进表
            stale += 1
            continue
        row = {k: r[k] for k in REPORT_SCHEMA.names}
        row.update(src_file=src, shard=r['shard'])
        rows.append(row)
        if r['analyst_pairs']:
            pairs[row['report_id']] = json.loads(r['analyst_pairs'])
    gone = len(set(rec) - {src for _, _, src, _, _ in files})
    dup = [k for k, v in Counter(r['report_id'] for r in rows).items() if v > 1]
    if dup:
        where = {k: [r['src_file'] for r in rows if r['report_id'] == k] for k in dup[:5]}
        raise SystemExit(f'{len(dup)} 个 report_id 在原始目录里有不止一个文件（report_id 必须唯一，请删掉重复的）：{where}')
    # 全部处理完后，用其他研报里认出的对应关系再补一遍：有编号没有姓名的分析师；纯文本里没有代码或公司名的个股研报（同 v4）
    n_analysts = fill_analysts(rows, pairs)
    changed = set(fill_stocks(rows, lambda r: read_text(cfg.raw_dir / r['src_file'])[0]))
    write_atomic(pa.Table.from_pylist(rows, MERGED_SCHEMA), cfg.text_reports)
    st = Counter(r['status'] for r in rows)
    ok = [r for r in rows if r['status'] == 'ok']
    print(f'元数据表 {cfg.text_reports}：{len(rows)} 篇（有正文 {st["ok"]}、空文件等 {st["empty"]}、读取失败 {st["failed"]}）'
          + (f'；另有 {stale} 个文件改动过、还没重新处理，暂不进表' if stale else '')
          + (f'；记录里有 {gone} 个文件已不在原始目录，不进表' if gone else ''))
    print(f'在整个语料上补全：补了分析师姓名 {n_analysts} 篇，改了公司名或代码 {len(changed)} 篇；有正文的研报里个股研报 '
          f'{sum(bool(r["is_stock_report"]) for r in ok)} 篇、认出股票代码的 {sum(bool(r["stock_code"]) for r in ok)} 篇')


# ==================== 给下游读 ====================

def read_reports(cfg):
    """合并后的元数据表（pandas.DataFrame）；没有时停下说明。"""
    if not cfg.text_reports.exists():
        raise SystemExit(f'找不到 {cfg.text_reports}：请先运行 run.py --step text')
    return pq.read_table(cfg.text_reports).to_pandas()


SENT_COLS = ['report_id', 'sent_id', 'para_id', 'para_to', 'sent_in_para', 'section', 'text']


def load_sentences(cfg, report_ids, shard_of):
    """这些研报的句子行（pandas.DataFrame，列 SENT_COLS，按 report_id、sent_id 排序）。shard_of：{report_id: 分片编号}
    （元数据表的 shard 列），每篇只从它当前的分片里读（改动过的文件重新处理后，旧分片里的旧句子不再用）。"""
    by_shard = {}
    for rid in report_ids:
        by_shard.setdefault(int(shard_of[rid]), []).append(rid)
    parts = []
    for i, rids in sorted(by_shard.items()):
        t = pq.read_table(cfg.sent_shards / shard_name(i), filters=[('report_id', 'in', rids)])
        parts.append(t.to_pandas())
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype='object') for c in SENT_COLS})
    df = pd.concat(parts, ignore_index=True)[SENT_COLS]
    df['section'] = df['section'].fillna('')
    df['text'] = df['text'].fillna('')
    return df.sort_values(['report_id', 'sent_id'], kind='stable').reset_index(drop=True)
