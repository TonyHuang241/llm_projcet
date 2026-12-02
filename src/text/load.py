"""按文本版本读 text 步骤的成品：正文段落表和研报元数据表（路径由 src/text/store.py 给出：v1 是 data/hs300_2024_paragraphs.parquet、
data/hs300_2024_reports.parquet，新文本版本在 data/text/<文本版本>/），按元数据表选研报、按研报读入段落。下游步骤通过这里读，
不自己拼路径。段落表就是给下游的最终文本，这里不再筛文本，段落原样使用。
切片段的文本版本（v2）另有片段表（src/text/store.py 的 segments_table_path），按片段抽取的抽取版本用 load_segments 读。
切句的文本版本（v3、v4）另有句子表（src/text/store.py 的 sentences_table_path），用 load_sentences 读。"""
import hashlib
import re
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.config import DATA_DIR, DEFAULT_TEXT_VERSION
from src.text import store

META_COLS = ('file', 'date', 'broker', 'company', 'stock_code', 'title')
TABLE_COLS = ('date', 'broker', 'company', 'stock_code', 'report_type', 'analysts')  # 有元数据表时以它为准的研报信息
PREV_SENTENCES, PREV_CHARS = 2, 150  # 每段附带的前一段末尾（prev_tail）：句数、字数上限


def read_paragraphs(columns=None, version=DEFAULT_TEXT_VERSION):
    """文本版本的段落表（每行一个段落，原样读出），返回 pandas.DataFrame；columns 只读这些列。"""
    return pq.read_table(store.paths(version)[0], columns=columns).to_pandas()


def read_meta(columns=None, version=DEFAULT_TEXT_VERSION):
    """文本版本的研报元数据表（每篇研报一行，列见 src/text/v1/clean.py 开头），返回 pandas.DataFrame；columns 只读这些列。"""
    return pq.read_table(store.paths(version)[1], columns=columns).to_pandas()


def data_name(path):
    """说明文字里的数据文件名：相对 data/ 的路径（posix 写法，如 hs300_2024_reports.parquet、text/v2/reports.parquet）。"""
    try:
        return Path(path).resolve().relative_to(DATA_DIR.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def quarter_of(date):
    """YYYYMMDD -> 'YYYYQn'；日期缺失或格式不对时返回空串。"""
    return f'{date[:4]}Q{(int(date[4:6]) - 1) // 3 + 1}' if date and len(date) >= 6 and date[:6].isdigit() else ''


def tail(text):
    """段落末尾的几句，供下一段理解指代。"""
    parts = [s for s in re.split(r'(?<=[。！？；])', text) if s.strip()]
    return ''.join(parts[-PREV_SENTENCES:])[-PREV_CHARS:]


class Report:
    """一篇研报：rid、meta（研报信息）、paras（段落列表，每段含 report_id、para_id、text 等列和 prev_tail）。
    概念 DAG 抽取（src/graph/<版本>/extract.py）在上面依次挂上 chunks（合并后的块）、table（概念表）、raw_edges、
    edges、removed、level、stats。"""

    def __init__(self, rid, meta, paras):
        self.rid, self.meta, self.paras = rid, meta, paras
        self.table = {}

    def para(self, pid):
        return next(p for p in self.paras if p['para_id'] == pid)


def select_reports(text_version, select, min_per_quarter=1):
    """按文本版本的元数据表筛选要抽取的研报，返回 ({report_id: 元数据表的一行}, 说明)。
    元数据表不存在时直接停下：不筛选就全部抽取的话，调用大模型的次数会多出几十倍。
    min_per_quarter：select 选中的研报再按（股票代码, 发布季度）分组，一组里不足这么多篇的整组不抽（同一家公司同一个季度
    只有 1 篇时没有别的研报可比）；没有股票代码或日期的研报不分组、原样保留。"""
    _, reports_path = store.paths(text_version)
    if not reports_path.exists():
        raise SystemExit(f'找不到文本版本 {text_version} 的研报元数据表 {reports_path}：请先运行 python run.py text --version {text_version} '
                         '生成（它和段落表一起写出）')
    rows = [r for r in pq.read_table(reports_path).to_pylist() if r.get('status', 'ok') == 'ok']
    keep = {r['report_id']: r for r in rows if select is None or select(r)}
    note = f'研报元数据表 {data_name(reports_path)}：有正文的 {len(rows)} 篇里选中 {len(keep)} 篇'
    if min_per_quarter and min_per_quarter > 1:
        group = lambda r: (r.get('stock_code'), quarter_of(r.get('date')))
        size = defaultdict(int)
        for r in keep.values():
            size[group(r)] += 1
        thin = {rid for rid, r in keep.items() if all(group(r)) and size[group(r)] < min_per_quarter}
        keep = {rid: r for rid, r in keep.items() if rid not in thin}
        note += f'；其中 {len(thin)} 篇所在的公司当季不足 {min_per_quarter} 篇，不抽，剩 {len(keep)} 篇'
    return keep, note


def load_reports(text_version, limit, info=None, seed=0):
    """读入文本版本的段落表，按研报分组，返回按 report_id 排序的 Report 列表。段落原样使用（只跳过文字为空的段落），不再筛文本。
    info：{report_id: 元数据表的一行}，给出时只读这些研报，研报的日期、券商、公司、代码、分析师以元数据表为准。
    limit：在这些研报里按种子 seed 随机抽多少篇（按 md5(种子:report_id) 排序取前 limit 篇，同一个种子下抽得少的
    总是抽得多的子集，放大样本时做完的可以沿用），None 为全部。"""
    paras_path, _ = store.paths(text_version)
    table = pq.read_table(paras_path)
    missing = {'report_id', 'para_id', 'text'} - set(table.column_names)
    if missing:
        raise SystemExit(f'{paras_path} 缺少必需的列：{missing}')
    if info is not None:
        table = table.filter(pc.is_in(table['report_id'], value_set=pa.array(list(info), pa.string())))
    paras = [p for p in table.to_pylist() if (p.get('text') or '').strip()]
    report_ids = {p['report_id'] for p in paras}
    if limit is not None:
        report_ids = set(sorted(report_ids, key=lambda rid: hashlib.md5(f'{seed}:{rid}'.encode('utf-8')).hexdigest())[:limit])
    by_rid = defaultdict(list)
    for p in sorted(paras, key=lambda p: (p['report_id'], int(p['para_id']))):
        if p['report_id'] in report_ids:
            p['para_id'] = int(p['para_id'])
            by_rid[p['report_id']].append(p)
    reports = []
    for rid, ps in by_rid.items():
        for i, p in enumerate(ps):
            p['prev_tail'] = tail(ps[i - 1]['text']) if i else ''
        meta = {'report_id': rid, **{c: ps[0].get(c) or '' for c in META_COLS}, 'n_paragraphs': len(ps)}
        if info is not None:
            meta.update({c: info[rid].get(c) or '' for c in TABLE_COLS})
        reports.append(Report(rid, meta, ps))
    return reports


SEGMENT_COLS = ('report_id', 'seg_no', 'para_from', 'para_to', 'n_paras', 'keywords', 'section', 'before', 'text')
SEGMENT_INT_COLS = ('seg_no', 'para_from', 'para_to', 'n_paras')


def load_segments(text_version, info=None):
    """读入文本版本的片段表（v2：每行一块连续的命中因果词的段落，带前一段末尾两句作上文；列见 src/text/v2/__init__.py），
    返回 {report_id: [片段行的 dict，按 seg_no 排序]}；没有片段的研报不出现。info：{report_id: 元数据表的一行}，给出时只读
    这些研报。片段原样使用，不再筛文本。文本版本没有片段表（如 v1，只有段落表）时停下说明。"""
    paras_path, _ = store.paths(text_version)
    path = store.segments_table_path(paras_path)
    if not path.exists():
        raise SystemExit(f'找不到文本版本 {text_version} 的片段表 {path}：只有切片段的文本版本（如 v2）有片段表；'
                         f'是这样的版本的话请先运行 python run.py text --version {text_version} 生成')
    table = pq.read_table(path)
    missing = set(SEGMENT_COLS) - set(table.column_names)
    if missing:
        raise SystemExit(f'{path} 缺少必需的列：{missing}')
    if info is not None:
        table = table.filter(pc.is_in(table['report_id'], value_set=pa.array(list(info), pa.string())))
    by_rid = defaultdict(list)
    for s in table.to_pylist():
        for c in SEGMENT_INT_COLS:
            s[c] = int(s[c])
        for c in ('keywords', 'section', 'before', 'text'):
            s[c] = s[c] or ''
        by_rid[s['report_id']].append(s)
    return {rid: sorted(ss, key=lambda s: s['seg_no']) for rid, ss in sorted(by_rid.items())}


SENTENCE_COLS = ('report_id', 'sent_id', 'para_id', 'sent_in_para', 'section', 'text')
SENTENCE_OPTIONAL_COLS = ('para_to',)  # 有就带上（v4：句子结尾所在的段落），放在 para_id 后面


def load_sentences(text_version, report_ids=None):
    """读入文本版本的句子表（每行一句，只按中文句号切；v3 在段落内切，v4 整篇去空白后切、句子可以跨段落；列见
    src/text/v3/__init__.py、src/text/v4/__init__.py），返回 pandas.DataFrame，列 SENTENCE_COLS，表里有 SENTENCE_OPTIONAL_COLS
    （v4 的 para_to）时也带上、放在 para_id 后面；按 report_id、sent_id 排序（sent_id 在每篇内从 1 起连续编号）。
    report_ids：给出时只读这些研报。句子原样使用，不再筛文本。文本版本没有句子表（如 v1、v2）时停下说明。"""
    paras_path, _ = store.paths(text_version)
    path = store.sentences_table_path(paras_path)
    if not path.exists():
        raise SystemExit(f'找不到文本版本 {text_version} 的句子表 {path}：只有切句的文本版本（如 v3、v4）有句子表；'
                         f'是这样的版本的话请先运行 python run.py text --version {text_version} 生成')
    table = pq.read_table(path)
    missing = set(SENTENCE_COLS) - set(table.column_names)
    if missing:
        raise SystemExit(f'{path} 缺少必需的列：{missing}')
    if report_ids is not None:
        table = table.filter(pc.is_in(table['report_id'], value_set=pa.array(list(report_ids), pa.string())))
    cols = list(SENTENCE_COLS)
    for c in reversed(SENTENCE_OPTIONAL_COLS):
        if c in table.column_names:
            cols.insert(cols.index('para_id') + 1, c)
    df = table.select(cols).to_pandas()
    df['section'] = df['section'].fillna('')
    df['text'] = df['text'].fillna('')
    return df.sort_values(['report_id', 'sent_id'], kind='stable').reset_index(drop=True)
