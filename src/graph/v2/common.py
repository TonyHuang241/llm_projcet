"""抽取版本 v2 里不属于大模型调用的小函数：名称和引文的规范化与核对、提示词填空、写 parquet（从 v1 的 common.py 复制）。
库目录的布局（DagOut）是各版本共用的，在 src/graph/store.py，这里转引。"""
import re
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq

from src.graph.store import DagOut  # noqa: F401（各版本共用的库目录布局，extract.py 从这里引用）


# ==================== 名称和引文 ====================

def norm_name(s):
    """名称规范化：全角转半角、去引号书名号、去掉汉字两侧的空格和首尾标点。"""
    s = unicodedata.normalize('NFKC', str(s or '')).strip()
    s = re.sub(r'[“”"\'‘’「」『』《》]', '', s)
    s = re.sub(r'\s+', ' ', s)
    s = re.sub(r'(?<=[^\x00-\x7f]) | (?=[^\x00-\x7f])', '', s)
    return s.strip(' ，,。.;；:：、')


def name_key(s):
    """字面比较用的键：再去掉空格、连接符和括号，忽略英文大小写。"""
    return re.sub(r'[\s\-_·/、，,()]', '', norm_name(s)).casefold()


def squash(s):
    """比对引文用：全角转半角，去掉空白和引号。"""
    return re.sub(r'[\s“”"\'‘’「」『』]', '', unicodedata.normalize('NFKC', str(s or '')))


def quote_in(quote, text, min_len=6):
    """引文是否逐字出自原文：允许用省略号连接几段原文，每段都要能在原文中找到，合计至少 min_len 个字。"""
    parts = [p for p in re.split(r'…+|\.{3,}', squash(quote)) if p]
    return sum(map(len, parts)) >= min_len and all(p in squash(text) for p in parts)


# ==================== 提示词、回复校验 ====================

def fill(template, **kw):
    """把模板里的 {占位符} 换成给定的值。一次替换完（与 v1 逐个 replace 的结果相同，只是填进去的研报文字里碰巧有
    “{text}” 这样的字样时不会被再替换一次）；没给值的占位符原样保留。"""
    return re.sub(r'\{(\w+)\}', lambda m: str(kw[m.group(1)]) if m.group(1) in kw else m.group(0), template)


def too_many(errs, total):
    """一次回复里不合格的条目多到要让模型重做：超过总数的五分之一。和 v1 不同，这里不设“至少 2 条”的下限：一个片段常常只有
    一两条链，按 v1 的界限唯一的一条链不合格时会被直接丢掉、不重做；回复有 5 条以上时仍容许个别不合格的直接丢掉。"""
    return len(errs) > total // 5


# ==================== 写文件 ====================

def write_parquet(rows, path, columns):
    pq.write_table(pa.Table.from_pylist(rows) if rows else pa.table({c: pa.array([], pa.string()) for c in columns}), path)
