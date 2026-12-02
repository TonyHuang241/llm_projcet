"""抽取版本 v3 里不属于大模型调用的小函数：比对用的规范化、提示词填空、写 parquet（从 v2 的 common.py 复制需要的部分）。
库目录的布局（DagOut）是各版本共用的，在 src/graph/store.py，这里转引。"""
import re
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq

from src.graph.store import DagOut  # noqa: F401（各版本共用的库目录布局，extract.py 从这里引用）


def squash(s):
    """比对用：全角转半角（NFKC），去掉空白和引号。"""
    return re.sub(r'[\s“”"\'‘’「」『』]', '', unicodedata.normalize('NFKC', str(s or '')))


def fill(template, **kw):
    """把模板里的 {占位符} 换成给定的值。一次替换完（填进去的研报文字里碰巧有“{target}”这样的字样时不会被再替换一次）；
    没给值的占位符原样保留。"""
    return re.sub(r'\{(\w+)\}', lambda m: str(kw[m.group(1)]) if m.group(1) in kw else m.group(0), template)


def write_parquet(rows, path, columns):
    pq.write_table(pa.Table.from_pylist(rows) if rows else pa.table({c: pa.array([], pa.string()) for c in columns}), path)
