"""文本版本的共用部分（各文本版本包、读成品的 load.py、步骤入口都用，所以放在版本包外面）：产物的路径。

一个文本版本的产物是两张表，用 report_id 对应：
  段落表     登记了 paragraphs 的用登记的路径（只有 v1：data/hs300_2024_paragraphs.parquet），否则是
             data/text/<文本版本>/paragraphs.parquet（src/config.py 的 text_dir）；旁边有同名 .txt 便于人工检查
  元数据表   段落表旁边，路径由 reports_table_path 给出（另有同名 .csv）
可选的第三张：
  片段表     段落表旁边，路径由 segments_table_path 给出，每行一个片段（v2 是一块连续的含因果词的段落，带上文）；
             只有切片段的文本版本（v2）写，按片段抽取的抽取版本（graph v2）读
  句子表     段落表旁边，路径由 sentences_table_path 给出，每行一句（只按中文句号切：v3 在段落内切，v4 把整篇去空白后切、
             句子可以跨段落）；只有切句的文本版本（v3、v4）写，用 src/text/load.py 的 load_sentences 读
文本版本登记在 src/text/__init__.py 的 TEXT_VERSIONS。
"""
from pathlib import Path

from src.config import text_dir
from src.text import version_spec  # src/text/__init__.py 只在函数里导入本模块，这里放在顶层不会循环导入


def reports_table_path(paras_path):
    """段落表对应的研报元数据表路径：文件名里的 paragraphs 换成 reports（没有这个词就在后面加 _reports）。"""
    p = Path(paras_path)
    stem = p.stem.replace('paragraphs', 'reports') if 'paragraphs' in p.stem else p.stem + '_reports'
    return p.with_name(stem + '.parquet')


def segments_table_path(paras_path):
    """段落表对应的片段表路径：文件名里的 paragraphs 换成 segments（没有这个词就在后面加 _segments）。"""
    p = Path(paras_path)
    stem = p.stem.replace('paragraphs', 'segments') if 'paragraphs' in p.stem else p.stem + '_segments'
    return p.with_name(stem + '.parquet')


def sentences_table_path(paras_path):
    """段落表对应的句子表路径：文件名里的 paragraphs 换成 sentences（没有这个词就在后面加 _sentences）。"""
    p = Path(paras_path)
    stem = p.stem.replace('paragraphs', 'sentences') if 'paragraphs' in p.stem else p.stem + '_sentences'
    return p.with_name(stem + '.parquet')


def paths(version):
    """文本版本的产物路径：(段落表, 元数据表)。"""
    s = version_spec(version)
    paras = Path(s.get('paragraphs') or text_dir(version) / 'paragraphs.parquet')
    return paras, reports_table_path(paras)
