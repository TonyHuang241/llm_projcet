"""文本版本 v1：现行的研报文本清洗规则，抽取版本 v1 读它。登记在 src/text/__init__.py 的 TEXT_VERSIONS。

这一套 = 本目录的 clean.py（剔除规则和写表，说明见该文件开头）+ 各文本版本共用的 src/text/meta.py（元数据取法）。
产物在 data/ 下的历史位置（src/config.py 的 PARAGRAPHS、REPORTS），不搬：
  data/hs300_2024_paragraphs.parquet   段落表（旁边同名 .txt）
  data/hs300_2024_reports.parquet      元数据表（旁边同名 .csv）；样本清单（src/samples）按这张表建

只读：抽取库 output/graph/v1/ 的存档指纹包含段落文字，重写段落表会让存档失效；表里还有一处人工替换（视源股份一篇的一个词，
见 README 的 text 一节），重跑会丢掉。所以 python run.py text --version v1 只能 --limit N 试跑或 --output 写到别处。
要改清洗规则，按 README 的“开新文本版本”把本目录复制成新版本，再开一个读它的抽取版本。
"""
