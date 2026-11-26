"""文本版本 v2：清洗规则沿用 v1，另外按因果词清单切出“片段”，供按片段抽取逻辑链的抽取版本（graph v2）读。
登记在 src/text/__init__.py 的 TEXT_VERSIONS（试验中）。

这一套 = 本目录的 clean.py + causal_words.txt + 各文本版本共用的 src/text/meta.py（元数据取法）：
  1. 清洗：剔除规则与 v1 完全相同（clean.py 的规则部分是从 src/text/v1/clean.py 原样复制的）。
  2. 人工替换：clean.py 的 MANUAL_REPLACE 表（{report_id: [(旧, 新), ...]}），在写段落表之前应用到段落文字上。
     现在只有一处：视源股份的研报 5DF25733-0934-58FF-B77D-3F1464B36B8B 里的“阿鲁纳恰尔邦”换成“某邦”（原词会触发模型的
     内容过滤；v1 是手工改 parquet 的，v2 写在代码里，重跑不会丢）。
  3. 因果词：本目录的 causal_words.txt（UTF-8；每行一个条目，# 开头是注释、空行忽略；普通条目是字面子串，re: 开头的是
     Python 正则）。每个段落记下命中的词（keywords 列，按出现位置排序、去重，用“、”连接；正则条目记匹配到的那段原文）。
  4. 片段（块）：同一篇研报里 para_id 连续的命中段落并成一块，一块的正文字数（各段 len() 之和）不超过 clean.py 的
     BLOCK_MAX_CHARS（1000）：再加一段会超过时在段落边界处另起一块，单个段落超过上限的自成一块。正文是块内各段用换行连接；
     上文是块的第一段的前一段（按清洗后的段落顺序，不管它是否命中、是否同一小节）的末尾两句、最多 150 字
     （CONTEXT_SENTENCES、CONTEXT_CHARS），没有前一段时为空串；不带下文。

产物在 data/text/v2/（src/config.py 的 text_dir）：
  paragraphs.parquet   段落表：全部清洗后的段落（未命中的也保留），v1 的各列之后多一列 keywords（未命中为空串）；旁边同名 .txt
  segments.parquet     片段表：每行一块，列 report_id、seg_no（片段在本篇里的序号，从 1 开始）、para_from、para_to（块的首尾
                       段落编号）、n_paras、keywords（块内各段命中的词合并去重）、section（第一段的小标题）、before（上文）、
                       text（各段用换行连接，段落内的换行已换成空格）
                       （路径由 src/text/store.py 的 segments_table_path 给出；读用 src/text/load.py 的 load_segments）
  reports.parquet      元数据表：列同 v1，另加 n_segments（块数）、n_hit_paragraphs（命中段落数）、n_segment_chars（命中段落
                       去掉空白后的字数合计，不含上文）；旁边同名 .csv
运行：python run.py text --version v2（--limit 100 试跑，写到同目录的 *_sample100 文件）。
"""
