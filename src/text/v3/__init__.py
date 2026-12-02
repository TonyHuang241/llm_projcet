"""文本版本 v3：清洗规则和人工替换与 v2 完全相同，不做 v2 的因果词标注和片段表，另外把每个段落按中文句号切成句子、写一张句子表，
供以句子为单位匹配和提问的抽取（如 output/experiments/backward_chain/r5/）读。登记在 src/text/__init__.py 的 TEXT_VERSIONS（试验中）。

这一套 = 本目录的 clean.py + 各文本版本共用的 src/text/meta.py（元数据取法）：
  1. 清洗：剔除规则与 v2（也就是 v1）完全相同。按 README“开新文本版本”的约定（把已有版本包复制成新版本、改新版本的 clean.py），
     clean.py 是从 src/text/v2/clean.py 复制来的，规则部分一字未改，只删掉了因果词和片段的代码、加上切句和句子表。
  2. 人工替换：clean.py 的 MANUAL_REPLACE 表，与 v2 相同（视源股份的研报 5DF25733-0934-58FF-B77D-3F1464B36B8B 里的
     “阿鲁纳恰尔邦”换成“某邦”），在写段落表之前应用，所以句子表里也是替换后的文字。
  3. 切句（clean.py 的 split_sentences）：只按中文句号“。”切。句号归前一句，句号后面紧跟的后引号、后括号（”’）)）也归前一句，
     连续的句号算同一个句末；分号、问号、叹号、换行都不切。段落末尾没有句号的剩余文字单独成一句。句子不跨段落。
     句子之间的空白归前一句（每句都不以空白开头），只有空白的句子丢掉。一个段落的各句按顺序直接相连等于段落原文去掉首尾空白，
     写表时逐段核对，对不上整个运行报错停下。

产物在 data/text/v3/（src/config.py 的 text_dir）：
  paragraphs.parquet   段落表：列同 v1（report_id、para_id、file、date、broker、company、stock_code、title、page、section、text），
                       逐段文字与 v2 的段落表相同；旁边同名 .txt
  sentences.parquet    句子表：每行一句，列 report_id、sent_id（句子在本篇里的序号，从 1 开始，按原文顺序、跨段落连续编号）、
                       para_id（所在段落）、sent_in_para（段内第几句，从 1 开始）、section（所在段落的小标题）、text（句子原文）
                       （路径由 src/text/store.py 的 sentences_table_path 给出；读用 src/text/load.py 的 load_sentences）
  reports.parquet      元数据表：列同 v1，另加 n_sentences（句子数）；旁边同名 .csv
运行：python run.py text --version v3（--limit 100 试跑，写到同目录的 *_sample100 文件）。
"""
