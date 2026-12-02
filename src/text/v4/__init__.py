"""文本版本 v4：清洗规则、人工替换和段落表与 v3（也就是 v2、v1 的规则）完全相同，只改切句——先把一篇研报清理后的全部正文连起来、
去掉换行和空格，再只按中文句号切句，句子可以跨段落。登记在 src/text/__init__.py 的 TEXT_VERSIONS（试验中）。

为什么改：研报 txt 里一句话中间常被图表的刻度、数字隔开，清洗把图表行删掉后那个位置成了段落分界，v3 按段落切句就把一句话切成了
两句。例：上海证券 2024-03-21 的比亚迪研报 20335533-3710-5A33-83ED-911489212BB2，v3 的第 43 句“……同时受益于公司新能源汽车销量的
提升，”在第 11 段末尾（以逗号结束），第 44 句“2022年汽车业务营收占比达到76.57%。”在第 12 段开头，原文是一句话；v4 把它们切成一句。

这一套 = 本目录的 clean.py + 各文本版本共用的 src/text/meta.py（元数据取法）：
  1. 清洗和人工替换：clean.py 从 src/text/v3/clean.py 复制，规则部分和 MANUAL_REPLACE 一字未改，段落表逐段文字与 v3 相同。
  2. 切句（clean.py 的 flatten_report、report_sentences），对每篇研报：
     a. 清理后的全部段落按顺序直接连成一个字符串（段落之间不加分隔）；
     b. 去掉全部空白（换行、制表符、半角和全角空格、不换行空格等，即 str.isspace() 为真的字符）；唯一的例外是空白左右两边都是
        ASCII 字母或数字时保留一个半角空格（英文词不粘连，“8039 9560”不粘成一个数），段落交界处也按这条处理；
     c. 只按中文句号“。”切，规则同 v3：句号和紧跟在后面的后引号、后括号（”’）)）归前一句，连续的句号算同一个句末；分号、问号、
        叹号都不切；全篇末尾没有句号的剩余文字单独成一句；
     d. 一篇的各句按顺序直接相连等于 b 得到的整篇字符串，写表时逐篇核对，对不上整个运行报错停下。

已知的副作用：清洗留下的没有句号的段落——小标题式的短段、项目符号条目、以分号或冒号结尾的列举、不以句号结尾的段落——会和后面的
文字连成一句，所以长句比 v3 多（数字见 verify.py 的输出）；段落表的 section（小标题）本来就不在段落文字里，不受影响。

产物在 data/text/v4/（src/config.py 的 text_dir）：
  paragraphs.parquet   段落表：列同 v1（report_id、para_id、file、date、broker、company、stock_code、title、page、section、text），
                       逐段文字与 v3 的段落表相同；旁边同名 .txt
  sentences.parquet    句子表：每行一句，列
                         report_id
                         sent_id       句子在本篇里的序号，从 1 开始连续
                         para_id       句子开头所在的段落
                         para_to       句子结尾所在的段落（不跨段时等于 para_id；v3 没有这一列）
                         sent_in_para  在开头落在同一段落的句子里的序号，从 1 开始
                         section       开头所在段落的小标题
                         text          句子文字（去空白后的，没有换行；只在两个 ASCII 字母或数字之间有一个半角空格）
                       （路径由 src/text/store.py 的 sentences_table_path 给出；读用 src/text/load.py 的 load_sentences，会带上 para_to）
  reports.parquet      元数据表：列同 v1，另加 n_sentences（句子数）；旁边同名 .csv
运行：python run.py text --version v4（--limit 100 试跑，写到同目录的 *_sample100 文件）；核对：python -m src.text.v4.verify。
"""
