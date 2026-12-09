# extract_logic_chain：研报财务逻辑链的抽取流水线

自成一体的子项目：一套自己的代码（`elc/`）、一份配置（`config.json`）、一个入口（`run.py`）和自己的中间产物（`output/`）。
它把仓库里最新的逻辑链流水线（文本版本 v4 的清洗和切句 + 抽取版本 v3 的大模型抽取和导出）打包在一起：从
`academic_data/cn_analyst_reports/` 的研报纯文本出发，最后把结果追加进 `academic_data/cn_analyst_reports_logic_chain/` 的最终数据集。
它不 import 仓库根目录的 `src`，也不读仓库的 `data/`、`output/`；在任何目录下都能运行。

规则与仓库完全相同：清洗规则（含人工替换表）从 `src/text/v4/clean.py` 原样复制，元数据取法从 `src/text/meta.py` 复制，抽取规则、
提示词和三份清单从 `src/graph/v3/` 逐字节复制，导出的表结构和取值同 `src/graph/v3/export.py`。所以本子项目的存档指纹、调用缓存键
和仓库 v3 库里的一致，导出的行和最终数据集里同一篇研报的行逐行逐列相同（例外见文末“已知差异”）。最终数据集各表的字段和抽取方法
见 `academic_data/cn_analyst_reports_logic_chain/README.md`（人工撰写，本程序从不改它）。

## 数据来源

路径都相对 `config.json` 的 `data_root`（`C:/Users/win11/projects/academic_research/academic_data`），也可以写绝对路径。

| 配置项 | 路径 | 内容 | 谁读 / 写 |
|---|---|---|---|
| `data.raw_dir` | `cn_analyst_reports/<YYYY>/<MM>/<DD>/<report_id>.txt` | 研报纯文本，文件名就是 report_id | text 只读 |
| `data.index_stock` | `cn_market_data/index_stock.parquet` | 指数成分股 | extract 只读（定样本） |
| `data.logic_chain_dir` | `cn_analyst_reports_logic_chain/` | 最终数据集：reports、queries、edges、nodes、sentences 五张 parquet | extract 只读（跳过已有的）；export 追加写 |
| `env_file` | `../.env`（仓库根目录的 `.env`） | 大模型接口：`API_KEY`、`BASE_URL`、`MODEL`，可选 `REASONING_EFFORT`、`CONCURRENCY` 等 | 只有 extract 真正要发请求时才读 |

研报的发布年份取自年份目录 `<YYYY>`，月日取自 `<MM>/<DD>`。同一个 report_id 在两个年份目录里都有时报错停下。

## 样本

extract 只抽“样本”里的研报：text 产出的元数据表里有正文、能识别公司的个股研报（`is_stock_report`，且认出了 `stock_code`、
`company`、`broker`），并且 6 位股票代码属于 `universe.index_code`（000300，沪深300）在 `universe.dates` 这几天的成分股并集。
现在的日期是 20231229、20240628、20241231，用 2024 年的研报正好得到最终数据集里的 17748 篇。

**加入新一年的研报时，要先在 `config.json` 的 `universe.dates` 里补上那一年的成分股日期**（例如 2025 年加 20250627、20251231），
否则新年份里新调入沪深300 的公司的研报不会进样本。已经在最终数据集里的研报不受影响（不会重抽，也不会删）。

## 三个步骤

```
python extract_logic_chain/run.py --step text|extract|export|all [--dry-run] [--limit N] [--report-ids ID ...]
                                  [--out-dir 最终数据集目录] [--config 配置文件]
                                  [--retry-failed] [--workers N] [--no-adaptive]
```

用仓库的虚拟环境：`.venv\Scripts\python.exe extract_logic_chain\run.py --step all`。`--step all`（默认）依次做 text、extract、export。

| 步骤 | 做什么 | 读 | 写 | 调用大模型 |
|---|---|---|---|---|
| `text` | 扫描原始目录下全部年份的 txt，只清洗新增、改动过或上次出错的文件：文本版本 v4 的清洗、整篇去空白后切句、取元数据；每 `text_shard_files` 个文件写一个分片。然后把各分片的元数据合并，在整个语料上补全分析师姓名和公司名、代码（同 v4 的 fill_analysts、fill_stocks），写合并后的元数据表 | `raw_dir` | `output/text/` | 否 |
| `extract` | 对样本里还不在最终数据集、也没有有效存档的研报，按抽取版本 v3 的规则调用大模型（深度 1：只问含财务种子词的句子，每处一问），每篇写一个存档 | `output/text/`、`index_stock`、最终数据集的 reports.parquet、`.env` | `output/extract/` | 是 |
| `export` | 把还不在最终数据集里的有效存档，按最终数据集的格式（v3 export 的 SCHEMAS、build、核对）追加进五张表：先把五张新表都写成 `.parquet.tmp`，全部写好后再逐个 `os.replace` 替换，写完核对行数，并在 `output/export_history.jsonl` 记一行 | `output/extract/`、`output/text/`、最终数据集 | 最终数据集五张 parquet | 否 |

参数：

- `--dry-run`：只统计要处理多少，不写任何文件。extract 的 dry-run 不读 `.env`、不发请求，会报出要抽的篇数、第 0 层调用数、其中调用缓存已有的次数和预计新发的请求数。
- `--limit N`：text 只清洗前 N 个待处理文件；extract 只抽要抽的研报里按 report_id 排序的前 N 篇；export 只导出前 N 篇。
- `--report-ids`：只处理这些研报（report_id = txt 文件名，不分大小写）。extract 会列出其中不在样本里的、不抽。
- `--out-dir`：最终数据集目录，默认 `data_root/logic_chain_dir`。可以指向一份副本先试。
- `--retry-failed`：extract 时把还没导出的、带未完成调用的研报重新走一遍（成功过的调用命中缓存，只重新请求失败过的那几次）。
- `--workers N`、`--no-adaptive`：extract 的并发上限（默认 `config.json` 的 `workers`，为 null 时取 `.env` 的 `CONCURRENCY`，再没有时 100）和是否按接口的表现动态调整并发。

## 断点接续和跳过

三个步骤都可以随时中断、重跑同一条命令接着做，已经做完的不会重做：

- **text**：每个处理过的文件在元数据分片里记着路径、大小和修改时间（mtime_ns）。重跑时没变的文件跳过，改动过的重新清洗（新分片里的结果覆盖旧的），原始目录里已经删掉的不进合并后的表。分片先写临时文件再 `os.replace`，句子分片先于元数据分片写，所以中断时最多丢掉正在写的那一片，重跑会补上。读取失败的文件记在 `output/text/failed_files.jsonl`，下次重试。
- **extract**：两层接续。第一层是各篇存档 `output/extract/reports/<report_id>.json`：存档里的指纹（ARCHIVE_VERSION、提示词和三份清单的全文、公司、全部句子）对得上就算有效，这篇不再抽；第二层是调用缓存 `output/extract/call_cache.jsonl`：每次成功的调用一行（键由提示词模板、目标词、目标句、逻辑词、上下句和温度算出；另记一个不含模型名的键，同 v3，别的模型的结果照常使用），删掉存档重跑时成功过的调用全部命中缓存、不发请求。已经在最终数据集里的研报直接跳过（不看存档）。一篇研报最终失败（未完成）的调用不超过 3 次时照常存档，这几次记为未完成（不产生边、不进缓存）；超过 3 次整篇不存档，记在 `failed_reports.jsonl`，下次重抽。本次运行新发出的前 20 次请求全部失败时停下整次运行（多半是 `.env` 配置错了）。进度和每篇的情况写在 `output/extract/progress.log`。
- **export**：只导出“有有效存档、且 report_id 不在最终数据集 reports.parquet 里”的研报，所以重复运行不会重复追加；没有要导出的就什么都不写。新行和原有的行合并后按 report_id 稳定排序（同一篇研报内部的行序不变）。五张表全部写成临时文件后才替换，替换前任何一步出错，最终数据集保持原样。

## 加入新研报

1. 把新的 txt 放进 `academic_data/cn_analyst_reports/<YYYY>/<MM>/<DD>/<report_id>.txt`（新年份就新建年份目录）。
2. 新年份的话，在 `config.json` 的 `universe.dates` 里补上那一年的沪深300 成分股日期（见上面“样本”）。
3. 先看一眼要做多少：`.venv\Scripts\python.exe extract_logic_chain\run.py --step all --dry-run`。
4. 运行 `.venv\Scripts\python.exe extract_logic_chain\run.py --step all`。text 只清洗新文件；extract 只抽新进样本的研报；export 把它们追加进最终数据集。

注意 text 的补全（fill_analysts、fill_stocks）在整个语料上做，新文件可能让旧研报补出的分析师姓名、公司名变化；但已经在最终数据集里的研报不会重抽、也不会改写，最终数据集里它们保持原样。如果只想先试，可以把最终数据集复制一份，用 `--out-dir` 指向副本。

## 输出

```
output/                         中间产物（不入 git，可删掉重来；删掉 extract/ 就要重新调用大模型）
  text/
    sentences/part-NNNNN.parquet  句子分片（report_id、sent_id、文字等，同文本版本 v4 的句子表）
    meta/part-NNNNN.parquet       元数据分片（每个处理过的文件一行，含 src_file、size、mtime_ns）
    reports.parquet               合并、补全后的元数据表（同 v4 的元数据表，另有 src_file 和所在分片 shard）
    failed_files.jsonl            读取失败的文件
  extract/
    reports/<report_id>.json      各篇存档（指纹、每次调用的回复、统计）
    call_cache.jsonl              调用缓存
    failed_reports.jsonl          整篇失败的研报
    progress.log                  运行日志
  export_history.jsonl            每次 export 追加的篇数和行数
```

最终数据集只有 export 写，且只写五张 parquet，不碰其中的 README.md。

## 代码

```
run.py              唯一入口
config.json         数据路径、样本范围、.env 位置、并发和分片等运行参数（不影响结果）
selftest.py         离线自测（不联网、不调用大模型、不写 academic_data）
elc/
  __init__.py       配置和路径；抽取规则参数（ARCHIVE_VERSION、温度、深度、上下文等，同 v3，改了就是另一套规则，所以不放进 config.json）
  clean.py          文本版本 v4 的清洗和切句规则（原样复制）
  meta.py           元数据取法（复制自 src/text/meta.py）
  text.py           text 步骤：扫描、增量清洗、分片、合并和补全
  rules.py          抽取规则（复制自 src/graph/v3/rules.py）
  common.py         规范化和提示词填空
  llm.py            大模型客户端（复制自 src/llm.py，.env 路径由 config 给出）
  extract.py        extract 步骤：样本、跳过、并发调用、调用缓存、存档
  export.py         export 步骤：建五张表、核对、原子地追加进最终数据集
  prompts/extract.md  提示词（与 v3 逐字节相同）
  seed_terms.txt、logic_words.txt、change_words.txt  财务种子词、逻辑词、削词尾的词三份清单（与 v3 逐字节相同）
```

## 自测

```
.venv\Scripts\python.exe extract_logic_chain\selftest.py --work-dir <临时目录> [--n 30] [--seed 0]
```

全部产物写在 `--work-dir`，不联网、不读 `.env`、不调用大模型。内容：A. text 的增量（分两次清洗、重跑 0 个、改动 / 删除 / 新增文件、
新年份目录、两个年份目录同名报错）；B. 从最终数据集随机挑 n 篇，用最终数据集里的 queries 作为假客户端的回答回放抽取，导出后与
最终数据集里这几篇的五张表逐行逐列比较；C. 有存档时重跑 0 次请求、删掉存档后只重新请求失败过的调用、`--retry-failed`；
D. 以真实最终数据集为参照时全部跳过，以删掉 2 篇的副本为参照时只抽这 2 篇，export 进副本后五张表与真实的最终数据集完全相同；
E. 自测前后最终数据集各文件的 sha256 不变。

## 已知差异

- 最终数据集里有 526 篇没有提问（n_queries = 0）的研报 `model` 记着 `glm-5.3-flash`：它们来自仓库 v3 的版本 4 旧存档，当时把运行时的模型名记在没有调用的研报上。v3 版本 5 起和本子项目一样，没有调用的研报 `model` 为空值（最终数据集里另有 1207 篇就是这样）。本子项目不会改写最终数据集里已有的行，这个差异只在重抽这些研报时出现。
- text 的 fill_analysts、fill_stocks 在整个语料上取值，所以只清洗一部分文件时，个别研报补出的分析师姓名、公司名可能和全语料时不同（自测只用小样本，见到过 1 篇分析师姓名的差别）。全语料运行时与 `data/text/v4/` 相同。
