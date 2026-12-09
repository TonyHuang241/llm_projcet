# llm_projcet

用大语言模型从卖方研报中抽取逻辑结构（概念和概念之间的因果关系构成的有向无环图），计算图结构变量，并检验它和分析师盈利预测准确度的关系。
研究结果见 `output/studies/forecast_accuracy/hs300_deep_v1/研报逻辑结构与分析师预测准确度.md`。样本是 2024 年沪深300 成分股的研报。

子项目 `extract_logic_chain/`：把最新的研报逻辑链流水线（文本版本 v4 + 抽取版本 v3）打包成自成一体的程序（不 import `src`，不读 `data/`、`output/`），原始 txt → 清洗切句 → 大模型抽取 → 追加进 `academic_data/cn_analyst_reports_logic_chain/` 的最终数据集，可断点接续、只处理新研报；用法见 `extract_logic_chain/README.md`。研报纯文本 2026-12-08 从 `data/HS300_reports_2024/` 移到了 `academic_data/cn_analyst_reports/2024/`（`src/config.py` 的 `TXT_DIR` 已改）。

子项目 `logic_chain_and_forecast_error/`：把专题研究 `category_accuracy` 的分析一主回归（五类财务逻辑链哑变量对分析师盈利预测误差 PMED180_NP_H1、H2，公司 + 目标财年 + 券商固定效应，公司聚类）打包成自成一体的程序（不 import `src`，不读 `data/`、`output/`，只读 `academic_data`），结果与旧研究逐位相同；用法见 `logic_chain_and_forecast_error/README.md`。分析师预测 `EST_COMP_TN/` 和预测误差文件 `forecast_errors.parquet` 2026-12-08 从 `data/` 移到了 `academic_data/cn_analyst_reports_forecasts/`（`src/config.py` 的 `EST_DIR`、`FORECAST_ERRORS` 已改）。

## 三个概念：文本版本、抽取版本和样本

- **文本版本**：一套文本清洗、筛选规则，代码在 `src/text/<文本版本>/`，登记在 `src/text/__init__.py` 的 `TEXT_VERSIONS`。产物是一张段落表和一张元数据表，就是给下游的最终文本：**文本的全部筛选都在 text 步骤的版本包里做完**，graph 只按 `src/text/load.py` 的约定读，不再筛文本。`v1` 是只读的，产物在 `data/` 下的历史位置（`hs300_2024_paragraphs.parquet`、`hs300_2024_reports.parquet`，不搬）；新文本版本的产物在 `data/text/<文本版本>/`（`paragraphs.parquet`、`reports.parquet`）。
- **抽取版本（version）**：一套抽取规则 = 抽取代码 + 提示词 + 影响结果的规则参数（每块字数、`ARCHIVE_VERSION`），代码在 `src/graph/<版本>/`；版本包的 `TEXT_VERSION` 声明读哪个文本版本（v1 读文本版本 v1），换文本应当开新抽取版本。每个版本一个**库** `output/graph/<版本>/`，同一版本下每篇研报的逻辑结构只存一份；补充抽取、重新抽取都是往同一个库里加或改，不新建目录。只有明确说“这是新版本”时才开新版本（把代码、提示词复制成新的一套，数据写到新的库）；平时的修修补补直接改当前版本的代码。版本登记在 `src/graph/__init__.py` 的 `VERSIONS`。
- **样本（sample）**：分析用哪些研报。样本不存逻辑结构，只是一张“研报 ID → 取自哪个版本的库”的清单 `src/samples/<样本>.csv`（两列 `report_id`、`version`，入 git），登记在 `src/samples/__init__.py` 的 `SAMPLES`（中文说明、来历、版本顺序、研究范围是否另限公司名单）。

现有的文本版本：

| 文本版本 | 规则 | 产物 | 状态 |
|---|---|---|---|
| `v1` | `src/text/v1/clean.py` | `data/hs300_2024_paragraphs.parquet`、`data/hs300_2024_reports.parquet`（历史位置） | 只读：抽取版本 v1 读它，v1 库的存档依赖这张段落表，表里还有一处人工替换（见下面 text 一节）；只能 `--limit` 试跑或 `--output` 写到别处 |
| `v2` | 清洗规则同 v1（`src/text/v2/clean.py`，人工替换写在代码里），按因果词清单 `src/text/v2/causal_words.txt` 标出命中段落并切片段 | `data/text/v2/`：`paragraphs.parquet`（多一列 `keywords`）、`segments.parquet`（片段表）、`reports.parquet` | 试验中：抽取版本 v2 读它 |
| `v3` | 清洗规则和人工替换同 v2（`src/text/v3/clean.py`，从 v2 复制、规则未改），不标因果词、不切片段；每个段落只按中文句号切句 | `data/text/v3/`：`paragraphs.parquet`（列同 v1）、`sentences.parquet`（句子表）、`reports.parquet`（多一列 `n_sentences`） | 试验中：还没有抽取版本读它；反向查找实验第五轮（`output/experiments/backward_chain/r5/`）读句子表 |
| `v4` | 清洗规则、人工替换和段落表同 v3（`src/text/v4/clean.py`，从 v3 复制、规则未改）；切句改成整篇连起来去掉空白后只按中文句号切，句子可以跨段落 | `data/text/v4/`：`paragraphs.parquet`（同 v3）、`sentences.parquet`（句子表，多一列 `para_to`）、`reports.parquet`（多一列 `n_sentences`） | 试验中：还没有抽取版本读它 |

现有的抽取版本：

| 版本 | 规则 | 库 | 状态 |
|---|---|---|---|
| `v1` | 现行的代码和提示词（`src/graph/v1/`），每块 5000 字 | `output/graph/v1/`：17956 篇（重构前 `deep` 运行的 975 篇和 4 篇石头科技的短篇深度报告，加上 2026-11-25 补抽的 `hs300_full` 其余研报） | 默认版本，可以继续往里抽 |
| `v0` | 早期试跑：每块 2500 字、重构前的代码（在 git 标签 `pre-cleanup` 里），现在已不能完全复现 | `output/graph/v0/`：65 篇（重构前的 `pilot` 运行，7 家公司） | 只有数据、没有代码，只读 |
| `v2` | 读文本版本 v2 的片段表，每个片段调用一次大模型抽因果逻辑链 A → B（`src/graph/v2/`），不分块 | `output/graph/v2/`：只有逻辑链（`chains`、`segments`、`reports.parquet`），还没有统一节点、建图 | 试验中；`measure`、`unify` 和各项研究暂时不能用 |
| `v3` | 反向查找逻辑链（反向查找实验第八轮移植，`src/graph/v3/`）：读文本版本 v4 的句子表，从财务种子词出发，每个含目标词且含逻辑词的（目标词, 句子）调用一次大模型（带目标句的前后各一句）取影响因素，再广度优先往回追；往回找几层由 `src/graph/v3/__init__.py` 的 `DEPTH` 决定（现在是 1：只问财务种子词） | `output/graph/v3/`：只有边证据、节点、调用表（`edges`、`nodes`、`calls`、`reports.parquet`），不删环、不建图 | 试验中；`measure`、`unify` 和各项研究暂时不能用 |

现有的样本：

| 样本 | 说明 | 篇数 | 研究范围 |
|---|---|---|---|
| `hs300_deep` | 沪深300 深度研报，现有研究用的研报。重构前分析用的是 `deep`（全部公司的深度报告：首页有深度、首次覆盖、公司专题等类型标注，且正文超过 5000 字）和 `pilot` 两次运行的合并，同一篇取 `deep` 的；2026-11-25 从当时的输出冻结，不能重建 | 1019（v1 975、v0 44） | 另限 `data/hs300_2024_dag_covered.csv` 的 241 家公司，再要求图里有边：791 篇（v1 766、v0 25） |
| `hs300_full` | 沪深300 成分股的全部个股研报：`index_stock.parquet` 里 `000300` 在 20231229、20240628、20241231 三期的并集（328 家）；元数据表里能识别公司的个股研报，代码在成分股里 | 17748（326 家公司，全部取自 v1；2026-11-25 已全部抽完） | 不另限公司 |
| `hs300_long5000` | 规则同 `hs300_full`，另要求元数据表的 `n_chars`（清理后正文字数）不少于 5000 | 1102（267 家公司，全部取自 v3） | 不另限公司 |

读成品时（`src/graph/load.py`、`src/measure/load.py`）清单决定每篇取自哪个版本，各版本按样本登记的版本顺序上下拼接（`hs300_deep`：v1 在前、v0 在后），版本内保持库里文件的行序——回归对求和顺序敏感，行序不能变。研究和读取函数还可以另给 `--version`：给的是样本的主版本（登记的第一个版本）时照清单取；给的是别的版本时，样本的全部研报都从那个版本的库里取（开新版本后比较新旧版本用）。

### 常见操作

| 要做什么 | 命令 |
|---|---|
| 看有哪些样本、某个样本抽了多少 | `python run.py sample`；`python run.py sample hs300_full` |
| **补充抽取**一个样本（只抽缺存档的，已有的原样保留） | `python run.py graph --sample hs300_full --dry-run` 先看篇数和块数，再去掉 `--dry-run`；可以先 `--limit 20` 试 20 篇 |
| **重新抽取**某几篇（如改了段落表里的文字） | `python run.py graph --report-ids <ID1>,<ID2>`（存档指纹对不上的会重抽，结果并入同一个库） |
| 只用存档重写库的输出 | `python run.py graph --archived-only`（不给 `--sample`、`--report-ids` 时本来就不抽取） |
| **开新版本** | ① `cp -r src/graph/v1 src/graph/v3`，改 `v3/` 里的代码、提示词或 `__init__.py` 的规则参数（包内只用相对导入，不用改别处）；② 在 `src/graph/__init__.py` 的 `VERSIONS` 里登记 `'v3': dict(package='src.graph.v3', readonly=False, desc=...)`；③ `python run.py graph --version v3 --sample hs300_full`（版本不是样本的主版本时，样本的全部研报都抽进 `output/graph/v3/`）；④ `python run.py measure --version v3`，`python run.py study forecast_accuracy --sample hs300_full --version v3`（输出在 `hs300_full_v3/`）。要让 v3 成为默认，改 `src/config.py` 的 `DEFAULT_VERSION` |
| **建新样本** | 在 `src/samples/__init__.py` 的 `SAMPLES` 里登记一项（英文名、中文说明、来历、版本顺序、研究范围是否另限公司名单、生成清单的 `build` 函数），`python run.py sample <名字> --build` 生成清单；之后 `graph --sample <名字>` 补抽、`accuracy --sample <名字>`、`study ... --sample <名字>` |
| **开新文本版本** | ① `cp -r src/text/v4 src/text/v5`（或从最接近的已有版本复制），改 `v5/clean.py` 的规则；② 在 `src/text/__init__.py` 的 `TEXT_VERSIONS` 里登记 `'v5': dict(package='src.text.v5', readonly=False, desc=...)`（不设 `paragraphs`，产物写到 `data/text/v5/`）；③ `python run.py text --version v5`（可以先 `--limit 100` 试跑）；④ 按“开新版本”再开一个抽取版本，把它的 `TEXT_VERSION` 改成 `'v5'` 去抽（样本里在 v5 文本下没有正文或认不出公司的研报会跳过，日志里说明） |
| 把旧版本标为只读 | `VERSIONS` 里设 `readonly=True`：`graph`、`unify` 会拒绝往里写，`measure` 和读取不受影响 |

`--fresh` 会清空一个版本的库（全部存档，所有用到它的样本都要重抽），必须同时给 `--yes`，否则只报错说明后果。

## 目录

```
run.py                      唯一入口：python run.py <步骤> [参数]
src/
  config.py                 目录约定、跨步骤共用的数据文件路径、默认文本版本、默认版本和样本、各类输出目录的统一函数
  llm.py                    大模型调用：接口、并发、调用缓存、不合格时重试
  ols.py                    固定效应 OLS、聚类标准误、缩尾（各项研究共用）
  mdpdf.py                  文档 md → HTML → 本机 Chrome / Edge 无头打印成 PDF（各项研究共用）
  text/                     研报纯文本 → 段落表、元数据表
    __init__.py             步骤入口：选文本版本，分发到版本包；文本版本登记表 TEXT_VERSIONS
    store.py                各文本版本共用：产物路径
    load.py                 按文本版本读段落表和元数据表（下游只通过它读）
    meta.py                 元数据取法（各文本版本共用）
    v1/                     文本版本 v1：__init__.py（说明）、clean.py（清洗规则）
    v2/                     文本版本 v2：__init__.py（说明）、clean.py（v1 的规则 + 人工替换、因果词、片段表）、causal_words.txt
    v3/                     文本版本 v3：__init__.py（说明）、clean.py（v2 的规则和人工替换 + 句子表）、verify.py（核对产物）
    v4/                     文本版本 v4：__init__.py（说明）、clean.py（v3 的规则 + 整篇去空白后切句）、verify.py（核对产物）
  samples/                  样本：登记表、读清单、按规则建清单、进度统计（python run.py sample）
    __init__.py  hs300_deep.csv  hs300_full.csv  hs300_long5000.csv
  graph/                    段落 → 每篇研报的概念和因果边
    __init__.py             步骤入口：选版本、选样本，分发到版本包；版本登记表 VERSIONS
    unify_cmd.py            unify 步骤的入口：选版本，分发到版本包的 unify.py
    store.py                各版本共用：库目录的布局（DagOut）、库的全集（in_library）
    load.py                 按样本从各版本的库里读成品（下游只通过它读）
    v1/                     抽取版本 v1 的整套：__init__.py（规则参数和说明）、extract.py、unify.py、common.py、
                            prompts/、viewer.html、unify_review.html
    v2/                     抽取版本 v2（按片段抽因果逻辑链）：__init__.py（规则参数和说明）、extract.py、common.py、prompts/
    v3/                     抽取版本 v3（反向查找逻辑链）：__init__.py（规则参数和说明）、extract.py、rules.py、common.py、prompts/、
                            seed_terms.txt、logic_words.txt、change_words.txt、selftest.py（离线自测）、view.py（查看页面）、
                            explorer.py + explorer.html（全库逻辑链浏览页面）
  measure/                  一个版本的库 → 六个逻辑结构变量
    paths.py  variables.py  load.py
  accuracy/                 样本的研报 + 预测表 → 预测准确度、同行时滞、控制变量
    forecasts.py  peers.py  controls.py  load.py
  studies/
    forecast_accuracy/      研报逻辑结构与分析师预测准确度
      sample.py  errors.py  regressions.py  tables.py  figures.py
literature/                 参考文献，按主题分目录：文献梳理和笔记入 git，PDF 不入 git
data/                       输入数据（不入 git）
output/                     各步骤的结果，见下面的“输出目录”
.env                        API_KEY、BASE_URL、MODEL 等，说明见 src/llm.py 开头；不入 git
.claude/skills/             项目 skill 库：每份 skill 一个目录（SKILL.md），索引和新增方法见 .claude/skills/README.md；
                            .claude/ 下只有它入 git。现有：stage-report（阶段结果汇报 md 文档的撰写规范）
```

### 输出目录

```
output/
  graph/v1/                                   抽取库（与样本无关）：概念DAG.html、data/、cache/
  graph/v0/                                   早期试跑的库（只读）
  graph/v2/                                   抽取版本 v2 的库：data/（chains、segments、reports.parquet）、cache/
  graph/v3/                                   抽取版本 v3 的库：data/（edges、nodes、calls、reports.parquet）、cache/、查看_<时间>.html、explorer/（全库浏览页面）
  measure/v1/report_measures.parquet          逻辑结构变量（与样本无关，库里每篇一行）
  measure/v0/report_measures.parquet
  accuracy/hs300_deep/                        预测准确度（只和研报范围有关，与抽取版本无关）+ manifest.json
  accuracy/hs300_full/                        同上，hs300_full 的全部研报（不按“投资评级”限定，各研究范围共用）
  studies/forecast_accuracy/hs300_deep_v1/        回归输出 + 文档（md、pdf、figures/）+ manifest.json
  studies/forecast_accuracy/hs300_deep_v1_log1p/  对数变量版，同样带自己的文档和 figures/
  studies/forecast_accuracy/hs300_full_v1_rating/ hs300_full 里“投资评级”是严格汇点的研报（--rating-only），带自己的文档和 figures/
  studies/forecast_accuracy/hs300_full_v1_revenue/ hs300_full 里至少有一个营收类汇点的研报（--target revenue --target-only），带自己的文档和 figures/
  studies/forecast_accuracy/hs300_full_v1_wg/ hs300_full 里图非空的全部研报，只放全文逻辑结构三个变量（--target none），带自己的文档和 figures/
  experiments/graph_stability/                同一批研报重复抽取的结果，用来衡量抽取噪声
  archive/docs/                               已不维护的旧文档
```

研究输出目录名是 `<样本>_<版本>`（样本里个别研报取自别的版本时以清单为准，目录名用主版本），`--target-only` 时加 `_<目标>`（`--rating-only` 即 `_rating`，`--target revenue --target-only` 是 `_revenue`），目标不是 rating 又没给 `--target-only` 时加 `_<目标>_all`，`--target none` 时加 `_wg`，`--log1p` 时再加 `_log1p`。每个研究输出目录和 accuracy 的样本目录里有 `manifest.json`：样本、版本、是否 log1p（给了 `--rating-only` 时另记 `rating_only: true`，目标不是 rating 时另记 `target`、`target_only`）、研报篇数、各版本篇数、生成时间。
**git 只跟踪 `output/` 下的研究文档**（`output/studies/` 下的 md、pdf、`figures/` 里的图）和 `output/archive/` 下的全部；parquet、csv、cache 等其余结果不入 git（见 `.gitignore`）。

### 旧路径到新路径（2026-11-25）

重构前的状态在 git 标签 `pre-layout` 里。

| 旧 | 新 |
|---|---|
| `output/graph/deep/` | `output/graph/v1/` |
| `output/graph/pilot/` | `output/graph/v0/` |
| `output/graph/_stability/` | `output/experiments/graph_stability/` |
| `output/measure/report_measures.parquet`（两次运行合并） | `output/measure/v1/`、`v0/` 各一张；按样本读用 `src/measure/load.py` |
| `output/accuracy/*.parquet` | `output/accuracy/hs300_deep/` |
| `output/studies/forecast_accuracy/` | `output/studies/forecast_accuracy/hs300_deep_v1/` |
| `output/studies/forecast_accuracy_log1p/` | `output/studies/forecast_accuracy/hs300_deep_v1_log1p/` |
| `docs/研报逻辑结构与分析师预测准确度.md`、`.pdf`、`docs/figures/` | `output/studies/forecast_accuracy/hs300_deep_v1/` |
| `docs/研报逻辑结构与分析师预测准确度_对数变量.md` | `output/studies/forecast_accuracy/hs300_deep_v1_log1p/` |
| `docs/archive/` | `output/archive/docs/` |
| `src/graph/extract.py`、`unify.py`、`common.py`、`prompts/`、`*.html` | `src/graph/v1/`（`DagOut` 移到 `src/graph/store.py`） |
| `src/graph/__init__.py` 的 `RUNS`、`--run`、`--companies`、`--deep-only`、`--min-deep-chars`、`--min-per-quarter`、`--all` | 删掉：选哪些研报 → 样本；每块字数 → 版本的规则参数；并发数 → 命令行默认值 |
| `read_table(name, runs=…)` 的 `run` 列（`deep`、`pilot`） | `read_table(name, sample=…, version=…)` 的 `version` 列（`v1`、`v0`） |
| `src/text/clean.py`（2026-11-26） | `src/text/v1/clean.py`（文本版本 v1；`reports_table_path` 移到 `src/text/store.py`） |

## 运行

在仓库根目录运行，使用本项目自己的虚拟环境 `.venv`（Python 3.13，依赖见 `requirements.txt`，不入 git）里的 Python：`.venv\Scripts\python.exe run.py …`，或先运行 `.venv\Scripts\activate` 再用 `python`（系统 PATH 上的 Python 没有 pyarrow 等依赖）。重建环境：`py -3.13 -m venv .venv`，再 `.venv\Scripts\python.exe -m pip install -r requirements.txt`（torch 装的是 CUDA 12.6 版，支持本机的 GTX 1070 Ti；`requirements.txt` 里已写好 PyTorch 的下载源）。

| 命令 | 做什么 | 读 | 写 | 调用大模型 | 耗时 |
|---|---|---|---|---|---|
| `python run.py text [--version v1]` | 文本清理 | `academic_data/cn_analyst_reports/2024/`（`src/config.py` 的 `TXT_DIR`） | 文本版本的段落表、元数据表（v1 在 `data/`，只读；新版本在 `data/text/<文本版本>/`） | 否 | — |
| `python run.py sample [名字] [--build]` | 列出样本、看抽取进度、按规则重建清单 | `src/samples/`、各版本的库 | `src/samples/<名字>.csv`（`--build`） | 否 | 几秒 |
| `python run.py graph [--version v1] [--sample 名字 \| --report-ids …]` | 逻辑结构抽取 | 段落表、元数据表、样本清单 | `output/graph/<版本>/` | 是 | 取决于篇数 |
| `python run.py unify [--version v1]` | 跨研报统一概念名称（可选） | `output/graph/<版本>/` | 同一目录 | 是 | — |
| `python run.py measure [--version v1]` | 逻辑结构变量 | `output/graph/<版本>/` | `output/measure/<版本>/` | 否 | 3 秒 |
| `python run.py accuracy [--sample hs300_deep]` | 预测准确度和控制变量 | 样本的研报表、`academic_data/cn_analyst_reports_forecasts/EST_COMP_TN/` 的预测表、`data/` 的行情、财务 | `output/accuracy/<样本>/` | 否 | 20 秒 |
| `python run.py study forecast_accuracy [--sample hs300_deep] [--version v1] [--target rating\|revenue\|none] [--target-only \| --rating-only] [--log1p]` | 样本、描述性统计、方差分解、回归、文档的表和图（分环节，见下文） | graph、measure、accuracy 的成品、`data/`、`academic_data/cn_analyst_reports_forecasts/forecast_errors.parquet` | `output/studies/forecast_accuracy/<样本>_<版本>[_<目标>[_all] 或 _wg][_log1p]/` | 否 | 1.5 分钟（hs300_full --rating-only 约 8 分钟，其中回归 5 分钟） |
| `python run.py study forecast_accuracy --part pdf` | 文档 md 转 PDF | 输出目录里的 md 和 `figures/` | md 旁边同名 `.pdf` | 否 | 几秒 |
| `python run.py study concept_coverage [--sample hs300_deep] [--concept 投资评级 --tag rating]` | 检查工具：多少篇研报抽到了某个概念、它在图里的位置（见下文） | graph 的成品 | `output/studies/concept_coverage/<样本>_<版本>/<tag>/` | 否 | 几秒 |
| `python run.py study structure_distribution [--sample hs300_deep] [--target rating\|revenue] [--target-only \| --rating-only]` | 检查工具：六个逻辑结构变量（原始值）的分布（见下文） | measure、graph 的成品 | `output/studies/structure_distribution/<样本>_<版本>[_<目标>[_all]]/` | 否 | 几秒 |
| `python run.py study category_describe [--sample hs300_full] [--version v3]` | 检查工具：五大类财务词的描述统计（图里各大类连到因素的研报占比、连到的影响因素个数的分布直方图、同时提到两类或三类的研报占比、公司每半年各类逻辑结构有无的标准差，见下文） | graph v3 的成品（nodes、edges、reports）、`src/graph/v3/seed_terms.txt` | `output/studies/category_describe/<样本>_<版本>/` | 否 | 几秒 |
| `python run.py study category_accuracy [--sample hs300_full] [--version v3]` | 五类财务逻辑链与分析师预测准确度：回归样本、两项回归（五类哑变量；有某类逻辑链时的因素个数）和表（见下文） | graph v3 的成品、accuracy 的成品、`data/`（含 `text/v4/reports.parquet`）、`academic_data/cn_analyst_reports_forecasts/forecast_errors.parquet` | `output/studies/category_accuracy/<样本>_<版本>/` | 否 | 约 3 分钟 |
| `python run.py study framework_divergence [--sample hs300_full] [--version v3]` | 分析师逻辑框架分歧度与未来股票收益：公司 × 半年 / 季度的五类逻辑链有无的标准差，按它分五组，用组合的日收益序列比较各组和多空组合（Newey-West t，见下文） | graph v3 的成品、`category_describe` 的 `company_half.parquet`（核对用）、日行情 | `output/studies/framework_divergence/<样本>_<版本>/` | 否 | 约 15 秒 |
| `python run.py study category_divergence [--sample hs300_full] [--version v3]` | 五大类连接分布的分歧度：公司 × 半年 / 季度的研报间 JS 散度（含置换修正的 EJS_X），与 framework_divergence 的 SD 比较、与同期和未来第 1–3 期盈利预测离散度（三个窗口）的回归、按它分五组看未来收益（见下文） | graph v3 的成品、`category_describe`、`framework_divergence` 的输出（核对用）、`academic_data/cn_analyst_reports_forecasts/EST_COMP_TN`、日行情、行业表 | `output/studies/category_divergence/<样本>_<版本>/` | 否 | 约 3.5 分钟 |
| `python run.py study category_divergence_monthly [--sample hs300_full] [--version v3]` | 月度：五大类连接分布分歧度与当月分析师 EPS 预测离散度 AFD 的相关和回归（存量口径为主：每家券商截至月末最新的一份研报；流量口径对照：当月全部研报；含研报对层面，见下文） | graph v3 的成品、`category_divergence` 的输出（核对用）、`academic_data/cn_analyst_reports_forecasts/EST_COMP_TN`、日行情、行业表 | `output/studies/category_divergence_monthly/<样本>_<版本>/` | 否 | 约 3.5 分钟 |
| `python run.py study category_divergence_monthly_returns [--sample hs300_full] [--version v3]` | 月度逻辑分歧度与下月收益：每个月末按存量口径的三个逻辑分歧指标把公司分五组，看下一个自然月的等权 / 市值加权组合收益、高减低和 CAPM α（含日度版本和稳健性，见下文） | `category_divergence_monthly` 的 `company_month_stock.parquet`、日行情 | `output/studies/category_divergence_monthly_returns/<样本>_<版本>/` | 否 | 约 15 秒 |
| `python run.py study category_divergence_volume [--sample hs300_full] [--version v3]` | 逻辑分歧与成交量：甲、定期报告公告期的异常成交额（事件层面，公告日前每家券商最新一份研报算的四个逻辑分歧指标：逻辑分歧度、净逻辑分歧度、大类有无分歧度，以及用闭式公式修正小样本偏差的修正平方距离，日期 / 行业 / 公司固定效应回归、交互项、稳健性、2025 年披露的补充样本）；乙、月末逻辑分歧指标与下个月换手率（公司 × 月面板回归、逐月截面）。每个输出文件和列的中文说明在输出目录的 `说明.txt`，独立核对 `python -m src.studies.category_divergence_volume.selfcheck` | `category_divergence_monthly` 的 `company_month_stock.parquet`、`reports.parquet`、`stock_selected.parquet`，graph v3 的成品，日行情、财务表、`forecast_errors.parquet`（核对披露日）、`academic_data/cn_analyst_reports_forecasts/EST_COMP_TN`、行业表 | `output/studies/category_divergence_volume/<样本>_<版本>/` | 否 | 约 2 分钟 |
| `python run.py study category_divergence_abvol [--sample hs300_full] [--version v3]` | 逻辑分歧与下月异常成交额（category_divergence_volume 乙部分的收窄版）：只用修正平方距离 QD_S 和逻辑分歧度 JS_S 两个指标（每个回归只放一个），公司 × 月面板（2024 年 12 个月末），被解释变量为下月异常成交额 ln(下月日均成交额 ÷ 此前 12 个月日均成交额)，设定①–⑤同原研究乙、⑥ 另控制当月异常成交额；同样本对照、逐月截面、同期关系、稳健性。每个输出文件和列的中文说明在输出目录的 `说明.txt`，独立核对 `python -m src.studies.category_divergence_abvol.selfcheck` | `category_divergence_volume` 的 `panel_month.parquet`（及核对用的 `robust_month.csv`、`reg_month.csv`）、日行情 | `output/studies/category_divergence_abvol/<样本>_<版本>/` | 否 | 约 20 秒 |
| `python run.py study category_divergence_cos_abvol [--sample hs300_full] [--version v3]` | 余弦分歧度与当月异常成交额（category_divergence_abvol 的改指标版）：只用一个指标——余弦分歧度 = 1 − 入选研报（与逻辑分歧度同一批，每家券商最新一份、图非空）两两之间五大类影响因素数量向量（不归一化）余弦相似度的均值；主口径为至少 5 份图非空入选研报（CD_S_B5，主样本 2522 个公司月）；被解释变量为当月异常成交额 AB_CUR（与解释变量同月），主回归设定①–⑥（基础控制变量为 ln 市值、ln 券商数、ln 图大小、研报年龄，当月换手率和当月收益类只在 ⑥ 作对照），稳健性 11 行统一用设定⑤（公司 + 月份固定效应；含至少 3 份、加从日行情算的上月异常成交额 AB_PREV、被解释变量换成下月异常成交额等），逐月截面（设定③）单独输出，另在主样本上给出 JS_S_B5 的 ③、⑤ 作对照（compare_js.csv），并对余弦分歧度本身报月份 / 公司 / 行业固定效应的 R²（fe_r2.csv、fe_r2_decomp.csv）。每个输出文件和列的中文说明在输出目录的 `说明.txt`，独立核对在主流程最后自动运行（也可 `python -m src.studies.category_divergence_cos_abvol.selfcheck`） | `category_divergence_abvol` 的 `panel.parquet`，`category_divergence_monthly` 的 `stock_selected.parquet`，日行情（算 AB_PREV） | `output/studies/category_divergence_cos_abvol/<样本>_<版本>/` | 否 | 约 40 秒 |
| `python run.py study category_divergence_cos_afd [--sample hs300_full] [--version v3]` | 余弦分歧度与下月分析师盈利预测离散度（category_divergence_cos_abvol 的换被解释变量版）：解释变量、主样本（至少 5 份图非空入选研报，CD_S_B5，2522 个公司月）、基础控制变量同 cos_abvol；被解释变量为下月预测离散度 LN_AFD_NEXT = ln(1 + AFD_NEXT)，AFD_NEXT 把 category_divergence_monthly/afd.py 的主口径原样用在月 t+1 上（t+1 月末往前 105 天内每家券商最新一条 EPS 预测，目标年度 = t+1 所在日历年，t = 2024-12 时为 2025；至少 2 家，|均值| ≥ 0.10 元），与月度研究 afd.parquet 在 t+1 仍属 2024 年时逐格相同；主回归设定①–⑥（④ 加当月市场变量和大类分散度，⑥ 加当月预测离散度 LN_AFD），稳健性 12 行统一用设定⑤（含去掉月末 2024-12、被解释变量换成同期 LN_AFD、窗口 180 天 / 只用下月当月发布 / 至少 3 家券商的下月离散度、离散度变化等），逐月截面（设定③）、JS_S_B5 对照（compare_js.csv）单独输出，fe_r2.csv、fe_r2_decomp.csv 与 cos_abvol 逐格相同。每个输出文件和列的中文说明在输出目录的 `说明.txt`，独立核对在主流程最后自动运行（也可 `python -m src.studies.category_divergence_cos_afd.selfcheck`） | `category_divergence_cos_abvol` 的 `panel.parquet`、`fe_r2.csv`，`category_divergence_monthly` 的 `afd.parquet`（核对用），`academic_data/cn_analyst_reports_forecasts/EST_COMP_TN/` 的预测表 | `output/studies/category_divergence_cos_afd/<样本>_<版本>/` | 否 | 约 15 秒 |
| `python run.py study category_divergence_cos_outcomes [--sample hs300_full] [--version v3]` | 余弦分歧度与下月七个结果变量（category_divergence_cos_afd 的扩展版，去掉其设定⑥）：解释变量、主样本（至少 5 份图非空入选研报，CD_S_B5，2522 个公司月）、基础控制变量同 cos_afd；被解释变量七个，都是月 t+1 的值或月 t 到 t+1 的变化：下月预测离散度 LN_AFD_NEXT（直接调用 cos_afd 的算法，逐格相同）、预测离散度的变化 D_LN_AFD（= LN_AFD_NEXT − LN_AFD，同期版本为月 t 减月 t−1）、下月 CAPM / FF3 超额回报 AR_CAPM_NEXT / AR_FF3_NEXT（%，β 用月 t−11 至 t 的有效日估计、不减截距）、下月波动率 LN_VOL_NEXT、下月 FF3 特质波动率 LN_IVOL_NEXT、下月预测调整背离度 RD_NEXT（每家券商月 t+1 最后一条 EPS 预测与此前 180 天内最后一条比较，RD = 1 − |2p − 1|，U + D ≥ 3）；先造日度因子（2023-01 至 2025-01：MKT 用 monthly_returns 的个股日收益和市值加权算法，SMB、HML 按 Fama-French 1993 的 2×3 分组、每年 6 月末分组），每个被解释变量做设定①–④（① 月份 FE；② + 基础控制变量；③ + 行业 FE；④ 公司 + 月份 FE），稳健性每个 6 行统一用设定④（含被解释变量换成同期值），各变量的替代口径（robust_alt.csv）、逐月截面（设定③）单独输出，fe_r2.csv、fe_r2_decomp.csv 与 cos_afd 逐格相同。每个输出文件和列的中文说明在输出目录的 `说明.txt`，独立核对在主流程最后自动运行（也可 `python -m src.studies.category_divergence_cos_outcomes.selfcheck`） | `category_divergence_cos_abvol` 的 `panel.parquet`，`category_divergence_cos_afd` 的 `panel.parquet`、`fe_r2.csv`（核对用），`category_divergence_monthly` 的 `afd.parquet`，`category_divergence_monthly_returns` 的 `market_daily.csv`（核对用），日行情、财务表，`academic_data/cn_analyst_reports_forecasts/EST_COMP_TN/` 的预测表 | `output/studies/category_divergence_cos_outcomes/<样本>_<版本>/` | 否 | 约 1.5 分钟 |

每个步骤的选项用 `python run.py <步骤> --help` 查看，各步骤的口径写在 `src/<步骤>/` 各文件开头。
只想重现文档里的数字时，依次运行 `measure`（`--version v1`、`--version v0` 各一次）、`accuracy`、`study` 即可，不需要重新清理文本和抽取。

### 只跑某一个环节

| 命令 | 做什么 |
|---|---|
| `python run.py text --limit 100` | 只抽 100 篇试跑，写到产物同目录的 `*_sample100.parquet`，不覆盖全量结果（`--version` 选文本版本，默认 v1） |
| `python run.py graph --sample hs300_full --dry-run` | 统计要处理的研报、已有存档和待抽的篇数、块数，不调用大模型 |
| `python run.py graph --report-ids <研报ID>` | 只处理这几篇（逗号分隔），结果并入同一个库，其余研报只读存档 |
| `python run.py graph --sample hs300_full --limit 20` | 在要处理的研报里按种子随机抽 20 篇（`--seed` 换种子，同一个种子下嵌套），抽完照常存档、并入库 |
| `python run.py graph --report-ids <ID> --chunk-chars 3000` | 换每块字数的试跑：其余研报的存档会对不上，所以只在日志里报告，不存档、不写输出 |
| `python run.py graph --archived-only` | 只用已有存档重写库的输出，不调用大模型 |
| `python run.py unify --dry-run` | 只统计候选组，不调用大模型 |
| `python run.py unify --companies 600519.SH,002415.SZ` | 只统一这几家公司的研报（结果表会改写成只有这几家） |
| `python run.py study forecast_accuracy --part describe,tables` | 只做列出的环节（sample、describe、decomp、regress、tables、figures、pdf），各环节只读前面环节存在输出目录里的成品 |
| `python run.py study forecast_accuracy --part regress --blocks paired,firm_broker:paired` | 只重估这几个回归块，`reg_all.csv` 里其余行不动 |
| `python run.py study forecast_accuracy --part pdf [--doc <md 路径>]` | 文档转 PDF，默认输出目录里的主文档（`--log1p` 时是对数变量版） |
| `python run.py study forecast_accuracy --sample hs300_full --rating-only --part tables` | `--rating-only` 范围的输出目录（`hs300_full_v1_rating/`）里只重出表和正文数字；单独跑环节时也要带上 `--rating-only` |

## 约定

- **步骤名只定义一次**（`run.py` 的 `STEPS`）：命令名一般与 `src/` 下的目录名、`output/` 下的目录名相同（`unify` 写在 graph 的库里；`sample` 的代码和清单在 `src/samples/`，没有输出目录）。
- **每个步骤的接口相同**：步骤模块提供 `add_args(parser)` 和 `run(args)`，默认运行参数写在本目录里；`load.py` 负责读本步骤的成品，下游通过它读，不自己拼路径。`run.py` 只做分发，选中子命令后才导入对应模块。输出目录统一由 `src/config.py` 的函数给出（`graph_dir`、`measure_dir`、`accuracy_dir`、`study_dir`）。
- **每一步只读 `data/` 和前面步骤在 `output/` 下的成品。**
- **变量层只出原始值**：`measure` 对一个库的全部研报、`accuracy` 对一个样本的全部研报计算，不缩尾、不标准化、不选样本。选样本、券商分组、缩尾、回归都在 `src/studies/<研究>/` 里做。
- **文件名只写内容**，不带前缀和版本号；抽取版本和样本体现在目录名上（`output/graph/<版本>/`、`output/accuracy/<样本>/`、`<样本>_<版本>/`）。

加一种新变量：新建 `src/<步骤>/`，在 `run.py` 的 `STEPS` 里加一行。加一项新研究：新建 `src/studies/<名字>/`，用 `python run.py study <名字>` 运行。

## 各步骤

### text：文本清理

把研报纯文本清理成正文段落，按文字特征剔除图表、表格、侧栏、页眉页脚、风险提示和免责声明（规则在文本版本包里，v1 见 `src/text/v1/clean.py`）。`--version` 选文本版本（默认 v1），写出两张表，用 `report_id`（txt 文件名里的 GUID）对应（下面是 v1 的路径；新文本版本是 `data/text/<文本版本>/paragraphs.parquet`、`reports.parquet`）：

- `data/hs300_2024_paragraphs.parquet`：段落表，每行一个正文段落（旁边同名 `.txt` 便于人工检查）。
- `data/hs300_2024_reports.parquet`（另有同名 `.csv`）：研报元数据表，每个文件一行，取法见 `src/text/meta.py`（各文本版本共用）。

| 列 | 含义 |
|---|---|
| `date` | 发布日期，取文件所在目录的月/日 |
| `broker` | 券商 |
| `report_type` | 报告类型：公司、行业、策略、宏观、固收、金工、晨报、基金、未知 |
| `is_stock_report` | 是不是个股公司研报 |
| `company`、`stock_code` | 这篇研报讲的那只股票 |
| `analysts`、`analyst_ids` | 分析师姓名、执业证书编号（署名栏在很多纯文本里已经丢了，只有两三成能取到） |
| `status`、`n_paragraphs`、`n_chars` | ok 有正文 / empty 空文件、扫描件、乱码、外文 / failed；保留的段落数和字数 |

`python run.py text --limit 100` 只抽 100 篇试跑，写到 `*_sample100.parquet`，不覆盖全量结果。
**文本版本 v1 是只读的**：`python run.py text --version v1` 不带 `--limit`、`--output` 时会拒绝运行，`--output` 指向 v1 的正式产物也不行。抽取的存档指纹包含段落文字，重写 v1 的段落表会让 v1 库里文字变了的研报存档失效。要改清洗规则就开新文本版本（见“常见操作”），产物写到 `data/text/<文本版本>/`，再开一个读它的抽取版本去抽。
v1 的段落表里有一处人工替换：视源股份的研报 `5DF25733-0934-58FF-B77D-3F1464B36B8B` 第 32 段的“阿鲁纳恰尔邦”换成了“某邦”（原词会触发模型的内容过滤，整篇抽不出来）。这也是 v1 只读的原因之一：重跑会丢掉这一处替换；新文本版本如果保留这一段，也要同样处理这一格。v2 把这一处写成了代码里的替换表（`src/text/v2/clean.py` 的 `MANUAL_REPLACE`，写段落表之前应用），重跑不会丢。

**文本版本 v2**（试验中，`python run.py text --version v2`，`--limit 100` 试跑写到 `data/text/v2/*_sample100.*`）：清洗规则沿用 v1，另按因果词清单 `src/text/v2/causal_words.txt`（每行一个条目，`#` 开头是注释，`re:` 开头的是正则；现在是临时清单）找出含因果词的段落，写三张表：`paragraphs.parquet`（全部段落，v1 的各列之后多一列 `keywords`：命中的词用“、”连接，未命中为空串）；`segments.parquet`（片段表：同一篇里段落编号连续的命中段落并成一块，每块正文不超过 1000 字（`BLOCK_MAX_CHARS`，单个段落超过的自成一块），每块一行：`report_id`、`seg_no`（本篇里的序号）、`para_from`、`para_to`（首尾段落编号）、`n_paras`、`keywords`（块内各段命中的词合并去重）、`section`（第一段的小标题）、`before`（上文：块的第一段的前一段的末尾两句、最多 150 字，按清洗后的段落顺序取）、`text`（各段用换行连接）；不带下文；读用 `src/text/load.py` 的 `load_segments`）；`reports.parquet`（元数据表，另加 `n_segments`（块数）、`n_hit_paragraphs`（命中段落数）、`n_segment_chars`（命中段落的字数））。

**文本版本 v3**（试验中，`python run.py text --version v3`，`--limit 100` 试跑写到 `data/text/v3/*_sample100.*`）：清洗规则和人工替换与 v2 完全相同（`src/text/v3/clean.py` 按上面“开新文本版本”的做法从 v2 复制，规则部分没改），不标因果词、不切片段；另把每个段落切成句子，写三张表：`paragraphs.parquet`（列同 v1，逐段文字与 v2 相同）；`sentences.parquet`（句子表，每行一句：`report_id`、`sent_id`（本篇里的序号，从 1 开始，按原文顺序、跨段落连续编号）、`para_id`、`sent_in_para`（段内第几句，从 1 开始）、`section`（所在段落的小标题）、`text`；读用 `src/text/load.py` 的 `load_sentences`）；`reports.parquet`（元数据表，另加 `n_sentences`）。切句只按中文句号“。”：句号和紧跟在后面的后引号、后括号（”’）)）归前一句，分号、问号、叹号、换行都不切，段末没有句号的剩余文字单独成一句，句子不跨段落；一个段落的各句直接相连等于段落原文去掉首尾空白，写表时逐段核对。核对产物：`python -m src.text.v3.verify`（v3 与 v2 段落表逐段比较、句子拼接、句子数和句长分布）。

**文本版本 v4**（试验中，`python run.py text --version v4`，`--limit 100` 试跑写到 `data/text/v4/*_sample100.*`）：清洗规则、人工替换和段落表与 v3 完全相同（`src/text/v4/clean.py` 从 v3 复制，规则部分没改），只改切句。v3 按段落切句，图表行被删掉的位置成了段落分界，一句话常被切成两句；v4 把一篇的全部段落按顺序连起来，去掉全部空白（换行、制表符、半角和全角空格；左右两边都是 ASCII 字母或数字时保留一个半角空格，段落交界处也一样），再只按中文句号“。”切（规则同 v3），句子可以跨段落；一篇的各句直接相连等于去空白后的整篇文字，写表时逐篇核对。句子表的列同 v3，含义改为：`para_id` 是句子开头所在的段落，新增 `para_to`（结尾所在的段落），`sent_in_para` 是开头落在同一段落的句子里的序号，`section` 是开头所在段落的小标题。副作用：没有句号的小标题式短段、项目符号条目会和后面的文字连成一句。核对产物：`python -m src.text.v4.verify`（v4 与 v3 段落表逐段比较、独立重算去空白和切句、v3 对 v4 的句子数和句长分布）。

### sample：样本

`python run.py sample` 列出样本；`python run.py sample <名字>` 打印篇数、各版本各多少篇、库里已有结果多少篇、还缺多少篇（准确的待抽篇数和块数用 `graph --sample <名字> --dry-run`）；`python run.py sample <名字> --build` 按登记的规则重建清单（`hs300_deep` 是冻结的，不能重建）。样本的说明见上面“三个概念”和 `src/samples/__init__.py` 开头。

### graph：逻辑结构抽取

v1 的流程在 `src/graph/v1/extract.py`，提示词在 `src/graph/v1/prompts/extract.md`，读文本版本 v1 的段落表和元数据表（`src/graph/v1/__init__.py` 的 `TEXT_VERSION`）。不预设任何概念，也不做补全，每篇研报做三件事：

1. **合并段落**：正文段落按顺序合并成不超过 `chunk_chars` 字的块（v1 是 5000），后面每块抽概念、连边各调用一次大模型。
2. **抽概念**：按块顺序通读，滚动维护本篇概念表（规范名、别名、定义、类型：指标 / 事件 / 状态）；每个新概念要给出原文叫法，程序逐字核对，对不上的不收。
3. **连边**：各块并行，在原文里找概念之间“A 影响 B”的关系（只要因果，不要并列、包含、同义），引文逐字核对。各块的边按（A, B）合并，有环时每次删掉环上引文最少、在原文中出现得最晚的一条，得到有向无环图；没有连上边的概念不进图，仍留在概念表里。

**库和处理范围**：库的全集是全部能识别公司的个股研报（`src/graph/store.py` 的 `in_library`：个股公司研报，股票代码、公司名、券商都识别出来了，共 18457 篇）。一次运行只处理 `--sample` 给的样本里取自该版本的研报，或 `--report-ids` 给的几篇：缺有效存档的才调用大模型，其余只读存档；写输出时写库里**全部**有有效存档的研报。所以补抽 `hs300_full` 时 `hs300_deep` 的 975 篇原样保留、不重复存。不给 `--sample` 也不给 `--report-ids` 时不抽取，只用存档重写输出。

每篇研报做完即存档，中断后重新运行接着跑；存档指纹 = `ARCHIVE_VERSION` + 每块字数 + 提示词全文 + 研报的公司、标题、段落文字。改了提示词或规则参数会让库里的存档全部失效——这种改动应当开新版本，不要直接改 `src/graph/v1/prompts/` 下的文件。库的现有结果里有研报的存档按这次的参数对不上时（如 `--chunk-chars` 换了），自动改成试跑：只抽取、在日志里报告，不存档、不写输出。

一个库的输出（`output/graph/<版本>/`）：

- `概念DAG.html`：查看页面，双击打开，左侧选研报；点节点突出它的上下游，点边看原文引文和所在段落。
- `data/concepts.parquet`（每篇的每个概念一行，`in_dag` 是否进图）、`edges.parquet`（每条边一行，`in_dag` 为假的是因成环删掉的边，`support` 是引文处数）、`reports.parquet`（每篇的概念数、边数等）。
- `cache/`：调用缓存、各篇存档、出错记录、进度日志。

下游用 `src/graph/load.py` 按样本读（`read_table`、`load_graphs`、`owners`，默认样本 `hs300_deep`），结果多一列 `version`。

**抽取版本 v2**（试验中，`src/graph/v2/`，读文本版本 v2 的片段表）：每个片段（一串连续的含因果词的段落，带前一段末尾两句作上文）调用一次大模型，抽出片段正文里明确写出的因果逻辑链“A → B”（一条链一个原因、一个结果）；程序校验 A、B 的长度和 quote 逐字出自正文，另记 quote 落在块里的哪一段（`para_id`，跨段时记块的第一段）和 A、B 各能在正文 / 上文的哪里逐字找到（`cause_src`、`effect_src`，找不到记“无”，只做标记）。没有片段的研报不调用大模型，链数记 0。库的机制（全集、处理范围、存档和续跑、`--dry-run`、`--limit`、`--archived-only`、`--fresh`、试跑保护）同 v1；不分块，给 `--chunk-chars` 会报错；存档指纹 = `ARCHIVE_VERSION` + 提示词全文 + 公司 + 全部片段的首尾段落编号和上文、正文。输出在 `output/graph/v2/data/`：`chains.parquet`（每条链一行：`report_id`、`stock_code`、`seg_no`、`para_id`、`chain_no`、`cause`、`effect`、`quote`、`cause_src`、`effect_src`）、`segments.parquet`（每个片段一行：`report_id`、`stock_code`、`seg_no`、`para_from`、`para_to`、`n_paras`、`keywords`、`n_chars`、`n_chains`）、`reports.parquet`（每篇一行，研报信息列与 v1 的研报表同名同义，另有片段数、链数、正文字数和 `n_hit_paragraphs`）；不写查看页面。到此为止：不建概念表、不统一节点、不建图，所以 `measure`、`unify` 和各项研究暂时不能在 v2 上用（会报错说明）。例：`python run.py graph --version v2 --sample hs300_full --limit 50 --dry-run`。

**抽取版本 v3**（试验中，`src/graph/v3/`，读文本版本 v4 的句子表；由反向查找实验第八轮 `output/experiments/backward_chain/r8/` 移植，规则未改，只跑一遍）：财务种子词（`seed_terms.txt`，五大类 25 个词：收入——收入、营收、销售额、营业额；成本与毛利——成本、毛利、毛利润；费用——费用、费率；盈利与业绩——利润、净利、净利润、业绩、盈利、亏损、扭亏、减亏；公司估值——估值、市盈率、市净率、PE、PB、目标价、市值、股价（PE、PB 是英文词：不分大小写，两侧不能紧挨英文字母，PEG、PET 不算）；文件里 `[大类名]` 一行开始一个大类，每个词都要在某个大类下面）按字符串在每句里匹配（长词盖短词）；抽取时按具体的词提问，大类只在展示时用；逻辑词（`logic_words.txt`，含屏蔽写法）在每句里匹配；句子（目标句）含目标词且有逻辑词时，每个（目标词, 句子）调用一次大模型（提示词 `prompts/extract.md`，User 填目标词、目标句里的逻辑词、上一句、目标句、下一句；前后各一句由版本包的 `CONTEXT = 1` 决定，同一篇里按 `sent_id` 取，没有时填“（无）”，上一句、下一句各自超过 `CONTEXT_MAX_CHARS = 600` 字时上一句只留最后 600 字、下一句只留最前面 600 字并加“……”，目标句不截；回复是因素的 JSON 数组；改之前只发目标句的提示词留在 `prompts/extract_只发目标句.md` 作对照），程序核对因素逐字是目标句、或发给模型的上一句或下一句之一的连续片段（不能跨句，几处都有时依次认目标句、上一句、下一句）、削词尾（`change_words.txt`）后记一条边证据“因素 → 目标词”，并记下因素出自哪一句；再把因素当目标词广度优先往回追（每个概念只展开一次，非种子且不超过 2 字的不追，每篇最多 3000 次调用）。往回找几层由版本包 `__init__.py` 的 `DEPTH` 决定：只问第 0 … `DEPTH`-1 层的目标词，`None` 为不限；现在是 `DEPTH = 1`，即只问财务种子词，找到的因素记成第 1 层的节点和边，但不再当目标词去问（往回追的调用占三到四成、命中率很低）。因为深度没有展开、本来会展开的节点在 `nodes.parquet` 里状态记“超出深度、未追溯”，`reports.parquet` 的 `n_pending_calls` 是这篇加深一层要新问的调用数（准确数）。加深不需要别的命令：把 `DEPTH` 改大，对整个样本重跑同一条命令；`DEPTH` 进存档指纹，各篇重新走一遍，已经问过的层全部命中调用缓存（不花钱、浅层结果不变），只有更深一层的调用是新请求；只处理一部分研报时会触发试跑保护（不存档、不写输出）。模型名、思考强度、地址和密钥取自 `.env`（`MODEL`、`REASONING_EFFORT` 等，不在版本包里写死），温度写在版本包的 `__init__.py` 里（0）并覆盖；并发上限默认取 `.env` 的 `CONCURRENCY`（没有时 100，`--workers` 可覆盖）；并发默认动态调整（`__init__.py` 的 `ADAPTIVE` 等运行参数，不进存档指纹和调用缓存键、不影响抽取结果）：同时在途的请求数从 20 起，每 60 秒评估一次，样本是 45–105 秒前、且在上次调整之后拿到并发名额的请求（每一个都已经分得清快慢；没调整时是一个滞后 45 秒的 60 秒滑动窗口，不累积），慢请求（从拿到名额到返回不少于 45 秒，含接口层的断开重发和退避；仍在途的都算）占比达到 15%、或样本的平均用时（仍在途的按已等的秒数）达到基准的 2 倍且不少于 20 秒时算明显降速（接口重发次数只写进日志、不参与判定），并发减半（向下取整，不低于 5），否则算正常，在途数确实用满了限额（周期平均 ≥ 80%）时加 10（不超过上限）；样本不到 10 个时不调整；每次评估在进度日志里记一行“并发调整：…”，每分钟的“进度：”行末尾记当前并发，结束时总结并发的变化范围和加减次数；`--no-adaptive` 固定并发 `--workers`（原来的做法）；不同模型的结果可以混用（2026-11-30 起）：`.env` 的模型名和思考强度只用于这次新发的请求，已经做完的研报不管是哪个模型做的都算数（存档指纹不含模型名和思考强度，`ARCHIVE_VERSION` 为 5；版本 4 的旧存档按它自己记的模型验指纹，照常有效、不改写），没有存档的研报查调用缓存时，完全相同的输入（提示词、温度、目标词、目标句、逻辑词、上一句、下一句）不管当前模型是谁，一律取缓存文件里最先出现的那条记录（重建、加深、换模型都不改变已经有过回复的调用的结果），一条都没有才用当前模型发请求；记下模型的三处：调用缓存的每条记录、存档和 `calls.parquet` 的每次调用（`model`、`reasoning_effort`：回复实际出自哪个模型）、存档 stats 和 `reports.parquet` 的 `model`、`reasoning_effort`（一篇用到几个模型时按调用次数从多到少用顿号连接，没有调用的研报为空），运行结束的总结里写库里各模型各多少篇；流式返回 90 秒没有新内容就重发。断点接续两层：调用缓存 `cache/call_cache.jsonl`（每次成功的调用一行，键含发给模型的上一句和下一句）和各篇存档 `cache/reports/<report_id>.json`（指纹含提示词、三份清单、上限、深度、`CONTEXT`、`CONTEXT_MAX_CHARS`、句子文字）；一次调用最终失败（接口连续失败、流式超过 600 秒、三次都解析不了）时记为“未完成”：不产生边、不写调用缓存，研报照常做完、存档、进输出（`calls.parquet` 的 `failed` 为真，`reports.parquet` 的 `n_failed_calls` 计数）；一篇未完成的超过 `MAX_FAILED_CALLS`（3）次时整篇不存档，记进 `failed_reports.jsonl`，下次运行重试。有未完成调用的存档是有效存档，重跑同一条命令直接读回、不发请求；要重试这些调用时加 `--retry-failed`（只重走这次要处理的研报里 `n_failed_calls` > 0 的，已成功的调用走缓存；重试时整篇失败则保留原来的存档）。配置类的接口错误（如令牌不允许版本包里写死的模型 `model_not_allowed`、模型不存在、密钥无效）不记未完成，第一次出现就停下整次运行；新请求前 `FAIL_FAST_AFTER`（20）次全部失败时也停下。停下时，本次运行还没有一次成功的新请求时做完、带失败调用的研报都不存档。换了 `.env` 的令牌后要确认它允许 `.env` 里的 `MODEL`。库的机制（全集、处理范围、`--dry-run`、`--limit`、`--archived-only`、`--fresh`）同 v1、v2。输出在 `output/graph/v3/data/`：`edges.parquet`（每条边证据一行：`cause`、`effect`、`layer`、`sent_id`、`logic_words`、`raw_factor`、`sentence`（目标句）、`factor_sent_id`、`factor_sentence`（因素所在句的 `sent_id` 和全文；因素在目标句里时分别等于 `sent_id`、`sentence`））、`nodes.parquet`（每篇每个概念一行，含 `status` 和 `category`：种子词节点填它的大类，其余为空字符串，写输出时按当前清单现算）、`calls.parquet`（每次调用一行，含 token、`failed` 和 `cache_hit`）、`reports.parquet`（每篇一行，研报信息列与 v1 同名同义，另有句子数、调用数、边数、节点数、最深层、`capped`、`n_pending_calls`、`n_failed_calls`、token，以及这篇抽取时实际用的 `model`、`reasoning_effort`）。离线自测 `python -m src.graph.v3.selftest`；查看页面 `python -m src.graph.v3.view --sample hs300_long5000 --limit 10 --seed 0`（只读成品，写到 `output/graph/v3/查看_<时间>.html`）；全库逻辑链浏览页面 `python -m src.graph.v3.explorer`（只读成品，写到 `output/graph/v3/explorer/`，双击其中的 `index.html` 打开，选中研报时才加载那一篇的数据，并显示五维话题向量）。不删环、不建图，所以 `measure`、`unify` 和各项研究暂时不能在 v3 上用。例：`python run.py graph --version v3 --sample hs300_long5000 --dry-run`。精简数据集导出 `python -m src.graph.v3.export [--out-dir <目录>]`（只读库的 `reports.parquet`、各篇存档和文本版本 v4 的句子表，不调用大模型）：去掉 token、耗时、失败记录、指纹、削词尾的中间步骤和展开过程的诊断信息，写五张表 `reports`、`queries`（每次提问的目标词、大类、目标句号、逻辑词列表、模型原样返回的因素数组）、`edges`（`cause`、`effect`、`effect_category`、`sent_id`、`factor_sent_id`、`raw_factor`）、`nodes`、`sentences`（只收发给模型的目标句和前后句）到 `C:\Users\win11\projects\academic_research\academic_data\cn_analyst_reports_logic_chain\`（默认），写之前和库的 parquet 逐项核对；那里的 `README.md`（数据字典、抽取规则、清单和提示词全文）是手写的，改了抽取规则或重导时要同步改。

### unify：跨研报统一概念名称（可选）

同一个量在不同研报里常有不同叫法（营收 / 营业收入）。`unify` 对一个版本的库按公司分开统一，只合并明显完全相同的名称，范围、口径、主体不同的不合并；做法和复核规则见 `src/graph/v1/unify.py`，提示词在 `src/graph/v1/prompts/unify.md`。
**现在的回归不使用统一后的名称**（逻辑结构变量按每篇研报自己的图计算）；保留它是为了以后做跨研报的比较。
v1 库的名称统一没有做完：合并提议 7036 组已做完，复核做到 3270 / 5160 组时停下，已完成的都在缓存里；`concept_unify.parquet` 还是文本清理修复之前 939 篇的版本。v0 只统一了比亚迪的 16 篇。

### measure：逻辑结构变量

对一个版本的库里的全部研报各算一行（v1 17956 篇——2026-11-25 抽完 hs300_full 后重算，原有 979 篇的值逐位不变；v0 65 篇），写 `output/measure/<版本>/report_measures.parquet`；按样本读用 `src/measure/load.py` 的 `read_measures`（默认 `hs300_deep` 的 1019 篇）。口径见 `src/measure/variables.py`。

- 源点：没有入边的概念；严格汇点：有入边、没有出边的概念；路径：从源点到汇点的有向路径。
- 每套变量三个：源点数、ln(1 + 路径数)、平均路径长度。
  - 全文逻辑结构（`WG_*`）：整张图。
  - “目标”对应的逻辑结构：目标节点集合 T 及其全部上游，T 为空时缺失。目标登记在 `src/measure/variables.py` 的 `TARGETS`（列名前缀、文档符号、中文名、取 T 的函数），以后加目标只加一项、在表的末尾追加列：
    - `rating`（`RT_*`，RateSrc 等）：T = {“投资评级”}，只在它是严格汇点时有定义（标记列 `HAS_RATING_NODE`、`RATING_STRICT_SINK`）。
    - `revenue`（`RV_*`，RevSrc 等；2026-11-25 追加在原有列之后，原有列逐值不变）：T = 名称匹配 `收入|营收`、不匹配 `成本收入比|可支配收入|居民收入|财政收入` 的严格汇点（有出边的营收类节点不算），另有 `RV_N_PATHS`、`N_REVENUE_SINKS`（个数，没有时为 0）、`HAS_REVENUE_SINK`。hs300_full 里 9037 篇（50.9%）有营收类汇点。

### accuracy：预测准确度和控制变量

对一个样本的全部研报计算（只用研报表的代码、日期、券商，与抽取版本无关；样本里还没有抽取结果的研报不在内），写 `output/accuracy/<样本>/` 下三张表和 `manifest.json`，各列说明见 `src/accuracy/load.py`，口径见 `forecasts.py`、`peers.py`、`controls.py`。

预测误差按预测窗口定义：H1、H2、H3 是预测行的第 1、2、3 年预测（`PROFIT_T1`–`PROFIT_T3`），目标年度 = 预测行的 `RPT_YR_T` + h，逐篇不同（`RPT_YR_T` = 2022 的研报 H2 是 FY2024，= 2023 的是 FY2025）。窗口相关的列都带后缀 `_H1`、`_H2`、`_H3`；比较组是其他券商对同一公司、同一目标年度的预测。研究层的主窗口由 `src/studies/forecast_accuracy/sample.py` 的 `MAIN_H`（现为 2）决定。

- `report_accuracy.parquet`：每篇研报一行。本篇预测（`academic_data/cn_analyst_reports_forecasts/EST_COMP_TN` 里 `RPT_ID` 等于 `report_id` 大写、`SEC_CD` 等于本公司的那一行）、各窗口的实际值、相对同行的预测误差 PMAFE、排名分数 Score、同行数和同行时滞，六个控制变量、基础样本标记 `base`。
- `report_peers.parquet`：三个窗口的比较组同行明细（列 `h` 区分窗口）。
- `pair_accuracy.parquet`：每个（公司，券商）一行，每个窗口 h 一组列：券商 2024 年内最后一条第 h 年预测的 PMAFE、时效差和该预测发布日上的控制变量。

### study forecast_accuracy：回归和文档的表、图

`--sample`（默认 `hs300_deep`）、`--version`（默认样本的主版本）决定研究哪些研报、逻辑结构取自哪个库，输出在 `output/studies/forecast_accuracy/<样本>_<版本>/`。`hs300_deep` 的研究范围是 `data/hs300_2024_dag_covered.csv` 里 241 家公司、图里有边的研报，共 791 篇；基础样本 786 篇，公司-券商层面 760 对。
券商分组、行业、缩尾和回归设定见 `sample.py`、`regressions.py`。

被解释变量取自外部的预测误差文件 `academic_data/cn_analyst_reports_forecasts/forecast_errors.parquet`（读取和整理见 `errors.py`；只用公司代码与研报公司相同的行）：主变量 `PMED180_NP_H2` 是净利润口径、第 2 个预测年度的比例误差 (|A − F| − M180) / M180，M180 是文件给出的 180 天同行窗口内同行绝对误差的中位数（这一比例口径是用文件的中位数派生的，文件没有直接给出；形式上最接近自算的 PMAFE）；主变量的定义名只在 `sample.py` 的 `MAIN_DEF` 一处定义。其余定义（75 天窗口、相对误差 `relative_fe`、相对一致预期的增量误差、原始误差）× 净利润 / EPS 两种口径 × 三个窗口共 54 列，用于稳健性。`accuracy` 步骤自算的 PMAFE、Score 留在样本里作对照（`own_measures` 块），同行时滞仍用自算 90 天比较组的 `PEERLAG_Hh`（数据文件没有同行预测的时间）。公司-券商层面的被解释变量是被评价预测所在研报在数据文件里算出的同一主变量。

分成几个环节，用 `--part` 选（逗号分隔，按下表顺序执行；不给时做前六个，`pdf` 要显式指定）。每个环节只读前面环节存在输出目录里的成品，缺了会报错并提示先跑哪个环节；csv 读回时数值逐位不变，所以分开跑和一次跑完结果相同。

| 环节 | 做什么 | 写（输出目录内） |
|---|---|---|
| `sample` | 选样本、并入数据文件的预测误差、缩尾，图 2 的同行明细 | `scope.parquet`（研究范围）、`sample_report.parquet`、`sample_pair.parquet`、`forecast_errors_rows.parquet`（数据文件里用到的行）、`figure2_*.parquet`、`manifest.json` |
| `describe` | 预测误差变量和逻辑结构变量的描述性统计（表 1、表 3），与自算 PMAFE 的一致性（表 2）和中位数核对 | `error_stats.csv`、`descriptive_stats.csv`、`tables/table1_error_descriptive.csv`、`tables/consistency.csv`、`tables/consistency_fields.csv`、`tables/table3_descriptive.csv` |
| `decomp` | 固定效应分解（表 4） | `variance_decomposition.csv`、`tables/table4_fe_decomposition.csv` |
| `regress` | 全部回归；`--blocks` 只重估其中几块 | `reg_all.csv` |
| `tables` | 回归表（表 5–13）和正文数字 | `tables/table5_….csv` 到 `table13_….csv`、`tables/text_numbers.csv` |
| `figures` | 图 1、图 2 | `figures/`（`--fig-dir` 可改） |
| `pdf` | 文档 md 转 PDF（`src/mdpdf.py`，不联网；公式转成 MathML 由浏览器排版） | 中间文件 `<md 文件名>.html`；md 旁边同名 `.pdf` |

`--log1p` 把六个逻辑结构变量都取 ln(1 + x)，只在 `sample` 环节改变变换，输出在 `…/hs300_deep_v1_log1p/`，单独跑其他环节时也要带上 `--log1p`（或同一个 `--output`）。

`--rating-only` 把研究范围再限定在“投资评级”是严格汇点（入度 > 0、出度 = 0，measure 的 `RATING_STRICT_SINK`）的研报，`RT_*` 三个变量在范围内全部有定义；之后的基础样本、券商分组、缩尾、标准化、公司-券商层面的样本对都在这个范围内照原规则做。它同样只在 `sample` 环节起作用，输出目录名加 `_rating`（和 `--log1p` 同时给时是 `_rating_log1p`），单独跑其他环节时也要带上。不给时行为和以前完全相同。现有的一份是 `python run.py study forecast_accuracy --sample hs300_full --rating-only`：hs300_full 里 8468 篇（47.7%）的“投资评级”是严格汇点，另一半研报的“投资评级”没有连进图（原因未查），这份结果不能外推到全部研报。行业表里没有、也不在 `MANUAL_INDUSTRY` 里的公司（hs300_full 里只有 601059 信达证券）行业记缺失，只在含行业固定效应的回归和方差分解的“行业”一列里不用。

`--target {rating,revenue}`（默认 rating）决定“目标对应的逻辑结构”三个变量用 `RT_*` 还是 `RV_*`（全文的 `WG_*` 不变），列名、表头、正文数字的说明和图 1 的 (b) 面板都跟着换；`--target-only` 把范围限定在该目标有定义的研报，`--rating-only` 等于 `--target rating --target-only`。和 `--log1p` 一样只在 `sample` 环节起作用，单独跑其他环节时也要带上。不带这两个开关时输出与以前逐字节相同。现有的一份是 `python run.py study forecast_accuracy --sample hs300_full --target revenue --target-only`（输出在 `hs300_full_v1_revenue/`，另有 `tables/target_nodes.csv`：营收类汇点名称的频数）：营收类节点是汇点说明图里没有抽到它往下（到利润、估值）的边，可能是原文如此，也可能是漏抽，未核查，结论同样不能外推到全部研报。

`--target none` 不用任何目标对应的子图变量，逻辑结构变量只有全文的 `WG_*` 三个（AllSrc、AllPath、AllLen）；研究范围就是原规则（图非空、名单内），不做目标筛选，不能和 `--target-only`、`--rating-only` 同时给。输出目录加 `_wg`，manifest 记 `target: none`。需要子图变量的回归块（成对放入 `paired`、`firm_broker:paired`，`same_sample`）不估计，表 7、13 不输出，图 1 只画全文一个面板；其余照旧。现有的一份是 `python run.py study forecast_accuracy --sample hs300_full --target none`（输出在 `hs300_full_v1_wg/`，文档的表号：标准版表 8–12 依次成为表 7–11）。

主要输出：

- `sample_report.parquet`、`sample_pair.parquet`：两个层面的回归样本。
- `reg_all.csv`：全部回归系数的长表。
- `tables/` 下：文档的表 1–13（表 2 是 `consistency.csv` 的 H2 各行，字段层面的一致性和中位数核对在 `consistency_fields.csv`）；`tables/text_numbers.csv`：正文、图注和第 4 节出现的每个数字及其算法。
- `figures/` 下的两张图；文档 `研报逻辑结构与分析师预测准确度.md` 和 `.pdf`（对数变量版的目录里是 `…_对数变量.md`）。

文档的每张表、每张图、每一节对应哪个输出文件、由哪个函数生成，列在 `src/studies/forecast_accuracy/__init__.py` 开头。

### study concept_coverage：概念覆盖检查（独立工具）

统计一个样本里有多少篇研报的概念表里有某个概念（默认“投资评级”，完全同名）、它是否在图里、是否是严格汇点（口径同 `measure`），以及没有同名概念时的近似名称（`--contains`，默认“评级”）和别名；按正文字数、块数、券商分组。只读 graph 的成品，不调用大模型，不在主流程里，也不被其他步骤调用，需要时手动运行，每次覆盖自己的输出。例：`python run.py study concept_coverage --sample hs300_full`；换概念时要给输出子目录名，如 `--concept 营业收入 --tag revenue`。输出在 `output/studies/concept_coverage/<样本>_<版本>/<tag>/`（`summary.md`、`summary.csv`、`by_*.csv`、`variant_names.csv`、每篇一行的 `reports.parquet`、`manifest.json`），口径和各文件见 `src/studies/concept_coverage/__init__.py` 开头。

### study structure_distribution：逻辑结构变量的分布（独立工具）

统计回归用的六个逻辑结构变量（RT_NSRC、RT_LNPATH、RT_PATHLEN、WG_NSRC、WG_LNPATH、WG_PATHLEN）、两个路径条数和 `--log1p` 用的四个对数变换列的分布（分位数、偏度、峰度、取最小值的占比等），四个整数变量的频数表，按正文字数分组的均值和中位数，以及原始值和对数变换后的直方图，用来判断偏态和取对数是否合适。统计的是 measure 的原始值（不缩尾、不标准化），每个变量在它有定义的研报上统计；默认范围是样本里库中有结果的全部研报，`--rating-only` 只看“投资评级”是严格汇点的研报（不套公司名单，所以可能比 forecast_accuracy 同名开关的范围大）；`--target revenue` 把 RT 三个变量换成 RV 三个，`--target-only` 只看该目标有定义的研报（同 forecast_accuracy）。只读 measure 和 graph 的成品，不调用大模型，不在主流程里，也不被其他步骤调用，每次覆盖自己的输出。例：`python run.py study structure_distribution --sample hs300_full --rating-only`。输出在 `output/studies/structure_distribution/<样本>_<版本>[_<目标>[_all]]/`（`summary.md`、`summary.csv`、`frequency.csv`、`by_length.csv`、`histograms.png`、`histograms_log1p.png`、`manifest.json`），口径和各文件见 `src/studies/structure_distribution/__init__.py` 开头。

### study category_describe：五大类财务词的描述统计（独立工具）

按 `src/graph/v3/seed_terms.txt` 的五大类（收入、成本与毛利、费用、盈利与业绩、公司估值，表和图都按这个顺序）做四项描述统计。因素个数：每篇研报、每个大类，数该篇 effect 属于该类的边（effect 的大类取同篇种子节点的 category）中不同 cause 的个数，同一个因素连到同一类的几个词只算 1 个、连到两个大类各算 1 个，只用 layer = 0 的边；一篇研报“提到”某大类，指抽取出的图里该类的财务词至少连到 1 个影响因素（因素个数 ≥ 1）。统计一：提到各大类的研报占比，分母是样本在该版本库里的全部研报（hs300_full 为 17,748 篇），包括图为空的研报，页面上另写出图非空的篇数。统计二：提到该类的研报的因素个数——每类一张分布直方图（按整数分组，1–10 各一组、11 个及以上合并为“≥11”；纵轴是占该类提到篇数的比例；五张图上下排列，横轴、纵轴刻度相同，竖线标平均数），以及平均、中位数、Q1、Q3、最大值的小表。统计三：同时提到几个大类的研报占比——任意两类的组合（10 个）和任意三类的组合（10 个）各有多少篇研报同时提到组合里的每一类（不排除还提到其他类），分母同统计一；两类、三类组合各一张横向柱状图，图内按占比从高到低排，两张图横轴刻度相同。统计四：公司每半年各类逻辑结构有无的标准差——每篇研报、每个大类记 0/1（提到记 1，图为空的研报五类都记 0），按公司（stock_code）和半年（reports 表的 date，1–6 月为 H1、7–12 月为 H2）分组，求组内 0/1 序列的样本标准差（ddof = 1），得到 SD_REV、SD_COST、SD_EXP、SD_EARN、SD_VAL 和五个的平均 SD_MEAN；只在研报数 n ≥ 2 的公司半年上有定义（hs300_full：646 个公司半年中纳入 634 个、剔除 n = 1 的 12 个）；页面上六个指标各一张分布直方图（上下排列，刻度相同；第一根柱为恰好等于 0，其余每 0.05 一组到 0.75；纵轴是占公司半年数的比例；竖线标平均数）和统计表。运行时先把 nodes 表的 category 和清单的“词 → 大类”核对一次，不一致就报错。只读 graph 的成品，不调用大模型，不在主流程里，也不被其他步骤调用，每次覆盖自己的输出；默认 `--sample hs300_full --version v3`。例：`python run.py study category_describe`。输出在 `output/studies/category_describe/<样本>_<版本>/`（自包含的静态页面 `描述统计.html`（内联 SVG 的柱状图、五个直方图和小表、两张组合横向柱状图、六个标准差直方图和统计表，不引用外部资源）、每类一行的 `summary.csv`、直方图数据 `frequency.csv`（每类 11 行：因素个数 1–10 和“≥11”的篇数、比例）、统计三的 `combinations.csv`（每个组合一行：k、combo、n_reports、share，按 k 分组、组内按 share 降序）、统计四每个公司半年一行的 `company_half.parquet` 和同内容的 `company_half.csv`（stock_code、company、half、n_reports、P_* 均值、SD_*；n = 1 的也列出，SD 为空）、六个指标的描述统计 `company_half_summary.csv`、每篇研报 × 每个大类一行的 `per_report.parquet`、`manifest.json`），口径和各文件见 `src/studies/category_describe/__init__.py` 开头。

### study category_accuracy：五类财务逻辑链与分析师预测准确度

研报里有没有某一类财务词（五大类同 category_describe）的逻辑链、连到这一类的影响因素有多少，与研报的盈利预测准确度的关系。研究范围是样本在该版本库里的全部研报（hs300_full、v3 为 17,748 篇），包括 v3 图为空的研报（不按 `n_edges > 0` 筛选，“没有逻辑链”本身是比较对象，这一点与 forecast_accuracy 不同）；回归样本是其中 accuracy 的基础样本（`base`，17,718 篇）。逻辑链变量用 category_describe 的计算函数重算（口径与它一致）：每类一个哑变量 D_c = 1{因素个数 ≥ 1}（不缩尾、不标准化），因素个数 N_c 只在回归样本中 D_c = 1 的研报内按 1%/99% 缩尾、回归时在估计样本内标准化。被解释变量（数据文件派生的 `PMED180_NP_H1/H2/H3`）、六个控制变量和同一窗口的 `PEERLAG_Hh`、缩尾、券商分组、行业、按公司聚类的 CR1 标准误都照搬 forecast_accuracy（只 import 它的函数和常量）。设定六档：无、行业 + 年度、公司 + 年度、公司 + 年度 + 券商（主设定）、主设定再加抽取模型固定效应（v3 的 `reports.model`：含“、”的记“混合”，空串记“无调用”）、主设定的控制变量再加研报长度 LnLen = ln(n_chars)（n_chars 取自 `data/text/v4/reports.parquet`，即 v3 所读文本的清理后正文字数，在回归样本内按 1%/99% 缩尾）；后两档是稳健性，不叠加。分析一：五个 D_c 同时放入，三个窗口 × 六档；分析二：每类只看 D_c = 1 的研报、放入 N_c，五类 × 三个窗口 × 六档。另有两组稳健性：分析一每个 D_c 单独放入（三个窗口 × 六档）；主设定下把被解释变量换成数据文件的其余 51 个准确度指标（9 个定义 × 净利润 / EPS × 三个窗口，都在回归样本内缩尾），分析一、分析二都做。`reg_all.csv` 的 `block` 列区分这三块（`specs`、`single`、`definitions`）。只读上游成品，不调用大模型，每次覆盖自己的输出；默认 `--sample hs300_full --version v3`。例：`python run.py study category_accuracy`。输出在 `output/studies/category_accuracy/<样本>_<版本>/`（回归样本 `sample_report.parquet`、全部系数的长表 `reg_all.csv`（原始单位）、`tables/` 下的表 csv（系数乘以 100）、`manifest.json`，以及人工撰写的文档 `五类财务逻辑链与分析师预测准确度.md`），口径和各文件见 `src/studies/category_accuracy/__init__.py` 开头。

### study framework_divergence：分析师逻辑框架分歧度与未来股票收益

同一家公司同一期的各篇研报在五类财务逻辑链上“有没有”的不一致程度，与下一期股票收益的关系，只做分组看收益（不做回归、风险调整或信息系数）。每篇研报、每个大类的 D_c（五大类和“提到”的口径同 category_describe，用它的计算函数重算，图为空的研报五类都记 0）按公司（stock_code）和期分组，求组内 0/1 序列的样本标准差（ddof = 1，等于 sqrt(n/(n−1)·p(1−p))），得到 SD_REV、SD_COST、SD_EXP、SD_EARN、SD_VAL 和五个的平均 SD_MEAN；只在研报数 n ≥ 2 的公司期上有定义；六个 SD 都四舍五入到 12 位小数（SD_MEAN 用四舍五入前的五个值求平均再四舍五入）后再分组，使数学上相等的并列值落在同一组。分期两个版本：半年版（2024H1、H2，与 category_describe 的 `company_half.parquet` 逐行核对，两边的 SD 都四舍五入到 12 位后要求完全相等，不一致就报错）和季度版（2024Q1–Q4）。按特征排序构建组合（Fama and French 1992/1993 的做法）：每期结束时（期末日当天或之前最后一个交易日）按该期的指标分组，每个版本 × 指标 × 期按 `pd.qcut(值, 5, duplicates='drop')` 分组，并列值不拆开，按实际组数报告（G1 最低、最高组为实际最高组）；分组样本是 n ≥ 2 且持有期内至少有 1 个日收益的股票。组合成分在持有期（形成日之后的第一个交易日到下一期最后一个交易日）内固定，各持有期首尾相接成连续的日度序列（半年版 2024-07-01 至 2025-06-30，季度版 2024-04-01 至 2025-03-31）。个股日收益 = 当日 `close` ÷ 上一个未停牌交易日的 `close` − 1（`close` 是后复权收盘价，“未停牌”的定义同 `src/accuracy/controls.py`；停牌日没有收益，复牌日相对停牌前最后一个收盘价计算，不再交易的股票从那天起不贡献收益）；组合日收益：等权（EW）为当天组内有收益的股票的简单平均，市值加权（VW）以上一个未停牌交易日的总市值为权重；多空 H−L = 当天最高组 − 最低组。每个版本 × 指标 × 加权方式 × 组（含 H−L）报告日均收益（%）、年化（日均 × 242）、Newey-West t（Bartlett 核，滞后 L = floor(4·(T/100)^(2/9))，现为 4；p 值用正态近似，没有 scipy）；另对每个持有期单独检验 H−L（分段）。不做风险调整。各组特征（股票数、指标均值、平均研报数、形成日平均总市值）每期一行、另有跨期均值。只读上游成品，不调用大模型，每次覆盖自己的输出（文档除外）；默认 `--sample hs300_full --version v3`。例：`python run.py study framework_divergence`。输出在 `output/studies/framework_divergence/<样本>_<版本>/`（两个版本合在一起、每个公司期一行的 `company_period.parquet`（列 `freq` 区分版本，含指标、形成日、取价日、形成日市值、持有期起止日和持有期内有日收益的天数，不含买入持有收益）、每个 date × 版本 × 指标 × 加权方式 × 组一行的 `daily_portfolios.parquet`（`ret`、`n_stocks`）、整段序列统计 `portfolio_summary.csv`、分段的 H−L `subperiod_hl.csv`、各组特征 `groups.csv`（另有 `period` = mean 的跨期均值行）、`manifest.json`，以及人工撰写的文档 `分析师逻辑框架分歧度与未来股票收益.md`），口径和各文件见 `src/studies/framework_divergence/__init__.py` 开头。

### study category_divergence：五大类连接分布的分歧度

同一家公司同一期的各篇研报把影响因素连到五大类的比例分布有多不一样，比 framework_divergence 的 0/1 标准差多了什么，能否解释盈利预测离散度和未来收益。每篇图非空的研报 i、大类 c：m_ic = category_describe 的因素个数（直接复用 `describe.compute`；运行时按 edges 独立重算并核对 m_ic ≥ 1 ⇔ D_c = 1，不一致报错），分布 w_ic = m_ic / Σ_c m_ic，图为空的研报不参与 JS、但计入研报数。两篇之间用以 2 为底的 JS 散度（[0, 1]）。公司 × 期（半年版、季度版，分期同 framework_divergence）：JS_X（主指标，不同券商的研报对的 JS 均值）、JS_ALL（全部研报对）、JS_POOL（每家券商的 m_ic 先相加，券商两两之间）；至少 3 家券商有非空研报才有定义。EJS_X = JS_X − JS_X_NULL，JS_X_NULL 是把该期全部“因素-大类单位”的大类标签在保持每篇单位数不变的条件下置换 500 次重算 JS_X 的均值（种子按公司期固定，与遍历顺序无关），ZJS_X = EJS_X ÷ 置换标准差；稳健性 JS_X_B5、EJS_X_B5 要求至少 5 家券商。三组结果：(1) 描述统计、与六个 SD 和规模变量的 Pearson / Spearman 相关、JS_X / EJS_X 对五个 SD 的 R²；(2) 预测离散度 = 期内每家券商（ORG_CL）对目标年度最新一条预测的样本标准差 ÷ |均值|（至少 3 家，读法照 `src/accuracy/forecasts.py`，净利润 PROFIT 和收入 OP_REVEN；窗口 1 / 2 / 3 = 目标年度为度量期所在日历年 / 下一年 / 再下一年，列名 FY0、FY1、FY2），对同期 t 和未来第 1–3 期（季度版最远 2025Q3，半年版最远 2026H1，未来一期的窗口按那一期的日历年定）的离散度回归，解释变量 JS_X、JS_ALL、JS_POOL（主结果）和 EJS_X、SD_MEAN 各自单独放入（离散度在面板内 1%/99% 缩尾、解释变量标准化、按公司聚类；四档固定效应和控制变量设定，未来时点另加控制同期离散度的一档）；(3) 按 JS_X、EJS_X、JS_ALL、JS_POOL（及两个稳健性变量）分五组，做法和输出列完全照 framework_divergence（分组和组合函数写成带参数的版本，每次运行用它们重做 framework_divergence 的六个 SD 并与其 csv 逐字节比较）。变量层不缩尾、不标准化。独立手算核对：`python -m src.studies.category_divergence.selfcheck`（不经过主流程，重算贵州茅台 2024Q2、2024H1 的 JS_X、JS_ALL、JS_POOL）。输出在 `output/studies/category_divergence/<样本>_<版本>/`（`company_period.parquet`、`dispersion.parquet`、`describe.csv`、`corr.csv`、`r2.csv`、`reg_panel.parquet`、`reg_all.csv`、`reg_summary.csv`、写文档用的汇总表 `tables/*.csv`、`daily_portfolios.parquet`、`portfolio_summary.csv`、`subperiod_hl.csv`、`groups.csv`、`manifest.json`，以及人工撰写、运行时不改动的文档 `五大类连接分布分歧度与盈利预测离散度.md`；文档里的表用 `python -m src.studies.category_divergence.doc_tables` 从 `tables/` 生成，`--check` 逐格核对），口径和各文件见 `src/studies/category_divergence/__init__.py` 开头。

### study category_divergence_monthly：月度连接分布分歧度与 AFD

把 category_divergence 做成月度，直接看同一个月里逻辑分歧（五大类连接分布的研报间 JS 散度）与数值分歧（分析师 EPS 预测离散度 AFD，Goulding, Harvey & Kurtović 2026 的口径：当月有效的 2024 财年 EPS 预测在券商之间的标准差 ÷ |均值| × 100，至少 2 家，剔除 |均值| < 0.10 元）的相关关系。每篇的 m_ic 直接用 `category_divergence.compute.report_counts`。两种口径：存量口径（主）在每个月末取 (月末 − 105 天, 月末] 内每家券商（broker）最新的一份样本研报（同一天按预测表的 CREAT_TM、SEQ、report_id），JS_S = 其中图非空的研报两两之间的 JS 均值（至少 3 家），另有置换修正的 EJS_S、0/1 标准差 SD_MEAN_S、新旧程度 AGE_MEAN 等；流量口径（对照）用当月发布的全部研报，指标同季度版（JS_X、JS_ALL、JS_POOL、EJS_X、SD_MEAN）。AFD 覆盖预测表全部券商（ORG_CL），发布日在 (月末 − 105 天, 月末] 内每家取最新一条；另有只用入选样本研报本篇预测的 AFD_SAME_S，以及 V1–V8（目标年度、沿用期、流量、同批研报、净利润、不剔除、至少 3 家、下一年）和存量口径的 R1–R8 稳健性。分析：混合相关、逐月横截面相关、对月份 / 公司 + 月份去均值后的相关、每月三分组、五档固定效应和控制变量的回归（按公司聚类）、稳健性汇总，以及研报对层面（同一组内 JS 与预测差的关系，组固定效应）。运行时核对 JS 单元检查、各月研报数之和、月度计数按季度加总与 category_divergence 季度版逐行相同；独立手算：`python -m src.studies.category_divergence_monthly.selfcheck`；文档的表用 `python -m src.studies.category_divergence_monthly.doc_tables` 从 `tables/` 生成，`--check` 逐格核对。输出在 `output/studies/category_divergence_monthly/<样本>_<版本>/`（`company_month_stock.parquet`、`company_month_flow.parquet`、`afd.parquet`、`stock_selected.parquet`、`reports.parquet`、两个分析面板、`s_*.csv`、`f_*.csv`、研报对的 parquet 和 csv、对应诊断 csv、`tables/*.csv`、`manifest.json`，以及人工撰写的文档 `月度连接分布分歧度与预测离散度.md`），口径和各文件见 `src/studies/category_divergence_monthly/__init__.py` 开头。

### study category_divergence_monthly_returns：月度逻辑分歧度与下月收益

每个月末按 category_divergence_monthly 存量口径的逻辑分歧指标把公司分五组，看下一个自然月的收益。直接读它输出的 `company_month_stock.parquet`（不重算，找不到就报错）：主口径取 `variant == 'S'`，样本为 JS_S（逻辑分歧度）有定义的公司月（2024 年 12 个月末共 2962 个），JS_S、EJS_S（净逻辑分歧度）、SD_MEAN_S（大类有无分歧度）三个指标都在这同一批公司上排序。每个月末按（指标四舍五入到 12 位，6 位代码）升序、按名次等分五组（第 k 名归入 floor(5k/N) + 1 组，各组公司数相差不超过 1，`ties.csv` 报告并列），持有下一个自然月（2024-02 至 2025-01）。个股月收益 = 持有月月末当天或之前最后一个未停牌交易日的 `close` ÷ 排序月末当天或之前最后一个未停牌交易日的 `close` − 1（`close` 是后复权收盘价，读法同 `src/accuracy/controls.py`；整月停牌为 0，月内退市用最后一个价格）；组合等权和以排序月末取价日的总市值加权，高减低 = G5 − G1。每组 12 个月的均值和 t（另存 Newey-West 滞后 1 阶的 t）；CAPM：R_p − R_f 对 R_m − R_f 的 12 个月 OLS（高减低的左边不减 R_f），R_m = 排序月末上市且有价格的全部沪深 A 股按取价日总市值加权的月收益，R_f = 一年期定期存款基准利率 1.5% 折成月度（项目数据里没有无风险利率序列）。另有日度版本（同样的分组，组合日收益按上一个未停牌交易日的总市值加权，Newey-West t 和日度 CAPM α）和稳健性（窗口 180 天 `S_R2`、窗口不设上限 `S_R3`、去掉 1–3 月、至少 5 家券商 `JS_S_B5` 有定义，只报高减低）。运行时核对各月五组的公司数、全部沪深 A 股的日收益连乘与月收益一致；独立手算：`python -m src.studies.category_divergence_monthly_returns.selfcheck`；文档的表用 `python -m src.studies.category_divergence_monthly_returns.doc_tables` 从 `tables/` 生成，`--check` 逐格核对（两项结果写进 `manifest.json`，主流程重跑后要重新运行）。输出在 `output/studies/category_divergence_monthly_returns/<样本>_<版本>/`（`stock_returns.parquet`、`members.parquet`、`portfolio_monthly.csv`、`summary.csv`、`robust.csv`、`groups.csv`、`group_counts.csv`、`ties.csv`、`market_monthly.csv`、`daily_portfolios.parquet`、`market_daily.csv`、`daily_summary.csv`、`tables/*.csv`、`manifest.json`，以及人工撰写的文档 `月度逻辑分歧度与下月收益.md`），口径和各文件见 `src/studies/category_divergence_monthly_returns/__init__.py` 开头。

## 数据

`data/` 不入 git，需要这些文件：

| 路径 | 内容 | 谁用 |
|---|---|---|
| （已移走）`HS300_reports_2024/` | 研报纯文本，2026-12-08 移到 `academic_data/cn_analyst_reports/2024/MM/DD/<GUID>.txt`（`src/config.py` 的 `TXT_DIR`） | text、graph |
| （已移走）`EST_COMP_TN/<年>/<年>-<月>.parquet` | 分析师盈利预测，2026-12-08 移到 `academic_data/cn_analyst_reports_forecasts/EST_COMP_TN/`（`src/config.py` 的 `EST_DIR`） | accuracy；study（中位数核对） |
| （已移走）`forecast_errors.parquet` | 外部提供的预测误差（每篇研报 3 个预测年度 × 净利润 / EPS；同行窗口的具体取法文件未附说明），2026-12-08 移到 `academic_data/cn_analyst_reports_forecasts/forecast_errors.parquet`（`src/config.py` 的 `FORECAST_ERRORS`） | study（被解释变量） |
| `market_data/daily_stock_data.parquet` | 个股日行情 | accuracy |
| `market_data/financial_data.parquet` | 财务数据（年报实际值、公告日） | accuracy |
| `market_data/industry.xlsx` | 行业分类（申万一级） | study |
| `market_data/index_stock.parquet` | 指数成分股 | sample（`hs300_full` 的成分股） |
| `hs300_2024_dag_covered.csv` | `hs300_deep` 研究范围的公司名单（241 家） | study |

## 历史

- 2026-11-23 精简过一次项目结构。之前的全部代码和文档在标签 `pre-cleanup` 里，包括已移出的几条研究线：五层估值逻辑图和研报分歧度、逻辑结构与 2025 年股价和财务指标的回归、研报发布后的市场反应、预测准确度回归的早期版本。它们的文档在 `output/archive/docs/`。
- 2026-11-25 把“抽取版本”和“样本”分开管理，输出按这两个概念重排（对照表见上面“旧路径到新路径”），文档并入研究输出目录。重构前的状态在标签 `pre-layout` 里；重构前后下游结果的数值逐位相同。
- 2026-11-26 给 text 步骤加上“文本版本”：现行规则成为只读的文本版本 v1（代码移到 `src/text/v1/`，产物留在原位置），文本筛选和下游抽取分开；v1 库的存档全部仍然有效。
