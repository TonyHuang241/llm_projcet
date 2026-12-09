# cross_firm_momentum：基于研报逻辑相似度的 cross-firm momentum

自成一体的子项目：一套自己的代码（`cfm/`）、一份配置（`config.json`）、自己的输出（`output/`），只读 `academic_data` 下的原始数据，
不 import 仓库根目录的 `src`，也不读仓库的 `data/`、`output/`。口径沿用旧研究 `src/studies/category_peer_momentum`（同伴、PR 信号、五分组）
和 `src/studies/category_peer_momentum_factors`（多因子 α），不含其中的 OWN\_<类别> 对照组、逐月截面回归和其他变体。

## 研究问题

分析师在研报里写出的“哪些因素影响收入、成本、费用、盈利、估值”刻画了公司的经营逻辑。逻辑相近的公司是否构成经济上相关的同伴，
使得同伴上一期的收益能预测本公司下一期的收益（cross-firm momentum）？用 2024 年研报找出每家公司逻辑最相似的同伴（一次构建、固定不变），
在 2025 年按同伴上一期收益每期五分组，看高减低组合的平均收益和多因子 α。频率可选月度（2025-01 … 2025-12 共 12 个月，按同伴上月收益
每月五分组）或周度（2025 年 52 周，每周末按同伴过去 4 周、约一个月的累计收益重新五分组），由 `config.json` 的 `frequency` 切换。
逻辑相近的公司常在同一行业，为区分逻辑链动量与行业动量，再做行业动量 × 逻辑链动量的 5 × 5 条件双重排序：先按同行业其他股票的过去收益分组，
再在组内按逻辑链同伴的过去收益分组，看控制行业动量后逻辑链动量的高减低收益是否仍在。

## 口径

- **类别**：REV 收入、COST 成本与毛利、EXP 费用、EARN 盈利与业绩、VAL 公司估值，五类各自单独做，不合并；缺某类向量的公司不参与该类。
- **因素表**：每篇研报每个大类的不同影响因素（report_id、category、cause 去重）。category 取边的结果端种子词所在大类
  （edges 按 (report_id, effect) 对上 nodes 的种子词节点，并核对与 edges.effect_category 一致）。
- **因素向量**：因素短语的 bge-base-zh-v1.5 [CLS] 向量（max_len 64、批大小 256），单位化后转 float16 再转回、再单位化，记为 $a_x$。
  文本清单为全部 17748 篇研报中不同 cause 排序后的列表（24885 个）。
- **公司向量**：类别 $c$ 中，$a_x$ 减去该类全样本均值 $\mu_c$（每次“研报 × $c$ 类因素”出现各计一次），不再单位化；研报向量 = 研报内该类
  因素去中心向量的均值；公司向量 = 公司全部含该类因素研报的研报向量均值。都不单位化，只在算余弦时除以长度。
- **同伴**：每类只在有该类向量的公司之间，取公司向量余弦相似度最高的 $K$ 家其他公司（$K = 5$ 为主，$K = 10$ 稳健；稳定排序，
  并列时代码小的在前）。2024 年研报构建一次，整个回测期不变。
- **频率与期**：`frequency` 取 `month`（自然月）或 `week`（周六至周五，pandas `W-FRI`）。持有期 = 期末（月末、周五）落在
  [`hold_start`, `hold_end`] = [2025-01-01, 2025-12-31] 内的期：月度为 2025-01 … 2025-12（12 个月）；周度为 52 周，第一周 2024-12-28 … 2025-01-03，
  最后一周 2025-12-20 … 2025-12-26（2025-12-27 … 2026-01-02 这一周的周五在 hold_end 之后，不算）。排序期为前一期（月度：2024-12 … 2025-11；
  周度：2024-12-21 … 2024-12-27 起的 52 周）。交易日历里没有任何交易日的期整期跳过（排序期取前一个有交易日的期）；2025 年月度、周度都没有这种期，
  春节（1-28 … 2-4）、国庆（10-1 … 10-8）所在各周都至少有一个交易日。期末取价日 = 期末当天或之前最后一个交易日。
- **期收益**：排序期 $f$ 期末取价日有行情的股票，从 $f$ 期末取价日（或之前最后一个未停牌交易日）的后复权收盘价到持有期 $h$ 期末取价日
  （或之前最后一个未停牌交易日）的收盘价之比 − 1，等价于期间日收益连乘；持有期整期停牌或已退市时记 0。月度、周度同一规则。
- **信号**：排序期 $t$ 的 $\mathrm{PR}_{it}$ = $K$ 家同伴过去 $w$ 期（$t - w + 1, \dots, t$）累计收益 $\prod (1 + r) - 1$ 的等权均值，$w$ 为
  `signal_periods`：月度 $w = 1$（同伴上月收益），周度 $w = 4$（同伴过去 4 周、约一个月的累计收益，每周滚动更新一次）。同伴 $w$ 期都有收益才算
  有累计收益，有累计收益的同伴至少 $\lceil K/2 \rceil$ 家。
- **五分组**：每个排序期末按 PR（四舍五入到 12 位，再按代码）从小到大分五组（第 $k$ 名，从 0 数起、共 $N$ 个，归入第 $\lfloor 5k/N \rfloor + 1$ 组），
  持有一期 $t+1$（不在期内再平衡）。等权（EW）和按排序期末取价日总市值加权（VW），G5 − G1 为高减低（H-L）。
- **因子**：9 个模型（CAPM、FF3、Carhart、FF5、Novy-Marx、HXZ、Stambaugh-Yuan、DHS、BetaPlus）取 cn_market_factors 中各模型（经典算法）的
  收益率文件。月度直接用月收益率文件，按持有月对齐。周度用日收益率文件，每个因子（含 MKT、RF）在持有周的交易日上连乘
  $\prod_d (1 + f_d) - 1$，其中 $f_d$ 为交易日 $d$ 的日收益；$\mathrm{MKT} - \mathrm{RF}$ 用连乘后的 MKT 减连乘后的 RF。持有周的每个交易日都要在
  每个日度因子文件里（文件缺某天或多出该周的非交易日时报错）。文件的 MKT 是原始收益，RF 取该模型文件的 RF。
- **α（时间序列回归）**：每个 类别 × K × 加权 × 组 × 模型，用持有期 $m$ 的组合收益做 OLS。G1…G5 为
  $R_{p,m} - \mathrm{RF}_m = \alpha + \beta' F_m + \varepsilon_m$，H-L 为 $R_{5,m} - R_{1,m} = \alpha + \beta' F_m + \varepsilon_m$（左边不减 $\mathrm{RF}_m$）。
  其中 $R_{p,m}$ 是组 $p$ 在持有期 $m$ 的组合收益，$R_{5,m}$、$R_{1,m}$ 是 G5、G1 的组合收益；$F_m$ 由 $\mathrm{MKT}_m - \mathrm{RF}_m$ 和该模型的其余因子组成。
  $\alpha$ 的单位为 %／月或 %／周。明细表同时给普通 OLS $t$ 和 Newey-West $t$（Bartlett 核、滞后 `nw_lag` = 1 阶、不做小样本修正）及各自的 $p$
  （自由度 $n - k - 1$，$n$ 为持有期数，$k$ 为因子数）；展示表用哪种 $t$ 由 `t_stat` 按频率指定：月度用 NW $t$，周度用普通 $t$，星号按同一种 $t$ 的 $p$。
- **MEAN**：不含因子的“模型”，G1…G5 为 $R_{p,m} - \mathrm{RF}_m$ 的均值，H-L 为 $R_{5,m} - R_{1,m}$ 的均值，$\mathrm{RF}_m$ 取 CAPM 文件的 RF
  （周度为 CAPM 日度文件 RF 的周内连乘）；相当于上面的回归去掉 $\beta' F_m$，$t$、$p$ 的算法同上，自由度为 $n - 1$。

### 行业动量 × 逻辑链动量的条件双重排序（double）

- **行业**：申万一级行业（2021），取 `industry.xlsx` 中证券代码形如 000001.SZ、600000.SH 的行（沪深 A 股 5224 家，31 个行业），再按
  `manual_industry` 补上行业表里没有的 600837（非银金融）、601989（国防军工）。326 家研报公司中只有 601059 没有行业（同伴表的 324 家中也是这一家），
  它不进入双重排序。
- **行业动量**：排序期 $t$ 的 $\mathrm{IND}_{it}$ = 与公司 $i$ 同一申万一级行业的全部其他沪深 A 股（行业表里该行业的全部股票，去掉 $i$ 自己）
  过去 $w$ 期累计收益 $\prod (1 + r) - 1$ 的等权均值。期收益、累计收益的取法和“$w$ 期都要有收益”的要求与 PR 的同伴收益完全相同（同一段代码），
  同行业至少 1 家有累计收益；同行业没有有效收益的公司不进入。
- **样本**：每个 类别 × K、每个排序期，有 PR（口径同单排序）、有 IND、有持有期收益的公司（每期约 264 … 323 家，随类别而异）。
- **条件排序**：每个排序期先按 IND 分五组 I1（低）… I5（高），再在每个 IND 组内按 PR 分五组 P1（低）… P5（高），共 25 格；两次排序都用
  单排序的规则（四舍五入到 12 位、再按代码，第 $k$ 名归入第 $\lfloor 5k/N \rfloor + 1$ 组）。每期每格都要非空，否则报错；每格每期 10 … 13 家。
- **组合**：每格 EW / VW 组合收益（同单排序）。另构造：每个 I 行的 P5 − P1；每个 P 列的 I5 − I1；I5 − I1 行的 P5 − P1，即差中差
  $(R_{I5,P5} - R_{I5,P1}) - (R_{I1,P5} - R_{I1,P1})$；“平均”行 = 5 个 I 组同一 P 列组合收益的等权平均 $\frac{1}{5}\sum_{i} R_{Ii,Pj}$
  （控制行业动量后的逻辑链动量组合），以及平均行的 P5 − P1。其中 $R_{Ii,Pj}$ 为 IND 第 $i$ 组内 PR 第 $j$ 组的组合收益。
- **α**：所有组合都做 MEAN 和 9 个模型的时间序列回归（同单排序）；单格和平均行的单格左边为 $R - \mathrm{RF}$，所有高减低（P5 − P1、I5 − I1、差中差）不减 RF。
  因为回归对左边是线性的，高减低的 $\alpha$ 等于对应两格 $\alpha$ 之差，平均行的 $\alpha$ 等于 5 个 I 组 $\alpha$ 的平均。

## 数据来源

都在 `config.json` 的 `data_root`（`C:/Users/win11/projects/academic_research/academic_data`）下，只读：

| 数据 | 文件 | 用途 |
|---|---|---|
| 研报逻辑链 | `cn_analyst_reports_logic_chain/` 的 reports、edges、nodes | 研报样本（17748 篇、326 家，公司 = stock_code 前 6 位）、因素表 |
| 日行情 | `cn_market_data/daily_stock_data.parquet` | 期收益、排序期末市值、交易日历（沪深 A 股，后复权收盘价） |
| 因子 | `cn_market_factors/` 下 9 个模型的月收益率 csv（月度）、日收益率 csv（周度） | 多因子 α、MEAN 的 RF |
| 行业 | `cn_market_data/industry.xlsx`（Wind 导出：证券代码、简称、申万一级行业（2021）、证监会门类） | 双重排序的行业动量 |

## 运行

用仓库的虚拟环境（依赖见仓库根目录 requirements.txt；peers 一步要 torch、transformers，本机 HF 缓存里有 BAAI/bge-base-zh-v1.5）：

```
.venv\Scripts\python.exe cross_firm_momentum\run.py                   # 三步都跑（--step all：peers、momentum、double）
.venv\Scripts\python.exe cross_firm_momentum\run.py --step peers      # 只算同伴
.venv\Scripts\python.exe cross_firm_momentum\run.py --step momentum   # 只算信号、组合和 α（频率按 config）
.venv\Scripts\python.exe cross_firm_momentum\run.py --step double     # 只做行业动量 × 逻辑链动量的双重排序（频率按 config）
.venv\Scripts\python.exe cross_firm_momentum\run.py --step momentum --frequency month   # 本次改用月度
```

从任意工作目录都能运行；`--config` 可指定别的配置文件。频率以 `config.json` 的 `frequency` 为准（当前为 `week`），只改这一个参数就切换全部口径和
输出文件；`--frequency` 只覆盖本次运行。

- **peers**：读逻辑链 → 因素表 → bge 向量（只在内存里算，GPU 上约 1 分钟）→ 公司向量 → 同伴，写 `output/peers.csv`。只有逻辑链数据、
  `embedding` 或同伴参数（`categories`、`ks`）变了才需要重跑。向量计算只用本机 HF 缓存、不联网（设了 `HF_HUB_OFFLINE=1`，本机没有模型时会报错）。
- **momentum**：读 `output/peers.csv`（不存在就报错，提示先跑 peers）、日行情、因子文件 → PR 信号 → 五分组 → 组合收益（只在内存里）→
  时间序列回归，写 `output/alpha_table_<频率>.csv`（论文格式的展示表）、`output/alpha_details_<频率>.csv`，频率后缀为 `month` 或 `week`，两种频率的
  结果互不覆盖。行情、因子数据或其余参数（`frequency`、`hold_start`、`hold_end`、`t_stat`、`signal_periods`、分组、`nw_lag`、`factor_models` 等）变了只需重跑这一步。
  日行情要覆盖到最后一个持有期之后（读到期末后 20 天确认）；月度每个持有月都要在各模型的月度因子文件里，周度每个持有周的每个交易日都要在
  各模型的日度因子文件里，否则报错。
- **double**：读 `output/peers.csv`、日行情、因子文件、行业表 → PR、IND → 条件双重排序 → 组合收益（只在内存里）→ 时间序列回归，写
  `output/double_sort_table_<频率>.csv`、`output/double_sort_details_<频率>.csv`。与 momentum 共用读数据到算出信号的一段，不依赖 momentum 的输出；
  行业动量要全部沪深 A 股的期收益，所以比 momentum 慢。展示表的 α 列 / 行用哪些模型由 `double_sort_models`（当前 CAPM、FF3、FF5）指定。
  行业表里没有、要手工补行业的公司写在 `manual_industry`。仓库环境没有 openpyxl，行业表直接解析 xlsx 的 XML。

耗时（2026-12-08，GTX 1070 Ti）：peers 64 秒；momentum 月度约 7 秒、周度约 12 秒；double 月度约 26 秒、周度约 41 秒。

## 输出（`output/`）

**peers.csv**（中间结果）：每个 类别 × K × 公司 × 名次 一行。

| 列 | 含义 |
|---|---|
| cls | 类别代码（REV、COST、EXP、EARN、VAL） |
| K | 同伴数 |
| code | 公司 6 位代码 |
| rank | 同伴名次（1 = 最相似） |
| peer | 同伴公司代码 |
| sim | 两家公司该类公司向量的余弦相似度 |

**alpha_table_month.csv、alpha_table_week.csv**（展示表，论文格式）：`ks` 里每个 K 下每个类别 × 加权方式一张表，共 2 × 5 × 2 = 20 张，编号连续：
表 1–10 为 $K = 5$，表 11–20 为 $K = 10$；同一 K 内按类别（REV、COST、EXP、EARN、VAL）、等权在前、市值加权在后上下排列，表与表之间空一行，
两组 K 的表格式完全相同，只是标题里的 K 不同。每张表第一行是标题（写明“月度”或“周度”），第二行是表头：第一列为组合，其余列为
MEAN 和 9 个模型（CAPM、FF3、Carhart、FF5、Novy-Marx、HXZ、Stambaugh-Yuan、DHS、BetaPlus）。G1（低）… G5（高）、H-L 各占两行：上行为
$\alpha$（%／月或 %／周，3 位小数；MEAN 列为均值），按所选 $t$ 的 $p$ 值加 \*\*\*、\*\*、\*（1%、5%、10%）；下行为括号里的所选 $t$（2 位小数）：月度表为 NW $t$，
周度表为普通 OLS $t$（`t_stat`）。表后一行表注，写明持有期（首末持有月或周及个数）、单位和 $t$ 的类型。数值单元格写成 Excel 文本公式（如 `="(0.36)"`），
否则 Excel 打开时会把括号里的 t 当成负数、并去掉末尾的 0；用 pandas 等程序读数值请用明细表。

**alpha_details_month.csv、alpha_details_week.csv**（明细表）：每个 类别 × K × 加权方式 × 组 × 模型（含 MEAN）一行，共 1200 行。

| 列 | 含义 |
|---|---|
| cls、K、weighting、group、model | 类别代码；同伴数；EW / VW；G1…G5、H-L；模型 |
| frequency、signal_periods | month 或 week；信号窗口期数 $w$ |
| n_periods、first_hold、last_hold | 持有期数，第一个、最后一个持有期（月度如 `2025-01`，周度如 `2024-12-28/2025-01-03`） |
| mean_n_stocks | 每期平均股票数（H-L 为 G5、G1 两组之和） |
| alpha_pct、alpha_se | $\alpha$（MEAN 为均值）及其普通标准误，都是 %／期 |
| alpha_t、alpha_nw_t | $\alpha$ 的普通 $t$、NW $t$ |
| alpha_p、alpha_p_nw | 按普通 $t$、NW $t$ 的双侧 $p$，自由度 $n - k - 1$（MEAN 为 $n - 1$） |
| r2 | $R^2$（MEAN 为空） |
| beta_<因子>、beta_<因子>_nw_t | 因子载荷及其 NW $t$；因子为 MKT_RF（$\mathrm{MKT} - \mathrm{RF}$）和各模型的其余因子，该模型不含的因子为空 |

**double_sort_table_month.csv、double_sort_table_week.csv**（展示表，论文格式，写法同 alpha_table）：每个 K（5 在前）× 类别 × 加权（等权在前）
一张表，共 20 张，编号连续，表间空一行。标题如“表 1  收入类（REV）：行业动量与逻辑链同伴动量的条件双重排序，月度，等权，K = 5”。表头为
`行业动量＼逻辑链动量`、P1（低）… P5（高）、P5−P1、$\alpha$\_CAPM、$\alpha$\_FF3、$\alpha$\_FF5。行依次为 I1（低）… I5（高）、平均、I5−I1，
然后是 $\alpha$\_CAPM、$\alpha$\_FF3、$\alpha$\_FF5 三行，每行下面跟一行括号 $t$。I 行和平均行：P1 … P5 列为该格超额收益的均值（MEAN），P5−P1
列为该行 P5 − P1 的均值，$\alpha_M$ 列为该行 P5 − P1 在模型 $M$ 下的 $\alpha$。I5−I1 行：P1 … P5 列为该列 I5 − I1 的均值，P5−P1 列为差中差的均值，
$\alpha_M$ 列为差中差在模型 $M$ 下的 $\alpha$。$\alpha_M$ 行：P1 … P5 列为该列 I5 − I1 在模型 $M$ 下的 $\alpha$，P5−P1 列为差中差在模型 $M$ 下的 $\alpha$，
右下角 $\alpha \times \alpha$ 区域留空。单位 %／月或 %／周，3 位小数、按所选 $t$ 的 $p$ 加星号；$t$ 为 2 位小数，类型按 `t_stat`（月度 NW $t$，周度普通 $t$）。
表后一行表注，写明持有期、单位、排序方法、IND 和 PR 的定义及窗口、各行列含义、$t$ 的类型和星号标准。

**double_sort_details_month.csv、double_sort_details_week.csv**（明细表）：每个 类别 × K × 加权 × ind_group × pr_group × 模型（MEAN 和 9 个模型）
一行，共 5 × 2 × 2 × 7 × 6 × 10 = 8400 行。列同 alpha_details，只是 group 换成两列：

| 列 | 含义 |
|---|---|
| ind_group | I1 … I5、AVG（平均行）、I5-I1 |
| pr_group | P1 … P5、P5-P1（明细表里高减低用 ASCII 连字符，展示表里写成 −） |
| mean_n_stocks | 每期平均股票数；高减低、平均行为所含各格之和（如 I5-I1 × P5-P1 为 4 格之和，AVG × P1 为 5 格之和） |

其余列（cls、K、weighting、model、frequency、signal_periods、n_periods、first_hold、last_hold、alpha_pct、alpha_se、alpha_t、alpha_nw_t、alpha_p、
alpha_p_nw、r2、beta_<因子>、beta_<因子>_nw_t）的含义同 alpha_details。

## 代码

| 文件 | 内容 |
|---|---|
| `run.py` | 唯一入口，`--step` 取 all（默认，依次 peers、momentum、double）、peers、momentum 或 double；可选 `--frequency` 覆盖 config |
| `cfm/__init__.py` | 读 config.json，由 `frequency`、`hold_start`、`hold_end` 派生候选持有期，以及 `t_stat`、`signal_periods`、组名、行业表路径、`manual_industry`、`double_sort_models`、输出路径 |
| `cfm/data.py` | 读研报、因素表、日行情（截到最后一个持有期末并检查覆盖）、因子文件（月度按月对齐，周度由日度文件在持有周内连乘）、行业表（`load_industry`，补 manual_industry） |
| `cfm/peers.py` | 第一步：因素向量、公司向量、同伴，写 peers.csv |
| `cfm/momentum.py` | 第二步：期序列（跳过没有交易日的期）、期收益、窗口累计收益（`window_returns`）、同伴均值（`peer_mean`，PR 和 IND 共用）、PR 信号、五分组（`form_groups`，可指定排序变量和分组范围）、组合收益、MEAN 和 9 个模型的时间序列回归（`regress`、`records`），写 alpha_table_<频率>.csv、alpha_details_<频率>.csv；读数据到算出信号的一段（`prepare`）和写文件（`save`）与 double 共用；月、周共用一条流程 |
| `cfm/double_sort.py` | 第三步：行业动量 IND、IND × PR 条件双重排序、单格 / 高减低 / 差中差 / 平均行组合、双重排序展示表，写 double_sort_table_<频率>.csv、double_sort_details_<频率>.csv（回归、星号、写文件用 momentum 的函数） |
| `cfm/stats.py` | t 分布 p 值、带 NW 标准误的 OLS（不含因子时即均值检验） |
