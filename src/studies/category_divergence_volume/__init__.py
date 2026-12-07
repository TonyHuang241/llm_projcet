"""专题研究 category_divergence_volume：逻辑分歧与成交量。

文献（Bamber, Barron & Stober 1999；Cookson & Niessner 2020 等）认为“解读 / 模型不同”造成的分歧最直接的后果是成交量。这里检验分析师
逻辑图的分歧能不能解释 甲、定期报告公告期的异常成交额（事件层面）；乙、下个月的成交量（公司 × 月面板）。只读上游成品
（category_divergence_monthly 的 company_month_stock.parquet、reports.parquet、stock_selected.parquet，graph v3 的库（经 category_divergence 的
report_counts），日行情、财务表、forecast_errors.parquet、data/EST_COMP_TN、行业表），不调用大模型，不改其他步骤和其他研究的代码和输出；
每次运行覆盖自己的输出文件。上游月度研究的输出缺失时报错退出。

甲  公告期异常成交额（事件层面）
  事件      样本公司（hs300_full 在 v3 库里有研报的 326 家）的定期报告披露。主样本：2024 年内披露的 2023 年报、2024 一季报、半年报、
            三季报；补充样本：2025 年披露的 2024 年报、2025 一季报（逻辑图只到 2024 年底，单独成表）。公告日 D = 财务表
            （data/market_data/financial_data.parquet）的 date；用 forecast_errors.parquet 的年报 actual_ann 核对（一致率 < 95% 时报错停下）。
            第 0 天 = D 当天或之后该股第一个未停牌交易日（未停牌 = 非停牌、收盘价 > 0、总市值 > 0），离 D 之后第一个市场交易日超过
            5 个交易日的剔除。同一公司两次披露的第 0 天相差 ≤ 2 个市场交易日的合并为一个事件（D 取较早的，类型“年报和一季报合并”）。
  指标      研报日期在 [D − 105 天, D)（严格早于公告日）的样本研报，每家券商取最新一份（排序同月度研究：日期、CREAT_TM、SEQ、
            report_id），用月度研究的 one_snapshot 算：JS_S 逻辑分歧度（图非空的入选研报 ≥ 3 家）、SD_MEAN_S 大类有无分歧度、
            ENT_POOL 大类分散度、n_sel / n_sel_nonempty 入选券商数、units_mean 平均图大小、AGE_MEAN 平均研报年龄（D − 研报日期，天）；
            EJS_S 净逻辑分歧度 = JS_S − 置换均值（B = 500，种子 default_rng([20241231, 5, 6 位代码, D 的年, 月, 日])）。
            变体：_WALL 不设 105 天上限（D 之前全部样本研报；样本研报从 2024-01-01 起，所以 2024 年 3–4 月的事件即使主口径也被截短）、
            _W180 窗口 180 天。D 恰好是月末次日时，[D − 105, D) 与月度 (月末 − 105, 月末] 是同一段日期。
            第四个指标 QD_S 修正平方距离（后加；compute.qd_snapshot，JS 小样本偏差的闭式无偏修正，不做置换）：同一批入选研报里只用
            因素个数 m_i = Σ_c n_ic ≥ 2 的研报（n_ic = m_REV 等五列），w_ic = n_ic ÷ m_i，S_i = Σ_c n_ic(n_ic − 1) ÷ [m_i(m_i − 1)]，
            C_ij = Σ_c w_ic w_jc，D_ij = (S_i + S_j)/2 − C_ij（½ Σ_c (p_ic − p_jc)² 的无偏估计，可为负，不截断），QD_S = 全部研报对的均值；
            这样的研报 ≥ 3 份才有定义（QD_S_B5 ≥ 5 份），另存 n_qd、units_mean_qd；窗口变体 QD_S_WALL、QD_S_W180。
  预测离散度 AFD_E：月度主口径的时点换成 D：EPS、目标年度 2024、发布日在 [D − 105 天, D)、每家券商（ORG_CL）最新一条、≥ 2 家、
            |均值| ≥ 0.10 元，100 × 标准差 ÷ |均值|；回归用 ln(1 + AFD_E)。只算主样本。
  被解释变量 AV_MA_01 = ln(第 0、+1 天该股成交额占全 A（代码 0、3、6 开头的沪深 A 股）当日成交额比重的均值 ÷ 第 −60 到 −11 天该比重的
            均值)；相对序号按该股未停牌交易日数；有效日 = 未停牌且成交额、成交量 > 0；基准期至少 30 个有效日，事件窗每天都要有效。
            另算 AV_RAW_01（不做市场调整）、AV_MA_02（[0,+2]）、AV_MA_M11（[−1,+1]）、AV_VOL_01（成交量占全 A 成交量）。
  控制变量  ABS_CAR = |第 +1 天收盘 ÷ 第 −1 天收盘 − 1 − 同期（市场交易日连乘）全 A 市值加权市场收益|；SURP_W = |单季归母净利润同比变化|
            ÷ 第 −11 天总市值（合并事件取较大者），主样本、补充样本内分别 1%/99% 缩尾；LN_TURN_BASE = ln(基准期有效日 成交额 ÷ 总市值 的
            均值)；VOL_BASE = 基准期日收益标准差；LN_MKCAP = ln 第 −11 天总市值；LN_NB = ln(n_sel_nonempty)；LN_UNITS = ln(units_mean)；
            AGE_MEAN；LN_AFD；ENT_POOL。
  回归      核心解释变量在回归样本内标准化；src.ols.fit（手写 OLS，CR1 按公司聚类，p 用 t(G − 1)，固定效应单例反复剔除）；另报按第 0 天
            日期聚类的 t。样本 = 主样本 JS_S 有定义的事件（前三个指标同一批）；QD_S 用其中 QD_S 有定义的事件（子集）。① 第 0 天日期固定效应；② ① + 控制变量（ABS_CAR、SURP_W、
            LN_TURN_BASE、VOL_BASE、LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN）；③ ② + 申万一级行业固定效应（主设定）；④ ③ + LN_AFD +
            ENT_POOL；⑤ 公司 + 日期固定效应 + ② 的控制变量。交互：③ + SMALL（ABS_CAR 低于同类型事件中位数）+ 指标 × SMALL。
            稳健性（③ 的核心系数）、补充样本（①–③）见 pipeline.py；“至少 5 家”对 QD_S 用 QD_S_B5。另在 QD_S 有定义的同一批样本上把
            四个指标的设定③各跑一遍（qd_same_sample.csv）。

乙  下月成交量（公司 × 月面板）
  解释变量  直接读月度研究 company_month_stock.parquet 的 variant == 'S'、JS_S 有定义的 2962 个公司月（不重算）。QD_S 由本研究用上游
            stock_selected.parquet（variant == 'S' 的入选研报）计算；先用同一张表重算 JS_S 等与上游逐格比对，全部相同才继续。
  被解释变量 LN_TURN_NEXT = ln(下一个自然月有效日 成交额 ÷ 总市值 的均值)；下月有效日 < 10 的剔除。另算 AB_NEXT = ln(下月日均成交额 ÷
            此前 12 个月（t − 11 至 t）日均成交额，此前有效日 ≥ 60)、D_TURN = LN_TURN_NEXT − LN_TURN_CUR。
  控制变量  LN_TURN_CUR、RET_SD_CUR、RET_CUR、ABS_RET_CUR、LN_MKCAP（月度研究的月末总市值）、LN_NB、LN_UNITS、AGE_MEAN；④ 加 LN_AFD
            （月度主口径 AFD_MAIN）、ENT_POOL。
  回归      ① 月份固定效应 + LN_TURN_CUR；② ① + 其余控制变量；③ ② + 行业固定效应（主设定）；④ ③ + LN_AFD + ENT_POOL；⑤ 公司 + 月份
            固定效应 + ② 的控制变量（有滞后被解释变量，T = 12，有动态面板偏误）；逐月截面（③ 去掉月份固定效应）的 Fama-MacBeth 均值和 t。
            四个指标都跑；QD_S 用 QD_S 有定义的公司月（子集）。

在仓库根目录运行：
    python run.py study category_divergence_volume                 默认样本 hs300_full、抽取版本 v3
    python -m src.studies.category_divergence_volume.selfcheck     独立手算核对（结果写进 manifest.json 的 selfcheck；主流程重跑后要重新运行）

输出在 output/studies/category_divergence_volume/<样本>_<版本>/，每个文件和每一列的中文说明见同目录的 说明.txt（运行时生成）。
"""
STUDY = 'category_divergence_volume'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '逻辑分歧与成交量：甲、定期报告公告期的异常成交额（事件层面）；乙、下个月的换手率（公司 × 月面板）'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_monthly 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_divergence_volume import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
