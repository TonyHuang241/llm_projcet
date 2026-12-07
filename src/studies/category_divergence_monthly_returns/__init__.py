"""专题研究 category_divergence_monthly_returns：月末的逻辑分歧度与下个月的股票收益（五分组）。

每个月末按 category_divergence_monthly 算好的存量口径逻辑分歧指标把公司分成五组，看各组下一个自然月的收益、高减低组合的收益和
CAPM α。只读上游成品（category_divergence_monthly 的 company_month_stock.parquet、日行情），不重算分歧指标，不调用大模型，不改
其他步骤和其他研究的代码和输出；每次运行覆盖自己的输出文件（人工撰写的文档除外）。

指标（直接读 output/studies/category_divergence_monthly/<样本>_<版本>/company_month_stock.parquet，找不到就报错退出）
  存量口径      公司 f、月末 t（2024-01 至 2024-12 的 12 个月末）：研报日期在 (月末 − 105 天, 月末] 内的样本研报，每家券商只留最新的
                一份，用其中图非空的研报算指标（详见 category_divergence_monthly/__init__.py）。
  JS_S          逻辑分歧度：券商两两之间五大类连接分布的 JS 散度均值，至少 3 家券商的入选研报图非空才有定义。
  EJS_S         净逻辑分歧度：JS_S 减去随机置换基准。
  SD_MEAN_S     大类有无分歧度：五个“有没有连到该大类”的 0/1 变量在全部入选研报之间（图为空的五类都记 0）的样本标准差的均值。
  主口径用 variant == 'S'；稳健性用 S_R2（窗口 180 天）、S_R3（窗口不设上限，即 2024-01-01 起）的 JS_S、SD_MEAN_S（这两个变体没有
  EJS_S），以及 S 的 JS_S_B5（至少 5 家券商时才有定义，取值同 JS_S）。

排序与持有
  排序时点      2024 年 1–12 月的 12 个月末 t；持有期为下一个自然月 t + 1（2024-02 至 2025-01）。
  分组样本      主口径：variant == 'S' 且 JS_S 有定义的公司月（2962 个，各月 65–302 个）；三个指标都在这同一批公司上排序。
  分组          每个月末、每个指标：按（指标四舍五入到 12 位小数，6 位股票代码）从小到大排序，第 k 名（从 0 数起，共 N 家）归入第
                floor(5k/N) + 1 组（第 1 组最低、第 5 组最高），各组公司数相差不超过 1，每月都有五组。并列值可能被组界拆开（按代码
                先后），ties.csv 报告并列情况。组合成分在持有月内固定。

行情和收益（src/accuracy/controls.py 的 load_daily、daily_returns；与 framework_divergence 的 load_market 相同）
  日行情        data/market_data/daily_stock_data.parquet，只用沪深 A 股（代码 0、3、6 开头），从 2023-01-01 读起。每个上市交易日一行
                （停牌日也有一行）；未停牌 = 非停牌、收盘价 > 0、总市值非缺失且 > 0。close 是后复权收盘价（相邻两日之比即含分红送转
                的收益），直接用，不再乘 adj_factor。
  上市          某月日历（全部沪深 A 股出现过的日期）上最后一个交易日该股有一行。
  个股月收益    r = 持有月月末当天或之前最后一个未停牌交易日的 close ÷ 排序月末当天或之前最后一个未停牌交易日（取价日）的 close − 1。
                持有月整月停牌时为 0；持有月内退市（持有月最后一个交易日没有行）时用退市前最后一个未停牌收盘价（月内没有未停牌日
                时也是 0）。主口径样本里没有整月停牌和退市，排序月末、持有月末恰在停牌的各 4 个公司月（manifest 的 special_cases_main）。
  组合月收益    等权 EW = 组内简单平均；市值加权 VW = 以排序月末取价日的总市值为权重；高减低 H-L = 第 5 组 − 第 1 组。
  市场收益      R_m：排序月末上市且有取价日的全部沪深 A 股，以取价日总市值加权的个股月收益。当月新上市的没有上月末价格，不计入；
                排序月末之前已退市的（该月最后一个交易日没有行）也不计入，否则会带着很早的价格、收益记 0 混进来；689009（九号公司，
                存托凭证）的总市值全部缺失，按 load_daily 的定义没有未停牌日，也不计入。对照：同样方法只用样本公司（快照表里出现过的
                326 家）的 rm_sample。
  无风险利率    项目数据里没有无风险利率序列（data/market_data 只有日行情、财务、指数成分、除权、行业和分钟线），用一年期定期存款
                基准利率 1.5%：月度 R_f = 1.015^(1/12) − 1，日度 = 1.015^(1/242) − 1（每年 242 个交易日）。

统计（每个 口径 × 指标 × 加权方式 × 组）
  均值检验      12 个月收益的均值（%/月）、t = 均值 ÷ (样本标准差 ÷ √12)、p 用 t(11)；另存 Newey-West（滞后 1 阶，Bartlett 核，
                framework_divergence 的 nw_t，不做小样本修正）的 t。
  CAPM          R_p − R_f = α + β(R_m − R_f) + ε，12 个月 OLS：α（%/月）、普通 OLS 标准误的 t、p 用 t(10)、β；高减低为
                R_5 − R_1 = α + β(R_m − R_f) + ε。另存 Newey-West（滞后 1 阶）的 t。
  日度版本      主口径、同样的分组和持有月（排序月最后一个交易日之后到持有月最后一个交易日）：每个交易日组内当天有收益的股票（当天
                未停牌，收益相对上一个未停牌日的 close）等权平均，或以上一个未停牌交易日的总市值加权（停牌日没有总市值，复牌日用停牌
                前的）；H-L = G5 − G1；日均收益（%）和 Newey-West t（滞后 L = floor(4·(T/100)^(2/9))，framework_divergence 的规则，
                T = 238 时 L = 4）；日度 CAPM：R_m = 当天有收益的全部沪深 A 股以上一个未停牌交易日的总市值加权的日收益，R_f 为日度，
                α 的 t 用同一 L 的 Newey-West；p 用正态近似。
  稳健性        只看高减低：R2 窗口 180 天、R3 窗口不设上限（各自口径下 JS_S 有定义的公司，指标 JS_S、SD_MEAN_S）；noQ1 去掉 1–3 月
                的排序时点（9 个月，p 用 t(8)、t(7)）；B5 至少 5 家券商（JS_S_B5 有定义的公司，三个指标）。

核对：运行时检查每月五组公司数之和 = 样本数、相差不超过 1；全部沪深 A 股和主口径样本的持有月日收益连乘 − 1 = 月收益（差 ≤ 1e−10，
日收益个数 = 持有月内未停牌日数）；市场收益与样本公司市值加权收益的相关。独立手算：python -m
src.studies.category_divergence_monthly_returns.selfcheck；文档表格与 csv 的逐格核对：python -m
src.studies.category_divergence_monthly_returns.doc_tables --check。后两项把结果写进 manifest.json 的 selfcheck、doc_check（主流程
重跑会覆盖 manifest，要重新运行这两项）。

在仓库根目录运行：
    python run.py study category_divergence_monthly_returns                       默认样本 hs300_full、抽取版本 v3（约 15 秒）
    python -m src.studies.category_divergence_monthly_returns.selfcheck           独立手算核对
    python -m src.studies.category_divergence_monthly_returns.doc_tables [--check]  生成文档用的表格（--check：与文档逐格核对）

输出在 output/studies/category_divergence_monthly_returns/<样本>_<版本>/：
    stock_returns.parquet     每个排序月 × 该月末上市的沪深 A 股一行：取价日、收盘价、总市值、持有月月末取价日和收盘价、持有月内
                              未停牌日数、ret、各项标记（start_stale、end_stale、full_month_suspended、delisted_in_hold）、in_sample
    members.parquet           每个 口径 × 指标 × 排序月 × 公司 一行：指标原值、四舍五入后的值、名次、样本数、组号、ret、排序月末总市值
    portfolio_monthly.csv     逐月逐组的组合收益长表：口径、指标、排序月、持有月、加权方式、组（G1–G5、H-L）、ret（小数）、n_stocks、rm、rf
    summary.csv               汇总：月数、mean_pct、sd_pct、t、p、nw1_t、alpha_pct、alpha_t、alpha_p、alpha_nw1_t、beta、beta_t、beta_nw1_t、
                              r2、平均公司数、指标均值、平均总市值（亿元）
    robust.csv                各口径高减低（summary 的 H-L 行）
    groups.csv、group_counts.csv、ties.csv   各月各组的公司数和特征、分组核对、并列情况
    market_monthly.csv        市场月收益 rm、样本公司市值加权 rm_sample、全部 A 股等权 rm_ew、股票数、特殊情况计数、rf
    daily_portfolios.parquet、market_daily.csv、daily_summary.csv   日度组合收益、市场日收益、日度汇总
    tables/                   写文档用的汇总表（doc_tables.py 读）
    manifest.json             样本、参数、核对结果、生成时间
    月度逻辑分歧度与下月收益.md   人工撰写的文档（运行时不写、不改；表由 doc_tables.py 生成）
"""
STUDY = 'category_divergence_monthly_returns'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'
DOC = '月度逻辑分歧度与下月收益.md'


def add_args(ap):
    ap.description = '月末按逻辑分歧度（存量口径的三个指标）把公司分五组，看下个月的组合收益、高减低和 CAPM α'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_monthly 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_divergence_monthly_returns import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
