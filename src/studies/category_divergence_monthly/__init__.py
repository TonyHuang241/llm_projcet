"""专题研究 category_divergence_monthly：月度的五大类连接分布分歧度与分析师盈利预测离散度 AFD。

同一家公司在一个月里，各家券商研报的逻辑图（影响因素 → 五大类财务词）的连接分布有多不一样（逻辑分歧），与同一个月的分析师 EPS
预测离散度（数值分歧，Goulding, Harvey & Kurtović 2026 的 AFD，沿用 Diether, Malloy & Scherbina 2002）有什么关系。只读上游成品
（graph v3 的库、category_divergence 的输出（只用来核对）、data/EST_COMP_TN、日行情、行业表），不调用大模型，不改其他步骤和其他
研究的代码和输出；每次运行覆盖自己的输出文件（人工撰写的文档除外）。

两种口径
  存量口径（主）  公司 f、月末 t（2024-01 至 2024-12 的 12 个月末）的“快照”：研报日期在 (月末 − 105 天, 月末] 内的样本研报中，每家
                券商（reports 表的 broker）只取最新的一份；同一券商同一天有多篇时依次按预测表的 CREAT_TM、SEQ（对应不到预测表的研报这两项
                为空，排在最前）、report_id 取排在最后的一份。快照表列出窗口内至少有一份样本研报的公司月。
  流量口径（对照）公司 f、自然月 t（按研报日期）：当月发布的全部样本研报。

每篇的分布
  m_ic 直接用 category_divergence.compute.report_counts（同季度版：layer = 0 的边，该篇连到大类 c 的不同因素个数；运行时按 edges 独立
  重算并核对），w_ic = m_ic / Σ_c m_ic；图为空（m_i = 0）的研报没有分布。JS 散度以 2 为底（category_divergence.compute.js，运行时做单元检查）。

存量口径的指标（compute.stock_indicators，每个 变体 × 公司 × 月末 一行）
  JS_S          入选研报中图非空的那些，券商两两之间的 JS 均值（每家只有一篇，JS_X、JS_ALL、JS_POOL 在这里是同一个数）；至少 3 家券商的
                入选研报图非空才有定义。JS_S_B2、JS_S_B5：同值，只在至少 2 / 5 家时有定义（稳健性 R4）。
  EJS_S、ZJS_S  置换（category_divergence 的 null_js_x，B = 500）：JS_S_NULL = 置换均值，EJS_S = JS_S − JS_S_NULL，ZJS_S = EJS_S ÷ 置换
                标准差；种子 default_rng([20241231, 4, 6 位代码, 年, 月])（版本编号 4，流量口径为 3，季度版 half = 1、quarter = 2）。
  SD_MEAN_S     全部入选研报（图为空的五类都记 0）五个 0/1 变量的样本标准差（ddof = 1）的均值，至少 2 篇，四舍五入到 12 位。
  其他          n_sel（入选券商数）、n_sel_nonempty（其中图非空的，即 JS_S 所用的券商数）、n_sel_empty、units_mean（图非空入选研报的平均
                因素单位数）、SHARE_*（图非空入选研报的 m_ic 相加后的五类比例）、ENT_POOL（SHARE 的熵，以 2 为底）、AGE_MEAN / AGE_MAX
                （入选研报距月末天数的均值 / 最大值）、n_new（入选研报中日期在月 t 内的篇数）、has_new = 1{n_new > 0}（等价于该公司月 t
                内有新样本研报）。
  变体          S（主口径）；S_R1（每家券商取最新的一份图非空研报）；S_R2（窗口 180 天）；S_R3（窗口不设上限，即 2024-01-01 起）。
                置换只对 S 做。
  AFD_SAME_S    入选研报（不论图是否为空）本篇的 EPS 预测：按 (RPT_ID 转大写, 6 位代码) 对应到预测表的有效行，目标年度 Y = 2024
                （k = 2024 − RPT_YR_T，1–3 月基准年为 2022 的研报取 EPS_T2），没有这一预测的券商不参与（不回头找该券商更早的研报）；
                至少 2 家，|均值| ≥ 0.10 元，= 100 × 样本标准差 ÷ |均值|。AFD_SAME_S_NE（稳健性 R8）只用图非空的入选研报。每个变体
                各自的入选研报各算一套。

流量口径的指标（compute.indicators，每个有研报的公司月一行）
  JS_X（不同券商的研报对的 JS 均值）、JS_ALL（全部研报对）、JS_POOL（每家券商先把当月各篇的 m_ic 相加，券商两两之间），至少 3 家
  券商有非空研报；JS_X_B2、JS_X_B5 同值、门槛 2 / 5 家；EJS_X、ZJS_X 同上，种子版本编号 3；SD_MEAN：当月全部研报（图为空记 0），
  至少 2 篇（framework_divergence 的公式，另写成月度）；ENT_POOL、SHARE_*、n_reports、n_nonempty、n_brokers、units_mean 等。

AFD（afd.py，每个 公司 × 月 一行，326 家公司 × 12 个月，不论有没有样本研报）
  读法        data/EST_COMP_TN 的规范月份文件（各月末往前 180 天覆盖到的月份，现为 2023-08 至 2024-12，缺文件报错，核对 RPT_DT 都在该月内），只用 IS_VLD == 1、样本公司的行；
              第 k 年预测的目标年度 = RPT_YR_T + k；去掉预测值缺失的；按（公司、目标年度、ORG_CL、RPT_DT、CREAT_TM、SEQ）排序后同一
              券商取最后一条（同 src/accuracy/forecasts.py）。覆盖预测表的全部券商，券商 = ORG_CL。
  主口径 AFD  EPS；目标年度 Y = 月 t 所在日历年（2024）；发布日在 (月末 − 105 天, 月末] 内（包括当月）；每家券商取最新一条；至少 2 家；
              AFD = 100 × 样本标准差（ddof = 1）÷ |均值|；|均值| < 0.10 元的公司月剔除（CUT_* = 1）。
  稳健性      V1 目标年度 = 尚未公布的当前财年 Y1（该公司月 t 内发布的有效预测行的 RPT_YR_T + 1 的众数，并列取较大年份；月内没有
              预测时取截至月末最近一行的）；V2 沿用期 180 天；V3 只用当月发布的预测；V4 同批研报（流量口径：当月图非空的样本研报
              本篇的 EPS，按 broker 每家取月内最新一篇，同一天按 CREAT_TM、SEQ）；V5 净利润 PROFIT（剔除与主口径相同的公司月：
              主口径的 EPS 均值缺失或 |均值| < 0.10 时剔除）；V6 不做 0.10 元剔除（只排除均值为 0）；V7 至少 3 家；V8 目标年度 Y + 1。
  股本口径    主口径所用的“每家券商最新一条”里，同一行同一 k 的 PROFIT ÷ EPS 推出股本，同一公司月内最大 / 最小（SHR_RATIO）。

分析（analysis.py；pipeline.py 组织）。AFD 统一用三种形式：秩、ln(1 + AFD)、在分析样本内 1%/99% 缩尾。分析样本 = 分歧度指标有定义
且该口径数值分歧有定义的公司月，求秩、缩尾都在这个样本内做。
  存量口径（主）：分歧度 JS_S、EJS_S、SD_MEAN_S（样本限定在 JS_S 有定义的快照），数值分歧 AFD 和 AFD_SAME_S。
    B1/B3 混合相关；对月份、对公司 + 月份去均值后的相关（秩 / 变换在分析样本内算好后去均值；公司 + 月份时先反复剔除单例）；t 值：
          把数值分歧标准化后对分歧度做一元回归（去均值版本在回归里加对应的固定效应虚拟变量），按公司聚类（src.ols.fit，CR1）。
    B2    逐月横截面 Spearman（月内求秩）、Pearson（ln、缩尾），时序均值、最小、最大、为正的月数，只用 N ≥ 30 的月份时的均值和
          t = 均值 ÷ (标准差 / √月数)。
    B4    每月按分歧度三等分（月内求秩后 qcut），当月分析样本少于 15 个的月份不参与；G3 − G1 的 t：G1 ∪ G3 上对“是否 G3”回归，按公司聚类。
    C     被解释变量 ln(1 + 数值分歧)、缩尾后的数值分歧；解释变量一次一个、在估计样本内标准化；① 月份固定效应；② ① + 控制变量
          ln(JS_S 所用的券商数)、ln(平均因素单位数)、ln(月末总市值)、ln(数值分歧所用的券商数)、AGE_MEAN；③ ② + 行业（申万一级，
          forecast_accuracy 的 load_industry；601059 缺失）；④ 公司 + 月份固定效应 + 控制变量；⑤ ③ + ENT_POOL。按公司聚类。
    D     稳健性：与 JS_S 的混合 Spearman、月份去均值后的 Spearman、设定 ③（ln）的系数、N；分歧度一侧 R1–R7、EJS_S、SD_MEAN_S，
          数值分歧一侧 V1、V2、V5–V8、R8。
  流量口径（对照）：分歧度 JS_X、JS_ALL、JS_POOL、EJS_X、SD_MEAN，数值分歧 AFD 主口径和 V1–V8；同样的函数，控制变量不含 AGE_MEAN。
  月末总市值：controls.load_daily 的日行情，月末当天或之前最后一个未停牌交易日的 mkcap。
  研报对层面（pairs.py）：流量口径为同一公司同一自然月、存量口径为同一公司月快照内，来自不同券商、图都非空、都有本篇 2024 年 EPS
  预测的研报对；JS_ij、G_ij = 100 × |F_i − F_j| ÷ ((|F_i| + |F_j|)/2)；混合相关；G 的百分位或 ln(1 + G) 对 JS_ij（标准化）的组（公司月）
  固定效应回归，再加 |发布日相差天数| 和 ln(m_i) + ln(m_j)，按公司聚类。存量口径的同一对研报会在相邻月份重复出现，另报去重后的对数。

核对：JS 单元检查；各月研报数之和 = 样本研报数；月度计数按季度加总后与 category_divergence 季度版的 company_period.parquet 逐行相同
（研报数、非空研报数、因素单位数、各类单位数）；独立手算 python -m src.studies.category_divergence_monthly.selfcheck；文档表格与 csv 的
逐格核对 python -m src.studies.category_divergence_monthly.doc_tables --check。后两项把结果写进 manifest.json 的 selfcheck、doc_check
（主流程重跑会覆盖 manifest，要重新运行这两项）。

在仓库根目录运行：
    python run.py study category_divergence_monthly                         默认样本 hs300_full、抽取版本 v3（约 3.5 分钟）
    python -m src.studies.category_divergence_monthly.selfcheck             独立手算 11 个公司月并与输出比较
    python -m src.studies.category_divergence_monthly.doc_tables [--check]  生成文档用的表格（--check：与文档逐格核对）

输出在 output/studies/category_divergence_monthly/<样本>_<版本>/：
    company_month_stock.parquet   存量口径快照（列 variant 区分 S、S_R1、S_R2、S_R3），并上 AFD 各口径、市值、行业
    company_month_flow.parquet    流量口径公司月指标
    afd.parquet                   公司 × 月的 AFD 各口径：AFD_*、N_*、MEAN_*、SDF_*、CUT_*、Y_*（* = MAIN、V1–V8），股本口径列 SHR_*，
                                  mkcap、mkcap_date、sw
    stock_selected.parquet        存量口径各变体的入选研报（每个 变体 × 公司月 × 券商 一行，age = 距月末天数，F = 本篇 2024 年 EPS 预测）
    reports.parquet               每篇样本研报：m_*、D_*、month，以及对应到的预测行（ORG_CL、RPT_YR_T、CREAT_TM、SEQ、F、n_match）
    panel_stock.parquet、panel_flow.parquet   分析面板（JS_S / JS_X 有定义的公司月）
    s_*.csv、f_*.csv              存量 / 流量口径：corr（混合和去均值的相关）、monthly（逐月）、monthly_sum、groups、reg、robust
    pairs_flow.parquet、pairs_stock.parquet、pairs_results.csv、pairs_summary.csv   研报对层面
    report_match.csv、orgcl_broker.csv、broker_orgcl.csv   研报与预测表的对应、ORG_CL 与券商名的对应
    tables/                       写文档用的汇总表（doc_tables.py 读）
    manifest.json                 样本、参数、核对结果、预测文件、各项诊断、生成时间
    月度连接分布分歧度与预测离散度.md     人工撰写的文档（运行时不写、不改；表由 doc_tables.py 生成）
"""
STUDY = 'category_divergence_monthly'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '月度：五大类连接分布分歧度（存量口径为主、流量口径对照）与当月分析师 EPS 预测离散度 AFD 的相关和回归'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}（要有财务词大类，目前只有 v3）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_divergence_monthly import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
