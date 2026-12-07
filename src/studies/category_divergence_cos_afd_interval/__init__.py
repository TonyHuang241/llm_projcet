"""专题研究 category_divergence_cos_afd_interval：余弦分歧度与分析师预测离散度，公司 × 定期报告区间（不重叠）面板。

把 category_divergence_cos_afd / cos_afd_fy2025 的“公司 × 月、105 天滚动窗口、ln(1 + AFD)”改成：按每家公司自己的定期报告披露日切成
不重叠的区间，区间内每家券商取最新一份；预测离散度用原值并缩尾；目标年度固定（主口径 2024 财年，稳健性 2025 财年）。

区间（披露日 = data/market_data/financial_data.parquet 的 date，报告期 20231231、20240331、20240630、20240930；披露当天发布的研报和预测算在新区间里）
  P0   [2024-01-01, 2023 年报披露日)            不进主样本，只在表甲稳健性 12 里作为解释变量所在的区间
  P1   [2023 年报披露日, 2024 中报披露日)
  P2   [2024 中报披露日, 2024 三季报披露日)
  P3   [2024 三季报披露日, 2024-12-31]
  四区间口径（稳健性 10）把 P1 在一季报披露日再切一刀：P1a [年报披露日, 一季报披露日)、P1b [一季报披露日, 中报披露日)；
  一季报披露日不晚于年报披露日（实际全是同日）的公司没有 P1a，其 P1b = P1。区间“最后一天” = 下一个披露日的前一天（P3 为 2024-12-31）。

余弦分歧度 CD_{f,p}
  入选研报：category_divergence_monthly 的 reports.parquet（v3 抽取、hs300_full 样本，17748 篇、326 家公司）中，研报日期落在区间 p 内的，每家券商
  （reports 表的 broker 列）取最新一份；同一券商同一天有多篇时依次按 CREAT_TM、SEQ（缺失排在最前）、report_id 取排在最后的一份（= 月度研究
  select_latest 的 SEL_SORT 规则，只把“月末前 105 天”换成“区间内”）。图为空（m = 0）的最新一份照样入选，不回头找更早的非空研报。
  CD = 1 − 图非空入选研报五类计数向量 (m_REV, m_COST, m_EXP, m_EARN, m_VAL) 两两余弦相似度的均值（cos_abvol.compute.cos_snapshot）。
  CD_B5：图非空入选研报 ≥ 5 份才有定义（主口径）；CD_B3：≥ 3 份（稳健性 1）。

预测离散度 AFD_{f,p}（主口径 AFD24_W）
  预测表 data/EST_COMP_TN 的 2024-01 至 2024-12 月份文件（afd.load_est；IS_VLD == 1、样本公司；目标年度 ty = RPT_YR_T + k），发布日 RPT_DT 在区间 p 内、
  ty = 2024 的 EPS 预测，每家券商（ORG_CL）取最新一条（按 LONG_KEYS 排序后的最后一条）；至少 2 家、|均值| ≥ 0.10 元；
  AFD = 100 × 样本标准差（ddof = 1）÷ |均值|，不取对数。进回归前缩尾：在主口径 P1–P3 合并、AFD 有定义的全部公司区间（326 家公司，不限 CD 有定义）
  上取 1%、99% 分位，同一组分位用于所有区间（含 P0、P1a、P1b）。各缩尾版本（AFD25_W、AFD24B3_W、AFDP24_W、SB24_W）各用自己的分位、同一规则。
  稳健性：AFD25_W（目标年度 2025 财年）；LN_AFD24 = ln(1 + AFD24)（不缩尾）；AFD24（原值不缩尾）；AFD24B3_W（至少 3 家券商）；
  AFDP24_W = 100 × 样本标准差 ÷ 区间最后一天及之前最近一个交易日的未复权收盘价（日行情 close 是后复权价，未复权价 = close ÷ adj_factor；
  至少 2 家，不做 0.10 元的均值门槛）；SB24_W（同一批研报：区间入选研报（每家券商一份，不论图是否为空）本篇对 2024 财年的 EPS 预测，即
  reports.parquet 的 F 列；没有的券商不参与；至少 2 家、|均值| ≥ 0.10 元）。

控制变量（照搬 cos_abvol / abvol / monthly 的定义，“月末 t”换成“区间最后一天”）
  LN_MKCAP = ln(区间最后一天及之前最近一个 traded 日的总市值)（src.accuracy.controls.load_daily，同月度研究的 month_end_mkcap）；
  LN_NB = ln(图非空入选研报数)；LN_UNITS = ln(图非空入选研报的平均因素单位数 m)；AGE_MEAN = 入选研报（含图为空的）发布日距区间最后一天的平均天数；
  LN_LEN = ln(区间天数)（只在稳健性 9 里加）；行业 sw = 申万一级（forecast_accuracy.sample.load_industry）。

回归（category_divergence_volume.compute.reg → src.ols.fit：核心解释变量在回归样本内标准化、按公司聚类 CR1、p 用 t(G − 1)、先反复剔除单例；
cos_abvol 的 reg_row 把固定效应列名硬编码在 spec_desc 里，区间编号列用不了，所以调用它底层的 reg）
  表甲（下一区间）：AFD24_W_{f,p+1} ~ CD_B5_{f,p}，p ∈ {P1, P2}（P1→P2、P2→P3），控制变量取区间 p 的值，区间 FE 用 p 的编号。
  表乙（同一区间）：AFD24_W_{f,p} ~ CD_B5_{f,p}，p ∈ {P1, P2, P3}。
  设定 ① 区间 FE、无控制变量；② ① + LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN；③ ② + 申万一级行业 FE；④ 公司 + 区间 FE + 基础控制变量。
  稳健性（每列在设定③、④下各跑一次）：1 CD_B3；2 2025 财年；3 ln(1 + AFD)；4 原值不缩尾；5 除以股价；6 至少 3 家券商；7 同一批研报；8 不加控制变量；
  9 加 LN_LEN；10 四区间口径（表甲为 P1a→P1b、P1b→P2、P2→P3）；11（仅表甲）控制当期 AFD24_W_{f,p}；12（仅表甲）加入 P0→P1。

描述统计：样本步骤（sample_steps.csv）、变量分布（desc_vars.csv，全部公司区间 / CD_B5 有定义，P1–P3 合并和各区间）、相关系数（desc_corr.csv）。
独立自检 selfcheck.py（不 import 本研究和其他研究的计算代码，从 reports.parquet、财务表、原始预测文件、日行情直接重算，并用 numpy 最小二乘 + 虚拟变量
重估表甲、表乙的全部主设定）。

只读上游：category_divergence_monthly 的 reports.parquet、财务表、预测表、日行情、行业表。不改其他研究的代码和输出。

在仓库根目录运行：
    python run.py study category_divergence_cos_afd_interval                 默认样本 hs300_full、抽取版本 v3（最后自动运行自检）
    python -m src.studies.category_divergence_cos_afd_interval.selfcheck     只重跑独立自检

输出在 output/studies/category_divergence_cos_afd_interval/<样本>_<版本>/，文件和每一列的说明见同目录的 说明.txt（运行时生成）。
"""
STUDY = 'category_divergence_cos_afd_interval'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '余弦分歧度与预测离散度：公司 × 定期报告区间（不重叠）、离散度原值缩尾、目标年度固定 2024（稳健性 2025）'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_monthly 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_divergence_cos_afd_interval import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
