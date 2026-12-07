"""专题研究 category_divergence_cos_event：余弦分歧度与财报披露前后的分析师预测和股票指标，公司 × 财报披露事件面板。

事件（披露日 d = data/market_data/financial_data.parquet 的 date，报告期 20231231、20240331、20240630、20240930，326 家公司各四条）
  同一公司两次披露相隔不超过 MERGE_DAYS = 8 个日历日的合并成一个事件，日期取较早的一个（实际只有年报和一季报：同日 110 家、相隔 1–8 天 26 家）。
  事件类型（财报期固定效应）：年报、年报和一季报合并、一季报、中报、三季报。
  披露期含 d − 1（样本研报在 d − 1 的发布量有尖峰，报告在披露日前一日晚间已挂网）。
  截止日 c = d − 9：解释变量和控制变量只用截至 c（含）的信息。预测窗口 W = [d − 8, d − 2]（披露期之前的 7 个日历日）。
  上一次披露日 d_prev：上一个事件的披露日，合并事件取其中较晚的日期；当年第一个事件没有。

余弦分歧度（解释变量）
  入选研报：category_divergence_monthly 的 reports.parquet（v3、hs300_full，17748 篇，2024-01-01 起）中公司 f 发布日 ≤ c 的研报，每家券商
  （broker）只留最新一份（同日并列按 CREAT_TM、SEQ（缺失排最前）、report_id 取最后一份，= category_divergence_monthly.compute.SEL_SORT）；
  再只留图非空（m ≥ 1）的，用五类因素个数向量算 CD = 1 − 两两余弦相似度的均值（category_divergence_cos_abvol.compute.cos_snapshot）。
  CD_B5：图非空入选研报 ≥ 5 篇（主口径）；CD_B3：≥ 3 篇。
  CD_PREV：只用发布日在 [d_prev − 1, c] 内的研报（披露期含 d_prev − 1，与本事件把 d − 1 算作披露期一致；当年第一个事件不设下限），≥ 5 篇。
  CD_105：只用发布日在 (c − 105, c] 内的研报，≥ 5 篇。
  两个回看口径的控制变量 LN_NB、LN_UNITS、AGE_MEAN 按各自那批入选研报重算（列名加 _PREV / _105）。

控制变量（截至 c）
  LN_MKCAP = ln(c 当日或之前最近一个交易日（未停牌、收盘价 > 0、总市值 > 0）的总市值)；LN_NB = ln(图非空入选研报篇数)；
  LN_UNITS = ln(图非空入选研报的平均因素个数 m)；AGE_MEAN = 入选研报（含图为空的）发布日距 c 的平均天数；
  行业 sw = 申万一级（forecast_accuracy.sample.load_industry）。

被解释变量一：披露前预测离散度
  预测表读法照 category_divergence_monthly/afd.py（load_est、valid_rows、to_long；IS_VLD == 1、样本公司、目标年度 ty = RPT_YR_T + k，券商 = ORG_CL，
  按 LONG_KEYS 排序后同一券商取最后一条）。AFD：发布日在 W 内、ty = 2024 的 EPS 预测，每家券商取最新一条；至少 2 家、|均值| ≥ 0.10 元时
  AFD = 100 × 样本标准差（ddof = 1）÷ |均值|。AFD_W：在 AFD 有定义的全部事件上按 1%、99% 分位缩尾（主被解释变量）。
  稳健性：AFD_B3_W（至少 3 家）、LN_AFD = ln(1 + AFD)（未缩尾原值取对数）、AFD（未缩尾）、AFD25_W（目标年度 2025）、AFD14_W（窗口 [d − 15, d − 2]）、
  AFDL_W（字面窗口 [d − 7, d − 1]）；各缩尾版本各用自己的分位。
  AFD_PRE_W：此前的预测离散度，发布日在 (c − 105, c] 内、ty = 2024，同样门槛和缩尾（稳健性里的控制变量）。

被解释变量二：财报期的市场变量
  日行情用 category_divergence_volume.compute.Market（close 为后复权价，日收益 = traded 日相对上一个 traded 日的收盘价；traded = 未停牌、
  收盘价 > 0、总市值 > 0；样本期内 traded 日的成交额和成交量都 > 0，所以 traded 日即有效交易日）。
  第 0 天 = 该股在 d 当日或之后的第一个 traded 日；第 0 天与 d 当日或之后第一个市场交易日相差超过 MAX_GAP = 5 个交易日的事件不算市场变量
  （同 volume 研究）。相对序号按该股 traded 日计。日度因子 MKT、SMB、HML 和日无风险利率 RF 用 category_divergence_cos_outcomes.factors。
  β：相对序号 [−250, −11] 内有日收益且因子不缺失的日子（至少 120 个），日超额收益 r − RF 对 MKT（CAPM）或 MKT、SMB、HML（FF3）做带截距 OLS。
  异常收益 AR = r − RF − β′ 因子（截距不减）。
  CAR_CAPM、CAR_FF3 = 100 × [−1, +1] 三天 AR 之和（三天都有日收益才有定义）；稳健性 _02 = [0, +2]。
  VOL_E = 100 × sqrt(三天日收益平方的均值)；IVOL_E = 100 × sqrt(三天 FF3 AR 平方的均值)；LN_VOL_E、LN_IVOL_E 取自然对数；稳健性 _04 = [0, +4]。
  VOL_PRE = 100 × 估计窗口日收益的样本标准差；IVOL_PRE = 100 × sqrt(FF3 估计回归 SSR ÷ (n − 4))；LN_VOL_PRE、LN_IVOL_PRE 作稳健性里的控制变量。
  AB_E = ln([−1, +1] 日均成交额 ÷ 基准期 [−60, −11] 有效日的日均成交额)，基准期至少 30 个有效日（volume 研究的 BASE、MIN_BASE）；稳健性 AB_E02 = [0, +2]。

回归（category_divergence_volume.compute.reg → src.ols.fit：CD 在回归样本内标准化、按公司聚类 CR1、p 用 t(G − 1)、先反复剔除固定效应单例）
  Y = β CD + γ X + 财报期 FE (+ 行业 FE) (+ 公司 FE)。设定 ① 财报期 FE；② ① + LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN；③ ② + 申万一级行业 FE；
  ④ 公司 + 财报期 FE + 控制变量。被解释变量：AFD_W、CAR_CAPM、CAR_FF3、LN_VOL_E、LN_IVOL_E、AB_E，各用自己有定义的样本。
  稳健性（每项在 ③、④ 上各跑一次，只改一处）：通用 CD_B3、CD_PREV、CD_105、去掉年报类事件（年报、年报和一季报合并）；
  AFD 专用 至少 3 家、ln(1 + AFD)、未缩尾、2025 财年、14 天窗口、字面窗口、加控制 AFD_PRE_W；
  市场变量专用 换窗口；LN_VOL_E、LN_IVOL_E 加控制各自的事件前水平。

只读上游：category_divergence_monthly 的 reports.parquet、财务表、预测表、日行情、行业表。不改其他研究的代码和输出。

在仓库根目录运行：
    python run.py study category_divergence_cos_event                 默认样本 hs300_full、抽取版本 v3（最后自动运行自检）
    python -m src.studies.category_divergence_cos_event.selfcheck     只重跑独立自检

输出在 output/studies/category_divergence_cos_event/<样本>_<版本>/，文件和每一列的说明见同目录的 说明.txt（运行时生成）。
"""
STUDY = 'category_divergence_cos_event'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '余弦分歧度与财报披露前的预测离散度、财报期的超额回报、波动率和异常成交额：公司 × 财报披露事件'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_monthly 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_divergence_cos_event import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
