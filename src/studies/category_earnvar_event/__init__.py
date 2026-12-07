"""专题研究 category_earnvar_event：盈利与业绩类影响因素个数的跨券商方差与财报披露前后的分析师预测和股票指标，公司 × 财报披露事件面板。

在 category_divergence_cos_event（余弦分歧度 CD 的事件研究）的基础上只换解释变量。事件定义（披露日 d、截止日 c = d − 9、事件类型）、
被解释变量（AFD_W、CAR_CAPM、CAR_FF3、LN_VOL_E、LN_IVOL_E、AB_E 及稳健性用的 AFD_PRE_W、LN_VOL_PRE、LN_IVOL_PRE）、LN_MKCAP、申万一级行业 sw
全部直接取自 category_divergence_cos_event 的 panel.parquet，不重算。

解释变量
  入选研报：category_divergence_monthly 的 reports.parquet（v3、hs300_full，17748 篇）中公司 f 发布日在窗口 [lo, hi] 内（含两端）的研报，
  每家券商（broker）只留最新一份（同日并列按 CREAT_TM、SEQ（缺失排最前）、report_id 取最后一份，= category_divergence_monthly.compute.SEL_SORT，
  与事件研究相同）；入选研报不论图是否为空都保留，图为空的五类个数都是 0。
  主窗口 [d − 28, d − 9]（截至 c 的 20 个日历日，在 AFD 预测窗口 [d − 8, d − 2] 之前）。
  VAR_EARN = 入选研报 m_EARN 的样本方差（ddof = 1，至少 2 篇才有定义）；VAR_EARN_B2：入选研报 ≥ 2 篇；VAR_EARN_B3：≥ 3 篇（两个门槛并列为主结果）。
  SD_EARN_B* = sqrt(VAR_EARN_B*)；LNVAR_EARN_B* = ln(1 + VAR_EARN_B*)；MEAN_EARN = 入选研报 m_EARN 的均值。
  对照：VAR_REV、VAR_COST、VAR_EXP、VAR_VAL、VAR_M 同样算法，分别用 m_REV、m_COST、m_EXP、m_VAL 和五类之和 m。

控制变量（与解释变量同一批入选研报）
  LN_MKCAP（上游面板，c 日总市值的对数）；LN_NB = ln(入选研报篇数)；LN_UNITS = ln(1 + 入选研报 m 的均值)；
  AGE_MEAN = 入选研报发布日距窗口上界的平均天数（主窗口和 30 天窗口的上界就是 c；21 天窗口的上界是 d − 2）。

批次（列名后缀）
  无后缀：主窗口；_NE：主窗口入选研报中只留图非空（m ≥ 1）的（先按券商取最新一份再筛图非空；门槛按图非空篇数；控制变量按这批重算）；
  _W21：窗口 [d − 21, d − 2]（紧挨披露期的 20 个日历日，与 AFD 预测窗口重叠）；_W30：窗口 [d − 38, d − 9]（30 个日历日）。

回归（category_divergence_volume.compute.reg：解释变量在回归样本内标准化、按公司聚类 CR1、p 用 t(G − 1)、先反复剔除固定效应单例）
  Y = β VAR + γ X + 财报期 FE (+ 行业 FE) (+ 公司 FE)。① 财报期 FE；② ① + LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN；③ ② + 申万一级行业 FE；
  ④ 公司 + 财报期 FE + 控制变量。B2、B3 × 六个被解释变量 × ①–④。
  稳健性（③、④ 上各一次，只改一处，B2、B3 都做）：加控制 MEAN_EARN；SD_EARN；ln(1 + VAR_EARN)；只用图非空研报（_NE）；窗口 [d − 21, d − 2]（_W21）；
  窗口 [d − 38, d − 9]（_W30）；去掉年报类事件；AFD_W 加控制 AFD_PRE_W；LN_VOL_E、LN_IVOL_E 加控制各自的事件前水平。
  补充对照（②、③、④，主窗口，B2、B3）：VAR_REV、VAR_COST、VAR_EXP、VAR_VAL、VAR_M。

只读上游：category_divergence_cos_event 的 panel.parquet、category_divergence_monthly 的 reports.parquet。不改其他研究的代码和输出。

在仓库根目录运行：
    python run.py study category_earnvar_event                 默认样本 hs300_full、抽取版本 v3（最后自动运行自检）
    python -m src.studies.category_earnvar_event.selfcheck     只重跑独立自检

输出在 output/studies/category_earnvar_event/<样本>_<版本>/，文件和列的说明见同目录的 说明.txt（运行时生成）。
"""
STUDY = 'category_earnvar_event'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '盈利与业绩类因素个数的跨券商方差与财报披露前的预测离散度、财报期的超额回报、波动率和异常成交额：公司 × 财报披露事件'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_cos_event 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_earnvar_event import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
