"""专题研究 category_earnshare_event：财报披露前各券商最新一份研报中盈利与业绩类影响因素占比的公司层面均值，与财报披露前后的分析师预测和
股票指标，公司 × 财报披露事件面板。

在 category_divergence_cos_event（余弦分歧度 CD 的事件研究）的基础上只换解释变量。事件定义（披露日 d、截止日 c = d − 9、上次披露日 d_prev、
事件类型）、被解释变量（AFD_W、CAR_CAPM、CAR_FF3、LN_VOL_E、LN_IVOL_E、AB_E 及稳健性用的 LN_AFD、AFD_B3_W、CAR_*_02、LN_*VOL_E04、AB_E02、
AFD_PRE_W、LN_VOL_PRE、LN_IVOL_PRE）、LN_MKCAP、申万一级行业 sw、口径甲的控制变量（LN_NB、LN_UNITS、AGE_MEAN 及 _PREV、_105 版本）和 CD_B5
全部直接取自 category_divergence_cos_event 的 panel.parquet，不重算。

解释变量
  研报：category_divergence_monthly 的 reports.parquet（v3、hs300_full，17748 篇）。每篇图非空（m ≥ 1）的研报的盈利与业绩类占比
  s_i = m_EARN,i ÷ m_i。入选研报每家券商（broker）只留最新一份（同日并列按 CREAT_TM、SEQ（缺失排最前）、report_id 取最后一份，
  = category_divergence_monthly.compute.SEL_SORT，与事件研究相同）；先按券商取最新一份，再只留图非空的（与 CD 相同：某券商最新一份图为空时
  该券商不进入占比均值，不回头找它更早的研报）。SHARE_EARN = 这些图非空入选研报 s_i 的简单平均。
  另算 SHARE_REV、SHARE_COST、SHARE_EXP、SHARE_VAL（收入、成本与毛利、费用、公司估值四类，同样算法；五类之和为 1）；
  POOL_EARN = 图非空入选研报 m_EARN 之和 ÷ m 之和（汇总占比）；PRES_EARN = 入选研报（含图为空的）中 m_EARN ≥ 1 的比例（存在比例）。

  口径甲（与 CD 的事件研究相同）：公司 f 发布日 ≤ c 的全部样本研报中每家券商最新一份（列名前缀 A_）。K = 图非空入选研报篇数。
    主门槛 K ≥ 5（A_*_K5，事件集合应与上游 CD_B5 有定义的完全相同）；稳健性 K ≥ 3（A_SHARE_EARN_K3）。
    _PREV：只用发布日在 [d_prev − 1, c] 内的研报（当年第一个事件不设下限，= 上游 CD_PREV 的选报范围），K ≥ 5；
    _105：只用发布日在 (c − 105, c] 内的研报（= 上游 CD_105），K ≥ 5。
    控制变量直接用上游面板：LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN（_PREV、_105 用上游对应版本）。
  口径乙（与 category_earnvar_event 相同的 20 日窗口）：发布日在 [d − 28, d − 9] 内的研报中每家券商最新一份（列名前缀 B_）。
    门槛按图非空篇数 N：N ≥ 2（B_*_N2）与 N ≥ 3（B_*_N3）并列。
    控制变量按这批研报重算：LN_MKCAP（上游）；B_LN_NB = ln(N)；B_LN_UNITS = ln(图非空入选研报 m 的均值)；
    B_AGE_MEAN = 入选研报（含图为空的）发布日距 c 的平均天数（与事件研究的 AGE_MEAN 定义一致：事件研究的 AGE_MEAN 也包含图为空的入选研报）。
    _W30：窗口换成 [d − 38, d − 9]，控制变量按这批重算。

回归（category_divergence_volume.compute.reg：解释变量在回归样本内标准化、按公司聚类 CR1、p 用 t(G − 1)、先反复剔除固定效应单例）
  Y = β SHARE + γ X + 财报期 FE (+ 行业 FE) (+ 公司 FE)。① 财报期 FE；② ① + LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN；③ ② + 申万一级行业 FE；
  ④ 公司 + 财报期 FE + 控制变量。六个被解释变量各用自己有定义的样本。口径甲 K ≥ 5、口径乙 N ≥ 2 / N ≥ 3 各跑 6 × 4 个。
  稳健性（③、④ 上各一次，只改一处）：
    口径甲：K ≥ 3；_PREV；_105；去掉年报类事件；POOL_EARN；PRES_EARN；加控制 CD_B5；
            AFD_W 专用 加控制 AFD_PRE_W、y 换 LN_AFD、y 换 AFD_B3_W；
            市场变量专用 换窗口（CAR_*_02、LN_*VOL_E04、AB_E02），LN_VOL_E、LN_IVOL_E 加控制事件前水平。
    口径乙（N ≥ 2、N ≥ 3 都做）：去掉年报类事件；POOL_EARN；AFD_W 加控制 AFD_PRE_W；窗口 [d − 38, d − 9]。
  补充对照（口径甲 K ≥ 5，①–④，六个被解释变量）：SHARE_REV、SHARE_COST、SHARE_EXP、SHARE_VAL 各自单独放入。

只读上游：category_divergence_cos_event 的 panel.parquet、category_divergence_monthly 的 reports.parquet。不改其他研究的代码和输出。

在仓库根目录运行：
    python run.py study category_earnshare_event                 默认样本 hs300_full、抽取版本 v3（最后自动运行自检）
    python -m src.studies.category_earnshare_event.selfcheck     只重跑独立自检

输出在 output/studies/category_earnshare_event/<样本>_<版本>/，文件和列的说明见同目录的 说明.txt（运行时生成）。
"""
STUDY = 'category_earnshare_event'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '盈利与业绩类因素占比的公司层面均值与财报披露前的预测离散度、财报期的超额回报、波动率和异常成交额：公司 × 财报披露事件'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_cos_event 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_earnshare_event import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
