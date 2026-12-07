"""专题研究 category_earnsem_event_w20：盈利与业绩类影响因素的语义分歧度（窗口 [d − 30, d − 10]）与财报披露前的预测离散度
（窗口 [d − 9, d − 2]）、财报期带方向的累计回报（signed CAR）、波动率和异常成交额（公司 × 财报披露事件）。探索性计算。

相对 category_earnsem_event 的改动（其余沿用）
  (1) 解释变量窗口 [d − 30, d − 10]（日历日，含两端）：公司发布日落在其中的样本研报，每家券商取最新一份
      （category_divergence_cos_event.pipeline.select_event，排序键 category_divergence_monthly.compute.SEL_SORT），
      再只留有盈利类因素的研报，KE = 篇数。ED_EMB = 1 − 入选研报 EMB 向量两两余弦相似度的均值；门槛 KE ≥ 2（ED_*_K2）、
      KE ≥ 3（ED_*_K3）。对照指标只留 SOFT、C100。因素向量直接读 category_earnsem_event 输出目录里的缓存（不复制、不重算）。
      并排参考：整图口径 CD（category_divergence_cos_abvol.compute.cos_snapshot，同一窗口内每家券商最新一份、图非空的研报），
      CD_B3（≥ 3 篇）、CD_B5（≥ 5 篇），控制变量 LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN 在同一窗口的入选研报上算。
  (2) 截止日 c = d − 10。AFD 预测窗口 W = [d − 9, d − 2]（FY2024 EPS、每家券商（ORG_CL）窗口内最新一条、≥ 2 家、|均值| ≥ 0.10，
      AFD = 100 × 样本标准差 ÷ |均值|，在有定义的全部事件上 1%/99% 缩尾得 AFD_W）。AFD_PRE：(c − 105, c] 内的预测，同样缩尾。
      控制变量：LN_MKCAP（c 当日或之前最近 traded 日的总市值）、LN_NB_E = ln KE、LN_UNITS_E = ln(入选研报盈利类因素个数的均值)、
      AGE_E = 入选研报距 c 的平均天数。
  (3) 财报期市场变量（category_divergence_cos_event.pipeline.event_market，第 0 天 = d 当日或之后第一个 traded 日）：
      CAR_RAW = 100 × [−1, +1] 三天日收益之和；CAR_MKT = 100 × Σ(r − RM)，RM 为因子表（category_divergence_cos_outcomes.factors）
      的市场收益（MKT = RM − RF）；CAR_CAPM、CAR_FF3 沿用原定义。_02 = [0, +2]。
      SIGN_UE：季节性随机游走的未预期盈利 UE = 本次披露季度的单季归母净利润 np_parent_company_owners_q − 上年同季度
      （合并事件取 2023Q4、2024Q1 两个同比变化之和），符号 ±1，缺数据或 0 记缺失。SCAR_x = SIGN_UE × CAR_x。
      备查：不乘方向的 CAR_x；ACAR_x = |CAR_x|；SIGN_REV = 同一券商在 [d − 1, d + 30] 内最新一条与 (c − 105, d − 2] 内最新一条
      FY2024 EPS 预测之差（后减前，上调为正）对两窗口都有预测的券商取均值的符号，SCAR_REV_x = SIGN_REV × CAR_x。
  (4) 回归（category_divergence_volume.compute.reg：解释变量在回归样本内标准化、公司聚类 CR1、剔除单例）只留设定
      ② 财报期 FE + 控制变量；③ ② + 申万一级行业 FE；④ 公司 + 财报期 FE + 控制变量。
      主回归被解释变量：AFD_W、SCAR_RAW、SCAR_CAPM、SCAR_FF3、LN_VOL_E、LN_IVOL_E、AB_E。
      稳健性（只对 ED_EMB，两档门槛，②③④）：去掉年报类事件；只留一季报；AFD 加控制 AFD_PRE_W；加控制 CD_B3；SCAR 换 [0, +2]；
      对照指标 SOFT、C100。

在仓库根目录运行：
    python run.py study category_earnsem_event_w20               （最后自动运行独立自检）
    python -m src.studies.category_earnsem_event_w20.selfcheck   只重跑自检
输出在 output/studies/category_earnsem_event_w20/<样本>_<版本>/，列说明见同目录 说明.txt。
"""
STUDY = 'category_earnsem_event_w20'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '盈利类因素语义分歧度（[d−30, d−10]）与披露前预测离散度、财报期 signed CAR 等：公司 × 财报披露事件'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_earnsem_event_w20 import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
