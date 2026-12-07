"""专题研究 category_earnsem_monthly_h12：月 t 当月发布研报的盈利与业绩类影响因素语义分歧度 DIV（公司 × 月），预测月 t+1 的按预测期限
定义的预测离散度（AFD_H1、AFD_H2）、个股收益、风险调整后超额收益、波动率和异常成交额。

解释变量（326 家公司 × 12 个月全部从原始成品计算，不依赖 category_earnsem_monthly 的面板）
  入选研报      公司 f、月 t（2024-01 至 2024-12）发布日在月 t 当月内的样本研报（category_divergence_monthly 的 reports.parquet），每家券商
                取最新一份（category_divergence_monthly.compute.select_latest，窗口 = 当月天数；同日按 CREAT_TM、SEQ、report_id 取最后），
                其中有盈利与业绩类因素的为入选研报，篇数 K。
  研报向量      category_earnsem_event 的 load_factors、report_sets、report_vectors（bge-base-zh-v1.5 因素向量读事件版缓存；减去全样本
                (研报, 盈利类因素) 均值 mu 后单位化，研报内取均值再单位化）。
  SIM、DIV      SIM = 入选研报向量两两余弦相似度的均值（K ≥ 2）；DIV = −SIM。DIV_K2、DIV_K3（主）、DIV_K5 = K ≥ 2 / 3 / 5 时的 DIV。
                对照 DIV_SOFT_K3（软匹配相似度取负）、DIV_C100_K3（100 簇计数向量余弦取负）。上一口径的 ED_EMB_NEW = 1 − SIM，即 DIV = ED_EMB_NEW − 1。
  CD            同一批当月入选研报中图非空的（≥ 3 篇）五类因素个数向量两两余弦相似度均值被 1 减（cos_abvol 的 cos_snapshot）。
  控制变量      LN_MKCAP（月 t 月末当日或之前最近一个未停牌交易日总市值的对数，category_divergence_monthly.compute.month_end_mkcap）、
                LN_K = ln K、LN_NF = ln(入选研报盈利类因素个数的均值)、AGE = 入选研报发布日距月 t 月末的平均天数；sw = 申万一级行业。

被解释变量（月 t+1）
  AFD_Hk_NEXT   月 t+1 月末 e' 往前 105 天、目标年度 = Yk(f, e') 的 EPS 预测，每家券商最新一条，至少 2 家、|均值| ≥ 0.10 元，
                AFD = 100 × 样本标准差 ÷ |均值|（afd.py 的函数）；Y1(f, e) = 月末 e 时年报（financial_data 的 date）尚未披露的最早财年，Y2 = Y1 + 1。
                _W：326 × 12 上 1%、99% 分位缩尾。当月值 AFD_Hk_CUR_W；替代版本 _B3_W、LN_AFD_Hk_NEXT、_FLOW_W。
  RET_NEXT      月 t+1 个股原始月收益（%，monthly_returns 的 stock_month_returns）；EXRET_RF_NEXT、EXRET_MKT_NEXT（只差月份常数，恒等核对用）。
  AR_CAPM、AR_FF3、LN_VOL、LN_IVOL（cos_outcomes 的 return_vars）、AB（abvol 的 money_vars / add_ab）及 _CUR：对 326 × 12 用上游函数补算。

回归（category_divergence_volume.compute.reg：解释变量在回归样本内标准化，公司聚类 CR1，先反复剔除固定效应单例）
  ② 月份 FE + 控制变量；③ ② + 申万一级行业 FE；④ 公司 + 月份 FE + 控制变量。
  主 DIV_K3 × 8 个被解释变量 × ②③④；门槛 DIV_K2、DIV_K5；恒等核对 EXRET（DIV_K3、DIV_K2）；
  稳健性（DIV_K3，③④）：加控制当月值；去掉 2024-12；去掉 1–3 月；加控制 CD；AFD 换至少 3 家、ln(1+AFD)、流量版；对照 SOFT、C100。
  逐月截面：每月 ③ 去掉月份 FE（DIV 月内标准化），只用当月回归观测数 ≥ 30 的月份，报系数均值、t、所用月数、正 / 负的月数。

在仓库根目录运行：
    python run.py study category_earnsem_monthly_h12
输出在 output/studies/category_earnsem_monthly_h12/<样本>_<版本>/：panel.parquet（3912 行）、afd_h12.parquet、reg.csv、reg_terms.csv、fm.csv、
sample_steps.csv、desc_vars.csv、desc_corr.csv、selfcheck.csv、manifest.json、说明.txt。
"""
STUDY = 'category_earnsem_monthly_h12'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '当月研报的盈利类语义分歧度 DIV 与下月按预测期限定义的预测离散度、收益等：公司 × 月'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION,
                    help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_monthly、category_earnsem_event 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_earnsem_monthly_h12 import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
