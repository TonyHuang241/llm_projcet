"""专题研究 category_earnsem_monthly：盈利与业绩类影响因素的语义分歧度（公司 × 月末），对下一个月预测离散度、CAPM / FF3 超额回报、
波动率、特质波动率、异常成交额的预测能力。是 category_earnsem_event（公司 × 财报披露事件）的月度版。

只读上游成品，不重算：
  入选研报      category_divergence_monthly 的 stock_selected.parquet 中 variant == 'S' 的行（每个月末 t、每家券商（broker）取研报日期
                在 (月末 − 105 天, 月末] 内最新的一份；同日多篇按 CREAT_TM、SEQ、report_id 取最后一份；age = 月末 − 研报日期（天））。
  面板          category_divergence_cos_outcomes 的 panel.parquet（2962 个公司月 = 图非空入选研报 ≥ 3 的公司月，月末 2024-01 至 2024-12）：
                全部下月变量、当月变量、LN_MKCAP、sw（申万一级行业）、CD_S（五大类数量向量的余弦分歧度）、n_sel_nonempty、
                LN_NB、LN_UNITS、AGE_MEAN。
  因素向量      category_earnsem_event 输出目录里的缓存 factor_texts.parquet、factor_vectors.npy（文本清单必须相同，否则报错退出，
                不重新计算、不复制缓存）。

每篇研报的向量（与 category_earnsem_event 完全相同，直接 import 它的 load_factors、report_sets、report_vectors、bigram_vectors）
  盈利与业绩类因素集合 F_i：研报 i 的 layer = 0 的边中 effect 属于“盈利与业绩”类种子词的不同 cause（个数 = m_EARN）。
  因素向量 v_x：BAAI/bge-base-zh-v1.5 的 [CLS] 向量，单位化。
  去中心：mu = 全样本（研报, 盈利类因素）各出现一次的 v_x 的均值；c_x = (v_x − mu) 再单位化。
  EMB（主）     研报向量 = F_i 中各因素 c_x 的均值，再单位化。
  RAW           研报向量 = F_i 中各因素 v_x 的均值，再单位化（不去中心）。
  C100          对全部不同的盈利类因素的 c_x 做 k-means（100 簇，n_init = 5，random_state = 0），研报向量 = 各簇上的因素个数（单位化）。
  BIG           因素短语字符二元组的 TF-IDF（二元组不跨因素；idf 在有盈利类因素的研报上算）。
  SOFT          两篇研报的相似度 = 0.5 × (A 中每个因素在 B 中最相似因素的余弦的均值 + 反过来的均值)，用 c_x。
  EMB_ALLCAT    因素集合换成研报的全部因素（不分大类），mu 相应换成全部（研报, 因素）的均值。

公司月的语义分歧度（公司 f、月末 t）
  口径 S（主）  公司 f 月末 t 的入选研报中只留有盈利类因素的（K_E 篇）；ED = 1 − 两两余弦相似度（SOFT 为两两软匹配相似度）的均值。
                门槛 K3：K_E ≥ 3（主）；K5：K_E ≥ 5（并列）。
  口径 NEW      口径 S 的入选研报中只留研报日期在月 t 当月内的（当月新发布、每家券商最新一份），同样只留有盈利类因素的，
                K_E_NEW ≥ 3 时有定义（只算 EMB）。专门处理 105 天窗口带来的时间错位。
  EMB_ALLCAT    入选研报中图非空的（K_A 篇，应等于上游 n_sel_nonempty），门槛 K_A ≥ 3（K3）、≥ 5（K5）。
  控制变量      LN_MKCAP（上游）、LN_NB_E = ln K_E、LN_UNITS_E = ln(这些研报盈利类因素个数的均值)、AGE_E = 这些研报 age 的均值；
                口径 NEW 用各自的 LN_NB_E_NEW、LN_UNITS_E_NEW、AGE_E_NEW；EMB_ALLCAT 用上游的 LN_NB、LN_UNITS、AGE_MEAN。
  有 ED（口径 S、K3）的公司月都在上游面板里（K_E ≥ 3 意味着图非空入选研报 ≥ 3），按 stock_code × month 做 1:1 合并并核对。

被解释变量（月 t+1）
  AFD_NEXT_W    上游 AFD_NEXT 在面板全部有定义的行上按 1%/99% 分位数缩尾（分位数固定，不随回归样本变）；目标年度为月 t+1 所在日历年，
                月末 2024-12 时为 2025。
  AR_CAPM_NEXT、AR_FF3_NEXT（下月 CAPM / FF3 累计超额回报，%）、LN_VOL_NEXT、LN_IVOL_NEXT、AB_NEXT（下月异常成交额）：上游原值。
  当月版本（稳健性“加控制被解释变量的当月值”用）：AFD_CUR_W = 上游 AFD_MAIN 按 AFD_NEXT_W 的同一组截断值（AFD_NEXT 的 1%、99% 分位数）
  缩尾；其余为 AR_CAPM_CUR、AR_FF3_CUR、LN_VOL_CUR、LN_IVOL_CUR、AB_CUR。

回归（category_divergence_volume.compute.reg：ED 在回归样本内标准化，公司聚类 CR1，先反复剔除固定效应单例）
  ① 月份 FE；② ① + 控制变量；③ ② + 申万一级行业 FE；④ 公司 + 月份 FE + 控制变量。
  主            ED_EMB（S、K3）× 六个被解释变量 × ①–④。
  并列          ED_EMB（S、K5）、ED_EMB（NEW、K3）× 六个被解释变量 × ①–④。
  稳健性        ED_EMB（S、K3），每个被解释变量 ③、④：加控制 CD_S；去掉月末 2024-12；去掉 1–3 月末；AFD 换成 LN_AFD_NEXT（只对 AFD）；
                加控制被解释变量的当月值（只做 ③）；对照指标 SOFT、C100、BIG、RAW、EMB_ALLCAT（各自 K3）。
  逐月截面      Fama-MacBeth：每个月末做 ③ 去掉月份 FE 的截面回归（ED 月内标准化），12 个系数的均值、t = 均值 ÷ (标准差 ÷ √月数)、
                系数为正的月数；另给剔除月内样本 < 30 的月份后的一版。
  分组组合      每个月末把口径 S、K3 有 ED_EMB 的公司按 ED_EMB 分三组、五组（category_divergence_monthly_returns.compute 的分组规则：
                按（ED 四舍五入到 12 位，6 位代码）升序，第 k 名归入 floor(G·k/N) + 1 组），下月原始收益的等权、市值加权组合，
                高减低的均值检验（t(n − 1)）和 CAPM α（市场收益、无风险利率 1.5%/年同那项研究）；另给去掉 1–3 月末的一版。
                三组时在本进程内临时把该模块的 N_GROUPS、GROUPS 设为 3 组后调用同样的函数，调用完恢复（不改其源码）。

描述统计：样本形成、ED 的分布与相关系数、ED_EMB 的持续性（相邻月相关、公司 / 月份固定效应的 R²）、相邻月入选研报的重合比例。

在仓库根目录运行：
    python run.py study category_earnsem_monthly
输出在 output/studies/category_earnsem_monthly/<样本>_<版本>/：panel.parquet、reg.csv、reg_terms.csv、fm.csv、portfolios.csv
（各组汇总）、portfolio_monthly.csv（逐月组合收益）、desc_vars.csv、desc_corr.csv、desc_persist.csv（持续性、固定效应 R²、重合比例）、
sample_steps.csv、selfcheck.csv、manifest.json。
"""
STUDY = 'category_earnsem_monthly'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '盈利与业绩类影响因素的语义分歧度与下月变量：公司 × 月末'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION,
                    help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_earnsem_event、category_divergence_cos_outcomes、'
                         f'category_divergence_monthly 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_earnsem_monthly import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
