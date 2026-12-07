"""专题研究 category_divergence_cos_outcomes：余弦分歧度与下月七个结果变量（公司 × 月面板）。

category_divergence_cos_afd 的扩展版：解释变量（余弦分歧度 CD_S_B5，至少 5 份图非空入选研报）、主样本（2522 个公司月）、基础控制变量都不变；
去掉 cos_afd 的设定④（加当月市场变量和大类分散度）和设定⑥（加当月预测离散度），所有回归都不加当月市场变量和大类分散度；
被解释变量扩展为七个（都是月 t+1 的值或月 t 到 t+1 的变化），每个都按设定①–④回归：
  1 LN_AFD_NEXT   下月预测离散度 ln(1 + AFD_NEXT)，直接调用 cos_afd 的 afd_next（与 cos_afd 的输出逐格相同）；
  2 AR_CAPM_NEXT  下月 CAPM 超额回报（%）= 100 × Σ_{月 t+1 有效日}(个股日超额收益 − β̂ × MKT)，β̂ 用月 t−11 至 t 的有效日（≥ 120 个）
                  对 MKT 带截距 OLS 估计，不减截距；月 t+1 至少 10 个有效日；
  3 AR_FF3_NEXT   同上，β̂ 换成对 MKT、SMB、HML 三因子带截距 OLS 的三个系数；
  4 LN_VOL_NEXT   ln(VOL_NEXT)，VOL_NEXT = 100 × 月 t+1 有效日日收益的样本标准差（ddof = 1），至少 10 个有效日；
  5 LN_IVOL_NEXT  ln(IVOL_NEXT)，IVOL_NEXT = 100 × sqrt(SSR ÷ (n − 4))，SSR 为月 t+1 内日超额收益对三因子带截距 OLS 的残差平方和，至少 10 个有效日；
  6 RD_NEXT       下月预测调整背离度：每家券商（ORG_CL）新预测 = 月 t+1 内发布的最后一条 EPS 预测，旧预测 = (月 t 月末 − 180 天, 月 t 月末]
                  内发布的最后一条（目标年度都 = 月 t+1 所在日历年；读法、有效行、排序、目标年度沿用 afd.py），新 > 旧为上调、新 < 旧为下调、
                  相等不计；U + D ≥ 3 时 p = U ÷ (U + D)，RD = 1 − |2p − 1|；
  7 D_LN_AFD      预测离散度的变化 = LN_AFD_NEXT − LN_AFD（月 t+1 与月 t 的 ln(1 + AFD) 之差，两期都有定义才有；月末 2024-12 时
                  两期的目标年度不同：2025 和 2024）。同期版本 D_LN_AFD_CUR = LN_AFD − LN_AFD_PREV（月 t 与月 t−1 之差）。
有效日 = 个股未停牌（traded：未停牌、收盘价 > 0、总市值 > 0）且有日收益的交易日。每个变量另算同期（月 t）版本，稳健性“同期关系”一行用。

日度因子（factors.py，2023-01-01 至 2025-01-31）：个股日收益和 MKT 用 category_divergence_monthly_returns 的现成算法（controls.load_daily、
daily_returns、上一个未停牌日总市值加权，RF_DAY = (1 + 1.5%)^(1/242) − 1）；SMB、HML 按 Fama-French (1993) 2×3 分组，每年 6 月最后一个
交易日分组（2022、2023、2024 年），不剔除金融股、不做上市年限筛选。

设定（被解释变量 y，CD_S_B5 在回归样本内标准化，按公司聚类）：① 月份 FE；② ① + 基础控制变量（LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN）；
③ ② + 申万一级行业 FE；④ 公司 + 月份 FE + 基础控制变量（编号与 cos_afd 不同：本研究的 ④ = cos_afd 的 ⑤）。
稳健性每个被解释变量 6 行（设定④口径），替代口径（robust_alt.csv，设定④）、逐月截面（fm.csv，设定③）、固定效应解释力（fe_r2.csv，与 cos_afd 相同）。

在仓库根目录运行：
    python run.py study category_divergence_cos_outcomes                 默认样本 hs300_full、抽取版本 v3（最后自动运行自检）
    python -m src.studies.category_divergence_cos_outcomes.selfcheck     只重跑独立自检

输出在 output/studies/category_divergence_cos_outcomes/<样本>_<版本>/，每个文件和每一列的中文说明见同目录的 说明.txt（运行时生成）。
"""
STUDY = 'category_divergence_cos_outcomes'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '余弦分歧度与下月七个结果变量（预测离散度及其变化、CAPM / FF3 超额回报、波动率、特质波动率、预测调整背离度）'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION,
                    help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_cos_abvol、cos_afd、monthly、monthly_returns 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_divergence_cos_outcomes import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
