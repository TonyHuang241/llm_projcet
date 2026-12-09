"""专题研究 category_peer_momentum_fm：把每个类别的同伴上月收益 G5 − G1 多空组合当作一个新因子 PMOM，与 9 个 A 股多因子模型并列，
做两步 Fama-MacBeth（1973）截面定价检验：控制各模型因子的 β 之后，个股对 PMOM 的暴露是否带来显著的风险溢价 λ。
只读 category_peer_momentum 的 members.parquet 和 category_peer_momentum_factors 的 portfolio_daily.csv，不重算、不改动它们。

因子 PMOM     PMOM^c_d = 类别 c 的 H-L（G5 − G1）组合日收益（portfolio_daily.csv，K = 5、等权）。五个类别 REV、COST、EXP、EARN、VAL
              各自单独检验，不合并成一个因子。核对：H-L 逐日等于 G5 − G1；用 members.parquet 和日行情经 MR.daily_portfolios 重算的组合
              日收益与文件相同。
模型因子      academic_data/cn_market_factors/ 下 9 个模型（经典算法）的日收益率文件（经 category_peer_momentum_factors.pipeline.load_factor_files
              读入）：CAPM、FF3、Carhart、FF5、Novy-Marx、HXZ、Stambaugh-Yuan、DHS、BetaPlus。文件的 MKT 是原始收益，用 MKT − RF；RF 用文件的 RF。
检验资产      category_peer_momentum 的 326 家样本公司（PMOM 由它们构造）中，2025 年 12 个持有月的 243 个交易日（2024-12 最后一个交易日之后
              到 2025-12 最后一个交易日）里至少有 200 个日收益的股票；被解释变量为日度超额收益 r_i,d − RF_d。
第一步（β）   每只股票、每个类别 c、每个模型 M：日度超额收益对 [M 的因子 + PMOM^c] 做时间序列 OLS，用 2025 年全部 243 天一次估计
              （没有前置期，β 是样本内的）。
第二步（λ）   每个交易日 d：r_i,d − RF_d 对常数和 β_i 做截面 OLS，得到 γ0_d 和 λ_k,d。报告每个系数的时间序列均值（%／月 = 日均值 × 243/12 × 100）、
              普通 FM t、Newey-West t（Bartlett，滞后 floor(4·(T/100)^(2/9))）、Shanken（1992）修正 t，以及平均截面 R²、T、N。
核对          两步回归全部用 numpy.linalg.lstsq 逐只股票、逐个截面重算；β_PMOM 的离散度和可靠度；PMOM 与各模型因子的相关系数；PMOM 本身的均值；
              样本公司的筛选计数。

在仓库根目录运行：
    python run.py study category_peer_momentum_fm
输出在 output/studies/category_peer_momentum_fm/<样本>_<版本>/：betas.parquet（第一步 β）、lambda_daily.parquet（逐日 γ0、λ、R²）、
fm.csv（λ 汇总，长表）、checks.csv（核对、筛选、相关系数、β_PMOM 的离散度和可靠度、PMOM 均值）、tables.md（表 1—5，每个类别一张）、manifest.json。
"""
STUDY = 'category_peer_momentum_fm'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '同伴上月收益多空因子 PMOM 与 9 个 A 股多因子模型的两步 Fama-MacBeth 截面定价检验（样本公司，全样本 β）'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION,
                    help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_peer_momentum 和 category_peer_momentum_factors 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_peer_momentum_fm import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
