"""专题研究 category_peer_momentum_factors：category_peer_momentum 的同伴上月收益（PR）五分组组合，对 A 股常用多因子模型的超额收益 α。
主方法在每个持有月内用日度收益回归得到当月的 α，再对 12 个月取均值。只读 category_peer_momentum 的 members.parquet、portfolio_monthly.csv，
不重算、不改动它。

分组          category_peer_momentum 的 members.parquet 中 variable = PR 的名单：类别 REV、COST、EXP、EARN、VAL × K = 5、10 × G1 … G5，
              排序月 2024-12 … 2025-11，持有月 2025-01 … 2025-12。不用 OWN_* 对照。
组合日收益    MR.daily_portfolios（每个 K 调一次，variable 列放类别）：持有月 = 排序月最后一个交易日（不含）到持有月最后一个交易日（含）；
              等权 EW = 组内当天有收益的股票简单平均，市值加权 VW = 按 mk_lag（上一个未停牌交易日总市值）加权；H-L = G5 − G1。
              核对：日收益在持有月内连乘与 portfolio_monthly.csv 的月收益比较（VW 应几乎相同，停牌、分红处有差；EW 因每日再平衡而不同）。
因子          academic_data/cn_market_factors/ 下 9 个模型（经典算法）× 日收益率、月收益率共 18 个文件，列为 date、RF、MKT 和各模型的因子，
              直接使用，不再自建：CAPM（MKT）、FF3（SMB、HML）、Carhart（SMB、HML、UMD）、FF5（SMB、HML、RMW、CMA）、Novy-Marx（PMU、HML、UMD）、
              HXZ（R_me、R_roe、R_inv）、Stambaugh-Yuan（R_smb、R_mgmt、R_perf）、DHS（R_fin、R_pead）、BetaPlus（SMB、R_over、R_under）。
              文件的 MKT 是市场组合的原始收益（未减 RF）：与自算的全部沪深 A 股日度市值加权收益相比，2010—2025 年 rm − MKT 的均值约为 0，
              rm − (MKT + RF) 显著为负；月度 MKT、RF 正好是日度的连乘（多空因子不是）。所以回归用 MKT − RF；运行时重做这一检验，不成立就停止。
主方法        daily_by_month：每个 类别 × K × 加权 × 组 × 模型 × 持有月 m，只用该月的 D_m 个交易日做 OLS：G1 … G5 为
              R_p,d − RF_d = a_m + β_m'F_d + e_d；H-L 为 R_5,d − R_1,d = a_m + β_m'F_d + e_d（不减 RF）。月度 α_m = a_m × D_m（%／月）。
              12 个 α_m 的均值、普通 t、Newey-West（滞后 1 阶）t（MR.mean_test），p 值按 NW t 和自由度 11；另给平均 R²、平均 β。
              H-L 的 α_m 逐月等于 α5 − α1（运行时核对）。
次要方法      monthly_ts：12 个持有月的月度组合收益（portfolio_monthly.csv）对月度因子文件的时间序列回归（G1 … G5 减文件的月 RF），
              α 为截距，NW 滞后 1 阶，p 值按自由度 12 − k − 1（k 为含 MKT − RF 的因子个数）。只写进 alphas.csv。

在仓库根目录运行：
    python run.py study category_peer_momentum_factors
输出在 output/studies/category_peer_momentum_factors/<样本>_<版本>/：factors_daily.csv（2025 年日度因子）、portfolio_daily.csv（组合日收益）、
alpha_monthly.csv（逐月回归）、alphas.csv（两种方法的汇总）、checks.csv（文件、MKT/RF、日历、日收益连乘与月收益、H-L 恒等式、股票数）、
tables.md（K = 5 的 α 表）、manifest.json。先前用因子组合文件自建因子的结果保存在同级目录 hs300_full_v3_compfactors。
"""
STUDY = 'category_peer_momentum_factors'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '同伴上月收益五分组组合对 A 股多因子模型（CAPM、FF3、Carhart、FF5、Novy-Marx、HXZ、Stambaugh-Yuan、DHS、BetaPlus）的 α：逐月日度回归'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_peer_momentum 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_peer_momentum_factors import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
