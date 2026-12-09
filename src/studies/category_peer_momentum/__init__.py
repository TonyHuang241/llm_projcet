"""专题研究 category_peer_momentum：用 2024 年研报的影响因素向量找“逻辑相似”的同伴公司（一次构建、固定不变），以同伴上月收益构造 cross-firm
动量，在 2025 年每月五分组（五个类别各自单独分析）。

公司向量      类别 c = REV、COST、EXP、EARN、VAL。因素短语 x 的 bge-base-zh-v1.5 向量 a_x（category_earnsem_event 的缓存，只读）减去该类全样本
              均值 mu_c（每次“研报 × c 类因素”出现各计一次），不再单位化；研报 j 的 c 类向量 = 其 c 类因素去中心向量的均值（不单位化）；公司 i
              的 c 类向量 = 公司 2024 年全部含 c 类因素的样本研报的研报向量均值（不单位化）。不分月份。
同伴          每一类只在有该类向量的公司之间比较：公司向量的余弦相似度最高的 K 家其他公司（主 K = 5，稳健 K = 10）。同伴关系 2024 年构建一次，
              2025 年全年不变；缺该类的公司不参与该类。
信号          排序月 t = 2024-12 … 2025-11：PR_it = K 家同伴月 t 收益的等权均值（有收益的同伴至少 ceil(K/2) 家）。
五分组        每个月末 t 按 PR 分五组（category_divergence_monthly_returns 的 form_groups），持有月 t+1 = 2025-01 … 2025-12，等权和总市值加权；
              G5 − G1 的均值 t、Newey-West(1) t、CAPM α（summarize_monthly）。对照 OWN_<类别>：同一批公司月按本公司月 t 收益 RET1 五分组。
逐月截面      月 t+1 收益（%）对 PR（及 RET1、行业上月收益 INDRET、ln 月末总市值 LN_MKCAP）的逐月 OLS，解释变量月内标准化；系数取 12 个月均值，
              普通 t 与 Newey-West(1) t。INDRET_it = 326 家中同一申万一级行业其他公司月 t 收益的均值。

在仓库根目录运行：
    python run.py study category_peer_momentum
输出在 output/studies/category_peer_momentum/<样本>_<版本>/：peers.csv（同伴名单）、signal.parquet、members.parquet、summary.csv、
portfolio_monthly.csv、groups.csv、fm.csv、fm_monthly.csv、peer_stats.csv、counts.csv、manifest.json。
"""
STUDY = 'category_peer_momentum'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '2024 年研报影响因素向量的固定同伴、同伴上月收益的 cross-firm 动量：2025 年五分组和逐月截面回归'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION,
                    help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_earnsem_event、category_divergence_monthly、category_earnsem_monthly_h12 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_peer_momentum import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
