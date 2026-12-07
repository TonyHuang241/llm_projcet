"""专题研究 category_divergence_cos_afd_fy2025：余弦分歧度与预测离散度，预测离散度的目标年度固定为 2025 财年（试算）。

category_divergence_cos_afd / cos_outcomes（以及 cos_abvol 里控制了当月 AFD 的那一列）里与预测离散度 AFD 有关的回归换一种口径重跑：所有 AFD 的目标年度都固定为 2025 财年，不随月份变化
（原口径是“该月所在日历年”，月 t+1 = 2025-01 时为 2025，其余为 2024）。其余规则全部照 category_divergence_monthly/afd.py 的 VARIANTS：
EPS 预测；发布日在 (该月月末 − 105 天, 该月月末] 内（V2 为 180 天；V3 只用该月内发布的）；每家券商（ORG_CL）取最新一条；至少 2 家（V7 为 3 家）；
|预测均值| ≥ 0.10 元；AFD = 100 × 样本标准差（ddof = 1）÷ |均值|。afd.py 不改：latest_by_broker 本来就接受整数目标年度，这里传入 2025。
  AFD_NEXT{,_V2,_V3,_V7}  月 t+1 的值（LN_AFD_NEXT* = ln(1 + ·)）；
  AFD_MAIN / LN_AFD        月 t 的值（替换 cos_abvol 面板里原口径的同名列）；
  AFD_PREV / LN_AFD_PREV   月 t−1 的值；D_LN_AFD = LN_AFD_NEXT − LN_AFD，D_LN_AFD_CUR = LN_AFD − LN_AFD_PREV。
余弦分歧度、样本（主样本 = CD_S_B5 有定义的 2522 个公司月）、控制变量、固定效应、标准误口径都不变；面板构造调用 cos_afd 的 build_panel，
回归和逐月截面调用 cos_abvol 的 reg_row、fama_macbeth，设定和稳健性各列取 cos_outcomes（表 27、28）和 cos_afd（表 29）的定义。

回归（汇总文档的表 27–29，每列一行写进 reg.csv，全部系数写进 reg_terms.csv）：
  T27 被解释变量 LN_AFD_NEXT：cos_outcomes 的设定①–④ + 稳健性 B3、noQ1、drop_dec、no_ctrl、y_cur（LN_AFD）；
  T28 被解释变量 D_LN_AFD：同上，y_cur 换成 D_LN_AFD_CUR；
  T29 LN_AFD_NEXT 的补充设定：cos_afd 的设定④（③ + 当月市场变量 + ENT_POOL）、设定⑥（③ + LN_AFD），④（公司 + 月份 FE）口径下加同样两组变量，
      被解释变量换成 LN_AFD_NEXT_V2、LN_AFD_NEXT_V3；
  T35 第 (4) 列：cos_abvol 的设定④（被解释变量 AB_CUR，③ + LN_AFD + ENT_POOL），只是 LN_AFD 换成新口径（表 35 其余各列不含 AFD，不重跑）。
逐月截面（fm.csv，设定③去掉月份 FE）、描述统计（desc_vars.csv、desc_corr.csv）。

核对（manifest.json 的 link_checks）：同一函数把目标年度换回“该月所在日历年”时，月 t+1、t、t−1 的值与 cos_afd、cos_abvol、cos_outcomes 的面板
逐格相同；月 t = 2024-12 时新口径的月 t+1 值与 cos_afd 输出逐格相同；除 AFD 外的回归变量与 cos_outcomes 面板逐格相同。
独立自检 selfcheck.py（不 import 计算代码，直接读原始预测表另算）。

只读上游输出：category_divergence_cos_abvol 的 panel.parquet、category_divergence_monthly 的 afd.parquet、cos_afd 和 cos_outcomes 的 panel.parquet
（核对用）、预测表 data/EST_COMP_TN/。不改其他研究的代码和输出。

在仓库根目录运行：
    python run.py study category_divergence_cos_afd_fy2025                 默认样本 hs300_full、抽取版本 v3（最后自动运行自检）
    python -m src.studies.category_divergence_cos_afd_fy2025.selfcheck     只重跑独立自检

输出在 output/studies/category_divergence_cos_afd_fy2025/<样本>_<版本>/，文件说明见同目录的 说明.txt（运行时生成）。
"""
STUDY = 'category_divergence_cos_afd_fy2025'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '余弦分歧度与预测离散度：AFD 的目标年度固定为 2025 财年（重跑汇总文档表 27–29）'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION,
                    help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_cos_abvol、monthly、cos_afd、cos_outcomes 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_divergence_cos_afd_fy2025 import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
