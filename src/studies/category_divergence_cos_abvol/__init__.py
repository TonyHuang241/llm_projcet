"""专题研究 category_divergence_cos_abvol：余弦分歧度与当月异常成交额（公司 × 月面板）。

category_divergence_abvol 的改指标版：只保留一个逻辑分歧指标，算法换成余弦相似度——每份研报的向量直接用五个大类（收入、成本与毛利、
费用、盈利与业绩、公司估值）各自连接的影响因素个数 v_i = (m_REV, m_COST, m_EXP, m_EARN, m_VAL)，不归一化；
  cos_ij = v_i · v_j ÷ (‖v_i‖ ‖v_j‖)，COS_S = 全部不重复研报对 cos_ij 的均值，CD_S（余弦分歧度）= 1 − COS_S。
入选研报与逻辑分歧度 JS_S 完全同一批：月度研究主口径（stock_selected.parquet 中 variant == S：每个月末、每家券商取截至该月末 105 天内
最新的一份研报）中图非空（五类数量之和 m ≥ 1）的研报，至少 3 份才有定义（CD_S_B5：至少 5 份，同 JS_S_B5 的规则）。
主口径 = 至少 5 份：主样本是 CD_S_B5 有定义的公司月，解释变量 CD_S_B5；至少 3 份（CD_S）放在稳健性第 2 行 B3。
余弦相似度对向量整体缩放不变，所以用数量和用比例（m_ic ÷ m_i）算结果逐格相同（panel 里另存比例版 CD_S_SHARE，自检核对）。

只读：category_divergence_abvol 的 panel.parquet（成交额变量、控制变量、JS_S、QD_S 直接沿用，不重算），category_divergence_monthly 的
stock_selected.parquet（算余弦分歧度），日行情（只用来算上月异常成交额 AB_PREV：调用 category_divergence_abvol.compute 的 money_vars / ab，
把月份整体前移一个月，规则同 AB_CUR：月 t−1 有效日 ≥ 1、t−13 至 t−2 有效日 ≥ 60）。回归函数从 category_divergence_abvol.pipeline /
category_divergence_volume.compute import，只调用、不修改。上游缺失时报错退出。每次运行覆盖自己的输出文件。

被解释变量 = 当月异常成交额 AB_CUR（与解释变量同月 t），解释变量只有 CD_S_B5。当月换手率、当月收益类变量与被解释变量同时决定，不进基础设定。
主回归 ①–⑥：① 月份 FE、无控制变量；② ① + 基础控制变量（LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN）；③ ② + 申万一级行业 FE；④ ③ + LN_AFD、ENT_POOL；
⑤ 公司 + 月份 FE + 基础控制变量；⑥ ③ + 当月市场变量（LN_TURN_CUR、RET_SD_CUR、RET_CUR、ABS_RET_CUR）。稳健性 11 行全部用 ⑤ 的口径
（至少 3 份、去掉 1–3 月末、去掉月末 9–11 月、分母 6 个月、被解释变量换成 LN_TURN_CUR、不加控制变量、加当月收益类、加全部当月市场变量、
加 AB_PREV、被解释变量换成 AB_NEXT）。逐月截面（fm.csv）对 ③ 去掉月份 FE，单独参考。另在主样本上给出 JS_S_B5 的 ③、⑤ 作对照
（compare_js.csv）。另对余弦分歧度本身做只含固定效应的回归，报 R²（fe_r2.csv、fe_r2_decomp.csv；两套样本，不剔除单例，另给只保留至少出现
2 个月的公司的对照；这一步与上一版相同）。指标在回归样本内标准化，按公司聚类（CR1，p 用 t(G − 1)）。

在仓库根目录运行：
    python run.py study category_divergence_cos_abvol                 默认样本 hs300_full、抽取版本 v3（最后自动运行自检）
    python -m src.studies.category_divergence_cos_abvol.selfcheck     只重跑独立自检（写 selfcheck.csv 和 manifest.json 的 selfcheck）

输出在 output/studies/category_divergence_cos_abvol/<样本>_<版本>/，每个文件和每一列的中文说明见同目录的 说明.txt（运行时生成）。
"""
STUDY = 'category_divergence_cos_abvol'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '余弦分歧度（五大类影响因素数量向量的两两余弦相似度）与当月异常成交额（公司 × 月面板）'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION,
                    help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_abvol 和 category_divergence_monthly 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_divergence_cos_abvol import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
