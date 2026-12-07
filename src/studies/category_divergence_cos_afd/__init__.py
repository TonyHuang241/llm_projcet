"""专题研究 category_divergence_cos_afd：余弦分歧度与下月分析师盈利预测离散度（公司 × 月面板）。

category_divergence_cos_abvol 的换被解释变量版：解释变量、主样本、控制变量都不变（主口径 CD_S_B5 = 至少 5 份图非空入选研报的余弦分歧度，
主样本 2522 个公司月），被解释变量换成下一个月 t+1 的预测离散度：
  AFD_NEXT = category_divergence_monthly/afd.py 的主口径 MAIN 原样用在月 t+1 上：EPS 预测，目标年度 = 月 t+1 所在日历年；预测发布日在
  (月 t+1 月末 − 105 天, 月 t+1 月末] 内，每家券商（ORG_CL）只取最新一条；至少 2 家券商；|预测均值| ≥ 0.10 元；AFD = 100 × 样本标准差 ÷ |均值|。
  回归用 LN_AFD_NEXT = ln(1 + AFD_NEXT)。月 t = 2024-12 时 t+1 = 2025-01，目标年度变成 2025（其余月份都是 2024），这是主口径照搬的结果，
  保留，稳健性第 4 行去掉月末 2024-12。
  稳健性用的三个版本（同样用在月 t+1 上）：V2 窗口 180 天、V3 只用月 t+1 当月发布的预测（流量口径）、V7 至少 3 家券商。
预测表的读法和计算全部调用 afd.py 的 load_est、valid_rows、to_long、latest_by_broker、summarize、finish（只调用、不修改）。

只读：category_divergence_cos_abvol 的 panel.parquet（余弦分歧度、控制变量、当月 AFD_MAIN / LN_AFD 原样沿用），category_divergence_monthly 的
afd.parquet（衔接核对：t+1 仍在 2024 年时，本研究算出的月 t+1 值应与该表 t+1 月的 AFD_MAIN 等逐格相同），预测表 data/EST_COMP_TN/。
回归函数、逐月截面、固定效应解释力从 category_divergence_cos_abvol.pipeline import（它们又调用 abvol / volume 的函数），只调用、不修改。

主回归 ①–⑥（被解释变量 LN_AFD_NEXT，解释变量 CD_S_B5 在回归样本内标准化，按公司聚类）：① 月份 FE；② ① + 基础控制变量（LN_MKCAP、LN_NB、
LN_UNITS、AGE_MEAN）；③ ② + 申万一级行业 FE；④ ③ + 当月市场变量（LN_TURN_CUR、RET_SD_CUR、RET_CUR、ABS_RET_CUR）+ ENT_POOL；
⑤ 公司 + 月份 FE + 基础控制变量；⑥ ③ + 当月预测离散度 LN_AFD（被解释变量滞后一期）。稳健性 12 行全部用 ⑤ 的口径，每行只改一处。
另有逐月截面（fm.csv，设定③去掉月份 FE）、JS_S_B5 对照（compare_js.csv）、固定效应对余弦分歧度的解释力（fe_r2.csv、fe_r2_decomp.csv，
与 cos_abvol 相同）。

在仓库根目录运行：
    python run.py study category_divergence_cos_afd                 默认样本 hs300_full、抽取版本 v3（最后自动运行自检）
    python -m src.studies.category_divergence_cos_afd.selfcheck     只重跑独立自检（写 selfcheck.csv 和 manifest.json 的 selfcheck）

输出在 output/studies/category_divergence_cos_afd/<样本>_<版本>/，每个文件和每一列的中文说明见同目录的 说明.txt（运行时生成）。
"""
STUDY = 'category_divergence_cos_afd'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '余弦分歧度与下月分析师 EPS 预测离散度（公司 × 月面板）'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION,
                    help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_cos_abvol 和 category_divergence_monthly 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_divergence_cos_afd import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
