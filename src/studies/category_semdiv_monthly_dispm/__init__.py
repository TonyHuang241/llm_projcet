"""专题研究 category_semdiv_monthly_dispm：五个大类的当月研报语义分歧度 DIV^c 与“严格下月内”的分析师预测分歧度（公司 × 月）。

与 category_semdiv_monthly 的唯一区别是预测分歧度的取数窗口：这里只用发布日在月 t+1 当月内的 EPS 预测（不再用月 t+1 月末往前 105 天的
沿用窗口）。解释变量、控制变量、样本、固定效应、标准误全部照搬 category_semdiv_monthly（读它的 panel.parquet，不改它，也不写它的输出目录）。

被解释变量（公司 f、月 t；k = 1、2 对应 FY1、FY2）
  目标财年      Yk(f, e')：e' = 月 t+1 月末，Y1 为截至 e' 年报尚未披露的最早财年（h12 的 disclosure、y1_targets），Y2 = Y1 + 1。
  所用预测      预测表中 IS_VLD == 1、发布日 RPT_DT 在月 t+1 的第一天到最后一天之间、目标财年 = Yk 的 EPS 预测，每家券商（ORG_CL）取最新一条
                （category_divergence_monthly.afd 的 load_est、valid_rows、to_long、latest_by_broker(window='flow')）。
  DISP_Hk       100 × 这些预测的样本标准差 ÷ |均值|；至少 2 家券商且 |均值| ≥ 0.10 元时有定义（afd.summarize、afd.finish）。
  DISP_Hk_W     主被解释变量：DISP_Hk 在 326 × 12 中全部有定义的公司月上按 1% / 99% 分位缩尾。
  DISP_Hk_B3_W  至少 3 家券商时的 DISP_Hk，按自己的分位缩尾；LN_DISP_Hk = ln(1 + DISP_Hk)（不缩尾）。
  N_Hk、MEAN_Hk、SDF_Hk、CUT_Hk、DMIN_Hk、DMAX_Hk：券商数、均值、标准差、是否因 0.10 元门槛被剔除、所用预测的最早和最晚发布日。

回归（每一类各一套；category_divergence_volume.compute.reg：DIV 在回归样本内标准化，公司聚类 CR1，先反复剔除单例）
  设定 2 月份 FE；3 月份 + 申万一级行业 FE；4 公司 + 月份 FE；都含 LN_MKCAP、LN_K_c、LN_NF_c、AGE_c。
  main / threshold   DIV_c_K3（主）、DIV_c_K2、DIV_c_K5 × DISP_H1_W、DISP_H2_W × 设定 2、3、4
  robust（设定 3、4）  drop_dec（剔除月 t = 12 月）、drop_q1（剔除 1–3 月）、add_cd（加控制 CD）、b3（Y 换成 DISP_Hk_B3_W）、ln（Y 换成 LN_DISP_Hk）
  fm.csv             逐月截面：设定 3 去掉月份 FE，DIV 在当月样本内标准化，汇总只用当月回归观测数 ≥ 30 的月份

在仓库根目录运行：
    python run.py study category_semdiv_monthly_dispm
输出在 output/studies/category_semdiv_monthly_dispm/<样本>_<版本>/：panel.parquet（3912 行）、reg.csv、reg_terms.csv、fm.csv、desc.csv、
selfcheck.csv、manifest.json。
"""
STUDY = 'category_semdiv_monthly_dispm'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '五类语义分歧度 DIV^c 与只用月 t+1 当月发布的预测算出的分析师预测分歧度：公司 × 月'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_semdiv_monthly 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_semdiv_monthly_dispm import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
