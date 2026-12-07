"""专题研究 category_divergence_cos_event_resid（探索性附加分析）：同一批研报的预测离散度 AFD_SAME、它对余弦分歧度 CD_B5 的残差，
与财报期市场变量的关系。公司 × 财报披露事件面板，读上游 category_divergence_cos_event 的 panel.parquet，不重复上游的计算。

两套口径都跑（列 caliber）。CD 两套都是上游的 CD_B5。
  口径 A：AFD = 上游的 AFD_W（窗口 [d − 8, d − 2] 内预测表、每家券商最新一条 2024 财年 EPS 预测，≥ 2 家、|均值| ≥ 0.10 元，1%/99% 缩尾）。
    主样本 = CD_B5 与 AFD_W 都有定义（635 个事件，与上游一致）；补充样本 = AFD_W 与四个控制变量都有定义。
  口径 B：AFD = AFD_SAME_W（同一批研报），定义如下。下文第一步、第二步对 A、B 完全相同，只把 AFD_SAME_W 换成该口径的 AFD；
    残差列为 RES_A / RES2_A、RES_B / RES2_B。

口径 B 的同一批研报
  入选研报：按上游完全相同的规则重新选出（直接调用 category_divergence_cos_event.pipeline.event_cd）：截止日 c = d − 9 之前（含）公司的
  样本研报，每家券商最新一份，再只留图非空的；重算的 CD_B5 必须与上游 panel 一致（不一致就报错）。
  AFD_SAME：这批图非空入选研报自己对 2024 财年的 EPS 预测（category_divergence_monthly 的 reports.parquet 的 F 列，= afd.own_value(…, 2024)，
  已核对完全一致）；没有预测的研报不参与、不回头找更早的研报；有预测的研报 ≥ 2 篇且 |均值| ≥ 0.10 元时
  AFD_SAME = 100 × 样本标准差（ddof = 1）÷ |均值|（category_divergence_monthly.afd.finish）。AFD_SAME_W：在 AFD_SAME 有定义的全部事件上
  按 1%、99% 分位缩尾。
  主样本：CD_B5 和 AFD_SAME_W 都有定义的事件。补充样本：AFD_SAME_W 和四个控制变量都有定义的事件（不要求 CD_B5）。

第一步
  RES：主样本内按事件类型分别回归 AFD_SAME_W = a_k + b_k CD_B5 + e（普通 OLS；同一事件类型内每家公司只有一个事件，按公司聚类等同 HC1），取残差。
  RES2：主样本内合并回归 AFD_SAME_W 对 CD_B5 + LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN + 事件类型 FE + 申万一级行业 FE，取残差
  （先反复剔除事件类型和行业的单例，被剔除的事件 RES2 缺失）。
  RES、RES2 是生成的回归元，第二步的标准误不做修正。

第二步（category_divergence_volume.compute.reg，与上游完全一致：核心解释变量在回归样本内标准化、按公司聚类 CR1、p 用 t(G − 1)、
先反复剔除固定效应单例；设定 ① 事件类型 FE；② ① + 四个控制变量；③ ② + 申万一级行业 FE；④ 公司 + 事件类型 FE + 控制变量）
  被解释变量：CAR_CAPM、CAR_FF3、LN_VOL_E、LN_IVOL_E、AB_E；补充 ABS_CAR_CAPM = |CAR_CAPM|、ABS_CAR_FF3 = |CAR_FF3|。
  afd：Y 对 AFD_SAME_W，①–④，主样本和补充样本各一遍。res：Y 对 RES，①–④，主样本。res2：Y 对 RES2，①–④。
  joint：Y 对 AFD_SAME_W 和 CD_B5 同时放入（两者都标准化），③、④，主样本。

在仓库根目录运行：
    python run.py study category_divergence_cos_event_resid
输出在 output/studies/category_divergence_cos_event_resid/<样本>_<版本>/，见同目录的 说明.txt（运行时生成）。
"""
STUDY = 'category_divergence_cos_event_resid'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '同一批研报的预测离散度及其对余弦分歧度的残差与财报期市场变量：公司 × 财报披露事件（探索性）'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_cos_event 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_divergence_cos_event_resid import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
