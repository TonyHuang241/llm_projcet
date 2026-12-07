"""专题研究 category_divergence_abvol：逻辑分歧与下月异常成交额（公司 × 月面板）。

category_divergence_volume 的乙部分收窄后的独立研究：只保留两个逻辑分歧指标——修正平方距离 QD_S 和逻辑分歧度 JS_S（净逻辑分歧度、
大类有无分歧度不再考虑）；只做公司 × 月面板（不做公告期）；被解释变量统一为“下月异常成交额” AB_NEXT（原研究乙的一项稳健性）；
每个回归只放一个分歧指标。新增关键控制变量“当月异常成交额” AB_CUR（被解释变量整体前移一个月）。

只读 category_divergence_volume 的输出 panel_month.parquet（指标、控制变量直接沿用，不重算）和日行情（成交额变量本研究从日行情重算，
并与 panel_month 里的同名列逐格核对）；可调用 category_divergence_volume.compute 的 Market、reg，不修改它和月度研究的代码与输出。
上游缺失时报错退出。每次运行覆盖自己的输出文件。

样本      月末 t = 2024-01 至 2024-12；指标沿用月度研究存量口径（每家券商截至月末最新一份研报、往前 105 天）。
          逻辑分歧度 JS_S 的回归样本 = 它有定义的公司月（2962 个）；修正平方距离 QD_S 的回归样本 = 它有定义的公司月（2785 个，前者的子集）。
被解释变量 AB_NEXT = ln(下月 t+1 有效日的日均成交额 ÷ 此前 12 个月（t−11 至 t）有效日的日均成交额)，下月有效日 ≥ 10、此前有效日 ≥ 60。
          有效日 = 未停牌、收盘价 > 0、总市值 > 0、成交额和成交量 > 0（同 category_divergence_volume）。
新控制变量 AB_CUR = ln(当月 t 有效日的日均成交额 ÷ 此前 12 个月（t−12 至 t−1）有效日的日均成交额)，分母有效日 ≥ 60（当月有效日 ≥ 1，
          不另设下限；当月有效日 < 10 的个数见 sample_steps）。
稳健性用的变体 AB6_NEXT / AB6_CUR：分母改为此前 6 个月（t−5 至 t / t−6 至 t−1），分母有效日 ≥ 30；AB_NEXT2：分子换成 t+2 月
          （有效日 ≥ 10），分母仍为 t−11 至 t（≥ 60）。
控制变量  沿用 category_divergence_volume 乙：LN_TURN_CUR、RET_SD_CUR、RET_CUR、ABS_RET_CUR、LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN；④ 加
          LN_AFD、ENT_POOL。
回归      核心解释变量在回归样本内标准化，src.ols.fit（经 category_divergence_volume.compute.reg），按公司聚类（CR1，p 用 t(G − 1)），固定效应
          单例反复剔除。① 月份固定效应 + LN_TURN_CUR；② ① + 其余控制变量；③ ② + 申万一级行业固定效应；④ ③ + LN_AFD + ENT_POOL；
          ⑤ 公司 + 月份固定效应 + ② 的控制变量；⑥ ③ + AB_CUR。①–⑤ 与原研究乙相同，只换被解释变量；③ 应复现原研究 robust_month.csv
          的 y_AB_NEXT 一行（衔接核对）。
其他      同样本对照（QD_S 有定义的样本上两个指标各跑 ③、⑥）；逐月截面（③、⑥ 去掉月份固定效应）的 Fama-MacBeth；同期关系（被解释变量
          换成 AB_CUR，完整版 = ③ 的设定，简化版 = 月份 + 行业固定效应 + LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN）；稳健性（③、⑥ 下的核心
          系数）；描述统计和相关。

在仓库根目录运行：
    python run.py study category_divergence_abvol                 默认样本 hs300_full、抽取版本 v3
    python -m src.studies.category_divergence_abvol.selfcheck     独立手算核对（结果写进 manifest.json 的 selfcheck；主流程重跑后要重新运行）

输出在 output/studies/category_divergence_abvol/<样本>_<版本>/，每个文件和每一列的中文说明见同目录的 说明.txt（运行时生成）。
"""
STUDY = 'category_divergence_abvol'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '逻辑分歧（修正平方距离、逻辑分歧度）与下月异常成交额（公司 × 月面板）'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_volume 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_divergence_abvol import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
