"""专题研究 category_accuracy：五类财务逻辑链与分析师预测准确度。

研报里有没有某一类财务词（收入、成本与毛利、费用、盈利与业绩、公司估值）的逻辑链、连到这一类的影响因素有多少，与研报的盈利
预测准确度有什么关系。只读上游成品（graph v3 的库、accuracy 的成品、data/forecast_errors.parquet、行业表），不调用大模型，
不改其他步骤和其他研究的输出；每次运行覆盖自己的输出目录。

口径
  研究范围      样本在该版本库里的全部研报（graph 的 reports 表；hs300_full、v3 为 17,748 篇），包括 v3 图为空的研报：不按
                n_edges > 0 筛选，因为“没有逻辑链 = 0”本身就是比较对象（这一点与 forecast_accuracy 的 scope 不同，其余做法照搬）。
                样本登记了公司名单时限定在名单内（hs300_full 没有名单）。accuracy 成品取 src.accuracy.load.report_accuracy；行业 sw
                取 forecast_accuracy 的 sample.load_industry()；券商分组 broker_g 在研究范围内按 broker 计数，少于 MIN_BROKER（5）
                篇记“其他”；发布月份 month。
  回归样本      研究范围里 accuracy 的 base 为真的研报。
  被解释变量    主变量是 data/forecast_errors.parquet 派生的 PMED180_NP_Hh = (|A − F| − M180) / M180（净利润口径，h = 1、2、3），
                经 forecast_accuracy 的 errors.read_rows / errors.wide 读取，只取 sec == 本公司的行；越大越不准确。“不同准确度指标”
                用数据文件的全部 54 列 errors.ALL_Y（9 个定义 × NP / EPS × 三个窗口，定义见 forecast_accuracy 的 errors.py）。
  缩尾          在回归样本内按 1%/99%：54 个 Y（各列各自缩尾）、PEERLAG_Hh、六个控制变量（SIZE_M、BM、MOM、VOL、ROA_T、LNAGE；MOM、VOL、ROA_T 先缩尾、
                再乘 100），规则同 forecast_accuracy 的 report_sample。
  逻辑链变量    取自 category_describe 的计算函数（describe.compute）重算，口径与它一致：每篇研报、每个大类 c 的 n_factors =
                该篇图里连到这一类财务词的不同影响因素个数（只用 layer = 0 的边，同一因素连到同一类的几个词只算 1 个）。
                D_c = 1{n_factors ≥ 1}（这一类有逻辑链），不缩尾、不标准化；N_c = n_factors，只在“回归样本中 D_c = 1 的研报”内
                按 1%/99% 缩尾（D_c = 0 的研报 N_c 记缺失），回归时在估计样本内标准化。列名的大类标记见 sample.TAGS
                （收入 REV、成本与毛利 COST、费用 EXP、盈利与业绩 EARN、公司估值 VAL）。
  研报长度      LNLEN = ln(n_chars)，n_chars 取自 data/text/v4/reports.parquet（v3 抽取所读文本的清理后正文字数），按 report_id
                并入（研究范围内全部匹配、没有 0 或缺失，否则报错）；在回归样本内按 1%/99% 缩尾，不标准化，只用于“控制长度”一档。
  抽取模型      reports.model：含“、”的记“混合”，空字符串记“无调用”（没有任何句子需要提问），其余用模型名（model_g），只用于
                一档稳健性固定效应。
  回归          src.ols.fit；标准误按公司聚类（CR1，p 值用 t(G−1)），反复剔除固定效应单例；控制变量 = 六个控制变量 + 同一窗口的
                PEERLAG_Hh；设定六档：无、行业 + 年度、公司 + 年度、公司 + 年度 + 券商（主设定）、公司 + 年度 + 券商 + 抽取模型、
                公司 + 年度 + 券商 + 控制长度（控制变量再加 LNLEN，不和抽取模型叠加）；年度 = 该窗口的目标财年 TY_Hh。系数在表里乘以 100（reg_all 是原始单位）。
    分析一      Y_h = α + Σ_c β_c·D_c + 控制变量 + PeerLag_h + 固定效应 + ε，五个 D_c 同时放入，不标准化；三个窗口 × 六档设定。
    分析二      每个大类 c，样本限 D_c = 1：Y_h = α + β·N_c + 控制变量 + PeerLag_h + 固定效应 + ε，N_c 标准化；
                五个大类 × 三个窗口 × 六档设定；不另外控制其他大类的变量。
    单独放入    分析一的稳健性：每个回归只放一个 D_c（五个各自估计），主变量三个窗口 × 六档设定（reg_all 的 block = single）。
    不同指标    主设定下把 Y 换成其余 51 个准确度指标，分析一（五个 D_c 同时放入）和分析二（每类 D_c = 1 的研报放入 N_c）都做
                （block = definitions；主变量三列的结果就是 block = specs 里的主设定行）。
  估计、样本、表的细节见 sample.py、regressions.py、tables.py 的模块说明。

在仓库根目录运行：
    python run.py study category_accuracy                                默认样本 hs300_full、抽取版本 v3
    python run.py study category_accuracy --sample hs300_full --version v3

输出在 output/studies/category_accuracy/<样本>_<版本>/（config.study_dir）：
    sample_report.parquet  回归样本，每篇一行：54 个 Y、控制变量、PeerLag、LNLEN（<变量>_RAW 为缩尾前）、n_chars、五个 D_c、五个 N_c（N_c_RAW 缩尾前）、
                           固定效应列（code、broker_g、sw、TY_Hh、month）、model、model_g
    reg_all.csv            全部回归系数的长表（列见 regressions.py，block 列区分 specs / single / definitions 三块；原始单位）
    tables/                表 csv（文件见 tables.py）
    manifest.json          样本、版本、篇数、各窗口估计样本数、抽取模型篇数、各块逻辑链变量的系数个数、生成时间
    五类财务逻辑链与分析师预测准确度.md   文档（人工撰写，数字取自上面的输出）
"""
STUDY = 'category_accuracy'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'
DOC = '五类财务逻辑链与分析师预测准确度.md'


def add_args(ap):
    ap.description = '五类财务逻辑链与分析师预测准确度：回归样本、两项回归（五类哑变量；有某类逻辑链时的因素个数）和表'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}；样本见 python run.py sample')
    ap.add_argument('--version', default=DEFAULT_VERSION,
                    help=f'抽取版本，默认 {DEFAULT_VERSION}（样本的全部研报都取自它；要有财务词大类，目前只有 v3）')


def run(args):
    import time

    import pandas as pd

    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_accuracy import regressions, sample, tables
    samples.spec(args.sample)
    version_spec(args.version)
    out = study_dir(STUDY, args.sample, args.version)
    (out / 'tables').mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    S, D = sample.build(args.sample, args.version)
    print(f'研究范围 {len(S)} 篇（图非空 {int((S.n_edges > 0).sum())} 篇），回归样本 {len(D)} 篇（{time.perf_counter() - t0:.1f} 秒）')
    D.to_parquet(out / 'sample_report.parquet', index=False)

    t = time.perf_counter()
    reg, sds, ysd = regressions.run_all(D)
    reg.to_csv(out / 'reg_all.csv', index=False, encoding='utf-8-sig')
    print(f'回归 {len(reg)} 行（{time.perf_counter() - t:.1f} 秒）')

    for name, tab in tables.all_tables(D, reg, sds, ysd).items():
        tab.to_csv(out / 'tables' / name, index=False, encoding='utf-8-sig')

    main = reg[(reg.analysis == 'a1') & (reg.fe == regressions.FE_MAIN) & (reg.block == 'specs') & (reg.term == sample.DV[0])].set_index('Y')
    est = {y: dict(n=int(main.n[y]), n_firms=int(main.n_clusters[y])) if y in main.index else None for y in sample.YS}
    samples.write_manifest(
        out, study=STUDY, sample=args.sample, version=args.version, n_sample=len(samples.read(args.sample)), n_scope=len(S),
        n_scope_nonempty=int((S.n_edges > 0).sum()), n_report_sample=len(D),
        n_y_nonmissing={y: int(D[y].notna().sum()) for y in sample.YS}, main_estimation_sample=est,
        model_groups={k: int(v) for k, v in S.model_g.value_counts().items()},
        categories=dict(sample.TAGS), fe_main=regressions.FE_MAIN, blocks=regressions.BLOCKS,
        n_coef_x={b: int(((reg.block == b) & (reg.role == 'x')).sum()) for b in regressions.BLOCKS}, doc=DOC)

    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        for name in (tables.FILES['2'], tables.FILES['4']):
            print(f'\n[{name}]\n' + pd.read_csv(out / 'tables' / name, encoding='utf-8-sig').fillna('').to_string(index=False))
    print(f'\n输出在 {out}（共 {time.perf_counter() - t0:.1f} 秒）')
