"""专题研究 category_divergence：五大类连接分布的分歧度。

同一家公司同一期的各篇研报，把影响因素连到五大类财务词的“比例分布”有多不一样（JS 散度），它比 framework_divergence 的 0/1
标准差（SD）多了什么信息，能否解释分析师盈利预测的离散度和未来股票收益。只读上游成品（graph v3 的库、category_describe 的
per_report.parquet 和 framework_divergence 的输出（只用来核对）、data/EST_COMP_TN、日行情、行业表），不调用大模型，不改其他步骤和
其他研究的输出；每次运行覆盖自己的输出文件（人工撰写的文档除外）。

口径
  每篇的分布    图非空的研报 i、大类 c：m_ic = 该篇 effect 属于 c 的边里不同 cause 的个数（只用 layer = 0 的边；同一因素连到同一类
                的几个词算 1 个、连到两个大类各算 1 个），即 category_describe 的 describe.compute 的 n_factors（直接复用）。运行时按
                edges / nodes 独立重算一遍 m_ic、要求逐篇逐类相等，并要求 m_ic ≥ 1 ⇔ D_c = 1（describe 的 mentioned，以及
                category_describe 输出的 per_report.parquet），不一致就报错退出。m_i = Σ_c m_ic；w_ic = m_ic / m_i。图为空（m_i = 0）
                的研报没有分布，不参与 JS，但计入公司期的研报数。一个 (因素, 大类) 是一个“因素-大类单位”，每篇有 m_i 个。
  JS 散度       JS(p, q) = H((p+q)/2) − (H(p) + H(q))/2，H 是以 2 为底的香农熵，0·log0 = 0，取值 [0, 1]（compute.js；运行时做单元检查）。
  分期          同 framework_divergence（import 它的 period_label 等）：半年版 half（2024H1、H2）、季度版 quarter（2024Q1–Q4）。
  公司 × 期     stock_code × 期，列出有研报的全部公司期。券商 = reports 表的 broker。
    JS_X        主指标：该期非空研报中不同券商的研报对 (i < j, broker_i ≠ broker_j) 的 JS 均值。
    JS_ALL      全部非空研报对（同券商的也算）的 JS 均值。
    JS_POOL     每家券商把该期各篇的 m_ic 相加成一个分布，券商两两之间的 JS 均值。
    定义条件    至少 MIN_BROKERS = 3 家券商有非空研报，否则 JS 类指标都记空（公司期仍列出）。
    EJS_X       置换：把该期全部非空研报的因素-大类单位汇到一起，保持每篇 m_i 不变，把大类标签不放回地随机重新分给各篇，用同样的
                不同券商研报对重算 JS 均值，重复 B = 500 次；随机数用 np.random.default_rng([SEED, 版本编号, 6 位代码, 年, 期序号])
                （SEED = 20241231，版本编号 half = 1、quarter = 2），与遍历顺序无关。JS_X_NULL = 500 次的均值，JS_X_NULLSD = 标准差
                （ddof = 1），EJS_X = JS_X − JS_X_NULL，ZJS_X = EJS_X / JS_X_NULLSD（JS_X_NULLSD ≤ 1e-12，即数值上为 0 时记空：该期
                全部单位同属一类等情形）。
    稳健性      JS_X_B5、EJS_X_B5：值同 JS_X、EJS_X，只在至少 5 家券商有非空研报的公司期上有定义。
    其他列      n_reports（全部研报数）、n_nonempty、n_brokers（非空研报的券商数）、n_pairs_x（参与 JS_X 的研报对数）、n_pairs_all、
                n_broker_pairs、units_total / units_mean / units_median（非空研报的 m_i 之和、均值、中位数）、SHARE_REV…VAL（全部
                非空研报的 m_ic 相加后的比例）；framework_divergence 口径的 P_*、SD_REV…SD_VAL、SD_MEAN（import 它的 indicators
                重算：全部研报的 D_c，图为空记 0，n ≥ 2 有定义，四舍五入到 12 位）；形成日、持有期等（它的 add_holding）。
  变量层的值不缩尾、不标准化；缩尾和标准化只在回归里做。
  (1) 描述      每个版本：JS_X 有定义的公司期上，JS_X、JS_ALL、JS_POOL、JS_X_NULL、EJS_X、ZJS_X 的描述统计（EJS_X > 0、
                ZJS_X > 1.645 的占比）；这些指标、六个 SD、ln(非空研报数)、ln(券商数)、ln(平均因素单位数)、ln(形成日总市值) 的
                Pearson、Spearman 相关矩阵（两两不缺失）；JS_X、EJS_X 对五个 SD 的 OLS R²（无固定效应 / 期固定效应，另有一档加三个
                规模变量作参考）。
  (2) 离散度    dispersion.py：data/EST_COMP_TN 中各期（同期和未来第 1–3 期）覆盖的月份文件（现为 2024-01 至 2026-06，缺文件就
                报错），读法和清洗照 src/accuracy/forecasts.py（IS_VLD == 1、样本公司、规范文件名、去掉预测值缺失、按公司 / 目标
                年度 / 券商 ORG_CL / RPT_DT / CREAT_TM / SEQ 排序），另读收入 OP_REVEN_T1..T3；覆盖全部券商。公司 f、期 t、目标
                年度 Y：发布日在期 t 内、目标年度（RPT_YR_T + k）为 Y 的预测，每家券商只留期内最新一条，至少 3 家；DISP = 样本
                标准差（ddof = 1）÷ |均值|（均值为 0 时空）。窗口 1 / 2 / 3：Y = 期所在日历年 + 0 / 1 / 2（列名 FY0、FY1、FY2）；
                净利润 PROFIT、收入 OP_REVEN 各一套：DISP_{NP,REV}_{FY0,FY1,FY2} 和券商数 N_*。未来第 h 期（h = 1、2、3；季度版
                最远 2025Q3，半年版最远 2026H1）的离散度在那一期内度量，按那一期自己的日历年定窗口。
                回归面板 = JS_X 有定义的公司期（JS_ALL、JS_POOL、EJS_X、SD_MEAN 在这些公司期上都有定义，运行时核对）；DISP（各
                时点各列）在每个版本的面板内按 1%/99% 缩尾（src.ols.winsor，同第一版：在面板内、不是在各回归的估计样本内）。
                timing：同期 DISP_t（same）、未来第 h 期 DISP_{t+h}（leadh）、未来第 h 期并控制同名的同期 DISP_t（leadh_ctrl；
                第一版的 next、next_ctrl 即 lead1、lead1_ctrl）。解释变量每次 JS_X、JS_ALL、JS_POOL、EJS_X、SD_MEAN 之一，或
                JS_X + SD_MEAN、EJS_X + SD_MEAN（都在估计样本内标准化）。设定：① 期固定效应；② ① + 控制变量；③ 期 + 行业固定
                效应 + 控制变量；④ 公司 + 期固定效应 + 控制变量；每个 timing 都跑这四档。文档里的设定 ⑤ = timing leadh_ctrl 的
                设定 ③。控制变量：ln(非空研报的券商数)、ln(平均因素单位数)、ln(形成日总市值)、ln(被解释变量所用的券商数)（未来
                时点用未来那一期的）。行业 = forecast_accuracy 的 load_industry() 的申万一级（同 category_accuracy；601059 缺失，
                含行业固定效应时不用）。src.ols.fit，按公司聚类（CR1，p 值用 t(G−1)），反复剔除固定效应单例。
  (3) 收益      完全照 framework_divergence：形成日、持有期、个股日收益、pd.qcut(值, 5, duplicates='drop')、EW / VW、H−L、
                Newey-West t（L = floor(4·(T/100)^(2/9))）、分段 H−L、各组特征。排序变量 JS_X、EJS_X、JS_ALL、JS_POOL 和稳健性的
                JS_X_B5、EJS_X_B5，分组前四舍五入到 12 位小数；分组样本 = 指标有定义且持有期内至少有 1 个日收益。framework_divergence
                的 form_groups、daily_portfolios、sort_rows 依赖它的 VARS，这里写成带参数的版本（portfolios.py，逻辑照搬），
                summarize 等直接 import；每次运行用它们重做 framework_divergence 的六个 SD（样本条件 n ≥ 2），与它的 csv 输出逐字节
                比较，结果记进 manifest。各组特征另加平均券商数、平均因素单位数、平均非空研报数。

在仓库根目录运行：
    python run.py study category_divergence                                 默认样本 hs300_full、抽取版本 v3
    python run.py study category_divergence --sample hs300_full --version v3
    python -m src.studies.category_divergence.selfcheck                     独立手算一个公司期（不经过主流程）并与输出比较
    python -m src.studies.category_divergence.doc_tables [--check]          从 tables/ 的 csv 生成文档用的表格（--check：与文档逐格核对）

输出在 output/studies/category_divergence/<样本>_<版本>/（config.study_dir）：
    company_period.parquet  两个版本合在一起（freq 区分），每个公司期一行：上面“公司 × 期”的全部列（不四舍五入）
    dispersion.parquet      每个版本 × 公司 × 期（含未来第 1–3 期）一行：DISP_*、N_*、MEAN_*、SDF_*（券商最新预测的均值、标准差）
    describe.csv            (1) 描述统计
    corr.csv                (1) 相关矩阵长表（freq、method = pearson / spearman、row、col、corr、n）
    r2.csv                  (1) JS_X、EJS_X 对五个 SD 的 R²
    reg_panel.parquet       (2) 回归面板（各时点缩尾后的 DISP（后缀 _T、_L1、_L2、_L3）和 *_RAW、控制变量、行业）
    reg_all.csv             (2) 全部系数长表：freq、Y、metric、window（1–3）、timing、horizon（0–3）、ctrl_disp_t（0 / 1）、spec、fe、
                            X、term、role、coef、se、t、p、n、n_clusters、n_singletons、r2、adj_r2
    reg_summary.csv         (2) 汇总：解释变量的系数（t 值）星号和 N，四档设定并排
    tables/                 (2) 写文档用的汇总表：reg_main.csv（单独放入一个解释变量、设定 ①–⑤ 的长表）、sign_summary.csv（各设定
                            下窗口 × 时点格子中系数正负和显著的个数）、disp_cells.csv（各窗口 × 时点离散度的样本量和描述统计）、
                            period_map.csv（各期各时点的度量期、目标年度和样本量）、sample.csv（各期样本，三个 JS 指标的有定义
                            范围）、overview.csv（研报数、预测文件月份、预测各列的非缺失占比等）
    五大类连接分布分歧度与盈利预测离散度.md   人工撰写的文档（运行时不写、不改；其中的表用 doc_tables.py 生成）
    daily_portfolios.parquet、portfolio_summary.csv、subperiod_hl.csv、groups.csv   (3) 列同 framework_divergence（groups 另有
                            mean_n_brokers、mean_units、mean_n_nonempty）
    manifest.json           样本、版本、篇数、各期样本数、核对结果（m_ic、JS 单元检查、复现 framework_divergence）、生成时间
"""
STUDY = 'category_divergence'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'
RET_VARS = ['JS_X', 'EJS_X', 'JS_ALL', 'JS_POOL', 'JS_X_B5', 'EJS_X_B5']
EXTRA = {'mean_n_brokers': 'n_brokers', 'mean_units': 'units_mean', 'mean_n_nonempty': 'n_nonempty'}


def add_args(ap):
    ap.description = ('五大类连接分布的分歧度：公司 × 期的研报间 JS 散度（含置换修正），与 0/1 标准差的比较、与同期和未来第 1–3 期'
                      '盈利预测离散度（三个窗口）的回归、按它分五组的未来收益')
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}；样本见 python run.py sample')
    ap.add_argument('--version', default=DEFAULT_VERSION,
                    help=f'抽取版本，默认 {DEFAULT_VERSION}（要有财务词大类，目前只有 v3）')


def run(args):
    import time

    import pandas as pd

    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_divergence import analysis, compute, dispersion, portfolios
    from src.studies.framework_divergence import compute as fd
    samples.spec(args.sample)
    version_spec(args.version)
    out = study_dir(STUDY, args.sample, args.version)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    js_checks = compute.js_selftest()
    print('JS 单元检查通过：\n  ' + '\n  '.join(js_checks))
    cp, rets, cal, x, info = compute.build(args.sample, args.version)
    print(f'指标（含 {compute.B} 次置换）完成（{time.perf_counter() - t0:.1f} 秒）；m_ic 核对：{info}')

    rep = portfolios.replicate_fd(args.sample, args.version, rets, cal)
    print(f'用带参数的分组函数复现 framework_divergence：{rep}')
    daily, summary, sub, groups, counts = portfolios.run_all(cp, rets, cal, RET_VARS, extra=EXTRA)

    codes = sorted(set(cp.stock_code.str[:6]))
    plist = {f: sorted({dispersion.lead_period(p, h) for p in cp[cp.freq == f].period for h in analysis.HORIZONS})
             for f in compute.FREQS}  # 同期和未来第 1–3 期
    disp, dinfo = dispersion.dispersion(codes, plist)
    desc = analysis.describe_stats(cp)
    corr = analysis.correlations(cp)
    r2 = analysis.r2_table(cp)
    P = analysis.panel(cp, disp)
    t1 = time.perf_counter()
    reg = analysis.regressions(P)
    print(f'回归 {len(reg)} 行（{time.perf_counter() - t1:.1f} 秒）')
    rsum = analysis.reg_summary(reg)
    tabs = analysis.doc_tables(cp, P, reg, info, dinfo)

    kw = portfolios.CSV_KW
    cp.to_parquet(out / 'company_period.parquet', index=False)
    disp.to_parquet(out / 'dispersion.parquet', index=False)
    desc.to_csv(out / 'describe.csv', **kw)
    corr.to_csv(out / 'corr.csv', **kw)
    r2.to_csv(out / 'r2.csv', **kw)
    P.to_parquet(out / 'reg_panel.parquet', index=False)
    reg.to_csv(out / 'reg_all.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    rsum.to_csv(out / 'reg_summary.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    daily.to_parquet(out / 'daily_portfolios.parquet', index=False)
    summary.to_csv(out / 'portfolio_summary.csv', **kw)
    sub.to_csv(out / 'subperiod_hl.csv', **kw)
    groups.to_csv(out / 'groups.csv', **kw)
    (out / 'tables').mkdir(exist_ok=True)
    for name, t in tabs.items():
        t.to_csv(out / 'tables' / name, index=False, encoding='utf-8-sig', lineterminator='\n')

    per = []
    for f in compute.FREQS:
        for p in sorted(cp[cp.freq == f].period.unique()):
            c = cp[(cp.freq == f) & (cp.period == p)]
            per.append(dict(freq=f, period=p, n_company_periods=len(c), n_with_nonempty=int((c.n_nonempty > 0).sum()),
                            n_defined_b3=int(c.JS_X.notna().sum()), n_defined_b5=int(c.JS_X_B5.notna().sum()),
                            n_sd_defined=int(c.SD_MEAN.notna().sum()), n_zjs_missing=int((c.JS_X.notna() & c.ZJS_X.isna()).sum())))
    lags = {f'{f}_full': sorted(int(v) for v in summary[summary.freq == f].nw_lag.dropna().unique()) for f in compute.FREQS}
    lags |= {f'{f}_subperiod': sorted(int(v) for v in sub[sub.freq == f].nw_lag.dropna().unique()) for f in compute.FREQS}
    samples.write_manifest(out, study=STUDY, sample=args.sample, version=args.version, **info, js_selftest=js_checks,
                           min_brokers=compute.MIN_BROKERS, min_brokers_robust=compute.MIN_BROKERS_ROBUST, n_perm=compute.B,
                           seed=compute.SEED, periods=per, group_counts=counts, replicate_framework_divergence=rep,
                           dispersion=dinfo, n_reg_rows=len(reg), return_variables=RET_VARS, nw_lags=lags,
                           annual_days=fd.ANNUAL_DAYS)

    print(f'样本 {args.sample}，抽取版本 {args.version}：研报 {info["n_reports"]} 篇（图非空 {info["n_nonempty"]} 篇）')
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print('\n[各期公司期数、JS 有定义的个数]\n' + pd.DataFrame(per).to_string(index=False))
        print('\n[描述统计]\n' + desc.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
        print('\n[R²]\n' + r2.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
        m = summary[summary.group == fd.HL]
        print('\n[H-L 整段日度序列]\n' + m[['freq', 'variable', 'weighting', 'T', 'mean_daily_pct', 'annualized_pct', 'nw_t', 'p',
                                            'nw_lag']].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(f'\n输出在 {out}（{time.perf_counter() - t0:.1f} 秒）')
