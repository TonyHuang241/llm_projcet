"""专题研究 framework_divergence：分析师逻辑框架分歧度与未来股票收益。

同一家公司同一期的各篇研报里，某一类财务词有没有逻辑链（D_c）是否一致，用 0/1 序列的样本标准差度量“逻辑框架分歧度”，
在每期结束时按它给股票分五组，组合成分在持有期内固定，用组合的日收益序列比较各组和多空组合的收益（Fama and French 1992/1993
式的分组组合，Newey and West 1987/1994 的 t 值）。只做分组看收益，不做回归、风险调整或信息系数。只读上游成品（graph v3 的库、
日行情），不调用大模型，不改其他步骤和其他研究的输出；每次运行覆盖自己的输出目录（文档除外，文档人工撰写）。

口径
  D_c           每篇研报、每个大类 c 记 0/1：抽取出的图里该类的财务词至少连到 1 个影响因素记 1（category_describe 的“提到”），
                图为空的研报五类都记 0，也算进序列。用 category_describe 的计算函数（describe.compute）重算，并与它输出的
                per_report.parquet 核对（不一致只在屏幕上提示，不退出）。五类依次为 REV（收入）、COST（成本与毛利）、EXP（费用）、
                EARN（盈利与业绩）、VAL（公司估值），变量名取 describe.CAT_SUFFIX。
  分期          按 reports 表的 date 分期，两个版本：半年版（freq = half，1–6 月为 H1、7–12 月为 H2，标签如“2024H1”）、季度版
                （freq = quarter，标签如“2024Q1”）。研报都在 2024 年，半年版 2 期、季度版 4 期。
  分歧度        公司（stock_code）× 期：n_reports = 该期研报数；P_c = 该期 D_c 的均值；SD_c = 该期全部研报 D_c 序列的样本标准差
                （ddof = 1，按 0/1 序列的公式 sqrt(k(n−k)/(n(n−1)))，k 为 1 的个数，等于 sqrt(n/(n−1)·p(1−p))），五类为 SD_REV、
                SD_COST、SD_EXP、SD_EARN、SD_VAL；SD_MEAN 是五个的算术平均。SD 只在 n ≥ 2 的公司期上有定义，n = 1 的列出、SD 记空
                （规则同 category_describe 的统计四）。五个 SD 各自四舍五入到 12 位小数；SD_MEAN 用四舍五入前的五个值求平均、再四舍五入
                到 12 位小数（先四舍五入再平均时，不同组合的舍入误差会让数学上相等的 SD_MEAN 在第 12 位上差 1）；分组和全部输出都用
                这些值（SD 先四舍五入到 12 位小数再分组，使数学上相等、浮点数末位不同的并列值落在同一组）。
                半年版与 category_describe 的 company_half.parquet 逐行核对：两边的 SD 都四舍五入到 12 位后要求完全相等，其余列直接要求
                完全相等，不一致就报错退出。
  行情          data/market_data/daily_stock_data.parquet，经 src/accuracy/controls.py 的 load_daily 读（只留沪深 A 股，代码 0、3、6
                开头；traded = 非停牌、收盘价 > 0、总市值非缺失且 > 0，即“未停牌”）。close 是后复权收盘价（= 不复权价 × adj_factor；
                核实见文档），直接用 close。交易日历 = 日行情里沪深 A 股出现过的全部日期。研报的 stock_code 取前 6 位对应行情的 code。
  个股日收益    controls.daily_returns：在未停牌交易日上 r = 当日 close ÷ 同一股票上一个未停牌交易日的 close − 1。停牌日没有收益；
                复牌日相对停牌前最后一个收盘价计算；持有期第一天相对形成日（或之前最后一个未停牌日）的收盘价计算；不再交易的股票
                （如海通证券 2025-02-05 以后）从那天起没有收益。mk_lag = 上一个未停牌交易日的总市值 mkcap。
  形成日        每期结束日（6-30、12-31 或季末）当天或之前最后一个交易日（日历上）。
  持有期        形成日之后的第一个交易日到下一期结束日当天或之前最后一个交易日。半年版：2024H1 → 2024H2、2024H2 → 2025H1；季度版：
                2024Q1–Q4 依次 → 2024Q2、Q3、Q4、2025Q1。各持有期首尾相接：半年版 2024-07-01 至 2025-06-30，季度版 2024-04-01 至
                2025-03-31。
  分组样本      该期指标有定义（n ≥ 2）且持有期内至少有 1 个日收益的股票（n_hold_days > 0）；每个版本 × 指标 × 期各自分组。
  分组          pd.qcut(指标值, 5, labels=False, duplicates='drop')，指标值是四舍五入到 12 位小数后的 SD：并列值不拆开，分位点重合时
                组数少于 5，按实际非空组数报告；从低到高记 G1 … Gk（k 为实际组数），最高组即 Gk。组合成分在持有期内固定，下一个形成日
                重新分组。
  组合日收益    每个交易日，组内当天有收益的股票：等权 EW = 简单平均；市值加权 VW = 以 mk_lag 为权重、归一化到当天有收益的股票上的
                加权平均；同时记当天参与计算的股票数 n_stocks。多空 H-L = 当天最高组（当期实际最高组）− G1，EW、VW 各一条
                （n_stocks 为两组之和）。各持有期的日序列首尾相接成一条连续的日度序列。
  统计          每个 freq × variable × weighting × group（G1…G5、H-L）：日均收益（%）、年化 = 日均 × 242、Newey-West t（Bartlett 核，
                S = γ0 + 2·Σ_{l=1..L}(1 − l/(L+1))·γl，γl 分母为 T；L = floor(4·(T/100)^(2/9))，Newey and West 1994），p 值用正态
                近似（双侧，math.erfc；没有 scipy）。组数各期不同时，G5 等只在有该组的持有期上有日收益，T 较短。分段：每个持有期
                单独算 H-L 的日均收益和 NW t（L 按该段的 T 取）。不做 CAPM、Fama-French 等风险调整（没有无风险利率和因子数据）。
  各组特征      每期每组的股票数、指标均值、平均研报数、平均总市值（形成日或之前最后一个未停牌日的 mkcap，亿元），另有跨期简单平均。

在仓库根目录运行：
    python run.py study framework_divergence                                 默认样本 hs300_full、抽取版本 v3
    python run.py study framework_divergence --sample hs300_full --version v3

输出在 output/studies/framework_divergence/<样本>_<版本>/（config.study_dir）：
    company_period.parquet  两个版本合在一起（列 freq = half / quarter），每个公司期一行：freq、stock_code、company、period、
                            n_reports、P_REV…P_VAL、SD_REV…SD_VAL、SD_MEAN、form_date（形成日）、price_date_form（形成日或之前最后
                            一个未停牌日）、mkcap_form（该日总市值，元）、hold_period（持有期标签）、hold_start、hold_end（持有期起止
                            交易日）、n_hold_days（持有期内有日收益的天数）。不含买入持有收益。
    daily_portfolios.parquet 每个 date × freq × variable × weighting（EW / VW）× group（G1…G5、H-L）一行：period（形成期）、ret
                            （小数）、n_stocks
    portfolio_summary.csv   每个 freq × variable × weighting × group 一行：T、start、end、mean_daily_pct、annualized_pct、nw_t、p、
                            nw_lag、mean_n_stocks（有收益的日子里参与计算的平均股票数）
    subperiod_hl.csv        每个 freq × variable × weighting × 持有期一行的 H-L：period（形成期）、hold_period、start、end、T、
                            mean_daily_pct、annualized_pct、nw_t、p、nw_lag、mean_n_stocks
    groups.csv              每个版本 × 指标 × 期 × 组一行：freq、variable、period、hold_period、n_groups、group（G1…）、n_stocks、
                            mean_value、mean_n_reports、mean_mkcap_yi（亿元）、n_periods；另有 period = mean 的跨期均值行
                            （n_periods 为该组出现的期数）
    manifest.json           样本、版本、研报篇数、各版本各期的形成日、持有期、公司数、分组样本数、剔除数、NW 滞后阶数、生成时间
    分析师逻辑框架分歧度与未来股票收益.md   文档（人工撰写，数字取自上面的输出）
"""
STUDY = 'framework_divergence'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'
DOC = '分析师逻辑框架分歧度与未来股票收益.md'


def add_args(ap):
    ap.description = ('分析师逻辑框架分歧度与未来股票收益：公司 × 期的五类逻辑链有无的标准差，按它分五组，'
                      '用组合的日收益序列比较各组和多空组合（Newey-West t）')
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}；样本见 python run.py sample')
    ap.add_argument('--version', default=DEFAULT_VERSION,
                    help=f'抽取版本，默认 {DEFAULT_VERSION}（要有财务词大类，目前只有 v3）')


def run(args):
    import time

    import pandas as pd

    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.framework_divergence import compute
    samples.spec(args.sample)
    version_spec(args.version)
    out = study_dir(STUDY, args.sample, args.version)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    cp, rets, cal, info = compute.build(args.sample, args.version)
    members, groups, counts = compute.form_groups(cp)
    daily = compute.daily_portfolios(cp, members, rets, cal)
    summary, sub = compute.summarize(daily)

    for old in ('spreads.csv',):  # 旧版（买入持有收益）的输出，已被 portfolio_summary.csv 和 subperiod_hl.csv 取代
        (out / old).unlink(missing_ok=True)
    cp.to_parquet(out / 'company_period.parquet', index=False)
    daily.to_parquet(out / 'daily_portfolios.parquet', index=False)
    kw = dict(index=False, encoding='utf-8-sig', float_format='%.6f', lineterminator='\n')
    summary.to_csv(out / 'portfolio_summary.csv', **kw)
    sub.to_csv(out / 'subperiod_hl.csv', **kw)
    groups.to_csv(out / 'groups.csv', **kw)
    lags = {f'{f}_full': sorted(int(x) for x in summary[summary.freq == f].nw_lag.dropna().unique()) for f in compute.FREQS}
    lags |= {f'{f}_subperiod': sorted(int(x) for x in sub[sub.freq == f].nw_lag.dropna().unique()) for f in compute.FREQS}
    samples.write_manifest(out, study=STUDY, sample=args.sample, version=args.version, **info, periods=counts,
                           variables=compute.VARS, annual_days=compute.ANNUAL_DAYS, nw_lags=lags, doc=DOC)

    print(f'样本 {args.sample}，抽取版本 {args.version}：研报 {info["n_reports"]} 篇')
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print('\n[各期公司数、分组样本数、剔除数]\n' + pd.DataFrame(counts).to_string(index=False))
        m = summary[summary.group == compute.HL]
        print('\n[H-L 整段日度序列]\n' + m[['freq', 'variable', 'weighting', 'T', 'mean_daily_pct', 'annualized_pct', 'nw_t', 'p',
                                            'nw_lag']].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print(f'\n输出在 {out}（{time.perf_counter() - t0:.1f} 秒）')
