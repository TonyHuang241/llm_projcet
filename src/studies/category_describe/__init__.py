"""专题研究 category_describe：五大类财务词的描述统计——提到各大类的研报占比、各大类的词连到的影响因素个数、同时提到几个大类的
研报占比、公司每半年各类逻辑结构有无的标准差（独立的检查工具）。

只读 graph 的成品（src/graph/load.py 的 read_table 读抽取版本 v3 的 nodes、edges、reports 三张表）和 v3 的财务词清单
（src/graph/v3/rules.py 的 read_seed_categories），不调用大模型，不被其他步骤调用，也不改其他步骤的输出；可以反复运行，
每次覆盖自己的输出目录。

口径
  大类          src/graph/v3/seed_terms.txt 的五大类，顺序照清单：收入、成本与毛利、费用、盈利与业绩、公司估值（表和图都按这个顺序）。
                nodes 表的 category 列和 read_seed_categories() 的“词 → 大类”映射核对一次，不一致（或有清单外的种子词）就报错退出。
  研报范围      样本在该版本库里的全部研报（reports 表，hs300_full 为 17,748 篇），包括图为空的研报；
                库里研报数少于样本清单时照常统计并在屏幕上提示。另数出图非空（edges 表里至少 1 条边）的研报数，写进页面和 manifest。
  因素个数      每篇研报、每个大类 c 的影响因素个数 n_factors：该篇 effect 属于大类 c 的边（effect 的大类取同篇的种子节点
                (report_id, node=effect) 的 category）中不同 cause 的个数。同一个因素连到同一大类的几个词只算 1 个，连到两个大类就
                各算 1 个；cause 本身是财务词（如“收入”→“利润”）时也照常算一个因素。只用 layer = 0 的边（目前全是 0，留着是为
                以后加深时口径不变）。
  提到          某篇研报“提到”大类 c：抽取出的图里该类的财务词至少连到 1 个影响因素，即 n_factors ≥ 1（该类的财务词节点有入边）。
  统计一        每类提到的研报数和占比，分母是研报范围的全部研报。
  统计二        提到该类的研报的因素个数：每类一张分布直方图，按整数分组（1–10 各一组，11 个及以上合并为“≥11”），纵轴是占该类
                提到篇数的比例；五张图横轴、纵轴刻度相同，竖线标平均数。另给平均、中位数、Q1、Q3、最大值（分位数用 pandas quantile
                默认的线性插值）。
  统计三        任意两类的组合（C(5,2) = 10 个）和任意三类的组合（C(5,3) = 10 个）各有多少篇研报同时提到组合里的每一类（用
                per_report 的 mentioned 矩阵算）；只要都提到即可，不排除还提到其他类。分母同统计一，是研报范围的全部研报。
                两类、三类组合各一张横向柱状图，图内按占比从高到低排；组合名的各类按清单顺序，用“ + ”连接；两张图横轴刻度相同。
  统计四        公司（stock_code，输出带公司名 company）× 半年（reports 表的 date：1–6 月为 H1、7–12 月为 H2，标签如“2024H1”）。
                D_c：每篇研报、每个大类 c 记 0/1，提到（同上，n_factors ≥ 1）记 1，图为空的研报五类都记 0，也算进序列。
                P_c 是公司半年内 D_c 的均值（只放在文件里）；SD_c 是公司半年内全部研报 D_c 序列的样本标准差（ddof = 1，同 pandas std
                默认、Stata 的 sd），五类分别为 SD_REV、SD_COST、SD_EXP、SD_EARN、SD_VAL；SD_MEAN 是这五个的算术平均。
                SD 只在研报数 n ≥ 2 的公司半年上有定义，n = 1 的公司半年在文件里列出、SD 记为空，不进图和统计表（页面写出纳入、
                剔除的个数）。实现上按 0/1 序列的公式 sqrt(k(n-k)/(n(n-1)))（k 为 1 的个数）算，全同时恰好为 0，并与 pandas std 核对。
                页面：六个指标各一张分布直方图（上下排列，横轴、纵轴刻度相同）：第一根柱是恰好等于 0 的公司半年，其余按 (0, 0.05]、
                (0.05, 0.10]、…、(0.70, 0.75] 每 0.05 一组（n = 2 时 SD 可达 0.7071）；纵轴是占该指标公司半年数的比例；竖线标平均数。
                图下是六个指标的统计表（n、平均、标准差、最小、P25、中位数、P75、最大、等于 0 的比例；分位数用 pandas quantile 默认算法）。

在仓库根目录运行：
    python run.py study category_describe                                 默认样本 hs300_full、抽取版本 v3
    python run.py study category_describe --sample hs300_full --version v3

输出在 output/studies/category_describe/<样本>_<版本>/（config.study_dir）：
    描述统计.html      自包含的静态页面（内联 SVG，不引用外部资源）：统计一的占比柱状图，统计二的五个分布直方图和小表，
                       统计三的两类组合、三类组合两张横向柱状图
    summary.csv        每类一行：order、category、n_reports（分母）、n_mentioned、share_mentioned、mean、median、q1、q3、max
                       （以上五个在提到该类的研报上算）
    frequency.csv      直方图的数据，每类 11 行：category、n_factors（1–10 和“≥11”）、n_reports、share（占该类提到篇数的比例）
    combinations.csv   统计三，每个组合一行：k（2 或 3）、combo（如“收入 + 成本与毛利”）、n_reports、share（占全部研报的比例）；
                       按 k 分组，组内按 share 降序
    company_half.parquet 统计四，每个公司半年一行（n = 1 的也列出，SD 记为空）：stock_code、company、half、n_reports、
    company_half.csv   P_REV、P_COST、P_EXP、P_EARN、P_VAL（各类 D_c 的均值）、SD_REV、SD_COST、SD_EXP、SD_EARN、SD_VAL、SD_MEAN；
                       csv 与 parquet 内容相同（utf-8-sig）
    company_half_summary.csv 统计四的六个指标各一行（只用 n ≥ 2 的公司半年）：variable、label、n、mean、sd（ddof = 1）、min、
                       p25、p50、p75、max、share_zero（等于 0 的比例）
    per_report.parquet 每篇研报 × 每个大类一行：report_id、category、mentioned（= n_factors ≥ 1）、n_factors（没提到的也列出：
                       mentioned 为假、n_factors 为 0）
    manifest.json      样本、版本、篇数、图非空的篇数、生成时间（src/samples 的 write_manifest）
"""
STUDY = 'category_describe'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = ('五大类财务词的描述统计：提到各大类的研报占比、各大类的词连到的影响因素个数、同时提到几个大类的研报占比、'
                      '公司每半年各类逻辑结构有无的标准差（独立的检查工具，只读成品）')
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}；样本见 python run.py sample')
    ap.add_argument('--version', default=DEFAULT_VERSION,
                    help=f'抽取版本，默认 {DEFAULT_VERSION}（样本的全部研报都取自它；要有 nodes 表和财务词大类，目前只有 v3）')


def run(args):
    import time

    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_describe import describe
    samples.spec(args.sample)
    version_spec(args.version)
    out = study_dir(STUDY, args.sample, args.version)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    cats, per, summary, freq, n_nonempty = describe.compute(args.sample, args.version)
    n_reports, n_sample = int(summary.n_reports.iloc[0]), len(samples.read(args.sample))
    print(f'样本 {args.sample}，抽取版本 {args.version}：库中研报 {n_reports} 篇（样本清单 {n_sample} 篇），图非空 {n_nonempty} 篇')
    if n_reports < n_sample:
        print(f'  注意：样本里还有 {n_sample - n_reports} 篇在 {args.version} 的库里没有结果，不在分母里')

    combos = describe.combinations(per, cats)
    ch, sm = describe.company_half(args.sample, args.version, per, cats)
    generated = time.strftime('%Y-%m-%d %H:%M:%S')
    per.to_parquet(out / 'per_report.parquet', index=False)
    summary.to_csv(out / 'summary.csv', index=False, encoding='utf-8-sig', float_format='%.6f', lineterminator='\n')
    freq.to_csv(out / 'frequency.csv', index=False, encoding='utf-8-sig', float_format='%.6f', lineterminator='\n')
    combos.to_csv(out / 'combinations.csv', index=False, encoding='utf-8-sig', float_format='%.6f', lineterminator='\n')
    ch.to_parquet(out / 'company_half.parquet', index=False)
    ch.to_csv(out / 'company_half.csv', index=False, encoding='utf-8-sig', float_format='%.6f', lineterminator='\n')
    sm.to_csv(out / 'company_half_summary.csv', index=False, encoding='utf-8-sig', float_format='%.6f', lineterminator='\n')
    html = describe.page(summary, freq, combos, ch, sm, args.sample, args.version, n_reports, n_nonempty, generated)
    (out / '描述统计.html').write_text(html, encoding='utf-8')
    samples.write_manifest(out, study=STUDY, sample=args.sample, version=args.version, n_reports=n_reports,
                           n_nonempty=n_nonempty, n_sample=n_sample, categories=list(cats))

    show = summary.drop(columns=['order', 'n_reports'])
    import pandas as pd
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print('\n' + show.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
        hist = freq.pivot(index='category', columns='n_factors', values='share').loc[list(cats), list(dict.fromkeys(freq.n_factors))]
        print('\n[直方图：各因素个数占该类提到篇数的比例，%]\n' + (hist * 100).to_string(float_format=lambda v: f'{v:.1f}'))
        print(f'\n[同时提到组合里每一类的研报，占全部 {n_reports} 篇的比例]\n'
              + combos.to_string(index=False, formatters={'share': lambda v: f'{v:.1%}'}))
        ok = ch[ch.n_reports >= 2]
        print(f'\n[统计四：公司半年 {len(ch)} 个（{"、".join(sorted(ch.half.unique()))}），纳入 n ≥ 2 的 {len(ok)} 个、'
              f'{ok.stock_code.nunique()} 家公司，剔除 n = 1 的 {len(ch) - len(ok)} 个]\n'
              + sm.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print(f'\n输出在 {out}（{time.perf_counter() - t0:.1f} 秒）')
