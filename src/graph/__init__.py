"""步骤 graph：研报概念有向无环图抽取。选抽取版本、选这次要处理的研报，再分发到版本包（src/graph/<版本>/extract.py）。

两个概念（详见 README 和 src/samples/__init__.py；文本版本是 text 步骤的概念，见 src/text/__init__.py）：
  抽取版本（version）  一套抽取规则 = 版本包里的抽取代码 + 提示词 + 规则参数（每块字数、ARCHIVE_VERSION）。每个版本一个库
                       output/graph/<版本>/，同一版本下每篇研报的逻辑结构只存一份；补充抽取、重新抽取都往同一个库里加或改。
                       只有明确要开新版本时才把版本包整个复制成新的一套（见 README 的“开新版本”），平时直接改当前版本的代码。
                       版本包的 TEXT_VERSION 声明读哪个文本版本的段落表和元数据表（src/text/load.py 按约定读，graph 不再筛文本）。
  样本（sample）       分析用哪些研报：一张“研报 ID → 取自哪个版本的库”的清单（src/samples/<样本>.csv），不存逻辑结构。

库的全集是全部能识别公司的个股研报（src/graph/store.py 的 in_library）。一次运行只处理：--sample 给的样本里取自该版本的研报
（样本的主版本照清单；给的是别的版本时样本的全部研报，见 src/samples 的 assignment；其中在本版本读的文本版本下没有正文
或认不出公司的研报跳过，在日志里说明），或 --report-ids 给的几篇；其中缺有效存档的才调用大模型，其余只读存档。
写输出时写库里全部有有效存档的研报，所以补抽新样本时已有的研报原样保留、不重复存。
不给 --sample 也不给 --report-ids 时不抽取，只用存档重写库的输出。

库的布局：最外层的 概念DAG.html 是入口（双击打开），结果数据在 data/，大模型调用缓存、各篇存档和进度日志在 cache/；
中断后重新运行接着跑。下游读结果用 src/graph/load.py（按样本读）。抽完后可以再跑 python run.py unify 统一概念名称。

在仓库根目录运行：
    python run.py graph --sample hs300_full --dry-run   统计要处理的研报、已有存档和待抽的篇数、块数，不调用大模型
    python run.py graph --sample hs300_full             补抽样本里缺存档的研报（默认版本 v1），结果并入 output/graph/v1/
    python run.py graph --report-ids <研报ID>           只处理这一篇（逗号分隔可以给几篇），结果并入同一个库
    python run.py graph --sample hs300_full --limit 20  在要处理的研报里按种子随机抽 20 篇先试（--seed 换种子；同一个种子下嵌套）
    python run.py graph --archived-only                 只用已有存档重写库的输出、不调用大模型（带 --sample 时缺存档的也不抽）
    python run.py graph --report-ids <ID> --chunk-chars 3000   换每块字数的试跑：其余研报的存档会对不上，所以只在日志里
                                                        报告这几篇的结果，不存档、不写输出
    python run.py graph --version v2 --sample hs300_full   用版本 v2 的规则（按片段抽因果逻辑链，不分块）把样本的全部研报
                                                        抽进 output/graph/v2/
    python run.py graph --version v3 --sample hs300_long5000 --limit 10   用版本 v3 的规则（反向查找逻辑链，读 v4 句子表）
                                                        随机抽 10 篇试跑，结果并入 output/graph/v3/
    python run.py graph --version v3 --report-ids <ID> --retry-failed   v3 里最终失败的调用记为“未完成”、研报照常存档，
                                                        重跑默认不重试；加这个开关才把这几篇里未完成的调用重新问一遍
    python run.py graph --version v3 --sample hs300_full --workers 100   v3 默认动态并发：从 20 起每 60 秒评估一次，正常加 10、
                                                        明显降速减半，--workers 是上限；日志里“并发调整：”开头的行记每次的依据
    python run.py graph --version v3 --sample hs300_full --workers 100 --no-adaptive   固定并发 100（原来的做法）
    python run.py graph --fresh --yes                   清空库里的结果和全部存档（调用缓存保留）；不加 --yes 只报错说明后果
"""
import importlib
import inspect

from src.config import DEFAULT_VERSION, graph_dir

# 抽取版本登记表：package 是版本包（None 表示只有数据、没有对应代码）；readonly 的版本不能再往库里抽取或统一名称；
# graph=False 表示库里还没有概念表和边表（没有建图），measure、unify 和读图的研究不能用（不写时为 True）
VERSIONS = {
    'v1': dict(package='src.graph.v1', readonly=False,
               desc='现行规则：每块 5000 字，src/graph/v1/ 的代码和提示词；库里是全部公司的深度报告（重构前的 deep 运行）'),
    'v0': dict(package=None, readonly=True,
               desc='早期试跑（2026-11-19，重构前的 pilot 运行，7 家公司 65 篇）：每块 2500 字、重构前的代码，'
                    '代码在 git 标签 pre-cleanup 里，现在已不能完全复现；只读，不再往里抽'),
    'v2': dict(package='src.graph.v2', readonly=False, graph=False,
               desc='试验中：读文本版本 v2 的片段表，每个片段（一串连续的含因果词的段落，带前一段末尾两句作上文）调用一次大模型'
                    '抽因果逻辑链 A → B，'
                    'src/graph/v2/ 的代码和提示词；库里只有逻辑链（chains / segments / reports.parquet），还没有统一节点、建图'),
    'v3': dict(package='src.graph.v3', readonly=False, graph=False,
               desc='试验中：反向查找逻辑链（反向查找实验第八轮移植）：读文本版本 v4 的句子表，从财务种子词（五大类 25 个词：收入、'
                    '成本与毛利、费用、盈利与业绩、公司估值；按具体的词提问，大类只写进节点表的 category 列供展示）出发，对含目标词且含'
                    '逻辑词的每个（目标词, 句子）调用一次大模型取影响因素（提问时带上目标句的前后各一句，各自超过 600 字的截短；'
                    '因素可以出自目标句或前后句，边证据的 factor_sent_id、factor_sentence 记下出自哪一句；模型名和思考强度取自 .env，'
                    '只用于新发的请求：不同模型的结果混用，已做完的研报不管哪个模型做的都算数，调用缓存里同一输入一律取最先出现的那条回复（不管哪个模型的），'
                    'calls、reports 表的 model、reasoning_effort 列记下回复出自哪个模型），'
                    '再把因素当目标词广度优先往回追；往回找几层由版本包的 '
                    'DEPTH 决定（现在是 1：只问财务种子词，找到的因素记成节点和边、不再往回问；改大后重跑同一条命令即在已有结果上'
                    '加深，问过的调用走缓存），每篇最多 3000 次调用；最终失败的调用记为未完成（不产生边），研报照常存档'
                    '（一篇超过 3 次才整篇失败），加 --retry-failed 重试；并发默认动态调整（从 20 起每 60 秒评估一次，正常且用满'
                    '加 10、明显降速减半，--workers 是上限；--no-adaptive 固定并发），不影响抽取结果；'
                    'src/graph/v3/ 的代码、提示词和清单；库里只有边证据、节点、调用表（edges / nodes / calls / reports.parquet），'
                    '还没有删环、建图'),
}


def version_spec(version):
    if version not in VERSIONS:
        raise SystemExit(f'没有抽取版本 {version}；已登记：{"、".join(VERSIONS)}（src/graph/__init__.py 的 VERSIONS）')
    return VERSIONS[version]


def require_graph(version, action):
    """库里要有概念表和边表（建了图）才能做的事（measure、unify、读图的研究）：版本登记了 graph=False 时报错说明。"""
    s = version_spec(version)
    if s.get('graph', True) is False:
        raise SystemExit(f'抽取版本 {version} 的库目前只有逻辑链（data/chains.parquet 等），还没有统一节点、建图，没有概念表和边表，'
                         f'所以不能{action}；measure、unify 和各项研究要等这个版本加上建图之后才能用')


def version_module(version, name, action):
    """版本包里的模块（extract、unify）；只读或没有代码的版本报错说明。"""
    s = version_spec(version)
    if s['readonly'] or s['package'] is None:
        raise SystemExit(f'抽取版本 {version} 是只读的，不能{action}：{s["desc"]}')
    return importlib.import_module(f'{s["package"]}.{name}')


def add_args(ap):
    ap.description = ('研报概念有向无环图抽取：选抽取版本（库 output/graph/<版本>/）和这次要处理的研报（--sample 或 --report-ids），'
                      '缺存档的才调用大模型，其余只读存档，输出写库里全部有有效存档的研报；两个都不给时只用存档重写输出')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本（{"、".join(VERSIONS)}），默认 {DEFAULT_VERSION}')
    ap.add_argument('--sample', default=None,
                    help='处理这个样本里取自该版本的研报（样本见 python run.py sample）；版本不是样本的主版本时处理样本的全部研报')
    ap.add_argument('--report-ids', default=None, help='只处理这几篇研报（report_id，逗号分隔，要在库的全集里）；不能和 --sample 同时给')
    ap.add_argument('--limit', type=int, default=None, help='在要处理的研报里按种子随机抽多少篇试跑')
    ap.add_argument('--seed', type=int, default=0, help='随机抽样的种子，默认 0')
    ap.add_argument('--workers', type=int, default=None,
                    help='并发上限（动态并发时）或固定并发（--no-adaptive 时）：同时在途的大模型调用数；默认用版本包里的 WORKERS'
                         '（v1 是 100）；v3 默认取 .env 的 CONCURRENCY（没有时 100）。v1、v2 没有动态并发，就是固定并发')
    ap.add_argument('--chunk-chars', type=int, default=None,
                    help='覆盖版本的每块字数（v1 是 5000；v2 不分块，不能给）：库里其余研报的存档会对不上，所以自动改成试跑，不存档、不写输出')
    ap.add_argument('--fresh', action='store_true', help='先清空库里的结果和全部存档（调用缓存保留）；要同时给 --yes')
    ap.add_argument('--yes', action='store_true', help='确认 --fresh')
    ap.add_argument('--dry-run', action='store_true', help='只统计要处理的研报、已有存档和待抽的篇数、块数，不调用大模型')
    ap.add_argument('--archived-only', action='store_true', help='只用已有存档写输出、不调用大模型，没有存档的研报这次不进输出')
    ap.add_argument('--retry-failed', action='store_true',
                    help='（只有 v3）这次要处理的研报里有未完成调用（n_failed_calls > 0）的重新走一遍：已成功的调用走缓存，'
                         '只有未完成的是新请求；默认不重试，直接读存档')
    ap.add_argument('--no-adaptive', action='store_true',
                    help='（只有 v3）不动态调整并发，固定用 --workers 的值（原来的做法）；默认从 20 起每 60 秒评估一次、'
                         '正常加 10、明显降速减半，上限是 --workers')


def run(args):
    from src import samples
    extract = version_module(args.version, 'extract', '抽取')
    pkg = importlib.import_module(VERSIONS[args.version]['package'])
    if args.chunk_chars is not None and not hasattr(pkg, 'CHUNK_CHARS'):
        raise SystemExit(f'抽取版本 {args.version} 不分块（版本包里没有 CHUNK_CHARS），不能给 --chunk-chars')
    if args.sample and args.report_ids:
        raise SystemExit('--sample 和 --report-ids 只能给一个')
    if args.fresh and not args.dry_run and not args.yes:
        raise SystemExit(f'--fresh 会删掉 {graph_dir(args.version)} 下的 data/ 和 cache/reports/（库里全部研报的存档；'
                         '调用缓存保留，重抽不花钱但很慢），所有用到这个版本的样本都要重抽才能恢复。确定的话同时给 --yes')
    if args.sample:
        from src.graph.store import in_library
        from src.text.load import select_reports
        t, _ = samples.assignment(args.sample, args.version)
        targets = list(t.report_id[t.version == args.version])
        note = f'；样本 {args.sample}：{len(t)} 篇里取自 {args.version} 的 {len(targets)} 篇是这次的处理范围'
        if not targets:
            raise SystemExit(f'样本 {args.sample} 里没有取自 {args.version} 的研报')
        # 样本清单按 v1 文本的元数据表建；换了文本版本后，有的研报可能没有正文或认不出公司，跳过（--report-ids 不过滤，写错 ID 仍由 extract 报错）
        tv = pkg.TEXT_VERSION
        usable = {rid.upper() for rid in select_reports(tv, in_library)[0]}
        dropped = [x for x in targets if x.upper() not in usable]
        if dropped:
            targets = [x for x in targets if x.upper() in usable]
            note += f'；其中 {len(dropped)} 篇在文本版本 {tv} 下没有正文或认不出公司，不在这次的处理范围内'
            if not targets:
                raise SystemExit(f'样本 {args.sample} 里取自 {args.version} 的 {len(dropped)} 篇研报在文本版本 {tv} 下都没有正文或认不出公司')
    elif args.report_ids:
        targets = [x.strip() for x in args.report_ids.split(',') if x.strip()]
        note = f'；--report-ids：处理 {len(targets)} 篇'
    else:
        targets, note = [], '；没有给 --sample 或 --report-ids：不抽取，只用存档重写库的输出'
    kw = {}
    if hasattr(pkg, 'CHUNK_CHARS'):  # 分块的版本（v1）；不分块的版本（v2）没有 CHUNK_CHARS，extract.main 也不收 chunk_chars
        chunk_chars = pkg.CHUNK_CHARS if args.chunk_chars is None else args.chunk_chars
        if chunk_chars != pkg.CHUNK_CHARS:
            note += f'；每块字数改成 {chunk_chars}（版本 {args.version} 是 {pkg.CHUNK_CHARS}）'
        kw['chunk_chars'] = chunk_chars
    if args.retry_failed:  # 只有记“未完成调用”的版本（v3）的 extract.main 收 retry_failed
        if 'retry_failed' not in inspect.signature(extract.main).parameters:
            raise SystemExit(f'抽取版本 {args.version} 不支持 --retry-failed：这个版本有调用失败时整篇不存档、下次运行自动重试，'
                             '没有“未完成的调用”可重试（目前只有 v3 支持）')
        kw['retry_failed'] = True
        note += '；--retry-failed：带未完成调用的研报重新走一遍'
    if getattr(args, 'no_adaptive', False):  # 只有动态调整并发的版本（v3）的 extract.main 收 adaptive
        if 'adaptive' not in inspect.signature(extract.main).parameters:
            raise SystemExit(f'抽取版本 {args.version} 不支持 --no-adaptive：这个版本没有动态并发，本来就是固定并发 --workers'
                             '（目前只有 v3 动态调整并发），去掉这个开关即可')
        kw['adaptive'] = False
    if args.workers is not None:
        workers = args.workers
    elif hasattr(pkg, 'default_workers'):  # v3：.env 的 CONCURRENCY，没有时版本包的 WORKERS
        workers = pkg.default_workers()
    else:
        workers = pkg.WORKERS
    extract.main(graph_dir(args.version), targets=targets, **kw,
                 workers=workers, limit=args.limit, seed=args.seed,
                 fresh=args.fresh, dry_run=args.dry_run, archived_only=args.archived_only, note=note)
