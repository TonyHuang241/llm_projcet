"""步骤 text：研报纯文本清理。选文本版本，把 data/HS300_reports_2024/ 下的 txt 清理成正文段落，剔除图表、表格、侧栏、
页眉页脚、风险提示和免责声明，写出段落表（parquet，旁边同名 .txt 便于人工检查）。剔除规则在文本版本包里（v1 见 src/text/v1/clean.py）。

同时写一张研报元数据表（parquet，另有同名 .csv 可用 Excel 打开），每篇研报一行：发布日期、券商、报告类型、是不是个股公司研报、
公司和股票代码、分析师等（取法见 src/text/meta.py，各文本版本共用）。它和段落表用 report_id 对应，概念 DAG 抽取
（python run.py graph）按这张表筛选要抽取的研报。下游读这两张表用 src/text/load.py，不自己拼路径。

文本版本（详见 README）：一套文本清洗、筛选规则，代码在 src/text/<文本版本>/，登记在下面的 TEXT_VERSIONS。产物段落表就是给下游的
最终文本：文本的全部筛选都在这一步的版本包里做完，graph 只按 src/text/load.py 的约定读，不再筛文本。抽取版本在自己的版本包里
声明读哪个文本版本（src/graph/<版本>/__init__.py 的 TEXT_VERSION）；换文本应当开新的抽取版本。
  v1 的产物在 data/ 下的历史位置（src/config.py 的 PARAGRAPHS、REPORTS），只读；新文本版本的产物在 data/text/<文本版本>/
  （src/config.py 的 text_dir），路径由 src/text/store.py 给出。

文本版本包的约定：
  clean.main(txt_dir, out_path, limit, seed, workers)   txt_dir 下的 txt -> out_path 的段落表（每行一个段落，必需的列 report_id、
                       para_id、text），同时在旁边写元数据表（路径由 src/text/store.py 的 reports_table_path(out_path) 给出，
                       列同 v1 的 REPORT_SCHEMA）；limit 是试跑篇数（None 为全部），seed 是抽样种子，workers 是并行进程数。
  全部筛选在这里做完：下游读段落表时不再剔除任何内容。
  可选产物：片段表（路径由 src/text/store.py 的 segments_table_path(out_path) 给出，每行一个片段：report_id、seg_no、para_from、
                       para_to、n_paras、keywords、section、before、text；text 是 para_from 到 para_to 各段用换行连接）。
                       只有切片段的文本版本写（现在是 v2），按片段抽取的抽取版本（graph v2）用 src/text/load.py 的
                       load_segments 读；按段落抽取的版本（graph v1）不需要它。
  可选产物：句子表（路径由 src/text/store.py 的 sentences_table_path(out_path) 给出，每行一句：report_id、sent_id、para_id、
                       sent_in_para、section、text）。只有切句的文本版本写（现在是 v3、v4），用 src/text/load.py 的
                       load_sentences 读。两种切法：
                         v3  每个段落内只按“。”切，句子不跨段落；同一段落的各句按顺序直接相连等于段落原文去掉首尾空白。
                         v4  一篇的全部段落连起来、去掉全部空白（两边都是 ASCII 字母或数字的保留一个半角空格），再只按“。”切，
                             句子可以跨段落；多一列 para_to（句子结尾所在的段落，para_id 是开头所在的段落）；一篇的各句按顺序
                             直接相连等于去空白后的整篇文字。

在仓库根目录运行（不调用大模型；多进程并行，默认用满 CPU 核心；运行时显示进度条）：
    python run.py text --version v2              按下面的运行参数清理，写到文本版本 v2 的产物路径 data/text/v2/
    python run.py text --version v2 --limit 100  只跨月份随机抽 100 篇试跑，结果写到产物同目录的 *_sample100.parquet，不覆盖全量结果
    python run.py text --version v3              文本版本 v3（多写一张句子表），写到 data/text/v3/
    python run.py text --version v4              文本版本 v4（句子表改成整篇去空白后切，句子可以跨段落），写到 data/text/v4/
    python run.py text --limit 100               文本版本 v1（默认）试跑，写到 data/hs300_2024_paragraphs_sample100.parquet
v1 是只读的：不带 --limit、--output 时会拒绝运行（v1 库的存档依赖它的段落表，见 TEXT_VERSIONS）。

清理完再用读这个文本版本的抽取版本运行 python run.py graph 抽取概念 DAG。
"""
import importlib
from pathlib import Path

from src.config import DEFAULT_TEXT_VERSION, PARAGRAPHS, TXT_DIR

# 文本版本登记表：
#   package        版本包，提供 clean.main（约定见文件开头）
#   readonly       为真时 python run.py text 拒绝写这个版本的正式产物路径（--limit 试跑、--output 写到别处仍然可以）
#   paragraphs     可选，产物段落表的路径；不给时是 data/text/<文本版本>/paragraphs.parquet（src/config.py 的 text_dir）。
#                  只有 v1 用历史位置
TEXT_VERSIONS = {
    'v1': dict(package='src.text.v1', readonly=True, paragraphs=PARAGRAPHS,
               desc='现行规则（src/text/v1/clean.py），产物在 data/ 下的历史位置 hs300_2024_paragraphs.parquet、'
                    'hs300_2024_reports.parquet；抽取版本 v1 读它。只读：v1 库的存档指纹包含段落文字，重写段落表会让存档失效，'
                    '表里还有一处人工替换（视源股份一篇的一个词，见 README 的 text 一节）'),
    'v2': dict(package='src.text.v2', readonly=False,
               desc='试验中：清洗规则沿用 v1，人工替换写在代码里（src/text/v2/clean.py 的 MANUAL_REPLACE），按因果词清单'
                    '（src/text/v2/causal_words.txt）给段落标 keywords，并把连续的命中段落并成块（带前一段末尾两句作上文）写成片段表；'
                    '产物在 data/text/v2/，'
                    '抽取版本 v2 读它'),
    'v3': dict(package='src.text.v3', readonly=False,
               desc='试验中：清洗规则和人工替换同 v2（src/text/v3/clean.py 从 v2 复制，规则一字未改），不标因果词、不切片段；'
                    '另把每个段落只按中文句号切句，写句子表 sentences.parquet；产物在 data/text/v3/'),
    'v4': dict(package='src.text.v4', readonly=False,
               desc='试验中：清洗规则、人工替换和段落表同 v3（src/text/v4/clean.py 从 v3 复制，规则一字未改），只改切句：'
                    '一篇的全部段落连起来、去掉全部空白（两边都是 ASCII 字母或数字的保留一个半角空格），再只按中文句号切句，'
                    '句子可以跨段落，句子表多一列 para_to；产物在 data/text/v4/'),
}

# ==================== 运行参数 ====================
LIMIT = None  # 试跑时跨月份随机抽多少篇（固定种子），None 表示全部
WORKERS = None  # 并行的进程数，None 表示用满 CPU 核心（Windows 上最多 60 个），1 表示不开子进程
# ==================================================


def version_spec(version):
    if version not in TEXT_VERSIONS:
        raise SystemExit(f'没有文本版本 {version}；已登记：{"、".join(TEXT_VERSIONS)}（src/text/__init__.py 的 TEXT_VERSIONS）')
    return TEXT_VERSIONS[version]


def add_args(ap):
    ap.description = '研报纯文本 -> 正文段落 parquet（同时写研报元数据表）：选文本版本（src/text/<文本版本>/），写到它的产物路径'
    ap.add_argument('--version', default=DEFAULT_TEXT_VERSION,
                    help=f'文本版本（{"、".join(TEXT_VERSIONS)}），默认 {DEFAULT_TEXT_VERSION}')
    ap.add_argument('--input', default=TXT_DIR, help='txt 所在目录（递归查找 *.txt）')
    ap.add_argument('--output', default=None,
                    help='输出 parquet 路径；不指定时全量写到文本版本的产物路径，试跑写到产物同目录的 *_sampleN.parquet')
    ap.add_argument('--limit', type=int, default=LIMIT, help='只跨月份随机抽这么多篇试跑')
    ap.add_argument('--seed', type=int, default=0, help='抽样的随机种子')
    ap.add_argument('--workers', type=int, default=WORKERS, help='并行的进程数，默认用满 CPU 核心')


def written_files(paras_path):
    """clean.main 写段落表 paras_path 时会写的全部文件（段落表、预览 .txt、出错清单、元数据表和同名 .csv、可选的片段表、
    可选的句子表）。"""
    from src.text.store import reports_table_path, segments_table_path, sentences_table_path
    p = Path(paras_path)
    r = reports_table_path(p)
    return {f.resolve() for f in (p, p.with_suffix('.txt'), p.with_name(p.stem + '_errors.txt'), r, r.with_suffix('.csv'),
                                  segments_table_path(p), sentences_table_path(p))}


def run(args):
    from src.text.store import paths
    s = version_spec(args.version)
    official, _ = paths(args.version)
    out = Path(args.output) if args.output else (
        official.with_name(f'{official.stem}_sample{args.limit}.parquet') if args.limit else official)
    if s['readonly'] and written_files(out) & written_files(official):
        raise SystemExit(f'文本版本 {args.version} 是只读的，不能写它的正式产物 {official}（和旁边的元数据表等）：{s["desc"]}。'
                         '试跑用 --limit N，或用 --output 写到别处；要改清洗规则请开新文本版本（见 README 的“开新文本版本”）')
    importlib.import_module(f'{s["package"]}.clean').main(args.input, out, args.limit, args.seed, args.workers)
