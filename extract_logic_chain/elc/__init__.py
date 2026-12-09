"""extract_logic_chain 的代码包：读 config.json，给出各步共用的路径和运行参数；抽取规则参数（影响结果的常量）也写在这里。

模块（流水线：原始 txt → text → extract → export → 最终数据集）：
  clean    研报纯文本的清洗和切句（从仓库的文本版本 v4 原样复制规则，含 MANUAL_REPLACE）
  meta     研报元数据：日期、券商、报告类型、公司和代码、分析师（从仓库的 src/text/meta.py 复制）
  text     第一步：扫描原始 txt，只清洗新增或改动过的文件，按分片写出句子和元数据，再在整个语料上补公司、分析师，
           写 output/text/reports.parquet
  rules    抽取规则（纯函数，从仓库的抽取版本 v3 原样复制）：种子词、逻辑词、提问、回复解析、核对、展开
  common   比对用的规范化、提示词填空
  llm      大模型客户端（从仓库的 src/llm.py 复制，.env 路径由 config 给出）
  extract  第二步：对样本里还不在最终数据集、也没有有效存档的研报调用大模型，调用缓存和各篇存档两层断点接续
  export   第三步：把还不在最终数据集里的有效存档按最终数据集的格式追加进五张表
  prompts/extract.md、seed_terms.txt、logic_words.txt、change_words.txt：提示词和三份清单（与 v3 逐字节相同）

规则参数（下面的常量）：决定抽取结果的部分（ARCHIVE_VERSION、TEMPERATURE、CAP、DEPTH、CONTEXT、CONTEXT_MAX_CHARS，以及提示词、
三份清单的全文）都进各篇存档的指纹，改了就让已有存档全部失效；它们和 v3 完全相同，所以本子项目的存档指纹、调用缓存键与仓库
v3 库里的一致。这些不放进 config.json：改了就是另一套规则，产物不能和最终数据集混在一起。运行参数（并发、进程数、分片大小）
在 config.json 里，不影响结果。

本包内部只用相对导入，不 import 仓库根目录的 src。
"""
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

# ==================== 抽取规则参数（同仓库抽取版本 v3 的 __init__.py） ====================

ARCHIVE_VERSION = 5  # 存档结构和流程的版本：改了流程代码、或存档结构不兼容时加一，已有的存档全部失效（调用缓存还在）。
#   同 v3 的版本 5：存档指纹不含模型名和思考强度（不同模型的结果混用），存档里每次调用记 model、reasoning_effort。
#   v3 版本 4 的旧存档（指纹含模型名）本子项目不认
TEMPERATURE = 0  # 温度（覆盖 .env 的 TEMPERATURE）。模型名、思考强度不在这里：取自 .env 的 MODEL、REASONING_EFFORT
CAP = 3000  # 每篇研报最多调用次数（碰到上限截断，这篇照样算完成、存档）
DEPTH = 1  # 往回找几层：1 = 只问第 0 层的目标词（财务种子词），找到的因素记成第 1 层的节点和边、不再追问。
#   export 只按 DEPTH = 1 设计（边全是第 0 层），改深度要另做导出
CONTEXT = 1  # 提问时带目标句的前后各几句。只支持 1
CONTEXT_MAX_CHARS = 600  # 上一句、下一句最多发这么多字：上一句只留最后这么多字、前面加“……”，下一句只留最前面这么多字、后面加“……”；
#   目标句不截。按显示写法（连续空白压成一个空格）的字数算

# ==================== 抽取的运行参数（不进存档指纹、不影响结果） ====================

WORKERS = 100  # 并发上限的后备默认值：config.json 的 workers 为空时用 .env 的 CONCURRENCY，也没有时用它；命令行 --workers 覆盖
MAX_FAILED_CALLS = 3  # 一篇研报最终失败（未完成）的调用不超过这个数时照常存档，这几次记为未完成；超过时整篇失败（不存档、
#   记 failed_reports.jsonl、下次运行重试），免得接口大面积故障时存下一堆满是窟窿的研报
FAIL_FAST_AFTER = 20  # 本次运行新发出的请求前这么多次全部失败、一次成功都没有时停下整次运行
STREAM_IDLE = 90  # 流式返回超过这么多秒没有新内容就断开重发（llm.py 默认 300 秒）
# 动态并发：同时在途的请求数从 WORKERS_START 起，每 ADAPT_EVERY 秒评估一次，正常且限额用满时加 WORKERS_STEP（不超过上限），
# 明显降速时乘以 WORKERS_CUT（不低于 WORKERS_MIN）；判定见 extract.py 的 judge。config.json 的 adaptive 为 false
# （或命令行 --no-adaptive）时固定为上限
WORKERS_START = 20
WORKERS_STEP = 10
WORKERS_CUT = 0.5
WORKERS_MIN = 5
ADAPT_EVERY = 60
SLOW_SECONDS = 45  # 一次请求从拿到并发名额到返回用了不少于这么多秒算“慢请求”
SLOW_SHARE = 0.15  # 样本里慢请求占比达到这个数算明显降速
SLOW_MEAN_RATIO = 2.0  # 样本的平均用时达到基准的这么多倍、且不少于 20 秒，算明显降速
ADAPT_MIN_SAMPLES = 10  # 样本少于这么多时不调整


def in_library(r):
    """能抽取的研报：元数据表里能识别公司的个股研报——是个股公司研报，股票代码、公司名、券商都识别出来了（同仓库
    src/graph/store.py 的 in_library）。r 是元数据表的一行（dict）。"""
    return bool(r['is_stock_report'] and r['stock_code'] and r['company'] and r['broker'])


def default_workers(env):
    """并发上限的默认值（config.json 的 workers 为空时）：.env 的 CONCURRENCY（有且非空时），否则 WORKERS。"""
    v = str(env.get('CONCURRENCY') or '').strip()
    if not v:
        return WORKERS
    try:
        n = int(v)
    except ValueError:
        raise SystemExit(f'.env 的 CONCURRENCY 应是正整数，现在是 {v!r}') from None
    if n < 1:
        raise SystemExit(f'.env 的 CONCURRENCY 应是正整数，现在是 {v!r}')
    return n


class Config:
    """config.json 的内容加上派生路径。数据路径相对 data_root；env_file、output_dir 相对 config.json 所在目录（也可以写绝对路径）。"""

    def __init__(self, path=None):
        self.path = Path(path).resolve() if path else PROJECT_DIR / 'config.json'
        c = json.loads(self.path.read_text(encoding='utf-8'))
        root = Path(c['data_root'])
        self.raw_dir = root / c['data']['raw_dir']  # 原始 txt：<raw_dir>/<YYYY>/<MM>/<DD>/<GUID>.txt
        self.final_dir = root / c['data']['logic_chain_dir']  # 最终数据集（只有 export 步骤写，只写五张 parquet）
        self.index_stock = root / c['data']['index_stock']
        u = c['universe']
        self.index_code = str(u['index_code'])
        self.universe_dates = [str(d) for d in u['dates']]
        if not self.universe_dates:
            raise SystemExit('config.json 的 universe.dates 不能为空')
        rel = lambda p: Path(p) if Path(p).is_absolute() else (self.path.parent / p).resolve()
        self.env_file = rel(c['env_file'])
        self.out = rel(c['output_dir'])
        self.workers = c.get('workers')  # 并发上限，None：.env 的 CONCURRENCY，没有时 WORKERS
        self.adaptive = bool(c.get('adaptive', True))
        self.text_workers = c.get('text_workers')  # text 步骤的进程数，None：CPU 核心数（Windows 上最多 60）
        self.text_shard_files = int(c.get('text_shard_files') or 2000)  # text 步骤每个分片的文件数
        # 中间数据（都在 output/ 下）
        self.text_dir = self.out / 'text'
        self.sent_shards = self.text_dir / 'sentences'  # 句子分片 part-NNNNN.parquet
        self.meta_shards = self.text_dir / 'meta'  # 元数据分片 part-NNNNN.parquet（每个处理过的文件一行，含路径、大小、mtime）
        self.text_reports = self.text_dir / 'reports.parquet'  # 合并、补全后的元数据表
        self.text_failed = self.text_dir / 'failed_files.jsonl'
        self.extract_dir = self.out / 'extract'
        self.archives = self.extract_dir / 'reports'  # 各篇存档 <report_id>.json
        self.call_cache = self.extract_dir / 'call_cache.jsonl'
        self.failed = self.extract_dir / 'failed_reports.jsonl'
        self.log = self.extract_dir / 'progress.log'
        self.export_history = self.out / 'export_history.jsonl'
