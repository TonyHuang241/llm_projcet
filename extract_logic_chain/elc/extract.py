"""第二步 extract：对样本里还没有抽过的研报调用大模型，抽取逻辑链，每篇存成一个存档。从仓库的抽取版本 v3（src/graph/v3/extract.py）
移植：调度、动态并发、调用缓存、各篇存档、未完成调用的处理、致命错误的判断都原样保留；去掉了 v3 的“库”（全集、试跑保护、
写 data/ 下四张表、--fresh、只用存档），产物由 export 步骤按最终数据集的格式写出。规则见 rules.py，规则参数见 __init__.py。

处理哪些研报（targets）：
  样本 = text 步骤的元数据表（output/text/reports.parquet）里 status 为 ok、能识别公司的个股研报（in_library：是个股公司研报，股票
  代码、公司名、券商都认出了），且股票代码前 6 位在 config.json 的 universe（index_stock.parquet 里 index_code 指数在 dates 各期的
  成分股的并集）里——最终数据集现有的 17748 篇就是这样选出来的（2024 年、沪深300 三期并集）。
  要抽的 = 样本 − 最终数据集 reports.parquet 里已有的 report_id（已经导出的研报永远不重抽）− 已有有效存档的（做完了、等 export）。
  命令行 --report-ids 只看这些研报（不在样本里的列出来、不抽），--limit N 只抽要抽的研报里按 report_id 排序的前 N 篇。

每篇研报按 rules.expand 做：第 0 层是全文里出现的财务种子词，每个（种子词, 含它且含逻辑词的句子）调用一次大模型（DEPTH = 1，
找到的因素不再追问）；每次调用的 User 填目标词、目标句里的逻辑词、上一句、目标句、下一句（前后各一句，超过 CONTEXT_MAX_CHARS 字
的截短）；回复是因素的 JSON 数组，程序核对因素是三句之一的连续片段、削词尾后成为边证据。温度 TEMPERATURE（0）。
模型名、思考强度、地址和密钥取自 .env（config.json 的 env_file；MODEL、REASONING_EFFORT、BASE_URL、API_KEY），温度用 TEMPERATURE
覆盖。不同模型的结果混用（同 v3）：.env 的模型名只用于这次新发的请求；存档指纹不含模型名；调用缓存里完全相同的输入不管是哪个
模型问的，一律取文件里最先出现的那条记录。

调度（同 v3）：workers 是并发上限（config.json 的 workers；为空时取 .env 的 CONCURRENCY，没有时 WORKERS = 100；命令行 --workers
覆盖）。同时处理 workers 篇研报，各篇的调用交给共用的调用线程池；真正发给接口的请求先过闸门 Gate（命中缓存的不过闸门），
同时在途的请求数不超过闸门当时的限额。动态并发（config.json 的 adaptive，默认开）：限额从 WORKERS_START 起，后台线程每
ADAPT_EVERY 秒评估一次已经成熟的一批请求（拿到名额在 SLOW_SECONDS 到 SLOW_SECONDS + ADAPT_EVERY 秒之前、且在上次调整之后），
慢请求占比 ≥ SLOW_SHARE 或平均用时 ≥ 基准的 SLOW_MEAN_RATIO 倍（且 ≥ 20 秒）时乘以 WORKERS_CUT（不低于 WORKERS_MIN），正常且限额
用满时加 WORKERS_STEP（不超过上限）。卡住的请求：流式返回 STREAM_IDLE 秒没有新内容就断开重发。

断点接续，两层（同 v3）：
  1. 调用缓存 output/extract/call_cache.jsonl：每次成功的调用追加一行（加锁、写完 flush）。键 = 提示词全文、模型名、思考强度、
     温度、目标词、目标句、逻辑词列表、发给模型的上一句和下一句的哈希（与 v3 的键完全相同，v3 库的调用缓存可以直接拿来用）。
     查找时先按不含模型的键取文件里最先出现的那条，再按当前模型的键找，都没有才发请求；同一次运行里同一个键已在途时等它的结果。
     启动时容忍最后一行不完整（进程被杀时写了一半）。
  2. 各篇存档 output/extract/reports/<report_id>.json：一篇做完、且未完成的调用不超过 MAX_FAILED_CALLS 次时写（先写临时文件再改名）。
     指纹 = ARCHIVE_VERSION、提示词全文、三份清单的全文、温度、CAP、深度、CONTEXT、CONTEXT_MAX_CHARS、这篇全部句子文字的哈希；
     指纹对不上的当作没有存档。
未完成的调用（同 v3）：一次调用最终失败（接口连续失败、流式超过 600 秒、三次都解析不了）时记为未完成：不产生边、不写调用缓存，
这篇照常做完、存档（calls 的 failed 为真）；一篇未完成的超过 MAX_FAILED_CALLS 次时整篇失败：不存档，记到
output/extract/failed_reports.jsonl，下次运行自动重试（已成功的调用走缓存）。有未完成调用的存档是有效存档；要在导出之前重试这些
调用，加 --retry-failed（只重走还没导出的、带未完成调用的研报，已成功的调用走缓存）。导出以后就不再动。
余额不足、鉴权失败、配置类的接口错误（令牌不允许 MODEL 等）让整个运行停下；本次运行新发出的请求前 FAIL_FAST_AFTER 次全部失败
也停下。停下时不留下“满是窟窿”的存档：本次运行还没有一次成功的新请求时做完、带失败调用的研报先不存档。
Ctrl+C 时立即退出（已写的缓存和存档都在），重新运行同一条命令接着跑。进度日志写在 output/extract/progress.log。

--dry-run：只统计要抽多少篇、第 0 层要调用多少次、其中多少次调用缓存里已有（不读 .env、不建客户端、不发请求、不写文件）。
"""
import hashlib
import json
import math
import os
import re
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from . import (ADAPT_EVERY, ADAPT_MIN_SAMPLES, ARCHIVE_VERSION, CAP, CONTEXT, DEPTH, FAIL_FAST_AFTER,  # noqa: F401
               MAX_FAILED_CALLS, SLOW_MEAN_RATIO, SLOW_SECONDS, SLOW_SHARE, STREAM_IDLE, TEMPERATURE, WORKERS,
               WORKERS_CUT, WORKERS_MIN, WORKERS_START, WORKERS_STEP, default_workers, in_library)
from .llm import STOP, FatalAPIError, InflightMeter, LLMClient, append_jsonl, load_env, log, set_log_path, text_hash
from .rules import LW_SEP, PARSE_TRIES, Doc, Rules, check_context, check_depth, expand, fill_user, layer0, parse_factor_array
from .text import load_sentences, read_reports

CACHE_NAME = 'call_cache.jsonl'
PROGRESS_EVERY = 60  # 每隔这么多秒在日志里记一行总进度

# 配置类的接口错误：令牌、模型名这类问题重试多少次都一样，第一次出现就让整次运行停下（不记成“未完成的调用”）。
# 匹配的是 llm.py 抛出的错误文字（HTTP 错误是 “HTTP 400: <响应体前 300 字>”，流里的错误是 “流式返回出错 <error JSON>”），
# 在 request 里取 “<异常类型>: <文字前 200 字>”。只认明确的标志，保守：
#   CONFIG_ERROR_CODES  错误码本身就说明是配置问题，出现就算
#   CONFIG_ERROR_HINTS  invalid_request_error 是泛泛的“请求有误”（内容审核、参数错误、上游错误都可能用它），只有同时出现这些
#                       说明令牌或模型的字样时才算；单句触发的内容审核、upstream_error 等仍按单次调用失败（未完成）处理
CONFIG_ERROR_CODES = ('model_not_allowed', 'model_not_found', 'invalid_api_key', 'invalid_model', 'model_not_supported',
                      'unsupported_model')
CONFIG_ERROR_HINTS = ('令牌', '模型不在', '模型不存在', '无权使用该模型', '无可用渠道', 'does not exist', 'not allowed to use',
                      'not have access to model', 'Invalid API key', 'Incorrect API key', 'invalid api key')


def is_config_error(err):
    """接口错误文字是不是配置类错误（见 CONFIG_ERROR_CODES、CONFIG_ERROR_HINTS）。"""
    err = err or ''
    return any(c in err for c in CONFIG_ERROR_CODES) or ('invalid_request_error' in err and any(h in err for h in CONFIG_ERROR_HINTS))


CONFIG_HINT = '请检查 .env 的令牌是否允许 .env 里的 MODEL（模型名、思考强度取自 .env）、地址和密钥是否正确'


def env_model(env):
    """从 .env 的内容取（模型名，思考强度）：REASONING_EFFORT 为空或没有时按空字符串。缺 MODEL 时报错退出。"""
    model = str(env.get('MODEL') or '').strip()
    if not model:
        raise SystemExit('.env 缺少 MODEL：模型名取自 .env 的 MODEL（思考强度取自 REASONING_EFFORT，可以留空）')
    return model, str(env.get('REASONING_EFFORT') or '').strip()


# ==================== 调用缓存 ====================

class CallCache:
    """调用缓存（jsonl，每行一次成功的调用）。启动时读入，容忍不完整的行；写入加锁、写完 flush。
    any_key：记录 → 不含模型的键（见 Ctx.rec_any_key；对不上当前提示词和温度的、缺 prev/next/model 的返回 None），给了时另建
    索引 self.any（不含模型的键 → 文件里最先出现的那条记录），get_any 按它查别的模型对同一输入的记录。
    fix_tail=False 时只读（试跑统计用）：最后一行不完整时不补换行。"""

    def __init__(self, path, any_key=None, fix_tail=True):
        self.path, self.lock, self.rows, self.bad = Path(path), threading.Lock(), {}, 0
        self.any_key, self.any = any_key, {}
        self.n_lines = 0
        if self.path.exists():
            data = self.path.read_bytes()
            for line in data.decode('utf-8', 'replace').splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    self.rows[r['key']] = r
                    self.n_lines += 1
                except (json.JSONDecodeError, KeyError, TypeError):
                    self.bad += 1
                    continue
                self._index(r)
            if fix_tail and data and not data.endswith(b'\n'):  # 最后一行写了一半：补一个换行，新记录另起一行
                with self.path.open('ab') as f:
                    f.write(b'\n')
        self.f = None

    def _index(self, r):
        if self.any_key is None:
            return
        try:
            k = self.any_key(r)
        except (KeyError, TypeError, AttributeError):
            k = None
        if k is not None:
            self.any.setdefault(k, r)  # 有多条时取最先出现的（确定性）

    def get(self, key):
        return self.rows.get(key)

    def get_any(self, k):
        return self.any.get(k)

    def put(self, rec):
        line = json.dumps(rec, ensure_ascii=False) + '\n'
        with self.lock:
            self.rows[rec['key']] = rec
            self._index(rec)
            if self.f is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.f = self.path.open('a', encoding='utf-8')
            self.f.write(line)
            self.f.flush()

    def close(self):
        with self.lock:
            if self.f:
                self.f.close()
                self.f = None


def call_sig(rules, model, effort):
    """缓存键的公共部分：提示词（System、User 模板）、模型名、思考强度（这次调用实际用的）、温度（同 r8）。"""
    return text_hash(rules.prompt['System'], rules.prompt['User'], model, effort, f'temperature={TEMPERATURE}')


def call_key(sig, task):
    """一次调用的缓存键：sig + 目标词、目标句文字、逻辑词列表（顿号连接）、发给模型的上一句和下一句（截短后的，含“……”或
    “（无）”）。不含层数。"""
    return text_hash(sig, task['target'], task['sentence'], LW_SEP.join(task['logic_words']), task['prev'], task['next'])


def mix_sig(rules):
    """不含模型的键的公共部分：提示词（System、User 模板）、温度（不同模型的结果混用时用，见 Ctx.call）。"""
    return text_hash(rules.prompt['System'], rules.prompt['User'], 'any-model', f'temperature={TEMPERATURE}')


MODEL_SEP = '、'  # 一篇研报用到几个模型时 stats、reports 表里的连接符


def mix_label(values, default):
    """一篇里各次调用的模型名（或思考强度）→ 一个：只有一种时就是它；几种时按次数从多到少（同样多按名字）用顿号连接；
    没有调用时取 default。"""
    if not values:
        return default
    cnt = Counter(values)
    return MODEL_SEP.join(sorted(cnt, key=lambda v: (-cnt[v], v)))


def make_client(env):
    """真客户端：模型名、思考强度、地址和密钥取自 .env 的内容 env；温度用规则参数 TEMPERATURE 覆盖（只改内存里的副本，不改 .env）。"""
    env = dict(env)
    env['TEMPERATURE'] = str(TEMPERATURE)
    client = LLMClient(env)
    client.stream_idle = STREAM_IDLE
    return client


class ReportFailed(RuntimeError):
    """一篇研报未完成的调用超过 MAX_FAILED_CALLS 次：这篇不存档、不进输出，下次运行重试。"""


def failed_rec(task, err, model=None, effort=None):
    """出了异常（不是 FatalAPIError）的调用：记成未完成的调用记录（没有尝试记录、token 为 0；模型记当前模型）。"""
    return {'key': None, 'target': task['target'], 'sentence': task['sentence'], 'logic_words': task['logic_words'],
            'prev': task['prev'], 'next': task['next'], 'model': model, 'reasoning_effort': effort or '',
            'attempts': [], 'result': None, 'reply_is_object': False, 'failed': True, 'prompt_tokens': 0,
            'completion_tokens': 0, 'reasoning_tokens': None, 'seconds': 0, 'error': err, 'cache_hit': False}


# ==================== 并发：限额可变的闸门、动态调整 ====================

BASE_SMOOTH = 0.3  # 基准（判为“正常”的评估的平均用时）的指数平滑系数：基准 = 0.3 × 当次 + 0.7 × 原基准；第一次判“正常”时取当次
BUSY_SHARE = 0.8  # 这个周期在途数的平均值达到限额的这么多才算限额被用满、可以加并发（快跑完时没用满就不加）
MEAN_FLOOR = 20  # “平均用时翻倍”另要求平均用时不少于这么多秒（基准很小时的正常波动不算降速）
KEEP_MARGIN = 1  # 闸门的请求记录保留 SLOW_SECONDS + ADAPT_EVERY + 这么多秒，更早的清掉（评估永远用不到）


def start_limit(cap):
    """动态并发的初始限额：WORKERS_START；上限 cap 更小时从上限开始。"""
    return max(1, min(cap, WORKERS_START))


def floor_limit(cap):
    """动态并发的下限：WORKERS_MIN；上限 cap 更小时以上限为准（不会减到比上限还高的“下限”上）。"""
    return max(1, min(cap, WORKERS_MIN))


class Gate:
    """限额可以随时改的并发闸门（条件变量实现），同时记下评估要用的请求时间。
    acquire：在途数 ≥ 当前限额时等待（每 0.5 秒醒来看一次 STOP；STOP 置位时直接放行，调用方马上抛出“任务已停止”）；
    放行时在途数加一、记下序号和拿到名额的时刻，返回序号。release(序号)：在途数减一、记下返回时刻，叫醒一个等待者。
    set_limit：改限额；调低时不打断在途的请求，只是在在途数降到新限额以下之前不再放新的进来；调高时立刻叫醒全部等待者。
    new_window=True 时记下“上次调整”：序号不大于此刻的请求（调整之前发出的）以后都不进样本。
    请求记录（records，按发出顺序的 [序号, 发出时刻, 返回时刻或 None]）只在 keep 不为 None 时记（动态并发；Adapter 建立时
    设成 SLOW_SECONDS + ADAPT_EVERY + KEEP_MARGIN 秒），发出时刻早于 now − keep 的记录在每次放行和快照时从队头清掉，
    所以记录数有上界（约 keep 秒内发出的请求数）；固定并发时不记。
    所有状态都在 self.cond 的锁下改；clock 可以注入（自测用假时钟）。
    max_over：放行时“在途数 − 限额”的最大值（不含 STOP 之后的放行），按构造应 ≤ 0，自测用它确认从不超额放行。"""

    def __init__(self, limit, clock=time.perf_counter, keep=None):
        self.cond, self.clock, self.limit, self.keep = threading.Condition(), clock, limit, keep
        self.n, self.seq, self.inflight = 0, 0, {}  # 在途数；已放行的请求个数（序号）；在途请求：序号 → 记录
        self.records = deque()
        self.window_seq, self.t_adjust = 0, None  # 上次调整时的序号（序号更大的才算“调整之后发出的”）和时刻
        self.n_finished = 0  # 累计返回的请求数
        self.area, self.t_mark = 0.0, clock()  # 在途数对时间的积分（算一个周期里在途数的平均值）
        self.max_over = None

    def set_keep(self, keep):
        with self.cond:
            self.keep = keep

    def _prune(self, now):
        if self.keep is not None:
            while self.records and self.records[0][1] < now - self.keep:
                self.records.popleft()

    def _tick(self, now):
        self.area += self.n * (now - self.t_mark)
        self.t_mark = now

    def acquire(self):
        with self.cond:
            while self.n >= self.limit and not STOP.is_set():
                self.cond.wait(0.5)
            now = self.clock()
            self._tick(now)
            self.n += 1
            self.seq += 1
            rec = [self.seq, now, None]
            self.inflight[self.seq] = rec
            if self.keep is not None:
                self.records.append(rec)
                self._prune(now)
            if not STOP.is_set():
                over = self.n - self.limit
                self.max_over = over if self.max_over is None else max(self.max_over, over)
            return self.seq

    def release(self, tok):
        with self.cond:
            now = self.clock()
            self._tick(now)
            self.n -= 1
            self.inflight.pop(tok)[2] = now
            self.n_finished += 1
            self.cond.notify()

    def set_limit(self, limit, new_window=False):
        with self.cond:
            self.limit = limit
            if new_window:
                self.window_seq, self.t_adjust = self.seq, self.clock()
            self.cond.notify_all()

    def snapshot(self, slow=None, every=None):
        """评估用的快照：now、limit、n、area（在途数对时间的积分）、n_finished，以及样本（slow、every 给了时）：
        拿到名额的时刻落在 (max(上次调整, now − slow − every), now − slow] 里、且序号大于上次调整时序号的请求——
        done（其中已返回的用时）、ages（其中仍在途的已等秒数，按构造都 ≥ slow）；truncated：窗口的下沿被“上次调整”截短了。"""
        with self.cond:
            now = self.clock()
            self._tick(now)
            self._prune(now)
            snap = {'now': now, 'limit': self.limit, 'n': self.n, 'area': self.area, 'n_finished': self.n_finished,
                    'done': [], 'ages': [], 'truncated': False}
            if slow is None:
                return snap
            lo, hi = now - slow - every, now - slow
            for seq, start, end in self.records:
                if start > hi:
                    break
                if start <= lo or seq <= self.window_seq:
                    continue
                if end is None:
                    snap['ages'].append(now - start)
                else:
                    snap['done'].append(end - start)
            snap['truncated'] = self.t_adjust is not None and self.t_adjust > lo
            return snap


def judge(limit, cap, done, ages, retries, busy, base):
    """动态并发的一次评估（纯函数，不碰线程和时钟；参数取模块常量，自测可以临时改）。
    limit：当前限额；cap：上限；done：样本里已返回请求的用时（秒）；ages：样本里仍在途请求已等的秒数（样本 = 拿到名额的时刻
    在 SLOW_SECONDS 到 SLOW_SECONDS + ADAPT_EVERY 秒之前、且在上次调整之后的请求，见 Gate.snapshot；仍在途的按构造都已等了
    ≥ SLOW_SECONDS）；retries：这个周期的接口重发次数（只写进日志，不参与判定：重发发生在卡了 90 秒之后，多半属于调整之前
    发出的请求，拿它判定会连续减半；卡住的请求本来就会被慢请求占比抓到）；busy：这个周期在途数的平均值；base：基准（None = 还没有）。
    慢请求 = 已返回且用时 ≥ SLOW_SECONDS 的 + 仍在途且已等 ≥ SLOW_SECONDS 的；平均用时 = 样本全体的平均（仍在途的按已等的秒数，
    是下界）。
    返回 dict：verdict（数据不足 / 明显降速 / 正常）、limit（新限额）、base（新基准）、new_window（是否记为一次“调整”，
    即“上次调整时间”设为现在：明显降速时总是，正常时只在加了并发时）、why（理由）和各项统计 n、n_done、n_inflight、
    n_slow、share、mean、retries、busy、old、old_base。"""
    n_done = len(done)
    n = n_done + len(ages)
    n_slow = sum(1 for s in done if s >= SLOW_SECONDS) + sum(1 for a in ages if a >= SLOW_SECONDS)
    mean = (sum(done) + sum(ages)) / n if n else None
    d = {'n': n, 'n_done': n_done, 'n_inflight': len(ages), 'n_slow': n_slow, 'share': n_slow / n if n else 0.0,
         'mean': mean, 'retries': retries, 'busy': busy, 'old': limit, 'old_base': base, 'cap': cap,
         'limit': limit, 'base': base, 'new_window': False, 'why': ''}
    if n < ADAPT_MIN_SAMPLES:
        d.update(verdict='数据不足', why=f'样本只有 {n} 个（不到 {ADAPT_MIN_SAMPLES} 个）')
        return d
    why = []
    if d['share'] >= SLOW_SHARE:
        why.append(f'慢请求占比 ≥ {SLOW_SHARE:.0%}')
    if base is not None and mean is not None and mean >= SLOW_MEAN_RATIO * base and mean >= MEAN_FLOOR:
        why.append(f'平均用时 ≥ 基准的 {SLOW_MEAN_RATIO:g} 倍')
    if why:
        new = min(limit, max(floor_limit(cap), math.floor(limit * WORKERS_CUT)))
        d.update(verdict='明显降速', limit=new, new_window=True, why='、'.join(why))
        return d
    d['verdict'] = '正常'
    if mean is not None:
        d['base'] = mean if base is None else BASE_SMOOTH * mean + (1 - BASE_SMOOTH) * base
    if limit >= cap:
        d['why'] = f'已到上限 {cap}'
    elif busy < BUSY_SHARE * limit:
        d['why'] = f'在途平均 {busy:.1f} 个，不到限额的 {BUSY_SHARE:.0%}'
    else:
        d.update(limit=min(cap, limit + WORKERS_STEP), new_window=True)
    return d


def adapt_line(d, seconds, finished, truncated, slow=None, every=None):
    """一次评估在进度日志里的一行（以“并发调整：”开头）。truncated：样本窗口的下沿被上次调整截短了（只算调整之后发出的）。
    slow、every 默认取 SLOW_SECONDS、ADAPT_EVERY。"""
    slow = SLOW_SECONDS if slow is None else slow
    every = ADAPT_EVERY if every is None else every
    fmt = lambda x: '—' if x is None else f'{x:.1f} 秒'
    head = (f'并发调整：最近 {seconds:.0f} 秒完成 {finished} 次（{finished / seconds if seconds > 0 else 0:.1f} 次/秒），'
            f'接口重发 {d["retries"]} 次；{slow:g}–{slow + every:g} 秒前' + ('（且在上次调整之后）' if truncated else '')
            + f'发出的请求 {d["n"]} 个（已返回 {d["n_done"]}、仍在途 {d["n_inflight"]}），'
            f'平均 {fmt(d["mean"])}（基准 {fmt(d["old_base"])}），慢请求 {d["n_slow"]} 个（{d["share"]:.1%}），'
            f'在途平均 {d["busy"]:.1f} 个（限额 {d["old"]}）')
    v, old, new = d['verdict'], d['old'], d['limit']
    if v == '数据不足':
        return f'{head}；{d["why"]} → 数据不足，并发保持 {old}'
    if v == '明显降速':
        return f'{head} → 明显降速（{d["why"]}），' + (f'并发 {old} → {new}' if new != old else f'并发已在下限 {old}，保持')
    return f'{head} → 正常，' + (f'并发 {old} → {new}' if new != old else f'{d["why"]}，并发保持 {old}')


def http_retries(client):
    return getattr(client, 'http_retries', 0) or 0


class Adapter:
    """动态并发的评估：后台线程（守护线程）每 every 秒调用一次 evaluate；自测可以 thread=False、直接调用 evaluate。
    一个评估周期 = 上次评估（或建 Adapter）到这次：完成数、接口重发次数、在途数的平均值按周期算；样本是一批已经成熟的请求：
    拿到名额的时刻在 slow 到 slow + every 秒之前、且在上次调整之后（见 Gate.snapshot；slow 取 SLOW_SECONDS，every 取 ADAPT_EVERY
    或传入的值）。没调整时样本就是一个 every 秒宽、滞后 slow 秒的滑动窗口，不累积；刚调整后的第一次评估只有调整后头
    every − slow 秒发出的那批，不够 ADAPT_MIN_SAMPLES 个就是“数据不足”。判定见 judge；要调整（new_window）时改闸门的限额
    并记下调整时刻，InflightMeter 的“上限”跟着改。建立时让闸门开始记请求记录（保留 slow + every + KEEP_MARGIN 秒）。
    close：置位事件、等线程退出（最多 5 秒；评估本身很快）。STOP 置位后线程不再评估、直接退出。evaluate 出了异常只记一行
    “!!!”，并发保持不变、线程继续。"""

    def __init__(self, gate, client, cap, every=None, meter=None, thread=True):
        self.gate, self.client, self.cap, self.meter = gate, client, cap, meter
        self.every = ADAPT_EVERY if every is None else every
        self.slow = SLOW_SECONDS
        self.base = None
        gate.set_keep(self.slow + self.every + KEEP_MARGIN)
        snap = gate.snapshot()
        self.t_last, self.area_last, self.fin_last, self.retries_last = snap['now'], snap['area'], snap['n_finished'], http_retries(client)
        self.lo = self.hi = snap['limit']
        self.ups = self.downs = self.evals = 0
        self.history = []  # 每次评估的 (verdict, 原限额, 新限额)
        self.done, self.thread = threading.Event(), None
        if thread:
            self.thread = threading.Thread(target=self._loop, name='adapt-concurrency', daemon=True)
            self.thread.start()

    def evaluate(self):
        snap = self.gate.snapshot(self.slow, self.every)
        dt = snap['now'] - self.t_last
        busy = (snap['area'] - self.area_last) / dt if dt > 0 else float(snap['n'])
        r = http_retries(self.client)
        d = judge(snap['limit'], self.cap, snap['done'], snap['ages'], max(0, r - self.retries_last), busy, self.base)
        finished = snap['n_finished'] - self.fin_last
        self.t_last, self.area_last, self.fin_last, self.retries_last = snap['now'], snap['area'], snap['n_finished'], r
        self.base = d['base']
        line = adapt_line(d, dt, finished, snap['truncated'], self.slow, self.every)
        if d['new_window']:
            self.gate.set_limit(d['limit'], new_window=True)
            if self.meter is not None:
                self.meter.limit = d['limit']
            self.ups += d['limit'] > d['old']
            self.downs += d['limit'] < d['old']
            self.lo, self.hi = min(self.lo, d['limit']), max(self.hi, d['limit'])
        self.evals += 1
        self.history.append((d['verdict'], d['old'], d['limit']))
        log(line)
        return d

    def _loop(self):
        while not self.done.wait(self.every):
            if STOP.is_set():
                break
            try:
                self.evaluate()
            except Exception as e:  # noqa: BLE001
                log(f'!!! 并发调整出错，并发保持 {self.gate.limit}：{type(e).__name__}: {str(e)[:200]}')

    def close(self):
        self.done.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=5)


def conc_text(workers, adaptive):
    """日志和试跑统计里的并发说明。"""
    if not adaptive:
        return f'固定并发 {workers}（--no-adaptive）'
    return (f'并发从 {start_limit(workers)} 起动态调整，上限 {workers}，每 {ADAPT_EVERY} 秒评估一次（正常且用满时加 {WORKERS_STEP}，'
            f'明显降速时乘以 {WORKERS_CUT:g}，最低 {floor_limit(workers)}）')


class Ctx:
    """整次运行共用：客户端（同时在途的调用数由闸门 Gate 限定）、规则、调用缓存、调用线程池、计数。
    adaptive 为真时闸门的限额从 start_limit(workers) 起由 Adapter 动态调整（不超过 workers）；为假时固定为 workers。
    调用线程池按上限 workers 开（多出来的线程在闸门前等）。
    model、effort：当前模型名和思考强度（只用于这次新发的请求：进新请求的缓存键、记进它的缓存记录；真客户端的请求体用的是
    同一份 .env 的值）。查缓存时不管当前模型是谁，同一输入取缓存文件里最先出现的那条记录（见 call）。
    cache_path：调用缓存文件（output/extract/call_cache.jsonl）。"""

    def __init__(self, cache_path, workers, rules, client, model, effort, adaptive=False):
        self.client, self.rules, self.workers, self.model, self.effort = client, rules, workers, model, effort or ''
        self.client.body['temperature'] = TEMPERATURE
        self.sig = call_sig(rules, model, self.effort)
        self.psig = mix_sig(rules)
        self._sigs = {}  # (模型, 思考强度) → call_sig（读缓存时验证记录用）
        self.cache = CallCache(cache_path, any_key=self.rec_any_key)
        if self.cache.bad:
            log(f'!!! 调用缓存 {CACHE_NAME} 里有 {self.cache.bad} 行不完整或不合法（多半是进程被杀时写了一半），已跳过')
        self.adaptive = bool(adaptive)
        self.gate = Gate(start_limit(workers) if self.adaptive else workers)
        self.meter = InflightMeter(self.gate.limit)  # 日志里的“上限”显示当时的限额（Adapter 调整时改 meter.limit）
        self.raw_chat = self.meter.wrap(self.client.chat)
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.adapter = Adapter(self.gate, client, workers, meter=self.meter) if self.adaptive else None
        self.lock, self.inflight = threading.Lock(), {}
        self.n = Counter()  # calls、hits、new、requests、failed、prompt/completion/reasoning_tokens、slow
        self.peak, self.now = 0, 0  # 闸门内同时在途的请求数（自测检查不超过 workers）
        # 兜底：any_success = 本次运行里有过一次成功的新请求；在那之前失败的新请求数 fail_streak 到 FAIL_FAST_AFTER 时停下
        # （fail_fast 置真）。fatal_reason 记下让运行停下的根本原因（别的线程随后看到 STOP 抛出的只是“任务已停止”）。
        self.any_success, self.fail_streak, self.first_error, self.fail_fast, self.fatal_reason = False, 0, None, False, None

    def chat(self, system, user):
        """一次真正发给接口的请求：先过闸门（命中缓存的调用不走这里，不占名额、不进统计）；用时从拿到名额算到返回。"""
        tok = self.gate.acquire()
        try:
            if STOP.is_set():
                raise FatalAPIError('任务已因致命错误停止')
            with self.lock:
                self.now += 1
                self.peak = max(self.peak, self.now)
            try:
                return self.raw_chat(system, user)
            finally:
                with self.lock:
                    self.now -= 1
        finally:
            self.gate.release(tok)

    def conc_stats(self):
        """并发的变化：start、lo、hi、end、ups、downs、evals、max_over（放行时在途数 − 限额的最大值）、history。"""
        a, g = self.adapter, self.gate
        start = start_limit(self.workers) if self.adaptive else self.workers
        if a is None:
            return {'adaptive': False, 'start': start, 'lo': start, 'hi': start, 'end': g.limit, 'ups': 0, 'downs': 0,
                    'evals': 0, 'max_over': g.max_over, 'history': []}
        return {'adaptive': True, 'start': start, 'lo': a.lo, 'hi': a.hi, 'end': g.limit, 'ups': a.ups, 'downs': a.downs,
                'evals': a.evals, 'max_over': g.max_over, 'history': list(a.history)}

    def conc_summary(self):
        """运行结束时的并发说明。"""
        s = self.conc_stats()
        if not s['adaptive']:
            return f'固定并发 {self.workers}'
        return (f'并发从 {s["start"]} 起动态调整（上限 {self.workers}）：最低 {s["lo"]}、最高 {s["hi"]}、结束时 {s["end"]}，'
                f'加了 {s["ups"]} 次、减了 {s["downs"]} 次（评估 {s["evals"]} 次）')

    def request(self, task, key):
        """发请求（同 r8 的 Caller.call）：回复不合法、截断、不是数组时用同样的输入再问，一共最多 PARSE_TRIES 次；
        接口报错（LLMClient 自己退避重发用完后）不再重问，记失败。成功的写缓存。"""
        user = fill_user(self.rules.prompt, task)
        attempts, result, is_obj = [], None, False
        for _ in range(PARSE_TRIES):
            t0 = time.time()
            try:
                content, finish, usage = self.chat(self.rules.prompt['System'], user)
                err = None
            except FatalAPIError:
                raise
            except Exception as e:  # noqa: BLE001
                content, finish, usage, err = '', None, {}, f'{type(e).__name__}: {str(e)[:200]}'
            det = usage.get('completion_tokens_details') or {}
            att = {'reply': content, 'finish': finish, 'prompt_tokens': usage.get('prompt_tokens', 0),
                   'completion_tokens': usage.get('completion_tokens', 0), 'seconds': round(time.time() - t0, 2),
                   'error': err, 'reasoning_tokens': det.get('reasoning_tokens') if isinstance(det, dict) else None}
            attempts.append(att)
            with self.lock:
                self.n['requests'] += 1
                self.n['slow'] += att['seconds'] >= STREAM_IDLE
            if err and is_config_error(err):  # 配置类错误：整次运行停下，不记成未完成
                reason = f'配置类的接口错误（重试也没用）：{err}。{CONFIG_HINT}'
                with self.lock:
                    self.fatal_reason = self.fatal_reason or reason
                STOP.set()
                raise FatalAPIError(reason)
            if err:
                break
            try:
                if finish == 'length':
                    raise ValueError('输出被截断')
                result, is_obj = parse_factor_array(content)
                break
            except ValueError as e:
                att['parse_error'] = str(e)[:200]
        rec = {'key': key, 'target': task['target'], 'sentence': task['sentence'], 'logic_words': task['logic_words'],
               'prev': task['prev'], 'next': task['next'],
               'model': self.model, 'reasoning_effort': self.effort, 'temperature': TEMPERATURE,
               'attempts': attempts, 'result': result, 'reply_is_object': is_obj, 'failed': result is None,
               'prompt_tokens': sum(a['prompt_tokens'] for a in attempts),
               'completion_tokens': sum(a['completion_tokens'] for a in attempts),
               'reasoning_tokens': (sum(a['reasoning_tokens'] or 0 for a in attempts)
                                    if any(a.get('reasoning_tokens') is not None for a in attempts) else None),
               'seconds': round(sum(a['seconds'] for a in attempts), 2)}
        trip = None
        with self.lock:
            self.n['new'] += 1
            self.n['failed'] += rec['failed']
            for k in ('prompt_tokens', 'completion_tokens'):
                self.n[k] += rec[k]
            self.n['reasoning_tokens'] += rec['reasoning_tokens'] or 0
            if not rec['failed']:
                if not self.fail_fast:
                    self.any_success = True
            elif not self.any_success:  # 兜底：还没有一次成功时累计失败
                self.fail_streak += 1
                last = attempts[-1] if attempts else {}
                self.first_error = self.first_error or (last.get('error') or last.get('parse_error') or '失败')[:200]
                if self.fail_streak >= FAIL_FAST_AFTER and not self.fail_fast:
                    self.fail_fast = True
                    trip = (f'前 {FAIL_FAST_AFTER} 次新请求全部失败，多半是接口或配置问题，例如：{self.first_error}。{CONFIG_HINT}')
                    self.fatal_reason = self.fatal_reason or trip
        if trip:
            STOP.set()
            raise FatalAPIError(trip)
        if not rec['failed']:
            self.cache.put(rec)
        return rec

    def any_key(self, task):
        """一次调用的不含模型的键：提示词、温度 + 目标词、目标句、逻辑词、上一句、下一句。"""
        return call_key(self.psig, task)

    def rec_any_key(self, r):
        """缓存记录 → 不含模型的键；记录的键按它自己记的模型、思考强度和当前的提示词、温度重算对不上时（更早的提示词留下的、
        别的温度的），或缺 prev、next、model 字段时，返回 None（不进索引）。"""
        if 'prev' not in r or 'next' not in r or not r.get('model'):
            return None
        me = (r['model'], r.get('reasoning_effort') or '')
        if me not in self._sigs:
            self._sigs[me] = call_sig(self.rules, *me)
        task = {'target': r['target'], 'sentence': r['sentence'], 'logic_words': r['logic_words'], 'prev': r['prev'], 'next': r['next']}
        if call_key(self._sigs[me], task) != r['key']:
            return None
        return self.any_key(task)

    def call(self, task):
        """一次调用：命中缓存直接返回——不管当前模型是谁，同一输入一律取缓存文件里最先出现的那条记录（先查不含模型的键的
        索引；查不到，比如那条记录没进索引，再按当前模型的精确键查），回复和记录里的模型都取那条的，所以重建、加深、换模型
        都不改变已经有过回复的调用的结果；同一个键已在途时等它的结果；都没有才用当前模型发请求。返回的记录带 cache_hit。"""
        key = call_key(self.sig, task)
        with self.lock:
            self.n['calls'] += 1
            hit = self.cache.get_any(self.any_key(task))
            if hit is None:
                hit = self.cache.get(key)
            if hit is not None:
                self.n['hits'] += 1
                if (hit.get('model'), hit.get('reasoning_effort') or '') != (self.model, self.effort):
                    self.n['hits_other'] += 1
                return {**hit, 'failed': False, 'cache_hit': True}
            slot = self.inflight.get(key)
            leader = slot is None
            if leader:
                slot = self.inflight[key] = {'event': threading.Event(), 'rec': None}
        if not leader:
            slot['event'].wait()
            if slot['rec'] is None:
                if STOP.is_set():
                    raise FatalAPIError('任务已因致命错误停止')
                raise RuntimeError('同一调用的另一次请求出错')
            if slot['rec']['failed']:  # 在途的那次最终失败：这次也记未完成（不算命中缓存）
                return {**slot['rec'], 'cache_hit': False}
            with self.lock:
                self.n['hits'] += 1
            return {**slot['rec'], 'cache_hit': True}
        try:
            slot['rec'] = self.request(task, key)
        finally:
            slot['event'].set()
            with self.lock:
                self.inflight.pop(key, None)
        return {**slot['rec'], 'cache_hit': False}

    def call_many(self, tasks):
        """一层的全部调用并行提交，全部返回后：有致命错误抛出；最终失败的调用（含出了异常的）返回 failed 为真、带 error（出错原因）
        的记录（不进缓存），这篇是否整篇失败由 process 按 MAX_FAILED_CALLS 判断。"""
        futs = [self.pool.submit(self.call, t) for t in tasks]
        recs, fatal = [], None
        for t, f in zip(tasks, futs):
            try:
                rec = f.result()
            except FatalAPIError as e:
                fatal = fatal or e
                rec = None
            except Exception as e:  # noqa: BLE001
                rec = failed_rec(t, f'{type(e).__name__}: {str(e)[:200]}', self.model, self.effort)
            if rec is not None and rec['failed'] and not rec.get('error'):
                last = rec['attempts'][-1] if rec['attempts'] else {}
                rec = {**rec, 'error': (last.get('error') or last.get('parse_error') or '失败')[:200]}
            recs.append(rec)
        if fatal is not None:
            raise fatal
        return recs

    def close(self):
        if self.adapter is not None:  # 先停评估线程（不再改限额、不再记“并发调整：”）
            self.adapter.close()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.meter.close()
        self.cache.close()


# ==================== 一篇研报 ====================

class Report:
    """一篇研报：rid、meta（元数据表的一行）、rows（句子行 (sent_id, para_id, sent_in_para, text)）；抽完或读回存档后挂上
    result（可写进存档的 dict）；本次运行处理的另挂 cache_hits（每次调用是否命中缓存）、run_info。"""

    def __init__(self, rid, meta, rows):
        self.rid, self.meta, self.rows = rid, meta, rows
        self.result, self.cache_hits, self.run_info = None, None, None


def serialize(doc, res, model, effort):
    """expand 的结果 → 存档和输出用的 dict（只含 JSON 原生类型）。每次调用记 model、reasoning_effort：回复实际出自哪个模型
    （命中别的模型的缓存时是那个模型；记录里没有时、以及未完成的调用，用当前的 model、effort）；stats 的 model、
    reasoning_effort 按各次调用汇总（mix_label：一种时就是它，几种时按调用次数从多到少用顿号连接；没有调用时为空字符串——
    这篇的结果不出自任何模型；版本 4 的旧存档里这种研报记的是当时的模型，读回时不改）。
    思考强度为空时是空字符串。"""
    effort = effort or ''
    calls = []
    for c in res['calls']:
        t, rec = c['task'], c['rec']
        calls.append({'target': t['target'], 'sent_id': t['sid'], 'layer': t['layer'], 'logic_words': list(t['logic_words']),
                      'model': rec.get('model') or model,
                      'reasoning_effort': (rec.get('reasoning_effort') or '') if rec.get('model') else effort,
                      'result': rec['result'], 'n_raw_factors': len(rec['result'] or []), 'n_accepted': len(c['good']),
                      'failed': bool(rec['failed']), 'error': rec.get('error') if rec['failed'] else None,
                      'reply_is_object': bool(rec.get('reply_is_object')), 'prompt_tokens': rec['prompt_tokens'],
                      'completion_tokens': rec['completion_tokens'],
                      # 未完成的调用常常没有 usage（思考 token 为 None）：记 0，免得整列因为一个空值变成浮点
                      'reasoning_tokens': (rec.get('reasoning_tokens') or 0) if rec['failed'] else rec.get('reasoning_tokens'),
                      'seconds': rec['seconds']})
    edges = [{'cause': e['cause'], 'effect': e['effect'], 'layer': e['layer'], 'sent_id': e['sid'],
              'logic_words': list(e['logic_words']), 'raw_factor': e['factor'], 'factor_sq': e['factor_sq'],
              'trimmed': bool(e['trimmed']), 'guard': bool(e['guard']), 'sentence': doc.sent(e['sid'])['show'],
              'factor_sent_id': e['factor_sid'], 'factor_sentence': doc.sent(e['factor_sid'])['show']}
             for e in res['edges']]
    pairs = {(e['cause'], e['effect']) for e in edges}
    indeg, outdeg = Counter(b for a, b in pairs), Counter(a for a, b in pairs)
    nodes = [{'node': n['name'], 'is_seed': bool(n['is_seed']), 'layer': n['layer'], 'status': n['status'],
              'n_sentences': len(n['sents']), 'n_ask_sentences': len(n['ask_sents']), 'n_calls': len(n['calls']),
              'n_unexpanded': len(n['unexpanded']), 'n_in_edges': indeg[n['name']], 'n_out_edges': outdeg[n['name']]}
             for n in res['nodes'].values()]
    layers = [n['layer'] for n in nodes]
    tok = lambda k: sum(c[k] or 0 for c in calls)
    stats = {'n_sentences': len(doc.sents), 'n_calls': len(calls),
             'n_empty_replies': sum(1 for c in calls if c['result'] == []), 'n_edges': len(pairs), 'n_nodes': len(nodes),
             'max_layer': max(layers) if layers else None, 'capped': bool(res['cap_hit']),
             'n_pending_calls': res['pending_calls'], 'n_failed_calls': sum(1 for c in calls if c['failed']),
             'prompt_tokens': tok('prompt_tokens'), 'completion_tokens': tok('completion_tokens'),
             'reasoning_tokens': tok('reasoning_tokens'), 'model': mix_label([c['model'] for c in calls], ''),
             'reasoning_effort': mix_label([c['reasoning_effort'] for c in calls], '')}
    out = {'depth': res['depth'], 'calls': calls, 'edges': edges, 'nodes': nodes, 'stats': stats,
           'unfinished': list(res['unfinished']), 'pending': list(res['pending']),
           'layer_stats': res['layer_stats'], 'rejected_by_reason': dict(Counter(x['reason'] for x in res['rejected']))}
    return json.loads(json.dumps(out, ensure_ascii=False))  # 和读回的存档完全同型


def process(ctx, r, depth):
    """一篇研报：建 Doc，逐层展开到 depth 层（每层的调用交给 ctx.call_many 并行）。最终失败的调用记为未完成、照常往下做；
    未完成的超过 MAX_FAILED_CALLS 次时（这一层做完后）抛 ReportFailed；致命错误照常抛出。"""
    if STOP.is_set():
        raise FatalAPIError('任务已停止')
    t0 = time.time()
    doc = Doc(r.rid, r.rows, ctx.rules)
    hits, errs = [], []

    def call_many(tasks):
        recs = ctx.call_many(tasks)
        hits.extend(bool(x['cache_hit']) for x in recs)
        errs.extend(f'{t["target"]} × 第 {t["sid"]} 句（第 {t["layer"]} 层）：{x["error"][:150]}'
                    for t, x in zip(tasks, recs) if x['failed'])
        if len(errs) > MAX_FAILED_CALLS:
            raise ReportFailed(f'未完成的调用 {len(errs)} 次，超过 MAX_FAILED_CALLS={MAX_FAILED_CALLS}，例如：' + ' ／ '.join(errs[:3]))
        return recs
    res = expand(doc, CAP, call_many, depth=depth)
    r.result = serialize(doc, res, ctx.model, ctx.effort)
    r.cache_hits = hits
    r.run_info = {'n_calls': len(hits), 'n_hits': sum(hits), 'n_failed': len(errs), 'errors': errs,
                  'seconds': round(time.time() - t0, 1)}
    return r


def layer0_calls(r, rules):
    """第 0 层的调用数（试跑统计、排序用）。"""
    try:
        return len(layer0(Doc(r.rid, r.rows, rules))[0])
    except ValueError:
        return 0


# ==================== 存档 ====================

def archive_base(rules, depth):
    """存档指纹的公共部分（各篇再加上句子文字的哈希）。不含模型名和思考强度（不同模型的结果混用）。"""
    return text_hash(str(ARCHIVE_VERSION), rules.texts['prompt'], rules.texts['seeds'], rules.texts['logic'],
                     rules.texts['change'], f'temperature={TEMPERATURE}', f'cap={CAP}',
                     f'depth={depth}', f'context={rules.context}', f'context_max_chars={rules.context_max_chars}')


def archive_sig(r, base):
    return text_hash(base, hashlib.sha1('\x1e'.join(x[3] or '' for x in r.rows).encode('utf-8')).hexdigest())


def archive_path(archives, rid):
    """这篇的存档文件 <archives>/<report_id>.json（report_id 含奇怪字符时用它的 md5 前 16 位作文件名）。"""
    key = rid if re.fullmatch(r'[A-Za-z0-9_-]{4,80}', rid) else hashlib.md5(rid.encode('utf-8')).hexdigest()[:16]
    return Path(archives) / f'{key}.json'


def read_archive(archives, r, sig):
    """读这篇的存档，有效时挂到 r.result 上、返回真：存档的 report_id 对得上、archive_version = ARCHIVE_VERSION、指纹等于 sig。
    其余（没有存档、读不了、版本或指纹不同）都当作没有存档。"""
    path = archive_path(archives, r.rid)
    if not path.exists():
        return False
    try:
        obj = json.loads(path.read_text(encoding='utf-8'))
        if obj['report_id'] != r.rid or obj.get('archive_version') != ARCHIVE_VERSION or obj['sig'] != sig:
            return False
        r.result = obj['result']
    except Exception:  # noqa: BLE001
        return False
    return True


def write_archive(archives, r, sig):
    path = archive_path(archives, r.rid)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps({'sig': sig, 'report_id': r.rid, 'archive_version': ARCHIVE_VERSION, 'result': r.result},
                              ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def archived_ids(archives):
    """存档目录里有文件的研报 ID（存档里记的 report_id；读不了的文件跳过）。"""
    out = set()
    for p in Path(archives).glob('*.json') if Path(archives).exists() else []:
        try:
            out.add(json.loads(p.read_text(encoding='utf-8'))['report_id'])
        except Exception:  # noqa: BLE001
            continue
    return out


# ==================== 样本和处理范围 ====================

def constituents(cfg):
    """config.json 的 universe：index_stock.parquet 里指数 index_code 在 dates 各期的成分股（6 位代码）的并集。某一期一只都没有时
    报错（日期写错了，或成分股表还没有那一期）。"""
    idx = pd.read_parquet(cfg.index_stock, columns=['date', 'code', 'index_code'])
    idx = idx[idx.index_code == cfg.index_code]
    out, miss = set(), []
    for d in cfg.universe_dates:
        codes = set(idx[idx.date == d].code)
        if not codes:
            miss.append(d)
        out |= codes
    if miss:
        raise SystemExit(f'{cfg.index_stock} 里指数 {cfg.index_code} 在这些日期没有成分股：{"、".join(miss)}'
                         '（config.json 的 universe.dates 要写成分股表里有的日期，格式 YYYYMMDD）')
    return out


def universe(cfg, meta=None):
    """样本：text 步骤的元数据表里 status 为 ok、能识别公司的个股研报（in_library），且股票代码前 6 位在成分股并集里。
    返回 ({report_id: 元数据行 dict}, 说明文字)。"""
    meta = read_reports(cfg) if meta is None else meta
    cons = constituents(cfg)
    rows = [r for r in meta.to_dict('records') if r['status'] == 'ok']
    keep = {r['report_id']: r for r in rows if in_library(r) and r['stock_code'][:6] in cons}
    note = (f'样本：元数据表有正文的 {len(rows)} 篇里，能识别公司的个股研报、且属于指数 {cfg.index_code} 在 '
            f'{"、".join(cfg.universe_dates)} 的成分股并集（{len(cons)} 家）的 {len(keep)} 篇'
            f'（{len({r["stock_code"][:6] for r in keep.values()})} 家公司）')
    return keep, note


def final_report_ids(final_dir):
    """最终数据集 reports.parquet 里已有的 report_id；目录里还没有这张表时为空集。"""
    path = Path(final_dir) / 'reports.parquet'
    return set(pq.read_table(path, columns=['report_id'])['report_id'].to_pylist()) if path.exists() else set()


def listing(items, n=20):
    items = list(items)
    return '、'.join(items[:n]) + (f' 等 {len(items)} 篇' if len(items) > n else '')


def load_reports(cfg, ids, info):
    """读这些研报的句子行，返回按 report_id 排序的 Report 列表（没有句子的研报 rows 为空）。info：{report_id: 元数据行}。"""
    rows = defaultdict(list)
    if ids:
        df = load_sentences(cfg, sorted(ids), {rid: info[rid]['shard'] for rid in ids})
        for rid, sid, pid, idx, text in zip(df['report_id'], df['sent_id'], df['para_id'], df['sent_in_para'], df['text']):
            rows[rid].append((int(sid), int(pid), int(idx), text))
    return [Report(rid, info[rid], rows.get(rid, [])) for rid in sorted(ids)]


def record_any_key(rules):
    """缓存记录 → 不含模型的键（同 Ctx.rec_any_key，不需要 .env；试跑统计查缓存用）。"""
    psig, sigs = mix_sig(rules), {}

    def key(r):
        if 'prev' not in r or 'next' not in r or not r.get('model'):
            return None
        me = (r['model'], r.get('reasoning_effort') or '')
        if me not in sigs:
            sigs[me] = call_sig(rules, *me)
        task = {'target': r['target'], 'sentence': r['sentence'], 'logic_words': r['logic_words'], 'prev': r['prev'], 'next': r['next']}
        if call_key(sigs[me], task) != r['key']:
            return None
        return call_key(psig, task)
    return key


def dry_run_calls(cfg, todo, rules):
    """试跑统计：待抽研报第 0 层的调用里，调用缓存已有的、同一次运行里重复（只发一次）的、预计要新发的请求数。不读 .env。"""
    cache = CallCache(cfg.call_cache, any_key=record_any_key(rules), fix_tail=False)
    psig, seen, n, hits, dup = mix_sig(rules), set(), 0, 0, 0
    for r in todo:
        try:
            tasks = layer0(Doc(r.rid, r.rows, rules))[0][:CAP]
        except ValueError:
            continue
        for t in tasks:
            n += 1
            k = call_key(psig, t)
            if cache.get_any(k) is not None:
                hits += 1
            elif k in seen:
                dup += 1
            else:
                seen.add(k)
    return n, hits, dup, cache.n_lines


def depth_text(depth):
    """日志里的深度说明。"""
    if depth is None:
        return '不限（往回追到没有新因素为止）'
    if depth == 1:
        return '1 层（只问第 0 层的目标词，即财务种子词）'
    return f'{depth} 层（只问第 0 层到第 {depth - 1} 层的目标词）'


# ==================== 主流程 ====================

def run(cfg, report_ids=None, limit=None, dry_run=False, retry_failed=False, workers=None, adaptive=None, final_dir=None,
        skip_final=True, client=None, model=None, effort=None):
    """extract 步骤（参数说明见文件开头）。final_dir：最终数据集目录（默认 config 的 logic_chain_dir；命令行 --out-dir 覆盖），
    里面 reports.parquet 已有的研报不抽。workers、adaptive：覆盖 config.json 的 workers、adaptive。
    下面三个只给离线自测（selftest.py）用，命令行不提供：skip_final=False 时不跳过最终数据集里已有的研报（自测把它们在临时目录里
    重抽一遍、导出后和最终数据集比对）；client、model、effort：假客户端和固定的模型名、思考强度（给了 model 就不读 .env）。
    返回 dict：todo（这次要抽的篇数）、finished（这次做完存档的篇数）、failed、counts（调用计数）、peak、concurrency、ready
    （有有效存档、还不在最终数据集里、等 export 的篇数）；试跑统计时返回 todo、in_final、ready、calls、cache_hits、duplicates、todo_ids。"""
    t0 = time.time()
    depth = check_depth(DEPTH)
    check_context(CONTEXT)
    info, lib_note = universe(cfg)
    final_dir = Path(final_dir) if final_dir else cfg.final_dir
    final = final_report_ids(final_dir) if skip_final else set()
    by_upper = {rid.upper(): rid for rid in info}
    if report_ids:
        unknown = [x for x in report_ids if x.upper() not in by_upper]
        if unknown:  # 不报错：--step all 时同一份 --report-ids 也交给 text，里面常有不是个股研报的
            print(f'注意：--report-ids 里有 {len(unknown)} 篇不在样本里（ID 写错了、text 还没处理、不是能识别公司的个股研报，'
                  f'或不在成分股里），不抽：{listing(unknown)}')
        scope = {by_upper[x.upper()] for x in report_ids if x.upper() in by_upper}
    else:
        scope = set(info)
    in_final = scope & final
    reports = load_reports(cfg, scope - final, info)
    rules = Rules()
    adaptive = cfg.adaptive if adaptive is None else bool(adaptive)
    base = archive_base(rules, depth)  # 不含模型：哪个模型做的存档都算数
    sigs = {r.rid: archive_sig(r, base) for r in reports}
    done = {r.rid: r for r in reports if read_archive(cfg.archives, r, sigs[r.rid])}
    holed = [r for r in reports if r.rid in done and r.result['stats']['n_failed_calls']]  # 存档里有未完成的调用
    n_holes = sum(r.result['stats']['n_failed_calls'] for r in holed)
    prev = {}  # 重试的研报原来的存档结果：重试时整篇失败就退回它
    if retry_failed:
        for r in holed:
            prev[r.rid] = r.result
            del done[r.rid]
    todo = [r for r in reports if r.rid not in done]
    n_left = len(todo)
    if limit is not None:
        todo = todo[:limit]  # reports 按 report_id 排序
    l0 = {r.rid: layer0_calls(r, rules) for r in todo}
    todo.sort(key=lambda r: (-l0[r.rid], r.rid))  # 第 0 层调用多的先开始
    summary = (f'{"按 --report-ids 只看 " + str(len(scope)) + " 篇；" if report_ids else ""}'
               f'最终数据集（{final_dir}）里已有、跳过 {len(in_final)} 篇'
               + ('' if skip_final else '（自测：不跳过最终数据集里的研报）')
               + f'；其余 {len(reports)} 篇里已有有效存档（做完了、等 export）{len(done) + len(prev)} 篇，还要抽 {n_left} 篇'
               + (f'，按 --limit 这次抽 {len(todo)} 篇' if limit is not None and n_left > len(todo) else '')
               + f'（{sum(len(r.rows) for r in todo)} 句，其中 {sum(1 for r in todo if not l0[r.rid])} 篇没有要问的句子），'
               f'第 0 层调用合计 {sum(l0.values())} 次（深度 1：这就是全部调用数；每篇最多 {CAP} 次；命中调用缓存的不发请求）'
               + (f'；有 {len(holed)} 篇存档带未完成的调用（合计 {n_holes} 次）'
                  + ('，加了 --retry-failed：这几篇重新走一遍（已算在要抽的里；已成功的调用走缓存）' if retry_failed
                     else '，默认不重试；要在导出之前重试加 --retry-failed') if holed else ''))
    if dry_run:
        print(lib_note)
        print(f'温度 {TEMPERATURE}；上下文：前后各 {rules.context} 句，每句最多 {rules.context_max_chars} 字；深度 {depth_text(depth)}')
        print(summary)
        n, hits, dup, n_lines = dry_run_calls(cfg, todo, rules)
        print(f'调用缓存 {cfg.call_cache.name} 现有 {n_lines} 行；要抽的研报第 0 层调用 {n} 次，其中缓存里已有 {hits} 次、'
              f'和同一次运行里别的调用输入完全相同（只发一次）{dup} 次，预计新发请求 {n - hits - dup} 次'
              '（另有解析不合格时的重问、接口层的退避重发）')
        by_c = defaultdict(lambda: [0, 0])
        for r in todo:
            x = by_c[(r.meta.get('stock_code'), r.meta.get('company'))]
            x[0], x[1] = x[0] + 1, x[1] + l0[r.rid]
        rows = sorted(by_c.items(), key=lambda kv: (-kv[1][1], kv[0]))
        if rows:
            print(f'要抽的研报按公司（第 0 层调用最多的 {min(len(rows), 20)} 家，共 {len(rows)} 家）：')
        for (code, name), (k, c) in rows[:20]:
            print(f'  {code} {name}：{k} 篇，第 0 层调用 {c} 次')
        print('只做了统计，没有读 .env、没有调用大模型、没有写文件；去掉 --dry-run 才开始抽取')
        return {'dry_run': True, 'todo': len(todo), 'in_final': len(in_final), 'ready': len(done) + len(prev), 'calls': n,
                'cache_hits': hits, 'duplicates': dup, 'todo_ids': sorted(r.rid for r in todo)}
    cfg.archives.mkdir(parents=True, exist_ok=True)
    set_log_path(cfg.log)
    if not todo:
        log(f'没有要抽的研报：{lib_note}；{summary}')
        return {'todo': 0, 'finished': 0, 'failed': {}, 'counts': {}, 'peak': 0, 'concurrency': {}, 'ready': len(done)}
    env = None
    if model is None:
        env = load_env(cfg.env_file)
        model, effort = env_model(env)
    effort = effort or ''
    if workers is None:
        workers = cfg.workers
    if workers is None:
        env = env if env is not None else load_env(cfg.env_file)
        workers = default_workers(env)
    workers = int(workers)
    model_note = (f'模型 {model}、思考强度 {effort or "（空）"}（取自 .env；只用于这次新发的请求，存档和调用缓存里别的模型的'
                  '结果照常使用）')
    log(f'===== 逻辑链抽取开始：输出 {cfg.extract_dir}；{model_note}、温度 {TEMPERATURE}、卡住 {STREAM_IDLE} 秒重发；'
        f'上下文前后各 {rules.context} 句、每句最多 {rules.context_max_chars} 字；深度 {depth_text(depth)}；{summary}；'
        f'{conc_text(workers, adaptive)} =====')
    log(lib_note)

    failed, fatal, ctx = {}, None, None
    if client is None:
        client = make_client(env if env is not None else load_env(cfg.env_file))
    ctx = Ctx(cfg.call_cache, workers, rules, client, model, effort, adaptive=adaptive)
    log(f'调用缓存 {CACHE_NAME} 现有 {ctx.cache.n_lines} 行（{len(ctx.cache.rows)} 个不同的键）')
    runner = ThreadPoolExecutor(max_workers=max(1, min(workers, len(todo))))
    futures = {runner.submit(process, ctx, r, depth): r for r in todo}
    pending, k, last_progress = set(futures), 0, time.time()
    held = []  # 做完了、带失败调用、但本次运行还没有一次成功的新请求时的研报：先不存档（兜底触发时整批丢掉）

    def commit(r):
        nonlocal k
        write_archive(cfg.archives, r, sigs[r.rid])
        done[r.rid] = r
        k += 1
        s, ri = r.result['stats'], r.run_info
        log(f'已做完 {k}/{len(todo)} 篇：{r.meta.get("company")} {r.meta.get("date")} {r.meta.get("broker")}（{r.rid[:8]}），'
            f'句子 {s["n_sentences"]}、调用 {ri["n_calls"]} 次（命中缓存 {ri["n_hits"]}）、边 {s["n_edges"]} 条、'
            f'未完成 {ri["n_failed"]} 次' + ('、碰到上限' if s['capped'] else '') + f'，用时 {ri["seconds"]:.0f} 秒；'
            f'累计调用 {ctx.n["calls"]} 次（新请求的调用 {ctx.n["new"]}、命中缓存 {ctx.n["hits"]}）')
        if ri['errors']:
            log(f'    {r.rid[:8]} 未完成的调用（不产生边、不进缓存，照常存档；导出之前可以用 --retry-failed 重试）：'
                + ' ／ '.join(ri['errors']))
    try:
        while pending:
            finished_now, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            for fut in finished_now:
                r = futures[fut]
                try:
                    fut.result()
                except (FatalAPIError, SystemExit) as e:
                    fatal = fatal or e
                    continue
                except Exception as e:  # noqa: BLE001
                    err = f'{type(e).__name__}: {e}'
                    failed[r.rid] = err
                    append_jsonl(cfg.failed, {'report_id': r.rid, 'error': err, 'time': time.strftime('%Y-%m-%d %H:%M:%S')})
                    if r.rid in prev:  # 重试时整篇失败：退回原来的存档（文件没动）
                        r.result, r.cache_hits = prev[r.rid], None
                        done[r.rid] = r
                        log(f'!!! {r.meta.get("company")} {r.rid} 重试时出错，保留原来的存档：{err[:300]}')
                    else:
                        log(f'!!! {r.meta.get("company")} {r.rid} 出错，不存档（下次运行重试）：{err[:300]}')
                    continue
                if r.run_info['n_failed'] and not (ctx.any_success and not STOP.is_set()):
                    held.append(r)
                    log(f'{r.meta.get("company")} {r.rid[:8]} 做完了，带 {r.run_info["n_failed"]} 次失败的调用；本次运行还没有一次'
                        '成功的新请求，先不存档（有了成功的新请求再存；前 '
                        f'{FAIL_FAST_AFTER} 次新请求全部失败或遇到配置类错误时不存）：' + ' ／ '.join(r.run_info['errors'])[:300])
                    continue
                commit(r)
            if held and ctx.any_success and not STOP.is_set():  # 有过成功的新请求：先前暂缓的研报照常存档（失败记为未完成）
                for r in held:
                    commit(r)
                held = []
            if pending and time.time() - last_progress >= PROGRESS_EVERY:
                last_progress = time.time()
                log(f'进度：已做完 {k}/{len(todo)} 篇（出错 {len(failed)} 篇），本次调用 {ctx.n["calls"]} 次（新请求的调用 '
                    f'{ctx.n["new"]}、命中缓存 {ctx.n["hits"]}），在途 {ctx.now} 个，用时 {time.time() - t0:.0f} 秒，'
                    f'当前并发 {ctx.gate.limit}')
    except KeyboardInterrupt:
        STOP.set()
        log(f'!!! 收到中断，立即退出：已做完 {k} 篇（都已存档），本次调用 {ctx.n["calls"]} 次（已成功的都在调用缓存里）；'
            '重新运行同一条命令接着跑')
        ctx.cache.close()
        os._exit(130)
    finally:
        runner.shutdown(wait=True, cancel_futures=True)
        ctx.close()
    if held and fatal is None and not STOP.is_set():  # 一直没有成功的新请求、但也没触发兜底（新请求不到 FAIL_FAST_AFTER 次）
        for r in held:
            commit(r)
        held = []
    if fatal is not None:
        reason = ctx.fatal_reason or fatal
        dropped = ''
        if held:
            dropped = (f'；本次运行一次成功的新请求都还没有时做完、带失败调用的 {len(held)} 篇不存档（下次运行重做）：'
                       + listing(f'{r.meta.get("company")} {r.rid[:8]}' for r in held))
        log(f'!!! 致命错误，已停止：{reason}{dropped}。其余已做完的研报都已存档、成功的调用都在缓存里，处理后重新运行即接着跑')
        raise SystemExit(1)
    n, c = ctx.n, ctx.client
    new_done = [done[r.rid] for r in todo if r.rid in done and r.rid not in failed]
    st = [r.result['stats'] for r in new_done]
    log(f'===== 结束：这次做完 {len(new_done)} 篇、出错 {len(failed)} 篇；这几篇合计调用 {sum(s["n_calls"] for s in st)} 次、'
        f'边 {sum(s["n_edges"] for s in st)} 条、未完成的调用 {sum(s["n_failed_calls"] for s in st)} 次；'
        f'本次调用 {n["calls"]} 次：命中缓存 {n["hits"]}（其中别的模型或思考强度的 {n["hits_other"]}）、'
        f'新请求的调用 {n["new"]}（其中失败 {n["failed"]}），实际发出请求 {n["requests"]} 次（含解析不合格的重问，不含接口层的'
        f'退避重发 {getattr(c, "http_retries", 0)} 次、其中网络错误或超时 {getattr(c, "timeouts", 0)} 次），单次请求用时不少于 '
        f'{STREAM_IDLE} 秒的 {n["slow"]} 次，同时在途最多 {ctx.peak} 个；{ctx.conc_summary()}；'
        f'新请求的输入 {n["prompt_tokens"]}、输出 {n["completion_tokens"]}、思考 {n["reasoning_tokens"]} tokens；'
        f'墙钟用时 {time.time() - t0:.0f} 秒 =====')
    if failed:
        log(f'出错 {len(failed)} 篇（记在 {cfg.failed.name}，下次运行重试）：' + listing(failed))
    log(f'有有效存档、等 export 的研报 {len(done)} 篇（存档在 {cfg.archives}）')
    return {'todo': len(todo), 'finished': len(new_done), 'failed': dict(failed), 'counts': dict(n), 'peak': ctx.peak,
            'concurrency': ctx.conc_stats(), 'ready': len(done)}
