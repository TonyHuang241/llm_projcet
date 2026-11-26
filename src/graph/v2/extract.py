"""抽取版本 v2 的因果逻辑链抽取。提示词见本目录的 prompts/extract.md，规则参数（ARCHIVE_VERSION）在本目录的 __init__.py；
入口是 python run.py graph --version v2（选版本、选样本在 src/graph/__init__.py，再调用这里的 main）。

读文本版本 v2 的片段表（src/text/load.py 的 load_segments：每个片段是一串连续的含因果词的段落，正文是各段用换行连接，
带前一段末尾两句作上文，不带下文），每篇研报：
  1. 各片段互相独立、全部并行，每个片段调用一次大模型，抽出【正文】里明确写出的因果逻辑链 “A → B”
     （回复 {"chains": [{"cause", "effect", "quote"}]}，一条链一个原因、一个结果）。
  2. 校验（parse_chains）：cause、effect 规范化后不能为空、不超过 MAX_NODE_LEN 个字、两者不能相同；quote 要逐字出自片段的
     正文（允许省略号连接）；同一片段里 (cause, effect) 重复的只留第一条。合格的链另记 para_id：quote（省略号前的第一截）
     落在块里的哪一段，跨段时记块的第一段；以及 cause_src、effect_src：这个短语能在片段的哪一部分逐字找到（正文 / 上文，
     都找不到记“无”）——找不到不算不合格，只做标记。
  3. 一篇的全部片段做完即存档。没有任何片段的研报（没有段落命中因果词）不调用大模型，存一份空结果，照样进输出（链数为 0）。
到此为止：不建概念表、不统一节点、不建图、不删环。

调度（同 v1）：同时处理 workers 篇研报（线程池，一篇做完马上接着开始下一篇，片段多的先开始），同时在途的大模型调用也限定为
workers 个（信号量）；各篇的片段交给共用线程池并行调用。

库和处理范围（同 v1）：库（output/graph/v2/）的全集是全部能识别公司的个股研报（src/graph/store.py 的 in_library），每次只处理
targets 里的研报：缺有效存档的才抽，其余只读存档；写输出时写库里全部有有效存档的研报。targets 为空时不抽取、只用存档重写输出。

每篇研报做完即存档到 <库>/cache/reports/（JSON，带指纹：ARCHIVE_VERSION、提示词全文、公司、这篇全部片段的 para_from / para_to /
before / text），重跑时存档有效的直接读回；各次调用缓存在 cache/chain_cache.jsonl（键 = 提示词指纹 + 公司 + before + text），
重新处理的研报只补做缺少的调用。某一篇有调用失败时不存档、不进输出，记到 cache/failed_reports.jsonl，下次运行重试；
余额不足、鉴权失败让整个运行停下。

输出（<库>/data/，即 output/graph/v2/data/；不写查看页面和 graphs/）：
  chains.parquet     每条逻辑链一行：report_id、stock_code、seg_no、para_id（quote 所在的段落）、chain_no（片段内的序号，
                     从 1 开始）、cause、effect、quote、cause_src、effect_src
  segments.parquet   每个处理过的片段一行：report_id、stock_code、seg_no、para_from、para_to、n_paras、keywords、
                     n_chars（正文字数：各段字数之和，不算连接用的换行）、n_chains
  reports.parquet    每篇研报一行：report_id、company、stock_code、date、broker、title、report_type、quarter（与 v1 的研报表
                     同名同义）、n_segments、n_segments_with_chain、n_chains、n_chars（这篇全部片段正文的字数）、
                     n_hit_paragraphs（命中因果词的段落数）
  cache/             调用缓存、各篇存档、出错记录、进度日志 progress.log
"""
import hashlib
import json
import re
import shutil
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq

from src.graph.store import in_library
from src.llm import (LLM, STOP, Cache, CallFailed, FatalAPIError, InflightMeter, append_jsonl, load_env, log,  # noqa: F401
                     parse_json, set_log_path, text_hash, with_feedback)
from src.text.load import load_segments, quarter_of, select_reports

from . import ARCHIVE_VERSION, TEXT_VERSION, WORKERS
from .common import DagOut, fill, name_key, norm_name, quote_in, squash, too_many, write_parquet

PROMPT_FILE = Path(__file__).resolve().parent / 'prompts' / 'extract.md'
STEP = '抽取'  # 提示词有 “抽取-System”“抽取-User” 两节
MAX_NODE_LEN = 40  # cause、effect 的字数上限（规范化后）
MIN_QUOTE = 6  # quote 至少这么多个字（去掉空白和引号后）
SLOW_CALL = 120  # 一次调用超过这么多秒就在日志里记一笔（便于发现输出过长、被截断）
SRC_LABELS = (('正文', 'text'), ('上文', 'before'))  # cause_src、effect_src 的取值（按这个顺序查），都找不到记“无”
EMPTY_CONTEXT = '（无）'  # 上文为空时填进提示词的文字
ELLIPSIS_RE = re.compile(r'…+|\.{3,}')  # quote 里连接几截原文的省略号（同 common.py 的 quote_in）


# ==================== prompt、调用 ====================

def load_prompts():
    """按二级标题切分 prompt 文件，返回 {标题: 内容}。"""
    out, cur = {}, None
    for line in PROMPT_FILE.read_text(encoding='utf-8').splitlines():
        if line.startswith('## '):
            cur = line[3:].strip()
            out[cur] = []
        elif cur:
            out[cur].append(line)
    out = {k: '\n'.join(v).strip() for k, v in out.items()}
    lack = [f'{STEP}-{p}' for p in ('System', 'User') if f'{STEP}-{p}' not in out]
    if lack:
        raise SystemExit(f'{PROMPT_FILE} 中缺少这些节：{"、".join(lack)}')
    return out


class Ctx:
    """整次运行共用：大模型（同时在途的调用数用信号量限定为 workers）、prompt、调用缓存、并行调用片段的线程池。"""

    def __init__(self, env, out, workers):
        self.llm, self.prompts, self.out, self.workers = LLM(env), load_prompts(), out, workers
        self.sig = text_hash(self.prompts[f'{STEP}-System'], self.prompts[f'{STEP}-User'])
        self.cache = Cache(out.cache / 'chain_cache.jsonl')
        self.pool, self.lock, self.retry_errors = None, threading.Lock(), []
        self.meter = InflightMeter(workers)  # 每分钟在日志里记一行在途调用数，确认并发一直是满的
        sem, raw = threading.BoundedSemaphore(workers), self.meter.wrap(self.llm.client.chat)

        def chat(*a, **kw):  # 统一在这里限定并发
            with sem:
                if STOP.is_set():
                    raise FatalAPIError('任务已因致命错误停止')
                t = time.time()
                content, finish, usage = raw(*a, **kw)
            dt = time.time() - t
            if finish == 'length' or dt > SLOW_CALL:
                log(f'!!! 一次调用用了 {dt:.0f} 秒，finish_reason={finish}，输出 {usage.get("completion_tokens")} tokens')
            return content, finish, usage
        self.llm.client.chat = chat

    def ask(self, company, seg):
        """一个片段：有缓存直接返回；否则调用（不合格时带上错误说明重试，用完重试次数后用 strict=False 取合格的部分）并写缓存。"""
        key = text_hash(self.sig, company, seg['before'], seg['text'])
        hit = self.cache.get(key)
        if hit is not None:
            return hit

        def checked(content):  # 记下不合格的原因，结束时汇总
            try:
                return parse_chains(content, seg)
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                with self.lock:
                    self.retry_errors.append(str(e)[:200])
                log(f'!!! 回复不合格（{seg["report_id"]} 第 {seg["seg_no"]} 个片段），重做：{str(e)[:150]}')
                raise
        user = fill(self.prompts[f'{STEP}-User'], company=company, before=seg['before'] or EMPTY_CONTEXT, text=seg['text'])
        res = self.llm.ask(self.prompts[f'{STEP}-System'], with_feedback(user), checked,
                           lambda c: parse_chains(c, seg, strict=False))
        self.cache.put(key, res, report_id=seg['report_id'], seg_no=seg['seg_no'])
        return res


# ==================== 回复校验 ====================

def find_src(phrase, seg):
    """短语去掉空白引号后能在片段的哪一部分逐字找到：正文、上文（按这个顺序查），都找不到返回“无”。"""
    s = squash(phrase)
    return next((label for label, k in SRC_LABELS if s and s in squash(seg.get(k))), '无')


def seg_paras(seg):
    """片段正文切回各段：[(para_id, 段落文字)]，编号从 para_from 到 para_to（text 是各段用换行连接的）。"""
    return list(enumerate(seg['text'].split('\n'), seg['para_from']))


def quote_para(quote, seg):
    """quote 落在块里的哪一段：取第一个包含 quote 第一截（按省略号切开后的第一截）的段落；都对不上时（quote 跨段）取 para_from。"""
    first = next((p for p in ELLIPSIS_RE.split(squash(quote)) if p), '')
    return next((pid for pid, t in seg_paras(seg) if first and first in squash(t)), seg['para_from'])


def parse_chains(content, seg, strict=True):
    """一个片段的回复 -> 合格的逻辑链 [{chain_no, para_id, cause, effect, quote, cause_src, effect_src}]（chain_no 从 1 开始，
    para_id 见 quote_para）。不合格：cause 或 effect 为空、超过 MAX_NODE_LEN 个字、两者相同（name_key）；quote 不是逐字出自
    片段正文。同一片段里 (cause, effect) 重复的只留第一条。strict 时不合格的条数多到 too_many 就抛出 ValueError（附前几条说明
    让模型重做），否则丢掉不合格的。"""
    obj = parse_json(content, dict)
    items = obj.get('chains')
    if not isinstance(items, list):
        raise ValueError('回复应是 {"chains": [...]}，chains 是数组')
    out, seen, errs = [], set(), []
    for it in items:
        if not isinstance(it, dict):
            continue
        cause, effect = norm_name(it.get('cause')), norm_name(it.get('effect'))
        if not cause or not effect:
            errs.append('有逻辑链缺少 cause 或 effect')
            continue
        long = [x for x in (cause, effect) if len(x) > MAX_NODE_LEN]
        if long:
            errs.append(f'“{"”“".join(x[:20] + "…" for x in long)}”超过 {MAX_NODE_LEN} 个字，只摘指因素及其变化的短语')
            continue
        if name_key(cause) == name_key(effect):
            errs.append(f'“{cause}”的原因和结果相同')
            continue
        quote = str(it.get('quote') or '').strip()
        if not quote_in(quote, seg['text'], MIN_QUOTE):
            errs.append(f'{cause} → {effect} 的 quote 不是逐字摘自【正文】：{quote[:40]}')
            continue
        k = (name_key(cause), name_key(effect))
        if k in seen:
            continue
        seen.add(k)
        out.append({'chain_no': len(out) + 1, 'para_id': quote_para(quote, seg), 'cause': cause, 'effect': effect,
                    'quote': quote, 'cause_src': find_src(cause, seg), 'effect_src': find_src(effect, seg)})
    if strict and too_many(errs, len(items)):
        raise ValueError('；'.join(errs[:8]))
    return out


# ==================== 一篇研报 ====================

class Report:
    """一篇研报：rid、meta（元数据表里的研报信息）、segs（片段表的行，按 seg_no 排序）；抽完后挂上 results、stats。"""

    def __init__(self, rid, meta, segs):
        self.rid, self.meta, self.segs = rid, meta, segs


def company_of(r):
    return r.meta.get('company') or '未知'


def process(ctx, r):
    """一篇研报：各片段并行调用。有一个片段调用失败就抛出（其余片段的结果已缓存）；没有片段的研报不调用大模型。"""
    if STOP.is_set():
        raise FatalAPIError('任务已停止')
    futs = [ctx.pool.submit(ctx.ask, company_of(r), s) for s in r.segs] if r.segs else []
    results, err = [], None
    for s, f in zip(r.segs, futs):
        try:
            results.append({'seg_no': s['seg_no'], 'chains': f.result()})
        except FatalAPIError:
            raise
        except Exception as e:  # 等其余片段都做完（结果写进缓存），再把这一篇记为出错
            err = err or e
    if err is not None:
        raise err
    r.results = results
    r.stats = report_stats(r)
    return r


def seg_chars(s):
    """片段正文的字数：各段字数之和，不算连接各段的换行。"""
    return len(s['text']) - s['text'].count('\n')


def report_stats(r):
    n = [len(x['chains']) for x in r.results]
    return {'n_segments': len(r.segs), 'n_segments_with_chain': sum(1 for k in n if k), 'n_chains': sum(n),
            'n_chars': sum(seg_chars(s) for s in r.segs), 'n_hit_paragraphs': sum(s['n_paras'] for s in r.segs)}


# ==================== 存档 ====================

def archive_base():
    return text_hash(str(ARCHIVE_VERSION), PROMPT_FILE.read_text(encoding='utf-8'))


def archive_sig(r, base):
    return text_hash(base, r.meta.get('company') or '',
                     *(f'{s["para_from"]}\x1e{s["para_to"]}\x1e{s["before"]}\x1e{s["text"]}' for s in r.segs))


def archive_path(out, rid):
    """一篇研报的存档（按名称前两个字符分子目录，同 v1）。"""
    key = rid if re.fullmatch(r'[A-Za-z0-9_-]{4,80}', rid) else hashlib.md5(rid.encode('utf-8')).hexdigest()[:16]
    return out.reports / key[:2].lower() / f'{key}.json'


RESULT_FIELDS = ('results', 'stats')


def read_archive(out, r, sig):
    path = archive_path(out, r.rid)
    if not path.exists():
        return False
    try:
        obj = json.loads(path.read_text(encoding='utf-8'))
        if obj['sig'] != sig:
            return False
        for k in RESULT_FIELDS:
            setattr(r, k, obj[k])
    except Exception:
        return False
    return True


def write_archive(out, r, sig):
    path = archive_path(out, r.rid)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps({'sig': sig, **{k: getattr(r, k) for k in RESULT_FIELDS}}, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


# ==================== 输出 ====================

META_KEYS = ('company', 'stock_code', 'date', 'broker', 'title', 'report_type')
CHAIN_COLS = ['report_id', 'stock_code', 'seg_no', 'para_id', 'chain_no', 'cause', 'effect', 'quote', 'cause_src', 'effect_src']
SEGMENT_COLS = ['report_id', 'stock_code', 'seg_no', 'para_from', 'para_to', 'n_paras', 'keywords', 'n_chars', 'n_chains']
REPORT_COLS = ['report_id', *META_KEYS, 'quarter', 'n_segments', 'n_segments_with_chain', 'n_chains', 'n_chars',
               'n_hit_paragraphs']


def write_outputs(out, finished):
    """写出三张表（各列见文件开头）。片段的段落范围和 keywords 取这次读到的片段表（存档有效说明片段文字没变）。"""
    chain_rows, seg_rows, report_rows = [], [], []
    for r in finished:
        meta = {k: r.meta.get(k) or '' for k in META_KEYS}
        code, segs = meta['stock_code'], {s['seg_no']: s for s in r.segs}
        for x in r.results:
            s = segs[x['seg_no']]
            seg_rows.append({'report_id': r.rid, 'stock_code': code, 'seg_no': x['seg_no'],
                             **{k: s[k] for k in ('para_from', 'para_to', 'n_paras', 'keywords')},
                             'n_chars': seg_chars(s), 'n_chains': len(x['chains'])})
            for c in x['chains']:
                chain_rows.append({'report_id': r.rid, 'stock_code': code, 'seg_no': x['seg_no'], **c})
        report_rows.append({'report_id': r.rid, **meta, 'quarter': quarter_of(meta['date']), **r.stats})
    write_parquet([{k: x[k] for k in CHAIN_COLS} for x in chain_rows], out.data / 'chains.parquet', CHAIN_COLS)
    write_parquet(seg_rows, out.data / 'segments.parquet', SEGMENT_COLS)
    write_parquet([{k: x[k] for k in REPORT_COLS} for x in report_rows], out.data / 'reports.parquet', REPORT_COLS)


def share_text(counter, total):
    """{取值: 个数} -> “正文 80.0%、上文 5.0%…”（按 SRC_LABELS 的顺序，“无”在最后）。"""
    keys = [label for label, _ in SRC_LABELS] + ['无']
    return '、'.join(f'{k} {counter[k] / max(total, 1):.1%}' for k in keys)


# ==================== 主流程 ====================

def clear_results(out):
    """清空上一次的结果和各篇存档（调用缓存保留，重做不花钱）。"""
    for path in (out.data, out.reports):
        if path.exists():
            shutil.rmtree(path)
    for path in (out.failed, out.log):
        path.unlink(missing_ok=True)


def output_report_ids(out):
    """输出目录的研报表里现有哪些研报。"""
    path = out.data / 'reports.parquet'
    return set(pq.read_table(path, columns=['report_id'])['report_id'].to_pylist()) if path.exists() else set()


def sample_ids(ids, limit, seed):
    """在 ids 里按种子随机抽 limit 篇（按 md5(种子:report_id) 排序取前 limit 篇，同一个种子下抽得少的总是抽得多的子集，
    同 src/text/load.py 的 load_reports）。"""
    return set(sorted(ids, key=lambda rid: hashlib.md5(f'{seed}:{rid}'.encode('utf-8')).hexdigest())[:limit])


def listing(items, n=20):
    """日志里列举时最多列 n 个。"""
    items = list(items)
    return '、'.join(items[:n]) + (f' 等 {len(items)} 篇' if len(items) > n else '')


def main(out_dir, targets=(), workers=WORKERS, limit=None, seed=0, fresh=False, dry_run=False, archived_only=False, note='',
         text_version=TEXT_VERSION):
    """out_dir：本版本的库；targets：这次要处理的研报 ID（大小写不敏感，要在库的全集里），空表示不抽取、只用存档重写输出；
    workers：同时在途的大模型调用数，也是同时在处理的研报篇数；limit、seed：在 targets 里按种子随机抽多少篇（sample_ids）；
    fresh：先清空库里的结果和全部存档（调用缓存保留；确认由调用方负责）；dry_run：只统计，不调用大模型；
    archived_only：只用已有的存档写输出、不调用大模型，没有有效存档的研报这次不进输出；
    note：调用方对处理范围的说明（写进日志）；text_version：读哪个文本版本的元数据表和片段表（默认本版本的 TEXT_VERSION）。
    库的现有结果里如果有研报的存档按这次的参数对不上（提示词或片段文字变了），写输出会把它们去掉，
    这时改成试跑：只抽取 targets 里缺存档的研报、在日志里报告，不存档、不写输出。"""
    t0 = time.time()
    out = DagOut(out_dir)
    info, lib_note = select_reports(text_version, in_library)
    segs = load_segments(text_version, info)
    reports = [Report(rid, info[rid], segs.get(rid, [])) for rid in sorted(info)]
    lib_note += (f'（库的全集：能识别公司的个股研报），其中有片段（段落含因果词）的 {sum(1 for r in reports if r.segs)} 篇、'
                 f'{sum(len(r.segs) for r in reports)} 个片段（{sum(s["n_paras"] for r in reports for s in r.segs)} 个命中段落）')
    by_upper = {r.rid.upper(): r.rid for r in reports}
    unknown = [x for x in targets if x.upper() not in by_upper]
    if unknown:
        raise SystemExit(f'{lib_note}；这些研报不在库的全集里（ID 写错了，或不是能识别公司的个股研报）：{listing(unknown)}')
    only = {by_upper[x.upper()] for x in targets}
    if limit is not None:
        only = sample_ids(only, limit, seed)
        note += f'；按种子 {seed} 随机抽 {len(only)} 篇试跑'
    if fresh and not dry_run:
        clear_results(out)
    targets = [r for r in reports if r.rid in only]  # 这次要处理的研报（统计和日志按它算）
    base = archive_base()
    sigs = {r.rid: archive_sig(r, base) for r in reports}
    done = {r.rid: r for r in reports if read_archive(out, r, sigs[r.rid])}
    todo = sorted((r for r in targets if r.rid not in done), key=lambda r: (-len(r.segs), r.rid))
    lost = sorted(rid for rid in output_report_ids(out) if rid not in done and rid not in only)
    trial = bool(lost)
    n_seg = sum(len(r.segs) for r in todo)
    summary = (f'这次要处理 {len(targets)} 篇研报（{len({r.meta["stock_code"] for r in targets})} 家公司）：已有有效存档 '
               f'{len(targets) - len(todo)} 篇，待抽 {len(todo)} 篇（其中 {sum(1 for r in todo if not r.segs)} 篇没有片段、不调用大模型）、'
               f'{n_seg} 个片段（每个片段一次调用）、{sum(s["n_paras"] for r in todo for s in r.segs)} 个命中段落，'
               f'片段正文 {sum(seg_chars(s) for r in todo for s in r.segs)} 字、'
               f'连上文 {sum(len(s["before"]) + seg_chars(s) for r in todo for s in r.segs)} 字；'
               f'库里现有有效存档 {len(done)} 篇')
    trial_note = (f'试跑：库的现有结果里有 {len(lost)} 篇的存档按这次的参数对不上（提示词或片段文字变了），写输出会把它们'
                  '去掉；所以只抽取待抽的研报、在日志里报告，不存档、不写输出')
    if dry_run:
        print(lib_note)
        if note:
            print(note.lstrip('；'))
        print(summary)
        by_c = defaultdict(lambda: [0, 0, 0])
        for r in todo:
            x = by_c[(r.meta['stock_code'], r.meta['company'])]
            x[0], x[1], x[2] = x[0] + 1, x[1] + len(r.segs), x[2] + sum(seg_chars(s) for s in r.segs)
        rows = sorted(by_c.items(), key=lambda kv: (-kv[1][0], kv[0]))
        if rows:
            print(f'待抽的研报按公司（篇数最多的 {min(len(rows), 20)} 家，共 {len(rows)} 家）：')
        for (code, name), (n, k, c) in rows[:20]:
            print(f'  {code} {name}：{n} 篇，{k} 个片段，正文 {c} 字')
        if trial:
            print(trial_note)
        if fresh:
            print(f'--fresh 会先清空 {out.data} 和 {out.reports}（库里全部 {len(done)} 篇的存档），调用缓存保留')
        print('只做了统计，没有调用大模型；去掉 --dry-run 才开始抽取')
        return
    out.make()
    set_log_path(out.log)
    if archived_only and todo:
        archived_note = (f'只用存档：{len(todo)} 篇没有有效存档，这次不抽、不进输出：'
                         + listing(f'{r.meta["company"]} {r.rid[:8]}' for r in todo))
        todo = []
    else:
        archived_note = ''
    need_llm = any(r.segs for r in todo)
    env = load_env() if need_llm else None  # 有要调用的片段时才读 .env、建大模型客户端
    log(f'===== 因果逻辑链抽取开始：库 {out.root}' + (f'，模型 {env["MODEL"]}' if env else '') + f'；{summary}；并发 {workers} =====')
    log(lib_note + note)
    if trial:
        log(trial_note + '；例如：' + listing(lost))
    if archived_note:
        log(archived_note)

    failed, fatal, ctx = {}, None, None
    if todo:
        if need_llm:
            ctx = Ctx(env, out, workers)
            ctx.pool = ThreadPoolExecutor(max_workers=workers)
        runner = ThreadPoolExecutor(max_workers=max(1, min(workers, len(todo))))
        try:
            futures = {runner.submit(process, ctx, r): r for r in todo}
            for k, fut in enumerate(as_completed(futures), 1):
                r = futures[fut]
                try:
                    fut.result()
                except (FatalAPIError, SystemExit) as e:
                    fatal = fatal or e
                    continue
                except Exception as e:
                    err = f'{type(e).__name__}: {e}'
                    failed[r.rid] = err
                    append_jsonl(out.failed, {'report_id': r.rid, 'error': err, 'time': time.strftime('%Y-%m-%d %H:%M:%S')})
                    log(f'!!! {r.rid} 出错，不存档、不进输出（下次运行重试）：{err[:300]}')
                    continue
                if not trial:
                    write_archive(out, r, sigs[r.rid])
                done[r.rid] = r
                calls = ctx.llm.usage['calls'] if ctx else 0
                log(f'已做完 {k}/{len(todo)} 篇：{r.meta["company"]} {r.meta["date"]} {r.meta["broker"]}，'
                    f'片段 {r.stats["n_segments"]} 个、逻辑链 {r.stats["n_chains"]} 条；累计调用 {calls} 次，用时 {time.time() - t0:.0f} 秒')
        finally:
            runner.shutdown(wait=True, cancel_futures=True)
            if ctx:
                ctx.pool.shutdown(wait=True, cancel_futures=True)
                ctx.meter.close()
    if fatal is not None:
        log(f'!!! 致命错误，已停止：{fatal}。已做完的研报都已存档，处理后重新运行即接着跑')
        raise SystemExit(1)
    if trial:
        log(f'===== 试跑结束：做完 {len(todo) - len(failed)} 篇、出错 {len(failed)} 篇，各篇的片段数和链数见上面；'
            f'没有存档，{out.data} 没有改动；用时 {time.time() - t0:.0f} 秒 =====')
        return
    finished = [done[r.rid] for r in reports if r.rid in done]
    if not finished:
        raise SystemExit('库里没有有效存档的研报，见上面的日志')
    write_outputs(out, finished)
    st = [r.stats for r in finished]
    n_segs, n_chains = sum(s['n_segments'] for s in st), sum(s['n_chains'] for s in st)
    src = {k: Counter(c[k] for r in finished for x in r.results for c in x['chains']) for k in ('cause_src', 'effect_src')}
    msg = (f'===== 结束：输出库里全部 {len(finished)} 篇（这次新抽 {len(todo) - len(failed)} 篇、出错 {len(failed)} 篇）；'
           f'平均每篇片段 {n_segs / len(st):.1f} 个、逻辑链 {n_chains / len(st):.1f} 条；'
           f'没有抽出任何链的片段占 {(n_segs - sum(s["n_segments_with_chain"] for s in st)) / max(n_segs, 1):.1%}；'
           f'原因出处：{share_text(src["cause_src"], n_chains)}；结果出处：{share_text(src["effect_src"], n_chains)}；')
    if ctx:
        u = ctx.llm.usage
        msg += (f'本次调用 {u["calls"]} 次（不合格重试 {u["retries"]} 次），输入 {u["prompt_tokens"]} tokens、'
                f'输出 {u["completion_tokens"]} tokens；')
    else:
        msg += '没有调用大模型；'
    log(msg + f'用时 {time.time() - t0:.0f} 秒 =====')
    if ctx and ctx.retry_errors:
        log(f'回复不合格、让模型重做 {len(ctx.retry_errors)} 次，例如：' + ' ／ '.join(ctx.retry_errors[:3]))
    log(f'结果数据在 {out.data}（chains、segments、reports.parquet）')
