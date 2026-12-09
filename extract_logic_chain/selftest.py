"""离线自测（不联网、不读 .env、不调用大模型、不写 academic_data）：

    python extract_logic_chain/selftest.py --work-dir <临时目录> [--n 30] [--seed 0] [--config 路径]

全部产物写在 --work-dir 下（自测用的配置把 output_dir、最终数据集目录都指向这里，env_file 指向一个不存在的文件）；原始 txt 和
最终数据集只读。开始和结束时对最终数据集目录里的文件算 sha256，变了就报错。分五部分：
  A. text 的增量：把几篇原始 txt 复制到 <work>/raw/2024/、<work>/raw/2025/ 下（另造一个年份），分两次处理，确认第二次只处理新的、
     重跑什么都不处理；改一个文件、删一个文件、新加一个文件后只处理改了的和新的，删掉的不进表；2025 目录下的发布日期取 2025；
     两个年份目录里有同名文件时报错。
  B. 回放抽取：从最终数据集里挑 n 篇（只用一个模型的；按固定种子挑，含调用失败过的、没有提问的、因素出自前后句的），对它们跑
     text（只处理这几篇的 txt），再用假客户端抽取：假客户端按最终数据集 queries.parquet 记的模型回答回放（提示词由最终数据集的
     sentences、queries 独立拼出来，作为键；factors 为空值的模拟成接口失败）。按最终数据集记的模型分组跑（模型名进每次调用的记录）。
     自测专用的 skip_final=False 让 extract 不跳过最终数据集里已有的研报。然后 export 到一个空目录，五张表和最终数据集里这几篇的行
     逐行逐列比较（列名、类型、顺序都比）。
  C. 断点接续：同样的命令再跑一遍，有存档，假客户端收到 0 次请求；删掉存档再跑，成功的调用全部命中调用缓存，只有失败过的调用
     （不进缓存）重新请求；加 retry_failed 再跑，只重走带未完成调用的那几篇、只请求那几次失败的调用。
  D. 跳过和合并：把最终数据集复制到 <work>/final_copy，从副本里删掉其中 2 篇；extract --dry-run 以真实的最终数据集为参照时这 n 篇
     全部跳过、要抽 0 篇，以副本为参照时只有这 2 篇要抽（它们有有效存档，所以算“等 export”）；export 到副本后，五张表和真实的
     最终数据集完全相同（行数、顺序、类型），其余行没有被动过。
  E. 最终数据集的 sha256 前后一致。
"""
import argparse
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))

from elc import Config  # noqa: E402
from elc import export, extract, text  # noqa: E402
from elc.common import fill  # noqa: E402
from elc.rules import ELLIPSIS, LW_SEP, NO_SENT, Rules  # noqa: E402

TABLES = list(export.SCHEMAS)
FAILS = []


def ok(cond, msg):
    print(('  [通过] ' if cond else '  [失败] ') + msg)
    if not cond:
        FAILS.append(msg)


def sha_dir(d):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(d).iterdir()) if p.is_file()}


def make_config(base, work):
    """自测用的配置：数据路径同 base（原始 txt、成分股表只读），最终数据集目录指向 <work>/final_copy，输出写 <work>/output，
    env_file 指向不存在的文件（保证不读 .env）。"""
    c = json.loads(Path(base.path).read_text(encoding='utf-8'))
    c['data']['logic_chain_dir'] = str(work / 'final_copy')
    c['env_file'] = str(work / 'no_such.env')
    c['output_dir'] = str(work / 'output')
    c['text_workers'] = 2
    c['text_shard_files'] = 10
    path = work / 'config_selftest.json'
    path.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding='utf-8')
    return Config(path)


# ==================== A. text 的增量 ====================

def test_text_incremental(base, work):
    print('A. text 的增量（原始 txt 复制到临时目录）')
    raw = work / 'raw'
    if raw.exists():
        shutil.rmtree(raw)
    src = sorted((base.raw_dir / '2024' / '03' / '01').glob('*.txt'))[:6]
    for i, f in enumerate(src):
        year = '2024' if i < 5 else '2025'
        dst = raw / year / '03' / '01' / f.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
    c = json.loads(Path(base.path).read_text(encoding='utf-8'))
    c['data']['raw_dir'] = str(raw)
    c['output_dir'] = str(work / 'output_text_incr')
    c['env_file'] = str(work / 'no_such.env')
    c['text_workers'], c['text_shard_files'] = 1, 2
    p = work / 'config_text_incr.json'
    p.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding='utf-8')
    cfg = Config(p)
    if cfg.out.exists():
        shutil.rmtree(cfg.out)
    n_shards = lambda: len(text.shard_ids(cfg.meta_shards))
    text.run(cfg, limit=3)
    ok(len(text.read_reports(cfg)) == 3 and n_shards() == 2, '第一次 --limit 3：元数据表 3 篇、2 个分片（每片 2 篇）')
    text.run(cfg)
    m = text.read_reports(cfg)
    ok(len(m) == 6 and n_shards() == 4, '第二次：只处理剩下的 3 篇，元数据表 6 篇、共 4 个分片')
    y25 = m[m.src_file.str.startswith('2025/')]
    ok(len(y25) == 1 and y25.date.iloc[0] == '20250301', f'2025 目录下的研报发布日期取 2025：{y25.date.tolist()}')
    files_before = text.scan(cfg)
    todo, cnt = text.select(files_before, text.read_records(cfg))
    ok(not todo, '重跑：待处理 0 个')
    f_changed = raw / '2024' / '03' / '01' / src[0].name
    with f_changed.open('ab') as fh:
        fh.write('\n这是自测追加的一句话，用来模拟原始文件被改动。\n'.encode('utf-8'))
    (raw / '2024' / '03' / '01' / src[1].name).unlink()
    extra = sorted((base.raw_dir / '2024' / '03' / '02').glob('*.txt'))[0]
    (raw / '2024' / '03' / '02').mkdir(parents=True, exist_ok=True)
    shutil.copy2(extra, raw / '2024' / '03' / '02' / extra.name)
    todo, cnt = text.select(text.scan(cfg), text.read_records(cfg))
    ok(cnt['changed'] == 1 and cnt['new'] == 1 and len(todo) == 2, f'改 1 个、删 1 个、新加 1 个后：待处理 {dict(cnt)}')
    text.run(cfg)
    m = text.read_reports(cfg)
    ok(len(m) == 6 and src[1].stem not in set(m.report_id) and extra.stem in set(m.report_id),
       '处理后元数据表 6 篇：删掉的不在表里，新加的在')
    ch = m[m.report_id == src[0].stem].iloc[0]
    ok(int(ch['shard']) == n_shards(), f'改动过的文件用新分片里的句子（shard = {ch["shard"]}）')
    dup = raw / '2025' / '03' / '01' / extra.name
    shutil.copy2(extra, dup)
    try:
        text.run(cfg)
        ok(False, '两个年份目录里有同名文件时应报错')
    except SystemExit as e:
        ok('不止一个文件' in str(e), '两个年份目录里有同名文件时报错停下')
    dup.unlink()


# ==================== B. 回放抽取 ====================

class ReplayClient:
    """假客户端：按提示词（User 全文）回放最终数据集里记的模型回答；factors 为空值的抛出 RuntimeError（模拟接口连续失败）。
    不认识的提示词也抛出 RuntimeError，并记在 missing 里（自测要求为空）。"""

    def __init__(self, system, answers):
        self.system, self.answers = system, answers
        self.body, self.http_retries, self.timeouts = {}, 0, 0
        self.n, self.missing = 0, []

    def chat(self, system, user, timeout=300):
        self.n += 1
        if system != self.system:
            self.missing.append('System 部分不同')
            raise RuntimeError('（自测）System 部分和提示词文件不同')
        if user not in self.answers:
            self.missing.append(user[:200])
            raise RuntimeError('（自测）不认识的提示词')
        ans = self.answers[user]
        if ans is None:
            raise RuntimeError('（自测）模拟接口连续失败')
        return json.dumps(ans, ensure_ascii=False), 'stop', {'prompt_tokens': 0, 'completion_tokens': 0}


def side(text_, which, mx):
    """上一句 / 下一句发给模型的样子（同 rules.context_part，这里由最终数据集的句子独立拼出）。"""
    if text_ is None:
        return NO_SENT
    if len(text_) <= mx:
        return text_
    return ELLIPSIS + text_[-mx:] if which == 'prev' else text_[:mx] + ELLIPSIS


def build_answers(final, ids, rules):
    """{User 全文: factors 列表或 None}：用最终数据集的 queries（目标词、句号、逻辑词、模型回答）和 sentences（目标句和前后句）
    按提示词模板拼出每次提问的 User，作为假客户端的键。返回 (answers, 冲突数)。"""
    q = final['queries'][final['queries'].report_id.isin(ids)]
    s = final['sentences'][final['sentences'].report_id.isin(ids)]
    n_sent = dict(zip(final['reports'].report_id, final['reports'].n_sentences))
    txt = {(a, int(b)): c for a, b, c in zip(s.report_id, s.sent_id, s.text)}
    mx = rules.context_max_chars
    answers, conflict = {}, 0
    for rid, target, sid, lw, fac in zip(q.report_id, q.target, q.sent_id, q.logic_words, q.factors):
        sid = int(sid)
        prev = txt[rid, sid - 1] if sid > 1 else None
        nxt = txt[rid, sid + 1] if sid < n_sent[rid] else None
        user = fill(rules.prompt['User'], target=target, logic_words=LW_SEP.join(lw), prev=side(prev, 'prev', mx),
                    sentence=txt[rid, sid], next=side(nxt, 'next', mx))
        val = None if fac is None else list(fac)
        if user in answers and answers[user] != val:
            conflict += 1
        answers.setdefault(user, val)
    return answers, conflict


def pick_ids(final, n, seed=0):
    """按固定种子挑 n 篇只用一个模型（或没有提问）的研报，尽量含调用失败过的、没有提问的、因素出自前后句的。"""
    r, q, e = final['reports'], final['queries'], final['edges']
    single = set(r[r.model.isna() | ~r.model.fillna('').str.contains('、')].report_id)
    key = lambda x: hashlib.md5(f'{seed}:{x}'.encode()).hexdigest()
    groups = [set(q[q.factors.isna()].report_id), set(r[r.n_queries == 0].report_id), set(e[e.factor_sent_id != e.sent_id].report_id)]
    out = []
    for g, k in zip(groups, (3, 2, 5)):
        out += [x for x in sorted(g & single - set(out), key=key)][:k]
    out += [x for x in sorted(single - set(out), key=key)][:max(0, n - len(out))]
    return sorted(out[:n])


def compare(final, got_dir, ids):
    """导出的五张表和最终数据集里这几篇的行逐行逐列比较（pyarrow 表：列名、类型、行序、取值）。返回 ({表名: 不同的说明},
    已知差异的说明)。已知差异只有一种：最终数据集里没有提问、却记着模型名的研报（v3 版本 4 的旧存档把当时的模型记在没有调用的
    研报上；版本 5 起和本子项目一样记空值），reports.model 这一格本子项目导出为空值。"""
    diffs, known = {}, []
    for k in TABLES:
        want_t = pq.read_table(final['dir'] / f'{k}.parquet')
        want_t = want_t.filter(pc.is_in(want_t['report_id'], value_set=pa.array(ids)))
        got_t = pq.read_table(got_dir / f'{k}.parquet')
        d = []
        if not got_t.schema.equals(want_t.schema):
            d.append(f'表结构不同：导出 {got_t.schema}，最终数据集 {want_t.schema}')
        elif got_t.num_rows != want_t.num_rows:
            d.append(f'行数不同：导出 {got_t.num_rows}，最终数据集 {want_t.num_rows}')
        elif not got_t.equals(want_t):
            rid = got_t['report_id'].to_pylist()
            nq = got_t['n_queries'].to_pylist() if k == 'reports' else None
            for c in got_t.column_names:
                g, w = got_t[c].to_pylist(), want_t[c].to_pylist()
                for i in (i for i in range(len(g)) if g[i] != w[i]):
                    if k == 'reports' and c == 'model' and nq[i] == 0 and g[i] is None:
                        known.append(f'reports.model（{rid[i]}，没有提问）：导出空值，最终数据集 {w[i]!r}')
                    else:
                        d.append(f'{c} 第 {i} 行（{rid[i]}）：导出 {g[i]!r}，最终数据集 {w[i]!r}')
        diffs[k] = d
    return diffs, known


def run_groups(cfg, final, ids, answers, system, skip_final=False, retry_failed=False):
    """按最终数据集记的模型分组跑 extract（假客户端），返回 (假客户端收到的请求数, 各组的返回)。"""
    model_of = dict(zip(final['reports'].report_id, final['reports'].model))
    groups = {}
    for rid in ids:
        m = model_of[rid]
        groups.setdefault(m if isinstance(m, str) and m else 'selftest-none', []).append(rid)  # 没有提问的研报：模型名用不上
    n, rets = 0, []
    for model, rids in sorted(groups.items()):
        client = ReplayClient(system, answers)
        ret = extract.run(cfg, report_ids=rids, workers=4, adaptive=False, skip_final=skip_final, client=client,
                          model=model, effort='', retry_failed=retry_failed)
        n += client.n
        rets.append(ret)
        if client.missing:
            FAILS.append(f'假客户端收到 {len(client.missing)} 个不认识的提示词，例如：{client.missing[0]}')
    return n, rets


def main(argv=None):
    ap = argparse.ArgumentParser(description='extract_logic_chain 离线自测')
    ap.add_argument('--work-dir', type=Path, required=True, help='临时目录（全部产物写在这里）')
    ap.add_argument('--n', type=int, default=30, help='回放抽取的篇数')
    ap.add_argument('--seed', type=int, default=0, help='挑研报的种子')
    ap.add_argument('--config', default=None)
    a = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, 'reconfigure'):
            s.reconfigure(encoding='utf-8')
    t0 = time.time()
    base = Config(a.config)
    work = a.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    real = base.final_dir
    if work == real or real in work.parents:
        raise SystemExit('--work-dir 不能在最终数据集目录里')
    h0 = sha_dir(real)
    print(f'最终数据集 {real} 的 sha256（自测前）：' + '，'.join(f'{k} {v[:12]}' for k, v in h0.items()))

    test_text_incremental(base, work)

    print('B. 回放抽取')
    cfg = make_config(base, work)
    for d in (cfg.out, cfg.final_dir, work / 'final_empty'):
        if d.exists():
            shutil.rmtree(d)
    final = {k: pd.read_parquet(real / f'{k}.parquet') for k in TABLES}
    final['dir'] = real
    ids = pick_ids(final, a.n, a.seed)
    r = final['reports'].set_index('report_id').loc[ids]
    print(f'  挑了 {len(ids)} 篇：提问 {int(r.n_queries.sum())} 次（其中失败 {int(final["queries"][final["queries"].report_id.isin(ids)].factors.isna().sum())} 次）、'
          f'没有提问的 {int((r.n_queries == 0).sum())} 篇；模型 {r.model.fillna("（空）").value_counts().to_dict()}')
    text.run(cfg, report_ids=ids)
    rules = Rules()
    answers, conflict = build_answers(final, ids, rules)
    ok(conflict == 0, f'由最终数据集拼出 {len(answers)} 个不同的提示词，同一提示词对应不同回答的 {conflict} 个')
    n1, rets = run_groups(cfg, final, ids, answers, rules.prompt['System'])
    n_failed = int(final['queries'][final['queries'].report_id.isin(ids)].factors.isna().sum())
    ok(sum(x['finished'] for x in rets) == len(ids), f'抽完 {sum(x["finished"] for x in rets)} 篇（应为 {len(ids)}），假客户端收到 {n1} 次请求')
    got_dir = work / 'final_empty'
    got_dir.mkdir()
    export.run(cfg, out_dir=got_dir)
    diffs, known = compare(final, got_dir, ids)
    for k, d in diffs.items():
        ok(not d, f'{k}.parquet 和最终数据集这 {len(ids)} 篇的行完全相同（列名、类型、行序、取值）'
           + ('' if not d else '：\n      ' + '\n      '.join(d[:20])))
    if known:
        print(f'  已知差异 {len(known)} 处（最终数据集里没有提问、却记着模型名的研报是 v3 版本 4 旧存档的写法；本子项目同 v3 '
              '版本 5，没有提问的研报 model 为空值）：\n      ' + '\n      '.join(known))

    print('C. 断点接续')
    n2, _ = run_groups(cfg, final, ids, answers, rules.prompt['System'])
    ok(n2 == 0, f'有存档时再跑：假客户端收到 {n2} 次请求（应为 0）')
    shutil.rmtree(cfg.archives)
    n3, rets3 = run_groups(cfg, final, ids, answers, rules.prompt['System'])
    hits = sum(x['counts'].get('hits', 0) for x in rets3)
    ok(n3 == n_failed, f'删掉存档再跑：成功的调用命中缓存 {hits} 次，只有失败过的调用重新请求 {n3} 次（失败的调用不进缓存，应为 {n_failed}）')
    n4, rets4 = run_groups(cfg, final, ids, answers, rules.prompt['System'], retry_failed=True)
    holed = sum(x['todo'] for x in rets4)
    ok(n4 == n_failed and holed == len(set(final['queries'][final['queries'].report_id.isin(ids) & final['queries'].factors.isna()].report_id)),
       f'--retry-failed：只重走带未完成调用的 {holed} 篇，重新请求 {n4} 次（应为 {n_failed}），其余走存档')

    print('D. 跳过和合并')
    copy = cfg.final_dir
    copy.mkdir(parents=True)
    removed = sorted(random.Random(1).sample(ids, 2))
    for k in TABLES:
        t = pq.read_table(real / f'{k}.parquet')
        t = t.filter(pc.invert(pc.is_in(t['report_id'], value_set=pa.array(removed))))
        pq.write_table(t, copy / f'{k}.parquet', compression='zstd')
    plan_real = extract.run(cfg, report_ids=ids, dry_run=True, final_dir=real)
    ok(plan_real['in_final'] == len(ids) and plan_real['todo'] == 0 and plan_real['ready'] == 0,
       f'以真实的最终数据集为参照：{len(ids)} 篇全部跳过（跳过 {plan_real["in_final"]}、要抽 {plan_real["todo"]}、等导出 {plan_real["ready"]}）')
    shutil.rmtree(cfg.archives)  # 去掉存档，看“要抽”的是哪几篇
    plan_copy = extract.run(cfg, report_ids=ids, dry_run=True)
    ok(plan_copy['todo_ids'] == removed and plan_copy['in_final'] == len(ids) - 2,
       f'以副本（删了 {removed}）为参照：只有这 2 篇要抽（{plan_copy["todo_ids"]}），第 0 层调用 {plan_copy["calls"]} 次、'
       f'缓存已有 {plan_copy["cache_hits"]} 次')
    run_groups(cfg, final, removed, answers, rules.prompt['System'], skip_final=True)  # 正常的跳过规则下只抽这 2 篇
    before = {k: pq.ParquetFile(copy / f'{k}.parquet').metadata.num_rows for k in TABLES}
    n_exp = export.run(cfg)  # 默认的最终数据集目录就是副本
    ok(n_exp == 2, f'export 到副本：导出 {n_exp} 篇（应为 2）')
    for k in TABLES:
        a_, b_ = pq.read_table(copy / f'{k}.parquet'), pq.read_table(real / f'{k}.parquet')
        ok(a_.schema.equals(b_.schema) and a_.equals(b_),
           f'{k}.parquet：{before[k]} + {a_.num_rows - before[k]} = {a_.num_rows} 行，和真实的最终数据集完全相同（含顺序、类型）')
    ok(export.run(cfg) == 0, '再 export 一次：没有要导出的，什么都不写')

    h1 = sha_dir(real)
    print('E. 最终数据集的 sha256')
    ok(h0 == h1, '自测前后完全相同：' + '，'.join(f'{k} {v[:12]}' for k, v in h1.items()))
    print(f'\n自测{"全部通过" if not FAILS else f"有 {len(FAILS)} 项没有通过"}（{time.time() - t0:.0f} 秒），产物在 {work}')
    if FAILS:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
