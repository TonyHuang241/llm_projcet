"""核对文本版本 v4 的产物（不调用大模型，只读 data/text/v3/、data/text/v4/）。

在仓库根目录运行：
    PYTHONIOENCODING=utf-8 C:/Users/win11/projects/.venv/Scripts/python.exe -m src.text.v4.verify [--report-id <ID>]

核对和统计：
  1. v4 段落表和 v3 段落表按 (report_id, para_id) 对齐后逐段文字完全相同，其余共有列也比；元数据表共有的列也比。
  2. 不用 clean.py 的代码，独立重算一遍：每篇把段落按空白拆成词（str.split()，段落交界处自然断开），相邻两个词首尾都是 ASCII
     字母或数字时用一个半角空格连接、否则直接连接，结果应等于该篇各句相连；同时记下每段第一个字符在整篇里的位置，据此重算每句的
     para_id（开头所在段落）、para_to（结尾所在段落）、sent_in_para、section，应与句子表相同。另查：sent_id 每篇从 1 起连续；
     没有空句；除每篇最后一句外，每句都以句号（可带后引号、后括号）结尾，且句中没有别的句号（切得不多不少）；句内没有换行，
     空白只出现在两个 ASCII 字母或数字之间、且只有一个半角空格；para_id ≤ para_to 且随 sent_id 不减；n_sentences 与句子表一致。
  3. 统计：全库句子数（v3 对 v4）、每篇句子数的分布、跨段落的句子数和占比、句子字数的分位数（v3 对 v4）、超过 300 字和
     超过 1000 字的句子数（v3 对 v4）、最长的 5 句。
  4. 指定研报（默认上海证券 2024-03-21 比亚迪）：句子数，并断言有一句同时包含被 v3 切开的两半，打印这句。
"""
import argparse
import re
import sys
from bisect import bisect_right

import numpy as np
import pandas as pd

from src.text.load import load_sentences, read_meta, read_paragraphs

BYD = '20335533-3710-5A33-83ED-911489212BB2'
BYD_PARTS = ('同时受益于公司新能源汽车销量的提升，', '2022年汽车业务营收占比达到76.57%。')
CLOSERS = '”’）)'
FULL_RE = re.compile(rf'[^。]+(?:。[{CLOSERS}]*)+|(?:。[{CLOSERS}]*)+')  # 非末句：句中没有别的句号，以句号（可带后引号、后括号）结尾
LAST_RE = re.compile(rf'{FULL_RE.pattern}|[^。]+')  # 末句：也可以是没有句号的剩余文字
BAD_WS_RE = re.compile(r'[^\S ]|  |(?<![A-Za-z0-9]) | (?![A-Za-z0-9])')  # 非半角空格的空白、连续空格、两边不都是字母数字的空格
ALNUM = set('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789')
END_RE = re.compile(rf'。[{CLOSERS}]*$')


def quantiles(s, qs=(0, .1, .25, .5, .75, .9, .95, .99, .999, 1)):
    v = np.quantile(np.asarray(s), qs)
    return '，'.join(f'{"最小" if q == 0 else "最大" if q == 1 else f"P{q * 100:g}"} {x:.0f}' for q, x in zip(qs, v))


def flatten(texts):
    """独立重算：段落列表 -> (去空白后的整篇字符串, 每段第一个字符在整篇里的位置)。"""
    out, starts, n = [], [], 0
    for t in texts:
        first = True
        for w in t.split():
            if out and out[-1][-1] in ALNUM and w[0] in ALNUM:
                out.append(' ')
                n += 1
            if first:
                starts.append(n)
                first = False
            out.append(w)
            n += len(w)
        if first:  # 整段都是空白（不应出现）：记成下一段的位置，查到时也会对不上
            starts.append(n)
    return ''.join(out), starts


def main():
    for st in (sys.stdout, sys.stderr):
        st.reconfigure(encoding='utf-8', errors='replace')
    ap = argparse.ArgumentParser()
    ap.add_argument('--report-id', default=BYD)
    args = ap.parse_args()
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(('[通过] ' if cond else '[不通过] ') + msg)

    # ---- 1. v4 段落表 vs v3 段落表
    p3, p4 = read_paragraphs(version='v3'), read_paragraphs(version='v4')
    print(f'段落表：v3 {len(p3)} 段 / {p3.report_id.nunique()} 篇；v4 {len(p4)} 段 / {p4.report_id.nunique()} 篇；'
          f'v4 的列 {list(p4.columns)}')
    check(list(p3.columns) == list(p4.columns), '段落表的列与 v3 相同')
    m = p3.merge(p4, on=['report_id', 'para_id'], how='outer', suffixes=('_3', '_4'), indicator=True)
    check((m['_merge'] == 'both').all(), f'(report_id, para_id) 两边完全一致（只在 v3：{(m["_merge"] == "left_only").sum()}，'
                                         f'只在 v4：{(m["_merge"] == "right_only").sum()}）')
    both = m[m['_merge'] == 'both']
    for c in [c for c in p4.columns if c not in ('report_id', 'para_id') and c in p3.columns]:
        a, b = both[c + '_3'], both[c + '_4']
        diff = ~((a == b) | (a.isna() & b.isna()))
        check(not diff.any(), f'段落表列 {c} 逐行相同（不同 {int(diff.sum())} 行）')
    del m, both
    r3, r4 = read_meta(version='v3'), read_meta(version='v4')
    mr = r3.merge(r4, on='report_id', how='outer', suffixes=('_3', '_4'), indicator=True)
    check((mr['_merge'] == 'both').all() and len(r3) == len(r4), f'元数据表研报集合一致（v3 {len(r3)} 行，v4 {len(r4)} 行）')
    common = [c for c in r4.columns if c in r3.columns and c not in ('report_id', 'n_sentences')]
    bad = [c for c in common if not ((mr[c + '_3'] == mr[c + '_4']) | (mr[c + '_3'].isna() & mr[c + '_4'].isna())).all()]
    check(not bad, f'元数据表共有的 {len(common)} 列（n_sentences 除外）逐行相同' + (f'（不同的列：{bad}）' if bad else ''))

    # ---- 2. 句子表：独立重算
    s = load_sentences('v4')
    print(f'\n句子表：{len(s)} 句 / {s.report_id.nunique()} 篇；列 {list(s.columns)}')
    check('para_to' in s.columns, 'load_sentences 读出了 para_to 列')
    p4 = p4.sort_values(['report_id', 'para_id'], kind='stable').reset_index(drop=True)
    para_groups = {rid: (g['para_id'].tolist(), g['text'].fillna('').tolist(), g['section'].fillna('').tolist())
                   for rid, g in p4.groupby('report_id', sort=False)}
    rids = s['report_id'].to_numpy()
    cut = np.flatnonzero(rids[1:] != rids[:-1]) + 1
    bounds = zip(np.r_[0, cut], np.r_[cut, len(s)])
    T, SID, PID, PTO, SIP, SEC = (s[c].tolist() for c in ('text', 'sent_id', 'para_id', 'para_to', 'sent_in_para', 'section'))
    fails = {k: [] for k in ('join', 'sent_id', 'empty', 'end', 'ws', 'order', 'para', 'sip', 'section')}
    covered = set()
    for a, b in bounds:
        rid = rids[a]
        covered.add(rid)
        pids, texts, secs = para_groups.get(rid, ([], [], []))
        doc, starts = flatten(texts)
        sents = T[a:b]
        if ''.join(sents) != doc:
            fails['join'].append(rid)
        if SID[a:b] != list(range(1, b - a + 1)):
            fails['sent_id'].append(rid)
        pos, seen = 0, {}
        prev_pid = 0
        for k, i in enumerate(range(a, b)):
            t = T[i]
            if not t:
                fails['empty'].append(rid)
                continue
            if not (LAST_RE if i == b - 1 else FULL_RE).fullmatch(t):
                fails['end'].append((rid, SID[i]))
            if BAD_WS_RE.search(t):
                fails['ws'].append((rid, SID[i]))
            if not (prev_pid <= PID[i] <= PTO[i]):
                fails['order'].append((rid, SID[i]))
            prev_pid = PID[i]
            first = pids[bisect_right(starts, pos) - 1] if starts else None
            last = pids[bisect_right(starts, pos + len(t) - 1) - 1] if starts else None
            if (PID[i], PTO[i]) != (first, last):
                fails['para'].append((rid, SID[i]))
            seen[PID[i]] = seen.get(PID[i], 0) + 1
            if SIP[i] != seen[PID[i]]:
                fails['sip'].append((rid, SID[i]))
            if first is not None and SEC[i] != secs[pids.index(first)]:
                fails['section'].append((rid, SID[i]))
            pos += len(t)
    no_sent = [rid for rid, (_, texts, _) in para_groups.items() if rid not in covered and flatten(texts)[0]]
    ex = lambda k: f'（例：{fails[k][:3]}）' if fails[k] else ''
    check(not fails['join'], f'每篇的段落独立重算去空白后等于各句相连（不等 {len(fails["join"])} 篇）{ex("join")}')
    check(not no_sent, f'有文字的研报都有句子（缺句子的 {len(no_sent)} 篇）')
    check(not fails['sent_id'], f'sent_id 每篇从 1 起连续（不连续 {len(fails["sent_id"])} 篇）')
    check(not fails['empty'], f'没有空句（{len(fails["empty"])} 句）')
    check(not fails['end'], f'除每篇最后一句外都以句号（可带后引号、后括号）结尾、句中没有别的句号（不符 {len(fails["end"])} 句）{ex("end")}')
    check(not fails['ws'], f'句内没有换行，空白只是两个 ASCII 字母或数字之间的一个半角空格（不符 {len(fails["ws"])} 句）{ex("ws")}')
    check(not fails['order'], f'para_id ≤ para_to 且 para_id 随 sent_id 不减（不符 {len(fails["order"])} 句）{ex("order")}')
    check(not fails['para'], f'para_id、para_to 等于独立重算的开头、结尾所在段落（不符 {len(fails["para"])} 句）{ex("para")}')
    check(not fails['sip'], f'sent_in_para 是开头落在同一段落的句子里的序号（不符 {len(fails["sip"])} 句）{ex("sip")}')
    check(not fails['section'], f'section 等于开头所在段落的小标题（不符 {len(fails["section"])} 句）{ex("section")}')
    per = s.groupby('report_id', sort=False).size()
    rr = r4.merge(per.rename('n').reset_index(), on='report_id', how='left').fillna({'n': 0})
    check((rr['n_sentences'] == rr['n']).all(), '元数据表 n_sentences 等于句子表里每篇的句数（没有句子的研报为 0）')
    del para_groups, p3, p4

    # ---- 3. 分布（v3 对 v4）
    print('\n===== 分布（v3 对 v4）=====')
    s3 = load_sentences('v3')
    per3 = s3.groupby('report_id', sort=False).size()
    print(f'全库句子：v3 {len(s3)} 句，v4 {len(s)} 句（v4 / v3 = {len(s) / len(s3):.3f}）')
    print(f'每篇句子数 v3：{quantiles(per3)}；平均 {per3.mean():.1f}')
    print(f'每篇句子数 v4：{quantiles(per)}；平均 {per.mean():.1f}')
    cross = s['para_to'] != s['para_id']
    span = s['para_to'] - s['para_id'] + 1
    print(f'跨段落的句子（v4）：{int(cross.sum())} 句，占 {cross.mean():.2%}；跨的段落数（含首尾）：'
          f'2 段 {int((span == 2).sum())}，3 段 {int((span == 3).sum())}，4 段及以上 {int((span >= 4).sum())}，最多 {int(span.max())} 段')
    L3, L4 = s3['text'].str.len(), s['text'].str.len()
    print(f'句子字数 v3（len）：{quantiles(L3)}；平均 {L3.mean():.1f}')
    L3c = s3['text'].str.replace(r'\s', '', regex=True).str.len()
    print(f'句子字数 v3（去空白）：{quantiles(L3c)}')
    print(f'句子字数 v4（len）：{quantiles(L4)}；平均 {L4.mean():.1f}')
    for k in (300, 1000):
        print(f'  超过 {k} 字的句子：v3 {int((L3 > k).sum())} 句（{(L3 > k).mean():.3%}），v4 {int((L4 > k).sum())} 句（{(L4 > k).mean():.3%}）')
    ends = s['text'].str.contains(END_RE)
    print(f'不以句号结尾的句子（v4，都应是每篇最后一句）：{int((~ends).sum())} 句')
    print('最长的 5 句（v4）：')
    for i in L4.sort_values(ascending=False, kind='stable').index[:5]:
        r = s.loc[i]
        print(f'  {r.report_id}  {L4[i]} 字  段{r.para_id}-{r.para_to}  {r.text[:60]}')
    del s3

    # ---- 4. 单篇
    one = s[s.report_id == args.report_id]
    meta = r4[r4.report_id == args.report_id]
    print(f'\n===== {args.report_id} {meta.company.iloc[0] if len(meta) else ""} {meta.broker.iloc[0] if len(meta) else ""} '
          f'{meta.date.iloc[0] if len(meta) else ""} =====')
    print(f'句子 {len(one)} 句（v3 {int(per3.get(args.report_id, 0))} 句）；跨段落的 {int((one.para_to != one.para_id).sum())} 句')
    if args.report_id == BYD:
        hit = one[one['text'].map(lambda t: all(x in t for x in BYD_PARTS))]
        check(len(hit) >= 1, f'有一句同时包含“{BYD_PARTS[0]}”和“{BYD_PARTS[1]}”')
        for r in hit.itertuples():
            print(f'  第 {r.sent_id} 句（段 {r.para_id}-{r.para_to}）：{r.text}')
    print('\n全部核对' + ('通过' if ok else '有不通过的项'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
