"""核对文本版本 v3 的产物（不调用大模型，只读 data/text/v2/、data/text/v3/）。

在仓库根目录运行：
    PYTHONIOENCODING=utf-8 C:/Users/win11/projects/.venv/Scripts/python.exe -m src.text.v3.verify [--report-id <ID>]

核对和统计：
  1. v3 段落表和 v2 段落表按 (report_id, para_id) 对齐后逐段文字完全相同（v2 多出的 keywords 列不算；其余共有列也比）；
     元数据表 v1 的各列也比。
  2. 每个段落的句子按 sent_in_para 顺序拼接起来等于段落文字去掉首尾空白；sent_id 每篇从 1 起连续，sent_in_para 每段从 1 起连续，
     section 等于段落的小标题，没有空白句，每个段落至少一句；元数据表的 n_sentences 等于句子表里的句数。
  3. 全库句子数、每篇句子数的分布；不以句号结尾的句子占比；句子字数的分位数、超过 300 字的句子数和最长的几句。
  4. 指定研报（默认公牛集团深度报告）的句子数、每句字数分布。
"""
import argparse
import re
import sys

import numpy as np
import pandas as pd

from src.text.load import load_sentences, read_meta, read_paragraphs

GONGNIU = 'DFFF3EC7-7597-558A-9F32-65843390C0B9'
END_RE = re.compile(r'。[”’）)]*$')  # 以句号（可带后引号、后括号）结尾
LONG = 300


def quantiles(s, qs=(0, .1, .25, .5, .75, .9, .95, .99, .999, 1)):
    v = np.quantile(s.to_numpy(), qs)
    return '，'.join(f'{"最小" if q == 0 else "最大" if q == 1 else f"P{q * 100:g}"} {x:.0f}' for q, x in zip(qs, v))


def main():
    for st in (sys.stdout, sys.stderr):
        st.reconfigure(encoding='utf-8', errors='replace')
    ap = argparse.ArgumentParser()
    ap.add_argument('--report-id', default=GONGNIU)
    args = ap.parse_args()
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(('[通过] ' if cond else '[不通过] ') + msg)

    # ---- 1. v3 段落表 vs v2 段落表
    p2, p3 = read_paragraphs(version='v2'), read_paragraphs(version='v3')
    print(f'段落表：v2 {len(p2)} 段 / {p2.report_id.nunique()} 篇；v3 {len(p3)} 段 / {p3.report_id.nunique()} 篇；'
          f'v3 的列 {list(p3.columns)}')
    check('keywords' not in p3.columns, 'v3 段落表没有 keywords 列')
    m = p2.merge(p3, on=['report_id', 'para_id'], how='outer', suffixes=('_2', '_3'), indicator=True)
    check((m['_merge'] == 'both').all(), f'(report_id, para_id) 两边完全一致（只在 v2：{(m["_merge"] == "left_only").sum()}，'
                                         f'只在 v3：{(m["_merge"] == "right_only").sum()}）')
    both = m[m['_merge'] == 'both']
    for c in [c for c in p3.columns if c not in ('report_id', 'para_id') and c in p2.columns]:
        a, b = both[c + '_2'], both[c + '_3']
        diff = ~((a == b) | (a.isna() & b.isna()))
        check(not diff.any(), f'段落表列 {c} 逐行相同（不同 {int(diff.sum())} 行）')
    r2, r3 = read_meta(version='v2'), read_meta(version='v3')
    mr = r2.merge(r3, on='report_id', how='outer', suffixes=('_2', '_3'), indicator=True)
    check((mr['_merge'] == 'both').all() and len(r2) == len(r3), f'元数据表研报集合一致（v2 {len(r2)} 行，v3 {len(r3)} 行）')
    v1cols = [c for c in r3.columns if c in r2.columns and c != 'report_id']
    bad = [c for c in v1cols if not ((mr[c + '_2'] == mr[c + '_3']) | (mr[c + '_2'].isna() & mr[c + '_3'].isna())).all()]
    check(not bad, f'元数据表共有的 {len(v1cols)} 列逐行相同' + (f'（不同的列：{bad}）' if bad else ''))

    # ---- 2. 句子表
    s = load_sentences('v3')
    print(f'\n句子表：{len(s)} 句 / {s.report_id.nunique()} 篇')
    check((s['text'].str.strip() != '').all(), '没有空白句')
    check((s['text'].str.len() == s['text'].str.lstrip().str.len()).all(), '每句都不以空白开头')
    g = s.groupby('report_id', sort=False)
    check((s['sent_id'] == g.cumcount() + 1).all(), 'sent_id 每篇从 1 起连续（按 sent_id 排序后）')
    check((g['para_id'].diff().fillna(0) >= 0).all(), 'para_id 随 sent_id 不减（句子按原文顺序）')
    gp = s.groupby(['report_id', 'para_id'], sort=False)
    check((s['sent_in_para'] == gp.cumcount() + 1).all(), 'sent_in_para 每段从 1 起连续')
    joined = gp['text'].agg(''.join).rename('joined').reset_index()
    jp = p3.merge(joined, on=['report_id', 'para_id'], how='left')
    check(jp['joined'].notna().all(), f'每个段落至少有一句（没有句子的段落 {int(jp["joined"].isna().sum())} 个）')
    eq = jp['joined'] == jp['text'].fillna('').str.strip()
    check(eq.all(), f'每个段落的句子拼接起来等于段落文字去掉首尾空白（不等 {int((~eq).sum())} 段，共 {len(jp)} 段）')
    strip_diff = int((jp['text'].fillna('') != jp['text'].fillna('').str.strip()).sum())
    print(f'  （段落文字本身有首尾空白的段落：{strip_diff} 个）')
    check(len(joined) == len(p3), f'句子表覆盖的段落数等于段落表段数（{len(joined)} / {len(p3)}）')
    sec = s.merge(p3[['report_id', 'para_id', 'section']], on=['report_id', 'para_id'], suffixes=('', '_p'))
    check((sec['section'] == sec['section_p'].fillna('')).all(), 'section 等于所在段落的小标题')
    cnt = g.size().rename('n').reset_index()
    rr = r3.merge(cnt, on='report_id', how='left').fillna({'n': 0})
    check((rr['n_sentences'] == rr['n']).all(), '元数据表 n_sentences 等于句子表里每篇的句数（没有句子的研报为 0）')

    # ---- 3. 分布
    print('\n===== 分布 =====')
    per = g.size()
    print(f'全库句子 {len(s)} 句；有句子的研报 {len(per)} 篇；每篇句子数：{quantiles(per)}；平均 {per.mean():.1f}')
    print(f'每段句子数：{quantiles(gp.size())}；平均 {gp.size().mean():.2f}；只有 1 句的段落占 {(gp.size() == 1).mean():.1%}')
    ends = s['text'].str.rstrip().str.contains(END_RE)
    print(f'不以句号（可带后引号、后括号）结尾的句子：{int((~ends).sum())} 句，占 {(~ends).mean():.2%}'
          f'（这些都是段末剩余文字；以 ；！？… 结尾的 {int(s["text"].str.rstrip().str[-1:].isin(list("；！？…;!?")).sum())} 句）')
    is_last = s['sent_in_para'] == gp['sent_in_para'].transform('max')
    check((ends | is_last).all(), '不以句号结尾的句子都是段落的最后一句')
    paras_end = jp['text'].fillna('').str.rstrip().str.contains(END_RE)
    print(f'不以句号结尾的段落：{int((~paras_end).sum())} 段，占 {(~paras_end).mean():.2%}')
    L = s['text'].str.len()
    Lc = s['text'].str.replace(r'\s', '', regex=True).str.len()
    print(f'句子字数（len）：{quantiles(L)}；平均 {L.mean():.1f}')
    print(f'句子字数（去空白）：{quantiles(Lc)}')
    for k in (200, LONG, 500, 1000):
        print(f'  超过 {k} 字的句子：{int((L > k).sum())} 句（{(L > k).mean():.3%}）', end='')
        print(f'，其中不以句号结尾 {int(((L > k) & ~ends).sum())} 句' if k == LONG else '')
    long = s[L > LONG].assign(n=L[L > LONG])
    if len(long):
        semi = long['text'].str.count('；')
        print(f'  超过 {LONG} 字的句子里：含分号 {int((semi > 0).sum())} 句，分号数中位数 {semi.median():.0f}；'
              f'分布在 {long.report_id.nunique()} 篇')
        print(f'  最长的 8 句：')
        for r in long.sort_values('n', ascending=False).head(8).itertuples():
            print(f'    {r.n} 字  {r.report_id} 段{r.para_id}句{r.sent_in_para}  {r.text[:70]}…{r.text[-20:]}')
    short = s[Lc <= 5]
    print(f'  不超过 5 字（去空白）的句子：{len(short)} 句（{len(short) / len(s):.3%}），最常见的：'
          + '、'.join(f'「{t}」{n}' for t, n in short['text'].str.strip().value_counts().head(10).items()))
    print(f'段落字数（len）：{quantiles(p3["text"].fillna("").str.len())}；超过 1500 字（v1 规则里长段按句切开的上限）的段落 '
          f'{int((p3["text"].fillna("").str.len() > 1500).sum())} 个')

    # ---- 4. 单篇
    one = s[s.report_id == args.report_id]
    meta = r3[r3.report_id == args.report_id]
    print(f'\n===== {args.report_id} {meta.company.iloc[0] if len(meta) else ""} {meta.broker.iloc[0] if len(meta) else ""} =====')
    if len(one):
        Lo = one['text'].str.len()
        print(f'段落 {one.para_id.nunique()} 个，句子 {len(one)} 句；每段句子数：{quantiles(one.groupby("para_id").size())}')
        print(f'每句字数：{quantiles(Lo)}；平均 {Lo.mean():.1f}；超过 200 字 {int((Lo > 200).sum())} 句，超过 300 字 {int((Lo > 300).sum())} 句')
        oe = one['text'].str.rstrip().str.contains(END_RE)
        print(f'不以句号结尾的句子 {int((~oe).sum())} 句')
        bins = [0, 20, 40, 60, 80, 100, 150, 200, 300, 10 ** 6]
        print('字数分组：' + '，'.join(f'{a + 1}-{b if b < 10 ** 6 else "∞"} 字 {n}' for a, b, n in
                                    zip(bins, bins[1:], np.histogram(Lo, bins=[x + 0.5 for x in bins])[0])))
    else:
        print('句子表里没有这篇')
    print('\n全部核对' + ('通过' if ok else '有不通过的项'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
