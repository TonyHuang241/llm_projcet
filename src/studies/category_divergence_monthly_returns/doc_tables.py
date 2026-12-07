"""category_divergence_monthly_returns 文档《月度逻辑分歧度与下月收益》用的 markdown 表格：只读输出目录 tables/ 下的 csv（主流程写出），
生成表格片段（标题、表、表下的“注”）供贴入文档；--check 把文档里每张表的标题、每一格和表下的注与脚本生成的逐一比较，并把结果写进
manifest.json 的 doc_check。不被主流程调用，不改 csv 和 parquet。

文档通篇用中文叫法：指标名、口径名、组名在这里由 csv 的取值换成中文显示名（NAME、SCOPE、GROUP）。csv、parquet 的列名不变。

    python -m src.studies.category_divergence_monthly_returns.doc_tables              打印全部表格片段
    python -m src.studies.category_divergence_monthly_returns.doc_tables --table 3    只打印表 3
    python -m src.studies.category_divergence_monthly_returns.doc_tables --check      核对文档里的表与 csv
    python -m src.studies.category_divergence_monthly_returns.doc_tables --excerpts   打印正文引用的若干数字

数字格式：月收益、α 为百分数 2 位小数（日度 3 位），t 值、β 2 位小数，负号用“−”；星号 * p<0.10，** p<0.05，*** p<0.01（p 值取自
csv：月均收益用 t(月数 − 1)，月度 α 用 t(月数 − 2)，日度用正态近似）。
"""
import argparse
import re
import sys

import numpy as np
import pandas as pd

from src.config import study_dir

OUT = study_dir('category_divergence_monthly_returns', 'hs300_full', 'v3')
DOC = OUT / '月度逻辑分歧度与下月收益.md'
VARS = ['JS_S', 'EJS_S', 'SD_MEAN_S']
NAME = {'JS_S': '逻辑分歧度', 'EJS_S': '净逻辑分歧度', 'SD_MEAN_S': '大类有无分歧度'}
GROUP = {'G1': '第 1 组（最低）', 'G2': '第 2 组', 'G3': '第 3 组', 'G4': '第 4 组', 'G5': '第 5 组（最高）', 'H-L': '高减低'}
SCOPE = {'main': '主口径', 'R2': '窗口 180 天', 'R3': '窗口不设上限', 'noQ1': '去掉 1–3 月', 'B5': '至少 5 家券商'}
WT = {'EW': '等权', 'VW': '市值加权'}
STARS = '\\* p<0.10，\\*\\* p<0.05，\\*\\*\\* p<0.01'


def load():
    t = OUT / 'tables'
    return {p.stem: pd.read_csv(p, encoding='utf-8-sig', dtype={'month': str, 'start': str, 'end': str}) for p in sorted(t.glob('*.csv'))}


def num(v, nd):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '—'
    s = f'{v:.{nd}f}'
    if float(s) == 0:  # 四舍五入后为 0 时不带负号
        s = s.lstrip('-')
    return s.replace('-', '−')


def stars(p):
    return '' if p is None or not np.isfinite(p) else '\\*\\*\\*' if p < 0.01 else '\\*\\*' if p < 0.05 else '\\*' if p < 0.1 else ''


def ct(est, t, p, nd=2):
    return f'{num(est, nd)} ({num(t, 2)}){stars(p)}'


def one(df, **kw):
    x = df
    for k, v in kw.items():
        x = x[x[k] == v]
    if len(x) != 1:
        raise SystemExit(f'应恰有一行：{kw}，实际 {len(x)} 行')
    return x.iloc[0]


def sample_note(d):
    s = d['sample']
    per = s[s.month != 'all'].n_main
    tot = int(one(s, month='all').n_main)
    rf = float(d['market'].rf.iloc[0])
    return tot, int(per.min()), int(per.max()), len(per), rf


# ---------------------------------------------------------------- 各表

def t_main(d, no, w):
    s = d['main'][d['main'].weighting == w]
    head = '| 组 | ' + ' | '.join(f'{NAME[v]}：月均收益 | CAPM α | β' for v in VARS) + ' |'
    lines = [f'**表 {no}　{WT[w]}组合：下个月的月均收益和 CAPM α（%/月，括号内为 t 值）**', '', head, '|---|' + '---:|' * 9]
    for g in GROUP:
        cells = []
        for v in VARS:
            r = one(s, variable=v, group=g)
            cells += [ct(r.mean_pct, r.t, r.p), ct(r.alpha_pct, r.alpha_t, r.alpha_p), num(r.beta, 2)]
        lines.append(f'| {GROUP[g]} | ' + ' | '.join(cells) + ' |')
    n_months = sorted(set(s.n_months))
    if n_months != [12]:
        raise SystemExit(f'主口径的月数应为 12：{n_months}')
    if w == 'EW':
        tot, lo, hi, nm, rf = sample_note(d)
        note = (f'注：样本为 2024 年 {nm} 个月末逻辑分歧度有定义的沪深 300 成分股，共 {tot} 个公司月（每月 {lo}–{hi} 家）；三个指标在同一批'
                f'公司上每月各自从小到大等分五组，持有下一个自然月（2024-02 至 2025-01）。组合收益为组内简单平均；高减低 = 第 5 组 − '
                f'第 1 组。月均收益的 t 值 = 均值 ÷（标准差 ÷ √12）；CAPM 为“组合收益 − 无风险利率”对“市场收益 − 无风险利率”的 12 个月'
                f'普通最小二乘回归（高减低的左边不减无风险利率），α 的 t 值用普通最小二乘标准误；市场收益为全部沪深 A 股以上月末总市值加权'
                f'的月收益，无风险利率为一年期定期存款基准利率 1.5% 折成月度（{rf * 100:.3f}%）。{STARS}（月均收益按自由度 11 的 t 分布，'
                f'α 按自由度 10）。')
    else:
        note = '注：样本、分组、t 值、CAPM 和星号同表 1；组合收益以排序月末取价日的总市值为权重。'
    return '\n'.join(lines + ['', note])


def t_daily(d, no):
    s = d['daily'][d['daily'].group == 'H-L']
    lines = [f'**表 {no}　日度序列：高减低组合的日均收益和日度 CAPM α（%/日，括号内为 Newey-West t 值）**', '',
             '| 指标 | 等权：日均收益 | 等权：CAPM α | 市值加权：日均收益 | 市值加权：CAPM α |', '|---|---:|---:|---:|---:|']
    for v in VARS:
        cells = []
        for w in WT:
            r = one(s, variable=v, weighting=w)
            cells += [ct(r.mean_daily_pct, r.nw_t, r.p, 3), ct(r.alpha_daily_pct, r.alpha_nw_t, r.alpha_p, 3)]
        lines.append(f'| {NAME[v]} | ' + ' | '.join(cells) + ' |')
    T, lag = sorted(set(s['T'])), sorted(set(s.nw_lag))
    st, en = sorted(set(s.start)), sorted(set(s.end))
    if len(T) != 1 or len(lag) != 1 or len(st) != 1 or len(en) != 1:
        raise SystemExit(f'日度高减低序列的长度、滞后阶数或起止日不一致：{T} {lag} {st} {en}')
    note = (f'注：主口径的同样分组和持有月，共 {int(T[0])} 个交易日（{st[0]} 至 {en[0]}）。组合日收益为组内当天未停牌股票的简单平均，'
            f'或以上一个未停牌交易日的总市值加权；高减低 = 第 5 组 − 第 1 组。日度 CAPM 的市场收益为全部沪深 A 股以上一交易日总市值'
            f'加权的日收益，无风险利率为 1.5% 按每年 242 个交易日折成日度。Newey-West 滞后 {int(lag[0])} 阶；{STARS}（正态近似）。')
    return '\n'.join(lines + ['', note])


def t_robust(d, no):
    s = d['robust']
    lines = [f'**表 {no}　稳健性：高减低组合的月均收益和 CAPM α（%/月，括号内为 t 值）**', '',
             '| 口径 | 指标 | 月数 | 公司月数 | 等权：月均收益 | 等权：CAPM α | 市值加权：月均收益 | 市值加权：CAPM α |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for sc in SCOPE:
        for v in VARS:
            x = s[(s.scope == sc) & (s.variable == v)]
            if not len(x):
                continue
            a, b = one(x, weighting='EW'), one(x, weighting='VW')
            lines.append(f'| {SCOPE[sc]} | {NAME[v]} | {int(a.n_months)} | {int(a.n_company_months)} | '
                         f'{ct(a.mean_pct, a.t, a.p)} | {ct(a.alpha_pct, a.alpha_t, a.alpha_p)} | '
                         f'{ct(b.mean_pct, b.t, b.p)} | {ct(b.alpha_pct, b.alpha_t, b.alpha_p)} |')
    note = ('注：只列高减低组合；t 值、CAPM 和星号同表 1（去掉 1–3 月时月均收益按自由度 8 的 t 分布、α 按自由度 7）。窗口 180 天、窗口不设上限：用对应窗口'
            '重算的逻辑分歧度和大类有无分歧度（这两个口径没有净逻辑分歧度），样本为各自口径下逻辑分歧度有定义的公司；去掉 1–3 月：只用 4–12 '
            '月末的 9 个排序时点，分组与主口径相同；至少 5 家券商：只保留入选研报中图非空的券商至少 5 家的公司，在这一样本内重新分组。')
    return '\n'.join(lines + ['', note])


def render(d):
    return {1: t_main(d, 1, 'EW'), 2: t_main(d, 2, 'VW'), 3: t_daily(d, 3), 4: t_robust(d, 4)}


def excerpts(d):
    lines = []
    for k in ('sample', 'market', 'ties'):
        lines.append(f'[{k}.csv]')
        lines.append(d[k].to_string(index=False, float_format=lambda v: f'{v:.5f}'))
    m = d['main']
    lines.append('[main.csv 高减低]')
    lines.append(m[m.group == 'H-L'][['variable', 'weighting', 'mean_pct', 't', 'p', 'nw1_t', 'alpha_pct', 'alpha_t', 'alpha_p', 'alpha_nw1_t',
                                      'beta']].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    return '\n'.join(lines)


# ---------------------------------------------------------------- 核对

def doc_tables_in(md):
    """文档里的表：标题行（**表 N　…）、其后的表格行、表格后（隔空行）以“注：”开头的一行。"""
    lines = md.splitlines()
    out = {}
    for i, ln in enumerate(lines):
        mt = re.match(r'^\*\*表 (\d+)　', ln)
        if not mt:
            continue
        j = i + 1
        while j < len(lines) and not lines[j].startswith('|'):
            j += 1
        rows = []
        while j < len(lines) and lines[j].startswith('|'):
            rows.append(lines[j])
            j += 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        note = lines[j] if j < len(lines) and lines[j].startswith('注：') else None
        no = int(mt.group(1))
        if no in out:
            raise SystemExit(f'文档里表 {no} 出现了不止一次')
        out[no] = (ln, rows, note)
    return out


def check():
    gen = render(load())
    found = doc_tables_in(DOC.read_text(encoding='utf-8'))
    n_rows = n_cells = 0
    errs = []
    for no, (title, rows, note) in sorted(found.items()):
        if no not in gen:
            errs.append(f'文档里的表 {no} 不是脚本生成的表')
            continue
        g = gen[no].splitlines()
        if title != g[0]:
            errs.append(f'表 {no} 标题不同：文档 {title}，脚本 {g[0]}')
        grows = [x for x in g if x.startswith('|')]
        gnote = next(x for x in g if x.startswith('注：'))
        if note != gnote:
            errs.append(f'表 {no} 的注不同：文档 {note}，脚本 {gnote}')
        if len(rows) != len(grows):
            errs.append(f'表 {no} 行数不同：文档 {len(rows)}，脚本 {len(grows)}')
        e = 0
        for i, (a, b) in enumerate(zip(rows, grows)):
            ca, cb = [c.strip() for c in a.strip().strip('|').split('|')], [c.strip() for c in b.strip().strip('|').split('|')]
            n_cells += len(cb)
            if len(ca) != len(cb):
                errs.append(f'表 {no} 第 {i + 1} 行格数不同')
                e += 1
                continue
            for k, (u, v) in enumerate(zip(ca, cb)):
                if u != v:
                    errs.append(f'表 {no} 第 {i + 1} 行第 {k + 1} 格：文档 {u}，脚本 {v}')
                    e += 1
        n_rows += len(rows)
        print(f'表 {no}：{len(rows)} 行，不一致 {e} 格；标题{"一致" if title == g[0] else "不一致"}，注{"一致" if note == gnote else "不一致"}')
    missing = sorted(set(gen) - set(found))
    if missing:
        errs.append(f'脚本生成、但文档里没有的表：{missing}')
    print(f'合计比较 {len(found)} 张表、{n_rows} 行、{n_cells} 格（另有各表的标题和注），问题 {len(errs)} 处')
    from src.studies.category_divergence_monthly_returns.selfcheck import record
    record(OUT, 'doc_check', dict(n_tables=len(found), n_rows=n_rows, n_cells=n_cells, n_problems=len(errs), problems=errs[:50]))
    for e in errs[:50]:
        print('  ' + e)
    return not errs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--table', type=int, help='只打印这一张表')
    ap.add_argument('--check', action='store_true', help='核对文档里的表与 csv')
    ap.add_argument('--excerpts', action='store_true', help='打印正文引用的数字')
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check() else 1)
    d = load()
    if a.excerpts:
        print(excerpts(d))
        return
    for no, t in render(d).items():
        if a.table is None or a.table == no:
            print(t + '\n')


if __name__ == '__main__':
    main()
