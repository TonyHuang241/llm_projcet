"""category_divergence 文档《五大类连接分布分歧度与盈利预测离散度》用的 markdown 表格：只读输出目录 tables/ 下的 csv（主流程写出），
生成表格片段，供人工贴入文档；另有核对模式，把文档里各表的系数、t 值、星号、N 与 csv 逐格比对。不被主流程调用，不改任何输出。

    python -m src.studies.category_divergence.doc_tables                 打印全部表格片段
    python -m src.studies.category_divergence.doc_tables --table 4       只打印表 4
    python -m src.studies.category_divergence.doc_tables --check         核对文档里的表与 csv（逐格比较回归表，其余表逐行比较）

数字格式：系数 4 位小数、t 值 2 位小数，负号用 “−”；星号 * p<0.10，** p<0.05，*** p<0.01（p 值用 reg_main.csv 的 p 列）。
"""
import argparse
import re
import sys

import numpy as np
import pandas as pd

from src.config import study_dir

OUT = study_dir('category_divergence', 'hs300_full', 'v3')
DOC = OUT / '五大类连接分布分歧度与盈利预测离散度.md'
FREQ_CN = {'quarter': '季度版', 'half': '半年版'}
METRIC_CN = {'NP': '净利润', 'REV': '营业收入'}
WINDOW_CN = {1: '目标年度 = 度量期所在日历年', 2: '目标年度 = 下一年', 3: '目标年度 = 再下一年'}
MAIN_X = ['JS_X', 'JS_ALL', 'JS_POOL']
REF_X = ['EJS_X', 'SD_MEAN']
SPEC_HEAD = ['①', '②', '③', '④', '⑤']
H_LABEL = {0: 't', 1: 't+1', 2: 't+2', 3: 't+3'}
# 表号：表 1 样本，表 2 时点与目标年度，表 3 净利润离散度描述，表 4–6 季度版主表，表 7–9 半年版主表，表 10–11 参考
MAIN_NO = {('quarter', 1): 4, ('quarter', 2): 5, ('quarter', 3): 6, ('half', 1): 7, ('half', 2): 8, ('half', 3): 9}
REF_NO = {'quarter': 10, 'half': 11}


def load():
    t = OUT / 'tables'
    return {k: pd.read_csv(t / f'{k}.csv', encoding='utf-8-sig')
            for k in ('reg_main', 'sign_summary', 'disp_cells', 'period_map', 'sample', 'overview')}


def num(v, nd):
    """数字 -> 字符串，负号用 “−”。"""
    s = f'{v:.{nd}f}'
    return s.replace('-', '−')


def stars(p):
    return '' if not np.isfinite(p) else '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else ''


def cell(r):
    return f'{num(r.coef, 4)} ({num(r.t, 2)}){stars(r.p).replace("*", chr(92) + "*")}'


def get(m, **kw):
    x = m
    for k, v in kw.items():
        x = x[x[k] == v]
    return x


def main_table(m, freq, window, metric='NP'):
    no = MAIN_NO[(freq, window)]
    lines = [f'**表 {no}　{FREQ_CN[freq]}：{METRIC_CN[metric]}预测离散度，窗口 {window}（{WINDOW_CN[window]}）**', '',
             '| 时点 | 解释变量 | ① | ② | ③ | ④ | ⑤ |', '|---|---|---:|---:|---:|---:|---:|']
    x = get(m, freq=freq, metric=metric, window=window)
    for h in range(4):
        for xv in MAIN_X:
            cells = []
            for s in range(1, 6):
                r = get(x, horizon=h, X=xv, spec_no=s)
                cells.append(cell(r.iloc[0]) if len(r) else '—')
            lines.append(f'| {H_LABEL[h]} | {xv} | ' + ' | '.join(cells) + ' |')
        ns = []
        for s in range(1, 6):
            r = get(x, horizon=h, spec_no=s)
            if r.n.nunique() > 1:
                raise SystemExit(f'{freq} 窗口 {window} 时点 {h} 设定 {s}：各解释变量的 N 不同')
            ns.append(str(int(r.n.iloc[0])) if len(r) else '—')
        lines.append(f'| {H_LABEL[h]} | N | ' + ' | '.join(ns) + ' |')
    return '\n'.join(lines)


def ref_table(m, freq, metric='NP'):
    no = REF_NO[freq]
    lines = [f'**表 {no}　{FREQ_CN[freq]}：参考，EJS_X 和 SD_MEAN 对{METRIC_CN[metric]}预测离散度**', '',
             '| 窗口 | 时点 | 解释变量 | ① | ② | ③ | ④ | ⑤ |', '|---|---|---|---:|---:|---:|---:|---:|']
    x = get(m, freq=freq, metric=metric)
    for w in (1, 2, 3):
        for h in range(4):
            for xv in REF_X:
                cells = []
                for s in range(1, 6):
                    r = get(x, window=w, horizon=h, X=xv, spec_no=s)
                    cells.append(cell(r.iloc[0]) if len(r) else '—')
                lines.append(f'| {w} | {H_LABEL[h]} | {xv} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def sample_table(sp):
    lines = ['**表 1　各期公司期数和回归样本**', '',
             '| 版本 | 期 | 公司期数（全部） | JS_X 有定义 | JS_ALL 有定义 | JS_POOL 有定义 | SD_MEAN 有定义 | 回归面板 | 面板中有行业 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for f in ('quarter', 'half'):
        for _, r in sp[sp.freq == f].iterrows():
            p = '合计' if r.period == 'all' else r.period
            lines.append(f'| {FREQ_CN[f]} | {p} | {r.n_company_periods} | {r.n_JS_X} | {r.n_JS_ALL} | {r.n_JS_POOL} | {r.n_SD_MEAN} | '
                         f'{r.n_panel} | {r.n_panel_with_industry} |')
    return '\n'.join(lines)


def map_table(pm):
    lines = ['**表 2　各时点的度量期、窗口 1 的目标年度和净利润离散度的样本量**', '',
             '| 版本 | 期 t | 面板公司数 | 同期 t | t+1 | t+2 | t+3 |', '|---|---|---:|---|---|---|---|']
    for f in ('quarter', 'half'):
        for p, g in pm[pm.freq == f].groupby('period', sort=True):
            g = g.set_index('horizon')
            cells = [f'{g.loc[h, "measured_period"]}（{g.loc[h, "target_year_w1"]}）<br>'
                     f'{g.loc[h, "n_DISP_NP_FY0"]} / {g.loc[h, "n_DISP_NP_FY1"]} / {g.loc[h, "n_DISP_NP_FY2"]}' for h in range(4)]
            lines.append(f'| {FREQ_CN[f]} | {p} | {g.loc[0, "n_panel"]} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def disp_table(dc, metric='NP'):
    lines = [f'**表 3　{METRIC_CN[metric]}预测离散度的描述统计（回归面板内，缩尾前）**', '',
             '| 版本 | 窗口 | 时点 | 目标年度 | N | 占面板 | 均值 | 标准差 | P25 | 中位数 | P75 | P99 | 最大值 | 缩尾后均值 | 平均券商数 |',
             '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for f in ('quarter', 'half'):
        for _, r in dc[(dc.freq == f) & (dc.metric == metric)].sort_values(['window', 'horizon']).iterrows():
            ty = r.target_years.replace(';', '、')
            lines.append(f'| {FREQ_CN[f]} | {r.window} | {r.h_label} | {ty} | {r.n_disp} | {r.share_disp * 100:.1f}% | '
                         f'{num(r.mean_raw, 3)} | {num(r.sd_raw, 3)} | {num(r.p25_raw, 3)} | {num(r.p50_raw, 3)} | {num(r.p75_raw, 3)} | '
                         f'{num(r.p99_raw, 3)} | {num(r.max_raw, 3)} | {num(r.mean_w, 3)} | {r.mean_brokers:.1f} |')
    return '\n'.join(lines)


def render(d):
    """{表号: markdown}。"""
    out = {1: sample_table(d['sample']), 2: map_table(d['period_map']), 3: disp_table(d['disp_cells'])}
    for (f, w), no in MAIN_NO.items():
        out[no] = main_table(d['reg_main'], f, w)
    for f, no in REF_NO.items():
        out[no] = ref_table(d['reg_main'], f)
    return dict(sorted(out.items()))


def excerpts(d):
    """正文里引用的数字（都直接取自 csv），打印出来供写作时对照。"""
    m, ss, dc, ov = d['reg_main'], d['sign_summary'], d['disp_cells'], d['overview']
    lines = ['[overview.csv]'] + [f'  {k} = {v}' for k, v in zip(ov.key, ov.value)]
    lines.append('[sign_summary.csv：各版本 × 指标 × 解释变量 × 设定，窗口 × 时点格子中系数为负 / 正及显著的个数]')
    lines.append(ss.to_string(index=False))
    lines.append('[disp_cells.csv：营业收入]')
    lines.append(dc[dc.metric == 'REV'][['freq', 'Y', 'h_label', 'n_disp', 'mean_raw', 'p50_raw', 'max_raw', 'mean_brokers']]
                 .to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    lines.append('[reg_main.csv：营业收入，JS_X / JS_ALL / JS_POOL，设定 ③、④]')
    x = m[(m.metric == 'REV') & m.X.isin(MAIN_X) & m.spec_no.isin([3, 4])]
    lines.append(x[['freq', 'window', 'h_label', 'X', 'spec_no', 'coef', 't', 'p', 'n']]
                 .to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    return '\n'.join(lines)


# ---------------------------------------------------------------- 核对

CELL_RE = re.compile(r'^(−?\d+\.\d{4}) \((−?\d+\.\d{2})\)((?:\\\*){0,3})$')


def to_float(s):
    return float(s.replace('−', '-'))


def doc_tables_in(md):
    """文档里的表：{表号: (标题行, [表格行])}。表格从标题行之后第一个 '|' 行开始，到第一个非 '|' 行为止。"""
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
        no = int(mt.group(1))
        if no in out:
            raise SystemExit(f'文档里表 {no} 出现了不止一次')
        out[no] = (ln, rows)
    return out


def split_row(row):
    return [c.strip() for c in row.strip().strip('|').split('|')]


def check_reg_rows(rows, m, freq, keyf, ncols_key):
    """逐格比较回归表：keyf(行的前几列) -> dict(window=, horizon=, X=)；返回 (比较的格子数, 错误列表)。"""
    n_cmp, errs = 0, []
    for row in rows[2:]:
        c = split_row(row)
        key, cells = c[:ncols_key], c[ncols_key:]
        k = keyf(key)
        for s, txt in enumerate(cells, start=1):
            if k['X'] == 'N':
                r = get(m, freq=freq, metric='NP', window=k['window'], horizon=k['horizon'], spec_no=s)
                exp = str(int(r.n.iloc[0])) if len(r) else '—'
                n_cmp += 1
                if txt != exp:
                    errs.append(f'{freq} 窗口 {k["window"]} {H_LABEL[k["horizon"]]} N 设定 {s}：文档 {txt}，csv {exp}')
                continue
            r = get(m, freq=freq, metric='NP', window=k['window'], horizon=k['horizon'], X=k['X'], spec_no=s)
            n_cmp += 1
            if not len(r):
                if txt != '—':
                    errs.append(f'{freq} 窗口 {k["window"]} {H_LABEL[k["horizon"]]} {k["X"]} 设定 {s}：csv 没有这一格，文档为 {txt}')
                continue
            r = r.iloc[0]
            mt = CELL_RE.match(txt)
            if not mt:
                errs.append(f'{freq} 窗口 {k["window"]} {H_LABEL[k["horizon"]]} {k["X"]} 设定 {s}：格式不对：{txt}')
                continue
            cd, td, st = to_float(mt.group(1)), to_float(mt.group(2)), mt.group(3).count('*')
            ok = (abs(cd - r.coef) <= 0.5e-4 + 1e-12 and abs(td - r.t) <= 0.5e-2 + 1e-12 and st == len(stars(r.p))
                  and mt.group(1) == num(r.coef, 4) and mt.group(2) == num(r.t, 2))
            if not ok:
                errs.append(f'{freq} 窗口 {k["window"]} {H_LABEL[k["horizon"]]} {k["X"]} 设定 {s}：文档 {txt}，'
                            f'csv coef={r.coef} t={r.t} p={r.p}')
    return n_cmp, errs


def check():
    d = load()
    md = DOC.read_text(encoding='utf-8')
    found = doc_tables_in(md)
    gen = render(d)
    m = d['reg_main']
    total, errs = 0, []
    hl = {v: k for k, v in H_LABEL.items()}
    for no, (title, rows) in sorted(found.items()):
        if no not in gen:
            errs.append(f'文档里的表 {no} 不是脚本生成的表')
            continue
        g = gen[no].splitlines()
        if title != g[0]:
            errs.append(f'表 {no} 标题不同：文档 {title}，脚本 {g[0]}')
        grows = [x for x in g if x.startswith('|')]
        if len(rows) != len(grows):
            errs.append(f'表 {no} 行数不同：文档 {len(rows)}，脚本 {len(grows)}')
        if no in MAIN_NO.values():
            (f, w), = [k for k, v in MAIN_NO.items() if v == no]
            n, e = check_reg_rows(rows, m, f, lambda c: dict(window=w, horizon=hl[c[0]], X=c[1]), 2)
        elif no in REF_NO.values():
            f, = [k for k, v in REF_NO.items() if v == no]
            n, e = check_reg_rows(rows, m, f, lambda c: dict(window=int(c[0]), horizon=hl[c[1]], X=c[2]), 3)
        else:  # 其他表：逐行与脚本生成的完全相同
            n = len(rows)
            e = [f'表 {no} 第 {i + 1} 行不同：文档 {a}，脚本 {b}' for i, (a, b) in enumerate(zip(rows, grows)) if a != b]
        total += n
        errs += e
        print(f'表 {no}：比较 {n} 格 / 行，不一致 {len(e)}')
    missing = sorted(set(gen) - set(found))
    if missing:
        errs.append(f'脚本生成、但文档里没有的表：{missing}')
    print(f'合计比较 {total} 格 / 行，不一致 {len(errs)}')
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
