"""第二步：各窗口 × 两种逻辑链变量 × 六列的回归，写 output/reg_long.csv（全部系数的长表，原始单位）和 output/regression_tables.csv（表 1–4 放在这一个文件里；论文格式的展示表，
系数乘以 100）。

回归（设定同仓库旧研究 src/studies/category_accuracy 的分析一，fe = firm+broker）：
  Y_h = α + Σ_{c∈C} β_c·X_c + γ'Controls + δ·PeerLag_h + 公司固定效应 + 目标财年固定效应 + 券商固定效应 + ε
  Y_h = PMED180_NP_Hh（缩尾后）；逻辑链变量 X_c 有两种口径（kind）：
    dummy  X_c = D_c（这一类是否有逻辑链的哑变量，不缩尾）；
    count  X_c = N_c（连到这一类的不同影响因素个数，没有这一类逻辑链时为 0；在整个回归样本上取原始个数，不限于 D_c = 1，
           不标准化，在回归样本内按 1% / 99% 缩尾），系数是“每多一个影响因素”。
  每种口径六列（col）：(1)–(5) 依次单独放入收入、成本与毛利、费用、盈利与业绩、公司估值一类（C 只有一类），(6) 五类同时放入。
  dummy 的列 (1)–(5) 即旧 reg_all.csv 的 analysis = a1、block = single 的行，列 (6) 即 block = specs 的行。
  Controls = SIZE_M、BM、MOM、VOL、ROA_T、LNAGE（缩尾后，MOM、VOL、ROA_T 为 %）；PeerLag_h = 同一窗口的 PEERLAG_Hh（缩尾后）；
  固定效应为 code、ty（该窗口的目标财年 TY_Hh）、broker_g。
  估计样本 = 回归样本中 Y、X、控制变量、固定效应、聚类变量都不缺失的观测，再反复剔除固定效应单例（X 没有缺失，所以同一窗口的
  12 个回归估计样本相同）；标准误按公司聚类（CR1），p 值用 t(G − 1)。
"""
import csv

import pandas as pd

from . import CLUSTER, CSV_KW, CTRL, CTRL_LABEL, FE_COLS, FE_NAME, LC_LABEL, LC_VARS, WINSOR, hv, yname
from .ols import fit, stars

COLS = ['Y', 'h', 'kind', 'col', 'fe', 'fe_cols', 'X', 'term', 'role', 'coef', 'se', 't', 'p', 'n', 'n_clusters', 'n_singletons',
        'adj_r2', 'r2', 'k']
TITLE = {'dummy': '是否存在', 'count': '的影响因素个数'}  # 表题：五类财务逻辑链<…>与分析师盈利预测误差


def y_sample(D, h):
    """窗口 h 的回归数据：加目标财年 ty（字符串，取自 TY_Hh；缺失时为缺失）。"""
    d = D.copy()
    d['ty'] = [str(int(t)) if pd.notna(t) else None for t in d[hv('TY', h)]]
    return d


def specs(kind):
    """口径 kind 的六列：[(列号, 逻辑链变量列表)]，(1)–(5) 各单独放入一类，(6) 五类同时放入。"""
    xs = LC_VARS[kind]
    return [(i, [x]) for i, x in enumerate(xs, start=1)] + [(len(xs) + 1, xs)]


def role(term, h):
    return 'x' if term in LC_LABEL else 'peerlag' if term == hv('PEERLAG', h) else 'control'


def run_all(cfg, D):
    """全部回归 -> 长表（口径 × 窗口 × 列）。某个回归 fit 没有结果时长表里没有它的行。"""
    rows = []
    for kind in LC_VARS:
        for h in cfg.horizons:
            y, d = yname(h), y_sample(D, h)
            for col, xs in specs(kind):
                res, s = fit(d, y, xs, CTRL + [hv('PEERLAG', h)], FE_COLS, CLUSTER)
                if s is None:
                    print(f'  {y} {kind} ({col})：样本不足，没有估计')
                    continue
                rows += [{'Y': y, 'h': h, 'kind': kind, 'col': col, 'fe': FE_NAME, 'fe_cols': '+'.join(FE_COLS), 'X': '+'.join(xs),
                          'role': role(r['term'], h), **r} for r in res]
    return pd.DataFrame(rows, columns=COLS)


# ---------------------------------------------------------------- 展示表
def num(v, nd=2):
    """数字 -> 字符串，负号用“−”；缺失为 NA。"""
    if v is None or pd.isna(v):
        return 'NA'
    return f'{v:.{nd}f}'.replace('-', '−')


def xl_text(s):
    """写成 Excel 文本公式 ="…"：否则 Excel 打开 csv 时会把 (2.19) 当成会计格式的负数 −2.19，并把 0.150 显示成 0.15。"""
    return f'="{s}"'


def note(kind, h):
    """表注：被解释变量、本表的逻辑链变量和各列、控制变量、缩尾、系数单位、t 的类型和星号标准。"""
    p = f'{WINSOR * 100:g}%、{100 - WINSOR * 100:g}%'
    lc = ('D_c 为研报在第 c 类财务词（收入、成本与毛利、费用、盈利与业绩、公司估值）上至少有一条逻辑链（至少一个影响因素连到这一类'
          '财务词）的哑变量，不缩尾。' if kind == 'dummy' else
          f'N_c 为研报中连到第 c 类财务词（收入、成本与毛利、费用、盈利与业绩、公司估值）的不同影响因素个数（同一因素连到同一类的几个词'
          f'只算 1 个），研报没有这一类逻辑链时取 0；在全部回归样本上取原始个数（不限于有这一类逻辑链的研报，不标准化），并在回归样本内'
          f'按 {p} 分位数缩尾，系数为每多一个影响因素对应的变化。')
    x = 'D_c' if kind == 'dummy' else 'N_c'
    return (f'注：被解释变量为 PMED180_NP_H{h} = (|A − F| − M180) / M180，即本篇研报对第 {h} 个预测年度（目标财年 T + {h}）归母净利润的'
            f'绝对预测误差相对同行 180 天绝对误差中位数的偏离，越大越不准确。{lc}列 (1)–(5) 依次单独放入收入、成本与毛利、费用、'
            f'盈利与业绩、公司估值一类的 {x}，列 (6) 五类同时放入。'
            f'Size 为 ln(前一交易日总市值)，BM 为 T 年末净资产 ÷ 前一交易日总市值，Mom 为前第 21 至第 250 个交易日的累计收益（%），'
            f'Vol 为前 120 个交易日日收益的标准差（%），ROA 为 T 年归母净利润 ÷ T 年末总资产（%），LnAge 为 ln(上市月数)，'
            f'PeerLag 为同一窗口 [d − 90, d] 同行比较组各同行预测距本篇发布日的平均天数。被解释变量、PeerLag 和控制变量在回归样本内按 '
            f'{p} 分位数缩尾。年度固定效应按该窗口的目标财年。系数均乘以 100；括号内为按公司聚类（CR1）的 t 值，'
            f'***、**、* 分别表示在 1%、5%、10% 水平上显著（自由度为公司数 − 1）。固定效应单例已反复剔除。')


def table(reg, kind, h, no):
    """表 no（口径 kind、窗口 h）的展示表（行的列表）：标题行、表头（变量、(1)–(6)），五个逻辑链变量、六个控制变量、PeerLag 各占两行
    （系数 × 100，2 位小数，按 p 加星号；下一行为括号里的 t，2 位小数；不在该列的变量留空），然后调整 R²（3 位小数）、N、公司数和
    三个固定效应（T / F），最后一行表注。某列没有估计时该列为 NA。"""
    cols = [c for c, _ in specs(kind)]
    sub = reg[(reg.kind == kind) & (reg.h == h)]
    g = {(r.col, r.term): r for r in sub.itertuples()}
    first = {r.col: r for r in sub.drop_duplicates('col').itertuples()}
    rows = [[f'表 {no}  五类财务逻辑链{TITLE[kind]}与分析师盈利预测误差（H{h}）'], ['变量'] + [f'({c})' for c in cols]]
    terms = [(x, LC_LABEL[x]) for x in LC_VARS[kind]] + [(c, CTRL_LABEL[c]) for c in CTRL] + [(hv('PEERLAG', h), 'PeerLag')]

    def cells(c, term):  # (系数格, t 格)
        if c not in first:
            return xl_text('NA'), ''
        r = g.get((c, term))
        return ('', '') if r is None else (xl_text(num(r.coef * 100) + stars(r.p)), xl_text(f'({num(r.t)})'))

    for term, label in terms:
        cs = [cells(c, term) for c in cols]
        rows.append([label] + [a for a, _ in cs])
        rows.append([''] + [b for _, b in cs])
    for label, f in (('调整 R²', lambda r: num(r.adj_r2, 3)), ('N', lambda r: str(int(r.n))), ('公司数', lambda r: str(int(r.n_clusters)))):
        rows.append([label] + [xl_text(f(first[c]) if c in first else 'NA') for c in cols])
    for label, col in (('公司固定效应', 'code'), ('年度（目标财年）固定效应', 'ty'), ('券商固定效应', 'broker_g')):
        rows.append([label] + ['T' if col in FE_COLS else 'F' for _ in cols])
    rows.append([note(kind, h)])
    return rows


def write_rows(f, rows):
    """展示表（行的列表）写成 utf-8-sig 的 csv。"""
    with open(f, 'w', encoding='utf-8-sig', newline='') as fh:
        csv.writer(fh).writerows(rows)


def run(cfg, D):
    """D：sample.build 在内存里算出的回归样本。表按口径（dummy、count）、窗口依次编号为表 1–4，
    自上而下写进同一个 csv（cfg.table_file，regression_tables.csv），表与表之间空一行。"""
    reg = run_all(cfg, D)
    reg.to_csv(cfg.reg_file, **CSV_KW)
    for h in cfg.horizons:
        r = reg[reg.h == h]
        if len(r):
            r = r.iloc[0]
            print(f'  {yname(h)}：N = {int(r.n)}，公司 {int(r.n_clusters)} 家，剔除单例 {int(r.n_singletons)} 个（各列估计样本相同）')
    tabs = [(kind, h) for kind in LC_VARS for h in cfg.horizons]
    rows = []
    for no, (kind, h) in enumerate(tabs, start=1):
        tab = table(reg, kind, h, no)
        rows += ([[]] if rows else []) + tab  # 表与表之间空一行
        show = [[c.removeprefix('="').removesuffix('"') for c in r] for r in tab[1:-1]]
        print(f'\n{tab[0][0]}\n' + pd.DataFrame(show[1:], columns=show[0]).to_string(index=False))
    write_rows(cfg.table_file, rows)
    print(f'\n  写 {cfg.reg_file.name}（{len(reg)} 行）、{cfg.table_file.name}（表 1–{len(tabs)}）')
