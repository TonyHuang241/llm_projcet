"""category_accuracy 的表：样本描述和两项分析的回归表（csv，单元格是文档里显示的字符串；系数乘以 100，括号内为 t 值）。

    table1a_dummy_share.csv     各窗口回归样本（base 且该窗口 Y 非缺失）的篇数、公司数、Y 的均值和标准差（缩尾后）、五个 D_c = 1 的占比
    table1b_n_factors.csv       H2 回归样本中各类 D_c = 1 的篇数和 N_c（缩尾前）的均值、标准差、中位数、最大值，以及缩尾上限
    table1c_length.csv          H2 回归样本中各类 D_c = 1 和 D_c = 0 的研报的篇数和正文字数 n_chars 的中位数
    table2_a1_main.csv          分析一主设定：行是五个 D_c、六个控制变量、PeerLag（系数行、t 值行）、调整 R²、N、公司数、固定效应标记；列 H1–H3
    table3_a1_fe.csv            分析一不同固定效应：每个窗口一个 Panel，行是六档设定，列是五个 D_c 和 N
    table4_a2_main.csv          分析二主设定：行是三个窗口，列是五个大类，每格系数（t）和 N
    table5_a2_fe.csv            分析二不同固定效应：每个窗口一个 Panel，行是六档设定，列是五个大类（系数（t）、N）
    table6_a2_n_sd.csv          分析二各估计样本中 N_c（缩尾后、标准化前）的均值和标准差（块 × 大类 × Y × 设定）
    table7_lnlen.csv            “控制长度”一档里 LnLen 本身的系数（t）：分析一三个窗口，分析二五个大类 × 三个窗口
    table8_a1_single.csv        分析一每个哑变量单独放入（single 块）：每个窗口一个 Panel，行是六档设定，列是五个 D_c 和 N
    table9_a1_definitions.csv   分析一不同准确度指标（主设定）：每个窗口一个 Panel，行是 18 个指标（9 定义 × NP / EPS），列是五个 D_c、
                                N 和该指标在估计样本中的标准差（乘以 100，与系数同单位）；主变量一行标“主变量”（取自 specs 块）
    table10_a2_definitions.csv  分析二不同准确度指标（主设定）：布局同上，列是五个大类（系数（t））和各自的 N
    table11_definition_counts.csv  54 个指标下各变量系数的计数：为负、10% / 5% 水平显著为负、显著为正（分析一、分析二）
    table12_y_sd.csv            54 个指标在分析一主设定估计样本中的 N、均值、标准差（原始单位，缩尾后）
"""
import numpy as np
import pandas as pd

from src.ols import stars
from src.studies.category_accuracy.regressions import ALL, FE5, FE_MAIN
from src.studies.category_accuracy.sample import CATS, D_OF, DV, HS, LAGS, LEN, N_OF, YS
from src.studies.forecast_accuracy import errors
from src.studies.forecast_accuracy.sample import CTRL

FE_LABEL = {'none': '无', 'industry': '行业 + 年度', 'firm': '公司 + 年度', 'firm+broker': '公司 + 年度 + 券商',
            'firm+broker+model': '公司 + 年度 + 券商 + 抽取模型', 'firm+broker+len': '公司 + 年度 + 券商 + 控制长度'}
CTRL_LABEL = {'SIZE_M': 'Size', 'BM': 'BM', 'MOM': 'Mom', 'VOL': 'Vol', 'ROA_T': 'ROA', 'LNAGE': 'LnAge'}
FILES = {'1a': 'table1a_dummy_share.csv', '1b': 'table1b_n_factors.csv', '1c': 'table1c_length.csv', '2': 'table2_a1_main.csv',
         '3': 'table3_a1_fe.csv', '4': 'table4_a2_main.csv', '5': 'table5_a2_fe.csv', '6': 'table6_a2_n_sd.csv',
         '7': 'table7_lnlen.csv', '8': 'table8_a1_single.csv', '9': 'table9_a1_definitions.csv',
         '10': 'table10_a2_definitions.csv', '11': 'table11_definition_counts.csv', '12': 'table12_y_sd.csv'}
METRIC_LABEL = {'NP': '净利润', 'EPS': 'EPS'}
LEN_SPEC = 'firm+broker+len'


def num(v, nd=2):
    """数字 -> 字符串，负号用“−”；缺失为 NA。"""
    if v is None or not np.isfinite(v):
        return 'NA'
    s = f'{v:.{nd}f}'
    return s.replace('-', '−')


def get(reg, analysis, category, y, fe, term, block='specs'):
    """reg_all 里的一行（Series）或 None。"""
    m = reg[(reg.analysis == analysis) & (reg.block == block) & (reg.category == category) & (reg.Y == y) & (reg.fe == fe)
            & (reg.term == term)]
    return None if m.empty else m.iloc[0]


def get_def(reg, analysis, category, y, term):
    """不同准确度指标（主设定）的一行：主变量取 specs 块，其余取 definitions 块。"""
    return get(reg, analysis, category, y, FE_MAIN, term, 'specs' if y in YS else 'definitions')


def def_rows(h):
    """窗口 h 的 18 个指标：[(定义, 口径, 列名)]，口径在外（NP 在前）、定义在内，顺序同 errors.DEFS。"""
    return [(k, m, errors.yname(k, m, h)) for m in errors.METRICS for k in errors.DEFS]


def coef_str(r, nd=2):
    return 'NA' if r is None else num(r.coef * 100, nd) + stars(r.p)


def t_str(r):
    return '' if r is None else f'({num(r.t)})'


def cell(r, nd=2):
    """系数（t），缺失为 NA；nd 为系数的小数位（t 值总是两位）。"""
    return 'NA' if r is None else f'{coef_str(r, nd)} {t_str(r)}'


def nd_of(y):
    """不同准确度指标表里系数的小数位：IFE、IFEAll、RawFE（乘以 100 后单位是占市值或股价的百分点，系数很小）用三位，其余两位。"""
    return 3 if y.startswith(('IFE', 'RAWFE')) else 2


def n_str(r):
    return 'NA' if r is None else str(int(r.n))


def table1a(D):
    rows = []
    for h, y in zip(HS, YS):
        d = D[D[y].notna()]
        row = {'窗口': f'H{h}', 'N': len(d), '公司数': d.code.nunique(), 'Y均值': d[y].mean(), 'Y标准差': d[y].std()}
        for c in CATS:
            row[f'{c}_占比'] = d[D_OF[c]].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def table1b(D, h=2):
    y = YS[HS.index(h)]
    d = D[D[y].notna()]
    rows = []
    for c in CATS:
        x = d.loc[d[D_OF[c]] == 1, N_OF[c] + '_RAW']
        w = d.loc[d[D_OF[c]] == 1, N_OF[c]]
        rows.append({'大类': c, '篇数': len(x), '均值': x.mean(), '标准差': x.std(), '中位数': x.median(), '最大值': x.max(),
                     '缩尾上限': w.max(), '缩尾后标准差': w.std()})
    return pd.DataFrame(rows)


def table1c(D, h=2):
    y = YS[HS.index(h)]
    d = D[D[y].notna()]
    rows = []
    for c in CATS:
        on = d[D_OF[c]] == 1
        rows.append({'大类': c, '有_篇数': int(on.sum()), '有_字数中位数': d.n_chars[on].median(),
                     '没有_篇数': int((~on).sum()), '没有_字数中位数': d.n_chars[~on].median()})
    return pd.DataFrame(rows)


def table7(reg):
    rows = []
    for h, y in zip(HS, YS):
        r = get(reg, 'a1', ALL, y, LEN_SPEC, LEN)
        rows.append({'分析': '分析一', '大类': ALL, '窗口': f'H{h}', 'LnLen': cell(r), 'N': n_str(r)})
    for c in CATS:
        for h, y in zip(HS, YS):
            r = get(reg, 'a2', c, y, LEN_SPEC, LEN)
            rows.append({'分析': '分析二', '大类': c, '窗口': f'H{h}', 'LnLen': cell(r), 'N': n_str(r)})
    return pd.DataFrame(rows)


def table2(reg):
    rows = []
    terms = [(d, f'D_{c}') for c, d in zip(CATS, DV)] + [(c, CTRL_LABEL[c]) for c in CTRL] + [('PEERLAG', 'PeerLag')]
    for term, label in terms:
        rc, rt = {'变量': label}, {'变量': ''}
        for h, y in zip(HS, YS):
            t = LAGS[HS.index(h)] if term == 'PEERLAG' else term
            r = get(reg, 'a1', ALL, y, FE_MAIN, t)
            rc[f'H{h}'], rt[f'H{h}'] = coef_str(r), t_str(r)
        rows += [rc, rt]
    extra = {'调整 R²': lambda r: num(r.adj_r2, 3), 'N': lambda r: str(int(r.n)), '公司数': lambda r: str(int(r.n_clusters))}
    for label, f in extra.items():
        row = {'变量': label}
        for h, y in zip(HS, YS):
            r = get(reg, 'a1', ALL, y, FE_MAIN, DV[0])
            row[f'H{h}'] = 'NA' if r is None else f(r)
        rows.append(row)
    for label in ('公司固定效应', '年度固定效应', '券商固定效应'):
        rows.append({'变量': label, **{f'H{h}': '是' for h in HS}})
    return pd.DataFrame(rows)


def table3(reg):
    rows = []
    for h, y in zip(HS, YS):
        for fe in FE5:
            row = {'Panel': f'H{h}', '固定效应': FE_LABEL[fe]}
            r0 = None
            for c, d in zip(CATS, DV):
                r = get(reg, 'a1', ALL, y, fe, d)
                row[f'D_{c}'] = cell(r)
                r0 = r0 if r0 is not None else r
            row['N'] = n_str(r0)
            rows.append(row)
    return pd.DataFrame(rows)


def table4(reg):
    rows = []
    for h, y in zip(HS, YS):
        row = {'窗口': f'H{h}'}
        for c in CATS:
            r = get(reg, 'a2', c, y, FE_MAIN, N_OF[c])
            row[c], row[f'{c}_N'] = cell(r), n_str(r)
        rows.append(row)
    return pd.DataFrame(rows)


def table5(reg):
    rows = []
    for h, y in zip(HS, YS):
        for fe in FE5:
            row = {'Panel': f'H{h}', '固定效应': FE_LABEL[fe]}
            for c in CATS:
                r = get(reg, 'a2', c, y, fe, N_OF[c])
                row[c], row[f'{c}_N'] = cell(r), n_str(r)
            rows.append(row)
    return pd.DataFrame(rows)


def table6(sds):
    t = sds.copy()
    t['窗口'] = [y[-2:] for y in t.Y]
    t['固定效应'] = t.fe.map(FE_LABEL)
    return t[['block', 'category', 'Y', '窗口', '固定效应', 'n', 'mean', 'sd']].rename(
        columns={'block': '块', 'category': '大类', 'n': 'N', 'mean': '均值', 'sd': '标准差'})


def table8(reg):
    rows = []
    for h, y in zip(HS, YS):
        for fe in FE5:
            row = {'Panel': f'H{h}', '固定效应': FE_LABEL[fe]}
            ns = []
            for c, d in zip(CATS, DV):
                r = get(reg, 'a1', ALL, y, fe, d, 'single')
                row[f'D_{c}'] = cell(r)
                ns.append(n_str(r))
            row['N'] = ns[0] if len(set(ns)) == 1 else '、'.join(ns)
            rows.append(row)
    return pd.DataFrame(rows)


def table9(reg, ysd):
    sd = ysd.set_index('Y').sd
    rows = []
    for h in HS:
        for k, m, y in def_rows(h):
            row = {'Panel': f'H{h}', '定义': k, '口径': METRIC_LABEL[m], 'Y': y, '主变量': '主变量' if y in YS else ''}
            r0 = None
            for c, d in zip(CATS, DV):
                r = get_def(reg, 'a1', ALL, y, d)
                row[f'D_{c}'] = cell(r, nd_of(y))
                r0 = r0 if r0 is not None else r
            row['N'] = n_str(r0)
            row['Y标准差×100'] = num(sd.get(y, np.nan) * 100, nd_of(y))
            rows.append(row)
    return pd.DataFrame(rows)


def table10(reg):
    rows = []
    for h in HS:
        for k, m, y in def_rows(h):
            row = {'Panel': f'H{h}', '定义': k, '口径': METRIC_LABEL[m], 'Y': y, '主变量': '主变量' if y in YS else ''}
            for c in CATS:
                r = get_def(reg, 'a2', c, y, N_OF[c])
                row[c], row[f'{c}_N'] = cell(r, nd_of(y)), n_str(r)
            rows.append(row)
    return pd.DataFrame(rows)


def table11(reg):
    rows = []
    for analysis, label in (('a1', '分析一'), ('a2', '分析二')):
        for c, d in zip(CATS, DV):
            cat, term = (ALL, d) if analysis == 'a1' else (c, N_OF[c])
            rs = [get_def(reg, analysis, cat, y, term) for y in errors.ALL_Y]
            rs = pd.DataFrame([r for r in rs if r is not None])
            neg, pos, p = rs.coef < 0, rs.coef > 0, rs.p
            rows.append({'分析': label, '大类': c, '指标数': len(errors.ALL_Y), '有结果': len(rs), '为负': int(neg.sum()),
                         '10%显著为负': int((neg & (p < 0.10)).sum()), '10%显著为正': int((pos & (p < 0.10)).sum()),
                         '5%显著为负': int((neg & (p < 0.05)).sum()), '5%显著为正': int((pos & (p < 0.05)).sum())})
    return pd.DataFrame(rows)


def table12(ysd):
    return ysd.rename(columns={'n': 'N', 'mean': '均值', 'sd': '标准差'})


def all_tables(D, reg, sds, ysd):
    """{文件名: 表}。"""
    t = {'1a': table1a(D), '1b': table1b(D), '1c': table1c(D), '2': table2(reg), '3': table3(reg), '4': table4(reg), '5': table5(reg),
         '6': table6(sds), '7': table7(reg), '8': table8(reg), '9': table9(reg, ysd), '10': table10(reg), '11': table11(reg),
         '12': table12(ysd)}
    return {FILES[k]: v for k, v in t.items()}
