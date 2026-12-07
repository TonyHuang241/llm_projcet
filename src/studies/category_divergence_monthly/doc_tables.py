"""category_divergence_monthly 文档《月度连接分布分歧度与预测离散度》用的 markdown 表格：只读输出目录 tables/ 下的 csv（主流程写出），
生成表格片段供贴入文档；--check 把文档里每张表与脚本生成的逐行（即逐格）比较，并把结果写进 manifest.json 的 doc_check。
不被主流程调用，不改 csv 和 parquet。

文档通篇用中文叫法：表格里的指标名、口径名、列名在这里由 csv 的列名 / 取值换成中文显示名（NAME、LABEL 两个对照字典；文档附录的
“文档用词与数据列名对照表”与之一致）。csv、parquet 的列名不变。

    python -m src.studies.category_divergence_monthly.doc_tables                 打印全部表格片段
    python -m src.studies.category_divergence_monthly.doc_tables --table 5       只打印表 5
    python -m src.studies.category_divergence_monthly.doc_tables --check         核对文档里的表与 csv
    python -m src.studies.category_divergence_monthly.doc_tables --excerpts      打印正文引用的若干数字

数字格式：相关系数、回归系数 3 位小数，t 值 2 位小数，负号用 “−”；星号 * p<0.10，** p<0.05，*** p<0.01（p 值取自 csv 的 p 列，
按公司聚类）。
"""
import argparse
import re
import sys

import numpy as np
import pandas as pd

from src.config import study_dir

OUT = study_dir('category_divergence_monthly', 'hs300_full', 'v3')
DOC = OUT / '月度连接分布分歧度与预测离散度.md'
SPEC = ['①', '②', '③', '④', '⑤']

# 指标的中文显示名（csv / parquet 列名 -> 文档用词）
NAME = {
    'JS_S': '逻辑分歧度', 'JS_S_NULL': '随机基准', 'EJS_S': '净逻辑分歧度', 'ZJS_S': '标准化净逻辑分歧度',
    'SD_MEAN_S': '大类有无分歧度', 'ENT_POOL': '大类分散度', 'n_sel': '入选券商数', 'n_sel_nonempty': '入选研报中图非空的篇数',
    'units_mean': '平均因素个数', 'AGE_MEAN': '入选研报距月末平均天数', 'n_new': '当月新研报篇数',
    'JS_S_B2': '逻辑分歧度（至少 2 家券商）', 'JS_S_B5': '逻辑分歧度（至少 5 家券商）',
    'JS_X': '逻辑分歧度（不同券商研报对）', 'JS_ALL': '逻辑分歧度（全部研报对）', 'JS_POOL': '逻辑分歧度（券商合并后）',
    'JS_X_NULL': '随机基准（流量口径）', 'EJS_X': '净逻辑分歧度（流量口径）', 'ZJS_X': '标准化净逻辑分歧度（流量口径）',
    'SD_MEAN': '大类有无分歧度（流量口径）', 'n_nonempty': '图非空的研报数', 'n_brokers': '图非空研报的券商数',
    'JS_X_B2': '逻辑分歧度（不同券商研报对，至少 2 家券商）', 'JS_X_B5': '逻辑分歧度（不同券商研报对，至少 5 家券商）',
    'AFD': '预测离散度', 'AFD_SAME_S': '同批研报预测离散度', 'AFD_SAME_S_NE': '同批研报预测离散度（只用图非空的入选研报）',
}
# 稳健性各行的中文说明（csv 的 label -> 文档用词）。逻辑一侧、预测一侧各自编号
LABEL = {
    '主口径': '主口径',
    'R1：每家券商取最新的一份图非空研报': '逻辑一侧改动一：每家券商取最新的一份图非空研报',
    'R2：窗口 180 天': '逻辑一侧改动二：窗口放宽到 180 天',
    'R3：窗口不设上限': '逻辑一侧改动三：窗口不设上限',
    'R4a：至少 2 家券商': '逻辑一侧改动四：至少 2 家券商',
    'R4b：至少 5 家券商': '逻辑一侧改动五：至少 5 家券商',
    'R5：只保留当月有新样本研报的公司月': '逻辑一侧改动六：只保留当月有新研报的公司月',
    'R6：去掉 1–3 月': '逻辑一侧改动七：去掉 1–3 月',
    'R7：只用 4、8、12 月末': '逻辑一侧改动八：只用 4、8、12 月末',
    'EJS_S': '换用净逻辑分歧度', 'SD_MEAN_S': '换用大类有无分歧度',
    'AFD 主口径': '预测离散度主口径',
    'V1：目标年度 = 尚未公布的当前财年': '预测一侧改动一：目标年度改为尚未公布的当前财年',
    'V2：沿用期 180 天': '预测一侧改动二：沿用期放宽到 180 天',
    'V3：流量口径：只用当月发布的预测': '预测一侧改动三：只用当月发布的预测',
    'V4：同批研报：只用进入 JS 计算的样本研报': '预测一侧改动四：只用当月进入逻辑分歧度计算的样本研报',
    'V5：预测对象换成净利润': '预测一侧改动五：预测对象换成净利润',
    'V6：不做 0.10 元的剔除': '预测一侧改动六：不剔除均值低于 0.10 元的公司月',
    'V7：至少 3 家券商': '预测一侧改动七：至少 3 家券商',
    'V8：目标年度 = 下一年': '预测一侧改动八：目标年度改为下一年',
    'R8：AFD_SAME_S 只用图非空的入选研报': '预测一侧改动九：同批研报预测离散度只用图非空的入选研报',
    'JS_X_B2：至少 2 家券商': '逻辑一侧：至少 2 家券商', 'JS_X_B5': '逻辑一侧：至少 5 家券商',
    'JS_ALL': '换用逻辑分歧度（全部研报对）', 'JS_POOL': '换用逻辑分歧度（券商合并后）',
    'EJS_X': '换用净逻辑分歧度（流量口径）', 'SD_MEAN': '换用大类有无分歧度（流量口径）',
}
# 稳健性表里预测一侧各口径的代号（csv 的 y 列）-> 文档用词
Y_LABEL = {'V1': LABEL['V1：目标年度 = 尚未公布的当前财年'], 'V2': LABEL['V2：沿用期 180 天'],
           'V3': LABEL['V3：流量口径：只用当月发布的预测'], 'V4': LABEL['V4：同批研报：只用进入 JS 计算的样本研报'],
           'V5': LABEL['V5：预测对象换成净利润'], 'V6': LABEL['V6：不做 0.10 元的剔除'], 'V7': LABEL['V7：至少 3 家券商'],
           'V8': LABEL['V8：目标年度 = 下一年']}
Y_SHORT = {'AFD': '预测离散度主口径', 'AFD_SAME_S': '同批研报预测离散度',
           'AFD_SAME_S_NE': LABEL['R8：AFD_SAME_S 只用图非空的入选研报'], **Y_LABEL}
# 流量口径汇总表里预测一侧口径的简称
Y_FLOW = {'AFD': '主口径', 'V1': '改动一', 'V2': '改动二', 'V3': '改动三', 'V4': '改动四', 'V5': '改动五', 'V6': '改动六',
          'V7': '改动七', 'V8': '改动八'}
GROUP = {'G1': '低组', 'G2': '中组', 'G3': '高组'}


def nm(v):
    return NAME.get(v, v)


def load():
    t = OUT / 'tables'
    return {p.stem: pd.read_csv(p, encoding='utf-8-sig') for p in sorted(t.glob('*.csv'))}


def num(v, nd):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '—'
    return f'{v:.{nd}f}'.replace('-', '−')


def stars(p):
    return '' if p is None or not np.isfinite(p) else '\\*\\*\\*' if p < 0.01 else '\\*\\*' if p < 0.05 else '\\*' if p < 0.1 else ''


def ct(coef, t, p, nd=3):
    if coef is None or not np.isfinite(coef):
        return '—'
    return f'{num(coef, nd)} ({num(t, 2)}){stars(p)}'


def pct(v, nd=1):
    return f'{v * 100:.{nd}f}%'


def get(df, **kw):
    x = df
    for k, v in kw.items():
        x = x[x[k] == v]
    return x


def one(df, **kw):
    x = get(df, **kw)
    if len(x) != 1:
        raise SystemExit(f'应恰有一行：{kw}，实际 {len(x)} 行')
    return x.iloc[0]


# ---------------------------------------------------------------- 各表

def t_data(d):
    kv = dict(zip(d['data_check'].key, d['data_check'].value))
    sc = d['share_check']
    g = lambda k: int(kv[k])  # noqa: E731
    lines = ['**表 1　样本研报与预测表的对应、券商名与券商编号、每股收益的股本口径**', '', '| 项目 | 数值 |', '|---|---:|',
             f'| 样本研报 | {g("n_reports")} |',
             f'| 按（研报编号，6 位股票代码）对应到有效预测行 | {g("status_matched_valid")} |',
             f'| 只对应到无效预测行 | {g("status_matched_invalid_only")} |',
             f'| 研报编号在预测表里，但对应的都是别的股票 | {g("status_rid_other_codes_only")} |',
             f'| 研报编号不在预测表里 | {g("status_rid_absent")} |',
             f'| 研报编号在预测表里对应多只股票的研报（按股票代码取本公司那一行） | {g("n_rid_multi_codes")} |',
             f'| 同一（研报编号，股票代码）对应多行 | {g("n_pair_multi_rows")} |',
             f'| 对应行的发布日与研报日期不同 | {g("n_matched_date_differs")} |',
             f'| 有本篇对 2024 年每股收益预测的研报（其中图非空） | {g("n_reports_with_own_eps_2024")}（{g("n_nonempty_with_own_eps_2024")}） |',
             f'| 券商编号个数（其中对应多个券商名的） | {g("n_orgcl")}（{g("n_orgcl_multi_names")}） |',
             f'| 券商名个数（其中对应多个券商编号的） | {g("n_broker_names")}（{g("n_broker_multi_orgcl")}） |',
             f'| 券商名不是其券商编号下最常见券商名的研报 | {g("n_reports_broker_not_modal_of_orgcl")} |',
             f'| 券商编号不是其券商名下最常见券商编号的研报 | {g("n_reports_orgcl_not_modal_of_broker")} |',
             f'| 流量口径逻辑分歧度有定义的公司月中，按券商名和按券商编号数出的券商数不同的 | '
             f'{g("flow_js_company_months_nbroker_ne_norgcl")} / {g("flow_js_company_months_checked")} |']
    scope = {'全部公司月': '全部公司月', '存量口径 JS_S 有定义的公司月': '存量口径逻辑分歧度有定义的公司月'}
    for _, r in sc[sc.subset == 'all'].iterrows():
        lines.append(f'| 股本口径（{scope[r.scope]}，{int(r.n_company_months)} 个）：各券商“净利润 ÷ 每股收益”的最大值 ÷ 最小值 − 1 '
                     f'不超过 1% 的占比 | {pct(r.share_le_1pct)} |')
        lines.append(f'| 同上，超过 10% 的占比；最大值 | {pct(r.share_gt_10pct, 2)}；{pct(r["max"])} |')
    return '\n'.join(lines)


def t_stock_sample(d):
    s = d['stock_sample']
    lines = ['**表 2　存量口径：各月末的公司月数、新旧程度和样本量**', '',
             '| 月末 | 快照公司月 | 逻辑分歧度有定义（至少 2 / 3 / 5 家券商） | 当月有新研报的占比 | 入选研报距月末平均天数（均值） | 平均入选券商数 | '
             '入选研报中图为空的占比 | 预测离散度有定义（全部公司） | 分析样本：逻辑分歧度与预测离散度 | 逻辑分歧度与同批研报预测离散度 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for _, r in s.iterrows():
        m = '合计' if r.month == 'all' else r.month
        lines.append(f'| {m} | {r.n_snapshots} | {r.n_js_b2} / {r.n_js} / {r.n_js_b5} | {pct(r.share_has_new)} | {r.age_mean:.1f} | '
                     f'{r.n_sel_mean:.1f} | {pct(r.share_sel_empty)} | {r.n_afd_all} | {r.n_afd} | {r.n_same} |')
    return '\n'.join(lines)


def t_describe(d, panel, no, title):
    x = d['x_describe'][d['x_describe'].panel == panel]
    lines = [f'**表 {no}　{title}**', '', '| 变量 | 样本量 | 均值 | 标准差 | 最小值 | 25 分位 | 中位数 | 75 分位 | 最大值 | 大于 0 的占比 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for _, r in x.iterrows():
        g0 = pct(r.share_gt0) if np.isfinite(r.share_gt0) else ''
        lines.append(f'| {nm(r.variable)} | {r.n} | {num(r["mean"], 3)} | {num(r.sd, 3)} | {num(r["min"], 3)} | {num(r.p25, 3)} | '
                     f'{num(r.p50, 3)} | {num(r.p75, 3)} | {num(r["max"], 3)} | {g0} |')
    return '\n'.join(lines)


def t_afd_describe(d, panel, no, title, ys):
    x = d['afd_describe'][d['afd_describe'].panel == panel]
    lines = [f'**表 {no}　{title}**', '',
             '| 口径 | 样本量 | 均值 | 标准差 | 1 分位 | 25 分位 | 中位数 | 75 分位 | 99 分位 | 最大值 | 平均券商数 | 因 0.10 元门槛剔除 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for y in ys:
        r = one(x, y=y)
        cut = '' if not np.isfinite(r.n_cut) else str(int(r.n_cut))
        lines.append(f'| {Y_SHORT[y]} | {r.n} | {num(r["mean"], 2)} | {num(r.sd, 2)} | {num(r.p01, 2)} | {num(r.p25, 2)} | {num(r.p50, 2)} | '
                     f'{num(r.p75, 2)} | {num(r.p99, 2)} | {num(r["max"], 2)} | {r.mean_brokers:.1f} | {cut} |')
    return '\n'.join(lines)


def t_pooled(c, no, title, xs, ys):
    lines = [f'**表 {no}　{title}**', '',
             '| 预测一侧 | 逻辑一侧 | 秩相关 | 线性相关：ln(1 + 预测离散度) | 线性相关：缩尾后的预测离散度 | 样本量 | 公司数 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for y in ys:
        for x in xs:
            cells = [ct(*one(c, y=y, x=x, fe='none', form=f)[['corr', 't', 'p']]) for f in ('rank', 'ln', 'w')]
            r = one(c, y=y, x=x, fe='none', form='rank')
            lines.append(f'| {nm(y)} | {nm(x)} | ' + ' | '.join(cells) + f' | {r.n} | {r.n_firms} |')
    return '\n'.join(lines)


def t_fe(c, no, title, xs, ys):
    lines = [f'**表 {no}　{title}**', '',
             '| 预测一侧 | 逻辑一侧 | 扣除月份均值：秩 | ln(1 + ·) | 缩尾 | 扣除公司和月份均值：秩 | ln(1 + ·) | 缩尾 | 有效样本量（公司数） |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for y in ys:
        for x in xs:
            cells = [ct(*one(c, y=y, x=x, fe=fe, form=f)[['corr', 't', 'p']]) for fe in ('month', 'stock_code+month')
                     for f in ('rank', 'ln', 'w')]
            r = one(c, y=y, x=x, fe='stock_code+month', form='rank')
            lines.append(f'| {nm(y)} | {nm(x)} | ' + ' | '.join(cells) + f' | {r.n}（{r.n_firms}） |')
    return '\n'.join(lines)


def t_monthly(mc, no, title, xs, ys):
    head = '| 月 | ' + ' | '.join(f'{nm(y)}：样本量 | ' + ' | '.join(nm(x) for x in xs) for y in ys) + ' |'
    lines = [f'**表 {no}　{title}**', '', head, '|---|' + '|'.join(['---:'] * (len(ys) * (len(xs) + 1))) + '|']
    for m in sorted(mc.month.unique()):
        cells = []
        for y in ys:
            cells.append(str(one(mc, y=y, x=xs[0], month=m).n))
            cells += [num(one(mc, y=y, x=x, month=m).spearman, 3) for x in xs]
        lines.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def t_monthly_sum(ms, no, title, xs, ys):
    lines = [f'**表 {no}　{title}**', '',
             '| 预测一侧 | 逻辑一侧 | 方法 | 月数 | 均值 | 最小 | 最大 | 为正的月数 | 样本量不少于 30 的月数 | 其均值 | t 值 |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    mcn = {'spearman': '秩相关', 'pearson_ln': '线性相关：ln(1 + ·)'}
    for y in ys:
        for x in xs:
            for meth in ('spearman', 'pearson_ln'):
                r = one(ms, y=y, x=x, method=meth)
                lines.append(f'| {nm(y)} | {nm(x)} | {mcn[meth]} | {r.n_months} | {num(r["mean"], 3)} | {num(r["min"], 3)} | '
                             f'{num(r["max"], 3)} | {r.n_pos} | {r.n_months30} | {num(r.mean30, 3)} | {num(r.t30, 2)} |')
    return '\n'.join(lines)


def t_groups(g, no, title, x, ys):
    lines = [f'**表 {no}　{title}**', '',
             f'| 预测一侧 | 组 | 公司月数 | {nm(x)}均值 | 预测离散度均值 | 预测离散度中位数 | 缩尾后均值 | ln(1 + 预测离散度) 均值 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for y in ys:
        for gr in ('G1', 'G2', 'G3', 'H-L'):
            r = one(g, y=y, x=x, group=gr)
            if gr == 'H-L':
                lines.append(f'| {nm(y)} | 高组 − 低组 | {r.n} | {num(r.x_mean, 3)} | {ct(r.afd_mean, r.afd_mean_t, r.afd_mean_p, 2)} | '
                             f'{num(r.afd_median, 2)} | {ct(r.wafd_mean, r.wafd_mean_t, r.wafd_mean_p, 2)} | '
                             f'{ct(r.lafd_mean, r.lafd_mean_t, r.lafd_mean_p, 3)} |')
            else:
                lines.append(f'| {nm(y)} | {GROUP[gr]} | {r.n} | {num(r.x_mean, 3)} | {num(r.afd_mean, 2)} | {num(r.afd_median, 2)} | '
                             f'{num(r.wafd_mean, 2)} | {num(r.lafd_mean, 3)} |')
    return '\n'.join(lines)


def t_reg(rg, no, title, xs, ys, form, nd):
    lines = [f'**表 {no}　{title}**', '', '| 预测一侧 | 解释变量 | ① | ② | ③ | ④ | ⑤ |', '|---|---|---:|---:|---:|---:|---:|']
    for y in ys:
        for x in xs:
            cells = [ct(*one(rg, y=y, x=x, form=form, spec_no=s)[['coef', 't', 'p']], nd=nd) for s in range(1, 6)]
            lines.append(f'| {nm(y)} | {nm(x)} | ' + ' | '.join(cells) + ' |')
        ns = []
        for s in range(1, 6):
            n = get(rg, y=y, form=form, spec_no=s).n
            if n.nunique() > 1:
                raise SystemExit(f'{y} 设定 {s}：各解释变量的样本量不同')
            ns.append(str(int(n.iloc[0])))
        lines.append(f'| {nm(y)} | 样本量 | ' + ' | '.join(ns) + ' |')
    return '\n'.join(lines)


def rob_cells(r):
    return [ct(r.spearman, r.spearman_t, r.spearman_p), ct(r.spearman_month, r.spearman_month_t, r.spearman_month_p),
            ct(r.coef3, r.t3, r.p3), str(int(r.n))]


def t_rob_js(rb, no, title):
    lines = [f'**表 {no}　{title}**', '',
             '| 改动 | 逻辑一侧的指标 | 预测离散度：混合秩相关 | 扣除月份均值后的秩相关 | 设定 ③ | 样本量 | '
             '同批研报预测离散度：混合秩相关 | 扣除月份均值后的秩相关 | 设定 ③ | 样本量 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label in rb[rb.kind.isin(['main', 'js', 'x'])].label.unique():
        a, b = one(rb, label=label, y='AFD'), one(rb, label=label, y='AFD_SAME_S')
        lines.append(f'| {LABEL[label]} | {nm(a.x)} | ' + ' | '.join(rob_cells(a) + rob_cells(b)) + ' |')
    return '\n'.join(lines)


def t_rob_y(rb, no, title, main_label='主口径'):
    lines = [f'**表 {no}　{title}**', '', '| 预测一侧的口径 | 混合秩相关 | 扣除月份均值后的秩相关 | 设定 ③ | 样本量 |',
             '|---|---:|---:|---:|---:|']
    rows = [('预测离散度主口径', one(rb, label=main_label, y='AFD'))]
    rows += [(LABEL[r.label], r) for _, r in rb[(rb.kind == 'afd') & (rb.y != 'AFD')].iterrows()]
    if 'AFD_SAME_S' in set(rb.y):
        rows += [('同批研报预测离散度', one(rb, label=main_label, y='AFD_SAME_S'))]
        rows += [(LABEL[r.label], r) for _, r in rb[rb.kind == 'y'].iterrows()]
    for name, r in rows:
        lines.append(f'| {name} | ' + ' | '.join(rob_cells(r)) + ' |')
    return '\n'.join(lines)


def t_flow_sample(d):
    s = d['flow_sample']
    lines = ['**表 15　流量口径：各月的公司月数和样本量**', '',
             '| 月 | 有研报的公司月 | 有图非空研报的公司月 | 逻辑分歧度有定义（至少 2 / 3 / 5 家券商） | 预测离散度有定义（全部公司） | '
             '分析样本：逻辑分歧度与预测离散度 | 逻辑分歧度与预测一侧改动三 | 逻辑分歧度与预测一侧改动四 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for _, r in s.iterrows():
        m = '合计' if r.month == 'all' else r.month
        lines.append(f'| {m} | {r.n_company_months} | {r.n_nonempty} | {r.n_js_b2} / {r.n_js} / {r.n_js_b5} | {r.n_afd_all} | {r.n_afd} | '
                     f'{r.n_v3} | {r.n_v4} |')
    return '\n'.join(lines)


def t_flow_corr(c, no, title, xs):
    lines = [f'**表 {no}　{title}**', '',
             '| 逻辑一侧 | 混合：秩相关 | ln(1 + ·) | 缩尾 | 扣除月份均值：秩 | ln(1 + ·) | 缩尾 | 扣除公司和月份均值：秩 | 样本量 | 有效样本量 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in xs:
        cells = [ct(*one(c, y='AFD', x=x, fe=fe, form=f)[['corr', 't', 'p']]) for fe in ('none', 'month') for f in ('rank', 'ln', 'w')]
        cells.append(ct(*one(c, y='AFD', x=x, fe='stock_code+month', form='rank')[['corr', 't', 'p']]))
        lines.append(f'| {nm(x)} | ' + ' | '.join(cells) + f' | {one(c, y="AFD", x=x, fe="none", form="rank").n} | '
                     f'{one(c, y="AFD", x=x, fe="stock_code+month", form="rank").n} |')
    return '\n'.join(lines)


def t_flow_rob(rb, no, title):
    lines = [f'**表 {no}　{title}**', '', '| 改动 | 逻辑一侧的指标 | 预测一侧的口径 | 混合秩相关 | 扣除月份均值后的秩相关 | 设定 ③ | 样本量 |',
             '|---|---|---|---:|---:|---:|---:|']
    for _, r in rb.iterrows():
        lines.append(f'| {LABEL[r.label]} | {nm(r.x)} | {Y_FLOW[r.y]} | ' + ' | '.join(rob_cells(r)) + ' |')
    return '\n'.join(lines)


def t_pairs(d):
    s, r = d['pairs_summary'], d['pairs_results']
    cn = {'flow': '流量：同一自然月', 'stock': '存量：同一公司月快照'}
    lines = ['**表 19　研报对层面：同一组内两篇的逻辑差别与预测差距**', '',
             '| 口径 | 研报对数（去重后） | 组数 | 公司数 | 两篇逻辑差别的均值 | 预测差距中位数 | 混合秩相关 | 混合线性相关：ln(1 + 预测差距) | '
             '组内比较：预测差距的百分位 | 加控制变量 | 组内比较：ln(1 + 预测差距) | 加控制变量 | 回归样本量（组数） |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for smp in ('stock', 'flow'):
        a = one(s, sample=smp)
        x = r[r['sample'] == smp]
        pooled = [ct(*one(x, kind='pooled', y=y)[['coef', 't', 'p']]) for y in ('rank(G)', 'ln(1+G)')]
        fe = []
        for y, nd in (('rank(G)', 2), ('ln(1+G)', 4)):
            for c in (True, False):
                rr = x[(x.kind == 'fe_group') & (x.y == y) & (x.controls.notna() == (not c))]
                fe.append(ct(*rr.iloc[0][['coef', 't', 'p']], nd=nd))
        f0 = x[x.kind == 'fe_group'].iloc[0]
        lines.append(f'| {cn[smp]} | {a.n_pairs}（{a.n_unique_pairs}） | {a.n_groups} | {a.n_firms} | {num(a.js_mean, 3)} | '
                     f'{num(a.g_median, 2)} | ' + ' | '.join(pooled + fe) + f' | {int(f0.n)}（{int(f0.n_groups)}） |')
    return '\n'.join(lines)


XS_S = ['JS_S', 'EJS_S', 'SD_MEAN_S']
YS_S = ['AFD', 'AFD_SAME_S']
XS_F = ['JS_X', 'JS_ALL', 'JS_POOL', 'EJS_X', 'SD_MEAN']


def render(d):
    out = {1: t_data(d), 2: t_stock_sample(d),
           3: t_describe(d, 'stock', 3, '存量口径：逻辑一侧各变量的描述统计（逻辑分歧度有定义的公司月）'),
           4: t_afd_describe(d, 'stock', 4, '存量口径：预测离散度各口径的描述统计（逻辑分歧度有定义的公司月，原值，单位：%）',
                             ['AFD', 'AFD_SAME_S', 'AFD_SAME_S_NE', 'V1', 'V2', 'V5', 'V6', 'V7', 'V8']),
           5: t_pooled(d['s_corr'], 5, '存量口径：混合相关（相关系数，括号内为按公司聚类的 t 值）', XS_S, YS_S),
           6: t_monthly(d['s_monthly'], 6, '存量口径：逐月横截面的秩相关', XS_S, YS_S),
           7: t_monthly_sum(d['s_monthly_sum'], 7, '存量口径：逐月横截面相关的时序汇总', XS_S, YS_S),
           8: t_fe(d['s_corr'], 8, '存量口径：扣除固定效应后的相关（括号内为按公司聚类的 t 值）', XS_S, YS_S),
           9: t_groups(d['s_groups'], 9, '存量口径：每月按逻辑分歧度分三组', 'JS_S', YS_S),
           10: t_groups(d['s_groups'], 10, '存量口径：每月按净逻辑分歧度分三组', 'EJS_S', YS_S),
           11: t_reg(d['s_reg'], 11, '存量口径：回归，被解释变量为 ln(1 + 预测离散度)', XS_S, YS_S, 'ln', 3),
           12: t_reg(d['s_reg'], 12, '存量口径：回归，被解释变量为缩尾后的预测离散度（单位：%）', XS_S, YS_S, 'w', 3),
           13: t_rob_js(d['s_robust'], 13, '存量口径稳健性：逻辑一侧'),
           14: t_rob_y(d['s_robust'], 14, '存量口径稳健性：预测一侧（逻辑一侧都用逻辑分歧度）'),
           15: t_flow_sample(d),
           16: t_flow_corr(d['f_corr'], 16, '流量口径：逻辑一侧各指标与预测离散度主口径的相关（括号内为按公司聚类的 t 值）', XS_F),
           17: t_reg(d['f_reg'], 17, '流量口径：回归，被解释变量为 ln(1 + 预测离散度)', XS_F, ['AFD'], 'ln', 3),
           18: t_flow_rob(d['f_robust'], 18, '流量口径：预测离散度各口径和逻辑一侧各指标的汇总'),
           19: t_pairs(d)}
    return out


def excerpts(d):
    lines = []
    for k in ('stock_flow_corr', 'age_by_month', 'afd_cut', 'share_check', 'orgcl_multi'):
        lines.append(f'[{k}.csv]')
        lines.append(d[k].to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    xc = d['x_corr']
    lines.append('[x_corr.csv：与 JS_S / JS_X 的 Spearman]')
    lines.append(xc[xc.row.isin(['JS_S', 'JS_X'])].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    return '\n'.join(lines)


# ---------------------------------------------------------------- 核对

def doc_tables_in(md):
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


def check():
    gen = render(load())
    found = doc_tables_in(DOC.read_text(encoding='utf-8'))
    n_rows = n_cells = 0
    errs = []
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
        print(f'表 {no}：{len(rows)} 行，不一致 {e} 格')
    missing = sorted(set(gen) - set(found))
    if missing:
        errs.append(f'脚本生成、但文档里没有的表：{missing}')
    print(f'合计比较 {n_rows} 行、{n_cells} 格，问题 {len(errs)} 处')
    from src.studies.category_divergence_monthly.selfcheck import record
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
