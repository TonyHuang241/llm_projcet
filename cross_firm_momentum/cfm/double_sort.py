"""第三步 double：行业动量 IND × 逻辑链同伴动量 PR 的 5 × 5 条件双重排序。读 output/peers.csv、日行情、因子文件、行业表，按 config 的
frequency 写 double_sort_table_<频率>.csv（论文格式的展示表）、double_sort_details_<频率>.csv（明细表）。期序列、期收益、窗口累计收益、
PR、分组规则、组合加权、回归和写文件都用 momentum 的函数，口径与单排序完全相同。

行业      申万一级行业（2021，industry.xlsx 的沪深 A 股，补 manual_industry）。
IND       排序期 t：IND_it = 与公司 i 同一申万一级行业的全部其他沪深 A 股（行业表里该行业的股票，去掉 i）过去 w 期累计收益的等权均值；
          累计收益与 PR 的同伴收益同一取法（momentum.window_returns：w 期收益连乘、w 期都要有收益），至少 1 家有累计收益。
样本      每个 类别 × K、每个排序期：有 PR、有 IND、有持有期收益的公司。没有行业或同行业没有有效收益的公司不进入。
排序      每个排序期先按 IND 分 I1 … I5，再在每个 IND 组内按 PR 分 P1 … P5（每次都用 momentum.form_groups 的规则），25 格每期都要非空。
组合      每格 EW / VW（同单排序）；每个 I 行的 P5 − P1；每个 P 列的 I5 − I1；I5 − I1 行的 P5 − P1（差中差）；AVG 行 = 5 个 I 组同一
          P 列的等权平均（控制行业动量后的逻辑链动量组合）及其 P5 − P1。单格和 AVG 的单格为 R − RF，所有高减低不减 RF。"""
import pandas as pd

from . import data
from .momentum import (HL, MEAN, T_COLS, UNIT, WEIGHTINGS, factor_name, form_groups, peer_mean, portfolios, prepare, records, save,
                       stars, t_name, xl_text)

AVG = 'AVG'


def labels(cfg):
    """(I 组名, P 组名, I 高减低名, P 高减低名)：I1…I5、P1…P5、I5-I1、P5-P1（明细表用 ASCII 连字符）。"""
    ng = cfg.n_groups
    return [f'I{i}' for i in range(1, ng + 1)], [f'P{j}' for j in range(1, ng + 1)], f'I{ng}-I1', f'P{ng}-P1'


def industry_momentum(p, ind, codes):
    """codes 里有行业的公司每个排序期的 IND（code、period、IND）：同行业其他全部股票（ind 的 index）窗口累计收益 p.win 的等权均值。"""
    c = pd.DataFrame({'code': sorted(codes)}).assign(sw=lambda x: x.code.map(ind)).dropna()
    pairs = c.merge(pd.DataFrame({'peer': ind.index, 'sw': ind.to_numpy()}), on='sw')
    return peer_mean(pairs[pairs.code != pairs.peer], p.win, p.forms, 1, 'IND')


def cell_portfolios(cfg, mem, forms, scope):
    """双重排序成分表（ig、group 两列组号）-> ({行: {加权: 排序期 × 列}}, {行: 排序期 × 列 的股票数})。行为 I1…I5、AVG、I5-I1，
    列为 G1…G5 和 H-L（= G5 − G1）。AVG = 5 个 I 行同列的平均（其 H-L 由平均后的 G5、G1 相减）；I5-I1 = I5 行 − I1 行（H-L 列即差中差）。
    股票数：高减低和 AVG 为所含各格之和。"""
    I, _, ihl, _ = labels(cfg)
    ng = cfg.n_groups
    ret, cnt = {}, {}
    for i, ig in enumerate(I, 1):
        ret[ig], cnt[ig] = portfolios(mem[mem.ig == i], ng)
        if list(cnt[ig].index) != forms or cnt[ig].isna().any().any():
            raise SystemExit(f'{scope} {ig}：有排序期的格子是空的')
    ret[AVG] = {}
    for w in WEIGHTINGS:
        a = sum(ret[ig][w] for ig in I) / ng
        a[HL] = a[f'G{ng}'] - a['G1']
        ret[AVG][w] = a
    cnt[AVG] = sum(cnt[ig] for ig in I)
    ret[ihl] = {w: ret[I[-1]][w] - ret[I[0]][w] for w in WEIGHTINGS}
    cnt[ihl] = cnt[I[-1]] + cnt[I[0]]
    return ret, cnt


def double_table(det, cfg, holds):
    """论文格式的展示表：每个 K（ks 的顺序）× 类别 × 加权（EW 在前）一张，编号连续，表间空一行。表头：行业动量＼逻辑链动量、
    P1（低）… P5（高）、P5−P1、各 α_M（M 取 double_sort_models）。行：I1（低）… I5（高）、平均、I5−I1、各 α_M，每行下面一行括号 t。
    I 行和平均行：P 列为 MEAN，P5−P1 列为该行 P5 − P1 的均值，α_M 列为该行 P5 − P1 的 α；I5−I1 行：P 列为该列 I5 − I1 的均值，
    P5−P1 列为差中差均值，α_M 列为差中差的 α；α_M 行：P 列为该列 I5 − I1 的 α，P5−P1 列为差中差的 α，α × α 区域留空。
    数值 3 位小数加星号，t 2 位小数，t 类型和星号按 t_stat，都写成 Excel 文本公式。"""
    unit, count, adj = UNIT[cfg.frequency]
    tcol, pcol = T_COLS[cfg.t_stat]
    I, P, ihl, phl = labels(cfg)
    ms = cfg.ds_models
    sw = f'当{unit}收益' if cfg.signal_periods == 1 else f'过去 {cfg.signal_periods} {count}累计收益'
    sym = lambda g: g.replace('-', '−')  # noqa: E731  展示用减号
    head = (['行业动量＼逻辑链动量'] + [f'{x}（低）' if x == P[0] else f'{x}（高）' if x == P[-1] else x for x in P] + [sym(phl)]
            + [f'α_{m}' for m in ms])
    names = {ig: ig for ig in I} | {I[0]: f'{I[0]}（低）', I[-1]: f'{I[-1]}（高）', AVG: '平均', ihl: sym(ihl)}
    wname = {'EW': '等权', 'VW': '市值加权'}
    rows, n = [], 0
    for k in cfg.ks:
        for c in cfg.cls:
            for w in WEIGHTINGS:
                d = det[(det.K == k) & (det.cls == c) & (det.weighting == w)].set_index(['ind_group', 'pr_group', 'model'])

                def cell(ig, pg, m):
                    x = d.loc[(ig, pg, m)]
                    return xl_text(f'{x.alpha_pct:.3f}{stars(x[pcol])}'), xl_text(f'({x[tcol]:.2f})')

                n += 1
                rows.append([f'表 {n}  {cfg.cls_cat[c]}类（{c}）：行业动量与逻辑链同伴动量的条件双重排序，{adj}，{wname[w]}，K = {k}'])
                rows.append(head)
                body = [(names[ig], [cell(ig, pg, MEAN) for pg in P + [phl]] + [cell(ig, phl, m) for m in ms]) for ig in I + [AVG, ihl]]
                body += [(f'α_{m}', [cell(ihl, pg, m) for pg in P + [phl]] + [('', '')] * len(ms)) for m in ms]
                for name, cells in body:
                    rows.append([name] + [v for v, _ in cells])
                    rows.append([''] + [t for _, t in cells])
                rows.append([f'注：持有{unit} {holds[0]} 至 {holds[-1]}（{len(holds)} {count}），单位为 %／{unit}。每{unit}末先按行业动量 IND 把样本'
                             f'公司分为 I1（低）… I5（高）五组，再在每个 IND 组内按逻辑链同伴动量 PR 分为 P1（低）… P5（高）五组（条件排序），'
                             f'持有下一{unit}；IND 为同一申万一级行业（2021）全部其他沪深 A 股{sw}的等权均值，PR 为 K 家逻辑链同伴{sw}的等权均值。'
                             f'I1 … I5 行和“平均”行（5 个 IND 组同一 P 列的等权平均，即控制行业动量后的逻辑链动量组合）的 P1 … P5 列为组合收益'
                             f'减 RF 的均值，P5−P1 列为该行 P5 − P1 的均值，α 列为该行 P5 − P1 对各模型{factor_name(cfg)}回归的截距；I5−I1 行的'
                             f' P1 … P5 列为该列 I5 − I1 的均值，P5−P1 列为差中差（I5 行的 P5 − P1 减 I1 行的 P5 − P1）的均值，α 列为差中差的 α；'
                             f'α 行的 P1 … P5 列为该列 I5 − I1 的 α，P5−P1 列为差中差的 α。高减低组合不减 RF。'
                             f'括号内为{t_name(cfg)}；***、**、* 分别表示在 1%、5%、10% 水平上显著。'])
                rows.append([])
    return rows


def run(cfg):
    ind = data.load_industry(cfg)
    p = prepare(cfg, extra=ind.index)
    sample = set(p.pe.code)
    firms = set(data.load_reports(cfg).code)
    miss = lambda s: sorted(s - set(ind.index))  # noqa: E731
    print(f'  行业表 {len(ind)} 家（含 manual_industry {len(cfg.manual_industry)} 家）；研报公司 {len(firms)} 家中没有行业的 '
          f'{len(miss(firms))} 家 {miss(firms)}；同伴表公司 {len(sample)} 家中没有行业的 {len(miss(sample))} 家 {miss(sample)}')
    indm = industry_momentum(p, ind, sample)
    I, P, ihl, phl = labels(cfg)
    rows = []
    for c in cfg.cls:
        for k in cfg.ks:
            scope = f'{c} K={k}'
            s = p.sig[c, k].merge(indm, on=['code', 'period'], how='inner', validate='1:1')
            s = s.merge(p.sr, on=['code', 'period'], how='inner', validate='1:1')
            mem = form_groups(cfg, form_groups(cfg, s, scope, col='IND', out='ig'), scope, col='PR', by=['period', 'ig'])
            ret, cnt = cell_portfolios(cfg, mem, p.forms, scope)
            for w in WEIGHTINGS:
                for ig in I + [AVG, ihl]:
                    for g, pg in zip(cfg.groups + [HL], P + [phl]):
                        rows += records(cfg, p, ret[ig][w][g].to_numpy(), g == HL or ig == ihl, cnt[ig][g].mean(),
                                        cls=c, K=k, weighting=w, ind_group=ig, pr_group=pg)
    det = pd.DataFrame(rows)
    tab = double_table(det, cfg, p.holds)
    f_tab, f_det = save(cfg, 'double_sort', tab, det)
    one = det[det.ind_group.isin(I) & det.pr_group.isin(P)].mean_n_stocks
    print(f'  每格每期平均股票数 {one.min():.2f} … {one.max():.2f}；{f_tab.name} {len(tab)} 行，{f_det.name} {len(det)} 行')
