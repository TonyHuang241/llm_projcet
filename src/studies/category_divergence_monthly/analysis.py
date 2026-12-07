"""category_divergence_monthly 的分析：分歧度指标与月度 AFD 的相关（混合、逐月横截面、扣除固定效应）、三分组、回归和稳健性汇总
（口径见本目录 __init__.py 开头）。存量口径（主）和流量口径（对照）用同一套函数，只是面板、指标和控制变量不同。

AFD 很右偏，统一用三种形式：秩（Spearman）、ln(1 + AFD)、在分析样本内按 1%/99% 缩尾的 AFD。分析样本 = 分歧度指标有定义且该口径
AFD 有定义的公司月；缩尾和求秩都在这个样本内做。回归用 src.ols.fit（按公司聚类，CR1，p 值用 t(G−1)，反复剔除固定效应单例）。"""
import numpy as np
import pandas as pd

from src.ols import fit, stars, winsor

FORMS = {'rank': '秩', 'ln': 'ln(1+AFD)', 'w': '缩尾 AFD'}
FORM_COL = {'rank': 'RY', 'ln': 'LY', 'w': 'WY'}
MIN_GROUP_MONTH = 15  # 三分组：当月分析样本少于这么多个公司月的月份不参与
MIN_MONTH_N = 30  # 逐月相关的汇总里另给只用 N ≥ 30 的月份
MIN_CORR_N = 3  # 逐月相关至少这么多个观测才计算


def prep(P, x, y, ycols, keep=()):
    """分析样本：x 和 y 都有定义的行。ycols[y] = (AFD 列, 券商数列)。加 Y（原值）、LY = ln(1 + Y)、WY（样本内 1%/99% 缩尾）、
    RY、RX（样本内的秩，并列取平均秩）、LN_NY = ln(Y 所用的券商数)。"""
    col, ncol = ycols[y]
    cols = list(dict.fromkeys(['stock_code', 'code', 'month', 'sw', x, col, ncol] + list(keep)))
    s = P[cols][P[x].notna() & P[col].notna()].copy()
    s['X'] = s[x].astype(float)
    s['Y'] = s[col].astype(float)
    s['LY'] = np.log1p(s.Y)
    s['WY'] = winsor(s.Y)
    s['RY'] = s.Y.rank()
    s['RX'] = s.X.rank()
    s['LN_NY'] = np.log(s[ncol].astype(float))
    return s.reset_index(drop=True)


def zs(v):
    v = v.astype(float)
    return (v - v.mean()) / v.std(ddof=1)


def corr_t(s, a, b, fe=()):
    """a、b 两列的相关系数（fe 非空时先对固定效应去均值）和按公司聚类的 t 值：把 b 标准化后对标准化的 a 回归（fe 非空时回归里加
    固定效应虚拟变量，t 与偏相关检验同一件事）。fe 非空时先反复剔除固定效应单例。返回 (相关, t, p, 有效样本数, 公司数)。"""
    from src.ols import drop_singletons, within
    d = s[['stock_code', 'month', a, b]].dropna()
    if fe:
        d, _ = drop_singletons(d, list(fe))
    if len(d) < 5:
        return np.nan, np.nan, np.nan, len(d), d.stock_code.nunique()
    if fe:
        z = within(d, [a, b], list(fe))
        r = float(np.corrcoef(z[:, 0], z[:, 1])[0, 1])
    else:
        r = float(np.corrcoef(d[a].astype(float), d[b].astype(float))[0, 1])
    d = d.assign(_y=zs(d[b]), _x=d[a].astype(float))
    res, _ = fit(d, '_y', ['_x'], [], list(fe), 'stock_code', standardize=True)
    if not res:
        return r, np.nan, np.nan, len(d), d.stock_code.nunique()
    return r, res[0]['t'], res[0]['p'], res[0]['n'], d.stock_code.nunique()


# ---------------------------------------------------------------- B1、B3：混合相关、扣除固定效应后的相关

def pooled_corr(P, xs, ys, ycols, fes=((), ('month',), ('stock_code', 'month'))):
    """每个 x × y × 固定效应（无 / 月份 / 公司 + 月份）× 形式一行：corr、t、p、n、n_firms。形式：rank（x 和 AFD 的秩，无固定效应时
    即 Spearman）、ln（x 与 ln(1+AFD) 的 Pearson）、w（x 与缩尾 AFD 的 Pearson）。去均值的版本用分析样本内的秩 / 变换再去均值。"""
    rows = []
    for y in ys:
        for x in xs:
            s = prep(P, x, y, ycols)
            for fe in fes:
                for form in FORMS:
                    a = 'RX' if form == 'rank' else 'X'
                    r, t, p, n, nf = corr_t(s, a, FORM_COL[form], fe)
                    rows.append(dict(y=y, x=x, fe='+'.join(fe) or 'none', form=form, corr=r, t=t, p=p, n=n, n_firms=nf,
                                     n_sample=len(s)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- B2：逐月横截面相关

def monthly_corr(P, xs, ys, ycols):
    """每个 y × x × 月一行：n、spearman（月内求秩）、pearson_ln、pearson_w（缩尾在整个分析样本内做）。"""
    rows = []
    for y in ys:
        for x in xs:
            s = prep(P, x, y, ycols)
            for m, g in s.groupby('month', sort=True):
                rec = dict(y=y, x=x, month=m, n=len(g))
                if len(g) >= MIN_CORR_N:
                    rec['spearman'] = float(np.corrcoef(g.X.rank(), g.Y.rank())[0, 1])
                    rec['pearson_ln'] = float(np.corrcoef(g.X, g.LY)[0, 1])
                    rec['pearson_w'] = float(np.corrcoef(g.X, g.WY)[0, 1])
                rows.append(rec)
    return pd.DataFrame(rows)


def monthly_summary(mc):
    """逐月相关的时序汇总：每个 y × x × 方法一行：月数、均值、最小、最大、为正的月数；只用 N ≥ 30 的月份时的月数、均值、
    t = 均值 ÷ (标准差 / √月数)。"""
    rows = []
    for (y, x), g in mc.groupby(['y', 'x'], sort=False):
        for meth in ('spearman', 'pearson_ln', 'pearson_w'):
            v = g[meth].dropna()
            v30 = g.loc[g.n >= MIN_MONTH_N, meth].dropna()
            t30 = v30.mean() / (v30.std(ddof=1) / np.sqrt(len(v30))) if len(v30) >= 2 else np.nan
            rows.append(dict(y=y, x=x, method=meth, n_months=len(v), mean=v.mean(), min=v.min(), max=v.max(),
                             n_pos=int((v > 0).sum()), n_months30=len(v30), mean30=v30.mean() if len(v30) else np.nan, t30=t30,
                             months30=';'.join(g.loc[g.n >= MIN_MONTH_N, 'month'])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- B4：三分组

def tercile_groups(P, xs, ys, ycols):
    """每个月内按 x 分三组（月内求秩后 pd.qcut 三等分，G1 最低）；当月分析样本少于 MIN_GROUP_MONTH 的月份不参与。返回
    (各组一行的表：y、x、group、n、AFD 均值、中位数、缩尾均值、ln(1+AFD) 均值，以及 H−L 行（差、按公司聚类的 t）, 不参与的月份)。
    H−L 的 t：在 G1 ∪ G3 的公司月上把 AFD（或缩尾 AFD、ln(1+AFD)）对“是否 G3”回归（不加固定效应），按公司聚类。"""
    rows, skipped = [], {}
    for y in ys:
        for x in xs:
            s = prep(P, x, y, ycols)
            cnt = s.groupby('month').size()
            use = cnt[cnt >= MIN_GROUP_MONTH].index
            skipped[f'{y}|{x}'] = {m: int(n) for m, n in cnt[cnt < MIN_GROUP_MONTH].items()}
            s = s[s.month.isin(use)].copy()
            s['G'] = s.groupby('month').X.transform(lambda v: pd.qcut(v.rank(method='first'), 3, labels=False) + 1)
            for gi in (1, 2, 3):
                g = s[s.G == gi]
                rows.append(dict(y=y, x=x, group=f'G{gi}', n=len(g), x_mean=g.X.mean(), afd_mean=g.Y.mean(), afd_median=g.Y.median(),
                                 wafd_mean=g.WY.mean(), lafd_mean=g.LY.mean(), n_months=len(use)))
            hl = s[s.G.isin([1, 3])].assign(H=lambda t: (t.G == 3).astype(float))
            rec = dict(y=y, x=x, group='H-L', n=len(hl), x_mean=s[s.G == 3].X.mean() - s[s.G == 1].X.mean(),
                       afd_median=s[s.G == 3].Y.median() - s[s.G == 1].Y.median(), n_months=len(use))
            for col, key in (('Y', 'afd_mean'), ('WY', 'wafd_mean'), ('LY', 'lafd_mean')):
                res, _ = fit(hl, col, ['H'], [], [], 'stock_code', standardize=False)
                rec[key] = res[0]['coef']
                rec[f'{key}_t'] = res[0]['t']
                rec[f'{key}_p'] = res[0]['p']
            rows.append(rec)
    return pd.DataFrame(rows), skipped


# ---------------------------------------------------------------- C：回归

SPECS = {1: (['month'], False, False), 2: (['month'], True, False), 3: (['month', 'sw'], True, False),
         4: (['stock_code', 'month'], True, False), 5: (['month', 'sw'], True, True)}
SPEC_FE = {1: '月份', 2: '月份', 3: '月份 + 行业', 4: '公司 + 月份', 5: '月份 + 行业'}


def regressions(P, xs, ys, ycols, ctrl, ent, forms=('ln', 'w')):
    """被解释变量 ln(1+AFD)（ln）和缩尾 AFD（w）；解释变量每次一个（在估计样本内标准化）；设定 ①–⑤（SPECS：② 起加控制变量
    ctrl + ln(AFD 所用的券商数)，⑤ = ③ + ent）。返回每个 y × form × x × spec 一行（只列解释变量的系数）。"""
    rows = []
    for y in ys:
        for x in xs:
            s = prep(P, x, y, ycols, keep=list(ctrl) + [ent])
            for form in forms:
                for no, (fe, with_ctrl, with_ent) in SPECS.items():
                    c = (list(ctrl) + ['LN_NY']) if with_ctrl else []
                    if with_ent:
                        c = c + [ent]
                    res, _ = fit(s, FORM_COL[form], ['X'], c, fe, 'stock_code', standardize=True)
                    r = res[0] if res else {}
                    rows.append(dict(y=y, form=form, x=x, spec_no=no, fe='+'.join(fe), controls='+'.join(c), coef=r.get('coef'),
                                     se=r.get('se'), t=r.get('t'), p=r.get('p'), n=r.get('n'), n_clusters=r.get('n_clusters'),
                                     n_singletons=r.get('n_singletons'), r2=r.get('r2'), y_mean=r.get('y_mean'), y_sd=r.get('y_sd')))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- D：稳健性汇总

def robust_row(P, x, y, ycols, ctrl, ent, label, kind):
    """一行稳健性：与 x 的混合 Spearman（t）、月份去均值后的 Spearman（秩去均值的相关，t）、设定 ③ 的系数（ln(1+AFD)，t）、N。"""
    s = prep(P, x, y, ycols, keep=list(ctrl) + [ent])
    r0, t0, p0, n0, f0 = corr_t(s, 'RX', 'RY')
    r1, t1, p1, n1, _ = corr_t(s, 'RX', 'RY', ('month',))
    fe, _, _ = SPECS[3]
    res, _ = fit(s, 'LY', ['X'], list(ctrl) + ['LN_NY'], fe, 'stock_code', standardize=True)
    r = res[0] if res else {}
    return dict(kind=kind, label=label, x=x, y=y, n=len(s), n_firms=f0, n_months=s.month.nunique(), spearman=r0, spearman_t=t0,
                spearman_p=p0, spearman_month=r1, spearman_month_t=t1, spearman_month_p=p1, coef3=r.get('coef'), t3=r.get('t'),
                p3=r.get('p'), n3=r.get('n'))


def cell(coef, t, p, nd=3):
    """'系数 (t)星号'，负号用 −（写文档的汇总表用）。"""
    if coef is None or not np.isfinite(coef):
        return '—'
    return f'{coef:.{nd}f} ({t:.2f}){stars(p)}'.replace('-', '−')
