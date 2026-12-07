"""category_divergence_monthly 的研报对层面（补充）：同一公司同一组（流量口径：同一自然月；存量口径：同一公司月快照）内、来自不同
券商、图都非空、都有本篇对目标年度 2024 的 EPS 预测的研报对 (i, j)，逻辑图差得更远的两篇，预测数字是否也差得更远
（口径见本目录 __init__.py 开头）。

  JS_ij = 两篇五大类分布的 JS 散度；G_ij = 100 × |F_i − F_j| ÷ ((|F_i| + |F_j|)/2)，分母为 0 的对去掉。
  回归：G 的百分位（全部研报对里求秩 ÷ 对数 × 100）或 ln(1 + G) 对 JS_ij（在估计样本内标准化），加组固定效应（公司月），按公司聚类；另加控制变量
  |两篇发布日相差的天数| 和 ln(m_i) + ln(m_j)。组固定效应用组内去均值（单一固定效应时与虚拟变量回归的系数完全相同）；CR1 的自由度
  修正 k = 解释变量数 + 组数（同 src/ols.py 把全部固定效应虚拟变量计入 k 的做法），p 值用 t(G−1)。只有一个研报对的组先剔除。"""
import numpy as np
import pandas as pd

from src.ols import _cr1, t_pvalue
from src.studies.category_divergence import compute as cd

MCOLS = [f'm_{s}' for s in cd.SUFFIXES]


def make_pairs(r, group_cols):
    """r：每篇研报一行（stock_code、group_cols、report_id、broker、date、m_*、m、F），只含图非空且有 F 的研报。返回研报对表。"""
    rows = []
    for key, g in r.groupby(group_cols, sort=True):
        if len(g) < 2:
            continue
        M = g[MCOLS].to_numpy(float)
        W = M / M.sum(axis=1, keepdims=True)
        i, j = np.triu_indices(len(g), 1)
        br = g.broker.to_numpy()
        keep = br[i] != br[j]
        i, j = i[keep], j[keep]
        if not len(i):
            continue
        F = g.F.to_numpy(float)
        dt = pd.to_datetime(g.date, format='%Y%m%d').to_numpy()
        mi = g.m.to_numpy(float)
        rid = g.report_id.to_numpy()
        den = (np.abs(F[i]) + np.abs(F[j])) / 2
        with np.errstate(divide='ignore', invalid='ignore'):
            G = 100 * np.abs(F[i] - F[j]) / den
        key = key if isinstance(key, tuple) else (key,)
        d = pd.DataFrame({**{c: v for c, v in zip(group_cols, key)}, 'report_i': rid[i], 'report_j': rid[j],
                          'JS': cd.js(W[i], W[j]), 'F_i': F[i], 'F_j': F[j], 'G': G, 'den': den,
                          'DDAYS': np.abs((dt[i] - dt[j]).astype('timedelta64[D]').astype(float)),
                          'LNM': np.log(mi[i]) + np.log(mi[j])})
        rows.append(d)
    p = pd.concat(rows, ignore_index=True)
    n0 = len(p)
    p = p[p.den > 0].reset_index(drop=True)
    p['code'] = p.stock_code.str[:6]
    p['grp'] = p[group_cols[0]].astype(str)
    for c in group_cols[1:]:
        p['grp'] = p.grp + '|' + p[c].astype(str)
    a, b = np.minimum(p.report_i, p.report_j), np.maximum(p.report_i, p.report_j)
    p['pair_key'] = a + '|' + b
    return p, n0 - len(p)


def fe_reg(p, y, x, controls, group='grp', cluster='stock_code'):
    """y 对 x（标准化）和 controls 的组固定效应回归（组内去均值），按公司聚类。返回 dict。"""
    d = p[[group, cluster, y, x] + list(controls)].dropna()
    size = d.groupby(group)[y].transform('size')
    n_single = int((size == 1).sum())
    d = d[size > 1].copy()
    d[x] = (d[x] - d[x].mean()) / d[x].std(ddof=1)
    cols = [y, x] + list(controls)
    z = d[cols] - d.groupby(group)[cols].transform('mean')
    Y, X = z[y].to_numpy(float), z[[x] + list(controls)].to_numpy(float)
    n, kx, ng = len(d), X.shape[1], d[group].nunique()
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ Y)
    e = Y - X @ b
    V, G = _cr1(XtX_inv, X * e[:, None], d[cluster].to_numpy(), n, kx + ng)
    se = np.sqrt(np.diag(V))
    t = b[0] / se[0]
    return dict(y=y, x=x, controls='+'.join(controls), coef=b[0], se=se[0], t=t, p=t_pvalue(t, G - 1), n=n, n_groups=ng,
                n_clusters=G, n_singleton_groups_dropped=n_single)


def analyze(p, label):
    """一种口径的研报对：混合相关（Spearman：JS 与 G；Pearson：JS 与 ln(1+G)，按公司聚类的 t）和组固定效应回归。"""
    from src.studies.category_divergence_monthly.analysis import corr_t
    p = p.assign(RG=100 * p.G.rank() / len(p), LG=np.log1p(p.G), RJS=p.JS.rank())  # RG：G 在全部研报对里的百分位（0–100）
    rows = []
    r, t, pv, n, nf = corr_t(p, 'RJS', 'RG')
    rows.append(dict(sample=label, kind='pooled', y='rank(G)', x='rank(JS)', controls='', coef=r, t=t, p=pv, n=n, n_clusters=nf))
    r, t, pv, n, nf = corr_t(p, 'JS', 'LG')
    rows.append(dict(sample=label, kind='pooled', y='ln(1+G)', x='JS', controls='', coef=r, t=t, p=pv, n=n, n_clusters=nf))
    for y, yl in (('RG', 'rank(G)'), ('LG', 'ln(1+G)')):
        for c in ([], ['DDAYS', 'LNM']):
            res = fe_reg(p, y, 'JS', c)
            res.update(sample=label, kind='fe_group', y=yl, x='JS')
            rows.append(res)
    return pd.DataFrame(rows)


def summary(p, label, n_den0):
    return dict(sample=label, n_pairs=len(p), n_unique_pairs=int(p.pair_key.nunique()), n_groups=int(p.grp.nunique()),
                n_firms=int(p.stock_code.nunique()), n_dropped_den0=int(n_den0), js_mean=float(p.JS.mean()),
                g_median=float(p.G.median()), g_mean=float(p.G.mean()), ddays_mean=float(p.DDAYS.mean()))
