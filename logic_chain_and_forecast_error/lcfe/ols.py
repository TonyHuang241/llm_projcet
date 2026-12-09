"""回归工具（从仓库的 src/ols.py 移植，只留本回归要用的部分，算法和结果与之相同）：手写 OLS + 固定效应（虚拟变量）+ 单向聚类
稳健标准误（CR1），不依赖 statsmodels / scipy。t 分布的 p 值用 mpmath.betainc（正则化不完全贝塔函数）。

  CR1：V = (X'X)⁻¹ (Σ_g X_g'e_g e_g'X_g) (X'X)⁻¹ · G/(G−1) · (N−1)/(N−K)，p 值用 t(G−1)（同 Stata reg ..., vce(cluster)）。
  K 是设计矩阵（含常数项和全部固定效应虚拟变量）的秩：自由度修正计入全部固定效应虚拟变量，嵌套在聚类内的（公司固定效应）也计入。
  固定效应里只有一个观测的组（singleton）先反复剔除到没有为止，再估计。
  调整 R² = 1 − (1 − R²)(N − 1)/(N − K)。
"""
import mpmath
import numpy as np
import pandas as pd


def t_pvalue(t, df):
    """t(df) 分布的双侧 p 值：P(|T| > |t|) = I_{df/(df+t²)}(df/2, 1/2)。"""
    if t is None or not np.isfinite(t) or df is None or df < 1:
        return np.nan
    return float(mpmath.betainc(df / 2, 0.5, 0, df / (df + t * t), regularized=True))


def winsor(s, p):
    """按 p、1 − p 分位缩尾（只用非缺失值算分位数，pandas 默认线性插值）；非缺失值不足 3 个时原样返回。"""
    s = pd.to_numeric(s, errors='coerce').astype(float)
    if s.notna().sum() < 3:
        return s
    lo, hi = s.quantile([p, 1 - p])
    return s.clip(lo, hi)


def drop_singletons(d, fe_cols):
    """反复剔除各固定效应里只有一个观测的组，返回 (剩下的数据, 剔除的观测数)。"""
    n0 = len(d)
    while fe_cols and len(d):
        bad = np.zeros(len(d), dtype=bool)
        for c in fe_cols:
            code = pd.factorize(d[c])[0]  # 缺失值为 −1，不算 singleton
            cnt = np.bincount(code[code >= 0], minlength=max(code.max() + 1, 1))
            bad |= (code >= 0) & (cnt[np.maximum(code, 0)] == 1)
        if not bad.any():
            break
        d = d[~bad]
    return d, n0 - len(d)


def fe_dummies(d, fe_cols):
    """各固定效应的虚拟变量（每个固定效应去掉第一组，常数项另加）。"""
    mats = [pd.get_dummies(d[c].astype(str), drop_first=True, dtype=float).to_numpy() for c in fe_cols]
    return np.column_stack(mats) if mats else np.empty((len(d), 0))


def ols(y, X, cluster):
    """OLS 和单向聚类 CR1 标准误。返回 dict：b、se（CR1）、r2、n、k（设计矩阵的秩）、G（聚类数）。"""
    n = len(y)
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    k = int(np.linalg.matrix_rank(X))
    tss = ((y - y.mean()) ** 2).sum()
    xe = X * e[:, None]
    _, idx = np.unique(np.asarray(cluster), return_inverse=True)
    G = int(idx.max()) + 1
    S = np.zeros((G, xe.shape[1]))
    np.add.at(S, idx, xe)
    V = XtX_inv @ (S.T @ S) @ XtX_inv * G / (G - 1) * (n - 1) / (n - k)
    return {'b': b, 'se': np.sqrt(np.clip(np.diag(V), 0, None)), 'r2': 1 - (e @ e) / tss if tss > 0 else np.nan, 'n': n, 'k': k,
            'G': G}


def fit(d, y, xs, controls, fe, cluster):
    """一次回归：去掉 y、xs、controls、fe、cluster 任一缺失的观测，反复剔除固定效应单例，y ~ 常数 + xs + controls + fe 虚拟变量
    （xs 不标准化），标准误按 cluster（列名）聚类。返回 (xs 和 controls 每个一行的结果列表, 估计样本)；常数项和固定效应虚拟变量
    不输出。样本不足（少于 len(xs) + len(controls) + 5 行、n ≤ 设计矩阵的秩或聚类数 < 2）时返回 ([], None)。"""
    cols = list(dict.fromkeys([y] + xs + controls + fe + [cluster]))
    s = d[cols].dropna()
    s, n_single = drop_singletons(s, fe)
    if len(s) < len(xs) + len(controls) + 5:
        return [], None
    X = np.column_stack([np.ones(len(s)), s[xs + controls].to_numpy(float), fe_dummies(s, fe)])
    if len(s) <= X.shape[1] and len(s) <= np.linalg.matrix_rank(X):
        return [], None
    if s[cluster].nunique() < 2:
        return [], None
    r = ols(s[y].to_numpy(float), X, s[cluster].to_numpy())
    adj = 1 - (1 - r['r2']) * (r['n'] - 1) / (r['n'] - r['k'])
    rows = []
    for i, x in enumerate(xs + controls, start=1):
        t = r['b'][i] / r['se'][i] if r['se'][i] > 0 else np.nan
        rows.append({'term': x, 'coef': r['b'][i], 'se': r['se'][i], 't': t, 'p': t_pvalue(t, r['G'] - 1), 'n': r['n'],
                     'n_clusters': r['G'], 'n_singletons': n_single, 'adj_r2': adj, 'r2': r['r2'], 'k': r['k']})
    return rows, s


def stars(p):
    """显著性星号：* p < 0.10，** p < 0.05，*** p < 0.01。"""
    if p is None or not np.isfinite(p):
        return ''
    return '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else ''
