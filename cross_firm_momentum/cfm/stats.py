"""统计小工具：t 分布 p 值、带 Newey-West 标准误的 OLS（Bartlett 核、不做小样本修正）。"""
import mpmath
import numpy as np


def t_pvalue(t, df):
    """t(df) 分布的双侧 p 值：P(|T| > |t|) = I_{df/(df+t²)}(df/2, 1/2)。"""
    if t is None or not np.isfinite(t) or df is None or df < 1:
        return np.nan
    return float(mpmath.betainc(df / 2, 0.5, 0, df / (df + t * t), regularized=True))


def ols_nw(y, F, lag):
    """y = a + F b + e（F 为 n × k，k 可以为 0，此时 a 就是 y 的均值）。普通标准误 σ² = e'e/(n − k − 1)；
    NW 标准误 V = (X'X)⁻¹ S (X'X)⁻¹，S = Σ_l w_l (Γ_l + Γ_l')，w_l = 1 − l/(lag + 1)。
    返回 coef（常数项在前）、se、nw_se、r2（k = 0 时为空）、n、k。"""
    y = np.asarray(y, float)
    F = np.asarray(F, float)
    n, k = F.shape
    assert len(y) == n and n > k + 1
    X = np.column_stack([np.ones(n), F])
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b
    se = np.sqrt(np.diag(XtX_inv) * (e @ e) / (n - k - 1))
    xe = X * e[:, None]
    S = xe.T @ xe
    for lg in range(1, lag + 1):
        G = xe[lg:].T @ xe[:-lg]
        S += (1 - lg / (lag + 1)) * (G + G.T)
    nw = np.sqrt(np.clip(np.diag(XtX_inv @ S @ XtX_inv), 0, None))
    tss = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (e @ e) / tss if k > 0 and tss > 0 else np.nan
    return dict(coef=b, se=se, nw_se=nw, r2=r2, n=n, k=k)
