"""category_peer_momentum_fm 的计算（口径见本目录 __init__.py）。

PMOM 读 category_peer_momentum_factors 的 portfolio_daily.csv，分组名单读 category_peer_momentum 的 members.parquet（都不重算、不改动）；
行情、交易日历、个股日收益和组合日收益用 category_divergence_monthly_returns.compute（load_market、last_trading_days、daily_portfolios）；
因子文件用 category_peer_momentum_factors.pipeline.load_factor_files；样本公司用 category_earnsem_monthly_h12.pipeline.load_reports；
Newey-West t 用 framework_divergence.compute.nw_t（自动滞后 nw_lag）；t 分布 p 值、星号用 src.ols。都只调用、不修改。"""
import json
import time

import numpy as np
import pandas as pd

from src.ols import stars, t_pvalue
from src.studies.category_divergence_monthly_returns import compute as MR
from src.studies.category_peer_momentum import pipeline as P
from src.studies.category_peer_momentum_factors import pipeline as PF
from src.studies.framework_divergence import compute as fd

STUDY = 'category_peer_momentum_fm'
CSV_KW = P.CSV_KW
SCOPES = PF.SCOPES
SCOPE_NAME = PF.SCOPE_NAME
MODELS = PF.MODELS
K, W = P.KS[0], 'EW'  # PMOM 只用 K = 5、等权
HOLD_MONTHS = PF.HOLD_MONTHS  # 2025-01 … 2025-12
N_DAYS = 243  # 2025 年持有窗口的交易日数（运行时核对）
PCT_MONTH = N_DAYS / 12 * 100  # 日度 λ 均值 -> %／月
MIN_OBS = 200  # 检验资产：243 天中至少 200 个日收益
PM = 'PMOM'
MKT_X = PF.MKT_X
ALL_X = PF.ALL_X
G0 = 'gamma0'
TERMS = ALL_X + [PM, G0]  # 表中的行序


# ---------------------------------------------------------------- 批量 OLS
def ts_ols(Y, X):
    """第一步：Y 为 T × N（缺失为 NaN），X 为 T × p（第一列为常数）。每只股票只用自己有收益的日子做 OLS，用正规方程批量求解：
    X_i'X_i = Σ_d m_id x_d x_d'，X_i'y_i = Σ_d m_id x_d y_id（m_id = 当天有收益）。
    返回 (B：N × p，n：N，r2：N，se：N × p 的普通 OLS 标准误，σ² = e'e/(n − p))。"""
    M = np.isfinite(Y)
    Y0 = np.where(M, Y, 0.0)
    T, p = X.shape
    n = M.sum(0)
    XtX = (M.T.astype(float) @ (X[:, :, None] * X[:, None, :]).reshape(T, p * p)).reshape(-1, p, p)
    B = np.linalg.solve(XtX, (Y0.T @ X)[:, :, None])[:, :, 0]
    E = np.where(M, Y0 - X @ B.T, 0.0)
    ssr = (E ** 2).sum(0)
    sst = (np.where(M, Y0 - Y0.sum(0) / n, 0.0) ** 2).sum(0)
    se = np.sqrt(np.diagonal(np.linalg.inv(XtX), axis1=1, axis2=2) * (ssr / (n - p))[:, None])
    return B, n, 1 - ssr / sst, se


def cs_ols(Y, Z):
    """第二步：Y 为 T × N（缺失为 NaN），Z 为 N × q（第一列为常数）。每一行（一个截面）做 OLS，只用当天有收益的股票。
    返回 (G：T × q，r2：T，n：T)。"""
    M = np.isfinite(Y)
    Y0 = np.where(M, Y, 0.0)
    N, q = Z.shape
    n = M.sum(1)
    if (n < q + 10).any():
        raise SystemExit(f'有截面股票数太少：最少 {n.min()}，解释变量 {q} 个')
    ZtZ = (M.astype(float) @ (Z[:, :, None] * Z[:, None, :]).reshape(N, q * q)).reshape(-1, q, q)
    G = np.linalg.solve(ZtZ, (Y0 @ Z)[:, :, None])[:, :, 0]
    E = np.where(M, Y0 - G @ Z.T, 0.0)
    sst = (np.where(M, Y0 - (Y0.sum(1) / n)[:, None], 0.0) ** 2).sum(1)
    return G, 1 - (E ** 2).sum(1) / sst, n


def shanken_t(G, F):
    """Shanken（1992）修正：σ²(λ̂_k) = [(1 + c)·s²_k + Σ_f,kk] / T，σ²(γ̂0) = (1 + c)·s²_0 / T，c = λ̂'Σ_f⁻¹λ̂。
    G：T × (1 + k) 的逐日 γ0、λ；F：T × k 的因子日收益（同一批交易日）；s² 为逐日估计值的样本方差，Σ_f 为因子样本协方差（都用 ddof = 1）。"""
    T = len(G)
    lam = G[:, 1:].mean(0)
    Sf = np.atleast_2d(np.cov(F, rowvar=False, ddof=1))
    c = float(lam @ np.linalg.solve(Sf, lam))
    v = ((1 + c) * G.var(0, ddof=1) + np.concatenate([[0.0], np.diag(Sf)])) / T
    return G.mean(0) / np.sqrt(v), c


def summarize(G, names, sh):
    """每一列：均值（%／月）、普通 FM t（均值 ÷ (标准差 ÷ √T)）、NW t（nw_t，自动滞后）、Shanken t。"""
    rows = []
    T = len(G)
    for j, nm in enumerate(names):
        x = G[:, j]
        _, m, t_nw, _, lag = fd.nw_t(x)
        rows.append(dict(term=nm, lambda_pct_month=m * PCT_MONTH, fm_t=m / (x.std(ddof=1) / np.sqrt(T)), nw_t=t_nw, nw_lag=int(lag),
                         shanken_t=sh[j], T=T))
    return rows


# ---------------------------------------------------------------- 数据
def load_pmom(fpd):
    """portfolio_daily.csv 中 K = 5、等权的 G1、G5、H-L -> (这部分原表, PMOM 宽表：日期 × 类别，H-L 与 G5 − G1 的最大绝对差)。"""
    d = pd.read_csv(fpd, encoding='utf-8-sig', dtype={'date': str, 'month': str, 'hold_month': str})
    d = d[(d.K == K) & (d.weighting == W)]
    w = d.set_index(['scope', 'date', 'group']).ret.unstack('group')
    if w[['G1', 'G5', MR.HL]].isna().any().any():
        raise SystemExit('portfolio_daily.csv 的 G1、G5、H-L 有缺失')
    diff = float((w[MR.HL] - (w['G5'] - w['G1'])).abs().max())
    if diff > 1e-12:
        raise SystemExit(f'H-L 不等于 G5 − G1：最大差 {diff}')
    return d, w[MR.HL].unstack('scope').sort_index(), diff, len(w)


def recompute_check(mem, rets, cal, ltd, dpd):
    """用 members.parquet（K = 5）和日行情经 MR.daily_portfolios 重算组合日收益，与 portfolio_daily.csv 的 K = 5、等权部分逐行比较。"""
    m = mem[mem.K == K][['scope', 'month', 'code', 'group']].rename(columns={'scope': 'variable'})
    daily, _ = MR.daily_portfolios(m, rets, cal, ltd)
    r = daily.rename(columns={'variable': 'scope'})
    r = r[r.weighting == W]
    c = dpd.merge(r, on=['scope', 'month', 'date', 'weighting', 'group'], how='outer', suffixes=('', '_re'), indicator=True)
    return [dict(check='pmom_recompute', group='H-L' if hl else 'G1–G5', n_rows=len(x), n_unmatched=int((x._merge != 'both').sum()),
                 max_abs_diff=float((x.ret - x.ret_re).abs().max()), n_stocks_equal=bool((x.n_stocks == x.n_stocks_re).all()))
            for hl, x in c.groupby(c.group == MR.HL)]


# ---------------------------------------------------------------- 主计算
def run_all(Y, codes, win, Fm, pmom):
    """5 个类别 × 9 个模型：第一步全样本 β，第二步日度截面。返回 (betas, lambda 逐日, fm 行, 核对行)。"""
    betas, lams, fm, chk = [], [], [], []
    pass1_diff = pass2_diff = 0.0
    M = np.isfinite(Y)
    for sc in SCOPES:
        for m in MODELS:
            names = [G0] + PF.xcols(m) + [PM]
            F = np.column_stack([Fm[m], pmom[sc]])
            X = np.column_stack([np.ones(len(F)), F])
            B, n, r2, se = ts_ols(Y, X)
            Z = np.column_stack([np.ones(len(B)), B[:, 1:]])
            G, r2c, nc = cs_ols(Y, Z)
            sh, c = shanken_t(G, F)
            # numpy.linalg.lstsq 逐只股票、逐个截面重算
            for j in range(Y.shape[1]):
                pass1_diff = max(pass1_diff, float(np.abs(np.linalg.lstsq(X[M[:, j]], Y[M[:, j], j], rcond=None)[0] - B[j]).max()))
            for t in range(len(Y)):
                pass2_diff = max(pass2_diff, float(np.abs(np.linalg.lstsq(Z[M[t]], Y[t, M[t]], rcond=None)[0] - G[t]).max()))
            b = dict(scope=sc, model=m)
            bf = pd.DataFrame(B, columns=['alpha'] + [f'beta_{x}' for x in names[1:]])
            bf.insert(0, 'code', codes)
            bf.insert(1, 'n_obs', n)
            bf['se_beta_PMOM'] = se[:, -1]
            bf['r2_ts'] = r2
            betas.append(bf.assign(**b))
            lf = pd.DataFrame(G, columns=names).assign(date=win, r2=r2c, n_stocks=nc, **b)
            lams.append(lf)
            fm += [dict(b, **r, avg_r2=r2c.mean(), N=len(codes)) for r in summarize(G, names, sh)]
            bp = B[:, -1]
            rest = np.column_stack([np.ones(len(B)), B[:, 1:-1]])
            res = bp - rest @ np.linalg.lstsq(rest, bp, rcond=None)[0]
            q = np.percentile(bp, [5, 50, 95])
            chk.append(dict(check='beta_pmom_dispersion', **b, n=len(bp), mean=bp.mean(), sd=bp.std(ddof=1), p5=q[0], p50=q[1], p95=q[2],
                            sd_resid_on_other_betas=res.std(ddof=1), r2_on_other_betas=1 - res.var() / bp.var(),
                            sd_beta_mkt=B[:, 1].std(ddof=1), rms_se=np.sqrt(np.mean(se[:, -1] ** 2)),
                            reliability=1 - np.mean(se[:, -1] ** 2) / bp.var(ddof=1)))
            chk.append(dict(check='cs_n_stocks', **b, mean=nc.mean(), min=int(nc.min()), max=int(nc.max()), shanken_c=c))
    chk += [dict(check='lstsq_pass1', n_regressions=len(SCOPES) * len(MODELS) * Y.shape[1], max_abs_diff=pass1_diff),
            dict(check='lstsq_pass2', n_regressions=len(SCOPES) * len(MODELS) * len(Y), max_abs_diff=pass2_diff)]
    if max(pass1_diff, pass2_diff) > 1e-8:
        raise SystemExit(f'lstsq 重算不一致：第一步 {pass1_diff}，第二步 {pass2_diff}')
    return betas, lams, fm, chk


# ---------------------------------------------------------------- 表
num = PF.num
esc = PF.esc


def label(c, sc):
    if c == MKT_X:
        return '$\\mathrm{MKT}$'
    if c == PM:
        return f'$\\mathrm{{PMOM}}^{{\\mathrm{{{sc}}}}}$'
    if c == G0:
        return '$\\gamma_{0}$（截距）'
    return PF.tex(c)


def cell(r):
    """λ（%／月）加星号：按 NW t 和 t(T − 1) 的双侧 p 值。"""
    return num(r['lambda_pct_month']) + esc(stars(t_pvalue(r['nw_t'], int(r['T']) - 1)))


def table(no, sc, fm, pm_stat, nlag):
    x = fm[fm.scope == sc].set_index(['model', 'term'])
    rows = [f'**表 {no}　{label(PM, sc)} 的 Fama-MacBeth 截面检验：{SCOPE_NAME[sc]}（{sc}）**', '',
            '| | ' + ' | '.join(MODELS) + ' |', '|:--|' + '--:|' * len(MODELS)]
    for c in TERMS:
        have = [(m, c) in x.index for m in MODELS]
        rows.append(f'| {label(c, sc)} | ' + ' | '.join(cell(x.loc[(m, c)]) if h else '' for m, h in zip(MODELS, have)) + ' |')
        rows.append('| | ' + ' | '.join(f'[{num(x.loc[(m, c), "nw_t"])}]' if h else '' for m, h in zip(MODELS, have)) + ' |')
        rows.append('| | ' + ' | '.join(f'({num(x.loc[(m, c), "shanken_t"])})' if h else '' for m, h in zip(MODELS, have)) + ' |')
    rows.append('| 平均截面 $R^{2}$ | ' + ' | '.join(num(x.loc[(m, G0), 'avg_r2']) for m in MODELS) + ' |')
    rows.append('| $T$ | ' + ' | '.join(str(int(x.loc[(m, G0), 'T'])) for m in MODELS) + ' |')
    rows.append('| $N$ | ' + ' | '.join(str(int(x.loc[(m, G0), 'N'])) for m in MODELS) + ' |')
    T, N = int(x.loc[(MODELS[0], G0), 'T']), int(x.loc[(MODELS[0], G0), 'N'])
    r = pm_stat[sc]
    note = (f'注：检验资产为 category_peer_momentum 的样本公司中，2025 年持有窗口 {T} 个交易日里至少有 {MIN_OBS} 个日收益的 $N = {N}$ 只股票。'
            f'两步 Fama-MacBeth 回归。第一步对每只股票用 2025 年全部 {T} 天做时间序列回归 $r_{{i,d}} - \\mathrm{{RF}}_{{d}} = a_{{i}} + '
            f'\\beta_{{i}}\'F_{{d}} + \\beta_{{i,\\mathrm{{PMOM}}}}\\mathrm{{PMOM}}^{{\\mathrm{{{sc}}}}}_{{d}} + e_{{i,d}}$，其中 $r_{{i,d}}$ 为股票 $i$ 在'
            f'交易日 $d$ 的后复权日收益，$\\mathrm{{RF}}_{{d}}$ 为无风险日收益，$F_{{d}}$ 为各列模型的因子（$\\mathrm{{MKT}}$ 即 $\\mathrm{{MKT}}_{{d}} - '
            f'\\mathrm{{RF}}_{{d}}$；同名因子在不同模型的文件中构造不同，各列用各自文件的因子），$\\mathrm{{PMOM}}^{{\\mathrm{{{sc}}}}}_{{d}}$ 为{SCOPE_NAME[sc]}'
            f'类同伴上月收益五分组 G5 − G1 的等权日收益（$K = {K}$）。这一期间之前没有可用的 PMOM，$\\beta$ 是样本内估计。第二步每个交易日做截面'
            f'回归 $r_{{i,d}} - \\mathrm{{RF}}_{{d}} = \\gamma_{{0,d}} + \\lambda_{{d}}\'\\hat\\beta_{{i}} + u_{{i,d}}$，表中为 $\\lambda_{{d}}$、'
            f'$\\gamma_{{0,d}}$ 的时间序列均值，单位为 %／月（日均值 × 243／12 × 100）。方括号内为 Newey–West $t$ 值（Bartlett 核，滞后 '
            f'$\\lfloor 4(T/100)^{{2/9}} \\rfloor = {nlag}$ 阶）；圆括号内为 Shanken（1992）修正的 $t$ 值，$\\hat\\sigma^{{2}}(\\hat\\lambda_{{k}}) = '
            f'[(1 + c)s^{{2}}_{{k}} + \\Sigma_{{f,kk}}]/T$，$\\hat\\sigma^{{2}}(\\hat\\gamma_{{0}}) = (1 + c)s^{{2}}_{{0}}/T$，$c = \\hat\\lambda\'\\Sigma_{{f}}^{{-1}}'
            f'\\hat\\lambda$，其中 $s^{{2}}_{{k}}$ 为逐日估计值的样本方差，$\\Sigma_{{f}}$ 为模型因子与 PMOM 的日度样本协方差阵。\\*、\\*\\*、\\*\\*\\* 表示按 '
            f'NW $t$ 值和 $t(T - 1)$ 分布（$T = {T}$，与正态几乎相同）在 10%、5%、1% 的水平上显著。平均截面 $R^{{2}}$ 为 {T} 个截面 $R^{{2}}$ 的均值；'
            f'空格表示该模型没有这个因子。作为对照，{label(PM, sc)} 本身 {r["T"]} 个交易日的均值为 {num(r["mean_pct_month"])}%／月，'
            f'NW $t$ 值为 {num(r["nw_t"])}（滞后 {r["nw_lag"]} 阶）；若 PMOM 在截面上被一致定价，$\\lambda_{{\\mathrm{{PMOM}}}}$ 应接近这一均值。')
    return '\n'.join(rows + ['', note, ''])


def tables_md(fm, pm_stat, nlag):
    intro = ('# 同伴上月收益因子 PMOM 的 Fama-MacBeth 截面定价检验\n\n'
             '本文件由 `python run.py study category_peer_momentum_fm` 生成。PMOM 为 category_peer_momentum（hs300_full_v3）按同伴上月收益 '
             '$\\mathrm{PeerRet}^{c}_{it}$ 五分组得到的 G5 − G1 多空组合日收益（$K = 5$、等权，取自 category_peer_momentum_factors 的 '
             'portfolio_daily.csv），五个类别各自作为一个因子，与 9 个模型的因子一起做两步 Fama-MacBeth（1973）回归；检验资产为样本公司，'
             '$\\beta$ 用 2025 年全样本估计。表 1 至表 5 依次为收入、成本与毛利、费用、盈利与业绩、公司估值。\n')
    return intro + '\n' + '\n'.join(table(i, sc, fm, pm_stat, nlag) for i, sc in enumerate(SCOPES, 1))


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.config import study_dir
    from src.studies.category_earnsem_monthly_h12 import pipeline as H
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    fpd = study_dir(PF.STUDY, sample, version) / 'portfolio_daily.csv'
    fmem = study_dir(P.STUDY, sample, version) / 'members.parquet'
    for f, s in ((fpd, PF.STUDY), (fmem, P.STUDY)):
        if not f.exists():
            raise SystemExit(f'缺少 {f}。请先运行 python run.py study {s}')
    dpd, pmw, hl_diff, hl_rows = load_pmom(fpd)
    mem = pd.read_parquet(fmem)
    mem = mem[(mem.variable == PF.VAR) & mem.scope.isin(SCOPES)].reset_index(drop=True)
    _, codes_s, _, _ = H.load_reports(sample, version)
    codes_s = sorted(codes_s)
    files = PF.load_factor_files()

    d, cal, rets = MR.load_market(HOLD_MONTHS[-1])
    del d
    ltd = MR.last_trading_days(cal, P.RET_FORMS + [HOLD_MONTHS[-1]])
    win = cal[(cal > ltd[P.FORM_MONTHS[0]]) & (cal <= ltd[HOLD_MONTHS[-1]])]
    if len(win) != N_DAYS or list(pmw.index) != list(win):
        raise SystemExit(f'交易日不对：窗口 {len(win)} 天，PMOM {len(pmw)} 天')
    rcheck = recompute_check(mem, rets, cal, ltd, dpd)
    if any(r['n_unmatched'] or r['max_abs_diff'] > 1e-12 or not r['n_stocks_equal'] for r in rcheck):
        raise SystemExit(f'重算的组合日收益与 portfolio_daily.csv 不同：{rcheck}')

    # 因子和 RF
    Fd = {m: files[m, 'D'][1].reindex(win) for m in MODELS}
    for m in MODELS:
        if Fd[m][PF.xcols(m) + ['RF', 'MKT']].isna().any().any():
            raise SystemExit(f'{m}：持有窗口内有交易日缺因子')
    rf = Fd['CAPM'].RF.to_numpy()
    rf_diff = max(float((Fd[m].RF - Fd['CAPM'].RF).abs().max()) for m in MODELS)
    Fm = {m: Fd[m][PF.xcols(m)].to_numpy() for m in MODELS}
    pmom = {sc: pmw[sc].to_numpy() for sc in SCOPES}

    # 检验资产：样本公司，至少 MIN_OBS 个日收益
    rw = rets[rets.date.isin(set(win)) & rets.code.isin(codes_s)]
    del rets
    nobs = rw.groupby('code').size().reindex(codes_s, fill_value=0)
    keep = nobs[nobs >= MIN_OBS].index
    R = rw.pivot(index='date', columns='code', values='ret').reindex(index=win, columns=keep)
    codes = R.columns.to_numpy()
    Y = R.to_numpy() - rf[:, None]
    print(f'检验资产：样本公司 {len(codes)} 只，{len(win)} 个交易日（{time.perf_counter() - t0:.1f} 秒）')
    filt = [dict(check='filter', step='样本公司（category_peer_momentum 的研究样本）', n=len(codes_s)),
            dict(check='filter', step='其中出现在 members.parquet（PR，五类）', n=len(set(codes_s) & set(mem.code))),
            dict(check='filter', step='持有窗口内至少有 1 个日收益', n=int((nobs > 0).sum())),
            dict(check='filter', step=f'至少 {MIN_OBS} 个日收益（检验资产）', n=len(codes),
                 dropped=', '.join(f'{c}（{int(k)} 个日收益）' for c, k in nobs[nobs < MIN_OBS].items())),
            dict(check='extreme_returns', step='|日超额收益| > 21% 的股票日数', n=int((np.abs(Y) > 0.21).sum()), max_abs=float(np.nanmax(np.abs(Y))))]

    betas, lams, fm, chk = run_all(Y, codes, win, Fm, pmom)
    print(f'回归完成（{time.perf_counter() - t0:.1f} 秒）')

    # PMOM 本身的均值、与模型因子的相关系数
    pm_stat, prow, crow = {}, [], []
    for sc, x in pmom.items():
        T, mu, t, _, lag = fd.nw_t(x)
        pm_stat[sc] = dict(T=T, mean_pct_month=mu * PCT_MONTH, nw_t=t, nw_lag=lag, fm_t=mu / (x.std(ddof=1) / np.sqrt(T)))
        prow.append(dict(check='pmom_mean', scope=sc, **pm_stat[sc]))
        for m in MODELS:
            for c in PF.xcols(m):
                crow.append(dict(check='pmom_corr', scope=sc, model=m, factor=c, corr=float(np.corrcoef(x, Fd[m][c])[0, 1])))

    order = {t: i for i, t in enumerate(TERMS)}
    fmd = pd.DataFrame(fm)[['scope', 'model', 'term', 'lambda_pct_month', 'fm_t', 'nw_t', 'nw_lag', 'shanken_t', 'avg_r2', 'T', 'N']]
    fmd = fmd.sort_values(['scope', 'model', 'term'], kind='stable', key=lambda s: s.map(
        {'scope': {c: i for i, c in enumerate(SCOPES)}, 'model': {m: i for i, m in enumerate(MODELS)}, 'term': order}[s.name])).reset_index(drop=True)
    bt = pd.concat(betas, ignore_index=True)
    bt = bt[['scope', 'model', 'code', 'n_obs', 'alpha'] + [f'beta_{c}' for c in ALL_X + [PM]] + ['se_beta_PMOM', 'r2_ts']]
    ld = pd.concat(lams, ignore_index=True)
    ld = ld[['scope', 'model', 'date'] + [G0] + ALL_X + [PM, 'r2', 'n_stocks']]
    nlag = fd.nw_lag(N_DAYS)
    checks = pd.DataFrame([dict(check='hl_identity', n_rows=hl_rows, max_abs_diff=hl_diff),
                           dict(check='calendar', n_rows=len(win), first=win[0], last=win[-1], max_abs_diff_RF_across_files=rf_diff)]
                          + rcheck + filt + chk + prow + crow)

    for f in out.iterdir():
        if f.is_file():
            f.unlink()
    bt.to_parquet(out / 'betas.parquet', index=False)
    ld.to_parquet(out / 'lambda_daily.parquet', index=False)
    fmd.to_csv(out / 'fm.csv', **CSV_KW)
    checks.to_csv(out / 'checks.csv', **CSV_KW)
    (out / 'tables.md').write_text(tables_md(fmd, pm_stat, nlag), encoding='utf-8')
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1),
               upstream=dict(portfolio_daily=fpd.as_posix(), members=fmem.as_posix(), factor_dir=PF.FACTOR_DIR.as_posix(),
                             factor_files={m: files[m, 'D'][0] for m in MODELS}),
               params=dict(scopes=SCOPES, pmom=f'portfolio_daily.csv 的 H-L（G5 − G1），K = {K}，{W}', universe=f'样本公司，至少 {MIN_OBS} 个日收益',
                           betas='2025 年持有窗口全部交易日的时间序列 OLS（样本内）', cross_sections='日度',
                           factors={m: PF.xcols(m) + [PM] for m in MODELS}, hold_window=f'{win[0]} … {win[-1]}，{len(win)} 个交易日',
                           unit='日度 λ 均值 × 243/12 × 100 = %／月', nw_lag_rule='floor(4·(T/100)^(2/9))', nw_lag=nlag,
                           stars='NW t，t(T − 1) 分布，10%／5%／1%',
                           shanken='σ²(λ_k) = [(1 + c)s²_k + Σ_f,kk]/T，σ²(γ0) = (1 + c)s²_0/T，c = λ\'Σ_f⁻¹λ'),
               checks=dict(hl_identity_max_abs_diff=hl_diff, pmom_recompute=rcheck, n_universe=len(codes), rf_max_abs_diff_across_files=rf_diff,
                           lstsq=[r for r in chk if r['check'].startswith('lstsq')]),
               counts=dict(betas_rows=len(bt), lambda_rows=len(ld), fm_rows=len(fmd), checks_rows=len(checks)))
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    print(f'输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
