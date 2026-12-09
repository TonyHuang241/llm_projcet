"""category_peer_momentum_factors 的计算（口径见本目录 __init__.py）。

分组名单读 category_peer_momentum 的 members.parquet，月度组合收益读它的 portfolio_monthly.csv（都不重算、不改动）；行情、交易日历、日收益和
组合日收益用 category_divergence_monthly_returns.compute（load_market、stock_month_returns、daily_portfolios、mean_test、ols_nw）；
2010—2025 年全部 A 股日收益（检验 MKT 是否已减 RF）用 src.accuracy.controls 的 load_daily、daily_returns；Newey-West t 用
framework_divergence.compute.nw_t（经 MR.mean_test），t 分布 p 值、星号用 src.ols。都只调用、不修改。"""
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.ols import stars, t_pvalue
from src.studies.category_divergence_monthly_returns import compute as MR
from src.studies.category_peer_momentum import pipeline as P

STUDY = 'category_peer_momentum_factors'
UP = P.STUDY
CSV_KW = P.CSV_KW
FACTOR_DIR = Path(r'C:\Users\win11\projects\academic_research\academic_data\cn_market_factors')
SCOPES = P.CLS  # REV、COST、EXP、EARN、VAL（不用 OWN_*）
SCOPE_NAME = P.CLS_CAT
VAR = 'PR'
KS = P.KS
HOLD_MONTHS = [MR.next_month(m) for m in P.FORM_MONTHS]  # 2025-01 … 2025-12
LAG = MR.NW_LAG_MONTH
GROUPS = MR.GROUPS + [MR.HL]
TABLE_K = KS[0]
DF_MEAN = len(HOLD_MONTHS) - 1  # 12 个月度 α 的均值检验：自由度 11
MAIN, SECOND = 'daily_by_month', 'monthly_ts'
LONG_START = '20100101'  # 检验 MKT 是否已减 RF：全部 A 股日收益从这一天读起（日行情最早到 2010-01-04）

# 模型 -> (文件名识别式, 除 MKT 外的因子列)。文件都是“经典算法”，列为 date、RF、MKT 和这些因子；MKT 是市场组合的原始收益（未减 RF，
# 见 mkt_checks），回归用 MKT_RF = MKT − RF。
MODEL_SPECS = {
    'CAPM': (r'CAPM单因子', []),
    'FF3': (r'Fama-French-?三因子', ['SMB', 'HML']),
    'Carhart': (r'Carhart-?四因子', ['SMB', 'HML', 'UMD']),
    'FF5': (r'Fama-French-?五因子', ['SMB', 'HML', 'RMW', 'CMA']),
    'Novy-Marx': (r'Novy-Marx-?四因子', ['PMU', 'HML', 'UMD']),
    'HXZ': (r'Hou-Xue-Zhang-?四因子', ['R_me', 'R_roe', 'R_inv']),
    'Stambaugh-Yuan': (r'Stambaugh-Yuan-?四因子', ['R_smb', 'R_mgmt', 'R_perf']),
    'DHS': (r'Daniel-Hirshleifer-Sun-?三因子', ['R_fin', 'R_pead']),
    'BetaPlus': (r'BetaPlus-?A-? ?股混合四因子', ['SMB', 'R_over', 'R_under']),
}
MODELS = list(MODEL_SPECS)
FREQS = {'D': '日收益率', 'M': '月收益率'}
MKT_X = 'MKT_RF'
ALL_X = [MKT_X] + list(dict.fromkeys(f for _, fs in MODEL_SPECS.values() for f in fs))


def xcols(model):
    return [MKT_X] + MODEL_SPECS[model][1]


# ---------------------------------------------------------------- 读因子文件
def real_name(f):
    """旧文件名是 GBK 字节被当成 cp437 解出来的，按 cp437 → GBK 还原；本来就是正常中文（还原不了）时原样返回。"""
    try:
        return f.encode('cp437').decode('gbk')
    except (UnicodeEncodeError, UnicodeDecodeError):
        return f


def load_factor_files():
    """{(模型, 'D' 或 'M'): (文件名, DataFrame)}；日度 index = 'YYYYMMDD'（与日行情相同），月度 index = 'YYYY-MM'；加一列 MKT_RF = MKT − RF。"""
    if not FACTOR_DIR.exists():
        raise SystemExit(f'缺少因子数据目录 {FACTOR_DIR}')
    names = {f: real_name(f) for f in sorted(os.listdir(FACTOR_DIR)) if f.lower().endswith('.csv')}
    out = {}
    for m, (pat, fs) in MODEL_SPECS.items():
        for fq, word in FREQS.items():
            hit = [f for f, r in names.items() if re.match(pat, r) and '（经典算法）' in r and word in r]
            if len(hit) != 1:
                raise SystemExit(f'{m} {word}：找到 {len(hit)} 个文件 {[names[f] for f in hit]}')
            d = pd.read_csv(FACTOR_DIR / hit[0], encoding='utf-8-sig')
            if list(d.columns[:3]) != ['date', 'RF', 'MKT'] or set(d.columns[3:]) != set(fs):
                raise SystemExit(f'{names[hit[0]]}：列不对 {list(d.columns)}')
            dt = pd.to_datetime(d.date, format='%Y-%m-%d')
            if fq == 'M':
                if not (dt == dt + pd.offsets.MonthEnd(0)).all():
                    raise SystemExit(f'{names[hit[0]]}：日期不全是月末')
                d.index = dt.dt.strftime('%Y-%m')
            else:
                d.index = dt.dt.strftime('%Y%m%d')
            d = d.drop(columns='date').astype(float)
            if d.index.duplicated().any() or not d.index.is_monotonic_increasing:
                raise SystemExit(f'{names[hit[0]]}：日期重复或没有排序')
            d[MKT_X] = d.MKT - d.RF
            out[m, fq] = (names[hit[0]], d)
    if len(out) != len(names):
        raise SystemExit(f'目录里有 {len(names)} 个 csv，只认出 {len(out)} 个')
    return out


def file_checks(files, cal25):
    rows = []
    for (m, fq), (name, d) in files.items():
        in25 = d.index.str[:4] == '2025'
        d25 = d[in25]
        rec = dict(check='file', model=m, freq=fq, file=name, n_rows=len(d), first=d.index[0], last=d.index[-1], n_2025=int(in25.sum()),
                   n_nan_all=int(d.isna().sum().sum()), n_nan_2025=int(d25.isna().sum().sum()), columns=', '.join(['RF', 'MKT'] + MODEL_SPECS[m][1]))
        if fq == 'D':
            rec.update(n_cal_not_in_file=len(set(cal25) - set(d25.index)), n_file_not_in_cal=len(set(d25.index) - set(cal25)))
        else:
            rec.update(n_cal_not_in_file=len(set(HOLD_MONTHS) - set(d25.index)), n_file_not_in_cal=len(set(d25.index) - set(HOLD_MONTHS)))
        rows.append(rec)
    return rows


# ---------------------------------------------------------------- MKT、RF 的核对
def long_market_daily():
    """2010—2025 年全部沪深 A 股日度市值加权收益（当天有收益的股票按上一个未停牌交易日总市值加权；与 MR.daily_portfolios 的市场部分
    同一定义），只用来检验因子文件的 MKT 是否已减 RF。"""
    from src.accuracy.controls import daily_returns, load_daily
    t = daily_returns(load_daily(LONG_START, '20251231'))
    same = t.code.eq(t.code.shift())
    t['w'] = np.where(same, t.mkcap.shift(), np.nan)
    t = t.dropna(subset=['ret', 'w'])
    g = t.assign(wr=t.ret * t.w).groupby('date').agg(wr=('wr', 'sum'), w=('w', 'sum'), n=('ret', 'size'))
    return (g.wr / g.w).rename('rm'), g.n


def mkt_checks(files, mkd, rm_long):
    """(1) 各文件的 MKT、RF 是否相同；(2) 月度 MKT、RF 是否等于日度的连乘（对照：多空因子 SMB 不是）；(3) 与自算全部 A 股日度市值加权收益比较：
    2025 年持有窗口内的相关系数和均值差，以及 2010—2025 年逐年 rm − MKT 与 rm − (MKT + RF) 的均值。返回 (检查行, MKT 是否为原始收益)。"""
    rows = []
    for fq in FREQS:
        base = files['CAPM', fq][1]
        for m in MODELS[1:]:
            x = base[['RF', 'MKT']].join(files[m, fq][1][['RF', 'MKT']], rsuffix='_o', how='inner')
            rows.append(dict(check='mkt_same_across_files', model=f'CAPM vs {m}', freq=fq, n_rows=len(x),
                             max_abs_diff_MKT=(x.MKT - x.MKT_o).abs().max(), max_abs_diff_RF=(x.RF - x.RF_o).abs().max()))
    for m, c in (('CAPM', 'MKT'), ('CAPM', 'RF'), ('FF3', 'SMB'), ('FF3', 'HML')):
        dd, mm = files[m, 'D'][1], files[m, 'M'][1]
        comp = dd[c].groupby(dd.index.str[:4] + '-' + dd.index.str[4:6]).apply(lambda s: np.prod(1 + s.to_numpy()) - 1)
        i = comp.index.intersection(mm.index)
        rows.append(dict(check='monthly_vs_compounded_daily', model=m, freq='M', factor=c, n_rows=len(i),
                         max_abs_diff=(comp[i] - mm.loc[i, c]).abs().max(), max_abs_diff_2025=(comp[i] - mm.loc[i, c])[i.str[:4] == '2025'].abs().max()))
    f = files['CAPM', 'D'][1]
    x = mkd.set_index('date')[['rm']].join(f[['RF', 'MKT']], how='left')
    if x.MKT.isna().any():
        raise SystemExit('2025 年持有窗口内有交易日不在因子文件里')
    rows.append(dict(check='mkt_vs_own_daily_2025', model='CAPM', freq='D', n_rows=len(x), corr_MKT=x.rm.corr(x.MKT),
                     corr_MKT_plus_RF=x.rm.corr(x.MKT + x.RF), mean_rm_bp=x.rm.mean() * 1e4, mean_MKT_bp=x.MKT.mean() * 1e4,
                     mean_RF_bp=x.RF.mean() * 1e4, mean_diff_rm_minus_MKT_bp=(x.rm - x.MKT).mean() * 1e4,
                     mean_diff_rm_minus_MKT_RF_bp=(x.rm - x.MKT - x.RF).mean() * 1e4, max_abs_diff_rm_minus_MKT_bp=(x.rm - x.MKT).abs().max() * 1e4))
    y = rm_long.to_frame().join(f[['RF', 'MKT']], how='inner').iloc[1:]  # 第一天大多数股票没有上一个交易日
    for yr, z in list(y.groupby(y.index.str[:4])) + [('2010—2025', y)]:
        u, v = z.rm - z.MKT, z.rm - z.MKT - z.RF
        rows.append(dict(check='mkt_raw_or_excess', model='CAPM', freq='D', factor=yr, n_rows=len(z), corr_MKT=z.rm.corr(z.MKT),
                         mean_RF_bp=z.RF.mean() * 1e4, mean_diff_rm_minus_MKT_bp=u.mean() * 1e4, se_diff_bp=u.std(ddof=1) / np.sqrt(len(u)) * 1e4,
                         mean_diff_rm_minus_MKT_RF_bp=v.mean() * 1e4))
    u, v = y.rm - y.MKT, y.rm - y.MKT - y.RF
    raw = abs(u.mean()) < abs(v.mean())
    return rows, bool(raw)


# ---------------------------------------------------------------- 组合日收益
def daily_groups(mem, rets, cal, ltd):
    """每个 K 调一次 MR.daily_portfolios（variable 列放类别，分组键就是类别）。返回组合日收益表和市场日收益表（各 K 相同，取一份）。"""
    out, mk = [], None
    for k in KS:
        m = mem[mem.K == k][['scope', 'month', 'code', 'group']].rename(columns={'scope': 'variable'})
        daily, mkd = MR.daily_portfolios(m, rets, cal, ltd)
        out.append(daily.rename(columns={'variable': 'scope'}).assign(K=k))
        if mk is None:
            mk = mkd
        elif not mk.equals(mkd):
            raise SystemExit('两个 K 的市场日收益不同')
    d = pd.concat(out, ignore_index=True)
    d['hold_month'] = d.month.map(MR.next_month)
    if d.ret.isna().any():
        raise SystemExit(f'组合日收益有缺失：{int(d.ret.isna().sum())} 行')
    return d[['scope', 'K', 'month', 'hold_month', 'date', 'weighting', 'group', 'ret', 'n_stocks']], mk


def daily_vs_monthly(daily, pm):
    """组合日收益在持有月内连乘，与 portfolio_monthly.csv 的月收益比较（G1–G5；H-L 用连乘后的 G5 − G1）。返回 (逐格比较表, 汇总行)。"""
    g = daily[daily.group != MR.HL].groupby(['scope', 'K', 'month', 'weighting', 'group']).ret.apply(lambda r: np.prod(1 + r.to_numpy()) - 1)
    g = g.rename('ret_daily').reset_index()
    hl = g.pivot_table(index=['scope', 'K', 'month', 'weighting'], columns='group', values='ret_daily')
    hl = (hl['G5'] - hl['G1']).rename('ret_daily').reset_index().assign(group=MR.HL)
    c = pm.merge(pd.concat([g, hl], ignore_index=True), on=['scope', 'K', 'month', 'weighting', 'group'], how='left', validate='1:1')
    c['diff'] = c.ret_daily - c.ret
    rows = []
    for (w, isg), x in c.groupby([c.weighting, c.group != MR.HL]):
        rows.append(dict(check='daily_compounded_vs_monthly', weighting=w, group='G1–G5' if isg else 'H-L（连乘后 G5 − G1）', n_rows=len(x),
                         corr=x.ret.corr(x.ret_daily), mean_diff_pct=x['diff'].mean() * 100, mean_abs_diff_pct=x['diff'].abs().mean() * 100,
                         max_abs_diff_pct=x['diff'].abs().max() * 100, n_abs_diff_gt_1e10=int((x['diff'].abs() > 1e-10).sum()),
                         n_abs_diff_gt_1bp=int((x['diff'].abs() > 1e-4).sum())))
    return c, rows


def stock_counts(mem, daily):
    """每个 类别 × K × 组：持有月股票数（名单）的 12 个月均值，组合日收益当天参与计算的股票数的均值。"""
    a = mem.groupby(['scope', 'K', 'month', 'group']).size().rename('n').reset_index()
    a['group'] = 'G' + a.group.astype(str)
    a = a.groupby(['scope', 'K', 'group']).n.mean().rename('n_month_mean')
    b = daily[(daily.weighting == 'EW') & (daily.group != MR.HL)].groupby(['scope', 'K', 'group']).n_stocks.mean().rename('n_daily_mean')
    return pd.concat([a, b], axis=1).reset_index()


# ---------------------------------------------------------------- 回归
def ols_nw_k(y, F, lag):
    """y = a + F b + e 的 OLS（F 为 n × k）。普通标准误：σ² = e'e/(n − k − 1)，V = σ²(X'X)⁻¹；Newey-West 标准误同 MR.ols_nw（Bartlett 核，
    不做小样本修正）。返回 dict：coef（常数项在前）、se、nw_se、r2、n、k。"""
    y = np.asarray(y, float)
    n = len(y)
    F = np.asarray(F, float).reshape(n, -1)
    k = F.shape[1]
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
    return dict(coef=b, se=se, nw_se=nw, r2=1 - (e @ e) / tss if tss > 0 else np.nan, n=n, k=k)


def rf_of(group, rf):
    return 0.0 if group == MR.HL else rf


def by_month(daily, files):
    """主方法：每个 类别 × K × 加权 × 组 × 模型 × 持有月，用该月的交易日做日度回归；月度 α（%）= 日度截距 × 该月交易日数 × 100。"""
    fds = {m: files[m, 'D'][1] for m in MODELS}
    rows = []
    for (sc, K, w, g, hm), s in daily.groupby(['scope', 'K', 'weighting', 'group', 'hold_month'], sort=False):
        s = s.sort_values('date')
        dates = s.date.to_numpy()
        for m in MODELS:
            f = fds[m].reindex(dates)
            cols = xcols(m)
            if f[cols + ['RF']].isna().any().any():
                raise SystemExit(f'{m}：持有月 {hm} 有交易日缺因子')
            y = s.ret.to_numpy() - rf_of(g, f.RF.to_numpy())
            o = ols_nw_k(y, f[cols].to_numpy(), 0)
            rec = dict(scope=sc, K=K, weighting=w, group=g, model=m, hold_month=hm, n_days=o['n'], k=o['k'], alpha_daily=o['coef'][0],
                       alpha_month_pct=o['coef'][0] * o['n'] * 100, alpha_daily_t=o['coef'][0] / o['se'][0], r2=o['r2'])
            rec.update({f'beta_{c}': b for c, b in zip(cols, o['coef'][1:])})
            rows.append(rec)
    am = pd.DataFrame(rows)
    return am[[c for c in am.columns if not c.startswith('beta_')] + [f'beta_{c}' for c in ALL_X if f'beta_{c}' in am.columns]]


def hl_identity(am):
    """H-L 的月度 α 与 α5 − α1 逐月相同（同一批交易日、同一组解释变量，OLS 对被解释变量线性）。"""
    key = ['scope', 'K', 'weighting', 'model', 'hold_month']
    x = am.pivot_table(index=key, columns='group', values='alpha_daily')
    d = (x[MR.HL] - (x['G5'] - x['G1'])).abs().max()
    if d > 1e-12:
        raise SystemExit(f'H-L 的 α 不等于 α5 − α1：最大差 {d}')
    return float(d)


def aggregate(am):
    """12 个月度 α 的均值、标准差、普通 t（自由度 11）、Newey-West（滞后 1 阶）t（MR.mean_test）、按 NW t 和自由度 11 的 p；平均 R²、平均 β。"""
    rows = []
    for (sc, K, w, g, m), x in am.groupby(['scope', 'K', 'weighting', 'group', 'model'], sort=False):
        x = x.sort_values('hold_month')
        if x.hold_month.tolist() != HOLD_MONTHS:
            raise SystemExit(f'{sc} K={K} {w} {g} {m}：持有月不全')
        mt = MR.mean_test(x.alpha_month_pct)
        rec = dict(method=MAIN, scope=sc, scope_name=SCOPE_NAME[sc], K=K, weighting=w, group=g, model=m, n=mt['n'], k=int(x.k.iloc[0]),
                   df=mt['n'] - 1, alpha_pct=mt['mean'], alpha_sd_pct=mt['sd'], alpha_t=mt['t'], alpha_p=mt['p'], alpha_nw1_t=mt['nw1_t'],
                   alpha_p_nw=t_pvalue(mt['nw1_t'], mt['n'] - 1), n_pos=int((x.alpha_month_pct > 0).sum()), r2=x.r2.mean(),
                   mean_n_days=x.n_days.mean(), mean_alpha_daily_bp=x.alpha_daily.mean() * 1e4)
        rec.update({f'beta_{c}': x[f'beta_{c}'].mean() for c in xcols(m)})
        rows.append(rec)
    return pd.DataFrame(rows)


def monthly_ts(pm, files):
    """次要方法：12 个持有月的月度组合收益对月度因子文件的时间序列回归（G1–G5 左边减文件的 RF，H-L 不减），NW 滞后 1 阶，自由度 12 − k − 1。"""
    rows = []
    for (sc, K, w, g), s in pm.groupby(['scope', 'K', 'weighting', 'group'], sort=False):
        s = s.sort_values('hold_month')
        hm = s.hold_month.tolist()
        if hm != HOLD_MONTHS:
            raise SystemExit(f'{sc} K={K} {w} {g}：持有月不是 2025-01 … 2025-12')
        for m in MODELS:
            f = files[m, 'M'][1].reindex(hm)
            cols = xcols(m)
            if f[cols + ['RF']].isna().any().any():
                raise SystemExit(f'{m}：2025 年月度因子有缺失')
            y = s.ret.to_numpy() - rf_of(g, f.RF.to_numpy())
            o = ols_nw_k(y, f[cols].to_numpy(), LAG)
            n, k = o['n'], o['k']
            df = n - k - 1
            t_ols, t_nw = o['coef'] / o['se'], o['coef'] / o['nw_se']
            rec = dict(method=SECOND, scope=sc, scope_name=SCOPE_NAME[sc], K=K, weighting=w, group=g, model=m, n=n, k=k, df=df,
                       alpha_pct=o['coef'][0] * 100, alpha_t=t_ols[0], alpha_p=t_pvalue(t_ols[0], df), alpha_nw1_t=t_nw[0],
                       alpha_p_nw=t_pvalue(t_nw[0], df), r2=o['r2'])
            for j, c in enumerate(cols, 1):
                rec.update({f'beta_{c}': o['coef'][j], f'beta_{c}_t': t_ols[j], f'beta_{c}_nw1_t': t_nw[j]})
            rows.append(rec)
    return pd.DataFrame(rows)


def check_single(pm, files):
    """单因子时 ols_nw_k 与 MR.ols_nw 逐项相同（月度 CAPM，全部 120 条序列）；返回最大绝对差。"""
    f = files['CAPM', 'M'][1]
    worst = 0.0
    for (_, _, _, g), s in pm.groupby(['scope', 'K', 'weighting', 'group']):
        s = s.sort_values('hold_month')
        ff = f.reindex(s.hold_month)
        y = s.ret.to_numpy() - rf_of(g, ff.RF.to_numpy())
        a, b = MR.ols_nw(y, ff[MKT_X].to_numpy(), LAG), ols_nw_k(y, ff[MKT_X].to_numpy(), LAG)
        pairs = [(a['a'], b['coef'][0]), (a['b'], b['coef'][1]), (a['se_a'], b['se'][0]), (a['se_b'], b['se'][1]),
                 (a['nw_se_a'], b['nw_se'][0]), (a['nw_se_b'], b['nw_se'][1]), (a['r2'], b['r2'])]
        worst = max(worst, max(abs(u - v) for u, v in pairs))
    if worst > 1e-14:
        raise SystemExit(f'ols_nw_k 与 MR.ols_nw 不一致：最大差 {worst}')
    return worst


# ---------------------------------------------------------------- 表
def num(v, nd=2):
    s = f'{v:.{nd}f}'
    return f'{0:.{nd}f}' if float(s) == 0 else s.replace('-', '−')


def esc(st):
    return st.replace('*', '\\*')


def tex(c):
    """因子列名 -> LaTeX：R_me -> $\\mathrm{R}_{\\mathrm{me}}$，SMB -> $\\mathrm{SMB}$。"""
    a, _, b = c.partition('_')
    return f'$\\mathrm{{{a}}}_{{\\mathrm{{{b}}}}}$' if b else f'$\\mathrm{{{a}}}$'


TABLES = [(1, 'EW'), (2, 'VW')]
W_NAME = {'EW': '等权', 'VW': '市值加权'}
W_DESC = {'EW': '组内当天有收益的股票简单平均', 'VW': '组内当天有收益的股票按上一个未停牌交易日总市值加权'}
ROW_NAME = {'G1': 'G1（低）', 'G2': 'G2', 'G3': 'G3', 'G4': 'G4', 'G5': 'G5（高）', MR.HL: 'G5 − G1'}
PANELS = 'ABCDE'


def table_md(al, cnt, no, w):
    x = al[(al.method == MAIN) & (al.K == TABLE_K) & (al.weighting == w)].set_index(['scope', 'group', 'model'])
    nc = cnt[cnt.K == TABLE_K].set_index(['scope', 'group']).n_month_mean
    lines = [f'**表 {no}　同伴上月收益五分组的多因子 $\\alpha$：逐月日度回归（$K = {TABLE_K}$，{W_NAME[w]}）**', '',
             '| | 月均股票数 | ' + ' | '.join(MODELS) + ' |', '|:--|--:|' + '--:|' * len(MODELS)]
    for p, sc in zip(PANELS, SCOPES):
        lines.append(f'| **Panel {p}：{SCOPE_NAME[sc]}（{sc}）** | |' + ' |' * len(MODELS))
        for g in GROUPS:
            n = num(nc[sc, g], 1) if g != MR.HL else ''
            cells = [num(x.loc[(sc, g, m), 'alpha_pct']) + esc(stars(x.loc[(sc, g, m), 'alpha_p_nw'])) for m in MODELS]
            lines.append(f'| {ROW_NAME[g]} | {n} | ' + ' | '.join(cells) + ' |')
        lines.append('| G5 − G1 的 NW $t$ 值 | | ' + ' | '.join(f'[{num(x.loc[(sc, MR.HL, m), "alpha_nw1_t"])}]' for m in MODELS) + ' |')
    fdesc = '；'.join(f'{m} 为 ' + '、'.join(['$\\mathrm{MKT}_{d} - \\mathrm{RF}_{d}$'] + [tex(c) for c in MODEL_SPECS[m][1]]) for m in MODELS)
    note = (f'注：样本为 2025 年 1 月至 12 月共 12 个持有月，按同伴上月收益 $\\mathrm{{PeerRet}}^{{c}}_{{it}}$ 五分组。月均股票数为各组每个持有月'
            f'股票数的 12 个月均值（等权、市值加权相同；G5 − G1 行不列）。组合日收益为{W_DESC[w]}；持有月 $m$ 为排序月最后一个交易日之后到持有月'
            f'最后一个交易日。各列 $\\alpha$ 逐月估计：在每个持有月内只用该月的 $D_{{m}}$ 个交易日做日度时间序列回归，G1 至 G5 为'
            f' $R_{{p,d}} - \\mathrm{{RF}}_{{d}} = a_{{m}} + \\beta_{{m}}\'F_{{d}} + \\varepsilon_{{d}}$，G5 − G1 为'
            f' $R_{{5,d}} - R_{{1,d}} = a_{{m}} + \\beta_{{m}}\'F_{{d}} + \\varepsilon_{{d}}$（不减 $\\mathrm{{RF}}_{{d}}$）；月度超额收益'
            f' $\\alpha_{{m}} = a_{{m}} \\times D_{{m}}$（%／月），表中为 12 个 $\\alpha_{{m}}$ 的均值，G5 − G1 一行恰好等于 G5 与 G1 两行之差。'
            f'因子 $F_{{d}}$ 和 $\\mathrm{{RF}}_{{d}}$ 都直接取自 cn_market_factors 中各模型（经典算法）的日收益率文件，文件中的 $\\mathrm{{MKT}}_{{d}}$'
            f' 是市场组合的原始收益，回归中用 $\\mathrm{{MKT}}_{{d}} - \\mathrm{{RF}}_{{d}}$：{fdesc}。方括号内为 G5 − G1 的 12 个月度 $\\alpha$'
            f' 的 Newey–West（滞后 1 阶）$t$ 值。\\*、\\*\\*、\\*\\*\\* 分别表示按 12 个月度 $\\alpha$ 的 NW $t$ 值、自由度 11 的 $t$ 分布在 10%、'
            f'5%、1% 的水平上显著（各行相同）。')
    return '\n'.join(lines + ['', note, ''])


def tables_md(al, cnt):
    intro = ('# 同伴上月收益五分组组合的多因子 $\\alpha$（逐月日度回归）\n\n'
             '本文件由 `python run.py study category_peer_momentum_factors` 生成。分组名单和月度组合收益来自 category_peer_momentum（hs300_full_v3）'
             f'的同伴上月收益五分组，$K = {TABLE_K}$。表 1 为主表（等权），表 2 为市值加权。$K = 10$，以及用 12 个持有月的月度组合收益对月度因子'
             '文件做全期时间序列回归的结果（method = monthly_ts）只在 alphas.csv 中；逐月的 $\\alpha$、$\\beta$、$R^{2}$ 在 alpha_monthly.csv 中。'
             '先前用因子组合文件自行构造因子的结果保存在同级目录 hs300_full_v3_compfactors。\n')
    return intro + '\n' + '\n'.join(table_md(al, cnt, no, w) for no, w in TABLES)


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.config import study_dir
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    up = study_dir(UP, sample, version)
    fpm, fmem = up / 'portfolio_monthly.csv', up / 'members.parquet'
    for f in (fpm, fmem):
        if not f.exists():
            raise SystemExit(f'缺少 {f}。请先运行 python run.py study {UP}')
    pm = pd.read_csv(fpm, encoding='utf-8-sig', dtype={'month': str, 'hold_month': str})
    pm = pm[(pm.variable == VAR) & pm.scope.isin(SCOPES)].drop(columns='variable').reset_index(drop=True)
    if len(pm) != len(SCOPES) * len(KS) * len(MR.WEIGHTINGS) * len(GROUPS) * len(HOLD_MONTHS):
        raise SystemExit(f'portfolio_monthly.csv 的 PR 行数不对：{len(pm)}')
    mem = pd.read_parquet(fmem)
    mem = mem[(mem.variable == VAR) & mem.scope.isin(SCOPES)].reset_index(drop=True)
    cn = mem.groupby(['scope', 'K', 'month', 'group']).size().rename('n').reset_index().assign(group=lambda x: 'G' + x.group.astype(str))
    if not pm[pm.weighting == 'EW'].merge(cn, on=['scope', 'K', 'month', 'group']).pipe(lambda x: len(x) == 600 and (x.n == x.n_stocks).all()):
        raise SystemExit('members.parquet 与 portfolio_monthly.csv 的股票数对不上')

    files = load_factor_files()
    rm_long, _ = long_market_daily()
    print(f'因子文件 {len(files)} 个、2010—2025 年市场日收益完成（{time.perf_counter() - t0:.1f} 秒）')

    d, cal, rets = MR.load_market(MR.next_month(P.FORM_MONTHS[-1]))
    _, ltd, _ = MR.stock_month_returns(d, cal, P.RET_FORMS)
    del d
    daily, mkd = daily_groups(mem, rets, cal, ltd)
    del rets
    cal25 = sorted(mkd.date)
    print(f'组合日收益完成：{len(daily)} 行，{len(cal25)} 个交易日（{time.perf_counter() - t0:.1f} 秒）')

    mrows, mkt_raw = mkt_checks(files, mkd, rm_long)
    if not mkt_raw:
        raise SystemExit('因子文件的 MKT 看起来已减 RF，与本研究的设定（MKT 为原始收益，回归用 MKT − RF）不符，停止')
    comp, crow = daily_vs_monthly(daily, pm)
    cnt = stock_counts(mem, daily)
    am = by_month(daily, files)
    hl_d = hl_identity(am)
    agg = aggregate(am)
    a = agg.pivot_table(index=['scope', 'K', 'weighting', 'model'], columns='group', values='alpha_pct')
    hl_agg = float((a[MR.HL] - (a['G5'] - a['G1'])).abs().max())
    if hl_agg > 1e-10:
        raise SystemExit(f'H-L 的平均 α 不等于 G5、G1 平均 α 之差：{hl_agg}')
    single = check_single(pm, files)
    ts = monthly_ts(pm, files)
    al = pd.concat([agg, ts], ignore_index=True)
    lead = [c for c in al.columns if not c.startswith('beta_')]
    al = al[lead + [f'beta_{c}{s}' for c in ALL_X for s in ('', '_t', '_nw1_t') if f'beta_{c}{s}' in al.columns]]
    print(f'回归完成：逐月 {len(am)} 个，汇总 {len(al)} 行（{time.perf_counter() - t0:.1f} 秒）')

    checks = pd.DataFrame(file_checks(files, cal25) + mrows + crow
                          + [dict(check='hl_identity', n_rows=len(am), max_abs_diff=hl_d, max_abs_diff_mean_alpha_pct=hl_agg),
                             dict(check='ols_nw_single', n_rows=120, max_abs_diff=single)]
                          + cnt.assign(check='stock_counts').to_dict('records'))
    fd25 = pd.concat([files[m, 'D'][1].loc[lambda x: x.index.str[:4] == '2025', ['RF', 'MKT', MKT_X] + MODEL_SPECS[m][1]]
                      .rename_axis('date').reset_index().melt(id_vars='date', var_name='factor').assign(model=m) for m in MODELS], ignore_index=True)
    fd25['month'] = fd25.date.str[:4] + '-' + fd25.date.str[4:6]
    fd25['in_hold_window'] = fd25.date.isin(set(cal25))
    fd25 = fd25[['model', 'date', 'month', 'factor', 'value', 'in_hold_window']]

    for f in out.iterdir():
        if f.is_file():
            f.unlink()
    fd25.to_csv(out / 'factors_daily.csv', **CSV_KW)
    daily.to_csv(out / 'portfolio_daily.csv', **CSV_KW)
    am.to_csv(out / 'alpha_monthly.csv', **CSV_KW)
    al.to_csv(out / 'alphas.csv', **CSV_KW)
    checks.to_csv(out / 'checks.csv', **CSV_KW)
    (out / 'tables.md').write_text(tables_md(al, cnt), encoding='utf-8')
    tot = next(r for r in mrows if r['check'] == 'mkt_raw_or_excess' and r['factor'] == '2010—2025')
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1),
               upstream=dict(portfolio_monthly=fpm.as_posix(), members=fmem.as_posix(), factor_dir=FACTOR_DIR.as_posix(),
                             factor_files={f'{m}|{fq}': name for (m, fq), (name, _) in files.items()}),
               params=dict(variable=VAR, scopes=SCOPES, ks=list(KS), hold_months=HOLD_MONTHS, methods={
                   MAIN: '主方法：每个持有月内的日度回归，月度 α = 日度截距 × 交易日数，12 个月取均值，普通 t 与 NW(1) t，自由度 11',
                   SECOND: '次要：12 个月度组合收益对月度因子文件的时间序列回归，NW(1)，自由度 12 − k − 1'},
                   factors={m: xcols(m) for m in MODELS}, mkt='因子文件的 MKT 是原始收益，回归用 MKT_RF = MKT − RF；RF 用文件的 RF',
                   hold_window='排序月最后一个交易日（不含）到持有月最后一个交易日（含）', table_k=TABLE_K),
               checks=dict(mkt_is_raw=mkt_raw, mkt_raw_test_2010_2025=tot,
                           mkt_vs_own_daily_2025=next(r for r in mrows if r['check'] == 'mkt_vs_own_daily_2025'),
                           daily_compounded_vs_monthly=crow, hl_identity_max_abs_diff_daily=hl_d, hl_identity_max_abs_diff_mean_alpha_pct=hl_agg,
                           ols_nw_single_max_abs_diff=single, n_trading_days_2025=len(cal25)),
               counts=dict(alpha_monthly_rows=len(am), alphas_rows=len(al), portfolio_daily_rows=len(daily), checks_rows=len(checks)))
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    print(f'输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
