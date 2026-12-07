"""category_divergence_cos_outcomes 的被解释变量（口径见本目录 __init__.py）：
  一  收益类：β（CAPM、FF3）、超额回报 AR_CAPM / AR_FF3、未做风险调整的超额收益 RAWEX、波动率 VOL、FF3 特质波动率 IVOL；
  二  预测调整背离度 RD（预测表的读法、有效行、排序、目标年度调用 category_divergence_monthly/afd.py 的 load_est、valid_rows、to_long、
      latest_by_broker、months_needed）。
每个变量算两份：下月版本（后缀 _NEXT，目标月 = t+1）和同期版本（后缀 _CUR，目标月 = t）；同期版本把定义整体前移一个月。"""
import numpy as np
import pandas as pd

from src.studies.category_divergence_monthly import afd as A
from src.studies.category_divergence_cos_outcomes.factors import RF_DAY

MIN_EST_DAYS = 120  # β 估计窗口（目标月之前 12 个自然月）至少 120 个有效日
MIN_DAYS = 10  # 目标月至少 10 个有效日
EST_MONTHS = 12
TAGS = {'NEXT': 1, 'CUR': 0}  # 目标月 = t + 偏移


def add_months(m, k):
    return str(pd.Period(m, 'M') + k)


def ym(dates):
    s = pd.Series(dates).astype(str)
    return (s.str[:4] + '-' + s.str[4:6]).to_numpy()


def ols(y, X):
    """带截距的 OLS：返回 (系数（不含截距）, 残差平方和)。"""
    Z = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(Z, y, rcond=None)
    e = y - Z @ b
    return b[1:], float(e @ e)


# ---------------------------------------------------------------- 一 收益类
def return_vars(keys, rets, F):
    """keys：code、month（月末 t）。rets：个股日收益（code、date、ret）。F：日度因子（date、MKT、SMB、HML）。
    有效日 = 个股 traded 且有日收益的交易日（rets 里的行）。对每个目标月 m（下月版本 m = t+1，同期版本 m = t）：
      NEST：m−12 至 m−1 这 12 个自然月的有效日数；≥ 120 时用这些日子估计
        BETA_CAPM：个股日超额收益（ret − RF_DAY）对 MKT 带截距 OLS 的斜率；B_MKT / B_SMB / B_HML：对 MKT、SMB、HML 带截距 OLS 的三个系数；
      NDAY：m 月的有效日数；≥ 10 时
        RAWEX = 100 × Σ 日超额收益；VOL = 100 × 日收益样本标准差（ddof = 1）；IVOL = 100 × sqrt(SSR ÷ (n − 4))，SSR 为 m 月内日超额收益
        对 MKT、SMB、HML 带截距 OLS 的残差平方和；β 也有定义时 AR_CAPM = 100 × Σ(日超额收益 − BETA_CAPM × MKT)，
        AR_FF3 = 100 × Σ(日超额收益 − B_MKT × MKT − B_SMB × SMB − B_HML × HML)（都不减截距）。
    返回与 keys 同行序的表，列名加 _NEXT / _CUR。"""
    f = F.set_index('date')[['MKT', 'SMB', 'HML']]
    r = rets[rets.code.isin(set(keys.code))].copy()
    r['ym'] = ym(r.date)
    by = {c: (g.ym.to_numpy(), g.ret.to_numpy(float), f.reindex(g.date).to_numpy(float)) for c, g in r.groupby('code', sort=False)}
    rows = []
    for code, t in zip(keys.code, keys.month):
        mon, ret, fac = by.get(code, (np.array([], dtype=object), np.array([]), np.empty((0, 3))))
        rec = {}
        for tag, k in TAGS.items():
            m = add_months(t, k)
            lo, hi = add_months(m, -EST_MONTHS), add_months(m, -1)
            est = (mon >= lo) & (mon <= hi)
            cur = mon == m
            rec[f'NEST_{tag}'] = int(est.sum())
            rec[f'NDAY_{tag}'] = int(cur.sum())
            if np.isnan(fac[est | cur]).any():
                raise SystemExit(f'{code} {t}：所用日子里有因子缺失')
            b1 = b3 = None
            if est.sum() >= MIN_EST_DAYS:
                ex = ret[est] - RF_DAY
                b1 = ols(ex, fac[est, :1])[0]
                b3 = ols(ex, fac[est])[0]
                rec[f'BETA_CAPM_{tag}'] = float(b1[0])
                rec.update({f'B_{n}_{tag}': float(v) for n, v in zip(('MKT', 'SMB', 'HML'), b3)})
            if cur.sum() >= MIN_DAYS:
                rr, fc = ret[cur], fac[cur]
                ex = rr - RF_DAY
                rec[f'RAWEX_{tag}'] = 100 * float(ex.sum())
                rec[f'VOL_{tag}'] = 100 * float(rr.std(ddof=1))
                _, ssr = ols(ex, fc)
                rec[f'IVOL_{tag}'] = 100 * float(np.sqrt(ssr / (len(ex) - 4)))
                if b1 is not None:
                    rec[f'AR_CAPM_{tag}'] = 100 * float((ex - b1[0] * fc[:, 0]).sum())
                    rec[f'AR_FF3_{tag}'] = 100 * float((ex - fc @ b3).sum())
        rows.append(rec)
    out = pd.DataFrame(rows, index=keys.index)
    cols = []
    for tag in TAGS:
        cols += [f'NEST_{tag}', f'NDAY_{tag}', f'BETA_CAPM_{tag}', f'B_MKT_{tag}', f'B_SMB_{tag}', f'B_HML_{tag}', f'RAWEX_{tag}',
                 f'AR_CAPM_{tag}', f'AR_FF3_{tag}', f'VOL_{tag}', f'IVOL_{tag}']
    out = out.reindex(columns=cols)
    for tag in TAGS:
        out[f'LN_VOL_{tag}'] = np.log(out[f'VOL_{tag}'])
        out[f'LN_IVOL_{tag}'] = np.log(out[f'IVOL_{tag}'])
    return out


# ---------------------------------------------------------------- 二 预测调整背离度
RD_VARIANTS = {  # 名称 -> (预测对象, 旧预测回看天数, U + D 门槛, 列名后缀)
    'MAIN': ('EPS', 180, 3, ''),
    'M2': ('EPS', 180, 2, '_M2'),
    'M5': ('EPS', 180, 5, '_M5'),
    'L105': ('EPS', 105, 3, '_L105'),
    'NP': ('NP', 180, 3, '_NP'),
}


def rd_counts(lg, codes, m1, m0, lookback):
    """目标月 m1、旧预测基准月 m0（= m1 − 1）：目标年度 = m1 所在日历年；每家券商（ORG_CL）新预测 = 它在 m1 月内发布的最后一条，
    旧预测 = 它在 (m0 月末 − lookback 天, m0 月末] 内发布的最后一条（同一目标年度），排序沿用 afd.py（RPT_DT、CREAT_TM、SEQ）。
    返回 code 一行：NNEW（有新预测的券商数）、NOLD（有旧预测的券商数）、NPAIR（两者都有）、U（新 > 旧）、D（新 < 旧）、SAME（相等）。"""
    yr = int(m1[:4])
    new = A.latest_by_broker(lg, m1, 'flow', yr)[['SEC_CD', 'ORG_CL', 'F']]
    old = A.latest_by_broker(lg, m0, lookback, yr)[['SEC_CD', 'ORG_CL', 'F']]
    j = new.merge(old, on=['SEC_CD', 'ORG_CL'], how='inner', suffixes=('_new', '_old'), validate='1:1')
    j = j.assign(U=j.F_new > j.F_old, D=j.F_new < j.F_old, SAME=j.F_new == j.F_old)
    g = j.groupby('SEC_CD')
    out = pd.DataFrame({'NNEW': new.groupby('SEC_CD').size(), 'NOLD': old.groupby('SEC_CD').size(), 'NPAIR': g.size(),
                        'U': g.U.sum(), 'D': g.D.sum(), 'SAME': g.SAME.sum()})
    out = out.reindex(pd.Index(sorted(codes), name='SEC_CD')).fillna(0).astype('int64')
    return out.reset_index().rename(columns={'SEC_CD': 'code'})


RD_COUNTS = ('NNEW', 'NOLD', 'NPAIR', 'U', 'D', 'SAME')


def rd_value(U, D, minn):
    n = U + D
    with np.errstate(divide='ignore', invalid='ignore'):
        p = U / n
        rd = 1 - np.abs(2 * p - 1)
    return np.where(n >= minn, rd, np.nan)


def revision_vars(codes, months):
    """codes × months（月末 t）每格：下月版本（m1 = t+1，m0 = t）和同期版本（m1 = t，m0 = t−1）的 U、D、SAME 等和背离度
    RD = 1 − |2p − 1|，p = U ÷ (U + D)，U + D ≥ 门槛时有定义。主口径 MAIN：EPS、回看 180 天、门槛 3；下月版本另算 RD_VARIANTS 的替代口径。
    返回 (表：code、month、各列, 读入的预测文件清单)。"""
    m1s = {tag: [add_months(t, k) for t in months] for tag, k in TAGS.items()}
    all_m = sorted(set(sum(m1s.values(), [])) | {add_months(m, -1) for m in sum(m1s.values(), [])})
    est, files = A.load_est(A.months_needed(all_m, max(v[1] for v in RD_VARIANTS.values())))
    v = A.valid_rows(est, codes)
    lgs = {mt: A.to_long(v, mt) for mt in ('EPS', 'NP')}
    base = pd.DataFrame([(c, m) for c in sorted(codes) for m in months], columns=['code', 'month'])
    out = base.copy()
    cache = {}
    for tag, k in TAGS.items():
        for name, (metric, lookback, minn, suf) in RD_VARIANTS.items():
            if tag == 'CUR' and name != 'MAIN':
                continue
            key = (tag, metric, lookback)
            if key not in cache:
                parts = []
                for t in months:
                    m1 = add_months(t, k)
                    parts.append(rd_counts(lgs[metric], codes, m1, add_months(m1, -1), lookback).assign(month=t))
                cache[key] = base.merge(pd.concat(parts, ignore_index=True), on=['code', 'month'], how='left', validate='1:1')
            c = cache[key]
            if name in ('MAIN', 'L105', 'NP'):
                for col in RD_COUNTS:
                    out[f'{col}_{tag}{suf}'] = c[col].to_numpy()
            out[f'RD_{tag}{suf}'] = rd_value(c.U.to_numpy(float), c.D.to_numpy(float), minn)
    return out, files
