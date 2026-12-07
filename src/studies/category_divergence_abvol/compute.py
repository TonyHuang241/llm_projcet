"""category_divergence_abvol 的计算：读上游面板、从日行情重算各窗口的日均成交额和异常成交额、与上游同名列核对（口径见本目录 __init__.py）。

复用 category_divergence_volume.compute 的 Market（日行情、有效日定义）、month_start / month_end、reg（回归），只调用、不修改。"""
import numpy as np
import pandas as pd

from src.studies.category_divergence_volume import compute as V

UPSTREAM = 'category_divergence_volume'
UP_FILE = 'panel_month.parquet'
MIN_NEXT_DAYS = 10  # 分子月份（t+1、t+2）至少这么多个有效日
MIN_P12 = 60  # 12 个月分母至少这么多个有效日
MIN_P6 = 30  # 6 个月分母至少这么多个有效日（按 60 × 6/12）
# 上游面板里沿用的列（指标、控制变量、标识）；成交额相关列本研究重算，上游的同名列只用于核对
KEEP = ['stock_code', 'code', 'company', 'month', 'sw', 'JS_S', 'JS_S_B5', 'QD_S', 'QD_S_B5', 'n_qd', 'units_mean_qd', 'ENT_POOL',
        'n_sel', 'n_sel_nonempty', 'units_mean', 'AGE_MEAN', 'AFD_MAIN', 'LN_AFD', 'mkcap', 'mkcap_date', 'LN_MKCAP', 'LN_NB', 'LN_UNITS',
        'TURN_CUR', 'LN_TURN_CUR', 'RET_SD_CUR', 'RET_CUR', 'ABS_RET_CUR', 'TURN_NEXT', 'LN_TURN_NEXT', 'month_next']
RECHECK = ['n_next', 'MONEY_NEXT', 'n_cur', 'MONEY_CUR', 'n_prev12', 'MONEY_PREV12', 'AB_NEXT']


def load_upstream(sample, version):
    from src.config import study_dir
    up = study_dir(UPSTREAM, sample, version)
    f = up / UP_FILE
    if not f.exists():
        raise SystemExit(f'缺少上游研究的输出 {f}。请先运行 python run.py study {UPSTREAM} --sample {sample} --version {version}')
    P = pd.read_parquet(f)
    miss = [c for c in KEEP + RECHECK if c not in P.columns]
    if miss:
        raise SystemExit(f'上游 {f} 缺少这些列：{miss}')
    if P.duplicated(['stock_code', 'month']).any():
        raise SystemExit(f'上游 {f} 同一公司月有多行')
    return up, P


def shift(m, k):
    return str(pd.Period(m, 'M') + k)


def money_vars(P, mk):
    """每个公司月，从日行情（mk = category_divergence_volume.compute.Market）算各窗口的有效日数 n_* 和有效日日均成交额 MONEY_*：
      NEXT = t+1 月，NEXT2 = t+2 月，CUR = t 月，P12 = t−11 至 t，P12L = t−12 至 t−1，P6 = t−5 至 t，P6L = t−6 至 t−1。"""
    wins = {'NEXT': (1, 1), 'NEXT2': (2, 2), 'CUR': (0, 0), 'P12': (-11, 0), 'P12L': (-12, -1), 'P6': (-5, 0), 'P6L': (-6, -1)}
    rows = []
    for c, m in zip(P.code, P.month):
        s = mk.by.get(c)
        rec = {}
        for tag, (a, b) in wins.items():
            if s is None:
                rec[f'n_{tag}'] = 0
                continue
            dt = s['date']
            k = np.arange(np.searchsorted(dt, V.month_start(shift(m, a)), 'left'), np.searchsorted(dt, V.month_end(shift(m, b)), 'right'))
            kv = k[s['valid'][k]]
            rec[f'n_{tag}'] = len(kv)
            if len(kv):
                rec[f'MONEY_{tag}'] = float(s['money'][kv].mean())
        rows.append(rec)
    out = pd.DataFrame(rows, index=P.index)
    cols = []
    for tag in wins:
        cols += [f'n_{tag}', f'MONEY_{tag}']
    out = out.reindex(columns=cols)
    for tag in wins:
        out[f'n_{tag}'] = out[f'n_{tag}'].fillna(0).astype('int64')
    return out


def ab(num, den, ok):
    return np.where(ok & (num > 0) & (den > 0), np.log(num / den), np.nan)


def add_ab(P):
    """在 money_vars 的结果上算异常成交额（口径见 __init__.py）。"""
    P['AB_NEXT'] = ab(P.MONEY_NEXT, P.MONEY_P12, (P.n_NEXT >= MIN_NEXT_DAYS) & (P.n_P12 >= MIN_P12))
    P['AB_CUR'] = ab(P.MONEY_CUR, P.MONEY_P12L, (P.n_CUR >= 1) & (P.n_P12L >= MIN_P12))
    P['AB6_NEXT'] = ab(P.MONEY_NEXT, P.MONEY_P6, (P.n_NEXT >= MIN_NEXT_DAYS) & (P.n_P6 >= MIN_P6))
    P['AB6_CUR'] = ab(P.MONEY_CUR, P.MONEY_P6L, (P.n_CUR >= 1) & (P.n_P6L >= MIN_P6))
    P['AB_NEXT2'] = ab(P.MONEY_NEXT2, P.MONEY_P12, (P.n_NEXT2 >= MIN_NEXT_DAYS) & (P.n_P12 >= MIN_P12))
    return P


def recheck_upstream(P, U):
    """本研究重算的 n_next、MONEY_NEXT、n_cur、MONEY_CUR、n_prev12、MONEY_PREV12、AB_NEXT 与上游 panel_month 同名列逐格比较
    （上游的 AB_NEXT 在下月有效日 < 10 时已置空）。返回 {列: 不一致格数} 和最大绝对差。"""
    pairs = {'n_next': 'n_NEXT', 'MONEY_NEXT': 'MONEY_NEXT', 'n_cur': 'n_CUR', 'MONEY_CUR': 'MONEY_CUR', 'n_prev12': 'n_P12',
             'MONEY_PREV12': 'MONEY_P12', 'AB_NEXT': 'AB_NEXT'}
    out = {}
    for u, mine in pairs.items():
        a, b = U[u].astype(float).to_numpy(), P[mine].astype(float).to_numpy()
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        close = np.isclose(a, b, rtol=1e-12, atol=0, equal_nan=True)
        out[f'{u}_cells_not_identical'] = int((~same).sum())
        out[f'{u}_cells_not_close_1e-12'] = int((~close).sum())
        d = np.abs(a - b)
        out[f'{u}_max_abs_diff'] = float(np.nanmax(d)) if np.isfinite(d).any() else 0.0
    out['n_rows'] = len(P)
    return out
