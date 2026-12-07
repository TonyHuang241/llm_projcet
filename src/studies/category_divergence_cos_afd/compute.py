"""category_divergence_cos_afd 的计算：读上游（cos_abvol 的面板、月度研究的 afd.parquet），用 afd.py 的函数算月 t+1 的预测离散度
（主口径 MAIN 和稳健性口径 V2、V3、V7，口径见本目录 __init__.py），并与月度研究 t+1 月的值做衔接核对。"""
import numpy as np
import pandas as pd

from src.studies.category_divergence_monthly import afd as A

UP_PANEL = 'category_divergence_cos_abvol'
UP_AFD = 'category_divergence_monthly'
# 本研究的口径 -> 列名后缀；设定（窗口、券商数、门槛、目标年度）全部取 afd.py 的 VARIANTS，用在月 t+1 上
NEXT_VARIANTS = {'MAIN': '', 'V2': '_V2', 'V3': '_V3', 'V7': '_V7'}
STATS = ('AFD', 'N', 'MEAN', 'SDF', 'CUT')


def next_month(m):
    return str(pd.Period(m, 'M') + 1)


def load_upstream(sample, version):
    """返回 (cos_abvol 输出目录, cos_abvol 面板, 月度研究的 afd.parquet)。"""
    from src.config import study_dir
    up = study_dir(UP_PANEL, sample, version)
    f = up / 'panel.parquet'
    if not f.exists() or not (up / 'fe_r2.csv').exists():
        raise SystemExit(f'缺少上游研究的输出 {f} 或 fe_r2.csv。请先运行 python run.py study {UP_PANEL} --sample {sample} --version {version}')
    P = pd.read_parquet(f)
    if P.duplicated(['stock_code', 'month']).any():
        raise SystemExit(f'上游 {f} 同一公司月有多行')
    fa = study_dir(UP_AFD, sample, version) / 'afd.parquet'
    if not fa.exists():
        raise SystemExit(f'缺少上游研究的输出 {fa}。请先运行 python run.py study {UP_AFD} --sample {sample} --version {version}')
    return up, P, pd.read_parquet(fa)


def afd_next(codes, months):
    """codes（6 位代码）× months（月末 t）的每一格：月 t+1 的预测离散度，口径为 afd.py 的 MAIN、V2、V3、V7（目标年度 = t+1 所在日历年）。
    返回 (表：code、month（= t）、month_t1、Y_NEXT（目标年度）、各口径的 AFD/N/MEAN/SDF/CUT 列, 读入的预测文件清单)。"""
    nxt = [next_month(m) for m in months]
    windows = [A.VARIANTS[v][1]['window'] for v in NEXT_VARIANTS]
    est, files = A.load_est(A.months_needed(nxt, max(w for w in windows if w != 'flow')))
    lg = A.to_long(A.valid_rows(est, codes), 'EPS')
    base = pd.DataFrame([(c, m) for c in sorted(codes) for m in months], columns=['code', 'month'])
    out = base.copy()
    out['month_t1'] = out.month.map(next_month)
    out['Y_NEXT'] = out.month_t1.str[:4].astype(int)
    for name, suf in NEXT_VARIANTS.items():
        s = A.VARIANTS[name][1]
        assert s['metric'] == 'EPS' and s['target'] == 'Y' and s['source'] == 'all' and s['cut'] == 'eps'
        parts = []
        for m, mn in zip(months, nxt):
            last = A.latest_by_broker(lg, mn, s['window'], int(mn[:4]))
            parts.append(A.summarize(last, 'SEC_CD').reset_index().rename(columns={'SEC_CD': 'code'}).assign(month=m))
        t = base.merge(pd.concat(parts, ignore_index=True), on=['code', 'month'], how='left', validate='1:1')
        f = A.finish(t, s['minb'], s['cut'])
        for c in STATS:
            out[f'{c}_NEXT{suf}'] = f[c].to_numpy()
        out[f'LN_AFD_NEXT{suf}'] = np.log1p(out[f'AFD_NEXT{suf}'])
    return out, files


def link_monthly(a_next, afd_up):
    """衔接核对：t+1 仍属 2024 年时，本研究的月 t+1 值应与月度研究 afd.parquet 里该公司 t+1 月的值逐格相同（== 比较，含缺失位置）。
    MAIN 比 AFD、N、MEAN、SDF、CUT，V2 / V3 / V7 比各自的列。返回每个 口径 × 统计量 一条的列表。"""
    up = afd_up.rename(columns={'month': 'month_t1'})
    j = a_next.merge(up, on=['code', 'month_t1'], how='inner', validate='1:1')
    rows = []
    for name, suf in NEXT_VARIANTS.items():
        for c in STATS:
            a, b = j[f'{c}_NEXT{suf}'].to_numpy(float), j[f'{c}_{name}'].to_numpy(float)
            same = (a == b) | (np.isnan(a) & np.isnan(b))
            rows.append(dict(variant=name, stat=c, n_cells=len(j), n_defined=int((~np.isnan(b)).sum()),
                             n_not_identical=int((~same).sum())))
    return rows, len(j), int(j.code.nunique()), sorted(j.month_t1.unique())
