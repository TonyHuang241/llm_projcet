"""category_divergence 的盈利预测离散度：从 data/EST_COMP_TN 算公司 × 期 × 目标年度的预测离散度（口径见本目录 __init__.py 开头）。

读法和清洗照 src/accuracy/forecasts.py 的 load_est / to_long：只读规范文件名 <年>/<年>-<月>.parquet，只留 IS_VLD == 1、SEC_CD 在
样本公司里的行，RPT_DT 转成 YYYYMMDD；第 k 年预测的目标年度 = RPT_YR_T + k；去掉预测值缺失的；按 LONG_KEYS（公司、目标年度、
券商 ORG_CL、RPT_DT、CREAT_TM、SEQ）稳定排序，同一券商取排在最后的一条。与 load_est 的不同：多读收入 OP_REVEN_T1..T3；只读
要用到的各期（同期和未来第 1–3 期）覆盖的月份文件（文件按 RPT_DT 的月份分，别的月份的文件里没有这些期内的预测），缺任何一个
月份文件就报错退出（不硬算），并核对每个文件里的 RPT_DT 都落在该月内。
"""
import glob

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.accuracy.forecasts import EST_COLS, LONG_KEYS
from src.config import EST_DIR
from src.studies.framework_divergence import compute as fd

METRICS = {'NP': 'PROFIT_T', 'REV': 'OP_REVEN_T'}  # 净利润（同 forecasts.py）、营业收入
REV_COLS = [f'OP_REVEN_T{k}' for k in (1, 2, 3)]
MIN_DISP_BROKERS = 3
# 窗口 1 / 2 / 3：目标年度 = 度量期所在日历年 + 0 / + 1 / + 2（列名沿用 FY0、FY1，新增 FY2）
TARGETS = {'FY0': 0, 'FY1': 1, 'FY2': 2}
WINDOW = {'FY0': 1, 'FY1': 2, 'FY2': 3}


def lead_period(label, h):
    """第 h 期之后的期标签（h = 0 为本期）：2024Q4 前推 3 期为 2025Q3，2024H2 前推 3 期为 2026H1。"""
    for _ in range(h):
        label = fd.next_period(label)
    return label


def period_months(label):
    """期标签 -> 它覆盖的月份 ['YYYY-MM', ...]。"""
    y, kind, i = int(label[:4]), label[4], int(label[5])
    span = 6 if kind == 'H' else 3
    return [f'{y}-{m:02d}' for m in range(span * (i - 1) + 1, span * i + 1)]


def load_est(codes, months, est_dir=EST_DIR):
    """同 forecasts.load_est 的筛选（IS_VLD == 1、SEC_CD in codes、只读规范文件名），列 = EST_COLS + 收入三列。
    months：要读的月份 ['YYYY-MM', ...]；缺文件就报错退出；每个文件的 RPT_DT 必须都在该月内。返回 (表, 每个文件的行数和日期范围)。"""
    parts, files_info = [], []
    for ym in sorted(months):
        y = ym[:4]
        f = est_dir / y / f'{ym}.parquet'
        if not f.exists():
            raise SystemExit(f'预测文件缺失：{f}（需要的期覆盖到 {ym}，数据覆盖不到时不能硬算）')
        t = pq.read_table(f, columns=EST_COLS + REV_COLS,
                          filters=[('IS_VLD', '=', 1), ('SEC_CD', 'in', list(codes))]).to_pandas()
        mon = t.RPT_DT.dt.strftime('%Y-%m')
        if t.RPT_DT.isna().any() or (mon != ym).any():
            raise SystemExit(f'{f} 里有 RPT_DT 不在 {ym} 的行')
        files_info.append(dict(month=ym, n_rows=len(t), first_date=str(t.RPT_DT.min().date()),
                               last_date=str(t.RPT_DT.max().date())))
        parts.append(t.assign(file_year=int(y)))
    e = pd.concat(parts, ignore_index=True)
    e['RPT_DT'] = e.RPT_DT.dt.strftime('%Y%m%d')
    return e, files_info


def to_long(est, metric):
    """预测长表（同 forecasts.to_long，换成 metric 的三列）：F、k、ty = RPT_YR_T + k，去掉 F 缺失，按 LONG_KEYS 排序。"""
    keep = ['RPT_ID', 'SEC_CD', 'ORG_CL', 'RPT_DT', 'RPT_YR_T', 'CREAT_TM', 'SEQ']
    pre = METRICS[metric]
    lg = pd.concat([est[keep + [f'{pre}{k}']].rename(columns={f'{pre}{k}': 'F'}).assign(k=k) for k in (1, 2, 3)],
                   ignore_index=True)
    lg['ty'] = lg.RPT_YR_T + lg.k
    return lg[lg.F.notna()].sort_values(LONG_KEYS).reset_index(drop=True)


def dispersion(codes, periods_by_freq):
    """periods_by_freq：{freq: [期标签]}（含未来第 1–3 期）。返回 (每个 freq × 公司 × 期一行的表, manifest 用的信息)：freq、code、
    period、DISP_{NP,REV}_{FY0,FY1,FY2}、N_*（期内对该目标年度有预测的券商数，不足 3 家时 DISP 为空），以及 MEAN_*、SDF_*（券商
    最新预测的均值和样本标准差，核对用）。DISP = 样本标准差（ddof = 1）÷ |均值|；均值为 0 时为空。"""
    months = sorted({m for plist in periods_by_freq.values() for p in plist for m in period_months(p)})
    est, files_info = load_est(codes, months)
    lgs = {m: to_long(est, m) for m in METRICS}
    out = []
    for f, plist in periods_by_freq.items():
        base = pd.DataFrame([(c, p) for c in sorted(codes) for p in plist], columns=['code', 'period'])
        for m, lg in lgs.items():
            x = lg.assign(period=fd.period_label(lg.RPT_DT, f))
            x = x[x.period.isin(plist)]
            for tag, add in TARGETS.items():
                y = x[x.ty == x.period.str[:4].astype(int) + add]
                last = y.groupby(['SEC_CD', 'period', 'ORG_CL'], sort=False).tail(1)  # 已按 RPT_DT、CREAT_TM、SEQ 排序：期内最新一条
                g = last.groupby(['SEC_CD', 'period']).F
                s = pd.DataFrame({f'N_{m}_{tag}': g.size(), f'MEAN_{m}_{tag}': g.mean(), f'SDF_{m}_{tag}': g.std(ddof=1)})
                s = s.reset_index().rename(columns={'SEC_CD': 'code'})
                base = base.merge(s, on=['code', 'period'], how='left', validate='1:1')
        for m in METRICS:
            for tag in TARGETS:
                n = base[f'N_{m}_{tag}'].fillna(0).astype('int64')
                base[f'N_{m}_{tag}'] = n
                mean, sd = base[f'MEAN_{m}_{tag}'], base[f'SDF_{m}_{tag}']
                with np.errstate(divide='ignore', invalid='ignore'):
                    v = sd / mean.abs()
                base[f'DISP_{m}_{tag}'] = v.where((n >= MIN_DISP_BROKERS) & (mean != 0) & np.isfinite(v))
        out.append(base.assign(freq=f))
    d = pd.concat(out, ignore_index=True)
    lead = ['freq', 'code', 'period']
    disp = [f'DISP_{m}_{t}' for m in METRICS for t in TARGETS]
    ns = [f'N_{m}_{t}' for m in METRICS for t in TARGETS]
    rest = [c for c in d.columns if c not in lead + disp + ns]
    yr = est.RPT_DT.str[:4]
    info = dict(n_rows_read=len(est), months_read=[months[0], months[-1]], n_month_files=len(months), files=files_info,
                periods={f: list(p) for f, p in periods_by_freq.items()},
                rev_nonmissing_share={c: float(est[c].notna().mean()) for c in REV_COLS},
                np_nonmissing_share={f'PROFIT_T{k}': float(est[f'PROFIT_T{k}'].notna().mean()) for k in (1, 2, 3)},
                nonmissing_share_by_year={y: {c: float(g[c].notna().mean()) for c in REV_COLS + ['PROFIT_T1', 'PROFIT_T2', 'PROFIT_T3']}
                                          for y, g in est.groupby(yr)})
    return d[lead + disp + ns + rest], info


DISP_VARS = [f'DISP_{m}_{t}' for m in METRICS for t in TARGETS]
N_OF = {f'DISP_{m}_{t}': f'N_{m}_{t}' for m in METRICS for t in TARGETS}
