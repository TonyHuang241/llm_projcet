"""category_divergence_cos_afd_fy2025 的独立核对（不 import 本研究和 category_divergence* 的计算代码，只读输出文件和原始预测表；主流程最后自动调用，
也可单独运行）：

  一  预测离散度另法重算：挑若干公司月（各月随机 3 个、月末 2024-12 的 5 个、两类缺失的），直接用 pyarrow 读原始预测文件，逐行判断（IS_VLD == 1、
      代码、发布日在窗口内、目标年度 RPT_YR_T + k = 2025、EPS 非缺失），每家券商按 (发布日, 创建时间, SEQ) 取最大的一条，纯 Python 算券商数、均值、
      AFD；月 t+1 算 105 天、180 天、只用当月发布、至少 3 家四种，月 t 和月 t−1 算 105 天，与 panel 比较。
  二  变量构造：LN_* = ln(1 + AFD_*)；D_LN_AFD、D_LN_AFD_CUR；Y_NEXT 全为 2025；主样本 2522 个公司月。
  三  回归手算：numpy 自建虚拟变量矩阵直接最小二乘（含公司固定效应的先反复剔除单例，再在样本内标准化 CD），核对表 27–29 若干列的 CD 系数和观测数；
      reg_terms.csv 里 CD 的行 = reg.csv。
  四  逐月截面：每月行业虚拟变量 + 基础控制变量的最小二乘（CD 在当月样本内标准化），12 个系数的均值和 t 值。
  五  描述统计和相关另算。

    python -m src.studies.category_divergence_cos_afd_fy2025.selfcheck
"""
import json
import math
import statistics

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import EST_DIR, OUTPUT_DIR

OUT = OUTPUT_DIR / 'studies' / 'category_divergence_cos_afd_fy2025' / 'hs300_full_v3'
FY = 2025
TOL = 1e-9
BASE = ['LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']
MKT = ['LN_TURN_CUR', 'RET_SD_CUR', 'RET_CUR', 'ABS_RET_CUR']


def check(name, a, b, res, tol=TOL):
    a, b = (np.nan if v is None else float(v) for v in (a, b))
    ok = (np.isnan(a) and np.isnan(b)) or (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(b)))
    res.append(dict(item=name, mine=a, output=b, ok=bool(ok)))


def add_months(m, k):
    t = int(m[:4]) * 12 + int(m[5:7]) - 1 + k
    return f'{t // 12:04d}-{t % 12 + 1:02d}'


def month_end(m):
    return pd.Period(m, 'M').end_time.normalize()


def hand_afd(rows, m, window, minb):
    """rows：该公司的预测行字典列表；m = 计算月；window = 天数或 'flow'；目标年度固定为 FY。返回 (N, MEAN, AFD)。"""
    me = month_end(m)
    lo = pd.Period(m, 'M').start_time if window == 'flow' else me - pd.Timedelta(days=window)
    best = {}
    for r in rows:
        d = r['RPT_DT']
        if not (d <= me and (d >= lo if window == 'flow' else d > lo)):
            continue
        k = FY - r['RPT_YR_T']
        if k not in (1, 2, 3):
            continue
        v = r[f'EPS_T{k}']
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        key = (d, r['CREAT_TM'], r['SEQ'])
        if r['ORG_CL'] not in best or key >= best[r['ORG_CL']][0]:
            best[r['ORG_CL']] = (key, float(v))
    f = [v[1] for v in best.values()]
    n = len(f)
    mean = sum(f) / n if n else np.nan
    afd = 100 * statistics.stdev(f) / abs(mean) if n >= minb and n >= 2 and abs(mean) >= 0.10 else np.nan
    return n, mean, afd


def drop_singletons(s, fe):
    while True:
        bad = np.zeros(len(s), bool)
        for f in fe:
            bad |= (s.groupby(f)[f].transform('size') == 1).to_numpy()
        if not bad.any():
            return s
        s = s[~bad]


def lstsq_coef(d, y, x, ctrl, fe):
    s0 = d[[y, x] + ctrl + fe].dropna().copy()
    s = drop_singletons(s0, fe).copy()  # 每种固定效应里只有一个观测的组都反复剔除（同 src.ols；逐月截面的行业组会遇到）
    s[x] = (s[x] - s[x].mean()) / s[x].std(ddof=1)
    cols = [np.ones(len(s)), s[x].to_numpy(float)] + [s[c].to_numpy(float) for c in ctrl]
    for f in fe:
        cols += [(s[f] == v).to_numpy(float) for v in sorted(s[f].unique())[1:]]
    b = np.linalg.lstsq(np.column_stack(cols), s[y].to_numpy(float), rcond=None)[0]
    return float(b[1]), len(s)


def main(out=OUT):
    res = []
    P = pd.read_parquet(out / 'panel.parquet')
    P5 = P[P.CD_S_B5.notna()].reset_index(drop=True)

    # 一 另法重算
    rng = np.random.default_rng(20251231)
    pick = set()
    for m, g in P.groupby('month'):
        pick.update(rng.choice(g.index[g.CD_S_B5.notna()], 3, replace=False).tolist())
    pick.update(rng.choice(P.index[(P.month == '2024-12') & P.CD_S_B5.notna()], 5, replace=False).tolist())
    for st in ('brokers_lt2', 'mean_cut'):
        idx = P.index[P.MISS_NEXT == st]
        pick.update(rng.choice(idx, min(3, len(idx)), replace=False).tolist())
    pick = sorted(pick)
    codes = sorted(set(P.loc[pick, 'code']))
    months = sorted({add_months(m, k) for m in P.loc[pick, 'month'] for k in range(-5, 2)})
    parts = [pq.read_table(EST_DIR / ym[:4] / f'{ym}.parquet',
                           columns=['SEQ', 'CREAT_TM', 'IS_VLD', 'SEC_CD', 'ORG_CL', 'RPT_DT', 'RPT_YR_T', 'EPS_T1', 'EPS_T2', 'EPS_T3'],
                           filters=[('SEC_CD', 'in', codes), ('IS_VLD', '==', 1)]).to_pandas() for ym in months]
    by = {c: g.to_dict('records') for c, g in pd.concat(parts, ignore_index=True).groupby('SEC_CD')}
    for i in pick:
        r = P.loc[i]
        rows = by.get(r.code, [])
        for suf, w, b in (('', 105, 2), ('_V2', 180, 2), ('_V3', 'flow', 2), ('_V7', 105, 3)):
            n, mean, afd = hand_afd(rows, add_months(r.month, 1), w, b)
            check(f'一 {r.code} {r.month} 月 t+1 N_NEXT{suf}', n, r[f'N_NEXT{suf}'], res)
            check(f'一 {r.code} {r.month} 月 t+1 MEAN_NEXT{suf}', mean, r[f'MEAN_NEXT{suf}'], res)
            check(f'一 {r.code} {r.month} 月 t+1 AFD_NEXT{suf}', afd, r[f'AFD_NEXT{suf}'], res)
        n, mean, afd = hand_afd(rows, r.month, 105, 2)
        check(f'一 {r.code} {r.month} 月 t N_CUR', n, r.N_CUR, res)
        check(f'一 {r.code} {r.month} 月 t AFD_MAIN', afd, r.AFD_MAIN, res)
        _, _, afd = hand_afd(rows, add_months(r.month, -1), 105, 2)
        check(f'一 {r.code} {r.month} 月 t−1 AFD_PREV', afd, r.AFD_PREV, res)
    check('一 另法重算的公司月数（> 30）', int(len(pick) > 30), 1, res)

    # 二 变量构造
    for a, b in (('LN_AFD_NEXT', 'AFD_NEXT'), ('LN_AFD_NEXT_V2', 'AFD_NEXT_V2'), ('LN_AFD_NEXT_V3', 'AFD_NEXT_V3'), ('LN_AFD', 'AFD_MAIN'),
                 ('LN_AFD_PREV', 'AFD_PREV')):
        check(f'二 {a} 与 ln(1 + {b}) 的最大绝对差', float(np.nanmax(np.abs(P[a] - np.log1p(P[b])))), 0.0, res)
        check(f'二 {a} 与 {b} 有无定义不同的行数', int((P[a].isna() != P[b].isna()).sum()), 0, res)
    check('二 D_LN_AFD 与 LN_AFD_NEXT − LN_AFD 的最大绝对差', float(np.nanmax(np.abs(P.D_LN_AFD - (P.LN_AFD_NEXT - P.LN_AFD)))), 0.0, res)
    check('二 D_LN_AFD_CUR 与 LN_AFD − LN_AFD_PREV 的最大绝对差', float(np.nanmax(np.abs(P.D_LN_AFD_CUR - (P.LN_AFD - P.LN_AFD_PREV)))), 0.0, res)
    check('二 Y_NEXT ≠ 2025 的行数', int((P.Y_NEXT != FY).sum()), 0, res)
    check('二 主样本公司月数', len(P5), 2522, res)
    check('二 主样本公司数', P5.stock_code.nunique(), 297, res)

    # 三 回归手算
    reg = pd.read_csv(out / 'reg.csv', encoding='utf-8-sig')
    terms = pd.read_csv(out / 'reg_terms.csv', encoding='utf-8-sig')
    fe5 = ['stock_code', 'month']
    cases = [('T27', 1, P5, 'LN_AFD_NEXT', 'CD_S_B5', [], ['month']), ('T27', 3, P5, 'LN_AFD_NEXT', 'CD_S_B5', BASE, ['month', 'sw']),
             ('T27', 4, P5, 'LN_AFD_NEXT', 'CD_S_B5', BASE, fe5), ('T27', 5, P, 'LN_AFD_NEXT', 'CD_S', BASE, fe5),
             ('T27', 7, P5[P5.month != '2024-12'], 'LN_AFD_NEXT', 'CD_S_B5', BASE, fe5), ('T27', 9, P5, 'LN_AFD', 'CD_S_B5', BASE, fe5),
             ('T28', 2, P5, 'D_LN_AFD', 'CD_S_B5', BASE, ['month']), ('T28', 4, P5, 'D_LN_AFD', 'CD_S_B5', BASE, fe5),
             ('T28', 6, P5[P5.month >= '2024-04'], 'D_LN_AFD', 'CD_S_B5', BASE, fe5), ('T28', 9, P5, 'D_LN_AFD_CUR', 'CD_S_B5', BASE, fe5),
             ('T29', 1, P5, 'LN_AFD_NEXT', 'CD_S_B5', BASE + MKT + ['ENT_POOL'], ['month', 'sw']),
             ('T29', 2, P5, 'LN_AFD_NEXT', 'CD_S_B5', BASE + ['LN_AFD'], ['month', 'sw']),
             ('T29', 4, P5, 'LN_AFD_NEXT', 'CD_S_B5', BASE + ['LN_AFD'], fe5), ('T29', 5, P5, 'LN_AFD_NEXT_V2', 'CD_S_B5', BASE, fe5),
             ('T29', 6, P5, 'LN_AFD_NEXT_V3', 'CD_S_B5', BASE, fe5),
             ('T35', 4, P5, 'AB_CUR', 'CD_S_B5', BASE + ['LN_AFD', 'ENT_POOL'], ['month', 'sw'])]
    for tb, col, d, y, x, ctrl, fe in cases:
        b, n = lstsq_coef(d, y, x, ctrl, fe)
        a = reg[(reg.table == tb) & (reg.col == col)].iloc[0]
        check(f'三 {tb} 第 {col} 列被解释变量 = {y}（1 = 是）', int(a.y == y), 1, res)
        check(f'三 {tb} 第 {col} 列：numpy 最小二乘 vs reg.csv 的 CD 系数', b, a.coef, res, tol=1e-8)
        check(f'三 {tb} 第 {col} 列：观测数', n, a.n, res)
    for _, a in reg.iterrows():
        t = terms[(terms.table == a.table) & (terms.col == a.col) & (terms.term == a.x)].iloc[0]
        check(f'三 reg_terms.csv {a.table} 第 {a.col} 列 CD 系数 = reg.csv', t.coef, a.coef, res, tol=0)
    check('三 reg.csv 行数（9 + 9 + 6 + 1）', len(reg), 25, res)
    # 表 35 第 (4) 列 LN_AFD 的系数也手算（它是本列唯一换了口径的变量）
    s0 = P5[['AB_CUR', 'CD_S_B5', 'LN_AFD', 'ENT_POOL', 'month', 'sw'] + BASE].dropna()
    s = drop_singletons(s0, ['month', 'sw']).copy()
    s['CD_S_B5'] = (s.CD_S_B5 - s.CD_S_B5.mean()) / s.CD_S_B5.std(ddof=1)
    ctrl = BASE + ['LN_AFD', 'ENT_POOL']
    Z = [np.ones(len(s)), s.CD_S_B5.to_numpy(float)] + [s[c].to_numpy(float) for c in ctrl]
    for f in ('month', 'sw'):
        Z += [(s[f] == v).to_numpy(float) for v in sorted(s[f].unique())[1:]]
    b = np.linalg.lstsq(np.column_stack(Z), s.AB_CUR.to_numpy(float), rcond=None)[0]
    t = terms[(terms.table == 'T35') & (terms.col == 4) & (terms.term == 'LN_AFD')].iloc[0]
    check('三 T35 第 4 列：numpy 最小二乘 vs reg_terms.csv 的 LN_AFD 系数', float(b[2 + ctrl.index('LN_AFD')]), t.coef, res, tol=1e-8)

    # 四 逐月截面
    fm = pd.read_csv(out / 'fm.csv', encoding='utf-8-sig')
    for y in ('LN_AFD_NEXT', 'D_LN_AFD'):
        bs = [lstsq_coef(g, y, 'CD_S_B5', BASE, ['sw'])[0] for _, g in P5.groupby('month', sort=True)]
        mean, se = np.mean(bs), np.std(bs, ddof=1) / np.sqrt(len(bs))
        o = fm[(fm.y == y) & (fm.month == '均值（Fama-MacBeth）')].iloc[0]
        check(f'四 {y} 逐月截面系数均值', mean, o.coef, res, tol=1e-8)
        check(f'四 {y} 逐月截面 t 值', mean / se, o.t, res, tol=1e-7)

    # 五 描述统计和相关
    dv = pd.read_csv(out / 'desc_vars.csv', encoding='utf-8-sig')
    for v in ('LN_AFD_NEXT', 'LN_AFD', 'D_LN_AFD', 'LN_AFD_NEXT_V2', 'LN_AFD_NEXT_V3'):
        x = P5[v].dropna().to_numpy(float)
        o = dv[(dv.variable == v) & (dv.group == '全部')].iloc[0]
        check(f'五 {v} 观测数', len(x), o.n, res)
        check(f'五 {v} 均值', x.mean(), o['mean'], res)
        check(f'五 {v} 标准差', x.std(ddof=1), o.sd, res)
        check(f'五 {v} 中位数', np.median(x), o.p50, res)
    dc = pd.read_csv(out / 'desc_corr.csv', encoding='utf-8-sig')
    d = P5[['LN_AFD_NEXT', 'LN_AFD']].dropna()
    o = dc[(dc.var1 == 'LN_AFD_NEXT') & (dc.var2 == 'LN_AFD') & (dc.group == '全部')].iloc[0]
    check('五 LN_AFD_NEXT 与 LN_AFD 的 Pearson（np.corrcoef）', np.corrcoef(d.LN_AFD_NEXT, d.LN_AFD)[0, 1], o.pearson, res)

    df = pd.DataFrame(res)
    bad = df[~df.ok]
    print(f'自检 {len(df)} 项，不一致 {len(bad)} 项')
    if len(bad):
        print(bad.to_string())
    df.to_csv(out / 'selfcheck.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    p = out / 'manifest.json'
    m = json.loads(p.read_text(encoding='utf-8'))
    m['selfcheck'] = dict(n_checks=len(df), n_mismatch=len(bad), mismatches=bad.to_dict('records'), file='selfcheck.csv',
                          n_company_months_recomputed=len(pick))
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')
    return df


if __name__ == '__main__':
    main()
