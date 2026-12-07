"""category_divergence_cos_afd 的独立核对（不 import 本研究和 category_divergence* 的计算代码，只读输出文件和原始预测表；主流程最后自动调用，
也可单独运行）：

  一  下月预测离散度另法重算：挑若干公司月（各月随机、月末 2024-12 的、两类缺失的），直接用 pyarrow 读原始预测文件，逐行判断（IS_VLD == 1、
      代码、发布日在窗口内、目标年度 = RPT_YR_T + k = t+1 所在年、EPS 非缺失），每家券商按 (发布日, 创建时间, SEQ) 取最大的一条，
      纯 Python 算券商数、均值、样本标准差和 AFD（主口径 105 天；另算 180 天、只用 t+1 当月发布、至少 3 家），与 panel 比较。
  二  衔接：t+1 仍在 2024 年的面板行，AFD_NEXT 等与月度研究 afd.parquet 中该公司 t+1 月的 AFD_MAIN 等逐格相同（== 比较）。
  三  样本与变量构造：主样本 2522 个、297 家公司；LN_AFD_NEXT = ln(1 + AFD_NEXT)；D_LN_AFD；缺失原因与 N_NEXT、CUT_NEXT 一致；目标年度。
  四  一致性：robust 第 1 行 = reg ⑤；compare_js 的 CD_S_B5 行 = reg ③⑤⑥；robust 12 行、都是公司 + 月份 FE。
  五  回归手算：numpy 自建虚拟变量矩阵直接最小二乘，算设定①、③、⑤ 和稳健性第 2、4、8、12 行、JS_S_B5 设定③⑤的系数；含公司固定效应的先反复
      剔除单例、再在剔除后的样本内标准化。
  六  fe_r2.csv、fe_r2_decomp.csv 与 cos_abvol 的同名输出逐格相同。
  七  desc_corr.csv 全部公司月一行另算。

    python -m src.studies.category_divergence_cos_afd.selfcheck
"""
import json
import math
import statistics

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import EST_DIR, OUTPUT_DIR

OUT = OUTPUT_DIR / 'studies' / 'category_divergence_cos_afd' / 'hs300_full_v3'
TOL = 1e-9
BASE = ['LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']


def check(name, a, b, res, tol=TOL):
    a, b = (np.nan if v is None else float(v) for v in (a, b))
    ok = (np.isnan(a) and np.isnan(b)) or (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(b)))
    res.append(dict(item=name, mine=a, output=b, ok=bool(ok)))


def add_months(m, k):
    t = int(m[:4]) * 12 + int(m[5:7]) - 1 + k
    return f'{t // 12:04d}-{t % 12 + 1:02d}'


def month_end(m):
    return pd.Period(m, 'M').end_time.normalize()


def hand_afd(rows, code, m1, window, minb):
    """rows：该公司的预测行字典列表；m1 = 月 t+1；window = 天数或 'flow'。返回 (N, MEAN, SDF, AFD)。"""
    me = month_end(m1)
    lo = pd.Period(m1, 'M').start_time if window == 'flow' else me - pd.Timedelta(days=window)
    year = int(m1[:4])
    best = {}
    for r in rows:
        d = r['RPT_DT']
        if not (d <= me and (d >= lo if window == 'flow' else d > lo)):
            continue
        k = year - r['RPT_YR_T']
        if k not in (1, 2, 3) or r[f'EPS_T{k}'] is None or (isinstance(r[f'EPS_T{k}'], float) and math.isnan(r[f'EPS_T{k}'])):
            continue
        key = (d, r['CREAT_TM'], r['SEQ'])
        if r['ORG_CL'] not in best or key >= best[r['ORG_CL']][0]:
            best[r['ORG_CL']] = (key, float(r[f'EPS_T{k}']))
    f = [v[1] for v in best.values()]
    n = len(f)
    mean = sum(f) / n if n else np.nan
    sd = statistics.stdev(f) if n >= 2 else np.nan
    afd = 100 * sd / abs(mean) if n >= minb and abs(mean) >= 0.10 else np.nan
    return n, mean, sd, afd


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
    s = (drop_singletons(s0, fe) if 'stock_code' in fe else s0).copy()
    s[x] = (s[x] - s[x].mean()) / s[x].std(ddof=1)
    cols = [np.ones(len(s)), s[x].to_numpy(float)] + [s[c].to_numpy(float) for c in ctrl]
    for f in fe:
        cols += [(s[f] == v).to_numpy(float) for v in sorted(s[f].unique())[1:]]
    b = np.linalg.lstsq(np.column_stack(cols), s[y].to_numpy(float), rcond=None)[0]
    return float(b[1]), len(s), len(s0)


def main(out=OUT):
    sv = out.name
    MON = OUTPUT_DIR / 'studies' / 'category_divergence_monthly' / sv
    COSAB = OUTPUT_DIR / 'studies' / 'category_divergence_cos_abvol' / sv
    res = []
    P = pd.read_parquet(out / 'panel.parquet')
    P5 = P[P.CD_S_B5.notna()]

    # 一 另法重算
    rng = np.random.default_rng(20250131)
    pick = set()
    for m, g in P5.groupby('month'):
        pick.update(rng.choice(g.index, 3, replace=False).tolist())
    pick.update(rng.choice(P5.index[P5.month == '2024-12'], 5, replace=False).tolist())
    for st in ('brokers_lt2', 'mean_cut'):
        idx = P.index[P.MISS_NEXT == st]
        pick.update(rng.choice(idx, min(3, len(idx)), replace=False).tolist())
    pick = sorted(pick)
    codes = sorted(set(P.loc[pick, 'code']))
    months = sorted({add_months(m, k) for m in P.loc[pick, 'month'] for k in range(-6, 2)})
    parts = []
    for ym in months:
        f = EST_DIR / ym[:4] / f'{ym}.parquet'
        parts.append(pq.read_table(f, columns=['SEQ', 'CREAT_TM', 'IS_VLD', 'SEC_CD', 'ORG_CL', 'RPT_DT', 'RPT_YR_T', 'EPS_T1', 'EPS_T2', 'EPS_T3'],
                                   filters=[('SEC_CD', 'in', codes), ('IS_VLD', '==', 1)]).to_pandas())
    E = pd.concat(parts, ignore_index=True)
    by = {c: g.to_dict('records') for c, g in E.groupby('SEC_CD')}
    for i in pick:
        r = P.loc[i]
        m1 = add_months(r.month, 1)
        check(f'一 {r.code} {r.month} 下月 = {m1}（month_t1）', int(m1.replace('-', '')), int(r.month_t1.replace('-', '')), res)
        rows = by.get(r.code, [])
        for suf, window, minb in (('', 105, 2), ('_V2', 180, 2), ('_V3', 'flow', 2), ('_V7', 105, 3)):
            n, mean, sd, afd = hand_afd(rows, r.code, m1, window, minb)
            check(f'一 {r.code} {r.month} N_NEXT{suf}（另法）', n, r[f'N_NEXT{suf}'], res)
            check(f'一 {r.code} {r.month} MEAN_NEXT{suf}（另法）', mean, r[f'MEAN_NEXT{suf}'], res)
            check(f'一 {r.code} {r.month} AFD_NEXT{suf}（另法）', afd, r[f'AFD_NEXT{suf}'], res)
    check('一 另法重算的公司月数（> 30）', int(len(pick) > 30), 1, res)

    # 二 与月度研究 afd.parquet 衔接
    A = pd.read_parquet(MON / 'afd.parquet').rename(columns={'month': 'month_t1'})
    j = P.merge(A[['code', 'month_t1', 'AFD_MAIN', 'N_MAIN', 'MEAN_MAIN', 'AFD_V2', 'AFD_V3', 'AFD_V7']].rename(columns={'AFD_MAIN': 'AFD_UP'}),
                on=['code', 'month_t1'], how='left')
    in24 = j.month_t1 <= '2024-12'
    check('二 t+1 在 2024 年的面板行都能在 afd.parquet 找到（找不到的行数）', int((in24 & j.N_MAIN.isna()).sum()), 0, res)
    for mine, up in (('AFD_NEXT', 'AFD_UP'), ('N_NEXT', 'N_MAIN'), ('MEAN_NEXT', 'MEAN_MAIN'), ('AFD_NEXT_V2', 'AFD_V2'),
                     ('AFD_NEXT_V3', 'AFD_V3'), ('AFD_NEXT_V7', 'AFD_V7')):
        a, b = j.loc[in24, mine].to_numpy(float), j.loc[in24, up].to_numpy(float)
        check(f'二 {mine} 与 afd.parquet t+1 月 {up} 不逐格相同的行数（共 {int(in24.sum())} 行）', int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum()), 0, res)
    check('二 t+1 = 2025-01 的面板行数 = 月末 2024-12 的行数', int((~in24).sum()), int((P.month == '2024-12').sum()), res)

    # 三 样本与变量构造
    check('三 主样本公司月数', len(P5), 2522, res)
    check('三 主样本公司数', P5.stock_code.nunique(), 297, res)
    check('三 in_main ≠ CD_S_B5 有定义的行数', int((P.in_main != P.CD_S_B5.notna()).sum()), 0, res)
    check('三 LN_AFD_NEXT 与 ln(1 + AFD_NEXT) 的最大绝对差', float(np.nanmax(np.abs(P.LN_AFD_NEXT - np.log1p(P.AFD_NEXT)))), 0.0, res)
    check('三 LN_AFD_NEXT 与 AFD_NEXT 有无定义不同的行数', int((P.LN_AFD_NEXT.isna() != P.AFD_NEXT.isna()).sum()), 0, res)
    check('三 D_LN_AFD 与 LN_AFD_NEXT − ln(1 + AFD_MAIN) 的最大绝对差', float(np.nanmax(np.abs(P.D_LN_AFD - (P.LN_AFD_NEXT - np.log1p(P.AFD_MAIN))))), 0.0, res, tol=1e-12)
    st = np.where(P.AFD_NEXT.notna(), 'defined', np.where(P.N_NEXT < 2, 'brokers_lt2', np.where(P.MEAN_NEXT.abs() < 0.10, 'mean_cut', 'other')))
    check('三 缺失原因另判与 MISS_NEXT 不同的行数', int((st != P.MISS_NEXT.to_numpy()).sum()), 0, res)
    check('三 CUT_NEXT = 1 与 MISS_NEXT = mean_cut 不同的行数', int(((P.CUT_NEXT == 1) != (P.MISS_NEXT == 'mean_cut')).sum()), 0, res)
    yy = np.where(P.month == '2024-12', 2025, 2024)
    check('三 目标年度 Y_NEXT 与 (t = 2024-12 时 2025，否则 2024) 不同的行数', int((P.Y_NEXT.to_numpy() != yy).sum()), 0, res)
    check('三 month_t1 ≠ month_next 的行数', int((P.month_t1 != P.month_next).sum()), 0, res)

    # 四 一致性
    reg = pd.read_csv(out / 'reg.csv', encoding='utf-8-sig')
    rob = pd.read_csv(out / 'robust.csv', encoding='utf-8-sig')
    cmp = pd.read_csv(out / 'compare_js.csv', encoding='utf-8-sig')
    r5 = reg[reg.spec == 5].iloc[0]
    for k in ('coef', 't', 'n'):
        check(f'四 robust.csv 第 1 行 {k} = reg.csv 设定⑤', rob[rob.no == 1][k].iloc[0], r5[k], res)
    for no in (3, 5, 6):
        for k in ('coef', 't', 'n'):
            check(f'四 compare_js.csv CD_S_B5 设定{no} {k} = reg.csv', cmp[(cmp.x == 'CD_S_B5') & (cmp.spec == no)][k].iloc[0],
                  reg[reg.spec == no][k].iloc[0], res)
    check('四 robust.csv 行数（12）', len(rob), 12, res)
    check('四 robust.csv 不是公司+月份固定效应的行数', int((rob.fe != '公司+月份').sum()), 0, res)
    check('四 reg.csv 被解释变量不是 LN_AFD_NEXT 的行数', int((reg.y != 'LN_AFD_NEXT').sum()), 0, res)

    # 五 回归手算
    fe5 = ['stock_code', 'month']
    for no, ctrl, fe in ((1, [], ['month']), (3, BASE, ['month', 'sw']), (5, BASE, fe5)):
        b, n, n0 = lstsq_coef(P5, 'LN_AFD_NEXT', 'CD_S_B5', ctrl, fe)
        a = reg[reg.spec == no].iloc[0]
        check(f'五 CD_S_B5 设定{no}：numpy 虚拟变量最小二乘 vs reg.csv 系数', b, a.coef, res, tol=1e-8)
        check(f'五 CD_S_B5 设定{no}：观测数（剔除单例后）', n, a.n, res)
        check(f'五 CD_S_B5 设定{no}：剔除单例前观测数 = n + n_singletons', n0, a.n + a.n_singletons, res)
    for row, d, y, x in ((2, P, 'LN_AFD_NEXT', 'CD_S'), (4, P5[P5.month != '2024-12'], 'LN_AFD_NEXT', 'CD_S_B5'),
                         (8, P5, 'LN_AFD', 'CD_S_B5'), (12, P5, 'D_LN_AFD', 'CD_S_B5')):
        b, n, _ = lstsq_coef(d, y, x, BASE, fe5)
        a = rob[rob.no == row].iloc[0]
        check(f'五 稳健性第 {row} 行 {a.case}：numpy 最小二乘 vs robust.csv 系数', b, a.coef, res, tol=1e-8)
        check(f'五 稳健性第 {row} 行 {a.case}：观测数（剔除单例后）', n, a.n, res)
    for no, fe in ((3, ['month', 'sw']), (5, fe5)):
        b, _, _ = lstsq_coef(P5, 'LN_AFD_NEXT', 'JS_S_B5', BASE, fe)
        a = cmp[(cmp.x == 'JS_S_B5') & (cmp.spec == no)].iloc[0]
        check(f'五 JS_S_B5 设定{no}：numpy 最小二乘 vs compare_js.csv 系数', b, a.coef, res, tol=1e-8)

    # 六 fe_r2 与 cos_abvol 逐格相同
    for f in ('fe_r2.csv', 'fe_r2_decomp.csv'):
        a = pd.read_csv(out / f, encoding='utf-8-sig')
        b = pd.read_csv(COSAB / f, encoding='utf-8-sig')
        check(f'六 {f} 形状和列名与 cos_abvol 相同（1 = 是）', int(a.shape == b.shape and list(a.columns) == list(b.columns)), 1, res)
        if a.shape == b.shape:
            check(f'六 {f} 与 cos_abvol 不同的格数', int((~((a == b) | (a.isna() & b.isna()))).to_numpy().sum()), 0, res)
        check(f'六 {f} 与 cos_abvol 逐字节相同（1 = 是）', int((out / f).read_bytes() == (COSAB / f).read_bytes()), 1, res)

    # 七 相关另算（全部公司月）
    C = pd.read_csv(out / 'desc_corr.csv', encoding='utf-8-sig')
    for a_, b_ in (('CD_S_B5', 'LN_AFD_NEXT'), ('CD_S_B5', 'LN_AFD'), ('LN_AFD_NEXT', 'LN_AFD')):
        d = P5[[a_, b_]].dropna()
        o = C[(C.var1 == a_) & (C.var2 == b_) & (C.group == '全部')].iloc[0]
        check(f'七 {a_} 与 {b_} Pearson（np.corrcoef）', np.corrcoef(d[a_], d[b_])[0, 1], o.pearson, res)
        ra, rb = d[a_].rank().to_numpy(), d[b_].rank().to_numpy()
        check(f'七 {a_} 与 {b_} 秩相关（秩的 np.corrcoef）', np.corrcoef(ra, rb)[0, 1], o.spearman, res)
        check(f'七 {a_} 与 {b_} 观测数', len(d), o.n, res)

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
    from src.studies.category_divergence_cos_afd import docs
    main()
    docs.write_readme(OUT)
