"""category_divergence_abvol 的独立手算核对（不经过主流程，不 import 本研究和 category_divergence* 的计算代码；最后只用本研究的 docs 重写 说明.txt，把 selfcheck.csv 的列登记进去）：

  一  成交额：挑若干公司月（覆盖首尾月份、2024 年 9–10 月、当月有效日少的、QD_S 无定义的；挑选读输出，计算不读），直接从原始日行情
      （pyarrow 按日期 / 代码过滤，逐行判断有效日）手算 AB_NEXT、AB_CUR、AB6_NEXT、AB6_CUR、AB_NEXT2 及各窗口有效日数，与 panel.parquet 比较。
  二  reg.csv 的设定③与 category_divergence_volume 的 robust_month.csv（case = y_AB_NEXT）比较系数、t、观测数。
  三  不带其他控制变量的回归：AB_NEXT 对标准化后的指标、只有月份固定效应——按月去均值后一元回归的斜率（Frisch-Waugh），与回归函数
      src.ols.fit 的结果比较；另用 numpy 自建虚拟变量矩阵直接最小二乘，算设定①、③、⑥的系数，与 reg.csv 比较。
  四  panel.parquet 的 QD_S、JS_S（及 QD_S_B5、JS_S_B5）与 category_divergence_volume 的 panel_month.parquet 逐格比较，行数相同。

    python -m src.studies.category_divergence_abvol.selfcheck
"""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import DAILY, OUTPUT_DIR

OUT = OUTPUT_DIR / 'studies' / 'category_divergence_abvol' / 'hs300_full_v3'
VOL = OUTPUT_DIR / 'studies' / 'category_divergence_volume' / 'hs300_full_v3'
TOL = 1e-9
CTRL = ['LN_TURN_CUR', 'RET_SD_CUR', 'RET_CUR', 'ABS_RET_CUR', 'LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']


def check(name, a, b, res, tol=TOL):
    a, b = (np.nan if v is None else float(v) for v in (a, b))
    ok = (np.isnan(a) and np.isnan(b)) or (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(b)))
    res.append(dict(item=name, mine=a, output=b, ok=bool(ok)))


def add_months(m, k):
    y, mm = int(m[:4]), int(m[5:7])
    t = y * 12 + (mm - 1) + k
    return f'{t // 12:04d}-{t % 12 + 1:02d}'


def window_money(rows, m0, m1):
    """rows：一只股票的 (date, ok) 列表；m0..m1 月（含）的有效日数和日均成交额。"""
    a, b = m0.replace('-', '') + '01', m1.replace('-', '') + '31'
    v = [money for d, money, ok in rows if a <= d <= b and ok]
    return len(v), (sum(v) / len(v) if v else np.nan)


def hand_ab(rows, m):
    n_n, mn = window_money(rows, add_months(m, 1), add_months(m, 1))
    n_n2, mn2 = window_money(rows, add_months(m, 2), add_months(m, 2))
    n_c, mc = window_money(rows, m, m)
    n12, m12 = window_money(rows, add_months(m, -11), m)
    n12l, m12l = window_money(rows, add_months(m, -12), add_months(m, -1))
    n6, m6 = window_money(rows, add_months(m, -5), m)
    n6l, m6l = window_money(rows, add_months(m, -6), add_months(m, -1))
    f = lambda num, den, ok: float(np.log(num / den)) if ok else np.nan  # noqa: E731
    return dict(n_NEXT=n_n, n_CUR=n_c, n_P12=n12, n_P12L=n12l, n_P6=n6, n_P6L=n6l, n_NEXT2=n_n2,
                AB_NEXT=f(mn, m12, n_n >= 10 and n12 >= 60), AB_CUR=f(mc, m12l, n_c >= 1 and n12l >= 60),
                AB6_NEXT=f(mn, m6, n_n >= 10 and n6 >= 30), AB6_CUR=f(mc, m6l, n_c >= 1 and n6l >= 30),
                AB_NEXT2=f(mn2, m12, n_n2 >= 10 and n12 >= 60))


def pick(P):
    rng = np.random.default_rng(20241231)
    idx = set()
    for m in ('2024-01', '2024-06', '2024-09', '2024-10', '2024-12'):
        g = P.index[P.month == m]
        idx.update(rng.choice(g, 2, replace=False).tolist())
    idx.update(P.index[P.n_CUR < 10][:3].tolist())
    idx.update(P.index[P.QD_S.isna()][:1].tolist())
    idx.update(P.index[P.AB_NEXT.isna()][:2].tolist())
    return sorted(idx)


def demean(v, g):
    return v - v.groupby(g).transform('mean')


def lstsq_coef(d, y, x, ctrl, fe):
    s = d[[y, x] + ctrl + fe].dropna().copy()
    s[x] = (s[x] - s[x].mean()) / s[x].std(ddof=1)
    cols = [np.ones(len(s)), s[x].to_numpy(float)] + [s[c].to_numpy(float) for c in ctrl]
    for f in fe:
        lv = sorted(s[f].unique())
        cols += [(s[f] == v).to_numpy(float) for v in lv[1:]]
    X = np.column_stack(cols)
    b = np.linalg.lstsq(X, s[y].to_numpy(float), rcond=None)[0]
    return float(b[1]), len(s)


def main():
    res = []
    P = pd.read_parquet(OUT / 'panel.parquet')
    # 一 成交额
    sel = pick(P)
    codes = sorted(set(P.loc[sel, 'code']))
    t = pq.read_table(DAILY, columns=['date', 'code', 'close', 'volume', 'money', 'is_suspended', 'mkcap'],
                      filters=[('code', 'in', codes), ('date', '>=', '20221201'), ('date', '<=', '20250331')]).to_pandas()
    rows = {}
    for c, g in t.sort_values('date').groupby('code'):
        rows[c] = [(d, float(mo) if mo == mo else 0.0,
                    (not bool(su)) and cl > 0 and mk == mk and mk > 0 and mo > 0 and vo > 0)
                   for d, cl, vo, mo, su, mk in zip(g.date, g.close, g.volume, g.money, g.is_suspended, g.mkcap)]
    for i in sel:
        r = P.loc[i]
        h = hand_ab(rows[r.code], r.month)
        for k, v in h.items():
            check(f'一 {r.code} {r.month} {k}', v, r[k], res)
    # 二 设定③与原研究
    reg = pd.read_csv(OUT / 'reg.csv', encoding='utf-8-sig')
    rm = pd.read_csv(VOL / 'robust_month.csv', encoding='utf-8-sig')
    rm = rm[rm.case == 'y_AB_NEXT'].set_index('x')
    for x in ('QD_S', 'JS_S'):
        a = reg[(reg.x == x) & (reg.spec == 3)].iloc[0]
        for k in ('coef', 't', 'n'):
            check(f'二 {x} 设定③ {k} vs robust_month y_AB_NEXT', a[k], rm.loc[x, k], res)
    # 三 回归
    from src.ols import fit
    for x in ('QD_S', 'JS_S'):
        s = P[['AB_NEXT', x, 'month', 'stock_code']].dropna().copy()
        s['xstd'] = (s[x] - s[x].mean()) / s[x].std(ddof=1)
        yd, xd = demean(s.AB_NEXT, s.month), demean(s.xstd, s.month)
        b_hand = float((xd * yd).sum() / (xd * xd).sum())
        r, _ = fit(P, 'AB_NEXT', [x], [], ['month'], 'stock_code', standardize=True)
        check(f'三 {x} 只有月份固定效应：手算 Frisch-Waugh vs src.ols.fit', b_hand, r[0]['coef'], res)
        check(f'三 {x} 只有月份固定效应：观测数', len(s), r[0]['n'], res)
        for no, ctrl, fe in ((1, ['LN_TURN_CUR'], ['month']), (3, CTRL, ['month', 'sw']), (6, CTRL + ['AB_CUR'], ['month', 'sw'])):
            b, n = lstsq_coef(P, 'AB_NEXT', x, ctrl, fe)
            a = reg[(reg.x == x) & (reg.spec == no)].iloc[0]
            check(f'三 {x} 设定{no}：numpy 虚拟变量最小二乘 vs reg.csv 系数', b, a.coef, res, tol=1e-8)
            check(f'三 {x} 设定{no}：观测数', n, a.n, res)
    # 四 指标与原研究面板
    U = pd.read_parquet(VOL / 'panel_month.parquet')
    check('四 行数', len(P), len(U), res)
    j = P[['stock_code', 'month', 'QD_S', 'JS_S', 'QD_S_B5', 'JS_S_B5']].merge(
        U[['stock_code', 'month', 'QD_S', 'JS_S', 'QD_S_B5', 'JS_S_B5']], on=['stock_code', 'month'], how='outer', indicator=True)
    check('四 公司月对上的行数', int((j._merge == 'both').sum()), len(U), res)
    for c in ('QD_S', 'JS_S', 'QD_S_B5', 'JS_S_B5'):
        a, b = j[f'{c}_x'].to_numpy(float), j[f'{c}_y'].to_numpy(float)
        bad = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
        check(f'四 {c} 逐格不一致的格数', bad, 0, res)

    df = pd.DataFrame(res)
    bad = df[~df.ok]
    print(f'检查 {len(df)} 项，不一致 {len(bad)} 项')
    if len(bad):
        print(bad.to_string())
    df.to_csv(OUT / 'selfcheck.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    p = OUT / 'manifest.json'
    m = json.loads(p.read_text(encoding='utf-8'))
    m['selfcheck'] = dict(n_checks=len(df), n_mismatch=len(bad), n_company_months_hand=len(sel),
                          mismatches=bad.to_dict('records'), file='selfcheck.csv')
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
