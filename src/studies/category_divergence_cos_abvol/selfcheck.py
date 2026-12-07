"""category_divergence_cos_abvol 的独立核对（不 import 本研究和 category_divergence* 的计算代码，只读输出文件；主流程最后自动调用，也可单独运行）：

  一  余弦分歧度：直接读月度研究的 stock_selected.parquet（variant == S），用纯 Python 逐对循环（math，不用 numpy 向量化）重算每个公司月的
      平均余弦相似度和 CD_S（图非空研报 ≥ 3 份才有定义）、CD_S_B5（≥ 5 份，主口径），与 panel.parquet 逐格比较；另抽若干公司月逐个列出。
  二  有定义的公司月：CD_S 与 JS_S、CD_S_B5 与 JS_S_B5 逐个相同；CD_S 有定义 2962 个、CD_S_B5（主样本）2522 个；COS_S + CD_S = 1。
  三  数量版与比例版：逐对循环里同时用比例 m_ic ÷ m_i 算一遍，与数量版比较最大绝对差；panel 的 CD_S 与 CD_S_SHARE 比较。
  四  上月异常成交额 AB_PREV：挑若干公司月，直接从原始日行情（pyarrow 过滤、逐行判断有效日）手算月 t−1 与 t−13 至 t−2 的有效日数、
      日均成交额和 AB_PREV（月 t−1 有效日 ≥ 1、分母 ≥ 60）；另核对同一公司 t−1 月也在面板时 AB_PREV(t) = 该行 AB_CUR。
  五  一致性：robust.csv 第 1 行 = reg.csv 设定⑤；compare_js.csv 的 CD_S_B5 行 = reg.csv ③、⑤；稳健性各行都是设定⑤口径。
  六  回归手算：numpy 自建虚拟变量矩阵直接最小二乘（被解释变量 AB_CUR），算 CD_S_B5 设定①、③、⑤ 和稳健性第 2、7、10 行、
      JS_S_B5 设定③、⑤ 的系数；含公司固定效应的先反复剔除单例、再在剔除后的样本内标准化，与 src.ols 的结果直接比较。
  七  设定⑥ = 改动前 contemporaneous.csv 的完整版、设定③ = 改动前的简化版（系数、t、观测数，全精度抄录在 OLD_CONTEMP）。
  八  固定效应解释力：一组固定效应 R² = 组均值加权方差 ÷ 总方差，两组用 numpy 最小二乘；参数个数、调整 R²、方差分解、COS_S 的 R² 相同。
  九  fe_r2.csv、fe_r2_decomp.csv 与改动前逐字节相同（文件 SHA-256 与改动前一致，即逐格相同）。

    python -m src.studies.category_divergence_cos_abvol.selfcheck
"""
import hashlib
import json
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import DAILY, OUTPUT_DIR

OUT = OUTPUT_DIR / 'studies' / 'category_divergence_cos_abvol' / 'hs300_full_v3'
TOL = 1e-9
MC = ['m_REV', 'm_COST', 'm_EXP', 'm_EARN', 'm_VAL']
BASE = ['LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']
MKT = ['LN_TURN_CUR', 'RET_SD_CUR', 'RET_CUR', 'ABS_RET_CUR']


# 改动前 contemporaneous.csv（被解释变量 AB_CUR、CD_S_B5）：full = 新设定⑥，simple = 新设定③；(系数, 公司聚类 t, 观测数)
OLD_CONTEMP = {6: (0.04560366758753186, 3.8371056878381444, 2521), 3: (0.03926214582342478, 3.307257342182904, 2522)}
# 改动前 fe_r2.csv、fe_r2_decomp.csv 的 SHA-256（这一步不改，输出应逐字节相同）
OLD_SHA256 = {'fe_r2.csv': '78059ca4d2b1542d03ba2916cdfcf56626b112e7a36df5d8f5194b4332863569',
              'fe_r2_decomp.csv': '851a54f0d87180a4313c0f8509365a27770624acc3c2de73ba6a04c077bc85b5'}
FE_SETS = {1: ['month'], 2: ['stock_code'], 3: ['month', 'stock_code'], 4: ['sw'], 5: ['month', 'sw']}


def fe_checks(P, out, res):
    """八 固定效应解释力：一组固定效应时 R² = 组均值（按观测加权）的方差 ÷ 总方差；两组时 numpy 虚拟变量矩阵直接最小二乘，
    参数个数用 matrix_rank；调整 R² 手算；方差分解表与 fe_r2.csv 一致；COS_S 作被解释变量时 R² 相同。"""
    F = pd.read_csv(out / 'fe_r2.csv', encoding='utf-8-sig')
    D = pd.read_csv(out / 'fe_r2_decomp.csv', encoding='utf-8-sig')
    for skey, col in (('B5', 'CD_S_B5'), ('B3', 'CD_S')):
        d0 = P[P[col].notna()]
        cnt = d0.groupby('stock_code').stock_code.transform('size')
        check(f'八 {skey} 只出现一个月的公司数', int((d0.stock_code.value_counts() == 1).sum()),
              F[(F['sample'] == skey) & (F.firms == 'all')].n_firms_single.iloc[0], res)
        for fkey, d in (('all', d0), ('min2', d0[cnt >= 2])):
            y = d[col].to_numpy(float)
            sst = ((y - y.mean()) ** 2).sum()
            r2s = {}
            for no, fes in FE_SETS.items():
                o = F[(F['sample'] == skey) & (F.firms == fkey) & (F.row == no)].iloc[0]
                if len(fes) == 1:
                    gm = d.groupby(fes[0])[col].transform('mean').to_numpy(float)
                    r2 = ((gm - y.mean()) ** 2).sum() / sst
                    k = d[fes[0]].nunique()
                else:
                    cols = [np.ones(len(d))]
                    for f in fes:
                        cols += [(d[f] == v).to_numpy(float) for v in sorted(d[f].unique())[1:]]
                    Xm = np.column_stack(cols)
                    b = np.linalg.lstsq(Xm, y, rcond=None)[0]
                    r2 = 1 - ((y - Xm @ b) ** 2).sum() / sst
                    k = np.linalg.matrix_rank(Xm)
                r2s[no] = r2
                n = len(y)
                check(f'八 {skey} {fkey} 第{no}行 R²（{"组均值方差 ÷ 总方差" if len(fes) == 1 else "numpy 虚拟变量最小二乘"}）', r2, o.r2, res)
                check(f'八 {skey} {fkey} 第{no}行 参数个数', k, o.n_params, res)
                check(f'八 {skey} {fkey} 第{no}行 调整 R²', 1 - (1 - r2) * (n - 1) / (n - k), o.adj_r2, res)
                check(f'八 {skey} {fkey} 第{no}行 观测数', n, o.n, res)
            q = D[(D['sample'] == skey) & (D.firms == fkey)].iloc[0]
            fm = d.groupby('stock_code')[col].transform('mean').to_numpy(float)
            wv = ((y - fm) ** 2).sum() / sst
            check(f'八 {skey} {fkey} 公司内方差占比（Σ(y − 公司均值)² ÷ 总平方和）', wv, q.share_within_firm, res)
            check(f'八 {skey} {fkey} 公司固定效应增量 R²（第3行 − 第1行）', r2s[3] - r2s[1], q.incr_firm_given_month, res)
            check(f'八 {skey} {fkey} 月份固定效应增量 R²（第3行 − 第2行）', r2s[3] - r2s[2], q.incr_month_given_firm, res)
            if fkey == 'all':
                c = 1 - y  # COS_S（或其至少 5 份版本）= 1 − 余弦分歧度
                cm = pd.Series(c, index=d.index).groupby(d.month).transform('mean').to_numpy(float)
                check(f'八 {skey} 以平均余弦相似度为被解释变量时月份固定效应 R² 相同', ((cm - c.mean()) ** 2).sum() / ((c - c.mean()) ** 2).sum(),
                      r2s[1], res)


def check(name, a, b, res, tol=TOL):
    a, b = (np.nan if v is None else float(v) for v in (a, b))
    ok = (np.isnan(a) and np.isnan(b)) or (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(b)))
    res.append(dict(item=name, mine=a, output=b, ok=bool(ok)))


def cos_loop(vecs):
    """vecs：列表的列表；逐对循环算余弦相似度的均值。"""
    s, k = 0.0, 0
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            a, b = vecs[i], vecs[j]
            dot = sum(x * y for x, y in zip(a, b))
            s += dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))
            k += 1
    return s / k


def add_months(m, k):
    y, mm = int(m[:4]), int(m[5:7])
    t = y * 12 + (mm - 1) + k
    return f'{t // 12:04d}-{t % 12 + 1:02d}'


def window_money(rows, m0, m1):
    """rows：一只股票的 (date, money, ok) 列表；m0..m1 月（含）的有效日数和有效日日均成交额。"""
    a, b = m0.replace('-', '') + '01', m1.replace('-', '') + '31'
    v = [money for d, money, ok in rows if a <= d <= b and ok]
    return len(v), (sum(v) / len(v) if v else np.nan)


def drop_singletons(s, fe):
    """反复剔除只出现一次的固定效应组（同 src.ols 的做法，这里独立实现）。"""
    while True:
        bad = np.zeros(len(s), bool)
        for f in fe:
            bad |= (s.groupby(f)[f].transform('size') == 1).to_numpy()
        if not bad.any():
            return s
        s = s[~bad]


def lstsq_coef(d, y, x, ctrl, fe):
    """numpy 虚拟变量矩阵直接最小二乘；含公司固定效应时先剔除单例，再在剔除后的样本内标准化 x。返回 (系数, 剔除后观测数, 剔除前观测数)。"""
    s0 = d[[y, x] + ctrl + fe].dropna().copy()
    s = drop_singletons(s0, fe) if 'stock_code' in fe else s0
    s = s.copy()
    s[x] = (s[x] - s[x].mean()) / s[x].std(ddof=1)
    cols = [np.ones(len(s)), s[x].to_numpy(float)] + [s[c].to_numpy(float) for c in ctrl]
    for f in fe:
        lv = sorted(s[f].unique())
        cols += [(s[f] == v).to_numpy(float) for v in lv[1:]]
    b = np.linalg.lstsq(np.column_stack(cols), s[y].to_numpy(float), rcond=None)[0]
    return float(b[1]), len(s), len(s0)


def main(out=OUT):
    sample_ver = out.name
    MON = OUTPUT_DIR / 'studies' / 'category_divergence_monthly' / sample_ver
    res = []
    P = pd.read_parquet(out / 'panel.parquet')
    # 一 逐对循环重算
    S = pd.read_parquet(MON / 'stock_selected.parquet')
    S = S[S.variant == 'S']
    hand = {}
    for (c, m), g in S.groupby(['stock_code', 'month']):
        vecs = [[float(v) for v in r] for r in g[MC].itertuples(index=False) if sum(r) >= 1]
        if len(vecs) < 3:
            hand[(c, m)] = (len(vecs), np.nan, np.nan, np.nan)
            continue
        cc = cos_loop(vecs)
        cs = cos_loop([[x / sum(v) for x in v] for v in vecs])
        hand[(c, m)] = (len(vecs), cc, 1 - cc, 1 - cs)
    H = pd.DataFrame([dict(stock_code=k[0], month=k[1], n=v[0], cos=v[1], cd=v[2], cd_share=v[3]) for k, v in hand.items()])
    j = P.merge(H, on=['stock_code', 'month'], how='left')
    a, b = j.cd.to_numpy(float), j.CD_S.to_numpy(float)
    bad = int((~(np.isclose(a, b, rtol=0, atol=1e-12) | (np.isnan(a) & np.isnan(b)))).sum())
    check('一 逐对循环重算 CD_S 与 panel 相差 > 1e-12 的格数', bad, 0, res)
    check('一 逐对循环重算 CD_S 与 panel 的最大绝对差（≤ 1e-12）', float(np.nanmax(np.abs(a - b))), 0.0, res, tol=1e-12)
    check('一 逐对循环的图非空研报数与 panel 的 n_cd 不一致的行数', int((j.n != j.n_cd).sum()), 0, res)
    rng = np.random.default_rng(20241231)
    for i in sorted(rng.choice(len(j), 10, replace=False)):
        r = j.iloc[i]
        check(f'一 {r.stock_code} {r.month} CD_S（逐对循环，{int(r.n)} 份）', r.cd, r.CD_S, res, tol=1e-12)
    a5 = np.where(j.n >= 5, j.cd, np.nan)
    b5 = j.CD_S_B5.to_numpy(float)
    bad5 = int((~(np.isclose(a5, b5, rtol=0, atol=1e-12) | (np.isnan(a5) & np.isnan(b5)))).sum())
    check('一 逐对循环重算 CD_S_B5（图非空研报 ≥ 5 份）与 panel 相差 > 1e-12 或有无定义不同的格数', bad5, 0, res)
    # 二 有定义的公司月
    hd = set(H.loc[H.cd.notna(), ['stock_code', 'month']].itertuples(index=False, name=None))
    jd = set(P.loc[P.JS_S.notna(), ['stock_code', 'month']].itertuples(index=False, name=None))
    check('二 手算 CD_S 有定义的公司月个数（全部入选研报表）', len(hd), 2962, res)
    check('二 手算 CD_S_B5 有定义（≥ 5 份）的公司月个数（主样本）', int((H.cd.notna() & (H.n >= 5)).sum()), 2522, res)
    check('二 panel 的 in_main ≠ CD_S_B5 有定义的行数', int((P.in_main != P.CD_S_B5.notna()).sum()), 0, res)
    check('二 手算 CD_S 有定义与 JS_S 有定义的公司月对称差个数', len(hd ^ jd), 0, res)
    check('二 panel 中 CD_S 有定义 ≠ JS_S 有定义的行数', int((P.CD_S.notna() != P.JS_S.notna()).sum()), 0, res)
    check('二 panel 中 CD_S_B5 有定义 ≠ JS_S_B5 有定义的行数', int((P.CD_S_B5.notna() != P.JS_S_B5.notna()).sum()), 0, res)
    check('二 CD_S_B5 有定义处与 CD_S 不等的格数', int((P.CD_S_B5.notna() & (P.CD_S_B5 != P.CD_S)).sum()), 0, res)
    check('二 COS_S + CD_S 与 1 的最大绝对差', float((P.COS_S + P.CD_S - 1).abs().max()), 0.0, res, tol=1e-12)
    # 三 数量版与比例版
    check('三 逐对循环：数量版与比例版 CD 的最大绝对差（应在 1e-12 量级）', float(np.nanmax(np.abs(H.cd - H.cd_share))), 0.0, res, tol=1e-12)
    check('三 panel：CD_S 与 CD_S_SHARE 的最大绝对差（应在 1e-12 量级）', float((P.CD_S - P.CD_S_SHARE).abs().max()), 0.0, res, tol=1e-12)
    # 四 上月异常成交额 AB_PREV：从原始日行情手算
    rng2 = np.random.default_rng(20241130)
    pick = set()
    for m in ('2024-01', '2024-02', '2024-06', '2024-10', '2024-12'):
        g = P.index[P.month == m]
        pick.update(rng2.choice(g, 2, replace=False).tolist())
    pick.update(P.index[P.n_PREV < 10].tolist())  # 月 t−1 有效日少的（AB_PREV 仍有定义）
    pick = sorted(pick)
    codes = sorted(set(P.loc[pick, 'code']))
    t = pq.read_table(DAILY, columns=['date', 'code', 'close', 'volume', 'money', 'is_suspended', 'mkcap'],
                      filters=[('code', 'in', codes), ('date', '>=', '20221201'), ('date', '<=', '20241231')]).to_pandas()
    drows = {}
    for c, g in t.sort_values('date').groupby('code'):
        drows[c] = [(d, float(mo) if mo == mo else 0.0, (not bool(su)) and cl > 0 and mk == mk and mk > 0 and mo > 0 and vo > 0)
                    for d, cl, vo, mo, su, mk in zip(g.date, g.close, g.volume, g.money, g.is_suspended, g.mkcap)]
    for i in pick:
        r = P.loc[i]
        n1, m1 = window_money(drows[r.code], add_months(r.month, -1), add_months(r.month, -1))
        n12, m12 = window_money(drows[r.code], add_months(r.month, -13), add_months(r.month, -2))
        ab = float(np.log(m1 / m12)) if n1 >= 1 and n12 >= 60 else np.nan
        check(f'四 {r.code} {r.month} 月 t−1 有效日数 n_PREV（日行情手算）', n1, r.n_PREV, res)
        check(f'四 {r.code} {r.month} t−13 至 t−2 有效日数 n_P12LL（日行情手算）', n12, r.n_P12LL, res)
        check(f'四 {r.code} {r.month} AB_PREV（日行情手算）', ab, r.AB_PREV, res)
    Q = P[['stock_code', 'month', 'AB_CUR']].copy()
    Q['month'] = [add_months(m, 1) for m in Q.month]
    jj = P[['stock_code', 'month', 'AB_PREV']].merge(Q, on=['stock_code', 'month'], how='inner')
    check('四 同一公司 t−1 月也在面板时 AB_PREV(t) ≠ 该行 AB_CUR 的格数', int((~np.isclose(jj.AB_PREV, jj.AB_CUR, rtol=1e-12, atol=0, equal_nan=True)).sum()), 0, res)
    check('四 可比对的公司月对数（> 0）', int(len(jj) > 0), 1, res)
    # 五 一致性
    reg = pd.read_csv(out / 'reg.csv', encoding='utf-8-sig')
    rob = pd.read_csv(out / 'robust.csv', encoding='utf-8-sig')
    cmp = pd.read_csv(out / 'compare_js.csv', encoding='utf-8-sig')
    r5 = reg[reg.spec == 5].iloc[0]
    for k in ('coef', 't', 'n'):
        check(f'五 robust.csv 第 1 行 {k} = reg.csv 设定⑤', rob[rob.no == 1][k].iloc[0], r5[k], res)
    for no in (3, 5):
        for k in ('coef', 't', 'n'):
            check(f'五 compare_js.csv CD_S_B5 设定{no} {k} = reg.csv', cmp[(cmp.x == 'CD_S_B5') & (cmp.spec == no)][k].iloc[0],
                  reg[reg.spec == no][k].iloc[0], res)
    check('五 robust.csv 行数（11）', len(rob), 11, res)
    check('五 robust.csv 不是设定⑤口径（固定效应 ≠ 公司+月份）的行数', int((rob.fe != '公司+月份').sum()), 0, res)
    # 六 回归手算（被解释变量 AB_CUR）
    P5 = P[P.CD_S_B5.notna()]
    for no, ctrl, fe in ((1, [], ['month']), (3, BASE, ['month', 'sw']), (5, BASE, ['stock_code', 'month'])):
        b, n, n0 = lstsq_coef(P5, 'AB_CUR', 'CD_S_B5', ctrl, fe)
        a = reg[reg.spec == no].iloc[0]
        check(f'六 CD_S_B5 设定{no}：numpy 虚拟变量最小二乘 vs reg.csv 系数', b, a.coef, res, tol=1e-8)
        check(f'六 CD_S_B5 设定{no}：观测数（剔除单例后）', n, a.n, res)
        check(f'六 CD_S_B5 设定{no}：剔除单例前观测数 = n + n_singletons', n0, a.n + a.n_singletons, res)
    fe5 = ['stock_code', 'month']
    for row, d, y, x, ctrl in ((2, P, 'AB_CUR', 'CD_S', BASE), (7, P5, 'AB_CUR', 'CD_S_B5', []), (10, P5, 'AB_CUR', 'CD_S_B5', BASE + ['AB_PREV']),
                               (11, P5, 'AB_NEXT', 'CD_S_B5', BASE)):
        b, n, _ = lstsq_coef(d, y, x, ctrl, fe5)
        a = rob[rob.no == row].iloc[0]
        check(f'六 稳健性第 {row} 行 {a.case}：numpy 最小二乘 vs robust.csv 系数', b, a.coef, res, tol=1e-8)
        check(f'六 稳健性第 {row} 行 {a.case}：观测数（剔除单例后）', n, a.n, res)
    for no, ctrl, fe in ((3, BASE, ['month', 'sw']), (5, BASE, fe5)):
        b, n, _ = lstsq_coef(P5, 'AB_CUR', 'JS_S_B5', ctrl, fe)
        a = cmp[(cmp.x == 'JS_S_B5') & (cmp.spec == no)].iloc[0]
        check(f'六 JS_S_B5 设定{no}：numpy 最小二乘 vs compare_js.csv 系数', b, a.coef, res, tol=1e-8)
    # 七 设定⑥ / ③ = 改动前 contemporaneous.csv 的完整版 / 简化版
    for no, (c0, t0, n0) in OLD_CONTEMP.items():
        a = reg[reg.spec == no].iloc[0]
        lab = '完整版' if no == 6 else '简化版'
        check(f'七 设定{no} 系数 = 改动前 contemporaneous.csv {lab}', a.coef, c0, res)
        check(f'七 设定{no} t = 改动前 contemporaneous.csv {lab}', a.t, t0, res)
        check(f'七 设定{no} 观测数 = 改动前 contemporaneous.csv {lab}', a.n, n0, res)

    fe_checks(P, out, res)
    # 九 fe_r2.csv、fe_r2_decomp.csv 与改动前逐字节相同
    for f, h in OLD_SHA256.items():
        check(f'九 {f} 与改动前逐字节相同（SHA-256 一致 = 1）', int(hashlib.sha256((out / f).read_bytes()).hexdigest() == h), 1, res)

    df = pd.DataFrame(res)
    bad = df[~df.ok]
    print(f'自检 {len(df)} 项，不一致 {len(bad)} 项')
    if len(bad):
        print(bad.to_string())
    df.to_csv(out / 'selfcheck.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    p = out / 'manifest.json'
    m = json.loads(p.read_text(encoding='utf-8'))
    m['selfcheck'] = dict(n_checks=len(df), n_mismatch=len(bad), mismatches=bad.to_dict('records'), file='selfcheck.csv',
                          count_vs_share_max_abs_diff_loop=float(np.nanmax(np.abs(H.cd - H.cd_share))))
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')
    return df


if __name__ == '__main__':
    from src.studies.category_divergence_cos_abvol import docs
    main()
    docs.write_readme(OUT)
