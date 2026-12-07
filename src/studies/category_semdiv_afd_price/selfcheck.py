"""category_semdiv_afd_price 的独立自检（pipeline.run 最后调用，结果写 selfcheck.csv；也可单独运行）。

不 import 本研究的 pipeline，也不调用 src.ols 或任何上游研究的计算函数；只读输出文件（panel.parquet、reg.csv、reg_terms.csv）、上游
category_semdiv_monthly 的 panel.parquet / reg.csv / reg_terms.csv 和原始日行情，用 numpy / pandas 重算：
  一  面板：上游列原样保留；P_t 用 merge_asof 从日行情重取（不复权价 = close ÷ adj_factor），取价日 = MKCAP_DATE、当日总市值 = MKCAP；
      P_{t+1} 与下一月的 P_t 一致；价格为正、无缺失；不复权价是 0.01 元的整数倍；总股本量级合理；
  二  SDP × P_t / |m| 还原未缩尾的 AFD（SDP_T1、SDP_ALL 同理）；样本条件；缩尾分位用 numpy 重算；对数变量逐格重算与恒等；股本变动标记重算；
  三  基准 AFD 回归与 category_semdiv_monthly 的 reg.csv 主回归（group == 'main'）、reg_terms 逐格相同；
  四  对数分解的系数恒等式 β(LN_AFD) = β(LN_S) − β(LN_ABSM) = β(LN_SDP) − β(LN_MP)（同一样本、同一设定）；
  五  盈利与业绩类全部回归用 numpy 自写 OLS（固定效应哑变量、反复剔除单例、公司聚类 CR1）重算系数、t、观测数、聚类数；不可估计的行确实样本不足。

    python -m src.studies.category_semdiv_afd_price.selfcheck
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CLS = ['REV', 'COST', 'EXP', 'EARN', 'VAL']
HS = ['H1', 'H2']
FES = {2: ['month'], 3: ['month', 'sw'], 4: ['stock_code', 'month']}
CTRL_G = ['LN_MKCAP', 'LN_K', 'LN_NF', 'AGE']


def cn(g, c):
    return f'DIV_{c}_{g[4:]}' if g.startswith('DIV_K') else f'{g}_{c}'


def same(a, b, tol=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= tol * np.maximum(1.0, np.abs(b)))
    d = np.abs(a - b)
    return ok, (float(np.nanmax(d)) if np.isfinite(d).any() else 0.0)


def my_winsor(s, p=0.01):
    v = s.to_numpy(float)
    ok = np.isfinite(v)
    lo, hi = np.quantile(v[ok], [p, 1 - p])  # numpy 默认线性插值，与 pandas quantile 相同
    return np.where(ok, np.clip(v, lo, hi), np.nan), lo, hi


def drop_single(d, fe):
    while len(d):
        bad = np.zeros(len(d), dtype=bool)
        for f in fe:
            bad |= d.groupby(f)[f].transform('size').to_numpy() == 1
        if not bad.any():
            break
        d = d[~bad]
    return d


def my_ols(G, y, x, ctrl, fe):
    """y ~ 常数 + 标准化 x（ddof = 1）+ ctrl + 各固定效应哑变量（去掉第一组），公司聚类 CR1（G/(G−1)·(n−1)/(n−k)，k = 设计矩阵的秩）。
    返回 (系数, t, n, 聚类数)；样本不足返回 None。"""
    d = G[list(dict.fromkeys([y, x] + ctrl + fe + ['stock_code']))].dropna()
    d = drop_single(d, fe)
    if len(d) < 1 + len(ctrl) + 5 or d[x].std(ddof=1) == 0 or d.stock_code.nunique() < 2:
        return None
    z = (d[x] - d[x].mean()) / d[x].std(ddof=1)
    cols = [np.ones(len(d)), z.to_numpy(float)] + [d[c].to_numpy(float) for c in ctrl]
    for f in fe:
        codes, _ = pd.factorize(d[f].astype(str), sort=True)
        D = np.zeros((len(d), codes.max() + 1))
        D[np.arange(len(d)), codes] = 1
        cols.append(D[:, 1:])
    X = np.column_stack(cols)
    n, k = len(d), int(np.linalg.matrix_rank(X))
    if n <= k:
        return None
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ d[y].to_numpy(float)
    e = d[y].to_numpy(float) - X @ b
    cl = pd.factorize(d.stock_code)[0]
    g = cl.max() + 1
    S = np.zeros((g, X.shape[1]))
    np.add.at(S, cl, X * e[:, None])
    Vm = XtX_inv @ (S.T @ S) @ XtX_inv * g / (g - 1) * (n - 1) / (n - k)
    return b[1], b[1] / np.sqrt(Vm[1, 1]), n, g


def run_checks(out, sample='hs300_full', version='v3'):
    from src.config import DAILY, study_dir
    rows = []

    def chk(item, ok, detail=''):
        rows.append(dict(item=item, ok=bool(ok), detail=str(detail)))
        print(f'  自检 {"通过" if ok else "不通过"}：{item}（{detail}）')

    P = pd.read_parquet(out / 'panel.parquet')
    reg = pd.read_csv(out / 'reg.csv', encoding='utf-8-sig')
    terms = pd.read_csv(out / 'reg_terms.csv', encoding='utf-8-sig')
    ud = study_dir('category_semdiv_monthly', sample, version)
    U = pd.read_parquet(ud / 'panel.parquet')
    Ur = pd.read_csv(ud / 'reg.csv', encoding='utf-8-sig')
    Ut = pd.read_csv(ud / 'reg_terms.csv', encoding='utf-8-sig')

    # 一 面板与价格
    ok = len(P) == len(U) == 3912 and (P[['code', 'stock_code', 'month']].to_numpy() == U[['code', 'stock_code', 'month']].to_numpy()).all()
    nb = 0
    for c in U.columns:
        if pd.api.types.is_numeric_dtype(U[c]) and not pd.api.types.is_bool_dtype(U[c]):
            nb += int((~same(P[c], U[c], 0)[0]).sum())
        else:
            nb += int(((P[c].isna() != U[c].isna()) | (U[c].notna() & (P[c].astype(str) != U[c].astype(str)))).sum())
    chk('一 面板 3912 行、公司月及顺序与上游相同，上游全部列原样保留（逐格相同）', ok and nb == 0, f'{len(U.columns)} 列，不同的格 {nb}')

    codes = sorted(P.code.unique())
    d = pq.read_table(DAILY, columns=['date', 'code', 'close', 'is_suspended', 'mkcap', 'adj_factor'],
                      filters=[('code', 'in', codes), ('date', '>=', '20231001'), ('date', '<=', '20250131')]).to_pandas()
    d = d[(~d.is_suspended) & (d.close > 0) & (d.mkcap > 0)].copy()
    d['px'] = d.close / d.adj_factor
    d['dt'] = pd.to_datetime(d.date, format='%Y%m%d')
    d = d.sort_values('dt')

    def asof(month_col, suffix):
        k = P[['code', month_col]].copy()
        k['dt'] = pd.PeriodIndex(k[month_col], freq='M').end_time.normalize()
        k['_i'] = np.arange(len(k))
        m = pd.merge_asof(k.sort_values('dt'), d[['code', 'dt', 'date', 'px', 'mkcap']], on='dt', by='code', direction='backward')
        return m.sort_values('_i').reset_index(drop=True).add_suffix(suffix)

    a0, a1 = asof('month', '_t'), asof('month_t1', '_t1')
    has = P.MKCAP.notna()
    okp = same(a0.px_t, P.P_T, 1e-12)[0].all() and same(a1.px_t1, P.P_T1, 1e-12)[0].all()
    okd = (a0.date_t[has].to_numpy() == P.MKCAP_DATE[has].to_numpy()).all() and (P.P_T_DATE[has] == P.MKCAP_DATE[has]).all()
    okm = same(a0.mkcap_t[has], P.MKCAP[has], 1e-12)[0].all()
    chk('一 P_t、P_{t+1} 用 merge_asof 从日行情（close ÷ adj_factor，未停牌）独立重取逐格一致；P_t 取价日 = MKCAP_DATE，当日总市值 = MKCAP',
        okp and okd and okm, f'MKCAP 有定义 {int(has.sum())} 个；价格一致 {okp}、日期一致 {okd}、市值一致 {okm}')
    npos = int((P.P_T > 0).sum())
    chk('一 P_t、P_{t+1} 全部为正、无缺失（3912 个公司月）', npos == 3912 and int((P.P_T1 > 0).sum()) == 3912 and P.MKCAP.notna().all(),
        f'P_t > 0 {npos}，P_t+1 > 0 {int((P.P_T1 > 0).sum())}，缺失 {int(P.P_T.isna().sum())} / {int(P.P_T1.isna().sum())}')
    nx = P.assign(_k=P.month).merge(P[['code', 'month', 'P_T', 'P_T_DATE']].rename(columns={'month': 'month_t1', 'P_T': 'P_N', 'P_T_DATE': 'D_N'}),
                                    on=['code', 'month_t1'], how='left')
    mm = nx.P_N.notna()
    okn = (nx.loc[mm, 'P_T1_DATE'] == nx.loc[mm, 'D_N']).all() and same(nx.loc[mm, 'P_T1'], nx.loc[mm, 'P_N'], 0)[0].all()
    chk('一 月 1–11 的 P_{t+1} 与其取价日 = 下一个月份行的 P_t 与取价日', okn and int(mm.sum()) == 326 * 11, f'{int(mm.sum())} 个公司月')
    # 日行情的 close、adj_factor 有浮点舍入（最高价约 1700 元时相对误差 1e−7 量级 ≈ 0.02 分以内），容差取 0.01 分；对照：后复权 close 本身在 0.01 分容差下落在整分上的比例
    frac = np.abs(P.P_T * 100 - np.round(P.P_T * 100))
    cl = d.merge(P[['code', 'P_T_DATE']].rename(columns={'P_T_DATE': 'date'}), on=['code', 'date']).close
    on_tick_adj = float((np.abs(cl * 100 - np.round(cl * 100)) < 0.01).mean())
    sh = P.MKCAP / P.P_T
    chk('一 P_t 是不复权每股价格：都是 0.01 元的整数倍（偏离 < 0.01 分），隐含总股本 = 总市值 ÷ P_t 在 1 亿至 5000 亿股之间',
        (frac < 0.01).all() and sh.between(1e8, 5e11).all(),
        f'最大偏离 {frac.max():.2e} 分（对照：后复权 close 落在整分上的比例 {on_tick_adj:.1%}）；总股本中位数 {sh.median() / 1e8:.1f} 亿股，'
        f'最小 {sh.min() / 1e8:.2f} 亿股，最大 {sh.max() / 1e8:.0f} 亿股；P_t 中位数 {P.P_T.median():.2f} 元，[{P.P_T.min():.2f}, {P.P_T.max():.2f}]')

    # 二 新变量
    det, ok2 = [], True
    for h in HS:
        s, m, n, a = P[f'SDF_{h}_NEXT'], P[f'MEAN_{h}_NEXT'], P[f'N_{h}_NEXT'], P[f'AFD_{h}_NEXT']
        base = a.notna()
        ok_set = (P[f'SDP_{h}_NEXT'].notna() == base).all() and (P[f'SDPT1_{h}_NEXT'].notna() == base).all() and \
                 (P[f'SDPALL_{h}_NEXT'].notna() == ((n >= 2) & s.notna())).all() and (base == ((n >= 2) & (m.abs() >= 0.10))).all()
        r1 = same(P[f'SDP_{h}_NEXT'] * P.P_T / m.abs(), a, 1e-12)
        r2 = same(P[f'SDPT1_{h}_NEXT'] * P.P_T1 / m.abs(), a, 1e-12)
        r3 = same((P[f'SDPALL_{h}_NEXT'] * P.P_T / m.abs()).where(base), a, 1e-12)
        ok2 &= bool(ok_set and r1[0].all() and r2[0].all() and r3[0].all())
        det.append(f'{h}：样本条件 {ok_set}，最大差 SDP {r1[1]:.1e}、SDP_T1 {r2[1]:.1e}、SDP_ALL {r3[1]:.1e}')
    chk('二 SDP × P_t / |m|、SDP_T1 × P_{t+1} / |m|、SDP_ALL × P_t / |m|（AFD 样本内）还原未缩尾的 AFD；SDP、SDP_T1 与 AFD 同样本，SDP_ALL 只要求 N ≥ 2',
        ok2, '；'.join(det))
    det, ok3 = [], True
    for h in HS:
        for v in ('SDP', 'SDPT1', 'SDPALL'):
            w, lo, hi = my_winsor(P[f'{v}_{h}_NEXT'])
            o = same(w, P[f'{v}_{h}_NEXT_W'], 1e-12)[0].all()
            ok3 &= bool(o)
            det.append(f'{v}_{h} [{lo:.4f}, {hi:.4f}]')
    chk('二 SDP、SDP_T1、SDP_ALL 的 1%/99% 缩尾用 numpy 分位数重算一致', ok3, '；'.join(det))
    det, ok4 = [], True
    for h in HS:
        s, m = P[f'SDF_{h}_NEXT'], P[f'MEAN_{h}_NEXT']
        pos = P[f'AFD_{h}_NEXT'].notna() & (s > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            exp = {'LOG_AFD': np.log(s / m.abs()), 'LOG_S': np.log(s), 'LOG_ABSM': np.log(m.abs()), 'LOG_SDP': np.log(s / P.P_T),
                   'LOG_MP': np.log(m.abs() / P.P_T)}
        for k, v in exp.items():
            ok4 &= bool(same(v.where(pos), P[f'{k}_{h}_NEXT'], 1e-12)[0].all())
        i1 = same(P[f'LOG_S_{h}_NEXT'] - P[f'LOG_ABSM_{h}_NEXT'], P[f'LOG_AFD_{h}_NEXT'], 1e-10)
        i2 = same(P[f'LOG_SDP_{h}_NEXT'] - P[f'LOG_MP_{h}_NEXT'], P[f'LOG_AFD_{h}_NEXT'], 1e-10)
        ok4 &= bool(i1[0].all() and i2[0].all())
        nz = int((P[f'AFD_{h}_NEXT'].notna() & (s == 0)).sum())
        det.append(f'{h}：样本 {int(pos.sum())}（s = 0 {nz} 个），恒等最大差 {i1[1]:.1e} / {i2[1]:.1e}')
    chk('二 对数变量逐格重算一致（样本 = AFD 有定义且 s > 0），且 LN_AFD = LN_S − LN_ABSM = LN_SDP − LN_MP 逐格成立', ok4, '；'.join(det))
    # 股本变动标记
    d['sh'] = d.mkcap / d.px
    by = {c: (g.date.to_numpy(), g.sh.to_numpy()) for c, g in d.sort_values(['code', 'date']).groupby('code')}
    fa, fb = [], []
    for code, d0, d1, m1 in zip(P.code, P.P_T_DATE, P.P_T1_DATE, P.month_t1):
        dt, shv = by[code]
        w = (dt >= d0) & (dt <= d1)
        fa.append(shv[w].max() / shv[w].min() - 1 > 0.05)
        e1 = pd.Period(m1, 'M').end_time.normalize()
        w = (dt > (e1 - pd.Timedelta(days=105)).strftime('%Y%m%d')) & (dt <= e1.strftime('%Y%m%d'))
        fb.append(shv[w].max() / shv[w].min() - 1 > 0.05)
    fa, fb = np.array(fa), np.array(fb)
    oks = (fa == P.SHR_A.to_numpy()).all() and (fb == P.SHR_B.to_numpy()).all() and ((fa | fb) == P.SHR_FLAG.to_numpy()).all()
    chk('二 股本变动标记（[P_t 日, P_{t+1} 日] 与 (月 t+1 月末 − 105 天, 月 t+1 月末] 内总股本 max/min − 1 > 5%）重算一致', oks,
        f'SHR_A {int(fa.sum())}、SHR_B {int(fb.sum())}、合并 {int((fa | fb).sum())}')

    # 三 基准与上游
    ur = Ur[(Ur.group == 'main') & Ur.y.isin(['AFD_H1_NEXT_W', 'AFD_H2_NEXT_W'])]
    br = reg[(reg.outcome == 'AFD') & (reg.case == 'main')]
    j = ur.merge(br, on=['cls', 'spec', 'y'], suffixes=('_u', ''), how='outer', validate='1:1', indicator=True)
    cols = ['coef', 'se', 't', 'p', 'n', 'n_firms', 'n_months', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd']
    bad = sum(int((~same(j[c], j[f'{c}_u'], 0)[0]).sum()) for c in cols)
    eb = int((j.estimable.astype(bool) != j.estimable_u.astype(bool)).sum())
    chk('三 基准 AFD 回归（五类 × H1 / H2 × 设定 2/3/4）与 category_semdiv_monthly 的 reg.csv 主回归逐格相同（差为 0）',
        (j._merge == 'both').all() and len(j) == 30 and bad == 0 and eb == 0, f'{len(j)} 个回归，不同的格 {bad}，可估计标记不同 {eb}')
    ut = Ut[(Ut.group == 'main') & Ut.y.isin(['AFD_H1_NEXT_W', 'AFD_H2_NEXT_W'])]
    bt = terms[(terms.outcome == 'AFD') & (terms.case == 'main')]
    jt = ut.merge(bt, on=['cls', 'spec', 'y', 'term'], suffixes=('_u', ''), how='outer', validate='1:1', indicator=True)
    tb = sum(int((~same(jt[c], jt[f'{c}_u'], 0)[0]).sum()) for c in ('coef', 'se', 't', 'p', 'n'))
    chk('三 基准 AFD 回归的全部控制变量系数（reg_terms）与上游逐格相同', (jt._merge == 'both').all() and tb == 0, f'{len(jt)} 行，不同的格 {tb}')
    e2 = br[(br.cls == 'EARN')].set_index(['y', 'spec']).coef.round(4).to_dict()
    chk('三 盈利与业绩类基准系数与已报告的数值一致（H1：−3.2843、−2.3400、−1.0116；H2：−1.7272、−1.1677、−0.2917）',
        [e2[('AFD_H1_NEXT_W', s)] for s in (2, 3, 4)] == [-3.2843, -2.34, -1.0116] and [e2[('AFD_H2_NEXT_W', s)] for s in (2, 3, 4)] == [-1.7272, -1.1677, -0.2917],
        str(e2))

    # 四 系数恒等式
    det, ok5, nn = [], True, 0
    for c in CLS:
        for h in HS:
            for no in FES:
                g = reg[(reg.cls == c) & (reg.horizon == h) & (reg.spec == no) & (reg.case == 'main')].set_index('outcome')
                ks = ['LN_AFD', 'LN_S', 'LN_ABSM', 'LN_SDP', 'LN_MP']
                est = g.loc[ks, 'estimable'].astype(bool)
                if not est.any():
                    continue
                if not est.all():
                    ok5 = False
                    det.append(f'{c} {h} {no} 部分可估计')
                    continue
                nn += 1
                b = g.coef
                d1 = b['LN_AFD'] - (b['LN_S'] - b['LN_ABSM'])
                d2 = b['LN_AFD'] - (b['LN_SDP'] - b['LN_MP'])
                same_n = g.loc[ks, 'n'].nunique() == 1
                if not (abs(d1) < 1e-9 and abs(d2) < 1e-9 and same_n):
                    ok5 = False
                    det.append(f'{c} {h} {no}: {d1:.2e} / {d2:.2e} / n 相同 {same_n}')
    chk('四 对数分解系数恒等式 β(LN_AFD) = β(LN_S) − β(LN_ABSM) = β(LN_SDP) − β(LN_MP)，五个回归观测数相同（全部可估计的类 × 期限 × 设定）',
        ok5, '；'.join(det) or f'{nn} 组全部成立（差 < 1e−9）')

    # 五 EARN 自写 OLS
    G = P.assign(**{g: P[cn(g, 'EARN')] for g in ['DIV_K3', 'LN_K', 'LN_NF', 'AGE']})
    bad, n, mb, mt = [], 0, 0.0, 0.0
    for _, r in reg[reg.cls == 'EARN'].iterrows():
        d0 = G
        if r.case == 'absm050':
            d0 = G[G[f'MEAN_{r.horizon}_NEXT'].abs() >= 0.50]
        elif r.case == 'drop_share':
            d0 = G[~G.SHR_FLAG.astype(bool)]
        ctrl = CTRL_G + ([r.add_term] if isinstance(r.add_term, str) and r.add_term else [])
        res = my_ols(d0, r.y, 'DIV_K3', ctrl, FES[int(r.spec)])
        n += 1
        if res is None:
            if r.estimable:
                bad.append(f'{r.outcome} {r.case} {r.horizon} {r.spec}: 自算不可估计')
            continue
        b0, t0, n0, g0 = res
        mb, mt = max(mb, abs(b0 - r.coef)), max(mt, abs(t0 - r.t))
        if not (r.estimable and abs(b0 - r.coef) < 1e-8 * max(1, abs(r.coef)) and abs(t0 - r.t) < 1e-6 and n0 == r.n and g0 == r.n_clusters):
            bad.append(f'{r.outcome} {r.case} {r.horizon} {r.spec}: {b0:.8f}/{t0:.6f}/{n0}/{g0} vs {r.coef:.8f}/{r.t:.6f}/{r.n}/{r.n_clusters}')
    chk(f'五 盈利与业绩类全部 {n} 个回归用 numpy 自写 OLS（哑变量、反复剔除单例、CR1）重算系数、t、观测数、聚类数一致', not bad,
        '；'.join(bad[:10]) or f'系数最大差 {mb:.1e}，t 最大差 {mt:.1e}')
    ne = reg[~reg.estimable.astype(bool)]
    wrong = []
    for _, r in ne.iterrows():
        Gc = P.assign(**{g: P[cn(g, r.cls)] for g in ['DIV_K3', 'LN_K', 'LN_NF', 'AGE']})
        if r.case == 'absm050':
            Gc = Gc[Gc[f'MEAN_{r.horizon}_NEXT'].abs() >= 0.50]
        elif r.case == 'drop_share':
            Gc = Gc[~Gc.SHR_FLAG.astype(bool)]
        ctrl = CTRL_G + ([r.add_term] if isinstance(r.add_term, str) and r.add_term else [])
        if my_ols(Gc, r.y, 'DIV_K3', ctrl, FES[int(r.spec)]) is not None or np.isfinite(r.coef) or not str(r.note).startswith('不可估计'):
            wrong.append(f'{r.cls} {r.outcome} {r.case} {r.horizon} {r.spec}')
    chk('五 不可估计的行（estimable = False）系数为空、写明原因，且自写 OLS 也判定样本不足', not wrong,
        f'不可估计 {len(ne)} 个，按类 {ne.groupby("cls").size().to_dict()}；' + ('；'.join(wrong[:10]) or '全部确认'))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    from src.config import study_dir
    o = study_dir('category_semdiv_afd_price', 'hs300_full', 'v3')
    c = run_checks(o)
    c.to_csv(o / 'selfcheck.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    print(f'{int(c.ok.sum())}/{len(c)} 通过')
