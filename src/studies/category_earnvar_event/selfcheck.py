"""category_earnvar_event 的独立自检（不 import 本研究和任何 category_divergence* 研究的计算代码，也不用 src.ols；只读原始研报表、上游事件面板和
本研究的输出，用另一种写法重算后逐格比对；主流程最后自动调用，也可单独运行）。

  一  上游：从上游面板带来的列与上游 panel.parquet 逐格一致；事件数、各类型事件数。
  二  入选研报与方差：逐篇研报用纯 Python 判断落在哪个事件的哪个窗口（datetime.date 算窗口），每家券商按 (日期, CREAT_TM, SEQ, report_id)
      （缺失排最前）取最大的一份；statistics.variance / fmean 重算全部事件、全部批次（主窗口、图非空、21 天、30 天）的篇数、各类均值和方差、
      控制变量、B2 / B3 版本、SD 和 ln(1 + VAR)。
  三  时点：主窗口和 30 天窗口的入选研报都不晚于 c、21 天窗口的不晚于 d − 2、都不早于各自下界；主窗口上界 = c < AFD 预测窗口起点 d − 8。
  四  回归：自己列出全部回归，numpy 建虚拟变量矩阵、反复剔除单例、解释变量在样本内标准化、numpy.linalg.lstsq，CR1 聚类标准误，
      与 reg.csv（核心变量）和 reg_terms.csv（全部系数）比对；两个门槛下 AFD_W 设定① 单列。
  五  样本步骤与 panel 的回归样本标记一致。

    python -m src.studies.category_earnvar_event.selfcheck
"""
import datetime as dt
import json
import math
import statistics
import sys

import mpmath
import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR

OUT = OUTPUT_DIR / 'studies' / 'category_earnvar_event' / 'hs300_full_v3'
UP = OUTPUT_DIR / 'studies' / 'category_divergence_cos_event' / 'hs300_full_v3' / 'panel.parquet'
REPORTS = OUTPUT_DIR / 'studies' / 'category_divergence_monthly' / 'hs300_full_v3' / 'reports.parquet'
TOL = 1e-9
TOL_REG = 1e-7
TOL_TERMS = 1e-6
CATS = {'EARN': 'm_EARN', 'REV': 'm_REV', 'COST': 'm_COST', 'EXP': 'm_EXP', 'VAL': 'm_VAL', 'M': 'm'}
BATCHES = {'': (-28, -9, False), '_NE': (-28, -9, True), '_W21': (-21, -2, False), '_W30': (-38, -9, False)}
YS = ['AFD_W', 'CAR_CAPM', 'CAR_FF3', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E']
UP_COLS = ['event_id', 'code', 'stock_code', 'etype', 'etype_order', 'd', 'c', 'w_lo', 'w_hi', 'is_annual', 'sw', 'mkcap', 'LN_MKCAP',
           'mkt_status', 'N_AFD', 'AFD', 'AFD_W', 'AFD_PRE_W', 'CAR_CAPM', 'CAR_FF3', 'VOL_E', 'IVOL_E', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E',
           'LN_VOL_PRE', 'LN_IVOL_PRE', 'CD_B5']


def D(s):
    return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))


class Res:
    def __init__(self):
        self.rows = []

    def add(self, item, expected, actual, ok, note=''):
        self.rows.append(dict(item=item, expected=expected, actual=actual, ok=bool(ok), note=note))

    def eq(self, item, expected, actual, note=''):
        self.add(item, expected, actual, expected == actual, note)

    def close(self, item, expected, actual, tol=TOL, note=''):
        a, b = float(expected), float(actual)
        ok = (np.isnan(a) and np.isnan(b)) or (np.isfinite(a) and np.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(a)))
        self.add(item, a, b, ok, note)

    def cells(self, item, mine, out, tol=TOL, note=''):
        a = np.asarray(pd.to_numeric(pd.Series(list(mine)), errors='coerce'), float)
        b = np.asarray(pd.to_numeric(pd.Series(list(out)), errors='coerce'), float)
        okv = (np.isnan(a) & np.isnan(b)) | (np.isfinite(a) & np.isfinite(b) & (np.abs(a - b) <= tol * np.maximum(1.0, np.abs(a))))
        bad = int((~okv).sum())
        self.add(f'{item}：不一致格数（共 {len(a)} 格，其中有值 {int(np.isfinite(a).sum())} 格）', 0, bad, bad == 0, note)


# ---------------------------------------------------------------- 一 上游
def check_upstream(P, R):
    U = pd.read_parquet(UP).set_index('event_id').reindex(P.event_id)
    R.eq('上游：事件数（上游 / 本研究）', 1168, len(P))
    R.eq('上游：本研究的事件编号与上游相同（差异个数）', 0, len(set(U.index) ^ set(P.event_id)))
    bad = []
    for c in UP_COLS[1:]:
        a, b = U[c].to_numpy(), P[c].to_numpy()
        if pd.api.types.is_numeric_dtype(U[c]) and not pd.api.types.is_bool_dtype(U[c]):
            same = (np.isnan(a.astype(float)) & np.isnan(b.astype(float))) | (a.astype(float) == b.astype(float))
        else:
            same = (pd.isna(U[c]).to_numpy() & pd.isna(P[c]).to_numpy()) | (a == b)
        if not same.all():
            bad.append(f'{c}（{int((~same).sum())} 格）')
    R.eq(f'上游：带来的 {len(UP_COLS) - 1} 列与上游 panel.parquet 逐格完全相同（不一致的列数）', 0, len(bad), '；'.join(bad))


# ---------------------------------------------------------------- 二 入选研报与方差
def recompute(x, P):
    by_code = {}
    for r in P.itertuples(index=False):
        by_code.setdefault(r.stock_code, []).append(r)
    best = {}
    for r in x.itertuples(index=False):
        ct = (0,) if pd.isna(r.CREAT_TM) else (1, pd.Timestamp(r.CREAT_TM).value)
        sq = (0,) if pd.isna(r.SEQ) else (1, float(r.SEQ))
        key = (r.date, ct, sq, r.report_id)
        dd = D(r.date)
        for e in by_code.get(r.stock_code, []):
            d0 = D(e.d)
            for suf, (a, b, _) in BATCHES.items():
                if d0 + dt.timedelta(days=a) <= dd <= d0 + dt.timedelta(days=b):
                    kk = (e.event_id, suf, r.broker)
                    if kk not in best or key > best[kk][0]:
                        best[kk] = (key, r)
    groups = {}
    for (eid, suf, _), (_, r) in best.items():
        groups.setdefault((eid, suf), []).append(r)
    tab = []
    for e in P.itertuples(index=False):
        rec = {}
        for suf, (a, b, ne) in BATCHES.items():
            rs = groups.get((e.event_id, suf), [])
            if ne:
                rs = [r for r in rs if r.m > 0]
            hi = D(e.d) + dt.timedelta(days=b)
            n = len(rs)
            rec[f'n{suf}'] = n
            rec[f'n_nonempty{suf}'] = sum(r.m > 0 for r in rs)
            rec[f'hi_ok{suf}'] = all(D(r.date) <= hi for r in rs)
            rec[f'lo_ok{suf}'] = all(D(r.date) >= D(e.d) + dt.timedelta(days=a) for r in rs)
            rec[f'hi_date{suf}'] = max((r.date for r in rs), default=None)
            for k, col in CATS.items():
                v = [float(getattr(r, col)) for r in rs]
                rec[f'MEAN_{k}{suf}'] = statistics.fmean(v) if n else np.nan
                rec[f'VAR_{k}{suf}'] = statistics.variance(v) if n >= 2 else np.nan
                for th, mn in (('B2', 2), ('B3', 3)):
                    rec[f'VAR_{k}{suf}_{th}'] = rec[f'VAR_{k}{suf}'] if n >= mn else np.nan
            rec[f'LN_NB{suf}'] = math.log(n) if n else np.nan
            rec[f'LN_UNITS{suf}'] = math.log(1 + statistics.fmean([r.m for r in rs])) if n else np.nan
            rec[f'AGE_MEAN{suf}'] = statistics.fmean([(hi - D(r.date)).days for r in rs]) if n else np.nan
        for th in ('B2', 'B3'):
            v = rec[f'VAR_EARN_{th}']
            rec[f'SD_EARN_{th}'] = math.sqrt(v) if v == v else np.nan
            rec[f'LNVAR_EARN_{th}'] = math.log(1 + v) if v == v else np.nan
        tab.append(rec)
    return pd.DataFrame(tab)


def check_vars(x, P, R):
    mine = recompute(x, P)
    flags = [c for c in mine.columns if c.startswith(('hi_ok', 'lo_ok', 'hi_date'))]
    for c in mine.columns:
        if c not in flags:
            R.cells(f'{c} 全部事件另一路径重算', mine[c], P[c], tol=1e-12)
    # 三 时点
    R.eq('时点：主窗口上界 win_hi = c 不满足的事件数', 0, int((P.win_hi != P.c).sum()))
    R.eq('时点：30 天窗口上界 win_hi_W30 = c 不满足的事件数', 0, int((P.win_hi_W30 != P.c).sum()))
    R.eq('时点：c < AFD 预测窗口起点 w_lo（主窗口在预测窗口之前）不满足的事件数', 0, int((P.c >= P.w_lo).sum()))
    for suf, lab in (('', '主窗口：入选研报晚于 c'), ('_W30', '30 天窗口：入选研报晚于 c'), ('_W21', '21 天窗口：入选研报晚于 d − 2')):
        R.eq(f'时点：{lab}的事件数（另一路径）', 0, int((~mine[f'hi_ok{suf}']).sum()))
        R.eq(f'时点：{suf or "主窗口"} 入选研报早于窗口下界的事件数（另一路径）', 0, int((~mine[f'lo_ok{suf}']).sum()))
    late = int((P.hi_date.notna() & (P.hi_date > P.c)).sum()) + int((P.hi_date_W30.notna() & (P.hi_date_W30 > P.c)).sum())
    R.eq('时点：panel 的 hi_date、hi_date_W30 晚于 c 的事件数', 0, late)
    R.add('时点：21 天窗口与 AFD 预测窗口重叠（设计如此，记录）：hi_date_W21 > c 的事件数', '记录',
          int((P.hi_date_W21.notna() & (P.hi_date_W21 > P.c)).sum()), True)
    for th, mn in (('B2', 2), ('B3', 3)):
        R.add(f'样本：主窗口入选研报 ≥ {mn} 篇的事件数（{th}；用户预先数过约 {280 if mn == 2 else 192} 个）', '记录',
              int((mine.n >= mn).sum()), True,
              '；'.join(f'{t} {int(((mine.n >= mn) & (P.etype == t).to_numpy()).sum())}' for t in ['年报', '年报和一季报合并', '一季报', '中报', '三季报']))
    return mine


# ---------------------------------------------------------------- 四 回归
def t_p(t, df):
    if not np.isfinite(t) or df < 1:
        return np.nan
    return float(mpmath.betainc(df / 2, 0.5, 0, df / (df + t * t), regularized=True))


def my_reg(d, y, x, ctrl, fe):
    s = d[list(dict.fromkeys([y, x] + ctrl + fe + ['stock_code']))].dropna()
    n0 = len(s)
    while True:
        keep = np.ones(len(s), bool)
        for f in fe:
            keep &= s[f].map(s[f].value_counts()).to_numpy() > 1
        if keep.all():
            break
        s = s[keep]
    xs = (s[x] - s[x].mean()) / s[x].std(ddof=1)
    cols = [np.ones(len(s)), xs.to_numpy(float)] + [s[c].to_numpy(float) for c in ctrl]
    for f in fe:
        for lv in sorted(s[f].astype(str).unique())[1:]:
            cols.append((s[f].astype(str) == lv).to_numpy(float))
    Xm = np.column_stack(cols)
    yv = s[y].to_numpy(float)
    b, *_ = np.linalg.lstsq(Xm, yv, rcond=None)
    e = yv - Xm @ b
    n, k = len(yv), int(np.linalg.matrix_rank(Xm))
    bread = np.linalg.pinv(Xm.T @ Xm)
    g = pd.factorize(s.stock_code)[0]
    G = g.max() + 1
    meat = np.zeros((Xm.shape[1], Xm.shape[1]))
    for j in range(G):
        u = Xm[g == j].T @ e[g == j]
        meat += np.outer(u, u)
    Vc = bread @ meat @ bread * G / (G - 1) * (n - 1) / (n - k)
    se = np.sqrt(np.diag(Vc))
    r2 = 1 - (e @ e) / ((yv - yv.mean()) @ (yv - yv.mean()))
    terms = {nm: dict(coef=b[i + 1], se=se[i + 1], t=b[i + 1] / se[i + 1], p=t_p(b[i + 1] / se[i + 1], G - 1)) for i, nm in enumerate([x] + ctrl)}
    return dict(n=n, G=G, n_single=n0 - n, r2=r2, adj_r2=1 - (1 - r2) * (n - 1) / (n - k), terms=terms)


def reg_list():
    specs = {1: (['etype'], False), 2: (['etype'], True), 3: (['etype', 'sw'], True), 4: (['stock_code', 'etype'], True)}

    def ctrl(suf=''):
        return ['LN_MKCAP', f'LN_NB{suf}', f'LN_UNITS{suf}', f'AGE_MEAN{suf}']
    out = []
    for th in ('B2', 'B3'):
        for yb in YS:
            for no, (fe, hc) in specs.items():
                out.append((th, 'main', no, yb, f'VAR_EARN_{th}', ctrl() if hc else [], fe, False))
            rob = [('add_mean', f'VAR_EARN_{th}', ctrl() + ['MEAN_EARN'], False), ('sd', f'SD_EARN_{th}', ctrl(), False),
                   ('lnvar', f'LNVAR_EARN_{th}', ctrl(), False), ('nonempty', f'VAR_EARN_NE_{th}', ctrl('_NE'), False),
                   ('w21', f'VAR_EARN_W21_{th}', ctrl('_W21'), False), ('w30', f'VAR_EARN_W30_{th}', ctrl('_W30'), False),
                   ('no_annual', f'VAR_EARN_{th}', ctrl(), True)]
            pre = {'AFD_W': 'AFD_PRE_W', 'LN_VOL_E': 'LN_VOL_PRE', 'LN_IVOL_E': 'LN_IVOL_PRE'}
            if yb in pre:
                rob.append(('add_pre', f'VAR_EARN_{th}', ctrl() + [pre[yb]], False))
            for key, x, c, drop in rob:
                for no in (3, 4):
                    out.append((th, key, no, yb, x, c, specs[no][0], drop))
            for k in ['REV', 'COST', 'EXP', 'VAL', 'M']:
                for no in (2, 3, 4):
                    out.append((th, f'cmp_{k}', no, yb, f'VAR_{k}_{th}', ctrl(), specs[no][0], False))
    return out


def check_regs(P, reg, terms, R):
    lst = reg_list()
    R.eq('回归：reg.csv 的回归个数 = 自己列出的个数', len(lst), len(reg))
    worst = dict(coef=0.0, se=0.0)
    n_bad_core = n_bad_terms = n_bad_meta = 0
    bad_terms = []
    for th, cs, no, y, x, ctrl, fe, drop in lst:
        r = reg[(reg.threshold == th) & (reg.case == cs) & (reg.spec == no) & (reg.y == y)]
        if len(r) != 1:
            n_bad_meta += 1
            continue
        r = r.iloc[0]
        n_bad_meta += not (r.x == x and r.controls_list == ('+'.join(ctrl) or '无') and r.fe_list == '+'.join(fe) and int(r.drop_annual) == int(drop))
        d = P[~P.etype.isin(['年报', '年报和一季报合并'])] if drop else P
        m = my_reg(d, y, x, ctrl, fe)
        c = m['terms'][x]
        ok = (m['n'] == r.n and m['G'] == r.n_clusters and m['n_single'] == r.n_singletons)
        for k, tol in (('coef', TOL_REG), ('se', TOL_REG), ('t', TOL_REG), ('p', 1e-6)):
            ok &= abs(c[k] - r[k]) / max(1.0, abs(c[k])) <= tol
        ok &= abs(m['r2'] - r.r2) <= TOL_REG and abs(m['adj_r2'] - r.adj_r2) <= TOL_REG
        n_bad_core += not ok
        if cs == 'main' and no == 1 and y == 'AFD_W':
            R.close(f'回归 {th} AFD_W 设定①：VAR 系数（numpy 直接重算）', c['coef'], r.coef, TOL_REG)
            R.close(f'回归 {th} AFD_W 设定①：VAR 聚类标准误', c['se'], r.se, TOL_REG)
            R.eq(f'回归 {th} AFD_W 设定①：观测数 / 聚类数 / 单例数', (int(m['n']), int(m['G']), int(m['n_single'])),
                 (int(r.n), int(r.n_clusters), int(r.n_singletons)))
        tt = terms[(terms.threshold == th) & (terms.case == cs) & (terms.spec == no) & (terms.y == y)].set_index('term')
        for nm, v in m['terms'].items():
            if nm not in tt.index:
                n_bad_terms += 1
                continue
            q = tt.loc[nm]
            rc = abs(v['coef'] - q.coef) / max(1.0, abs(v['coef']))
            rs = abs(v['se'] - q.se) / max(1.0, abs(v['se']))
            worst['coef'], worst['se'] = max(worst['coef'], rc), max(worst['se'], rs)
            if not (rc <= TOL_TERMS and rs <= TOL_TERMS):
                n_bad_terms += 1
                bad_terms.append(f'{th}/{cs}/{no}/{y}/{nm}: {rc:.2e}, {rs:.2e}')
        n_bad_terms += len(set(tt.index) - set(m['terms']))
    R.eq('回归：设定口径（x、控制变量、固定效应、是否去年报类）不一致的回归数', 0, n_bad_meta)
    R.eq(f'回归：全部 {len(lst)} 个回归的核心变量（系数、标准误、t、p、n、聚类数、单例数、R²、调整 R²）不一致的个数', 0, n_bad_core)
    R.eq('回归：reg_terms.csv 全部系数和标准误不一致的项数', 0, n_bad_terms,
         f'最大相对差：系数 {worst["coef"]:.2e}，标准误 {worst["se"]:.2e}' + ('；' + '；'.join(bad_terms[:20]) if bad_terms else ''))


# ---------------------------------------------------------------- 主程序
def main(out=None):
    out = OUT if out is None else out
    R = Res()
    P = pd.read_parquet(out / 'panel.parquet')
    reg = pd.read_csv(out / 'reg.csv', encoding='utf-8-sig')
    terms = pd.read_csv(out / 'reg_terms.csv', encoding='utf-8-sig')
    x = pd.read_parquet(REPORTS)
    R.eq('样本：研报篇数、公司数', (17748, 326), (len(x), x.stock_code.nunique()))
    R.eq('研报表：m = 五类之和（不满足的篇数）', 0, int((x.m != x[['m_REV', 'm_COST', 'm_EXP', 'm_EARN', 'm_VAL']].sum(axis=1)).sum()))
    check_upstream(P, R)
    check_vars(x, P, R)
    check_regs(P, reg, terms, R)
    st = pd.read_csv(out / 'sample_steps.csv', encoding='utf-8-sig')
    bad = 0
    for th in ('B2', 'B3'):
        for y in YS:
            for no in (1, 2, 3, 4):
                row = st[st.step == f'7 {th} {y} 设定{"①②③④"[no - 1]} 回归样本']
                n_reg = int(reg[(reg.threshold == th) & (reg.case == 'main') & (reg.spec == no) & (reg.y == y)].n.iloc[0])
                bad += not (int(row['合计'].iloc[0]) == n_reg == int(P[f'in_{th}_{y}_spec{no}'].sum()))
    R.eq('样本步骤：各门槛、各被解释变量、各设定的回归样本数 = reg.csv 的 n = panel 标记数（不一致个数）', 0, bad)
    df = pd.DataFrame(R.rows)
    df['expected'] = df.expected.astype(str)
    df['actual'] = df.actual.astype(str)
    df.to_csv(out / 'selfcheck.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    summ = dict(n_items=len(df), n_ok=int(df.ok.sum()), all_ok=bool(df.ok.all()), failed=df[~df.ok].item.tolist(),
                tolerance=dict(float=TOL, regression=TOL_REG, terms=TOL_TERMS, p_value=1e-6))
    mf = out / 'manifest.json'
    if mf.exists():
        man = json.loads(mf.read_text(encoding='utf-8'))
        man['selfcheck'] = summ
        mf.write_text(json.dumps(man, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'自检 {summ["n_ok"]}/{summ["n_items"]} 项一致' + ('' if summ['all_ok'] else f'；不一致：{summ["failed"]}'))
    return summ


if __name__ == '__main__':
    main()
    sys.exit(0)
