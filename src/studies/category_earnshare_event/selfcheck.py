"""category_earnshare_event 的独立自检（不 import 本研究和任何 category_divergence* 研究的计算代码，也不用 src.ols；只读原始研报表、上游事件面板和
本研究的输出，用另一种写法重算后逐格比对；主流程最后自动调用，也可单独运行）。回归重算用 category_earnvar_event.selfcheck 里的 numpy 实现
（my_reg：自己建虚拟变量矩阵、反复剔除单例、样本内标准化、numpy.linalg.lstsq、CR1 聚类标准误、mpmath 算 t 分布 p 值），它与主流程用的
src.ols.fit 是两条独立的路径。

  一  上游：从上游面板带来的列与上游 panel.parquet 逐格一致；事件数。
  二  入选研报与占比：逐篇研报用纯 Python 判断落在哪个事件的哪个批次（datetime.date 算日期界限），每家券商按 (日期, CREAT_TM, SEQ, report_id)
      （缺失排最前）取最大的一份；用 fractions.Fraction 精确算每篇占比，statistics.fmean / math.log 重算全部事件、全部批次
      （口径甲 全部 / _PREV / _105，口径乙 [d − 28, d − 9] / [d − 38, d − 9]）的入选篇数、图非空篇数、五类占比均值、汇总占比、存在比例、
      口径乙的控制变量和各门槛版本。
  三  与上游的对应：口径甲 K ≥ 5 的事件集合 = 上游 CD_B5 有定义的集合；K、入选篇数与上游 n_sel_nonempty、n_sel 一致（_PREV、_105 同样对
      CD_PREV、CD_105）；ln(K) = 上游 LN_NB。
  四  时点：全部入选研报都不晚于 c、不早于各自下界；口径乙窗口上界 = c < AFD 预测窗口起点 d − 8。
  五  回归：自己列出全部回归，逐个用 numpy 重算，与 reg.csv（核心变量、新加控制变量的系数）和 reg_terms.csv（全部系数）比对；设定① 单列。
  六  相关系数用 numpy.corrcoef / 秩重算；样本步骤与 panel 的回归样本标记一致。

    python -m src.studies.category_earnshare_event.selfcheck
"""
import datetime as dt
import json
import math
import statistics
import sys
from fractions import Fraction

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR
from src.studies.category_earnvar_event.selfcheck import D, Res, my_reg

OUT = OUTPUT_DIR / 'studies' / 'category_earnshare_event' / 'hs300_full_v3'
UP = OUTPUT_DIR / 'studies' / 'category_divergence_cos_event' / 'hs300_full_v3' / 'panel.parquet'
REPORTS = OUTPUT_DIR / 'studies' / 'category_divergence_monthly' / 'hs300_full_v3' / 'reports.parquet'
TOL_REG = 1e-7
TOL_TERMS = 1e-6
CATS = {'EARN': 'm_EARN', 'REV': 'm_REV', 'COST': 'm_COST', 'EXP': 'm_EXP', 'VAL': 'm_VAL'}
YS = ['AFD_W', 'CAR_CAPM', 'CAR_FF3', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E']
ETYPES = ['年报', '年报和一季报合并', '一季报', '中报', '三季报']
ANNUAL = ['年报', '年报和一季报合并']
UP_COLS = ['event_id', 'code', 'stock_code', 'etype', 'etype_order', 'd', 'd_prev', 'prev_lo', 'c', 'pre_lo_excl', 'w_lo', 'w_hi', 'is_annual',
           'sw', 'mkcap', 'LN_MKCAP', 'n_sel', 'n_sel_nonempty', 'n_sel_PREV', 'n_sel_nonempty_PREV', 'n_sel_105', 'n_sel_nonempty_105',
           'LN_NB', 'LN_UNITS', 'AGE_MEAN', 'LN_NB_PREV', 'LN_UNITS_PREV', 'AGE_MEAN_PREV', 'LN_NB_105', 'LN_UNITS_105', 'AGE_MEAN_105',
           'CD_B5', 'CD_B3', 'CD_PREV', 'CD_105', 'mkt_status', 'N_AFD', 'AFD', 'AFD_W', 'LN_AFD', 'AFD_B3_W', 'AFD_PRE_W',
           'CAR_CAPM', 'CAR_FF3', 'CAR_CAPM_02', 'CAR_FF3_02', 'LN_VOL_E', 'LN_IVOL_E', 'LN_VOL_E04', 'LN_IVOL_E04', 'AB_E', 'AB_E02',
           'LN_VOL_PRE', 'LN_IVOL_PRE']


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


# ---------------------------------------------------------------- 二 入选研报与占比
def bounds(e):
    """每个批次的 (下界（含）或 None, 上界（含）)，datetime.date。"""
    c, d0 = D(e.c), D(e.d)
    prev = D(e.prev_lo) if isinstance(e.prev_lo, str) else None
    return {'A': (None, c), 'A_PREV': (prev, c), 'A_105': (c - dt.timedelta(days=104), c),  # (c − 105, c] = [c − 104, c]
            'B': (d0 - dt.timedelta(days=28), d0 - dt.timedelta(days=9)), 'B_W30': (d0 - dt.timedelta(days=38), d0 - dt.timedelta(days=9))}


def stats(rs, c):
    ne = [r for r in rs if r.m > 0]
    k = len(ne)
    rec = dict(NSEL=len(rs), K=k, last=max((r.date for r in rs), default=None))
    for cat, col in CATS.items():
        rec[f'SHARE_{cat}'] = float(sum(Fraction(int(getattr(r, col)), int(r.m)) for r in ne) / k) if k else np.nan
    rec['POOL_EARN'] = float(Fraction(sum(int(r.m_EARN) for r in ne), sum(int(r.m) for r in ne))) if k else np.nan
    rec['PRES_EARN'] = float(Fraction(sum(int(r.m_EARN) >= 1 for r in rs), len(rs))) if rs else np.nan
    rec['LN_NB'] = math.log(k) if k else np.nan
    rec['LN_UNITS'] = math.log(statistics.fmean([r.m for r in ne])) if k else np.nan
    rec['AGE_MEAN'] = statistics.fmean([(c - D(r.date)).days for r in rs]) if rs else np.nan
    return rec


def recompute(x, P):
    by_code = {}
    for e in P.itertuples(index=False):
        by_code.setdefault(e.stock_code, []).append((e, bounds(e)))
    best = {}
    for r in x.itertuples(index=False):
        ct = (0,) if pd.isna(r.CREAT_TM) else (1, pd.Timestamp(r.CREAT_TM).value)
        sq = (0,) if pd.isna(r.SEQ) else (1, float(r.SEQ))
        key = (r.date, ct, sq, r.report_id)
        dd = D(r.date)
        for e, bd in by_code.get(r.stock_code, []):
            for b, (lo, hi) in bd.items():
                if (lo is None or dd >= lo) and dd <= hi:
                    kk = (e.event_id, b, r.broker)
                    if kk not in best or key > best[kk][0]:
                        best[kk] = (key, r)
    groups = {}
    for (eid, b, _), (_, r) in best.items():
        groups.setdefault((eid, b), []).append(r)
    tab = []
    for e in P.itertuples(index=False):
        rec = {}
        for b, (lo, hi) in bounds(e).items():
            rs = groups.get((e.event_id, b), [])
            st = stats(rs, D(e.c))
            pre, suf = ('A_', b[1:]) if b.startswith('A') else ('B_', b[1:])
            for k, v in st.items():
                if pre == 'A_' and k in ('LN_NB', 'LN_UNITS', 'AGE_MEAN'):
                    rec[f'chk_{k}{suf}'] = v
                    continue
                name = 'N' if (pre == 'B_' and k == 'K') else k
                rec[f'{pre}{name}{suf}'] = v
            rec[f'ok_hi_{b}'] = all(D(r.date) <= hi for r in rs)
            rec[f'ok_lo_{b}'] = all(lo is None or D(r.date) >= lo for r in rs)
            rec[f'ok_c_{b}'] = all(D(r.date) <= D(e.c) for r in rs)
        for th, mn in (('K5', 5), ('K3', 3)):
            for cat in CATS:
                rec[f'A_SHARE_{cat}_{th}'] = rec[f'A_SHARE_{cat}'] if rec['A_K'] >= mn else np.nan
            rec[f'A_POOL_EARN_{th}'] = rec['A_POOL_EARN'] if rec['A_K'] >= mn else np.nan
            rec[f'A_PRES_EARN_{th}'] = rec['A_PRES_EARN'] if rec['A_K'] >= mn else np.nan
        for suf in ('_PREV', '_105'):
            rec[f'A_SHARE_EARN{suf}_K5'] = rec[f'A_SHARE_EARN{suf}'] if rec[f'A_K{suf}'] >= 5 else np.nan
        for th, mn in (('N2', 2), ('N3', 3)):
            for suf in ('', '_W30'):
                ok = rec[f'B_N{suf}'] >= mn
                rec[f'B_SHARE_EARN{suf}_{th}'] = rec[f'B_SHARE_EARN{suf}'] if ok else np.nan
                rec[f'B_POOL_EARN{suf}_{th}'] = rec[f'B_POOL_EARN{suf}'] if ok else np.nan
        tab.append(rec)
    return pd.DataFrame(tab)


def check_vars(x, P, R):
    mine = recompute(x, P)
    flags = [c for c in mine.columns if c.startswith(('ok_', 'chk_'))]
    for c in mine.columns:
        if c in flags:
            continue
        if c.endswith('last') or c.endswith(('last_PREV', 'last_105', 'last_W30')):
            a = mine[c].fillna('').to_numpy()
            b = P[c].fillna('').to_numpy()
            R.eq(f'{c} 全部事件另一路径重算：不一致格数', 0, int((a != b).sum()))
        else:
            R.cells(f'{c} 全部事件另一路径重算', mine[c], P[c], tol=1e-12)
    # 三 与上游的对应
    R.eq('上游对应：口径甲 K ≥ 5 的事件集合与上游 CD_B5 有定义的集合（对称差个数，另一路径）', 0,
         int((mine.A_SHARE_EARN_K5.notna().to_numpy() != P.CD_B5.notna().to_numpy()).sum()),
         f'K ≥ 5 事件 {int(mine.A_SHARE_EARN_K5.notna().sum())} 个，CD_B5 有定义 {int(P.CD_B5.notna().sum())} 个')
    R.eq('上游对应：口径甲 K ≥ 3 的事件集合与上游 CD_B3 有定义的集合（对称差个数）', 0,
         int((mine.A_SHARE_EARN_K3.notna().to_numpy() != P.CD_B3.notna().to_numpy()).sum()))
    for suf, cd in (('_PREV', 'CD_PREV'), ('_105', 'CD_105')):
        R.eq(f'上游对应：A_SHARE_EARN{suf}_K5 与上游 {cd} 有定义的集合（对称差个数）', 0,
             int((mine[f'A_SHARE_EARN{suf}_K5'].notna().to_numpy() != P[cd].notna().to_numpy()).sum()))
    for suf in ('', '_PREV', '_105'):
        R.eq(f'上游对应：A_K{suf} = 上游 n_sel_nonempty{suf}（不一致事件数，另一路径）', 0,
             int((mine[f'A_K{suf}'].to_numpy() != P[f'n_sel_nonempty{suf}'].to_numpy()).sum()))
        R.eq(f'上游对应：A_NSEL{suf} = 上游 n_sel{suf}（不一致事件数，另一路径）', 0,
             int((mine[f'A_NSEL{suf}'].to_numpy() != P[f'n_sel{suf}'].to_numpy()).sum()))
        R.cells(f'上游对应：另一路径的 ln(K{suf})、ln(图非空 m 均值)、AGE_MEAN 与上游 LN_NB{suf}、LN_UNITS{suf}、AGE_MEAN{suf}',
                pd.concat([mine[f'chk_LN_NB{suf}'], mine[f'chk_LN_UNITS{suf}'], mine[f'chk_AGE_MEAN{suf}']]),
                pd.concat([P[f'LN_NB{suf}'], P[f'LN_UNITS{suf}'], P[f'AGE_MEAN{suf}']]), tol=1e-12)
    # 四 时点
    for b in ('A', 'A_PREV', 'A_105', 'B', 'B_W30'):
        R.eq(f'时点：批次 {b} 入选研报晚于 c 的事件数（另一路径）', 0, int((~mine[f'ok_c_{b}']).sum()))
        R.eq(f'时点：批次 {b} 入选研报超出批次上下界的事件数（另一路径）', 0, int((~(mine[f'ok_hi_{b}'] & mine[f'ok_lo_{b}'])).sum()))
    late = sum(int((P[c].notna() & (P[c] > P.c)).sum()) for c in ('A_last', 'A_last_PREV', 'A_last_105', 'B_last', 'B_last_W30'))
    R.eq('时点：panel 的 A_last*、B_last* 晚于 c 的格数', 0, late)
    R.eq('时点：口径乙窗口上界 B_hi、B_hi_W30 ≠ c 的事件数', 0, int((P.B_hi != P.c).sum() + (P.B_hi_W30 != P.c).sum()))
    R.eq('时点：c < AFD 预测窗口起点 w_lo 不满足的事件数', 0, int((P.c >= P.w_lo).sum()))
    return mine


# ---------------------------------------------------------------- 五 回归
SPECS = {1: (['etype'], False), 2: (['etype'], True), 3: (['etype', 'sw'], True), 4: (['stock_code', 'etype'], True)}
CA = ['LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']


def cb(suf=''):
    return ['LN_MKCAP', f'B_LN_NB{suf}', f'B_LN_UNITS{suf}', f'B_AGE_MEAN{suf}']


def reg_list():
    """(scheme, threshold, case, spec, y_group, y, x, 控制变量, 是否去年报类, 新加的控制变量)。"""
    out = []
    for yb in YS:
        for no, (_, hc) in SPECS.items():
            out.append(('A', 'K5', 'main', no, yb, yb, 'A_SHARE_EARN_K5', CA if hc else [], False, None))
        rob = [('K3', 'K3', yb, 'A_SHARE_EARN_K3', CA, False, None),
               ('PREV', 'K5', yb, 'A_SHARE_EARN_PREV_K5', ['LN_MKCAP', 'LN_NB_PREV', 'LN_UNITS_PREV', 'AGE_MEAN_PREV'], False, None),
               ('L105', 'K5', yb, 'A_SHARE_EARN_105_K5', ['LN_MKCAP', 'LN_NB_105', 'LN_UNITS_105', 'AGE_MEAN_105'], False, None),
               ('no_annual', 'K5', yb, 'A_SHARE_EARN_K5', CA, True, None),
               ('pool', 'K5', yb, 'A_POOL_EARN_K5', CA, False, None),
               ('pres', 'K5', yb, 'A_PRES_EARN_K5', CA, False, None),
               ('add_cd', 'K5', yb, 'A_SHARE_EARN_K5', CA + ['CD_B5'], False, 'CD_B5')]
        if yb == 'AFD_W':
            rob += [('add_pre', 'K5', yb, 'A_SHARE_EARN_K5', CA + ['AFD_PRE_W'], False, 'AFD_PRE_W'),
                    ('ln', 'K5', 'LN_AFD', 'A_SHARE_EARN_K5', CA, False, None),
                    ('minb3', 'K5', 'AFD_B3_W', 'A_SHARE_EARN_K5', CA, False, None)]
        win = {'CAR_CAPM': 'CAR_CAPM_02', 'CAR_FF3': 'CAR_FF3_02', 'LN_VOL_E': 'LN_VOL_E04', 'LN_IVOL_E': 'LN_IVOL_E04', 'AB_E': 'AB_E02'}
        if yb in win:
            rob.append(('win', 'K5', win[yb], 'A_SHARE_EARN_K5', CA, False, None))
        pre = {'LN_VOL_E': 'LN_VOL_PRE', 'LN_IVOL_E': 'LN_IVOL_PRE'}
        if yb in pre:
            rob.append(('add_pre', 'K5', yb, 'A_SHARE_EARN_K5', CA + [pre[yb]], False, pre[yb]))
        for key, th, y, x, c, drop, add in rob:
            for no in (3, 4):
                out.append(('A', th, key, no, yb, y, x, c, drop, add))
    for th in ('N2', 'N3'):
        for yb in YS:
            for no, (_, hc) in SPECS.items():
                out.append(('B', th, 'main', no, yb, yb, f'B_SHARE_EARN_{th}', cb() if hc else [], False, None))
            rob = [('no_annual', f'B_SHARE_EARN_{th}', cb(), True, None), ('pool', f'B_POOL_EARN_{th}', cb(), False, None)]
            if yb == 'AFD_W':
                rob.append(('add_pre', f'B_SHARE_EARN_{th}', cb() + ['AFD_PRE_W'], False, 'AFD_PRE_W'))
            rob.append(('w30', f'B_SHARE_EARN_W30_{th}', cb('_W30'), False, None))
            for key, x, c, drop, add in rob:
                for no in (3, 4):
                    out.append(('B', th, key, no, yb, yb, x, c, drop, add))
    for k in ('REV', 'COST', 'EXP', 'VAL'):
        for yb in YS:
            for no, (_, hc) in SPECS.items():
                out.append(('A', 'K5', f'cmp_{k}', no, yb, yb, f'A_SHARE_{k}_K5', CA if hc else [], False, None))
    return out


def check_regs(P, reg, terms, R):
    lst = reg_list()
    R.eq('回归：reg.csv 的回归个数 = 自己列出的个数', len(lst), len(reg))
    worst = dict(coef=0.0, se=0.0)
    n_bad_core = n_bad_terms = n_bad_meta = n_bad_add = 0
    bad_core, bad_terms = [], []
    for sc, th, cs, no, yb, y, x, ctrl, drop, add in lst:
        fe = SPECS[no][0]
        r = reg[(reg.scheme == sc) & (reg.threshold == th) & (reg.case == cs) & (reg.spec == no) & (reg.y_group == yb) & (reg.y == y)
                & (reg.x == x) & (reg.controls_list == ('+'.join(ctrl) or '无'))]
        if len(r) != 1:
            n_bad_meta += 1
            continue
        r = r.iloc[0]
        n_bad_meta += not (r.fe_list == '+'.join(fe) and int(r.drop_annual) == int(drop))
        d = P[~P.etype.isin(ANNUAL)] if drop else P
        m = my_reg(d, y, x, ctrl, fe)
        c = m['terms'][x]
        ok = (m['n'] == r.n and m['G'] == r.n_clusters and m['n_single'] == r.n_singletons)
        for k, tol in (('coef', TOL_REG), ('se', TOL_REG), ('t', TOL_REG), ('p', 1e-6)):
            ok &= abs(c[k] - r[k]) / max(1.0, abs(c[k])) <= tol
        ok &= abs(m['r2'] - r.r2) <= TOL_REG and abs(m['adj_r2'] - r.adj_r2) <= TOL_REG
        if not ok:
            n_bad_core += 1
            bad_core.append(f'{sc}/{th}/{cs}/{no}/{y}')
        if add:
            a = m['terms'][add]
            n_bad_add += not (abs(a['coef'] - r.add_coef) / max(1.0, abs(a['coef'])) <= TOL_TERMS
                              and abs(a['t'] - r.add_t) / max(1.0, abs(a['t'])) <= TOL_TERMS and r.add_term == add)
        if cs == 'main' and no == 1 and yb == 'AFD_W':
            R.close(f'回归 {sc} {th} AFD_W 设定①：SHARE 系数（numpy 直接重算）', c['coef'], r.coef, TOL_REG)
            R.close(f'回归 {sc} {th} AFD_W 设定①：SHARE 聚类标准误', c['se'], r.se, TOL_REG)
            R.eq(f'回归 {sc} {th} AFD_W 设定①：观测数 / 聚类数 / 单例数', (int(m['n']), int(m['G']), int(m['n_single'])),
                 (int(r.n), int(r.n_clusters), int(r.n_singletons)))
        tt = terms[(terms.scheme == sc) & (terms.threshold == th) & (terms.case == cs) & (terms.spec == no) & (terms.y_group == yb)
                   & (terms.y == y) & (terms.x == x)]
        tt = tt[tt.n == r.n].set_index('term')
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
                bad_terms.append(f'{sc}/{th}/{cs}/{no}/{y}/{nm}: {rc:.2e}, {rs:.2e}')
        n_bad_terms += len(set(tt.index) - set(m['terms']))
    R.eq('回归：设定口径（x、控制变量、固定效应、是否去年报类）对不上的回归数', 0, n_bad_meta)
    R.eq(f'回归：全部 {len(lst)} 个回归逐个 numpy 重算，核心变量（系数、标准误、t、p、n、聚类数、单例数、R²、调整 R²）不一致的个数', 0, n_bad_core,
         '；'.join(bad_core[:20]))
    R.eq('回归：新加控制变量（CD_B5、AFD_PRE_W、LN_VOL_PRE、LN_IVOL_PRE）的 add_coef、add_t 不一致的个数', 0, n_bad_add)
    R.eq('回归：reg_terms.csv 全部系数和标准误不一致的项数', 0, n_bad_terms,
         f'最大相对差：系数 {worst["coef"]:.2e}，标准误 {worst["se"]:.2e}' + ('；' + '；'.join(bad_terms[:20]) if bad_terms else ''))


# ---------------------------------------------------------------- 六 相关系数、样本步骤
def check_corr(P, out, R):
    cr = pd.read_csv(out / 'desc_corr.csv', encoding='utf-8-sig')
    vars_ = [f'A_SHARE_{k}' for k in CATS] + ['CD_B5'] + CA
    S = P[P.A_K >= 5][vars_].astype(float)
    R.eq('相关系数：主样本无缺失（K ≥ 5 的事件上 10 个变量都有值的行数 = 事件数）', len(S), int(S.notna().all(axis=1).sum()))
    S = S.dropna()
    M = np.corrcoef(S.to_numpy().T)
    rk = np.column_stack([S[v].rank().to_numpy() for v in vars_])
    Ms = np.corrcoef(rk.T)
    for meth, mat in (('pearson', M), ('spearman', Ms)):
        got = cr[cr.method == meth].set_index('variable').loc[vars_, vars_].to_numpy(float)
        R.cells(f'相关系数：{meth} 矩阵 numpy 重算', mat.ravel(), got.ravel(), tol=1e-10)
    s5 = S.iloc[:, :5].sum(axis=1)
    R.close('相关系数：主样本五类占比均值之和的最大偏离 1（应为 0）', 0.0, float((s5 - 1).abs().max()), 1e-12)


def main(out=None):
    out = OUT if out is None else out
    R = Res()
    P = pd.read_parquet(out / 'panel.parquet')
    reg = pd.read_csv(out / 'reg.csv', encoding='utf-8-sig')
    terms = pd.read_csv(out / 'reg_terms.csv', encoding='utf-8-sig')
    x = pd.read_parquet(REPORTS)
    R.eq('样本：研报篇数、公司数', (17748, 326), (len(x), x.stock_code.nunique()))
    R.eq('研报表：m = 五类之和（不满足的篇数）', 0, int((x.m != x[list(CATS.values())].sum(axis=1)).sum()))
    check_upstream(P, R)
    check_vars(x, P, R)
    check_regs(P, reg, terms, R)
    check_corr(P, out, R)
    st = pd.read_csv(out / 'sample_steps.csv', encoding='utf-8-sig')
    bad = 0
    for th, sc in (('K5', 'A'), ('N2', 'B'), ('N3', 'B')):
        for y in YS:
            for no in (1, 2, 3, 4):
                row = st[st.step == f'8 {th} {y} 设定{"①②③④"[no - 1]} 回归样本']
                n_reg = int(reg[(reg.scheme == sc) & (reg.threshold == th) & (reg.case == 'main') & (reg.spec == no) & (reg.y == y)].n.iloc[0])
                bad += not (int(row['合计'].iloc[0]) == n_reg == int(P[f'in_{th}_{y}_spec{no}'].sum()))
    R.eq('样本步骤：各门槛、各被解释变量、各设定的回归样本数 = reg.csv 的 n = panel 标记数（不一致个数）', 0, bad)
    df = pd.DataFrame(R.rows)
    df['expected'] = df.expected.astype(str)
    df['actual'] = df.actual.astype(str)
    df.to_csv(out / 'selfcheck.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    summ = dict(n_items=len(df), n_ok=int(df.ok.sum()), all_ok=bool(df.ok.all()), failed=df[~df.ok].item.tolist(),
                tolerance=dict(float=1e-12, regression=TOL_REG, terms=TOL_TERMS, p_value=1e-6))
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
