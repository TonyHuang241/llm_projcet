"""category_earnshare_event 的主流程：读上游事件面板和研报表 → 每个事件两种口径（甲：截至 c 的全部研报及 _PREV、_105；乙：[d − 28, d − 9]
及 [d − 38, d − 9]）的入选研报、五类占比均值、汇总占比、存在比例、口径乙的控制变量 → 主回归、稳健性、补充对照 → 样本步骤、描述统计、
相关系数 → 写输出，最后运行独立自检（口径见本目录 __init__.py 开头）。

复用（只调用、不修改）：入选规则的排序键 category_divergence_monthly.compute.SEL_SORT；reports.parquet 的读取和校验、口径甲的选报
category_divergence_cos_event.pipeline 的 load_reports、select_event、常数（事件类型、设定、被解释变量）和 dist；口径乙的选报
category_earnvar_event.pipeline.select；上游面板读取的写法照 category_earnvar_event.pipeline.load_event_panel；
回归 category_divergence_volume.compute.reg。"""
import json
import time

import numpy as np
import pandas as pd

from src.config import study_dir
from src.ols import stars
from src.studies.category_divergence_cos_event import pipeline as E
from src.studies.category_divergence_monthly import compute as C
from src.studies.category_divergence_volume import compute as V
from src.studies.category_earnvar_event import pipeline as EV

STUDY = 'category_earnshare_event'
UP_EVENT = 'category_divergence_cos_event'
CSV_KW = E.CSV_KW
ETYPES, ANNUAL_TYPES = E.ETYPES, E.ANNUAL_TYPES
YS, Y_NAME = E.YS, E.Y_NAME
FE_E, FE_SW, FE_F = E.FE_E, E.FE_SW, E.FE_F
SPECS, SPEC_NOTE = E.SPECS, E.SPEC_NOTE
SCHEME_NAME = {'A': '口径甲', 'B': '口径乙'}

CATS = {'EARN': 'm_EARN', 'REV': 'm_REV', 'COST': 'm_COST', 'EXP': 'm_EXP', 'VAL': 'm_VAL'}
CAT_NAME = {'EARN': '盈利与业绩类', 'REV': '收入类', 'COST': '成本与毛利类', 'EXP': '费用类', 'VAL': '公司估值类'}
# 口径甲的三个回看范围：后缀 -> 说明（选报用 category_divergence_cos_event.pipeline.select_event）
A_VARIANTS = {'': '发布日 ≤ c 的全部样本研报', '_PREV': '发布日在 [d_prev − 1, c] 内（当年第一个事件不设下限）', '_105': '发布日在 (c − 105, c] 内'}
A_THS = {'K5': 5, 'K3': 3}
# 口径乙的两个窗口：后缀 -> (相对 d 的日历日下界、上界，含两端), 说明
B_BATCHES = {'': ((-28, -9), '[d − 28, d − 9]（截至 c 的 20 个日历日）'), '_W30': ((-38, -9), '[d − 38, d − 9]（30 个日历日）')}
B_THS = {'N2': 2, 'N3': 3}

CTRL_A = ['LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']
CTRL_A_OF = {'': CTRL_A, '_PREV': ['LN_MKCAP', 'LN_NB_PREV', 'LN_UNITS_PREV', 'AGE_MEAN_PREV'],
             '_105': ['LN_MKCAP', 'LN_NB_105', 'LN_UNITS_105', 'AGE_MEAN_105']}


def ctrl_b(suf=''):
    return ['LN_MKCAP', f'B_LN_NB{suf}', f'B_LN_UNITS{suf}', f'B_AGE_MEAN{suf}']


# 从上游面板带来的列（不重算）
UP_COLS = ['event_id', 'code', 'stock_code', 'etype', 'etype_order', 'd', 'd_prev', 'prev_lo', 'c', 'pre_lo_excl', 'w_lo', 'w_hi', 'is_annual',
           'sw', 'mkcap', 'LN_MKCAP', 'n_sel', 'n_sel_nonempty', 'n_sel_PREV', 'n_sel_nonempty_PREV', 'n_sel_105', 'n_sel_nonempty_105',
           'LN_NB', 'LN_UNITS', 'AGE_MEAN', 'LN_NB_PREV', 'LN_UNITS_PREV', 'AGE_MEAN_PREV', 'LN_NB_105', 'LN_UNITS_105', 'AGE_MEAN_105',
           'CD_B5', 'CD_B3', 'CD_PREV', 'CD_105', 'mkt_status', 'N_AFD', 'AFD', 'AFD_W', 'LN_AFD', 'AFD_B3_W', 'AFD_PRE_W',
           'CAR_CAPM', 'CAR_FF3', 'CAR_CAPM_02', 'CAR_FF3_02', 'LN_VOL_E', 'LN_IVOL_E', 'LN_VOL_E04', 'LN_IVOL_E04', 'AB_E', 'AB_E02',
           'LN_VOL_PRE', 'LN_IVOL_PRE']

# 稳健性：(键, 说明, 适用的被解释变量（None = 全部）, 改动)；改动：x、th（门槛标签）、ctrl（替换控制变量）、y、add_ctrl、drop_annual
A_ROBUST = [('K3', '图非空入选研报至少 3 篇（A_SHARE_EARN_K3）', None, dict(x='A_SHARE_EARN_K3', th='K3')),
            ('PREV', '只用上次披露以来的研报（[d_prev − 1, c]，K ≥ 5；控制变量用上游 _PREV 版本）', None,
             dict(x='A_SHARE_EARN_PREV_K5', ctrl=CTRL_A_OF['_PREV'])),
            ('L105', '只用截止日前 105 天内的研报（(c − 105, c]，K ≥ 5；控制变量用上游 _105 版本）', None,
             dict(x='A_SHARE_EARN_105_K5', ctrl=CTRL_A_OF['_105'])),
            ('no_annual', '去掉年报类事件（年报、年报和一季报合并）', None, dict(drop_annual=True)),
            ('pool', '汇总占比 POOL_EARN = Σ m_EARN ÷ Σ m（A_POOL_EARN_K5）', None, dict(x='A_POOL_EARN_K5')),
            ('pres', '存在比例 PRES_EARN = 入选研报（含图为空）中 m_EARN ≥ 1 的比例（A_PRES_EARN_K5）', None, dict(x='A_PRES_EARN_K5')),
            ('add_cd', '加控制余弦分歧度 CD_B5', None, dict(add_ctrl=['CD_B5'])),
            ('add_pre', '加控制此前的预测离散度 AFD_PRE_W', ['AFD_W'], dict(add_ctrl=['AFD_PRE_W'])),
            ('ln', '被解释变量换成 ln(1 + AFD)（LN_AFD）', ['AFD_W'], dict(y='LN_AFD')),
            ('minb3', '预测至少 3 家券商（AFD_B3_W）', ['AFD_W'], dict(y='AFD_B3_W')),
            ('win', '窗口 [0, +2]（CAR_CAPM_02）', ['CAR_CAPM'], dict(y='CAR_CAPM_02')),
            ('win', '窗口 [0, +2]（CAR_FF3_02）', ['CAR_FF3'], dict(y='CAR_FF3_02')),
            ('win', '窗口 [0, +4]（LN_VOL_E04）', ['LN_VOL_E'], dict(y='LN_VOL_E04')),
            ('win', '窗口 [0, +4]（LN_IVOL_E04）', ['LN_IVOL_E'], dict(y='LN_IVOL_E04')),
            ('win', '窗口 [0, +2]（AB_E02）', ['AB_E'], dict(y='AB_E02')),
            ('add_pre', '加控制事件前波动率 LN_VOL_PRE', ['LN_VOL_E'], dict(add_ctrl=['LN_VOL_PRE'])),
            ('add_pre', '加控制事件前特质波动率 LN_IVOL_PRE', ['LN_IVOL_E'], dict(add_ctrl=['LN_IVOL_PRE']))]
B_ROBUST = [('no_annual', '去掉年报类事件（年报、年报和一季报合并）', None, dict(drop_annual=True)),
            ('pool', '汇总占比 POOL_EARN（B_POOL_EARN_<门槛>）', None, dict(x='B_POOL_EARN')),
            ('add_pre', '加控制此前的预测离散度 AFD_PRE_W', ['AFD_W'], dict(add_ctrl=['AFD_PRE_W'])),
            ('w30', '窗口 [d − 38, d − 9]（B_SHARE_EARN_W30_<门槛>，控制变量按这批重算）', None, dict(x='B_SHARE_EARN_W30', batch='_W30'))]
COMPARE = ['REV', 'COST', 'EXP', 'VAL']
CORR_VARS = [f'A_SHARE_{k}' for k in CATS] + ['CD_B5'] + CTRL_A


# ---------------------------------------------------------------- 上游
def load_event_panel(sample, version):
    f = study_dir(UP_EVENT, sample, version) / 'panel.parquet'
    if not f.exists():
        raise SystemExit(f'缺少 {f}。请先运行 python run.py study {UP_EVENT} --sample {sample} --version {version}')
    P = pd.read_parquet(f)
    if P.event_id.duplicated().any():
        raise SystemExit('上游面板 event_id 有重复')
    if not (P.c == [EV.day(d, -E.CUT_LAG) for d in P.d]).all():
        raise SystemExit('上游面板的 c 不等于 d − 9')
    return P[UP_COLS].copy(), f


# ---------------------------------------------------------------- 入选研报与占比
def share_stats(sel, pre, suf):
    """一批入选研报（每家券商一份，含图为空的）→ 入选篇数、图非空篇数、五类占比均值、汇总占比、存在比例、最晚发布日。"""
    ne = sel[sel.m > 0]
    k = len(ne)
    rec = {f'{pre}NSEL{suf}': len(sel), f'{pre}K{suf}': k, f'{pre}last{suf}': sel.date.max() if len(sel) else None}
    m = ne.m.astype(float)
    for c, col in CATS.items():
        rec[f'{pre}SHARE_{c}{suf}'] = float((ne[col].astype(float) / m).mean()) if k else np.nan
    rec[f'{pre}POOL_EARN{suf}'] = float(ne.m_EARN.sum() / m.sum()) if k else np.nan
    rec[f'{pre}PRES_EARN{suf}'] = float((sel.m_EARN >= 1).mean()) if len(sel) else np.nan
    return rec, ne


def event_vars(xr, ev):
    xs = xr.sort_values(C.SEL_SORT, kind='mergesort', na_position='first')
    by = {sc: g for sc, g in xs.groupby('stock_code', sort=False)}
    rows, sels = [], []
    for r in ev.itertuples(index=False):
        g = by.get(r.stock_code, xs.iloc[:0])
        rec = {'event_id': r.event_id}
        # 口径甲
        for suf in A_VARIANTS:
            if suf == '':
                sel = E.select_event(g, r.c)
            elif suf == '_PREV':
                sel = E.select_event(g, r.c, lo=r.prev_lo)
            else:
                sel = E.select_event(g, r.c, lo_excl=r.pre_lo_excl)
            st, _ = share_stats(sel, 'A_', suf)
            rec.update(st)
            sels.append(sel.assign(event_id=r.event_id, batch=f'A{suf}'))
        # 口径乙
        for suf, ((a, b), _) in B_BATCHES.items():
            lo, hi = EV.day(r.d, a), EV.day(r.d, b)
            sel = EV.select(g, lo, hi)  # age = hi − 发布日，hi = c
            st, ne = share_stats(sel, 'B_', suf)
            rec.update({k.replace('B_K', 'B_N'): v for k, v in st.items()})
            n = len(ne)
            rec[f'B_lo{suf}'], rec[f'B_hi{suf}'] = lo, hi
            rec[f'B_LN_NB{suf}'] = np.log(n) if n else np.nan
            rec[f'B_LN_UNITS{suf}'] = np.log(ne.m.astype(float).mean()) if n else np.nan
            rec[f'B_AGE_MEAN{suf}'] = float(sel.age.astype(float).mean()) if len(sel) else np.nan
            sels.append(sel.assign(event_id=r.event_id, batch=f'B{suf}'))
        rows.append(rec)
    out = pd.DataFrame(rows)
    # 门槛版本（回归用）
    for th, mn in A_THS.items():
        ok = out.A_K >= mn
        for c in CATS:
            out[f'A_SHARE_{c}_{th}'] = out[f'A_SHARE_{c}'].where(ok)
        out[f'A_POOL_EARN_{th}'] = out.A_POOL_EARN.where(ok)
        out[f'A_PRES_EARN_{th}'] = out.A_PRES_EARN.where(ok)
    for suf in ('_PREV', '_105'):
        out[f'A_SHARE_EARN{suf}_K5'] = out[f'A_SHARE_EARN{suf}'].where(out[f'A_K{suf}'] >= A_THS['K5'])
    for th, mn in B_THS.items():
        for suf in B_BATCHES:
            ok = out[f'B_N{suf}'] >= mn
            out[f'B_SHARE_EARN{suf}_{th}'] = out[f'B_SHARE_EARN{suf}'].where(ok)
            out[f'B_POOL_EARN{suf}_{th}'] = out[f'B_POOL_EARN{suf}'].where(ok)
    return out, pd.concat(sels, ignore_index=True)


# ---------------------------------------------------------------- 回归
def reg_list():
    """全部回归：dict(scheme, threshold, case, case_name, spec, y_group, y, x, ctrl, fe, drop_annual, add_ctrl)。"""
    out = []

    def add(scheme, th, case, lab, no, yb, y, x, ctrl, drop=False, add_ctrl=()):
        out.append(dict(scheme=scheme, threshold=th, case=case, case_name=lab, spec=no, y_group=yb, y=y, x=x, ctrl=list(ctrl) + list(add_ctrl),
                        fe=SPECS[no][0], drop_annual=drop, add_ctrl=list(add_ctrl)))
    # 口径甲
    for yb in YS:
        for no, (_, hc) in SPECS.items():
            add('A', 'K5', 'main', SPEC_NOTE[no], no, yb, yb, 'A_SHARE_EARN_K5', CTRL_A if hc else [])
        for key, lab, only, ch in A_ROBUST:
            if only is not None and yb not in only:
                continue
            for no in (3, 4):
                add('A', ch.get('th', 'K5'), key, lab, no, yb, ch.get('y', yb), ch.get('x', 'A_SHARE_EARN_K5'), ch.get('ctrl', CTRL_A),
                    ch.get('drop_annual', False), ch.get('add_ctrl', ()))
    # 口径乙
    for th in B_THS:
        for yb in YS:
            for no, (_, hc) in SPECS.items():
                add('B', th, 'main', SPEC_NOTE[no], no, yb, yb, f'B_SHARE_EARN_{th}', ctrl_b() if hc else [])
            for key, lab, only, ch in B_ROBUST:
                if only is not None and yb not in only:
                    continue
                for no in (3, 4):
                    add('B', th, key, lab, no, yb, yb, f'{ch.get("x", "B_SHARE_EARN")}_{th}', ctrl_b(ch.get('batch', '')),
                        ch.get('drop_annual', False), ch.get('add_ctrl', ()))
    # 补充对照
    for k in COMPARE:
        for yb in YS:
            for no, (_, hc) in SPECS.items():
                add('A', 'K5', f'cmp_{k}', f'补充对照：{CAT_NAME[k]}占比均值（A_SHARE_{k}_K5）', no, yb, yb, f'A_SHARE_{k}_K5', CTRL_A if hc else [])
    return out


def regress(P):
    rows, terms, samples = [], [], {}
    for q in reg_list():
        d = P[~P.is_annual] if q['drop_annual'] else P
        core, trows, s = V.reg(d, q['y'], q['x'], q['ctrl'], q['fe'], 'stock_code')
        fe = q['fe']
        r = dict(scheme=q['scheme'], scheme_name=SCHEME_NAME[q['scheme']], threshold=q['threshold'], case=q['case'], case_name=q['case_name'],
                 spec=q['spec'], y_group=q['y_group'], y=q['y'], x=q['x'], controls_list='+'.join(q['ctrl']) or '无', fe_list='+'.join(fe),
                 fe_etype=int(FE_E in fe), fe_industry=int(FE_SW in fe), fe_firm=int(FE_F in fe), drop_annual=int(q['drop_annual']))
        for k in ('coef', 'se', 't', 'p', 'n', 'n_firms', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd', 'k'):
            r[k] = core.get(k, np.nan)
        r['stars'] = stars(r['p']) if np.isfinite(r['p']) else ''
        tmap = {t['X']: t for t in trows}
        a = q['add_ctrl'][0] if q['add_ctrl'] else None
        r['add_term'] = a or ''
        for k in ('coef', 'se', 't', 'p'):
            r[f'add_{k}'] = tmap[a][k] if a and a in tmap else np.nan
        rows.append(r)
        terms += [dict(scheme=q['scheme'], threshold=q['threshold'], case=q['case'], spec=q['spec'], y_group=q['y_group'], y=q['y'], x=q['x'],
                       term=t['X'], is_core=int(t['X'] == q['x']), coef=t['coef'], se=t['se'], t=t['t'], p=t['p'], stars=stars(t['p']), n=t['n'],
                       n_clusters=t['n_clusters'], r2=t['r2'], adj_r2=t['adj_r2']) for t in trows]
        if q['case'] == 'main':
            samples[(q['threshold'], q['y'], q['spec'])] = set(d.loc[s.index, 'event_id']) if s is not None else set()
    return pd.DataFrame(rows), pd.DataFrame(terms), samples


# ---------------------------------------------------------------- 样本步骤、描述统计、相关系数
SAMPLE_DEF = {'K5': ('A_K', 5, '口径甲：发布日 ≤ c、图非空入选研报 K ≥ 5（主样本）'), 'K3': ('A_K', 3, '口径甲：K ≥ 3'),
              'N2': ('B_N', 2, '口径乙：[d − 28, d − 9] 内图非空入选研报 N ≥ 2'), 'N3': ('B_N', 3, '口径乙：N ≥ 3')}
X_OF = {'K5': 'A_SHARE_EARN_K5', 'K3': 'A_SHARE_EARN_K3', 'N2': 'B_SHARE_EARN_N2', 'N3': 'B_SHARE_EARN_N3'}
CTRL_OF_TH = {'K5': CTRL_A, 'K3': CTRL_A, 'N2': ctrl_b(), 'N3': ctrl_b()}


def sample_steps(P, samples):
    rows = []

    def add(step, f):
        r = {'step': step}
        for t in ETYPES:
            r[t] = int(f(P[P.etype == t]))
        r['合计'] = int(f(P))
        rows.append(r)
    add('1 事件数', len)
    add('2 口径甲：截止日前有样本研报（入选 ≥ 1 篇）', lambda d: (d.A_NSEL > 0).sum())
    add('3 口径乙：[d − 28, d − 9] 内有样本研报（入选 ≥ 1 篇）', lambda d: (d.B_NSEL > 0).sum())
    for th, (col, mn, lab) in SAMPLE_DEF.items():
        x = X_OF[th]
        add(f'4 {th} {lab}', lambda d, x=x: d[x].notna().sum())
        for y in YS:
            add(f'5 {th}：其中 {y} 有定义', lambda d, x=x, y=y: (d[x].notna() & d[y].notna()).sum())
        add(f'6 {th}：其中控制变量和行业都有定义', lambda d, x=x, th=th: (d[x].notna() & d[CTRL_OF_TH[th] + ['sw']].notna().all(axis=1)).sum())
    add('7 口径甲 _PREV（[d_prev − 1, c]，K ≥ 5）有定义', lambda d: d.A_SHARE_EARN_PREV_K5.notna().sum())
    add('7 口径甲 _105（(c − 105, c]，K ≥ 5）有定义', lambda d: d.A_SHARE_EARN_105_K5.notna().sum())
    for th in B_THS:
        add(f'7 口径乙 _W30（[d − 38, d − 9]，{th}）有定义', lambda d, th=th: d[f'B_SHARE_EARN_W30_{th}'].notna().sum())
    for (th, y, no), key in samples.items():
        add(f'8 {th} {y} 设定{"①②③④"[no - 1]} 回归样本', lambda d, key=key: d.event_id.isin(key).sum())
    return pd.DataFrame(rows)


def desc_list(th):
    if th in ('K5', 'K3'):
        return (['A_SHARE_EARN', 'A_POOL_EARN', 'A_PRES_EARN'] + [f'A_SHARE_{k}' for k in COMPARE]
                + ['A_K', 'A_NSEL', 'CD_B5', 'LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN'])
    return ['B_SHARE_EARN', 'B_POOL_EARN', 'B_PRES_EARN'] + [f'B_SHARE_{k}' for k in COMPARE] + ['B_N', 'B_NSEL', 'LN_MKCAP'] + ctrl_b()[1:]


def describe(P):
    """sample = K5 / K3 / N2 / N3（各口径各门槛的事件）；group = 合计或事件类型；zero_share = 取值为 0 的比例。"""
    rows = []
    for th, (col, mn, lab) in SAMPLE_DEF.items():
        base = P[P[col] >= mn]
        for var in desc_list(th):
            for g, d in [('合计', base)] + [(t, base[base.etype == t]) for t in ETYPES]:
                v = pd.to_numeric(d[var], errors='coerce').dropna()
                rows.append(dict(sample=th, sample_name=lab, group=g, variable=var, **E.dist(v),
                                 zero_share=float((v == 0).mean()) if len(v) else np.nan))
    return pd.DataFrame(rows)


def correlations(P):
    """口径甲主样本（K ≥ 5）上五类占比均值、CD_B5、四个控制变量的 Pearson 和 Spearman 相关系数（成对删除缺失）。"""
    S = P[P.A_K >= A_THS['K5']]
    out = []
    for meth in ('pearson', 'spearman'):
        c = S[CORR_VARS].astype(float).corr(method=meth)
        n = S[CORR_VARS].notna().astype(int)
        nn = n.T @ n
        for v in CORR_VARS:
            out.append(dict(method=meth, sample='K5', variable=v, n_min=int(nn.loc[v].min()), **{w: c.loc[v, w] for w in CORR_VARS}))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 输出说明
FILES = {
    'panel.parquet': '每个 公司 × 财报披露事件 一行（1168 个事件），列见下。',
    'reg.csv': '每个回归一行：scheme（A = 口径甲，B = 口径乙）、scheme_name、threshold（K5 / K3 = 口径甲图非空入选研报 ≥ 5 / ≥ 3 篇；N2 / N3 = 口径乙 ≥ 2 / ≥ 3 篇）、'
               'case（main = 基本设定；K3、PREV、L105、no_annual、pool、pres、add_cd、add_pre、ln、minb3、win、w30 = 稳健性；cmp_REV 等 = 补充对照）、case_name、'
               'spec（1–4）、y_group（所属主被解释变量）、y、x、controls_list、fe_list、fe_etype / fe_industry / fe_firm、drop_annual、'
               'coef（x 在回归样本内标准化后的系数）、se（按公司聚类 CR1）、t、p（t(G − 1)）、stars、n、n_firms、n_clusters、n_singletons（剔除的单例数）、'
               'r2、adj_r2、r2_within、y_mean、y_sd、k（设计矩阵秩）、add_term / add_coef / add_se / add_t / add_p（稳健性里新加的那个控制变量的原始单位系数，'
               '如 add_cd 的 CD_B5）。',
    'reg_terms.csv': '每个回归的全部系数（解释变量和每个控制变量；控制变量为原始单位；常数项和固定效应不列）：scheme、threshold、case、spec、y_group、y、x、term、'
                     'is_core、coef、se、t、p、stars、n、n_clusters、r2、adj_r2。',
    'sample_steps.csv': '样本步骤：每行一步，各列为五种事件类型和合计。',
    'desc_vars.csv': '描述统计：sample（K5 / K3 / N2 / N3）、group（合计或事件类型）、variable、n、mean、sd、min、p01、p25、p50、p75、p99、max（线性插值）、'
                     'zero_share（= 0 的比例）。',
    'desc_corr.csv': '口径甲主样本（K ≥ 5）上五类占比均值、CD_B5、四个控制变量的相关系数矩阵：method（pearson / spearman）、variable、n_min（该行成对样本数的最小值）、各列。',
    'selfcheck.csv': '独立自检（selfcheck.py）：item、expected、actual、ok、note。',
    'manifest.json': '参数、上游文件、样本计数、自检汇总。',
}
COLS = {
    'event_id … LN_IVOL_PRE': '从 category_divergence_cos_event 的 panel.parquet 原样带来（' + '、'.join(UP_COLS) + '），含义见该研究的 说明.txt',
    'A_NSEL、A_K': '口径甲：发布日 ≤ c、每家券商最新一份的入选研报篇数（含图为空的）、其中图非空的篇数 K（应 = 上游 n_sel、n_sel_nonempty）',
    'A_SHARE_<类>': '图非空入选研报的 m_<类> ÷ m 的简单平均；<类> = EARN（盈利与业绩）、REV（收入）、COST（成本与毛利）、EXP（费用）、VAL（公司估值）',
    'A_POOL_EARN': '图非空入选研报 Σ m_EARN ÷ Σ m', 'A_PRES_EARN': '入选研报（含图为空的）中 m_EARN ≥ 1 的比例', 'A_last': '入选研报最晚的发布日（应 ≤ c）',
    'A_*_PREV、A_*_105': '同上各列，只用发布日在 [d_prev − 1, c]、(c − 105, c] 内的研报',
    'A_SHARE_<类>_K5、A_POOL_EARN_K5、A_PRES_EARN_K5、A_SHARE_EARN_K3': '同上，只在 K ≥ 5（或 ≥ 3）时有定义（回归用）',
    'A_SHARE_EARN_PREV_K5、A_SHARE_EARN_105_K5': '同上，只在对应批次 K ≥ 5 时有定义',
    'B_lo、B_hi': '口径乙窗口 [d − 28, d − 9] 的下界、上界（上界 = c）',
    'B_NSEL、B_N': '口径乙：窗口内每家券商最新一份的入选研报篇数（含图为空的）、其中图非空的篇数 N',
    'B_SHARE_<类>、B_POOL_EARN、B_PRES_EARN、B_last': '同口径甲的定义，用口径乙的入选研报',
    'B_LN_NB、B_LN_UNITS、B_AGE_MEAN': 'ln(N)、ln(图非空入选研报 m 的均值)、入选研报（含图为空的）发布日距 c 的平均天数',
    'B_*_W30': '同上各列，窗口 [d − 38, d − 9]',
    'B_SHARE_EARN_N2 / _N3、B_POOL_EARN_N2 / _N3、B_SHARE_EARN_W30_N2 / _N3、B_POOL_EARN_W30_N2 / _N3': '只在对应批次 N ≥ 2 / ≥ 3 时有定义（回归用）',
    'in_<门槛>_<被解释变量>_spec1..4': '是否进入该门槛（K5、N2、N3）、该被解释变量设定①–④的主回归样本',
}


def write_readme(out):
    lines = [f'{STUDY} 输出说明（运行时自动生成）', '',
             '盈利与业绩类因素占比的公司层面均值 → 披露前预测离散度、财报期累计超额回报、波动率、特质波动率、异常成交额：公司 × 财报披露事件面板。',
             '事件、被解释变量、市值、行业、口径甲的控制变量取自 category_divergence_cos_event 的 panel.parquet；口径全文见 '
             'src/studies/category_earnshare_event/__init__.py 开头。', '', '文件：']
    lines += [f'  {k}：{v}' for k, v in FILES.items()]
    lines += ['', 'panel.parquet 的列：'] + [f'  {k}：{v}' for k, v in COLS.items()]
    lines += ['', '回归设定：' + '；'.join(f'{"①②③④"[k - 1]} {v}' for k, v in SPEC_NOTE.items()) + '。',
              '控制变量：口径甲 ' + '、'.join(CTRL_A) + '（上游）；口径乙 ' + '、'.join(ctrl_b()) + '（按口径乙的入选研报重算）。',
              '口径甲稳健性（③、④ 上各一次，门槛 K5，K3 一项除外）：' + '；'.join(f'{k} {lab}' + (f'（只对 {"、".join(o)}）' if o else '')
                                                         for k, lab, o, _ in A_ROBUST) + '。',
              '口径乙稳健性（③、④ 上各一次，N2、N3 都做）：' + '；'.join(f'{k} {lab}' + (f'（只对 {"、".join(o)}）' if o else '')
                                                       for k, lab, o, _ in B_ROBUST) + '。',
              '补充对照（口径甲 K5，①–④）：把 A_SHARE_EARN_K5 换成 ' + '、'.join(f'A_SHARE_{k}_K5（{CAT_NAME[k]}）' for k in COMPARE) + '。']
    (out / '说明.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.studies.category_earnshare_event import selfcheck
    t0 = time.perf_counter()
    xr, rep_file = E.load_reports(sample, version)
    ev, ev_file = load_event_panel(sample, version)
    vv, sel = event_vars(xr, ev)
    P = ev.merge(vv, on='event_id', how='left', validate='1:1')
    for col in ('A_last', 'A_last_PREV', 'A_last_105', 'B_last', 'B_last_W30'):
        m = P[col].notna()
        if not (P.loc[m, col] <= P.loc[m, 'c']).all():
            raise SystemExit(f'{col}：入选研报晚于截止日 c')
    if not (P.B_hi == P.c).all() or not (P.B_hi_W30 == P.c).all():
        raise SystemExit('口径乙窗口上界不等于 c')
    if not P.A_SHARE_EARN_K5.notna().eq(P.CD_B5.notna()).all() or not (P.A_K == P.n_sel_nonempty).all():
        raise SystemExit('口径甲 K ≥ 5 的事件集合与上游 CD_B5 不一致，或 K 与上游 n_sel_nonempty 不一致')
    print(f'研报 {len(xr)} 篇；事件 {len(P)} 个；口径甲 K5 {int(P.A_SHARE_EARN_K5.notna().sum())} 个、K3 {int(P.A_SHARE_EARN_K3.notna().sum())} 个；'
          f'口径乙 N2 {int(P.B_SHARE_EARN_N2.notna().sum())} 个、N3 {int(P.B_SHARE_EARN_N3.notna().sum())} 个（{time.perf_counter() - t0:.1f} 秒）')
    reg, terms, samp = regress(P)
    P = pd.concat([P, pd.DataFrame({f'in_{th}_{y}_spec{no}': P.event_id.isin(key) for (th, y, no), key in samp.items()})], axis=1)
    res = dict(reg=reg, reg_terms=terms, sample_steps=sample_steps(P, samp), desc_vars=describe(P), desc_corr=correlations(P))
    out.mkdir(parents=True, exist_ok=True)
    P.to_parquet(out / 'panel.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1),
               upstream=dict(reports=rep_file.as_posix(), event_panel=ev_file.as_posix(), event_panel_columns=UP_COLS),
               n_reports=len(xr), n_events=len(P), n_selected_rows={b: int((sel.batch == b).sum()) for b in sel.batch.unique()},
               events_by_threshold={th: {t: int(((P.etype == t) & (P[col] >= mn)).sum()) for t in ETYPES} for th, (col, mn, _) in SAMPLE_DEF.items()},
               params=dict(categories=CATS, a_variants=A_VARIANTS, a_thresholds=A_THS,
                           b_batches={k or 'main': dict(window_rel_d=v[0], note=v[1]) for k, v in B_BATCHES.items()}, b_thresholds=B_THS,
                           selection_sort=C.SEL_SORT, controls_a=CTRL_A, controls_b=ctrl_b(),
                           specs={k: dict(fe=v[0], with_controls=v[1], note=SPEC_NOTE[k]) for k, v in SPECS.items()},
                           a_robust=[dict(key=k, label=lab, only=o, change=ch) for k, lab, o, ch in A_ROBUST],
                           b_robust=[dict(key=k, label=lab, only=o, change=ch) for k, lab, o, ch in B_ROBUST], compare=COMPARE,
                           cluster='stock_code', regression_function='category_divergence_volume.compute.reg（src.ols.fit）'),
               n_regressions=len(reg), files=FILES)
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    write_readme(out)
    selfcheck.main(out)
    print(f'输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return res
