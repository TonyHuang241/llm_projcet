"""category_divergence_cos_event 的主流程：披露日 → 合并成事件 → 每个事件截至 c = d − 9 的余弦分歧度和控制变量、预测窗口内的预测离散度、
财报期的市场变量 → 主回归和稳健性 → 样本步骤、描述统计 → 写输出，最后运行独立自检（口径见本目录 __init__.py 开头）。

复用（只调用、不修改）：入选规则的排序键 category_divergence_monthly.compute.SEL_SORT 和 one_snapshot（n_sel、n_sel_nonempty、AGE_MEAN、
units_mean）；余弦分歧度 category_divergence_cos_abvol.compute.cos_snapshot；预测表 category_divergence_monthly.afd 的 load_est、valid_rows、
to_long、summarize、finish；日行情 category_divergence_volume.compute.Market（常数 MAX_GAP、BASE、MIN_BASE）；日度因子
category_divergence_cos_outcomes.factors 的 load_market、build_factors、RF_DAY；带截距 OLS category_divergence_cos_outcomes.outcomes.ols；
行业 forecast_accuracy.sample.load_industry；回归 category_divergence_volume.compute.reg；缩尾 src.ols.winsor。"""
import json
import time

import numpy as np
import pandas as pd

from src.config import DAILY
from src.ols import stars, winsor
from src.studies.category_divergence_cos_abvol import compute as K
from src.studies.category_divergence_cos_outcomes import factors as FA
from src.studies.category_divergence_cos_outcomes.outcomes import ols as ols_b
from src.studies.category_divergence_monthly import afd as A
from src.studies.category_divergence_monthly import compute as C
from src.studies.category_divergence_volume import compute as V

STUDY = 'category_divergence_cos_event'
CSV_KW = dict(index=False, encoding='utf-8-sig', lineterminator='\n')
UP_REPORTS = 'category_divergence_monthly'
FIN = 'data/market_data/financial_data.parquet'
RPT = {'20231231': '年报', '20240331': '一季报', '20240630': '中报', '20240930': '三季报'}
MERGED = '年报和一季报合并'
ETYPES = ['年报', MERGED, '一季报', '中报', '三季报']
ANNUAL_TYPES = ['年报', MERGED]
YEAR_START = '20240101'
MERGE_DAYS = 8  # 两次披露相隔不超过这么多个日历日的合并
CUT_LAG = 9  # 截止日 c = d − 9
WIN = {'W': (-8, -2), 'W14': (-15, -2), 'WL': (-7, -1)}  # 预测窗口（相对 d 的日历日，含两端）
PRE_DAYS = 105  # 此前的预测离散度、CD_105 的回看：(c − 105, c]
FY, FY_ROB = 2024, 2025
MIN_N, MIN_N_HIGH = K.MIN_N, K.MIN_N_HIGH  # 3、5
MINB, MINB_ROB = A.MIN_AFD_BROKERS, 3
WIN_P = 0.01
MAX_GAP, BASE, MIN_BASE = V.MAX_GAP, V.BASE, V.MIN_BASE  # 5、(−60, −11)、30
EST = (-250, -11)
MIN_EST = 120
RF_DAY = FA.RF_DAY
CAR_WIN = {'': (-1, 1), '_02': (0, 2)}
VOL_WIN = {'': (-1, 1), '_04': (0, 4)}
AB_WIN = {'': (-1, 1), '_02': (0, 2)}

X, X3, XP, X105 = 'CD_B5', 'CD_B3', 'CD_PREV', 'CD_105'
CTRL = ['LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']
CTRL_OF = {X: CTRL, X3: CTRL, XP: ['LN_MKCAP', 'LN_NB_PREV', 'LN_UNITS_PREV', 'AGE_MEAN_PREV'],
           X105: ['LN_MKCAP', 'LN_NB_105', 'LN_UNITS_105', 'AGE_MEAN_105']}
FE_E, FE_SW, FE_F = 'etype', 'sw', 'stock_code'
SPECS = {1: ([FE_E], False), 2: ([FE_E], True), 3: ([FE_E, FE_SW], True), 4: ([FE_F, FE_E], True)}  # (固定效应, 是否加控制变量)
SPEC_NOTE = {1: '财报期 FE，无控制变量', 2: '① + 控制变量', 3: '② + 申万一级行业 FE', 4: '公司 + 财报期 FE + 控制变量'}
YS = ['AFD_W', 'CAR_CAPM', 'CAR_FF3', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E']
Y_NAME = {'AFD_W': '披露前预测离散度（缩尾）', 'CAR_CAPM': '财报期 CAPM 累计超额回报', 'CAR_FF3': '财报期 FF3 累计超额回报',
          'LN_VOL_E': '财报期波动率（对数）', 'LN_IVOL_E': '财报期特质波动率（对数）', 'AB_E': '财报期异常成交额'}
# 稳健性：(键, 说明, 适用的被解释变量, 改动)；改动 dict 的键：x、y、drop_annual、add_ctrl
GENERAL = [('B3', '图非空研报至少 3 篇（CD_B3）', dict(x=X3)),
           ('PREV', '只用上次披露以来的研报（CD_PREV，控制变量按同一批研报重算）', dict(x=XP)),
           ('L105', '只用截止日前 105 天内的研报（CD_105，控制变量按同一批研报重算）', dict(x=X105)),
           ('no_annual', '去掉年报类事件（年报、年报和一季报合并）', dict(drop_annual=True))]
SPECIFIC = {
    'AFD_W': [('minb3', '预测至少 3 家券商（AFD_B3_W）', dict(y='AFD_B3_W')), ('ln', 'ln(1 + AFD)（未缩尾原值取对数）', dict(y='LN_AFD')),
              ('raw', '未缩尾（AFD）', dict(y='AFD')), ('fy2025', '目标年度 2025（AFD25_W）', dict(y='AFD25_W')),
              ('w14', '14 天窗口 [d − 15, d − 2]（AFD14_W）', dict(y='AFD14_W')),
              ('wlit', '字面窗口 [d − 7, d − 1]（AFDL_W）', dict(y='AFDL_W')),
              ('add_pre', '加控制此前的预测离散度 AFD_PRE_W', dict(add_ctrl=['AFD_PRE_W']))],
    'CAR_CAPM': [('win', '窗口 [0, +2]（CAR_CAPM_02）', dict(y='CAR_CAPM_02'))],
    'CAR_FF3': [('win', '窗口 [0, +2]（CAR_FF3_02）', dict(y='CAR_FF3_02'))],
    'LN_VOL_E': [('win', '窗口 [0, +4]（LN_VOL_E04）', dict(y='LN_VOL_E04')),
                 ('add_pre', '加控制事件前波动率 LN_VOL_PRE', dict(add_ctrl=['LN_VOL_PRE']))],
    'LN_IVOL_E': [('win', '窗口 [0, +4]（LN_IVOL_E04）', dict(y='LN_IVOL_E04')),
                  ('add_pre', '加控制事件前特质波动率 LN_IVOL_PRE', dict(add_ctrl=['LN_IVOL_PRE']))],
    'AB_E': [('win', '窗口 [0, +2]（AB_E02）', dict(y='AB_E02'))],
}
AFD_W_VARS = ['AFD', 'AFD_B3', 'AFD25', 'AFD14', 'AFDL', 'AFD_PRE']  # 缩尾的版本（列名加 _W）


def day(s, k=0):
    return (pd.Timestamp(s) + pd.Timedelta(days=k)).strftime('%Y%m%d')


# ---------------------------------------------------------------- 上游、披露与事件
def load_reports(sample, version):
    from src.config import study_dir
    f = study_dir(UP_REPORTS, sample, version) / 'reports.parquet'
    if not f.exists():
        raise SystemExit(f'缺少 {f}。请先运行 python run.py study {UP_REPORTS} --sample {sample} --version {version}')
    x = pd.read_parquet(f)
    if not (x.m == x[C.MCOLS].sum(axis=1)).all():
        raise SystemExit('reports.parquet 的 m 列不等于五类数量之和')
    if x.report_id.duplicated().any():
        raise SystemExit('reports.parquet 的 report_id 有重复')
    if x.date.min() < YEAR_START:
        raise SystemExit('reports.parquet 有 2024-01-01 之前的研报')
    return x, f


def load_disclosures(codes):
    """326 家公司 × 四个报告期的披露日（长表 code、report_date、d、rtype）。缺失或重复就报错。"""
    f = pd.read_parquet(FIN, columns=['code', 'report_date', 'date'])
    f = f[f.code.isin(set(codes)) & f.report_date.isin(set(RPT))]
    if f.duplicated(['code', 'report_date']).any():
        raise SystemExit('财务表同一公司同一报告期有多行')
    if len(f) != 4 * len(codes):
        raise SystemExit(f'披露日不全：{len(f)} 行，应为 {4 * len(codes)}')
    if not f.date.str.fullmatch(r'\d{8}').all():
        raise SystemExit('披露日不是 YYYYMMDD')
    return f.rename(columns={'date': 'd'}).assign(rtype=f.report_date.map(RPT)).sort_values(['code', 'd', 'report_date']).reset_index(drop=True)


def make_events(ds, code2stock):
    """同一公司按披露日排序；与当前事件第一次披露相隔不超过 MERGE_DAYS 个日历日的并入该事件，日期取较早的一个。
    返回事件表：event_id、code、stock_code、etype、d、d_last（事件内最晚的披露日）、report_dates、n_disc、c、w_lo、w_hi、d_prev（上一个事件的
    d_last）、prev_lo（= d_prev − 1）、gap_days（事件内两次披露相隔的天数）。"""
    rows = []
    for c, g in ds.groupby('code', sort=True):
        groups, cur = [], []
        for r in g.itertuples(index=False):
            if cur and (pd.Timestamp(r.d) - pd.Timestamp(cur[0].d)).days <= MERGE_DAYS:
                cur.append(r)
            else:
                if cur:
                    groups.append(cur)
                cur = [r]
        groups.append(cur)
        prev_last = None
        for k in groups:
            types = [r.rtype for r in k]
            if len(k) == 1:
                tp = types[0]
            elif sorted(types) == sorted(['年报', '一季报']):
                tp = MERGED
            else:
                raise SystemExit(f'{c}：意外的合并 {types}')
            d0, d1 = min(r.d for r in k), max(r.d for r in k)
            rows.append(dict(event_id=f'{c}_{min(r.report_date for r in k)}', code=c, stock_code=code2stock[c], etype=tp, d=d0, d_last=d1,
                             report_dates='+'.join(r.report_date for r in k), n_disc=len(k),
                             gap_days=(pd.Timestamp(d1) - pd.Timestamp(d0)).days,
                             d_prev=prev_last, prev_lo=day(prev_last, -1) if prev_last else None))
            prev_last = d1
    ev = pd.DataFrame(rows)
    ev['c'] = [day(d, -CUT_LAG) for d in ev.d]
    for k, (a, b) in WIN.items():
        ev[f'{k.lower()}_lo'] = [day(d, a) for d in ev.d]
        ev[f'{k.lower()}_hi'] = [day(d, b) for d in ev.d]
    ev['pre_lo_excl'] = [day(c, -PRE_DAYS) for c in ev.c]  # (c − 105, c]：发布日 > pre_lo_excl
    if not (ev.c < ev.w_lo).all() or not (ev.w_hi < [day(d, -1) for d in ev.d]).all():
        raise SystemExit('截止日、预测窗口与披露期有重叠')
    if not (ev.d_prev.isna() | (ev.prev_lo.fillna('') <= ev.c)).all():
        raise SystemExit('上次披露期晚于截止日')
    return ev


# ---------------------------------------------------------------- 入选研报与分歧度
SNAP = ['n_sel', 'n_sel_nonempty', 'AGE_MEAN', 'units_mean']
VARIANTS = {'': 'all', '_PREV': 'prev', '_105': 'l105'}


def select_event(g, c, lo=None, lo_excl=None):
    """一家公司的研报 g（已按 SEL_SORT 排好）中发布日 ≤ c（且 ≥ lo、> lo_excl）的，每家券商取最新一份；age = c − 发布日（天）。"""
    ok = g.date <= c
    if isinstance(lo, str):  # 当年第一个事件没有上次披露日（itertuples 里为 NaN），不设下限
        ok &= g.date >= lo
    if lo_excl is not None:
        ok &= g.date > lo_excl
    sel = g[ok].groupby('broker', sort=False).tail(1)
    return sel.assign(age=(pd.Timestamp(c) - pd.to_datetime(sel.date, format='%Y%m%d')).dt.days)


def event_cd(xr, ev):
    """每个事件三种入选口径（全部、上次披露以来、105 天）的 n_sel、n_sel_nonempty、AGE_MEAN、units_mean 和余弦分歧度。"""
    xs = xr.sort_values(C.SEL_SORT, kind='mergesort', na_position='first')
    by = {sc: g for sc, g in xs.groupby('stock_code', sort=False)}
    rows, sels = [], []
    for r in ev.itertuples(index=False):
        g = by.get(r.stock_code, xs.iloc[:0])
        rec = {'event_id': r.event_id}
        for suf, kind in VARIANTS.items():
            if kind == 'all':
                sel = select_event(g, r.c)
            elif kind == 'prev':
                sel = select_event(g, r.c, lo=r.prev_lo)
            else:
                sel = select_event(g, r.c, lo_excl=r.pre_lo_excl)
            if len(sel):
                snap = C.one_snapshot(r.stock_code, f'{r.c[:4]}-{r.c[4:6]}', sel, permute=False)
                cs = K.cos_snapshot(sel)
                if cs['n_cd'] != snap['n_sel_nonempty']:
                    raise SystemExit('cos_snapshot 的 n_cd 与 one_snapshot 的 n_sel_nonempty 不一致')
            else:
                snap, cs = dict(n_sel=0, n_sel_nonempty=0), dict(CD_S=np.nan, CD_S_B5=np.nan)
            rec.update({f'{k}{suf}': snap.get(k, np.nan) for k in SNAP})
            if kind == 'all':
                rec.update(CD_B3=cs['CD_S'], CD_B5=cs['CD_S_B5'], sel_last_date=sel.date.max() if len(sel) else None)
                sels.append(sel.assign(event_id=r.event_id))
            elif kind == 'prev':
                rec['CD_PREV'] = cs['CD_S_B5']
            else:
                rec['CD_105'] = cs['CD_S_B5']
        rows.append(rec)
    out = pd.DataFrame(rows)
    for suf in VARIANTS:
        for k in ('n_sel', 'n_sel_nonempty'):
            out[f'{k}{suf}'] = out[f'{k}{suf}'].fillna(0).astype('int64')
    return out, pd.concat(sels, ignore_index=True)


# ---------------------------------------------------------------- 预测离散度
def event_afd(ev, codes):
    """每个事件、每个口径的 N、MEAN、SDF、AFD、CUT。口径：AFD（W、2024、≥ 2 家）、AFD_B3（W、2024、≥ 3 家）、AFD25（W、2025）、
    AFD14（[d − 15, d − 2]、2024）、AFDL（[d − 7, d − 1]、2024）、AFD_PRE（(c − 105, c]、2024）。"""
    first = pd.Timestamp(min(ev.pre_lo_excl.min(), ev.w14_lo.min())).to_period('M')
    last = pd.Timestamp(ev.wl_hi.max()).to_period('M')
    months = [str(p) for p in pd.period_range(first, last, freq='M')]
    est, files = A.load_est(months)
    lg = A.to_long(A.valid_rows(est, codes), 'EPS')
    dts = lg.RPT_DT.dt.strftime('%Y%m%d')
    lg = lg.assign(dstr=dts)
    by = {c: g for c, g in lg.groupby('SEC_CD', sort=False)}
    spec = {'AFD': ('w', FY, MINB), 'AFD_B3': ('w', FY, MINB_ROB), 'AFD25': ('w', FY_ROB, MINB), 'AFD14': ('w14', FY, MINB),
            'AFDL': ('wl', FY, MINB), 'AFD_PRE': ('pre', FY, MINB)}
    out = ev[['event_id']].copy()
    lasts = {}
    for name, (wk, year, minb) in spec.items():
        parts = []
        for r in ev.itertuples(index=False):
            g = by.get(r.code)
            if g is None:
                continue
            g = g[g.ty == year]
            if wk == 'pre':
                s = g[(g.dstr > r.pre_lo_excl) & (g.dstr <= r.c)]
            else:
                s = g[(g.dstr >= getattr(r, f'{wk}_lo')) & (g.dstr <= getattr(r, f'{wk}_hi'))]
            last_rows = s.groupby('ORG_CL', sort=False).tail(1)
            if len(last_rows):
                parts.append(last_rows.assign(event_id=r.event_id))
        la = pd.concat(parts, ignore_index=True)
        lasts[name] = la
        sm = A.summarize(la, 'event_id')
        f = A.finish(sm.reindex(out.event_id), minb, 'eps')
        for k in ('N', 'MEAN', 'SDF', 'AFD', 'CUT'):
            col = name if k == 'AFD' else f'{k}_{name}'
            out[col] = f[k].to_numpy()
    info = dict(months=months, n_est_rows=len(est), n_long_rows=len(lg), n_forecasts_used={k: len(v) for k, v in lasts.items()})
    return out, files, info


# ---------------------------------------------------------------- 市场变量
def load_factors():
    d, cal, rets = FA.load_market()
    F, _, _ = FA.build_factors(d, cal, rets)
    return F


def event_market(ev, mk, F):
    """每个事件：第 0 天、gap、status；β（CAPM、FF3）；CAR、VOL、IVOL、AB 的各窗口；事件前 VOL_PRE、IVOL_PRE。"""
    fac = F.set_index('date')[['MKT', 'SMB', 'HML']]
    rows = []
    for r in ev.itertuples(index=False):
        s = mk.by.get(r.code)
        rec = {}
        if s is None:
            rec['mkt_status'] = 'no_data'
            rows.append(rec)
            continue
        dt, n = s['date'], len(s['date'])
        i0 = int(np.searchsorted(dt, r.d, 'left'))
        if i0 >= n:
            rec['mkt_status'] = 'no_day0'
            rows.append(rec)
            continue
        gap = int(s['ci'][i0]) - mk.first_cal_on_or_after(r.d)
        rec.update(day0=dt[i0], gap=gap)
        if gap > MAX_GAP:
            rec['mkt_status'] = 'gap_gt5'
            rows.append(rec)
            continue
        rec['mkt_status'] = 'ok'
        ret = s['ret']
        f = fac.reindex(dt).to_numpy(float)
        # β
        lo, hi = i0 + EST[0], i0 + EST[1]
        idx = np.arange(max(lo, 0), hi + 1) if hi >= 0 else np.array([], dtype=int)
        idx = idx[np.isfinite(ret[idx]) & np.isfinite(f[idx]).all(axis=1)] if len(idx) else idx
        rec['n_est'] = len(idx)
        rec['est_first'] = dt[idx[0]] if len(idx) else None
        rec['est_last'] = dt[idx[-1]] if len(idx) else None
        b1 = b3 = None
        if len(idx) >= MIN_EST:
            ex = ret[idx] - RF_DAY
            b1 = ols_b(ex, f[idx, :1])[0]
            b3, ssr = ols_b(ex, f[idx])
            rec['BETA_CAPM'] = float(b1[0])
            rec.update(B_MKT=float(b3[0]), B_SMB=float(b3[1]), B_HML=float(b3[2]))
            rec['VOL_PRE'] = 100 * float(ret[idx].std(ddof=1))
            rec['IVOL_PRE'] = 100 * float(np.sqrt(ssr / (len(idx) - 4)))
        # 事件窗口
        def win(a, b):
            w = np.arange(i0 + a, i0 + b + 1)
            if w.min() < 0 or w.max() >= n or not np.isfinite(ret[w]).all() or not np.isfinite(f[w]).all():
                return None
            return w
        for suf, (a, b) in CAR_WIN.items():
            w = win(a, b)
            if w is not None and b1 is not None:
                ex = ret[w] - RF_DAY
                rec[f'CAR_CAPM{suf}'] = 100 * float((ex - b1[0] * f[w, 0]).sum())
                rec[f'CAR_FF3{suf}'] = 100 * float((ex - f[w] @ b3).sum())
        for suf, (a, b) in VOL_WIN.items():
            w = win(a, b)
            if w is not None:
                rec[f'VOL_E{suf}'] = 100 * float(np.sqrt((ret[w] ** 2).mean()))
                if b3 is not None:
                    ar = ret[w] - RF_DAY - f[w] @ b3
                    rec[f'IVOL_E{suf}'] = 100 * float(np.sqrt((ar ** 2).mean()))
        b0, b1i = i0 + BASE[0], i0 + BASE[1]
        bidx = np.arange(max(b0, 0), b1i + 1) if b1i >= 0 else np.array([], dtype=int)
        bval = bidx[s['valid'][bidx]] if len(bidx) else bidx
        rec['n_base'] = len(bval)
        for suf, (a, b) in AB_WIN.items():
            w = np.arange(i0 + a, i0 + b + 1)
            if len(bval) >= MIN_BASE and w.min() >= 0 and w.max() < n and s['valid'][w].all():
                rec[f'AB_E{suf}'] = float(np.log(s['money'][w].mean() / s['money'][bval].mean()))
        if i0 >= 1 and i0 + 1 < n:
            rec['date_m1'], rec['date_p1'] = dt[i0 - 1], dt[i0 + 1]
        rows.append(rec)
    cols = ['mkt_status', 'day0', 'gap', 'date_m1', 'date_p1', 'n_est', 'est_first', 'est_last', 'BETA_CAPM', 'B_MKT', 'B_SMB', 'B_HML',
            'CAR_CAPM', 'CAR_FF3', 'CAR_CAPM_02', 'CAR_FF3_02', 'VOL_E', 'IVOL_E', 'VOL_E_04', 'IVOL_E_04', 'VOL_PRE', 'IVOL_PRE',
            'n_base', 'AB_E', 'AB_E_02']
    out = pd.DataFrame(rows, index=ev.index).reindex(columns=cols)
    return out.rename(columns={'AB_E_02': 'AB_E02'})


def mkcap_at(ev, mk):
    """c 当日或之前最近一个 traded 日的总市值。"""
    mk_v, md = [], []
    for c, cut in zip(ev.code, ev.c):
        s = mk.by.get(c)
        i = int(np.searchsorted(s['date'], cut, 'right')) - 1 if s is not None else -1
        mk_v.append(float(s['mkcap'][i]) if i >= 0 else np.nan)
        md.append(s['date'][i] if i >= 0 else None)
    return pd.DataFrame({'mkcap': mk_v, 'mkcap_date': md}, index=ev.index)


# ---------------------------------------------------------------- 面板
def build_panel(ev, cd, afd, mkt, mkc, sw):
    P = ev.join(mkt).join(mkc)
    P = P.merge(cd, on='event_id', how='left', validate='1:1').merge(afd, on='event_id', how='left', validate='1:1')
    P['sw'] = P.code.map(sw)
    P['LN_MKCAP'] = np.log(P.mkcap.where(P.mkcap > 0))
    for suf in VARIANTS:
        nb = P[f'n_sel_nonempty{suf}'].astype(float)
        P[f'LN_NB{suf}'] = np.log(nb.where(nb > 0))
        P[f'LN_UNITS{suf}'] = np.log(P[f'units_mean{suf}'].astype(float))
    P['LN_AFD'] = np.log1p(P.AFD)
    cut = {}
    for v in AFD_W_VARS:  # 各自在有定义的全部事件上取 1%、99% 分位
        base = P[v].dropna()
        lo, hi = base.quantile([WIN_P, 1 - WIN_P]).to_numpy()
        w = winsor(base, WIN_P)
        assert np.isclose(w.min(), lo) and np.isclose(w.max(), hi)
        P[f'{v}_W'] = P[v].clip(lo, hi)
        cut[v] = dict(p01=float(lo), p99=float(hi), n_base=int(len(base)), n_clipped_low=int((base < lo).sum()),
                      n_clipped_high=int((base > hi).sum()))
    for a, b in (('VOL_E', 'LN_VOL_E'), ('IVOL_E', 'LN_IVOL_E'), ('VOL_E_04', 'LN_VOL_E04'), ('IVOL_E_04', 'LN_IVOL_E04'),
                 ('VOL_PRE', 'LN_VOL_PRE'), ('IVOL_PRE', 'LN_IVOL_PRE')):
        v = P[a].astype(float)
        P[b] = np.log(v.where(v > 0))
    P['is_annual'] = P.etype.isin(ANNUAL_TYPES)
    P['etype_order'] = P.etype.map(ETYPES.index)
    return P.sort_values(['stock_code', 'd'], kind='mergesort').reset_index(drop=True), cut


# ---------------------------------------------------------------- 回归
def reg_list():
    """全部回归：(被解释变量组, case, case_name, spec, y, x, 控制变量, 固定效应, 是否去年报类)。"""
    out = []
    for yb in YS:
        for no, (fe, has_c) in SPECS.items():
            out.append((yb, 'main', SPEC_NOTE[no], no, yb, X, CTRL if has_c else [], fe, False))
        for key, lab, ch in GENERAL + SPECIFIC[yb]:
            for no in (3, 4):
                fe, _ = SPECS[no]
                x = ch.get('x', X)
                ctrl = list(CTRL_OF[x]) + ch.get('add_ctrl', [])
                out.append((yb, key, lab, no, ch.get('y', yb), x, ctrl, fe, ch.get('drop_annual', False)))
    return out


def regress(P):
    rows, terms, samples = [], [], {}
    for yb, case, lab, no, y, x, ctrl, fe, drop_a in reg_list():
        d = P[~P.is_annual] if drop_a else P
        core, trows, s = V.reg(d, y, x, ctrl, fe, 'stock_code')
        r = dict(y_group=yb, y_group_name=Y_NAME[yb], case=case, case_name=lab, spec=no, y=y, x=x, controls_list='+'.join(ctrl) or '无',
                 fe_list='+'.join(fe), fe_etype=int(FE_E in fe), fe_industry=int(FE_SW in fe), fe_firm=int(FE_F in fe),
                 drop_annual=int(drop_a))
        for k in ('coef', 'se', 't', 'p', 'n', 'n_firms', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd', 'k'):
            r[k] = core.get(k, np.nan)
        r['stars'] = stars(r['p']) if np.isfinite(r['p']) else ''
        rows.append(r)
        terms += [dict(y_group=yb, case=case, spec=no, y=y, term=t['X'], is_core=int(t['X'] == x), coef=t['coef'], se=t['se'], t=t['t'],
                       p=t['p'], stars=stars(t['p']), n=t['n'], n_clusters=t['n_clusters'], r2=t['r2'], adj_r2=t['adj_r2']) for t in trows]
        if case == 'main':
            samples[(yb, no)] = set(d.loc[s.index, 'event_id']) if s is not None else set()
    return pd.DataFrame(rows), pd.DataFrame(terms), samples


# ---------------------------------------------------------------- 样本步骤、描述统计
def sample_steps(P, samples):
    rows = []

    def add(step, f):
        r = {'step': step}
        for t in ETYPES:
            r[t] = int(f(P[P.etype == t]))
        r['合计'] = int(f(P))
        rows.append(r)
    add('1 事件数', len)
    add('2 截止日前有样本研报的事件', lambda d: (d.n_sel > 0).sum())
    add('3 CD_B3 有定义（图非空入选研报 ≥ 3 篇）', lambda d: d[X3].notna().sum())
    add('4 CD_B5 有定义（主口径，≥ 5 篇）', lambda d: d[X].notna().sum())
    add('5 CD_PREV 有定义', lambda d: d[XP].notna().sum())
    add('6 CD_105 有定义', lambda d: d[X105].notna().sum())
    add('7 市场变量 status = ok（第 0 天与披露日相差不超过 5 个交易日）', lambda d: (d.mkt_status == 'ok').sum())
    for v in ['AFD', 'CAR_CAPM', 'CAR_FF3', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E']:
        add(f'8 全部事件中 {v} 有定义', lambda d, v=v: d[v].notna().sum())
    for v in ['AFD', 'CAR_CAPM', 'CAR_FF3', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E']:
        add(f'9 CD_B5 有定义的事件中 {v} 有定义', lambda d, v=v: (d[X].notna() & d[v].notna()).sum())
    add('10 CD_B5 有定义且控制变量、行业都有定义', lambda d: (d[X].notna() & d[CTRL + ['sw']].notna().all(axis=1)).sum())
    for (yb, no), key in samples.items():
        add(f'11 {yb} 设定{"①②③④"[no - 1]} 回归样本', lambda d, key=key: d.event_id.isin(key).sum())
    return pd.DataFrame(rows)


DESC_VARS = ['CD_B5', 'CD_B3', 'CD_PREV', 'CD_105', 'AFD', 'AFD_W', 'LN_AFD', 'N_AFD', 'AFD_PRE', 'AFD_PRE_W', 'CAR_CAPM', 'CAR_FF3',
             'VOL_E', 'IVOL_E', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E', 'LN_VOL_PRE', 'LN_IVOL_PRE', 'BETA_CAPM', 'B_MKT', 'LN_MKCAP', 'LN_NB',
             'LN_UNITS', 'AGE_MEAN', 'n_sel', 'n_sel_nonempty', 'mkcap']


def dist(v):
    v = pd.to_numeric(v, errors='coerce').astype(float).dropna()
    q = v.quantile([0.01, 0.25, 0.5, 0.75, 0.99]).to_numpy() if len(v) else np.full(5, np.nan)
    return dict(n=len(v), mean=v.mean(), sd=v.std(ddof=1), min=v.min(), p01=q[0], p25=q[1], p50=q[2], p75=q[3], p99=q[4], max=v.max())


def describe(P):
    """sample：cd5 = CD_B5 有定义的事件（主样本），all = 全部事件。N_AFD 只在 AFD 有定义的行上统计。"""
    rows = []
    for skey, sname, S in (('cd5', 'CD_B5 有定义的事件（主样本）', P[P[X].notna()]), ('all', '全部事件', P)):
        for g, d in [('合计', S)] + [(t, S[S.etype == t]) for t in ETYPES]:
            for var in DESC_VARS:
                v = d[var][d.AFD.notna()] if var == 'N_AFD' else d[var]
                rows.append(dict(sample=skey, sample_name=sname, group=g, variable=var, **dist(v)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 输出说明
COLS = {
    'event_id': '事件编号 = 6 位代码_事件内最早的报告期', 'code': '6 位代码', 'stock_code': '股票代码（带交易所后缀）',
    'etype': '事件类型：年报、年报和一季报合并、一季报、中报、三季报（财报期固定效应用）', 'etype_order': '事件类型的顺序号 0–4',
    'd': '披露日（合并事件取较早的一个）', 'd_last': '事件内最晚的披露日', 'report_dates': '事件包含的报告期', 'n_disc': '事件包含的披露次数',
    'gap_days': '事件内两次披露相隔的日历日数（单次披露为 0）', 'd_prev': '上一个事件的 d_last（当年第一个事件为空）',
    'prev_lo': 'd_prev − 1（CD_PREV 的研报下限，含）', 'c': '截止日 = d − 9', 'w_lo、w_hi': '预测窗口 W = [d − 8, d − 2]',
    'w14_lo、w14_hi': '14 天窗口 [d − 15, d − 2]', 'wl_lo、wl_hi': '字面窗口 [d − 7, d − 1]', 'pre_lo_excl': 'c − 105（此前预测离散度与 CD_105 的下限，不含）',
    'is_annual': '是否年报类事件（年报、年报和一季报合并）',
    'n_sel': '入选研报数：发布日 ≤ c、每家券商最新一份（含图为空的）', 'n_sel_nonempty': '其中图非空的篇数', 'AGE_MEAN': '入选研报发布日距 c 的平均天数',
    'units_mean': '图非空入选研报的平均因素个数 m', 'sel_last_date': '入选研报中最晚的发布日（应 ≤ c）',
    'CD_B3': '余弦分歧度（图非空入选研报 ≥ 3 篇）', 'CD_B5': '余弦分歧度（≥ 5 篇，主口径）',
    '*_PREV': '同上各列，只用发布日在 [d_prev − 1, c] 内的研报（CD_PREV 要求 ≥ 5 篇）', '*_105': '同上各列，只用 (c − 105, c] 内的研报（CD_105 要求 ≥ 5 篇）',
    'mkcap': 'c 当日或之前最近一个交易日的总市值（元）', 'mkcap_date': '上述取值日', 'sw': '申万一级行业',
    'LN_MKCAP': 'ln(mkcap)', 'LN_NB': 'ln(n_sel_nonempty)', 'LN_UNITS': 'ln(units_mean)', 'LN_NB_PREV、LN_UNITS_PREV、AGE_MEAN_PREV': 'CD_PREV 那批研报的控制变量',
    'LN_NB_105、LN_UNITS_105、AGE_MEAN_105': 'CD_105 那批研报的控制变量',
    'N_AFD、MEAN_AFD、SDF_AFD': 'W 内、目标年度 2024、每家券商最新一条 EPS 预测的券商数、均值（元）、样本标准差',
    'AFD': '100 × SDF_AFD ÷ |MEAN_AFD|（N_AFD ≥ 2 且 |均值| ≥ 0.10 元）', 'CUT_AFD': '券商数够但 |均值| < 0.10 元被剔除记 1',
    'AFD_B3': '同 AFD，至少 3 家', 'AFD25': '同 AFD，目标年度 2025', 'AFD14': '同 AFD，窗口 [d − 15, d − 2]', 'AFDL': '同 AFD，窗口 [d − 7, d − 1]',
    'AFD_PRE': '同 AFD，发布日在 (c − 105, c] 内', 'N_*、MEAN_*、SDF_*、CUT_*': '各口径的券商数、均值、标准差、剔除标记',
    '*_W': '缩尾版本：在该变量有定义的全部事件上取 1%、99% 分位', 'LN_AFD': 'ln(1 + AFD)（未缩尾）',
    'mkt_status': 'ok / gap_gt5（第 0 天与披露日相差超过 5 个交易日）/ no_day0 / no_data', 'day0': '第 0 天 = d 当日或之后第一个 traded 日',
    'gap': '第 0 天与 d 当日或之后第一个市场交易日相差的交易日数', 'date_m1、date_p1': '第 −1、+1 天',
    'n_est、est_first、est_last': 'β 估计窗口 [−250, −11] 内有日收益和因子的天数、首尾日期',
    'BETA_CAPM': 'CAPM β', 'B_MKT、B_SMB、B_HML': 'FF3 载荷', 'CAR_CAPM、CAR_FF3': '100 × [−1, +1] 异常收益之和（%）',
    'CAR_CAPM_02、CAR_FF3_02': '同上，[0, +2]', 'VOL_E、IVOL_E': '100 × sqrt([−1, +1] 日收益平方均值)、100 × sqrt(FF3 异常收益平方均值)',
    'VOL_E_04、IVOL_E_04': '同上，[0, +4]', 'LN_VOL_E、LN_IVOL_E、LN_VOL_E04、LN_IVOL_E04': '上面四列的自然对数',
    'VOL_PRE、IVOL_PRE、LN_VOL_PRE、LN_IVOL_PRE': '估计窗口日收益标准差 × 100、FF3 残差 sqrt(SSR ÷ (n − 4)) × 100 及其对数',
    'n_base': '基准期 [−60, −11] 的有效日数', 'AB_E': 'ln([−1, +1] 日均成交额 ÷ 基准期日均成交额)（基准期 ≥ 30 个有效日）', 'AB_E02': '同上，[0, +2]',
    'in_<被解释变量>_spec1..4': '是否进入该被解释变量设定①–④的回归样本',
}
FILES = {
    'panel.parquet': '每个 公司 × 财报披露事件 一行（326 家公司、1168 个事件），列见下。',
    'reg.csv': '每个回归一行：y_group（被解释变量组）、case（main = 基本设定；其余为稳健性键）、case_name、spec（1–4）、y、x、controls_list、fe_list、'
               'fe_etype / fe_industry / fe_firm（1 = 有该固定效应）、drop_annual、coef（CD 在回归样本内标准化后的系数）、se（按公司聚类 CR1）、t、p（t(G − 1)）、'
               'stars、n、n_firms、n_clusters、n_singletons（剔除的单例数）、r2、adj_r2、r2_within、y_mean、y_sd、k（设计矩阵秩）。',
    'reg_terms.csv': '每个回归的全部系数（CD 和每个控制变量；控制变量为原始单位；常数项和固定效应不列）：y_group、case、spec、y、term、is_core、coef、se、t、p、'
                     'stars、n、n_clusters、r2、adj_r2。',
    'sample_steps.csv': '样本步骤：每行一步，各列为五种事件类型和合计。',
    'desc_vars.csv': '描述统计：sample（cd5 = CD_B5 有定义的事件，即主样本；all = 全部事件）、group（合计或事件类型）、variable、n、mean、sd、min、p01、p25、p50、'
                     'p75、p99、max（分位数为线性插值）。N_AFD 只在 AFD 有定义的行上统计。',
    'selfcheck.csv': '独立自检（selfcheck.py）：item、expected、actual、ok、note。',
    'manifest.json': '参数、合并计数、预测文件清单、缩尾分位、自检汇总。',
}


def write_readme(out):
    lines = [f'{STUDY} 输出说明（运行时自动生成）', '',
             '余弦分歧度 → 披露前预测离散度、财报期累计超额回报、波动率、特质波动率、异常成交额：公司 × 财报披露事件面板。',
             '口径全文见 src/studies/category_divergence_cos_event/__init__.py 开头。', '', '文件：']
    lines += [f'  {k}：{v}' for k, v in FILES.items()]
    lines += ['', 'panel.parquet 的列：'] + [f'  {k}：{v}' for k, v in COLS.items()]
    lines += ['', '回归设定：' + '；'.join(f'{"①②③④"[k - 1]} {v}' for k, v in SPEC_NOTE.items()) + '。控制变量 = ' + '、'.join(CTRL) + '。',
              '稳健性（每项在设定③、④上各跑一次）：通用 ' + '；'.join(lab for _, lab, _ in GENERAL) + '。']
    for yb, lst in SPECIFIC.items():
        lines.append(f'  {yb} 专用：' + '；'.join(lab for _, lab, _ in lst) + '。')
    (out / '说明.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.studies.category_divergence_cos_event import selfcheck
    from src.studies.forecast_accuracy.sample import load_industry
    t0 = time.perf_counter()
    xr, rep_file = load_reports(sample, version)
    code2stock = dict(zip(xr.stock_code.str[:6], xr.stock_code))
    codes = sorted(code2stock)
    ds = load_disclosures(codes)
    ev = make_events(ds, code2stock)
    cd, sel = event_cd(xr, ev)
    print(f'研报 {len(xr)} 篇、公司 {len(codes)} 家；事件 {len(ev)} 个（{time.perf_counter() - t0:.1f} 秒）')
    afd, files, ainfo = event_afd(ev, codes)
    mk = V.Market()
    F = load_factors()
    mkt = event_market(ev, mk, F)
    mkc = mkcap_at(ev, mk)
    sw = load_industry().set_index('code').sw
    P, cut = build_panel(ev, cd, afd, mkt, mkc, sw)
    print(f'面板 {len(P)} 行（{time.perf_counter() - t0:.1f} 秒）')
    reg, terms, samp = regress(P)
    for (yb, no), key in samp.items():
        P[f'in_{yb}_spec{no}'] = P.event_id.isin(key)
    res = dict(reg=reg, reg_terms=terms, sample_steps=sample_steps(P, samp), desc_vars=describe(P))
    out.mkdir(parents=True, exist_ok=True)
    P.to_parquet(out / 'panel.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    gap = ds.assign(dt=pd.to_datetime(ds.d)).pivot(index='code', columns='rtype', values='dt')
    g = (gap['一季报'] - gap['年报']).dt.days
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1),
               upstream=dict(reports=rep_file.as_posix(), disclosures=FIN + '（列 code、report_date、date）', forecasts='src.config.EST_DIR',
                             daily=str(DAILY), factors='category_divergence_cos_outcomes.factors（重新计算）',
                             industry='forecast_accuracy.sample.load_industry'),
               n_reports=len(xr), n_companies=len(codes), n_disclosures=len(ds), n_events=len(P),
               events_by_type={t: int((P.etype == t).sum()) for t in ETYPES},
               merge_counts=dict(q1_same_day_as_annual=int((g == 0).sum()), q1_1_to_8_days_after_annual=int(((g >= 1) & (g <= 8)).sum()),
                                 q1_more_than_8_days_after=int((g > 8).sum()), q1_before_annual=int((g < 0).sum())),
               mkt_status=P.mkt_status.value_counts().to_dict(), winsor_cutoffs=cut, est_files=files, afd_info=ainfo,
               params=dict(merge_days=MERGE_DAYS, cut_lag=CUT_LAG, windows=WIN, pre_days=PRE_DAYS, fy=FY, fy_robust=FY_ROB,
                           min_reports=MIN_N_HIGH, min_reports_robust=MIN_N, afd_min_brokers=MINB, afd_min_brokers_robust=MINB_ROB,
                           afd_mean_cut=A.CUT, winsor=[WIN_P, 1 - WIN_P], max_gap=MAX_GAP, base=BASE, min_base=MIN_BASE, est=EST,
                           min_est=MIN_EST, rf_day=RF_DAY, car_windows=CAR_WIN, vol_windows=VOL_WIN, ab_windows=AB_WIN,
                           selection_sort=C.SEL_SORT, controls=CTRL, specs={k: dict(fe=v[0], controls=CTRL if v[1] else [], note=SPEC_NOTE[k])
                                                                            for k, v in SPECS.items()},
                           cluster='stock_code', regression_function='category_divergence_volume.compute.reg（src.ols.fit）'),
               files=FILES)
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    write_readme(out)
    selfcheck.main(out)
    print(f'输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return res
