"""category_earnsem_monthly_h12 的计算（口径见本目录 __init__.py）。

入选研报用 category_divergence_monthly.compute.select_latest（窗口取当月天数 = 只用当月发布的研报）；研报向量用 category_earnsem_event 的
load_factors、report_sets、report_vectors、pair_mean、soft_sim 和 embed.factor_vectors（读事件版缓存）；余弦分歧度 CD 用
category_divergence_cos_abvol.compute.cos_snapshot；月末市值用 category_divergence_monthly.compute.month_end_mkcap；行业用
forecast_accuracy.sample.load_industry；CAPM / FF3 超额回报和波动率用 category_divergence_cos_outcomes 的 factors.load_market、
build_factors 和 outcomes.return_vars；异常成交额用 category_divergence_abvol.compute 的 money_vars、add_ab（日行情
category_divergence_volume.compute.Market）；预测表读法、清洗、取最新、门槛用 category_divergence_monthly/afd.py；个股月收益、市场收益用
category_divergence_monthly_returns.compute；回归用 category_divergence_volume.compute.reg，逐月截面用 src.ols.fit。都只调用、不修改。"""
import json
import time

import numpy as np
import pandas as pd

from src.config import FINANCIAL
from src.ols import fit, stars, t_pvalue, winsor
from src.studies.category_divergence_monthly import afd as A
from src.studies.category_divergence_monthly_returns import compute as MR
from src.studies.category_divergence_volume import compute as V

STUDY = 'category_earnsem_monthly_h12'
UP_EVENT = 'category_earnsem_event'
UP_SEL = 'category_divergence_monthly'
UP_CHECK = 'category_earnsem_monthly'  # 只用于核对 DIV = ED_EMB_NEW − 1
UP_MKT = 'category_divergence_cos_outcomes'  # 只用于核对补算的市场变量
CSV_KW = dict(index=False, encoding='utf-8-sig', lineterminator='\n')
MONTHS = [str(p) for p in pd.period_range('2024-01', '2024-12', freq='M')]
Q1 = ('2024-01', '2024-02', '2024-03')
DROP_DEC = '2024-12'
WIN = A.WINDOW_MAIN  # 105（AFD 的窗口）
WP = 0.01
FM_MIN = 30
KM = (100,)
SPECS = {2: (['month'], True), 3: (['month', 'sw'], True), 4: (['stock_code', 'month'], True)}
SPEC_NOTE = {2: '月份 FE + 控制变量', 3: '② + 申万一级行业 FE', 4: '公司 + 月份 FE + 控制变量'}
YS = ['AFD_H1_NEXT_W', 'AFD_H2_NEXT_W', 'RET_NEXT', 'AR_CAPM_NEXT', 'AR_FF3_NEXT', 'LN_VOL_NEXT', 'LN_IVOL_NEXT', 'AB_NEXT']
Y_NAME = {'AFD_H1_NEXT_W': '下月预测离散度 H1（缩尾）', 'AFD_H2_NEXT_W': '下月预测离散度 H2（缩尾）', 'RET_NEXT': '下月原始收益（%）',
          'AR_CAPM_NEXT': '下月 CAPM 超额回报（%）', 'AR_FF3_NEXT': '下月 FF3 超额回报（%）', 'LN_VOL_NEXT': '下月波动率 ln(VOL)',
          'LN_IVOL_NEXT': '下月特质波动率 ln(IVOL)', 'AB_NEXT': '下月异常成交额',
          'EXRET_RF_NEXT': '下月收益 − 无风险利率（%）', 'EXRET_MKT_NEXT': '下月收益 − 市场收益（%）',
          'LN_AFD_H1_NEXT': '下月 H1 ln(1 + AFD)', 'LN_AFD_H2_NEXT': '下月 H2 ln(1 + AFD)',
          'AFD_H1_NEXT_FLOW_W': '下月 H1 流量版（缩尾）', 'AFD_H2_NEXT_FLOW_W': '下月 H2 流量版（缩尾）',
          'AFD_H1_NEXT_B3_W': '下月 H1 至少 3 家（缩尾）', 'AFD_H2_NEXT_B3_W': '下月 H2 至少 3 家（缩尾）'}
CUR = {'AFD_H1_NEXT_W': 'AFD_H1_CUR_W', 'AFD_H2_NEXT_W': 'AFD_H2_CUR_W', 'RET_NEXT': 'RET_CUR', 'AR_CAPM_NEXT': 'AR_CAPM_CUR',
       'AR_FF3_NEXT': 'AR_FF3_CUR', 'LN_VOL_NEXT': 'LN_VOL_CUR', 'LN_IVOL_NEXT': 'LN_IVOL_CUR', 'AB_NEXT': 'AB_CUR'}
ALT_AFD = {'AFD_H1_NEXT_W': [('b3', 'AFD_H1_NEXT_B3_W'), ('ln_afd', 'LN_AFD_H1_NEXT'), ('flow', 'AFD_H1_NEXT_FLOW_W')],
           'AFD_H2_NEXT_W': [('b3', 'AFD_H2_NEXT_B3_W'), ('ln_afd', 'LN_AFD_H2_NEXT'), ('flow', 'AFD_H2_NEXT_FLOW_W')]}
CTRL = ['LN_MKCAP', 'LN_K', 'LN_NF', 'AGE']
XS = {'K3': 'DIV_K3', 'K2': 'DIV_K2', 'K5': 'DIV_K5'}
CONTRAST = {'SOFT': 'DIV_SOFT_K3', 'C100': 'DIV_C100_K3'}
CASE_NAME = {'main': '主设定', 'add_cur': '加控制被解释变量的当月值', 'drop_dec': '去掉月末 2024-12', 'drop_q1': '去掉 1–3 月',
             'add_cd': '加控制余弦分歧度 CD（同一批当月研报）', 'b3': 'AFD 换成至少 3 家券商（缩尾）', 'ln_afd': 'AFD 换成 ln(1 + AFD)（不缩尾）',
             'flow': 'AFD 换成流量版（只用月 t+1 当月发布的预测，缩尾）', 'identity': '恒等核对（应与 RET_NEXT 相同）'}
MKT_COLS = ['AR_CAPM_NEXT', 'AR_FF3_NEXT', 'LN_VOL_NEXT', 'LN_IVOL_NEXT', 'AB_NEXT', 'AR_CAPM_CUR', 'AR_FF3_CUR', 'LN_VOL_CUR', 'LN_IVOL_CUR', 'AB_CUR']


def next_month(m):
    return str(pd.Period(m, 'M') + 1)


def month_end(m):
    return pd.Period(m, 'M').end_time.normalize()


# ---------------------------------------------------------------- 读入、入选研报、研报向量
def load_reports(sample, version):
    from src.config import study_dir
    from src.studies.category_divergence_monthly import compute as C
    f = study_dir(UP_SEL, sample, version) / 'reports.parquet'
    fa = study_dir(UP_SEL, sample, version) / 'afd.parquet'
    for p in (f, fa):
        if not p.exists():
            raise SystemExit(f'缺少 {p}。请先运行 python run.py study {UP_SEL}')
    xr = pd.read_parquet(f, columns=['report_id', 'stock_code', 'date', 'broker', 'CREAT_TM', 'SEQ', 'm'] + C.MCOLS)
    if xr.report_id.duplicated().any():
        raise SystemExit('reports.parquet 的 report_id 有重复')
    if not (xr.m == xr[C.MCOLS].sum(axis=1)).all():
        raise SystemExit('reports.parquet 的 m 不等于五类数量之和')
    codes = sorted(pd.read_parquet(fa, columns=['code']).code.unique())
    sc = xr.drop_duplicates('stock_code').set_index(xr.drop_duplicates('stock_code').stock_code.str[:6]).stock_code
    if sorted(sc.index) != codes:
        raise SystemExit('reports.parquet 的公司与 afd.parquet 的 326 家不同')
    return xr, codes, sc.to_dict(), f


def select_month(xr):
    """每个月 t：发布日在月 t 当月内的研报，每家公司每家券商取最新一份（select_latest 的排序：date、CREAT_TM、SEQ、report_id，
    CREAT_TM / SEQ 缺失排在最前）。窗口取当月天数，(月末 − 天数, 月末] 正好是月 t。"""
    from src.studies.category_divergence_monthly import compute as C
    parts = [C.select_latest(xr, [m], pd.Period(m, 'M').days_in_month) for m in MONTHS]
    sel = pd.concat(parts, ignore_index=True)
    if (sel.date.str[:6] != sel.month.str.replace('-', '')).any():
        raise SystemExit('入选研报有发布日不在月 t 内的')
    if sel.duplicated(['stock_code', 'month', 'broker']).any():
        raise SystemExit('同一公司月同一券商入选多份')
    return sel


def vectors(sample, version):
    """研报向量（与 category_earnsem_event / category_earnsem_monthly 完全相同）：因素向量读事件版缓存，文本清单不同就停止。"""
    from src.config import study_dir
    from src.studies.category_earnsem_event import embed as EM
    from src.studies.category_earnsem_event import pipeline as EV
    cache = study_dir(UP_EVENT, sample, version)
    fac = EV.load_factors(sample, version)
    texts = sorted(fac.cause.unique())
    ft, fv = cache / 'factor_texts.parquet', cache / 'factor_vectors.npy'
    if not (ft.exists() and fv.exists()):
        raise SystemExit(f'缺少事件版的向量缓存 {ft} / {fv}')
    if pd.read_parquet(ft).text.tolist() != texts:
        raise SystemExit('因素文本清单与事件版的缓存不同，停止（不重新计算向量）')
    V0, info = EM.factor_vectors(texts, cache)
    if info.get('cached') is not True:
        raise SystemExit(f'因素向量没有从缓存读取：{info}')
    ix = {t: i for i, t in enumerate(texts)}
    sets = EV.report_sets(fac, ix, EV.EARN)
    rids, vec, Cc, _ = EV.report_vectors(sets, V0, KM)
    return dict(texts=texts, info=info, sets=sets, pos={r: i for i, r in enumerate(rids)}, vec=vec, Cc=Cc, cache=cache)


def firm_month(sel, R, base):
    """326 × 12 每格：n_sel、K（有盈利类因素的入选研报数）、NF（这些研报盈利类因素个数的均值）、AGE、SIM / SIM_SOFT / SIM_C100（K ≥ 2）、
    n_cd 和 CD（cos_snapshot：图非空入选研报 ≥ 3）、入选研报发布日的最早 / 最晚（核对用）。"""
    from src.studies.category_divergence_cos_abvol import compute as CAC
    from src.studies.category_earnsem_event import pipeline as EV
    sets, pos, vec, Cc = R['sets'], R['pos'], R['vec'], R['Cc']
    rows = []
    for (sc, m), g in sel.groupby(['stock_code', 'month'], sort=True):
        cd = CAC.cos_snapshot(g)
        rec = dict(stock_code=sc, month=m, n_sel=len(g), n_cd=cd['n_cd'], CD=cd['CD_S'])
        ge = g[g.report_id.isin(pos.keys())]
        k = len(ge)
        rec['K'] = k
        if k:
            rec['NF'] = float(np.mean([len(sets[r]) for r in ge.report_id]))
            rec['AGE'] = float(ge.age.mean())
            rec['SEL_DATE_MIN'], rec['SEL_DATE_MAX'] = ge.date.min(), ge.date.max()
        if k >= 2:
            idx = [pos[r] for r in ge.report_id]
            rec['SIM'] = EV.pair_mean(vec['EMB'][idx] @ vec['EMB'][idx].T)
            rec['SIM_C100'] = EV.pair_mean(vec['C100'][idx] @ vec['C100'][idx].T)
            r = ge.report_id.tolist()
            rec['SIM_SOFT'] = float(np.mean([EV.soft_sim(Cc[sets[r[a]]], Cc[sets[r[b]]]) for a in range(k) for b in range(a + 1, k)]))
        rows.append(rec)
    fm = pd.DataFrame(rows)
    out = base.merge(fm, on=['stock_code', 'month'], how='left', validate='1:1')
    if len(fm) != len(out.dropna(subset=['n_sel'])):
        raise SystemExit('有入选研报的公司月不在 326 × 12 里')
    for c in ('n_sel', 'n_cd', 'K'):
        out[c] = out[c].fillna(0).astype('int64')
    out['DIV'] = -out.SIM
    out['DIV_SOFT'] = -out.SIM_SOFT
    out['DIV_C100'] = -out.SIM_C100
    for th, n in (('K2', 2), ('K3', 3), ('K5', 5)):
        out[f'DIV_{th}'] = out.DIV.where(out.K >= n)
    for mm in ('SOFT', 'C100'):
        out[f'DIV_{mm}_K3'] = out[f'DIV_{mm}'].where(out.K >= 3)
    out['LN_K'] = np.log(out.K.where(out.K > 0))
    out['LN_NF'] = np.log(out.NF)
    return out


# ---------------------------------------------------------------- 预测期限与预测离散度（与上一版相同）
def disclosure(codes):
    """{(code, 财年): 年报披露日}，财年 2023、2024（financial_data 的 report_date = 年末、date = 披露日）。"""
    f = pd.read_parquet(FINANCIAL, columns=['report_date', 'code', 'date'])
    f = f[f.code.isin(set(codes)) & f.report_date.isin(['20231231', '20241231'])]
    if f.duplicated(['code', 'report_date']).any():
        raise SystemExit('financial_data 同一公司同一 report_date 有多行')
    if f.date.isna().any():
        raise SystemExit('financial_data 的年报披露日有缺失')
    return {(c, int(r[:4])): pd.Timestamp(d) for c, r, d in zip(f.code, f.report_date, f.date)}


def y1_targets(codes, months, dd):
    """Y1(f, e)：月末 e 时年报尚未披露的最早财年（从 2023 起：2023 年报已披露则看 2024，再已披露则为 2025）。返回 {(code, 月): Y1}。"""
    out = {}
    for m in months:
        e = month_end(m)
        for c in codes:
            y = 2023
            while (c, y) in dd and dd[(c, y)] <= e:
                y += 1
            out[(c, m)] = y
    return out


# 版本 -> (取窗口的月：'next' = 月 t+1、'cur' = 月 t, 窗口, 至少几家券商)
AFD_VARIANTS = {'NEXT': ('next', WIN, 2), 'NEXT_FLOW': ('next', 'flow', 2), 'NEXT_B3': ('next', WIN, 3), 'CUR': ('cur', WIN, 2)}
STATS = ('AFD', 'N', 'MEAN', 'SDF', 'CUT')


def afd_tables(codes, y1):
    """326 × 12 每格（month = 月 t）：Y1 / Y2（月 t+1 月末定）、AFD_Hk_<版本> 及 N / MEAN / SDF / CUT、原口径 AFD_NEXT_CAL、众数法 Y1_V1、
    缩尾和 ln 版本。返回 (表, 读入的预测文件清单, 缩尾分位 dict, 众数法来源计数)。"""
    nxt = [next_month(m) for m in MONTHS]
    est, files = A.load_est(A.months_needed(sorted(set(MONTHS) | set(nxt)), WIN))
    v = A.valid_rows(est, codes)
    lg = A.to_long(v, 'EPS')
    base = pd.DataFrame([(c, m) for c in codes for m in MONTHS], columns=['code', 'month'])
    out = base.copy()
    out['month_t1'] = out.month.map(next_month)
    out['Y1'] = [y1[(c, mn)] for c, mn in zip(out.code, out.month_t1)]
    out['Y2'] = out.Y1 + 1
    out['Y1_AT_T'] = [y1[(c, m)] for c, m in zip(out.code, out.month)]
    cache = {}
    for k in (1, 2):
        for name, (which, window, minb) in AFD_VARIANTS.items():
            key = (k, which, window)
            if key not in cache:
                parts = []
                for t, mn in zip(MONTHS, nxt):
                    mm = mn if which == 'next' else t
                    tgt = {(c, mm): y1[(c, mn)] + k - 1 for c in codes}
                    last = A.latest_by_broker(lg, mm, window, tgt)
                    parts.append(A.summarize(last, 'SEC_CD').reset_index().rename(columns={'SEC_CD': 'code'}).assign(month=t))
                cache[key] = base.merge(pd.concat(parts, ignore_index=True), on=['code', 'month'], how='left', validate='1:1')
            f = A.finish(cache[key], minb, 'eps')
            for c in STATS:
                out[f'{c}_H{k}_{name}'] = f[c].to_numpy()
    parts = []
    for t, mn in zip(MONTHS, nxt):
        last = A.latest_by_broker(lg, mn, WIN, int(mn[:4]))
        parts.append(A.summarize(last, 'SEC_CD').reset_index().rename(columns={'SEC_CD': 'code'}).assign(month=t))
    f = A.finish(base.merge(pd.concat(parts, ignore_index=True), on=['code', 'month'], how='left', validate='1:1'), 2, 'eps')
    out['AFD_NEXT_CAL'] = f.AFD.to_numpy()
    y1v, y1v_src = A.fy1_targets(v, codes, nxt)
    out['Y1_V1'] = [y1v.get((c, mn), np.nan) for c, mn in zip(out.code, out.month_t1)]
    q = {}
    for k in (1, 2):
        for name in ('NEXT', 'NEXT_FLOW', 'NEXT_B3', 'CUR'):
            s = out[f'AFD_H{k}_{name}']
            lo, hi = s.dropna().quantile([WP, 1 - WP])
            out[f'AFD_H{k}_{name}_W'] = winsor(s, WP)
            q[f'AFD_H{k}_{name}'] = dict(n_defined=int(s.notna().sum()), p01=float(lo), p99=float(hi),
                                         n_clipped_low=int((s < lo).sum()), n_clipped_high=int((s > hi).sum()))
        out[f'LN_AFD_H{k}_NEXT'] = np.log1p(out[f'AFD_H{k}_NEXT'])
    return out, files, q, y1v_src


# ---------------------------------------------------------------- 收益与市场变量
def returns(codes):
    """月 t 一行：RET_NEXT / RET_CUR（%）、RM_NEXT / RM_CUR（市场月收益，%）、EXRET_RF_NEXT、EXRET_MKT_NEXT。"""
    forms = [str(pd.Period(MONTHS[0], 'M') - 1)] + MONTHS
    d, cal, _ = MR.load_market(next_month(MONTHS[-1]))
    sr, _, _ = MR.stock_month_returns(d, cal, forms)
    mkt = MR.market_monthly(sr, set(codes))
    r = sr.loc[sr.code.isin(set(codes)) & sr.has_price, ['code', 'month', 'ret', 'n_traded_hold', 'full_month_suspended', 'delisted_in_hold']]
    nx = r[r.month.isin(MONTHS)].rename(columns={'ret': 'RET_NEXT'}).copy()
    nx['RET_NEXT'] *= 100
    cu = r[r.month.isin(forms[:-1])][['code', 'month', 'ret']].rename(columns={'ret': 'RET_CUR'}).copy()
    cu['RET_CUR'] *= 100
    cu['month'] = cu.month.map(next_month)
    rm = mkt.set_index('month').rm * 100
    out = nx.merge(cu, on=['code', 'month'], how='outer', validate='1:1')
    out['RM_NEXT'] = out.month.map(rm)
    out['RM_CUR'] = out.month.map(lambda m: rm.get(str(pd.Period(m, 'M') - 1)))
    out['EXRET_RF_NEXT'] = out.RET_NEXT - 100 * MR.RF_MONTH
    out['EXRET_MKT_NEXT'] = out.RET_NEXT - out.RM_NEXT
    return out.rename(columns={'n_traded_hold': 'NDAY_TRADED_NEXT', 'full_month_suspended': 'SUSP_NEXT', 'delisted_in_hold': 'DELIST_NEXT'})


def market_vars(base):
    """326 × 12 每格补算 cos_outcomes 的 AR_CAPM / AR_FF3 / LN_VOL / LN_IVOL（_NEXT、_CUR）和 abvol 的 AB_NEXT / AB_CUR，
    全部调用上游现成函数（同一日行情、同一因子、同一有效日规则）。"""
    from src.studies.category_divergence_abvol import compute as AK
    from src.studies.category_divergence_cos_outcomes import factors as FA
    from src.studies.category_divergence_cos_outcomes import outcomes as O
    keys = base[['code', 'month']].reset_index(drop=True)
    d, cal, rets = FA.load_market()
    F, _, _ = FA.build_factors(d, cal, rets)
    del d
    R = O.return_vars(keys, rets, F)
    del rets
    mk = V.Market()
    mv = AK.add_ab(AK.money_vars(keys, mk))
    del mk
    out = pd.concat([keys, R[['AR_CAPM_NEXT', 'AR_FF3_NEXT', 'LN_VOL_NEXT', 'LN_IVOL_NEXT', 'AR_CAPM_CUR', 'AR_FF3_CUR', 'LN_VOL_CUR', 'LN_IVOL_CUR',
                              'NDAY_NEXT', 'NEST_NEXT']], mv[['AB_NEXT', 'AB_CUR']]], axis=1)
    return out


def mkcap_industry(base):
    from src.studies.category_divergence_monthly import compute as C
    from src.studies.forecast_accuracy.sample import load_industry
    mk, md = C.month_end_mkcap(base[['code', 'month']])
    sw = load_industry().set_index('code').sw
    return pd.DataFrame({'code': base.code.to_numpy(), 'month': base.month.to_numpy(), 'MKCAP': mk, 'MKCAP_DATE': md,
                         'LN_MKCAP': np.log(np.where(mk > 0, mk, np.nan)), 'sw': base.code.map(sw).to_numpy()})


# ---------------------------------------------------------------- 回归
def reg_list():
    out = []

    def add(group, measure, th, case, no, y, x, sub=None, add_term='', outcome=None):
        fe, _ = SPECS[no]
        out.append(dict(group=group, measure=measure, threshold=th, case=case, spec=no, y=y, outcome=outcome or y, x=x,
                        ctrl=list(CTRL) + ([add_term] if add_term else []), fe=fe, sub=sub, add_term=add_term))

    for th, x in XS.items():
        for y in YS:
            for no in SPECS:
                add('main' if th == 'K3' else 'threshold', 'EMB', th, 'main', no, y, x)
    for th in ('K3', 'K2'):
        for y in ('EXRET_RF_NEXT', 'EXRET_MKT_NEXT'):
            for no in SPECS:
                add('identity', 'EMB', th, 'identity', no, y, XS[th], outcome='RET_NEXT')
    x = XS['K3']
    for y in YS:
        for case, sub, term in (('add_cur', None, CUR[y]), ('drop_dec', 'drop_dec', ''), ('drop_q1', 'drop_q1', ''), ('add_cd', None, 'CD')):
            for no in (3, 4):
                add('robust', 'EMB', 'K3', case, no, y, x, sub=sub, add_term=term)
        for case, yy in ALT_AFD.get(y, []):
            for no in (3, 4):
                add('robust', 'EMB', 'K3', case, no, yy, x, outcome=y)
    for m, xc in CONTRAST.items():
        for y in YS:
            for no in (3, 4):
                add('measure', m, 'K3', 'main', no, y, xc)
    return out


def subset(P, sub):
    if sub == 'drop_dec':
        return P[P.month != DROP_DEC]
    if sub == 'drop_q1':
        return P[~P.month.isin(Q1)]
    return P


def regress(P):
    rows, terms = [], []
    for q in reg_list():
        core, trows, s = V.reg(subset(P, q['sub']), q['y'], q['x'], q['ctrl'], q['fe'], 'stock_code')
        r = {k: q[k] for k in ('group', 'measure', 'threshold', 'case', 'spec', 'outcome', 'y', 'x', 'add_term')}
        r.update(case_name=CASE_NAME[q['case']], y_name=Y_NAME.get(q['y'], q['y']), controls_list='+'.join(q['ctrl']) or '无',
                 fe_list='+'.join(q['fe']))
        for k in ('coef', 'se', 't', 'p', 'n', 'n_firms', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd'):
            r[k] = core.get(k, np.nan)
        r['stars'] = stars(r['p']) if np.isfinite(r['p']) else ''
        r['n_months'] = int(s.month.nunique()) if s is not None else 0
        tmap = {t['X']: t for t in trows}
        for k in ('coef', 't', 'p'):
            r[f'add_{k}'] = tmap[q['add_term']][k] if q['add_term'] in tmap else np.nan
        rows.append(r)
        terms += [dict(group=q['group'], measure=q['measure'], threshold=q['threshold'], case=q['case'], spec=q['spec'], outcome=q['outcome'],
                       y=q['y'], x=q['x'], term=t['X'], is_core=int(t['X'] == q['x']), coef=t['coef'], se=t['se'], t=t['t'], p=t['p'],
                       stars=stars(t['p']), n=t['n']) for t in trows]
    cols = ['group', 'measure', 'threshold', 'case', 'case_name', 'spec', 'outcome', 'y', 'y_name', 'x', 'coef', 'se', 't', 'p', 'stars',
            'n', 'n_firms', 'n_months', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd', 'controls_list', 'fe_list',
            'add_term', 'add_coef', 'add_t', 'add_p']
    return pd.DataFrame(rows)[cols], pd.DataFrame(terms)


def fama_macbeth(P, x='DIV_K3'):
    """逐月截面：设定 ③ 去掉月份 FE（行业 FE + 控制变量），DIV 在当月样本内标准化，按公司聚类；汇总只用当月回归观测数 ≥ FM_MIN 的月份。"""
    out = []
    for y in YS:
        rows = []
        for m, g in P.groupby('month', sort=True):
            r, _ = fit(g, y, [x], CTRL, ['sw'], 'stock_code', standardize=True)
            r = r[0] if r else {}
            rows.append(dict(x=x, y=y, y_name=Y_NAME[y], row='month', month=m, coef=r.get('coef', np.nan), se=r.get('se', np.nan),
                             t=r.get('t', np.nan), p=r.get('p', np.nan), n=r.get('n', np.nan),
                             n_obs_month=int(g[[y, x] + CTRL + ['sw']].notna().all(axis=1).sum())))
        g = pd.DataFrame(rows)
        g['used'] = (g.n >= FM_MIN) & g.coef.notna()
        out.append(g)
        u = g[g.used]
        v = u.coef
        se = v.std(ddof=1) / np.sqrt(len(v))
        tt = v.mean() / se
        out.append(pd.DataFrame([dict(x=x, y=y, y_name=Y_NAME[y], row='summary', month=f'回归观测数 ≥ {FM_MIN} 的月份', coef=v.mean(), se=se, t=tt,
                                      p=t_pvalue(tt, len(v) - 1), n=int(u.n.sum()), n_months=len(v), n_pos=int((v > 0).sum()),
                                      n_neg=int((v < 0).sum()), n_sig_pos_10pct=int(((u.p < 0.1) & (u.coef > 0)).sum()),
                                      n_sig_neg_10pct=int(((u.p < 0.1) & (u.coef < 0)).sum()), n_min=int(u.n.min()), n_max=int(u.n.max()),
                                      months_dropped='、'.join(g.month[~g.used]))]))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- 描述
def dist_row(name, sample, v, firms=None):
    v = pd.Series(v, dtype=float).dropna()
    q = v.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_numpy()
    return dict(variable=name, sample=sample, n=len(v), n_firms=firms, mean=v.mean(), sd=v.std(ddof=1), min=v.min(), p01=q[0], p05=q[1],
                p25=q[2], p50=q[3], p75=q[4], p95=q[5], p99=q[6], max=v.max(), skew=v.skew())


DESC_MAIN = list(dict.fromkeys(['SIM', 'DIV', 'DIV_SOFT', 'DIV_C100', 'CD', 'K', 'NF', 'AGE', 'n_sel', 'n_cd'] + CTRL + YS
             + ['EXRET_RF_NEXT', 'EXRET_MKT_NEXT', 'RM_NEXT', 'AFD_H1_NEXT', 'AFD_H2_NEXT', 'LN_AFD_H1_NEXT', 'LN_AFD_H2_NEXT',
                'AFD_H1_NEXT_FLOW_W', 'AFD_H2_NEXT_FLOW_W', 'AFD_H1_NEXT_B3_W', 'AFD_H2_NEXT_B3_W'] + list(CUR.values())))


def describe(P, a12):
    rows = []
    for th, x in XS.items():
        d = P[P[x].notna()]
        lab = f'{x} 有定义（K ≥ {th[1]}）'
        for c in DESC_MAIN:
            rows.append(dist_row(c, lab, d[c], int(d.loc[d[c].notna(), 'stock_code'].nunique())))
    k3 = P[P.DIV_K3.notna()]
    for m, g in k3.groupby('month', sort=True):
        for c in ('DIV', 'K', 'AFD_H1_NEXT_W', 'AFD_H2_NEXT_W', 'RET_NEXT'):
            rows.append(dist_row(c, f'DIV_K3 有定义 {m}', g[c], int(g.loc[g[c].notna(), 'stock_code'].nunique())))
    for c in ['AFD_H1_NEXT', 'AFD_H2_NEXT', 'AFD_H1_NEXT_W', 'AFD_H2_NEXT_W', 'AFD_H1_CUR', 'AFD_H2_CUR', 'AFD_NEXT_CAL']:
        rows.append(dist_row(c, '326 家公司 × 12 个月（有定义的）', a12[c], int(a12.loc[a12[c].notna(), 'code'].nunique())))
    return pd.DataFrame(rows)


CORR_COLS = ['DIV_K3', 'SIM', 'DIV_SOFT', 'DIV_C100', 'CD', 'AFD_H1_NEXT_W', 'AFD_H2_NEXT_W', 'AFD_H1_CUR_W', 'AFD_H2_CUR_W', 'RET_NEXT',
             'EXRET_MKT_NEXT', 'AR_CAPM_NEXT', 'AR_FF3_NEXT', 'LN_VOL_NEXT', 'LN_IVOL_NEXT', 'AB_NEXT', 'LN_MKCAP', 'LN_K', 'LN_NF', 'AGE']


def correlations(P):
    k3 = P[P.DIV_K3.notna()]
    out = []
    for meth in ('pearson', 'spearman'):
        c = k3[CORR_COLS].corr(method=meth, min_periods=30)
        c.insert(0, 'variable', c.index)
        c.insert(0, 'method', meth)
        c.insert(2, 'sample', 'DIV_K3 有定义（主样本）')
        out.append(c.reset_index(drop=True))
    n = k3[CORR_COLS].notna().astype(int)
    nn = n.T @ n
    nn.insert(0, 'variable', nn.index)
    nn.insert(0, 'method', 'n_pairs')
    nn.insert(2, 'sample', 'DIV_K3 有定义（主样本）')
    out.append(nn.reset_index(drop=True))
    return pd.concat(out, ignore_index=True)


def sample_steps(P, reg, link):
    rows = []

    def add(section, step, month, mask):
        x = P[mask]
        rows.append(dict(section=section, step=step, month=month, n=int(len(x)), n_firms=int(x.stock_code.nunique())))

    allm = pd.Series(True, index=P.index)
    add('样本形成', '326 家公司 × 12 个月', '全部', allm)
    add('样本形成', '当月有样本研报（n_sel ≥ 1）', '全部', P.n_sel >= 1)
    for n in (1, 2, 3, 5):
        add('样本形成', f'有盈利类因素的当月入选研报 K ≥ {n}', '全部', P.K >= n)
    add('样本形成', 'K ≥ 3 且 CD 有定义（图非空入选研报 ≥ 3）', '全部', (P.K >= 3) & P.CD.notna())
    add('样本形成', 'K ≥ 3 且 CD 缺失（应为 0）', '全部', (P.K >= 3) & P.CD.isna())
    add('样本形成', 'K ≥ 2 且 LN_MKCAP 缺失', '全部', (P.K >= 2) & P.LN_MKCAP.isna())
    add('样本形成', 'K ≥ 2 且 sw 缺失', '全部', (P.K >= 2) & P.sw.isna())
    add('样本形成', 'K ≥ 2 且不在 cos_outcomes 面板（市场变量为本研究补算）', '全部', (P.K >= 2) & ~P.in_cos_panel)
    add('样本形成', 'K ≥ 3 且不在 cos_outcomes 面板（应为 0）', '全部', (P.K >= 3) & ~P.in_cos_panel)
    for th, x in XS.items():
        for y in YS + ['EXRET_RF_NEXT', 'EXRET_MKT_NEXT', 'LN_AFD_H1_NEXT', 'LN_AFD_H2_NEXT', 'AFD_H1_NEXT_FLOW_W', 'AFD_H2_NEXT_FLOW_W',
                       'AFD_H1_NEXT_B3_W', 'AFD_H2_NEXT_B3_W', 'CD', 'DIV_SOFT_K3', 'DIV_C100_K3'] + list(CUR.values()):
            add(f'变量非缺失（{x}）', y, '全部', P[x].notna() & P[y].notna())
    for m in MONTHS:
        mm = P.month == m
        add('各月公司月数', '当月有样本研报', m, mm & (P.n_sel >= 1))
        for th, x in XS.items():
            add('各月公司月数', x, m, mm & P[x].notna())
        add('各月公司月数', 'DIV_K3 且 AFD_H1_NEXT_W 有定义', m, mm & P.DIV_K3.notna() & P.AFD_H1_NEXT_W.notna())
        add('各月公司月数', 'DIV_K3 且 AFD_H2_NEXT_W 有定义', m, mm & P.DIV_K3.notna() & P.AFD_H2_NEXT_W.notna())
    out = pd.DataFrame(rows)
    mr = reg[reg.group.isin(['main', 'threshold'])][['threshold', 'spec', 'y', 'n', 'n_firms', 'n_singletons']]
    mr = mr.assign(section='最终回归观测数（剔除单例后）', step=lambda t: t.threshold + '、设定' + t.spec.astype(str) + '：' + t.y, month='全部')
    return pd.concat([out, mr[['section', 'step', 'month', 'n', 'n_firms', 'n_singletons']]], ignore_index=True)


# ---------------------------------------------------------------- 衔接核对
def link_checks(P, sample, version):
    from src.config import study_dir
    out = {}
    up = pd.read_parquet(study_dir(UP_CHECK, sample, version) / 'panel.parquet', columns=['stock_code', 'month', 'KE_NEW', 'ED_EMB_NEW'])
    j = up.merge(P[['stock_code', 'month', 'K', 'DIV']], on=['stock_code', 'month'], how='left', validate='1:1')
    m = j.ED_EMB_NEW.notna()
    d = (j.DIV - (j.ED_EMB_NEW - 1)).abs()
    out['div_vs_ed_emb_new_minus1'] = dict(n_upstream_rows=len(j), n_defined=int(m.sum()), max_abs_diff=float(d[m].max()),
                                           n_diff_gt_1e12=int((d[m] > 1e-12).sum()), n_div_defined_where_ed_missing=int((~m & j.DIV.notna()).sum()),
                                           n_k_ne_ke_new=int((j.K != j.KE_NEW).sum()))
    cp = pd.read_parquet(study_dir(UP_MKT, sample, version) / 'panel.parquet', columns=['code', 'month'] + MKT_COLS)
    cp = cp.rename(columns={c: f'{c}_up' for c in MKT_COLS})
    jj = P[['code', 'month'] + MKT_COLS].merge(cp, on=['code', 'month'], how='inner', validate='1:1')
    out['market_vars_vs_cos_outcomes'] = dict(n_overlap=len(jj), **{c: int((~(((jj[c] - jj[f'{c}_up']).abs() <= 1e-10) | (jj[c].isna() & jj[f'{c}_up'].isna()))).sum())
                                                                    for c in MKT_COLS})
    return out, set(zip(cp.code, cp.month))


# ---------------------------------------------------------------- 说明
def write_notes(out, man):
    q = man['afd_winsor']
    lines = [
        'category_earnsem_monthly_h12：月 t 当月发布研报的盈利类语义分歧度 DIV 与月 t+1 的预测离散度（H1 / H2）、收益等（公司 × 月）',
        '',
        '一、入选研报与解释变量（326 家公司 × 12 个月全部从原始成品计算）',
        '  入选研报：公司 f、月 t（2024-01 至 2024-12）发布日在月 t 当月内的样本研报（category_divergence_monthly 的 reports.parquet），',
        '    每家券商取最新一份（同日按 CREAT_TM、SEQ、report_id 取最后，CREAT_TM / SEQ 缺失排最前；select_latest），其中有盈利与业绩类因素的为入选研报，篇数 K。',
        '  研报向量：盈利类因素的 bge-base-zh-v1.5 向量（事件版缓存），减去全样本（研报, 因素）均值 mu 后单位化，取均值再单位化（category_earnsem_event 的函数）。',
        '  SIM = 入选研报向量两两余弦相似度的均值（K ≥ 2）；DIV = −SIM；DIV_K2 / DIV_K3（主）/ DIV_K5 = K ≥ 2 / 3 / 5 时的 DIV。',
        '  对照：DIV_SOFT（两两软匹配相似度均值取负）、DIV_C100（100 簇计数向量的余弦均值取负），_K3 为 K ≥ 3。',
        '  CD：同一批当月入选研报中图非空的（n_cd 篇，≥ 3），五类因素个数向量两两余弦相似度均值被 1 减（cos_abvol 的 cos_snapshot）。',
        '  控制变量：LN_MKCAP = ln(月 t 月末当日或之前最近一个未停牌交易日的总市值)；LN_K = ln K；LN_NF = ln(入选研报盈利类因素个数的均值)；',
        '    AGE = 入选研报发布日距月 t 月末的平均天数。sw = 申万一级行业。',
        '  与上一口径的衔接：在 category_earnsem_monthly 面板里 ED_EMB_NEW 有定义的公司月上，DIV = ED_EMB_NEW − 1（manifest.json 的 link）。',
        '',
        '二、被解释变量（月 t+1；与上一版相同）',
        "  AFD_Hk_NEXT：月 t+1 月末 e' 往前 105 天内、目标年度 = Yk(f, e') 的 EPS 预测，每家券商最新一条，至少 2 家、|均值| ≥ 0.10 元，",
        '    AFD = 100 × 样本标准差 ÷ |均值|；Y1(f, e) = 月末 e 时年报尚未披露的最早财年，Y2 = Y1 + 1。_W 为 326 × 12 上 1%、99% 分位缩尾',
        f"    （H1 [{q['AFD_H1_NEXT']['p01']:.4f}, {q['AFD_H1_NEXT']['p99']:.4f}]，H2 [{q['AFD_H2_NEXT']['p01']:.4f}, {q['AFD_H2_NEXT']['p99']:.4f}]）。",
        "  当月值 AFD_Hk_CUR_W（月 t 月末往前 105 天、目标年度 = Yk(f, e')）；替代版本：_B3_W（至少 3 家）、LN_AFD_Hk_NEXT（不缩尾）、_FLOW_W（只用月 t+1 当月发布的）。",
        '  RET_NEXT：月 t+1 个股原始月收益（%）；EXRET_RF_NEXT = RET_NEXT − 100 × [(1.015)^(1/12) − 1]；EXRET_MKT_NEXT = RET_NEXT − RM_NEXT。',
        '  AR_CAPM、AR_FF3、LN_VOL、LN_IVOL（cos_outcomes 的 return_vars）和 AB（abvol 的 money_vars / add_ab）的 _NEXT、_CUR：',
        '    对 326 × 12 全部公司月用上游现成函数补算；与 cos_outcomes 面板重合的公司月逐格相同（manifest.json 的 link）。',
        '',
        '三、回归（category_divergence_volume.compute.reg：解释变量在回归样本内标准化，公司聚类 CR1，先反复剔除固定效应单例）',
        '  ② 月份 FE + 控制变量；③ ② + 申万一级行业 FE；④ 公司 + 月份 FE + 控制变量。控制变量 LN_MKCAP、LN_K、LN_NF、AGE。',
        '  reg.csv 的 group：main（DIV_K3）、threshold（DIV_K2、DIV_K5）、identity（EXRET 恒等核对）、robust（DIV_K3 稳健性，③④）、measure（SOFT、C100）。',
        '  case：main、add_cur、drop_dec、drop_q1、add_cd、b3、ln_afd、flow、identity。outcome = 所属被解释变量，y = 实际回归的列。',
        f'  fm.csv：逐月截面（③ 去掉月份 FE，DIV 月内标准化），汇总只用当月回归观测数 ≥ {FM_MIN} 的月份；used 列标出所用月份。',
        '',
        '四、文件：panel.parquet（326 × 12 = 3912 行）、afd_h12.parquet（326 × 12 的 AFD 全表）、reg.csv、reg_terms.csv（含全部控制变量）、fm.csv、',
        '  sample_steps.csv（样本形成、各月公司月数、变量非缺失数、最终观测数）、desc_vars.csv、desc_corr.csv、selfcheck.csv、manifest.json。',
        '',
        f"运行时间 {man['runtime_seconds']} 秒；自检 {man['selfcheck']['n_ok']}/{man['selfcheck']['n']} 项通过。",
    ]
    (out / '说明.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.studies.category_earnsem_monthly_h12 import selfcheck as SC
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    xr, codes, scode, frep = load_reports(sample, version)
    base = pd.DataFrame([(c, scode[c], m) for c in codes for m in MONTHS], columns=['code', 'stock_code', 'month'])
    sel = select_month(xr)
    R = vectors(sample, version)
    fm = firm_month(sel, R, base)
    print(f'入选研报 {len(sel)} 篇；K ≥ 2 / 3 / 5：{int((fm.K >= 2).sum())} / {int((fm.K >= 3).sum())} / {int((fm.K >= 5).sum())}（{time.perf_counter() - t0:.1f} 秒）')
    dd = disclosure(codes)
    ends = [str(pd.Period(MONTHS[0], 'M') + i) for i in range(13)]
    y1 = y1_targets(codes, ends, dd)
    a12, files, q, y1v_src = afd_tables(codes, y1)
    rets = returns(codes)
    mv = market_vars(base)
    mi = mkcap_industry(base)
    print(f'AFD、收益、市场变量完成（{time.perf_counter() - t0:.1f} 秒）')
    keep = ['code', 'month', 'month_t1', 'Y1', 'Y2', 'Y1_AT_T', 'Y1_V1', 'AFD_NEXT_CAL'] + \
           [c for c in a12.columns if c.startswith(('AFD_H', 'N_H', 'MEAN_H', 'SDF_H', 'CUT_H', 'LN_AFD_H'))]
    P = fm.merge(mi, on=['code', 'month'], how='left', validate='1:1').merge(a12[keep], on=['code', 'month'], how='left', validate='1:1')
    P = P.merge(rets, on=['code', 'month'], how='left', validate='1:1').merge(mv, on=['code', 'month'], how='left', validate='1:1')
    link, cos_keys = link_checks(P, sample, version)
    P['in_cos_panel'] = [k in cos_keys for k in zip(P.code, P.month)]
    print(f'衔接核对：{json.dumps(link, ensure_ascii=False)}')
    reg, terms = regress(P)
    fm_tab = fama_macbeth(P)
    print(f'回归 {len(reg)} 个、逐月截面完成（{time.perf_counter() - t0:.1f} 秒）')
    res = dict(reg=reg, reg_terms=terms, fm=fm_tab, sample_steps=sample_steps(P, reg, link), desc_vars=describe(P, a12), desc_corr=correlations(P))
    for f in out.iterdir():  # 覆盖本研究自己的输出目录：先清掉上一版的文件
        if f.is_file():
            f.unlink()
    P.to_parquet(out / 'panel.parquet', index=False)
    a12.to_parquet(out / 'afd_h12.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    chk = SC.run_checks(out, sample, version)
    chk.to_csv(out / 'selfcheck.csv', **CSV_KW)
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1),
               upstream=dict(reports=frep.as_posix(), factor_vector_cache=R['cache'].as_posix(), financial=FINANCIAL.as_posix(),
                             forecasts='src.config.EST_DIR', daily='src.config.DAILY',
                             check_only=[f'{UP_CHECK}/panel.parquet（DIV = ED_EMB_NEW − 1）', f'{UP_MKT}/panel.parquet（市场变量）']),
               embedding=R['info'], n_factor_texts=len(R['texts']), n_reports_with_earn=len(R['sets']), n_selected=len(sel),
               est_files=files, n_panel=len(P), n_codes=len(codes), afd_winsor=q, fy1_v1_source=y1v_src, link=link,
               n_defined={x: int(P[x].notna().sum()) for x in XS.values()}, n_regressions=len(reg),
               params=dict(specs={k: dict(fe=v[0], note=SPEC_NOTE[k]) for k, v in SPECS.items()}, ys=YS, cur=CUR, alt_afd=ALT_AFD, xs=XS,
                           controls=CTRL, contrast=CONTRAST, afd_window=WIN, winsor=WP, rf_month=MR.RF_MONTH, drop_dec=DROP_DEC, q1=list(Q1),
                           fm_min=FM_MIN, kmeans=list(KM)),
               selfcheck=dict(n=len(chk), n_ok=int(chk.ok.sum()), failed=chk.loc[~chk.ok, 'item'].tolist()))
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    write_notes(out, man)
    print(f'自检 {int(chk.ok.sum())}/{len(chk)} 项通过；输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return res
