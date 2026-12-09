"""category_divergence_volume 的主流程：建事件表和月度面板、做全部回归和描述统计、写输出和说明（口径见本目录 __init__.py 开头）。"""
import time

import numpy as np
import pandas as pd

from src.studies.category_divergence_volume import compute as K
from src.studies.category_divergence_volume import docs

CSV_KW = dict(index=False, encoding='utf-8-sig', lineterminator='\n')

XS = ['JS_S', 'EJS_S', 'SD_MEAN_S', 'QD_S']  # QD_S（修正平方距离）是后加的第四个指标，只在它有定义的子样本上回归
XNAME = {'JS_S': '逻辑分歧度', 'EJS_S': '净逻辑分歧度', 'SD_MEAN_S': '大类有无分歧度', 'QD_S': '修正平方距离', 'LN_AFD': '预测离散度 ln(1+AFD)'}
CNAME = {'ABS_CAR': '公告期价格变动 |CAR[0,+1]|', 'SURP_W': '盈余意外（缩尾）', 'LN_TURN_BASE': 'ln 基准期日均换手率',
         'VOL_BASE': '基准期日收益标准差', 'LN_MKCAP': 'ln 总市值', 'LN_NB': 'ln 入选券商数（图非空）', 'LN_UNITS': 'ln 平均图大小',
         'AGE_MEAN': '平均研报年龄（天）', 'LN_AFD': 'ln(1+预测离散度)', 'ENT_POOL': '大类分散度', 'SMALL': '价格变动小（虚拟变量）',
         'LN_TURN_CUR': 'ln 当月换手率', 'RET_SD_CUR': '当月日收益标准差', 'RET_CUR': '当月收益', 'ABS_RET_CUR': '当月收益绝对值'}
FE_NAME = {'date0': '第0天日期', 'sw': '申万一级行业', 'stock_code': '公司', 'month': '月份'}

# 甲：事件
CTRL_E = ['ABS_CAR', 'SURP_W', 'LN_TURN_BASE', 'VOL_BASE', 'LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']
SPECS_E = {1: (['date0'], []), 2: (['date0'], CTRL_E), 3: (['date0', 'sw'], CTRL_E),
           4: (['date0', 'sw'], CTRL_E + ['LN_AFD', 'ENT_POOL']), 5: (['stock_code', 'date0'], CTRL_E)}
Y_E = 'AV_MA_01'
Y_E_ALT = {'AV_RAW_01': '不做市场调整（直接用成交额），窗口 [0,+1]', 'AV_MA_02': '市场调整，窗口 [0,+2]',
           'AV_MA_M11': '市场调整，窗口 [−1,+1]', 'AV_VOL_01': '成交量（股数）占全 A 成交量比重，窗口 [0,+1]'}
# 乙：月度
CTRL_M = ['LN_TURN_CUR', 'RET_SD_CUR', 'RET_CUR', 'ABS_RET_CUR', 'LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']
SPECS_M = {1: (['month'], ['LN_TURN_CUR']), 2: (['month'], CTRL_M), 3: (['month', 'sw'], CTRL_M),
           4: (['month', 'sw'], CTRL_M + ['LN_AFD', 'ENT_POOL']), 5: (['stock_code', 'month'], CTRL_M)}
Y_M = 'LN_TURN_NEXT'
MIN_PREV12_DAYS = 60  # 下月异常成交额：此前 12 个月至少这么多个有效日


def log_pos(v):
    v = pd.to_numeric(v, errors='coerce').astype(float)
    return np.log(v.where(v > 0))


def spec_desc(fe, ctrl):
    return '+'.join(FE_NAME[f] for f in fe), '、'.join(CNAME.get(c, c) for c in ctrl) or '无'


def reg_row(d, y, x, ctrl, fe, extra_cluster=None, **meta):
    core, rows, s = K.reg(d, y, x, ctrl, fe, 'stock_code', extra_cluster)
    fe_d, c_d = spec_desc(fe, ctrl)
    out = dict(**meta, x=x, x_name=XNAME.get(x, x), y=y, fe=fe_d, controls=c_d)
    keys = ['coef', 'se', 't', 'p', 'se_c2', 't_c2', 'p_c2', 'n_clusters_c2', 'n', 'n_firms', 'n_clusters', 'n_singletons', 'r2',
            'adj_r2', 'r2_within', 'y_mean', 'y_sd', 'se_hc1', 't_hc1']
    out.update({k: core.get(k, np.nan) for k in keys})
    return out, rows, s


# ---------------------------------------------------------------- 甲：事件表
def build_events(xr, codes, stock_code_of, sw_of, mk, info):
    ds = K.disclosures(codes, mk)
    ev, ds = K.merge_events(ds, mk)
    ev = ev.join(K.event_market_vars(ev, mk))
    t0 = time.perf_counter()
    ind, sel = K.event_indicators(ev, xr)
    print(f'事件口径指标完成（{time.perf_counter() - t0:.1f} 秒）')
    ev = ev.merge(ind, on='event_id', how='left', validate='1:1')
    afd, files = K.event_afd(ev, codes)
    ev = ev.merge(afd, on='event_id', how='left', validate='1:1')
    ev.insert(1, 'stock_code', ev.code.map(stock_code_of))
    ev['sw'] = ev.code.map(sw_of)
    ev['date0'] = ev.day0
    ev['LN_TURN_BASE'] = log_pos(ev.TURN_BASE)
    ev['LN_MKCAP'] = log_pos(ev.MKCAP_M11)
    ev['SURP'] = ev.ABS_DNP / ev.MKCAP_M11
    ev['SURP_W'] = np.nan
    for smp in ('main', 'supp'):
        msk = (ev['sample'] == smp) & ev.SURP.notna()
        ev.loc[msk, 'SURP_W'] = K.winsor(ev.loc[msk, 'SURP'])
    for suf in K.EVENT_VARIANTS:
        ev[f'LN_NB{suf}'] = log_pos(ev[f'n_sel_nonempty{suf}'])
        ev[f'LN_UNITS{suf}'] = log_pos(ev[f'units_mean{suf}'])
    ev['LN_AFD'] = np.log1p(ev.AFD_E)
    # 价格变动小：同类型事件（主样本、JS_S 有定义、ABS_CAR 有定义）的中位数以下
    base = ev[(ev['sample'] == 'main') & ev.JS_S.notna() & ev.ABS_CAR.notna()]
    med = base.groupby('type').ABS_CAR.median()
    ev['ABS_CAR_MED_TYPE'] = ev.type.map(med)
    ev['SMALL'] = np.where(ev.ABS_CAR.notna() & ev.ABS_CAR_MED_TYPE.notna(), (ev.ABS_CAR < ev.ABS_CAR_MED_TYPE).astype(float), np.nan)
    ev['D_is_month_end_plus1'] = [(pd.Timestamp(d) - pd.Timedelta(days=1)).is_month_end for d in ev.D]
    ev['D_is_month_end'] = [pd.Timestamp(d).is_month_end for d in ev.D]
    ev = ev.sort_values(['sample', 'code', 'D']).reset_index(drop=True)
    return ev, ds, sel, med, files


def event_steps(ds, ev):
    rows = []
    for smp in ('main', 'supp'):
        d = ds[ds['sample'] == smp]
        e = ev[ev['sample'] == smp]
        st = d.status.value_counts()
        rows += [(smp, '1 候选披露（样本公司 × 报告期）', len(d)), (smp, '2 财务表没有披露日', int(st.get('no_fin', 0))),
                 (smp, '3 公告日之后没有未停牌交易日', int(st.get('no_day0', 0))),
                 (smp, '4 第0天离公告日超过5个交易日（剔除）', int(st.get('gap_gt5', 0))),
                 (smp, '5 保留的披露', int(st.get('ok', 0))),
                 (smp, '6 合并后的事件数', len(e)), (smp, '7 其中合并事件（两次披露并成一个）', int(e.merged.sum())),
                 (smp, '8 被解释变量 AV_MA_01 有定义', int(e.AV_MA_01.notna().sum())),
                 (smp, '9 逻辑分歧度 JS_S 有定义（图非空的入选券商 ≥ 3）', int(e.JS_S.notna().sum())),
                 (smp, '10 两者都有定义', int((e.AV_MA_01.notna() & e.JS_S.notna()).sum())),
                 (smp, '11 再加控制变量都有定义（设定②的变量）', int(e[['AV_MA_01', 'JS_S'] + CTRL_E].notna().all(axis=1).sum())),
                 (smp, '12 再加行业有定义（设定③的变量，未剔除固定效应单例前）',
                  int(e[['AV_MA_01', 'JS_S', 'sw'] + CTRL_E].notna().all(axis=1).sum())),
                 (smp, '13 修正平方距离 QD_S 有定义（因素个数 ≥ 2 的入选研报 ≥ 3 份；是 9 的子集）', int(e.QD_S.notna().sum())),
                 (smp, '14 QD_S 与 AV_MA_01 都有定义', int((e.AV_MA_01.notna() & e.QD_S.notna()).sum()))]
    return pd.DataFrame(rows, columns=['sample', 'step', 'n'])


def event_counts(ds, ev):
    """事件数按类型：候选披露、剔除、事件、AV 有定义、JS 有定义、都有定义。"""
    rows = []
    for (smp, tp), d in ds.groupby(['sample', 'type']):
        rows.append(dict(sample=smp, level='披露', type=tp, n=len(d), n_ok=int((d.status == 'ok').sum()),
                         n_gap_gt5=int((d.status == 'gap_gt5').sum()), n_no_fin=int((d.status == 'no_fin').sum()),
                         n_no_day0=int((d.status == 'no_day0').sum()),
                         n_merged_into_combined=int(d.event_id.map(ev.set_index('event_id').merged).fillna(0).sum()),
                         D_min=d.D.min(), D_max=d.D.max()))
    for (smp, tp), e in ev.groupby(['sample', 'type']):
        rows.append(dict(sample=smp, level='事件', type=tp, n=len(e), n_av=int(e.AV_MA_01.notna().sum()), n_js=int(e.JS_S.notna().sum()),
                         n_av_js=int((e.AV_MA_01.notna() & e.JS_S.notna()).sum()), D_min=e.D.min(), D_max=e.D.max(),
                         n_dates0=e.date0.nunique()))
    return pd.DataFrame(rows)


def describe(d, cols, label):
    rows = []
    for c in cols:
        v = pd.to_numeric(d[c], errors='coerce').dropna().astype(float)
        q = v.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]) if len(v) else pd.Series(np.nan, index=range(7))
        rows.append(dict(panel=label, variable=c, name=docs.COL.get(c, c), n=len(v), mean=v.mean(), sd=v.std(ddof=1), min=v.min(),
                         p01=q.iloc[0], p05=q.iloc[1], p25=q.iloc[2], p50=q.iloc[3], p75=q.iloc[4], p95=q.iloc[5], p99=q.iloc[6],
                         max=v.max(), skew=v.skew()))
    return pd.DataFrame(rows)


def dv_hist(d, cols, label, width=0.25):
    rows = []
    for c in cols:
        v = d[c].dropna().astype(float)
        lo, hi = np.floor(v.min() / width) * width, np.ceil(v.max() / width) * width + width
        cnt, edges = np.histogram(v, bins=np.arange(lo, hi + 1e-9, width))
        for k, n in enumerate(cnt):
            rows.append(dict(panel=label, variable=c, bin_left=round(edges[k], 6), bin_right=round(edges[k + 1], 6), n=int(n),
                             share=n / len(v)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 甲：回归
def event_regressions(E):
    rows, ctrl_rows = [], []
    for x in XS:
        for no, (fe, ctrl) in SPECS_E.items():
            r, terms, _ = reg_row(E, Y_E, x, ctrl, fe, extra_cluster='date0', spec=no)
            rows.append(r)
            if no == 3:
                for t in terms:
                    ctrl_rows.append(dict(x=x, x_name=XNAME[x], spec=no, term=t['X'], term_name=XNAME.get(t['X'], CNAME.get(t['X'], t['X'])),
                                          coef=t['coef'], se=t['se'], t=t['t'], p=t['p'], n=t['n']))
    return pd.DataFrame(rows), pd.DataFrame(ctrl_rows)


def event_interaction(E):
    """设定③ + 价格变动小 SMALL + 指标 × SMALL；另用两组各自的斜率重新参数化（X × SMALL、X × (1 − SMALL)）。"""
    fe, ctrl = SPECS_E[3]
    rows = []
    for x in XS:
        core, _, s = K.reg(E, Y_E, x, ctrl + ['SMALL'], fe)
        if s is None:
            continue
        s = s.copy()
        s['X_X_SMALL'] = s[x] * s.SMALL
        s['X_IN_SMALL'] = s[x] * s.SMALL
        s['X_IN_LARGE'] = s[x] * (1 - s.SMALL)
        from src.ols import fit
        r1, _ = fit(s, Y_E, [x, 'X_X_SMALL'], ctrl + ['SMALL'], fe, 'stock_code', standardize=False, terms=True)
        r1d, _ = fit(s, Y_E, [x, 'X_X_SMALL'], ctrl + ['SMALL'], fe, 'date0', standardize=False)
        r2, _ = fit(s, Y_E, ['X_IN_SMALL', 'X_IN_LARGE'], ctrl + ['SMALL'], fe, 'stock_code', standardize=False)
        get = {t['X']: t for t in r1}
        getd = {t['X']: t for t in r1d}
        g2 = {t['X']: t for t in r2}
        for term, name, src, srcd in ((x, '指标（价格变动大的事件里的斜率）', get, getd), ('X_X_SMALL', '指标 × 价格变动小（两组斜率之差）', get, getd),
                                      ('SMALL', '价格变动小（虚拟变量）', get, {}), ('X_IN_SMALL', '价格变动小的事件里的斜率', g2, {}),
                                      ('X_IN_LARGE', '价格变动大的事件里的斜率', g2, {})):
            t = src.get(term, {})
            rows.append(dict(x=x, x_name=XNAME[x], term=term, term_name=name, coef=t.get('coef'), se=t.get('se'), t=t.get('t'),
                             p=t.get('p'), t_date=srcd.get(term, {}).get('t'), n=t.get('n'), n_small=int(s.SMALL.sum()),
                             n_firms=s.stock_code.nunique(), r2=t.get('r2')))
    return pd.DataFrame(rows)


def variant_frame(E, suf):
    """把窗口变体（后缀 suf）的指标和券商数、图大小、年龄换到主列名上。"""
    D = E.copy()
    for c in ['JS_S', 'EJS_S', 'SD_MEAN_S', 'n_sel_nonempty', 'LN_NB', 'LN_UNITS', 'AGE_MEAN', 'ENT_POOL', 'JS_S_B5'] + K.QD_COLS:
        D[c] = E[f'{c}{suf}']
    return D[D.JS_S.notna()]


def event_robust(E, Eall_main):
    fe, ctrl = SPECS_E[3]
    cases = [('main', '主设定③', E, Y_E), ('H1Q3', '只用半年报和三季报', E[E.type.isin(['2024半年报', '2024三季报'])], Y_E),
             ('nomerge', '剔除合并事件', E[E.merged == 0], Y_E), ('B5', '图非空的入选券商至少 5 家', E[E.n_sel_nonempty >= 5], Y_E)]
    cases += [(f'y_{y}', f'被解释变量：{lab}', E, y) for y, lab in Y_E_ALT.items()]
    cases += [('WALL', '研报窗口不设 105 天上限（公告日之前的全部样本研报，从 2024-01-01 起）', variant_frame(Eall_main, '_WALL'), Y_E),
              ('W180', '研报窗口 180 天', variant_frame(Eall_main, '_W180'), Y_E)]
    rows = []
    for key, lab, d, y in cases:
        for x in XS:
            dd = E[E.QD_S_B5.notna()] if (key, x) == ('B5', 'QD_S') else d  # 修正平方距离的“至少 5 家”用 QD_S_B5（m ≥ 2 的研报 ≥ 5 份）
            r, _, _ = reg_row(dd, y, x, ctrl, fe, extra_cluster='date0', case=key, case_name=lab)
            rows.append(r)
    r, _, _ = reg_row(E, Y_E, 'LN_AFD', ctrl, fe, extra_cluster='date0', case='AFD_core',
                      case_name='对照：预测离散度 ln(1+AFD) 作核心解释变量（同一批 JS_S 有定义的事件）')
    rows.append(r)
    return pd.DataFrame(rows)


def event_supp(Es_all):
    """补充样本设定①–③。主窗口 [D − 105 天, D) 里样本研报只到 2024-12-31，绝大多数事件入选券商不足 3 家、逻辑分歧度无定义，
    回归做不了（行照列出，系数为空、n 记有定义的事件数）；另列 180 天窗口和不设上限两种窗口（不在原设计里，只作参考）。"""
    rows = []
    for key, lab, suf in (('W105', '主窗口 [D−105 天, D)', ''), ('W180', '研报窗口 180 天（替代，原设计外）', '_W180'),
                          ('WALL', '研报窗口不设上限，即 2024 年内公告日之前的全部样本研报（替代，原设计外）', '_WALL')):
        d = variant_frame(Es_all, suf)
        for x in XS:
            for no in (1, 2, 3):
                fe, ctrl = SPECS_E[no]
                r, _, _ = reg_row(d, Y_E, x, ctrl, fe, extra_cluster='date0', case=key, case_name=lab, spec=no)
                if pd.isna(r['n']):
                    r['n'] = int(d[[Y_E, x]].notna().all(axis=1).sum())
                    r['note'] = '有定义的事件太少，回归无法估计'
                rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 乙：面板
def build_panel(stock, mk, qd):
    """qd：本研究用上游 stock_selected.parquet（variant == S）算的修正平方距离（K.month_qd），按 公司 × 月末 并入。"""
    S = stock[stock.variant == 'S']
    P = S[S.JS_S.notna()].copy().reset_index(drop=True)
    keep = ['stock_code', 'code', 'company', 'month', 'sw', 'JS_S', 'EJS_S', 'SD_MEAN_S', 'JS_S_B5', 'ENT_POOL', 'n_sel', 'n_sel_nonempty',
            'units_mean', 'AGE_MEAN', 'AFD_MAIN', 'N_MAIN', 'mkcap', 'mkcap_date', 'LN_NB', 'LN_UNITS', 'LN_MKCAP']
    P = P[keep].merge(qd, on=['stock_code', 'month'], how='left', validate='1:1')
    if P.n_qd.isna().any():
        raise SystemExit('乙：有公司月在上游入选研报表里找不到，修正平方距离无法计算')
    P['n_qd'] = P.n_qd.astype('int64')
    P['month_next'] = [str(pd.Period(m, 'M') + 1) for m in P.month]
    P = P.join(K.month_vars(P, mk))
    P['LN_TURN_NEXT'] = log_pos(P.TURN_NEXT)
    P['LN_TURN_CUR'] = log_pos(P.TURN_CUR)
    P['AB_NEXT'] = np.where(P.n_prev12 >= MIN_PREV12_DAYS, np.log(P.MONEY_NEXT / P.MONEY_PREV12), np.nan)
    P['D_TURN'] = P.LN_TURN_NEXT - P.LN_TURN_CUR
    P['ABS_RET_CUR'] = P.RET_CUR.abs()
    P['LN_AFD'] = np.log1p(P.AFD_MAIN)
    P['next_ok'] = P.n_next >= K.MIN_NEXT_DAYS
    for c in ('LN_TURN_NEXT', 'AB_NEXT', 'D_TURN'):
        P.loc[~P.next_ok, c] = np.nan
    return P


def month_regressions(P):
    rows, ctrl_rows = [], []
    for x in XS:
        for no, (fe, ctrl) in SPECS_M.items():
            r, terms, _ = reg_row(P, Y_M, x, ctrl, fe, spec=no)
            if no == 5:
                r['note'] = '公司固定效应 + 滞后被解释变量（当月换手率），T 只有 12，存在动态面板（Nickell）偏误'
            rows.append(r)
            if no == 3:
                for t in terms:
                    ctrl_rows.append(dict(x=x, x_name=XNAME[x], spec=no, term=t['X'], term_name=XNAME.get(t['X'], CNAME.get(t['X'], t['X'])),
                                          coef=t['coef'], se=t['se'], t=t['t'], p=t['p'], n=t['n']))
    return pd.DataFrame(rows), pd.DataFrame(ctrl_rows)


def month_fm(P):
    """逐月截面：设定③去掉月份固定效应（申万一级行业固定效应 + 控制变量），指标在当月样本内标准化。"""
    from src.ols import fit
    rows = []
    for x in XS:
        for m, g in P.groupby('month', sort=True):
            r, s = fit(g, Y_M, [x], CTRL_M, ['sw'], 'stock_code', standardize=True)
            r = r[0] if r else {}
            rows.append(dict(x=x, x_name=XNAME[x], month=m, coef=r.get('coef'), se=r.get('se'), t=r.get('t'), n=r.get('n'),
                             r2=r.get('r2')))
    t = pd.DataFrame(rows)
    summ = []
    for x, g in t.groupby('x', sort=False):
        v = g.coef.dropna()
        tt = v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))
        summ.append(dict(x=x, x_name=XNAME[x], month='均值（Fama-MacBeth）', coef=v.mean(), se=v.std(ddof=1) / np.sqrt(len(v)), t=tt,
                         n=int(g.n.sum()), n_months=len(v), n_pos=int((v > 0).sum()), p=K.t_pvalue(tt, len(v) - 1)))
    return pd.concat([t, pd.DataFrame(summ)], ignore_index=True)


def month_robust(P):
    fe, ctrl = SPECS_M[3]
    no_cur = [c for c in ctrl if c != 'LN_TURN_CUR']
    cases = [('main', '主设定③', P, Y_M, ctrl),
             ('y_AB_NEXT', '被解释变量：下月异常成交额 ln(下月日均成交额 ÷ 此前 12 个月日均成交额)', P, 'AB_NEXT', ctrl),
             ('y_D_TURN', '被解释变量：下月换手率对数 − 当月换手率对数（不再控制当月换手率，否则与主设定的系数完全相同）', P, 'D_TURN', no_cur),
             ('B5', '图非空的入选券商至少 5 家', P[P.JS_S_B5.notna()], Y_M, ctrl), ('noQ1', '去掉 2024 年 1–3 月末', P[P.month >= '2024-04'], Y_M, ctrl),
             ('no_cur_turn', '不控制当月换手率', P, Y_M, no_cur)]
    rows = []
    for key, lab, d, y, c in cases:
        for x in XS:
            dd = P[P.QD_S_B5.notna()] if (key, x) == ('B5', 'QD_S') else d  # 修正平方距离的“至少 5 家”用 QD_S_B5
            r, _, _ = reg_row(dd, y, x, c, fe, case=key, case_name=lab)
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples
    from src.studies.forecast_accuracy.sample import load_industry
    t0 = time.perf_counter()
    up, stock, up_rep = K.load_upstream(sample, version)
    xr, rinfo = K.report_table(sample, version, up_rep)
    codes = sorted(set(xr.stock_code.str[:6]))
    stock_code_of = xr.drop_duplicates('stock_code').set_index(xr.drop_duplicates('stock_code').stock_code.str[:6]).stock_code
    sw_of = load_industry().set_index('code').sw
    print(f'研报 {len(xr)} 篇、公司 {len(codes)} 家（{time.perf_counter() - t0:.1f} 秒）')
    mk = K.Market()
    print(f'日行情 {mk.n_rows} 行、{mk.n_codes} 只沪深 A 股、{len(mk.cal)} 个交易日（{time.perf_counter() - t0:.1f} 秒）')

    # ---------------- 甲
    ev, ds, sel, med, est_files = build_events(xr, codes, stock_code_of, sw_of, mk, rinfo)
    ann_check = annual_date_check(ds, codes)
    if ann_check['match_rate'] < 0.95:
        raise SystemExit(f'财务表披露日与 forecast_errors 的年报实际公告日一致率只有 {ann_check["match_rate"]:.3f}，停下来：{ann_check}')
    Eall_main = ev[ev['sample'] == 'main']
    E = Eall_main[Eall_main.JS_S.notna()].copy()
    Es = ev[(ev['sample'] == 'supp') & ev.JS_S.notna()].copy()
    if (E.QD_S.notna() & E.JS_S.isna()).any() or (ev.QD_S.notna() & ev.JS_S.isna()).any():
        raise SystemExit('修正平方距离有定义的事件应是逻辑分歧度有定义的事件的子集')
    res = {}
    res['reg_event'], res['reg_event_controls'] = event_regressions(E)
    res['interact_event'] = event_interaction(E)
    res['robust_event'] = event_robust(E, Eall_main)
    res['supp_event'] = event_supp(ev[ev['sample'] == 'supp'])
    print(f'甲完成（{time.perf_counter() - t0:.1f} 秒）')

    # ---------------- 乙
    stock_sel = K.load_stock_selected(up)
    js_recheck = K.month_js_recheck(stock_sel, stock, xr)
    bad = {k: v for k, v in js_recheck.items() if k.endswith('_unequal') and v}
    if bad or js_recheck['n_matched'] != js_recheck['n_snapshots_upstream']:
        raise SystemExit(f'用上游 stock_selected.parquet 重算的指标与 company_month_stock 对不上：{js_recheck}')
    P = build_panel(stock, mk, K.month_qd(stock_sel))
    res['reg_month'], res['reg_month_controls'] = month_regressions(P)
    res['fm_month'] = month_fm(P)
    res['robust_month'] = month_robust(P)
    print(f'乙完成（{time.perf_counter() - t0:.1f} 秒）')

    # ---------------- 描述统计
    ev_vars = ['AV_MA_01', 'AV_RAW_01', 'AV_MA_02', 'AV_MA_M11', 'AV_VOL_01', 'JS_S', 'EJS_S', 'SD_MEAN_S', 'ENT_POOL', 'ABS_CAR',
               'R01', 'RM01', 'SURP', 'SURP_W', 'TURN_BASE', 'LN_TURN_BASE', 'VOL_BASE', 'MKCAP_M11', 'LN_MKCAP', 'n_sel',
               'n_sel_nonempty', 'LN_NB', 'units_mean', 'LN_UNITS', 'AGE_MEAN', 'AFD_E', 'LN_AFD', 'n_base_valid', 'gap'] + K.QD_COLS
    m_vars = ['LN_TURN_NEXT', 'AB_NEXT', 'D_TURN', 'TURN_NEXT', 'LN_TURN_CUR', 'RET_SD_CUR', 'RET_CUR', 'ABS_RET_CUR', 'JS_S', 'EJS_S',
              'SD_MEAN_S', 'ENT_POOL', 'LN_MKCAP', 'n_sel_nonempty', 'LN_NB', 'units_mean', 'LN_UNITS', 'AGE_MEAN', 'AFD_MAIN', 'LN_AFD',
              'n_next', 'n_cur'] + K.QD_COLS
    res['desc_event_vars'] = pd.concat([describe(E, ev_vars, '甲主样本·JS_S有定义的事件'),
                                        describe(Eall_main, ['AV_MA_01', 'AV_RAW_01', 'ABS_CAR', 'SURP'], '甲主样本·全部事件'),
                                        describe(Es, ev_vars, '甲补充样本·JS_S有定义的事件')], ignore_index=True)
    Pm = P[P.next_ok]
    res['desc_month_vars'] = describe(Pm, m_vars, '乙面板·下月有效交易日≥10')
    res['desc_dv_hist'] = pd.concat([dv_hist(E, [Y_E], '甲主样本·JS_S有定义的事件'), dv_hist(Pm, [Y_M, 'AB_NEXT', 'D_TURN'], '乙面板')],
                                    ignore_index=True)
    res['desc_event_counts'] = event_counts(ds, ev)
    res['desc_av_mean'] = av_mean_tests(ev, E)
    steps_e = event_steps(ds, ev)
    res['sample_steps'] = pd.concat([steps_e, month_steps(stock, P)], ignore_index=True)
    res['corr_event'] = corr_table(E, ['AV_MA_01', 'JS_S', 'EJS_S', 'SD_MEAN_S', 'ENT_POOL', 'ABS_CAR', 'SURP_W', 'LN_TURN_BASE', 'VOL_BASE',
                                       'LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN', 'LN_AFD'], '甲')
    res['corr_month'] = corr_table(Pm, ['LN_TURN_NEXT', 'JS_S', 'EJS_S', 'SD_MEAN_S', 'ENT_POOL', 'LN_TURN_CUR', 'RET_SD_CUR', 'RET_CUR',
                                        'LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN', 'LN_AFD'], '乙')
    res['qd_same_sample'] = qd_same_sample(E, P)
    res['desc_qd'] = qd_desc(E, Es, P, Pm)
    res['corr_qd'] = pd.concat([corr_table(E[E.QD_S.notna()], QD_CORR_COLS, '甲主样本·QD_S有定义的事件'),
                                corr_table(Pm[Pm.QD_S.notna()], QD_CORR_COLS, '乙面板·下月有效交易日≥10且QD_S有定义')], ignore_index=True)

    # ---------------- 衔接核对
    link = link_checks(ev, stock, P, mk)
    link['month_recheck_from_stock_selected'] = js_recheck

    # ---------------- 写输出
    out.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(out / 'events.parquet', index=False)
    ds.to_parquet(out / 'disclosures.parquet', index=False)
    sel.drop(columns=[c for c in sel.columns if c.startswith('D_')]).to_parquet(out / 'event_selected.parquet', index=False)
    P.to_parquet(out / 'panel_month.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    secs = round(time.perf_counter() - t0, 1)
    man = dict(study='category_divergence_volume', sample=sample, version=version, upstream=str(up.as_posix()),
               runtime_seconds=secs, reports=rinfo | {'report_counts_info': None}, market=dict(rows=mk.n_rows, codes=mk.n_codes,
                                                                                                  days=len(mk.cal), first=mk.cal[0], last=mk.cal[-1]),
               annual_date_check=ann_check, est_files=est_files,
               small_median_by_type={k: float(v) for k, v in med.items()},
               sample_steps=res['sample_steps'].to_dict('records'),
               n_events_main=int(len(Eall_main)), n_events_main_js=int(len(E)), n_events_supp_js=int(len(Es)),
               n_events_main_qd=int(E.QD_S.notna().sum()), n_events_supp_qd=int(Es.QD_S.notna().sum()),
               n_panel_qd=int(P.QD_S.notna().sum()), n_panel_next_ok_qd=int(Pm.QD_S.notna().sum()),
               n_merged=int(ev.merged.sum()), n_merged_by_sample=ev.groupby('sample').merged.sum().astype(int).to_dict(),
               n_panel=int(len(P)), n_panel_next_ok=int(P.next_ok.sum()), n_panel_dropped_next_lt10=int((~P.next_ok).sum()),
               link_checks=link,
               params=dict(main_periods=K.MAIN_PERIODS, supp_periods=K.SUPP_PERIODS, max_gap=K.MAX_GAP, merge_gap=K.MERGE_GAP,
                           base=list(K.BASE), min_base=K.MIN_BASE, window=K.WINDOW,
                           event_variants={k or 'main': v for k, v in K.EVENT_VARIANTS.items()},
                           qd_min_units=K.QD_MIN_UNITS, qd_min_n=K.QD_MIN_N, qd_min_n_high=K.QD_MIN_N_HIGH,
                           n_perm=K.cd.B, seed=K.C.SEED, seed_version_event=K.FREQ_ID_EVENT, afd_year=K.AFD_YEAR, afd_cut=K.A.CUT,
                           min_next_days=K.MIN_NEXT_DAYS, min_prev12_days=MIN_PREV12_DAYS, controls_event=CTRL_E, controls_month=CTRL_M,
                           specs_event={k: dict(fe=v[0], controls=v[1]) for k, v in SPECS_E.items()},
                           specs_month={k: dict(fe=v[0], controls=v[1]) for k, v in SPECS_M.items()}),
               notes=docs.NOTES, files=docs.FILES)
    import json
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    samples.write_manifest(out, **man)
    docs.write_readme(out, res, ev, P, sel, ds)
    print(f'输出在 {out}（{secs} 秒）')
    return res


def annual_date_check(ds, codes):
    """财务表的年报披露日与 forecast_errors.parquet 的 actual_ann（同一公司同一目标年度唯一）逐个比较。"""
    import pyarrow.parquet as pq
    from src.config import FORECAST_ERRORS
    fe = pq.read_table(FORECAST_ERRORS, columns=['sec', 'target_year', 'actual_ann'],
                       filters=[('target_year', 'in', [2023, 2024])]).to_pandas()
    fe = fe[fe.sec.isin(set(codes)) & fe.actual_ann.notna()]
    g = fe.groupby(['sec', 'target_year']).actual_ann.agg(['nunique', 'first']).reset_index()
    a = ds[ds.report_date.isin(['20231231', '20241231']) & ds.D.notna()].copy()
    a['ty'] = a.report_date.str[:4].astype(int)
    m = a.merge(g, left_on=['code', 'ty'], right_on=['sec', 'target_year'], how='left')
    m['ann'] = pd.to_datetime(m['first']).dt.strftime('%Y%m%d')
    has = m['first'].notna()
    eq = has & (m.ann == m.D)
    out = dict(n_fin=len(m), n_with_actual_ann=int(has.sum()), n_equal=int(eq.sum()), match_rate=float(eq.sum() / max(has.sum(), 1)),
               n_multi_actual_ann=int((g['nunique'] > 1).sum()),
               by_year={int(y): dict(n=int(len(t)), with_ann=int(t['first'].notna().sum()), equal=int((t['first'].notna() & (t.ann == t.D)).sum()))
                        for y, t in m.groupby('ty')},
               mismatches=m[has & ~eq][['code', 'ty', 'D', 'ann']].head(20).to_dict('records'))
    return out


def av_mean_tests(ev, E):
    rows = []
    for lab, d in (('主样本·全部事件', ev[ev['sample'] == 'main']), ('主样本·JS_S有定义的事件', E),
                   ('补充样本·全部事件', ev[ev['sample'] == 'supp'])):
        for y in [Y_E] + list(Y_E_ALT):
            dd = d[d[y].notna()]
            rows.append(dict(sample=lab, type='全部', y=y, **K.mean_test(dd[y], dd.code, dd.date0)))
        for tp, dd in d[d[Y_E].notna()].groupby('type'):
            rows.append(dict(sample=lab, type=tp, y=Y_E, **K.mean_test(dd[Y_E], dd.code, dd.date0)))
    return pd.DataFrame(rows)


def month_steps(stock, P):
    S = stock[stock.variant == 'S']
    rows = [('month', '1 月度研究主口径（variant == S）的公司月', len(S)), ('month', '2 逻辑分歧度 JS_S 有定义', len(P)),
            ('month', '3 下月有效交易日少于 10 天（剔除）', int((~P.next_ok).sum())),
            ('month', '4 保留', int(P.next_ok.sum())),
            ('month', '5 主被解释变量和设定②的控制变量都有定义', int(P[[Y_M, 'JS_S'] + CTRL_M].notna().all(axis=1).sum())),
            ('month', '6 下月异常成交额有定义（此前 12 个月有效日 ≥ 60）', int(P.AB_NEXT.notna().sum())),
            ('month', '7 预测离散度有定义（设定④）', int((P.next_ok & P.LN_AFD.notna()).sum())),
            ('month', '8 修正平方距离 QD_S 有定义（在 2 之内）', int(P.QD_S.notna().sum())),
            ('month', '9 QD_S 有定义且下月有效交易日 ≥ 10', int((P.next_ok & P.QD_S.notna()).sum()))]
    return pd.DataFrame(rows, columns=['sample', 'step', 'n'])


def corr_table(d, cols, label):
    c = d[cols].astype(float).corr()
    s = d[cols].astype(float).rank().corr()
    rows = []
    for i in cols:
        for j in cols:
            rows.append(dict(panel=label, row=i, col=j, pearson=c.loc[i, j], spearman=s.loc[i, j]))
    return pd.DataFrame(rows)


QD_CORR_COLS = ['QD_S', 'JS_S', 'EJS_S', 'SD_MEAN_S', 'units_mean', 'units_mean_qd', 'n_sel_nonempty', 'n_qd', 'ENT_POOL']


def qd_same_sample(E, P):
    """对照表：只在修正平方距离 QD_S 有定义的同一批样本上，把四个指标的设定③各跑一遍（指标在这批样本内标准化）。"""
    rows = []
    for panel, d, y, (fe, ctrl), ec in (('甲', E[E.QD_S.notna()], Y_E, SPECS_E[3], 'date0'), ('乙', P[P.QD_S.notna()], Y_M, SPECS_M[3], None)):
        for x in XS:
            r, _, _ = reg_row(d, y, x, ctrl, fe, extra_cluster=ec, panel=panel, spec=3)
            rows.append(r)
    return pd.DataFrame(rows)


def qd_desc(E, Es, P, Pm):
    """修正平方距离的分布：均值、标准差、分位数、为负的比例、有定义的个数（n_base = 所在样本的观测数），甲按事件类型、乙按月。"""
    def one(v, **meta):
        v = pd.to_numeric(v, errors='coerce').astype(float)
        n_base = len(v)
        v = v.dropna()
        q = v.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]) if len(v) else pd.Series(np.nan, index=range(7))
        return dict(**meta, n_base=n_base, n=len(v), mean=v.mean(), sd=v.std(ddof=1), min=v.min(), p01=q.iloc[0], p05=q.iloc[1],
                    p25=q.iloc[2], p50=q.iloc[3], p75=q.iloc[4], p95=q.iloc[5], p99=q.iloc[6], max=v.max(),
                    share_neg=float((v < 0).mean()) if len(v) else np.nan, n_neg=int((v < 0).sum()))
    rows = []
    for panel, d, gcol in (('甲主样本·JS_S有定义的事件', E, 'type'), ('甲补充样本·JS_S有定义的事件', Es, 'type'),
                           ('乙面板·JS_S有定义的公司月', P, 'month'), ('乙面板·下月有效交易日≥10', Pm, 'month')):
        rows.append(one(d.QD_S, panel=panel, group='全部'))
        for g, dd in d.groupby(gcol, sort=True):
            rows.append(one(dd.QD_S, panel=panel, group=g))
    return pd.DataFrame(rows)


def link_checks(ev, stock, P, mk):
    """与月度研究的衔接核对：(1) 乙的面板行数 = 月度主口径 JS_S 有定义的公司月数（2962）、指标逐格相同；(2) 公告日 D 恰好是月末次日的
    事件，[D − 105, D) 与月度 (月末 − 105, 月末] 是同一段日期，入选研报相同，JS_S、SD_MEAN_S、n_sel、ENT_POOL、units_mean 应与该月末
    快照相同，AGE_MEAN 应恰好大 1 天（事件按 D 计年龄，月度按月末计）；(3) D 恰好是月末当天的事件，事件窗口比该月末快照少当天、
    多 D − 105 那一天，只报告相同的比例。"""
    S = stock[(stock.variant == 'S')]
    out = {}
    up = S[S.JS_S.notna()]
    m = P[['stock_code', 'month', 'JS_S', 'EJS_S', 'SD_MEAN_S']].merge(up[['stock_code', 'month', 'JS_S', 'EJS_S', 'SD_MEAN_S']],
                                                                         on=['stock_code', 'month'], how='outer', indicator=True)
    out['panel_rows'] = len(P)
    out['panel_rows_upstream_js'] = len(up)
    out['panel_rows_matched'] = int((m._merge == 'both').sum())
    out['panel_cells_unequal'] = int(sum((~np.isclose(m[f'{c}_x'], m[f'{c}_y'], rtol=0, atol=0, equal_nan=True)).sum()
                                         for c in ('JS_S', 'EJS_S', 'SD_MEAN_S')))
    for tag, col in (('month_end_plus1', 'D_is_month_end_plus1'), ('month_end', 'D_is_month_end')):
        e = ev[ev[col]].copy()
        e['month'] = [(pd.Timestamp(d) - pd.Timedelta(days=1 if tag == 'month_end_plus1' else 0)).strftime('%Y-%m') for d in e.D]
        e = e[e.month <= '2024-12']
        j = e.merge(S, on=['stock_code', 'month'], how='left', suffixes=('', '_m'))
        j = j[j.n_sel_m.notna()]
        rec = dict(n_events=len(e), n_with_snapshot=len(j))
        for c in ('n_sel', 'n_sel_nonempty', 'JS_S', 'SD_MEAN_S', 'ENT_POOL', 'units_mean'):
            rec[f'{c}_equal'] = int(np.isclose(j[c].astype(float), j[f'{c}_m'].astype(float), rtol=0, atol=1e-12, equal_nan=True).sum())
        dif = (j.AGE_MEAN - j.AGE_MEAN_m).dropna()
        rec['AGE_MEAN_diff_eq_1'] = int((dif - 1).abs().lt(1e-9).sum())
        rec['AGE_MEAN_diff_mean'] = float(dif.mean()) if len(dif) else None
        rec['EJS_S_equal'] = int(np.isclose(j.EJS_S, j.EJS_S_m, rtol=0, atol=1e-12).sum())
        out[f'events_D_{tag}'] = rec
    return out
