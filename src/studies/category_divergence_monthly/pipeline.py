"""category_divergence_monthly 的主流程：算指标、AFD、面板，做全部分析，写输出（口径见本目录 __init__.py 开头）。"""
import time

import numpy as np
import pandas as pd

from src.studies.category_divergence_monthly import afd as A
from src.studies.category_divergence_monthly import analysis as AN
from src.studies.category_divergence_monthly import compute as C
from src.studies.category_divergence_monthly import pairs as PR

CSV_KW = dict(index=False, encoding='utf-8-sig', lineterminator='\n')

# 被解释变量（数值分歧）：名称 -> (AFD 列, 所用券商数列)
YCOLS = {'AFD': ('AFD_MAIN', 'N_MAIN'), 'AFD_SAME_S': ('AFD_SAME_S', 'N_SAME_S'), 'AFD_SAME_S_NE': ('AFD_SAME_S_NE', 'N_SAME_S_NE')}
YCOLS |= {v: (f'AFD_{v}', f'N_{v}') for v in A.VARIANTS if v != 'MAIN'}
XS_S = ['JS_S', 'EJS_S', 'SD_MEAN_S']
YS_S = ['AFD', 'AFD_SAME_S']
CTRL_S = ['LN_NB', 'LN_UNITS', 'LN_MKCAP', 'AGE_MEAN']
XS_F = ['JS_X', 'JS_ALL', 'JS_POOL', 'EJS_X', 'SD_MEAN']
YS_F = ['AFD']
CTRL_F = ['LN_NB', 'LN_UNITS', 'LN_MKCAP']
ENT = 'ENT_POOL'
AFD_SIDE_S = ['MAIN', 'V1', 'V2', 'V5', 'V6', 'V7', 'V8']  # 存量口径下对 AFD 照做的口径
AFD_SIDE_F = ['MAIN', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8']
AFD_LABEL = {'MAIN': 'AFD 主口径', **{v: f'{v}：{A.VARIANTS[v][0]}' for v in A.VARIANTS if v != 'MAIN'}}


def logs(P, nb_col):
    P = P.copy()
    for name, col in (('LN_NB', nb_col), ('LN_UNITS', 'units_mean'), ('LN_MKCAP', 'mkcap')):
        v = P[col].astype(float)
        P[name] = np.log(v.where(v > 0))
    return P


def describe(s, cols):
    rows = []
    for c in cols:
        v = s[c].dropna().astype(float)
        rows.append(dict(variable=c, n=len(v), mean=v.mean(), sd=v.std(ddof=1), min=v.min(), p01=v.quantile(0.01),
                         p25=v.quantile(0.25), p50=v.median(), p75=v.quantile(0.75), p99=v.quantile(0.99), max=v.max()))
    return pd.DataFrame(rows)


def describe_afd(P, base, ys):
    """各口径 AFD 在 base 有定义的公司月上的描述统计（原值）、平均券商数、因 0.10 元门槛剔除的个数。"""
    rows = []
    B = P[P[base].notna()]
    for y in ys:
        col, ncol = YCOLS[y]
        v = B[col].dropna()
        cut = f'CUT_{col[4:]}' if f'CUT_{col[4:]}' in B else None
        rows.append(dict(y=y, n=len(v), mean=v.mean(), sd=v.std(ddof=1), min=v.min(), p01=v.quantile(0.01), p25=v.quantile(0.25),
                         p50=v.median(), p75=v.quantile(0.75), p99=v.quantile(0.99), max=v.max(),
                         mean_brokers=B.loc[v.index, ncol].mean(), n_cut=int(B[cut].sum()) if cut else np.nan,
                         n_base=len(B)))
    return pd.DataFrame(rows)


def run(sample, version, out):
    from src import samples
    from src.studies.forecast_accuracy.sample import load_industry
    t0 = time.perf_counter()
    js_checks = C.cd.js_selftest()
    print('JS 单元检查通过：\n  ' + '\n  '.join(js_checks))

    # ---------------- 流量口径的指标（每篇 m_ic 用 category_divergence 的 report_counts）
    cm, x, info = C.build(sample, version)
    months = sorted(x.month.unique())
    print(f'流量口径公司月 {len(cm)} 个（{time.perf_counter() - t0:.1f} 秒）；一致性核对：{info["consistency"]}')

    # ---------------- 预测表、AFD 各口径、对应诊断
    est, files = A.load_est(A.months_needed(months))
    codes = sorted(set(x.stock_code.str[:6]))
    a, d_all, ainfo = A.compute_all(x, codes, months, est)
    mdf, minfo = A.match_diagnostics(x, est)
    org, brk, binfo, mrep = A.broker_orgcl(d_all)
    print(f'AFD 完成（{time.perf_counter() - t0:.1f} 秒）；对应：{minfo["status"]}')

    keep = ['report_id', 'F', 'CREAT_TM', 'SEQ', 'ORG_CL', 'RPT_YR_T', 'n_match']
    xr = x.merge(d_all[keep], on='report_id', how='left', validate='1:1')

    # ---------------- 存量口径（主）
    t1 = time.perf_counter()
    stock, sel = C.stock_indicators(xr, months)
    print(f'存量口径快照 {len(stock)} 行（{time.perf_counter() - t1:.1f} 秒）')
    same = []
    for v in C.STOCK_VARIANTS:
        s1 = A.same_snapshot(sel[sel.variant == v]).rename(columns=lambda c: c if c in ('stock_code', 'month') else f'{c}_SAME_S')
        s2 = A.same_snapshot(sel[sel.variant == v], nonempty_only=True).rename(
            columns=lambda c: c if c in ('stock_code', 'month') else f'{c}_SAME_S_NE')
        same.append(s1.merge(s2, on=['stock_code', 'month'], how='outer').assign(variant=v))
    same = pd.concat(same, ignore_index=True)
    stock = stock.merge(same, on=['variant', 'stock_code', 'month'], how='left', validate='1:1')

    # ---------------- 月末市值、行业；面板
    a['mkcap'], a['mkcap_date'] = C.month_end_mkcap(a)
    sw = load_industry().set_index('code').sw
    a['sw'] = a.code.map(sw)
    stock = stock.merge(a, on=['code', 'month'], how='left', validate='m:1')
    stock = logs(stock, 'n_sel_nonempty')
    flow = logs(cm.merge(a, on=['code', 'month'], how='left', validate='1:1'), 'n_brokers')
    PS_all = stock[stock.variant == 'S'].reset_index(drop=True)
    PS = PS_all[PS_all.JS_S.notna()].reset_index(drop=True)
    PF = flow[flow.JS_X.notna()].reset_index(drop=True)
    print(f'存量口径 JS_S 有定义 {len(PS)} 个公司月，流量口径 JS_X 有定义 {len(PF)} 个')

    # ---------------- 分析：存量口径（主）
    t2 = time.perf_counter()
    res = {}
    res['S_corr'] = AN.pooled_corr(PS, XS_S, YS_S, YCOLS)
    res['S_monthly'] = AN.monthly_corr(PS, XS_S, YS_S, YCOLS)
    res['S_monthly_sum'] = AN.monthly_summary(res['S_monthly'])
    res['S_groups'], skip_s = AN.tercile_groups(PS, ['JS_S', 'EJS_S'], YS_S, YCOLS)
    res['S_reg'] = AN.regressions(PS, XS_S, YS_S, YCOLS, CTRL_S, ENT)
    rob = []
    for y in YS_S:
        rob.append(AN.robust_row(PS, 'JS_S', y, YCOLS, CTRL_S, ENT, '主口径', 'main'))
        for name, v, P in (('R1：每家券商取最新的一份图非空研报', 'S_R1', None), ('R2：窗口 180 天', 'S_R2', None),
                           ('R3：窗口不设上限', 'S_R3', None)):
            Pv = stock[(stock.variant == v) & stock.JS_S.notna()].reset_index(drop=True)
            rob.append(AN.robust_row(Pv, 'JS_S', y, YCOLS, CTRL_S, ENT, name, 'js'))
        rob.append(AN.robust_row(PS_all[PS_all.JS_S_B2.notna()], 'JS_S_B2', y, YCOLS, CTRL_S, ENT, 'R4a：至少 2 家券商', 'js'))
        rob.append(AN.robust_row(PS, 'JS_S_B5', y, YCOLS, CTRL_S, ENT, 'R4b：至少 5 家券商', 'js'))
        rob.append(AN.robust_row(PS[PS.has_new == 1], 'JS_S', y, YCOLS, CTRL_S, ENT, 'R5：只保留当月有新样本研报的公司月', 'js'))
        rob.append(AN.robust_row(PS[PS.month >= '2024-04'], 'JS_S', y, YCOLS, CTRL_S, ENT, 'R6：去掉 1–3 月', 'js'))
        rob.append(AN.robust_row(PS[PS.month.isin(['2024-04', '2024-08', '2024-12'])], 'JS_S', y, YCOLS, CTRL_S, ENT,
                                 'R7：只用 4、8、12 月末', 'js'))
        rob.append(AN.robust_row(PS, 'EJS_S', y, YCOLS, CTRL_S, ENT, 'EJS_S', 'x'))
        rob.append(AN.robust_row(PS, 'SD_MEAN_S', y, YCOLS, CTRL_S, ENT, 'SD_MEAN_S', 'x'))
    rob.append(AN.robust_row(PS, 'JS_S', 'AFD_SAME_S_NE', YCOLS, CTRL_S, ENT, 'R8：AFD_SAME_S 只用图非空的入选研报', 'y'))
    for v in AFD_SIDE_S[1:]:
        rob.append(AN.robust_row(PS, 'JS_S', v, YCOLS, CTRL_S, ENT, AFD_LABEL[v], 'afd'))
    res['S_robust'] = pd.DataFrame(rob)
    print(f'存量口径分析完成（{time.perf_counter() - t2:.1f} 秒）')

    # ---------------- 分析：流量口径（对照）
    t2 = time.perf_counter()
    res['F_corr'] = AN.pooled_corr(PF, XS_F, YS_F, YCOLS)
    res['F_monthly'] = AN.monthly_corr(PF, XS_F, YS_F, YCOLS)
    res['F_monthly_sum'] = AN.monthly_summary(res['F_monthly'])
    res['F_groups'], skip_f = AN.tercile_groups(PF, ['JS_X', 'EJS_X'], YS_F, YCOLS)
    res['F_reg'] = AN.regressions(PF, XS_F, YS_F, YCOLS, CTRL_F, ENT)
    rob = [AN.robust_row(PF, 'JS_X', 'AFD' if v == 'MAIN' else v, YCOLS, CTRL_F, ENT, AFD_LABEL[v], 'afd') for v in AFD_SIDE_F]
    F_all = flow[flow.JS_X_B2.notna()].reset_index(drop=True)
    rob.append(AN.robust_row(F_all, 'JS_X_B2', 'AFD', YCOLS, CTRL_F, ENT, 'JS_X_B2：至少 2 家券商', 'x'))
    for xv in ['JS_X_B5', 'JS_ALL', 'JS_POOL', 'EJS_X', 'SD_MEAN']:
        rob.append(AN.robust_row(PF, xv, 'AFD', YCOLS, CTRL_F, ENT, xv, 'x'))
    res['F_robust'] = pd.DataFrame(rob)
    print(f'流量口径分析完成（{time.perf_counter() - t2:.1f} 秒）')

    # ---------------- 研报对层面
    t2 = time.perf_counter()
    rf = xr[(xr.m > 0) & xr.F.notna()]
    pf, d0f = PR.make_pairs(rf, ['stock_code', 'month'])
    ss = sel[(sel.variant == 'S') & (sel.m > 0) & sel.F.notna()]
    ps, d0s = PR.make_pairs(ss, ['stock_code', 'month'])
    pair_res = pd.concat([PR.analyze(pf, 'flow'), PR.analyze(ps, 'stock')], ignore_index=True)
    pair_sum = pd.DataFrame([PR.summary(pf, 'flow', d0f), PR.summary(ps, 'stock', d0s)])
    print(f'研报对完成（{time.perf_counter() - t2:.1f} 秒）：流量 {len(pf)} 对，存量 {len(ps)} 对')

    # ---------------- 诊断和写文档用的汇总表
    tabs = doc_tables(stock, PS, PS_all, flow, PF, a, sel, res, pair_res, pair_sum, mdf, minfo, org, binfo, mrep, cm, xr)
    tabs['share_check.csv'] = A.share_summary(a)
    tabs['share_check.csv'].insert(0, 'scope', '全部公司月')
    sc2 = A.share_summary(a.merge(PS[['code', 'month']], on=['code', 'month']))
    sc2.insert(0, 'scope', '存量口径 JS_S 有定义的公司月')
    tabs['share_check.csv'] = pd.concat([tabs['share_check.csv'], sc2], ignore_index=True)

    # ---------------- 写输出
    out.mkdir(parents=True, exist_ok=True)
    cm.to_parquet(out / 'company_month_flow.parquet', index=False)
    stock.to_parquet(out / 'company_month_stock.parquet', index=False)
    a.to_parquet(out / 'afd.parquet', index=False)
    sel.drop(columns=[c for c in sel.columns if c.startswith('D_')]).to_parquet(out / 'stock_selected.parquet', index=False)
    xr.to_parquet(out / 'reports.parquet', index=False)
    PS.to_parquet(out / 'panel_stock.parquet', index=False)
    PF.to_parquet(out / 'panel_flow.parquet', index=False)
    pf.to_parquet(out / 'pairs_flow.parquet', index=False)
    ps.to_parquet(out / 'pairs_stock.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k.lower()}.csv', **CSV_KW)
    pair_res.to_csv(out / 'pairs_results.csv', **CSV_KW)
    pair_sum.to_csv(out / 'pairs_summary.csv', **CSV_KW)
    mdf.to_csv(out / 'report_match.csv', **CSV_KW)
    org.to_csv(out / 'orgcl_broker.csv', **CSV_KW)
    brk.to_csv(out / 'broker_orgcl.csv', **CSV_KW)
    (out / 'tables').mkdir(exist_ok=True)
    for name, t in tabs.items():
        t.to_csv(out / 'tables' / name, **CSV_KW)

    corr_np = main_np_corr(a, PS)
    samples.write_manifest(out, study='category_divergence_monthly', sample=sample, version=version, **info,
                           js_selftest=js_checks, months=months, est_files=files, afd_info=ainfo, report_match=minfo,
                           broker_orgcl=binfo, n_flow_company_months=len(cm), n_stock_rows=len(stock),
                           n_panel_stock=len(PS), n_panel_flow=len(PF), group_months_skipped={'stock': skip_s, 'flow': skip_f},
                           main_vs_np=corr_np, pair_summary=pair_sum.to_dict('records'),
                           params=dict(min_brokers=C.MIN_BROKERS, n_perm=C.B, seed=C.SEED, seed_version_flow=C.FREQ_ID_MONTH,
                                       seed_version_stock=C.FREQ_ID_STOCK, window_stock=C.WINDOW_STOCK, window_afd=A.WINDOW_MAIN,
                                       cut=A.CUT, stock_variants={k: list(v) for k, v in C.STOCK_VARIANTS.items()},
                                       afd_variants={k: v[1] | {'label': v[0]} for k, v in A.VARIANTS.items()}))
    print(f'输出在 {out}（{time.perf_counter() - t0:.1f} 秒）')
    return res


def main_np_corr(a, PS):
    """主口径 AFD 与 V5（净利润）的相关：全部公司月和存量口径 JS_S 有定义的公司月上，Spearman 和 ln(1+·) 的 Pearson。"""
    out = {}
    for name, d in (('all', a), ('stock_panel', PS)):
        s = d[['AFD_MAIN', 'AFD_V5']].dropna()
        out[name] = dict(n=len(s), spearman=float(s.AFD_MAIN.rank().corr(s.AFD_V5.rank())),
                         pearson_ln=float(np.log1p(s.AFD_MAIN).corr(np.log1p(s.AFD_V5))),
                         n_main_only=int((d.AFD_MAIN.notna() & d.AFD_V5.isna()).sum()),
                         n_v5_only=int((d.AFD_MAIN.isna() & d.AFD_V5.notna()).sum()))
    return out


def doc_tables(stock, PS, PS_all, flow, PF, a, sel, res, pair_res, pair_sum, mdf, minfo, org, binfo, mrep, cm, xr):
    """tables/ 下写文档用的汇总表。"""
    T = {}
    # 存量口径各月样本
    rows = []
    s_sel = sel[sel.variant == 'S']
    for m in sorted(PS_all.month.unique()) + ['all']:
        P = PS_all if m == 'all' else PS_all[PS_all.month == m]
        J = P[P.JS_S.notna()]
        ss = s_sel if m == 'all' else s_sel[s_sel.month == m]
        js_keys = J[['stock_code', 'month']]
        sj = ss.merge(js_keys, on=['stock_code', 'month'])
        am = a if m == 'all' else a[a.month == m]
        rows.append(dict(month=m, n_snapshots=len(P), n_js_b2=int(P.JS_S_B2.notna().sum()), n_js=len(J), n_js_b5=int(P.JS_S_B5.notna().sum()),
                         share_has_new=J.has_new.mean(), age_mean=J.AGE_MEAN.mean(), n_sel_mean=J.n_sel.mean(),
                         share_sel_empty=float((sj.m == 0).mean()), share_sel_empty_all=float((ss.m == 0).mean()),
                         n_afd_all=int(am.AFD_MAIN.notna().sum()), n_afd=int(J.AFD_MAIN.notna().sum()),
                         n_same=int(J.AFD_SAME_S.notna().sum()), n_both=int((J.AFD_MAIN.notna() & J.AFD_SAME_S.notna()).sum())))
    T['stock_sample.csv'] = pd.DataFrame(rows)
    # 流量口径各月样本
    rows = []
    for m in sorted(flow.month.unique()) + ['all']:
        P = flow if m == 'all' else flow[flow.month == m]
        J = P[P.JS_X.notna()]
        am = a if m == 'all' else a[a.month == m]
        rows.append(dict(month=m, n_company_months=len(P), n_nonempty=int((P.n_nonempty > 0).sum()), n_js_b2=int(P.JS_X_B2.notna().sum()),
                         n_js=len(J), n_js_b5=int(P.JS_X_B5.notna().sum()), n_afd_all=int(am.AFD_MAIN.notna().sum()),
                         n_afd=int(J.AFD_MAIN.notna().sum()), n_v3=int(J.AFD_V3.notna().sum()), n_v4=int(J.AFD_V4.notna().sum())))
    T['flow_sample.csv'] = pd.DataFrame(rows)
    # AFD 各口径在两个面板里有定义的个数、因门槛剔除的个数
    T['afd_describe.csv'] = pd.concat([
        describe_afd(PS_all, 'JS_S', ['AFD', 'AFD_SAME_S', 'AFD_SAME_S_NE'] + AFD_SIDE_S[1:]).assign(panel='stock'),
        describe_afd(flow, 'JS_X', ['AFD'] + AFD_SIDE_F[1:]).assign(panel='flow')], ignore_index=True)
    allc = a.copy()
    T['afd_cut.csv'] = pd.DataFrame([dict(variant=v, n_enough_brokers=int(((allc[f'N_{v}'] >= A.VARIANTS[v][1]['minb'])
                                                                          & allc[f'MEAN_{v}'].notna()).sum()),
                                          n_cut=int(allc[f'CUT_{v}'].sum()), n_defined=int(allc[f'AFD_{v}'].notna().sum()))
                                     for v in A.VARIANTS])
    # 分歧度指标的描述统计
    T['x_describe.csv'] = pd.concat([
        describe(PS, ['JS_S', 'JS_S_NULL', 'EJS_S', 'ZJS_S', 'SD_MEAN_S', 'ENT_POOL', 'n_sel', 'n_sel_nonempty', 'units_mean',
                      'AGE_MEAN', 'n_new']).assign(panel='stock'),
        describe(PF, ['JS_X', 'JS_ALL', 'JS_POOL', 'JS_X_NULL', 'EJS_X', 'ZJS_X', 'SD_MEAN', 'ENT_POOL', 'n_nonempty', 'n_brokers',
                      'units_mean']).assign(panel='flow')], ignore_index=True)
    T['x_describe.csv']['share_gt0'] = [float((PS if p == 'stock' else PF)[v].dropna().gt(0).mean()) if v in ('EJS_S', 'EJS_X') else np.nan
                                        for v, p in zip(T['x_describe.csv'].variable, T['x_describe.csv'].panel)]
    # AGE_MEAN 的分布（按月）
    T['age_by_month.csv'] = PS.groupby('month').AGE_MEAN.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).reset_index()
    # 存量与流量的指标相关（共同的公司月）
    j = PS[['stock_code', 'month', 'JS_S', 'EJS_S', 'SD_MEAN_S']].merge(PF[['stock_code', 'month', 'JS_X', 'EJS_X', 'SD_MEAN']],
                                                                         on=['stock_code', 'month'])
    T['stock_flow_corr.csv'] = pd.DataFrame([dict(a=p, b=q, n=len(j), spearman=j[p].rank().corr(j[q].rank()), pearson=j[p].corr(j[q]))
                                             for p, q in (('JS_S', 'JS_X'), ('EJS_S', 'EJS_X'), ('SD_MEAN_S', 'SD_MEAN'))])
    # 分歧度指标与构成、规模变量的 Spearman 相关（分析样本 = 主口径 AFD 也有定义的公司月）
    rows = []
    for panel, P, cols in (('stock', PS[PS.AFD_MAIN.notna()], ['JS_S', 'EJS_S', 'SD_MEAN_S', 'ENT_POOL', 'LN_NB', 'LN_UNITS', 'LN_MKCAP',
                                                              'AGE_MEAN', 'AFD_MAIN']),
                           ('flow', PF[PF.AFD_MAIN.notna()], ['JS_X', 'EJS_X', 'SD_MEAN', 'ENT_POOL', 'LN_NB', 'LN_UNITS', 'LN_MKCAP',
                                                              'AFD_MAIN'])):
        c = P[cols].astype(float).rank().corr()
        for i in cols:
            for k in cols:
                rows.append(dict(panel=panel, row=i, col=k, spearman=c.loc[i, k], n=int(P[[i, k]].dropna().shape[0])))
    T['x_corr.csv'] = pd.DataFrame(rows)
    # 研报与预测表的对应、券商名与 ORG_CL
    st = mdf.status.value_counts()
    kv = [('n_reports', len(mdf))] + [(f'status_{k}', int(st.get(k, 0))) for k in
                                      ('matched_valid', 'matched_invalid_only', 'rid_other_codes_only', 'rid_absent')]
    kv += [('n_rid_multi_codes', minfo['n_rid_multi_codes']), ('n_pair_multi_rows', minfo['n_pair_multi_rows']),
           ('n_matched_date_differs', minfo['n_matched_date_differs'])]
    kv += [(k, v) for k, v in binfo.items()]
    m = mrep[mrep.m > 0]
    g = m.groupby(['stock_code', 'month']).agg(nb=('broker', 'nunique'), no=('ORG_CL', 'nunique')).reset_index()
    g = g.merge(PF[['stock_code', 'month']], on=['stock_code', 'month'])
    kv += [('flow_js_company_months_checked', len(g)), ('flow_js_company_months_nbroker_ne_norgcl', int((g.nb != g.no).sum()))]
    ss = sel[sel.variant == 'S']
    kv += [('stock_sel_reports', len(ss)), ('stock_sel_empty', int((ss.m == 0).sum())),
           ('stock_sel_with_F', int(ss.F.notna().sum())), ('stock_sel_nonempty_with_F', int(((ss.m > 0) & ss.F.notna()).sum()))]
    kv += [('n_reports_with_own_eps_2024', int(xr.F.notna().sum())), ('n_nonempty_with_own_eps_2024', int(((xr.m > 0) & xr.F.notna()).sum()))]
    T['data_check.csv'] = pd.DataFrame(kv, columns=['key', 'value'])
    T['orgcl_multi.csv'] = org[org.n_broker_names > 1].sort_values('n_reports', ascending=False)
    T['pairs_results.csv'] = pair_res
    T['pairs_summary.csv'] = pair_sum
    for k in ('S_corr', 'S_monthly', 'S_monthly_sum', 'S_groups', 'S_reg', 'S_robust', 'F_corr', 'F_monthly_sum', 'F_reg', 'F_robust',
              'F_groups'):
        T[f'{k.lower()}.csv'] = res[k]
    return T
