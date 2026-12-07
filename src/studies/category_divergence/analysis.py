"""category_divergence 的结果 (1)、(2)：描述统计、相关矩阵、对五个 SD 的 R²，以及与盈利预测离散度的回归和写文档用的汇总表
（口径见 __init__.py 开头）。回归用 src.ols.fit（标准误按公司聚类，CR1，p 值用 t(G−1)；反复剔除固定效应单例）。缩尾、标准化只在
这里做。"""
import numpy as np
import pandas as pd

from src.ols import fit, stars, winsor
from src.studies.category_divergence.compute import FREQS, JS_VARS, SD_VARS
from src.studies.category_divergence.dispersion import DISP_VARS, N_OF, TARGETS, WINDOW, lead_period

# ---------------------------------------------------------------- (1) 描述和比较

LOG_VARS = {'LN_NONEMPTY': 'n_nonempty', 'LN_BROKERS': 'n_brokers', 'LN_UNITS': 'units_mean', 'LN_MKCAP': 'mkcap_form'}
CORR_VARS = JS_VARS + SD_VARS + list(LOG_VARS)
QS = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
SD5 = SD_VARS[:-1]


def add_logs(cp):
    out = cp.copy()
    for name, col in LOG_VARS.items():
        v = out[col].astype(float)
        out[name] = np.log(v.where(v > 0))
    return out


def describe_stats(cp):
    """每个版本 × 指标一行（只用 JS_X 有定义的公司期，即至少 3 家券商有非空研报）：n、mean、sd、min、分位数、max；
    EJS_X 另给大于 0 的占比，ZJS_X 另给大于 1.645 的占比。"""
    rows = []
    for f in FREQS:
        x = cp[(cp.freq == f) & cp.JS_X.notna()]
        for v in JS_VARS:
            s = x[v].dropna()
            rec = dict(freq=f, variable=v, n=len(s), mean=s.mean(), sd=s.std(ddof=1), min=s.min())
            rec.update({f'p{int(q * 100):02d}': s.quantile(q) for q in QS})
            rec['max'] = s.max()
            rec['share_gt0'] = float((s > 0).mean()) if v in ('EJS_X', 'ZJS_X') else np.nan
            rec['share_gt1645'] = float((s > 1.645).mean()) if v == 'ZJS_X' else np.nan
            rows.append(rec)
    return pd.DataFrame(rows)


def correlations(cp):
    """Pearson 和 Spearman 相关矩阵（长表：freq、method、row、col、corr、n），样本 = JS_X 有定义的公司期，各对用两两都不缺失的观测。"""
    rows = []
    cp = add_logs(cp)
    for f in FREQS:
        x = cp[(cp.freq == f) & cp.JS_X.notna()][CORR_VARS].astype(float)
        cnt = x.notna().astype(int).T @ x.notna().astype(int)
        for method in ('pearson', 'spearman'):
            c = x.corr(method=method)
            for a in CORR_VARS:
                for b in CORR_VARS:
                    rows.append(dict(freq=f, method=method, row=a, col=b, corr=c.loc[a, b], n=int(cnt.loc[a, b])))
    return pd.DataFrame(rows)


def r2_table(cp):
    """JS_X、EJS_X 分别对五个 SD 做 OLS 的 R²：无固定效应 / 期固定效应；另加一档“五个 SD + 三个规模变量（ln 非空研报数、
    ln 券商数、ln 平均因素单位数）+ 期固定效应”作参考。样本 = JS_X 有定义且 SD 不缺失的公司期。"""
    cp = add_logs(cp)
    specs = {'SD5': (SD5, []), 'SD5+period': (SD5, ['period']),
             'SD5+size+period': (SD5 + ['LN_NONEMPTY', 'LN_BROKERS', 'LN_UNITS'], ['period'])}
    rows = []
    for f in FREQS:
        x = cp[(cp.freq == f) & cp.JS_X.notna()]
        for y in ('JS_X', 'EJS_X'):
            for name, (xs, fe) in specs.items():
                res, s = fit(x, y, xs, [], fe, 'stock_code', standardize=False)
                r = res[0]
                rows.append(dict(freq=f, Y=y, spec=name, X='+'.join(xs), fe='+'.join(fe), n=r['n'], r2=r['r2'], adj_r2=r['adj_r2'],
                                 unexplained=1 - r['r2']))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (2) 预测离散度

CTRL = ['LN_BROKERS', 'LN_UNITS', 'LN_MKCAP']  # 另加 LN_NDISP（被解释变量所用的券商数，未来时点取未来那一期的）
SPECS = {'1_period': (['period'], False), '2_period_ctrl': (['period'], True), '3_period_ind_ctrl': (['period', 'sw'], True),
         '4_firm_period_ctrl': (['stock_code', 'period'], True)}
SPEC_NO = {s: i for i, s in enumerate(SPECS, start=1)}  # ①–④；⑤ = 设定 ③ 再控制同一窗口的同期 DISP_t（timing = lead*_ctrl）
SINGLE_X = ['JS_X', 'JS_ALL', 'JS_POOL', 'EJS_X', 'SD_MEAN']  # 前三个是主结果，EJS_X、SD_MEAN 作参考
XSETS = [[v] for v in SINGLE_X] + [['JS_X', 'SD_MEAN'], ['EJS_X', 'SD_MEAN']]
PANEL_X = ['JS_X', 'JS_ALL', 'JS_POOL', 'EJS_X', 'SD_MEAN']  # 回归面板里这些都必须有定义（同一个样本）
HORIZONS = (0, 1, 2, 3)  # 同期 t、未来第 1–3 期
SUF = {0: '_T', 1: '_L1', 2: '_L2', 3: '_L3'}  # 面板里各时点的列后缀
TIMINGS = ('same', 'lead1', 'lead2', 'lead3', 'lead1_ctrl', 'lead2_ctrl', 'lead3_ctrl')
OLD_TIMING = {'same': 'same', 'next': 'lead1', 'next_ctrl': 'lead1_ctrl'}  # 第一版的 timing -> 现在的
H_LABEL = {0: 't', 1: 't+1', 2: 't+2', 3: 't+3'}


def timing_parts(timing):
    """timing -> (时点 h, 是否控制同期 DISP_t)。"""
    if timing == 'same':
        return 0, False
    return int(timing[4]), timing.endswith('_ctrl')


def panel(cp, disp):
    """回归面板：每个版本里 JS_X 有定义（至少 3 家券商有非空研报）的公司期（2024 年各期），并上同期和未来第 1–3 期的离散度、行业。
    未来第 h 期的离散度在那一期内度量，目标年度按那一期自己的日历年定（列后缀 _L1、_L2、_L3；期标签在 period_l1… 列）。
    各 DISP 列在本版本的面板内按 1%/99% 缩尾（*_RAW 为缩尾前）；LN_N<指标>_<窗口><后缀> 是该时点离散度所用券商数的对数。
    要求 JS_ALL、JS_POOL、EJS_X、SD_MEAN 在面板的每一行都有定义（与 JS_X 同一个样本），否则报错。"""
    from src.studies.forecast_accuracy.sample import load_industry
    sw = load_industry().set_index('code').sw
    cp = add_logs(cp)
    out = []
    for f in FREQS:
        x = cp[(cp.freq == f) & cp.JS_X.notna()].copy()
        miss = x[PANEL_X].isna().sum()
        if miss.any():
            raise SystemExit(f'{f}：JS_X 有定义的公司期里有指标缺失：{miss[miss > 0].to_dict()}')
        x['code'] = x.stock_code.str[:6]
        d = disp[disp.freq == f].drop(columns='freq')
        keep = DISP_VARS + list(N_OF.values())
        for h in HORIZONS:
            pc = 'period' if h == 0 else f'period_l{h}'
            if h:
                x[pc] = [lead_period(p, h) for p in x.period]
            lack = set(x[pc]) - set(d.period)
            if lack:
                raise SystemExit(f'{f}：离散度表里没有这些期：{sorted(lack)}')
            x = x.merge(d[['code', 'period'] + keep].rename(columns={'period': pc, **{c: f'{c}{SUF[h]}' for c in keep}}),
                        on=['code', pc], how='left', validate='1:1')
        x['sw'] = x.code.map(sw)
        for v in DISP_VARS:
            for s in SUF.values():
                x[f'{v}{s}_RAW'] = x[f'{v}{s}']
                x[f'{v}{s}'] = winsor(x[f'{v}{s}'])
                n = x[f'{N_OF[v]}{s}'].astype(float)
                x[f'LN_N{v[5:]}{s}'] = np.log(n.where(n > 0))  # 如 LN_NNP_FY0_T：离散度所用券商数的对数
        out.append(x)
    return pd.concat(out, ignore_index=True)


REG_COLS = ['freq', 'Y', 'metric', 'window', 'timing', 'horizon', 'ctrl_disp_t', 'spec', 'fe', 'X', 'term', 'role', 'coef', 'se',
            't', 'p', 'n', 'n_clusters', 'n_singletons', 'r2', 'adj_r2']


def regressions(P):
    """全部回归 -> reg_all 长表。被解释变量 DISP_{NP,REV}_{FY0,FY1,FY2}（窗口 1 / 2 / 3）；timing：同期（same）、未来第 h 期
    （leadh）、未来第 h 期并控制同名的同期 DISP_t（leadh_ctrl）；解释变量 XSETS（在估计样本内标准化）；设定 SPECS；
    标准误按公司聚类。"""
    rows = []
    for f in FREQS:
        d = P[P.freq == f]
        for v in DISP_VARS:
            metric, tag = v.split('_')[1], v.split('_')[2]
            for timing in TIMINGS:
                h, lag = timing_parts(timing)
                suf = SUF[h]
                y = f'{v}{suf}'
                for spec, (fe, with_ctrl) in SPECS.items():
                    ctrl = (CTRL + [f'LN_N{v[5:]}{suf}']) if with_ctrl else []
                    if lag:
                        ctrl = ctrl + [f'{v}_T']
                    for xs in XSETS:
                        res, _ = fit(d, y, xs, ctrl, fe, 'stock_code', standardize=True, terms=True)
                        for r in res:
                            rows.append(dict(freq=f, Y=v, metric=metric, window=WINDOW[tag], timing=timing, horizon=h,
                                             ctrl_disp_t=int(lag), spec=spec, fe='+'.join(fe), X='+'.join(xs), term=r['X'],
                                             role='x' if r['X'] in xs else 'control', coef=r['coef'], se=r['se'], t=r['t'],
                                             p=r['p'], n=r['n'], n_clusters=r['n_clusters'], n_singletons=r['n_singletons'],
                                             r2=r['r2'], adj_r2=r['adj_r2']))
    reg = pd.DataFrame(rows, columns=REG_COLS)
    assert not reg.duplicated(['freq', 'Y', 'timing', 'spec', 'X', 'term']).any()
    return reg


def reg_summary(reg):
    """便于阅读的汇总：每个版本 × Y × timing × X 组 × term（只列解释变量）一行，四档设定各一组 coef / t / n（系数是一个标准差的
    解释变量对应的离散度变化）。"""
    x = reg[reg.role == 'x'].copy()
    x['cell'] = [f'{c:.4f} ({t:.2f}){stars(p)}' if np.isfinite(c) else '' for c, t, p in zip(x.coef, x.t, x.p)]
    w = x.pivot_table(index=['freq', 'Y', 'timing', 'X', 'term'], columns='spec', values=['cell', 'n'], aggfunc='first')
    w.columns = [f'{a}_{b}' for a, b in w.columns]
    w = w.reset_index()
    order = dict(freq={f: i for i, f in enumerate(FREQS[::-1])}, Y={v: i for i, v in enumerate(DISP_VARS)},
                 timing={t: i for i, t in enumerate(TIMINGS)}, X={'+'.join(s): i for i, s in enumerate(XSETS)})
    w = w.sort_values(by=['freq', 'Y', 'timing', 'X', 'term'], key=lambda c: c.map(order[c.name]) if c.name in order else c,
                      kind='stable')
    cols = ['freq', 'Y', 'timing', 'X', 'term'] + [f'{a}_{s}' for s in SPECS for a in ('cell', 'n')]
    return w[cols].reset_index(drop=True)


# ---------------------------------------------------------------- 写文档用的汇总表（tables/）

def reg_main(reg):
    """单独放入一个解释变量的回归，整理成设定 ①–⑤ 的长表：每个版本 × 指标（NP / REV）× 窗口 × 时点 × 解释变量 × 设定一行。
    ①–④ 取 timing = same / leadh 的四档；⑤ 取 timing = leadh_ctrl、spec = 3_period_ind_ctrl（只有 h ≥ 1）。"""
    x = reg[(reg.role == 'x') & reg.X.isin(SINGLE_X)].copy()
    a = x[x.ctrl_disp_t == 0].assign(spec_no=lambda t: t.spec.map(SPEC_NO))
    b = x[(x.ctrl_disp_t == 1) & (x.spec == '3_period_ind_ctrl')].assign(spec_no=5)
    m = pd.concat([a, b], ignore_index=True)
    m['h_label'] = m.horizon.map(H_LABEL)
    m['stars'] = [stars(p) for p in m.p]
    order = dict(freq={f: i for i, f in enumerate(FREQS[::-1])}, metric={'NP': 0, 'REV': 1}, X={v: i for i, v in enumerate(SINGLE_X)})
    m = m.sort_values(['freq', 'metric', 'window', 'horizon', 'X', 'spec_no'],
                      key=lambda c: c.map(order[c.name]) if c.name in order else c, kind='stable')
    cols = ['freq', 'metric', 'Y', 'window', 'horizon', 'h_label', 'X', 'spec_no', 'spec', 'timing', 'coef', 'se', 't', 'p', 'stars',
            'n', 'n_clusters', 'r2']
    return m[cols].reset_index(drop=True)


def sign_summary(main):
    """每个版本 × 指标 × 解释变量 × 设定：窗口 × 时点各格子里系数为负 / 正、以及在 10%、5%、1% 水平上显著的格子数。"""
    rows = []
    for (f, met, xv, s), g in main.groupby(['freq', 'metric', 'X', 'spec_no'], sort=False):
        neg, pos = g.coef < 0, g.coef > 0
        rows.append(dict(freq=f, metric=met, X=xv, spec_no=s, n_cells=len(g), n_neg=int(neg.sum()),
                         n_neg_p10=int((neg & (g.p < 0.10)).sum()), n_neg_p05=int((neg & (g.p < 0.05)).sum()),
                         n_neg_p01=int((neg & (g.p < 0.01)).sum()), n_pos=int(pos.sum()),
                         n_pos_p10=int((pos & (g.p < 0.10)).sum()), n_pos_p05=int((pos & (g.p < 0.05)).sum()),
                         n_pos_p01=int((pos & (g.p < 0.01)).sum())))
    return pd.DataFrame(rows)


def disp_cells(P):
    """各版本 × 离散度变量 × 时点：回归面板里离散度有定义的个数和描述统计（缩尾前，另给缩尾界和缩尾后的均值、标准差）、
    所用券商数，以及度量期和目标年度。"""
    rows = []
    for f in FREQS:
        d = P[P.freq == f]
        for v in DISP_VARS:
            metric, tag = v.split('_')[1], v.split('_')[2]
            for h in HORIZONS:
                s = SUF[h]
                pc = 'period' if h == 0 else f'period_l{h}'
                raw = d[f'{v}{s}_RAW']
                ok = raw.notna()
                r, w, nb = raw[ok], d.loc[ok, f'{v}{s}'], d.loc[ok, f'{N_OF[v]}{s}']
                mp = sorted(d[pc].unique())
                rows.append(dict(freq=f, metric=metric, Y=v, window=WINDOW[tag], horizon=h, h_label=H_LABEL[h],
                                 measured_periods=';'.join(mp),
                                 target_years=';'.join(sorted({str(int(p[:4]) + TARGETS[tag]) for p in mp})),
                                 n_panel=len(d), n_disp=int(ok.sum()), share_disp=float(ok.mean()),
                                 mean_raw=r.mean(), sd_raw=r.std(ddof=1), min_raw=r.min(), p01_raw=r.quantile(0.01),
                                 p25_raw=r.quantile(0.25), p50_raw=r.quantile(0.5), p75_raw=r.quantile(0.75),
                                 p99_raw=r.quantile(0.99), max_raw=r.max(), winsor_lo=w.min(), winsor_hi=w.max(),
                                 mean_w=w.mean(), sd_w=w.std(ddof=1), mean_brokers=nb.mean(), median_brokers=nb.median()))
    return pd.DataFrame(rows)


def period_map(P):
    """各版本 × 期 t × 时点：度量期、三个窗口的目标年度、面板公司期数，以及各离散度变量有定义的个数。"""
    rows = []
    for f in FREQS:
        d = P[P.freq == f]
        for p, g in d.groupby('period', sort=True):
            for h in HORIZONS:
                pc = 'period' if h == 0 else f'period_l{h}'
                mp = g[pc].iloc[0]
                rec = dict(freq=f, period=p, horizon=h, h_label=H_LABEL[h], measured_period=mp, n_panel=len(g))
                rec.update({f'target_year_w{WINDOW[t]}': int(mp[:4]) + a for t, a in TARGETS.items()})
                rec.update({f'n_{v}': int(g[f'{v}{SUF[h]}_RAW'].notna().sum()) for v in DISP_VARS})
                rows.append(rec)
    return pd.DataFrame(rows)


def sample_table(cp, P):
    """各版本 × 期（另有 period = all 的合计行）：公司期数、JS_X / JS_ALL / JS_POOL / EJS_X / SD_MEAN 有定义的个数、三个 JS
    指标的有定义范围是否逐行相同（1 / 0）、回归面板行数、面板里有行业的个数、面板里的公司数。"""
    rows = []
    for f in FREQS:
        c, d = cp[cp.freq == f], P[P.freq == f]
        for p in sorted(c.period.unique()) + ['all']:
            cc = c if p == 'all' else c[c.period == p]
            dd = d if p == 'all' else d[d.period == p]
            rec = dict(freq=f, period=p, n_company_periods=len(cc))
            rec.update({f'n_{v}': int(cc[v].notna().sum()) for v in PANEL_X})
            rec['js_defined_same'] = int((cc.JS_X.notna() == cc.JS_ALL.notna()).all() and (cc.JS_X.notna() == cc.JS_POOL.notna()).all())
            rec.update(n_panel=len(dd), n_panel_with_industry=int(dd.sw.notna().sum()), n_firms=int(dd.stock_code.nunique()))
            rows.append(rec)
    return pd.DataFrame(rows)


def overview(info, dinfo):
    """写文档用的若干总数（key、value）：研报篇数、公司数、日期范围、预测文件的月份和行数、预测各列的非缺失占比。"""
    kv = [('n_reports', info['n_reports']), ('n_nonempty', info['n_nonempty']), ('n_companies', info['n_companies']),
          ('report_date_min', info['report_dates'][0]), ('report_date_max', info['report_dates'][1]),
          ('est_month_first', dinfo['months_read'][0]), ('est_month_last', dinfo['months_read'][1]),
          ('est_n_month_files', dinfo['n_month_files']), ('est_n_rows_read', dinfo['n_rows_read'])]
    kv += [(f'nonmissing_share_{c}', v) for c, v in {**dinfo['np_nonmissing_share'], **dinfo['rev_nonmissing_share']}.items()]
    kv += [(f'nonmissing_share_{c}_{y}', v) for y, dd in dinfo['nonmissing_share_by_year'].items() for c, v in dd.items()]
    return pd.DataFrame(kv, columns=['key', 'value'])


def doc_tables(cp, P, reg, info, dinfo):
    """tables/ 下的各表：{文件名: 表}。"""
    main = reg_main(reg)
    return {'reg_main.csv': main, 'sign_summary.csv': sign_summary(main), 'disp_cells.csv': disp_cells(P),
            'period_map.csv': period_map(P), 'sample.csv': sample_table(cp, P), 'overview.csv': overview(info, dinfo)}


