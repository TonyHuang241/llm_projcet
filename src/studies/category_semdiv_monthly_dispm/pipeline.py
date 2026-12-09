"""category_semdiv_monthly_dispm 的计算（口径见本目录 __init__.py）。

预测表的读法、清洗、每家券商取最新、门槛用 category_divergence_monthly/afd.py（window = 'flow'：只用当月发布的）；目标财年用
category_earnsem_monthly_h12.pipeline 的 disclosure、y1_targets；五类分歧度、控制变量、行业、CD 读 category_semdiv_monthly 的 panel.parquet；
回归用 category_divergence_volume.compute.reg，逐月截面用 src.ols.fit（与 category_semdiv_monthly 相同）。都只调用、不修改。"""
import json
import time

import numpy as np
import pandas as pd

from src.ols import fit, stars, t_pvalue, winsor
from src.studies.category_divergence_monthly import afd as A
from src.studies.category_divergence_volume import compute as V
from src.studies.category_earnsem_monthly_h12 import pipeline as H
from src.studies.category_semdiv_monthly import pipeline as S

STUDY = 'category_semdiv_monthly_dispm'
UP = S.STUDY
CSV_KW = H.CSV_KW
MONTHS, WP, FM_MIN, SPECS, CTRL, XS = H.MONTHS, H.WP, H.FM_MIN, H.SPECS, H.CTRL, H.XS
CLS, CLS_CAT, GEN, cname, generic = S.CLS, S.CLS_CAT, S.GEN, S.cname, S.generic
YS = ['DISP_H1_W', 'DISP_H2_W']
ALT = {f'DISP_H{k}_W': [('b3', f'DISP_H{k}_B3_W'), ('ln', f'LN_DISP_H{k}')] for k in (1, 2)}
Y_NAME = {'DISP_H1_W': '下月内预测分歧度 FY1（缩尾）', 'DISP_H2_W': '下月内预测分歧度 FY2（缩尾）',
          'DISP_H1_B3_W': '下月内 FY1 至少 3 家（缩尾）', 'DISP_H2_B3_W': '下月内 FY2 至少 3 家（缩尾）',
          'LN_DISP_H1': '下月内 FY1 ln(1 + DISP)', 'LN_DISP_H2': '下月内 FY2 ln(1 + DISP)'}
CASE_NAME = {'main': '主设定', 'drop_dec': '去掉月 t = 2024-12', 'drop_q1': '去掉 1–3 月', 'add_cd': '加控制余弦分歧度 CD',
             'b3': 'DISP 换成至少 3 家券商（缩尾）', 'ln': 'DISP 换成 ln(1 + DISP)（不缩尾）'}
STATS = ('N', 'MEAN', 'SDF', 'CUT', 'DMIN', 'DMAX')


# ---------------------------------------------------------------- 只用月 t+1 当月发布的预测
def disp_table(codes, y1):
    """326 × 12 每格（month = 月 t）：Y1 / Y2（月 t+1 月末定）、DISP_Hk（至少 2 家）、DISP_Hk_B3（至少 3 家）及 N / MEAN / SDF / CUT /
    DMIN / DMAX、缩尾和 ln 版本。返回 (表, 读入的预测文件清单, 缩尾分位 dict)。"""
    nxt = [H.next_month(m) for m in MONTHS]
    est, files = A.load_est(sorted(set(nxt)))  # 只读月 t+1 自己的文件
    lg = A.to_long(A.valid_rows(est, codes), 'EPS')
    base = pd.DataFrame([(c, m) for c in codes for m in MONTHS], columns=['code', 'month'])
    out = base.copy()
    out['month_t1'] = out.month.map(H.next_month)
    out['Y1'] = [y1[(c, mn)] for c, mn in zip(out.code, out.month_t1)]
    out['Y2'] = out.Y1 + 1
    for k in (1, 2):
        parts = []
        for t, mn in zip(MONTHS, nxt):
            tgt = {(c, mn): y1[(c, mn)] + k - 1 for c in codes}
            last = A.latest_by_broker(lg, mn, 'flow', tgt)
            s = A.summarize(last, 'SEC_CD')
            g = last.groupby('SEC_CD').RPT_DT
            s['DMIN'], s['DMAX'] = g.min(), g.max()
            parts.append(s.reset_index().rename(columns={'SEC_CD': 'code'}).assign(month=t))
        m = base.merge(pd.concat(parts, ignore_index=True), on=['code', 'month'], how='left', validate='1:1')
        f = A.finish(m, 2, 'eps')
        out[f'DISP_H{k}'] = f.AFD.to_numpy()
        out[f'DISP_H{k}_B3'] = A.finish(m, 3, 'eps').AFD.to_numpy()
        for c in ('N', 'MEAN', 'SDF', 'CUT'):
            out[f'{c}_H{k}'] = f[c].to_numpy()
        out[f'DMIN_H{k}'], out[f'DMAX_H{k}'] = m.DMIN.to_numpy(), m.DMAX.to_numpy()
    q = {}
    for k in (1, 2):
        for v in (f'DISP_H{k}', f'DISP_H{k}_B3'):
            s = out[v]
            lo, hi = s.dropna().quantile([WP, 1 - WP])
            out[v + '_W'] = winsor(s, WP)
            q[v] = dict(n_defined=int(s.notna().sum()), p01=float(lo), p99=float(hi), n_clipped_low=int((s < lo).sum()),
                        n_clipped_high=int((s > hi).sum()))
        out[f'LN_DISP_H{k}'] = np.log1p(out[f'DISP_H{k}'])
    return out, files, q


# ---------------------------------------------------------------- 回归
def reg_list():
    out = []

    def add(group, th, case, no, y, x, sub=None, add_term='', outcome=None):
        fe, _ = SPECS[no]
        out.append(dict(group=group, measure='EMB', threshold=th, case=case, spec=no, y=y, outcome=outcome or y, x=x,
                        ctrl=list(CTRL) + ([add_term] if add_term else []), fe=fe, sub=sub, add_term=add_term))

    for th, x in XS.items():
        for y in YS:
            for no in SPECS:
                add('main' if th == 'K3' else 'threshold', th, 'main', no, y, x)
    x = XS['K3']
    for y in YS:
        for case, sub, term in (('drop_dec', 'drop_dec', ''), ('drop_q1', 'drop_q1', ''), ('add_cd', None, 'CD')):
            for no in (3, 4):
                add('robust', 'K3', case, no, y, x, sub=sub, add_term=term)
        for case, yy in ALT[y]:
            for no in (3, 4):
                add('robust', 'K3', case, no, yy, x, outcome=y)
    return out


def regress(G, c):
    """与 category_semdiv_monthly.pipeline.regress 同一写法（同一个 V.reg），只是回归清单换成本研究的 reg_list。"""
    ren = {g: cname(g, c) for g in GEN}
    rows, terms = [], []
    for q in reg_list():
        d = H.subset(G, q['sub'])
        n_complete = int(d[list(dict.fromkeys([q['y'], q['x']] + q['ctrl'] + q['fe'] + ['stock_code']))].notna().all(axis=1).sum())
        note = ''
        try:
            core, trows, s = V.reg(d, q['y'], q['x'], q['ctrl'], q['fe'], 'stock_code')
        except Exception as e:  # 不退出：记一行不可估计
            core, trows, s, note = {}, [], None, f'不可估计：回归报错 {type(e).__name__}: {e}'
        est = bool(core) and np.isfinite(core.get('coef', np.nan)) and np.isfinite(core.get('t', np.nan))
        if not est and not note:
            note = S.NOT_EST
        r = dict(cls=c, **{k: q[k] for k in ('group', 'measure', 'threshold', 'case', 'spec', 'outcome', 'y', 'add_term')})
        r.update(x=ren[q['x']], case_name=CASE_NAME[q['case']], y_name=Y_NAME[q['y']],
                 controls_list='+'.join(ren.get(k, k) for k in q['ctrl']), fe_list='+'.join(q['fe']))
        for k in ('coef', 'se', 't', 'p', 'n', 'n_firms', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd'):
            r[k] = core.get(k, np.nan) if est else np.nan
        r['stars'] = stars(r['p']) if est and np.isfinite(r['p']) else ''
        r['n_months'] = int(s.month.nunique()) if (s is not None and est) else 0
        tmap = {t['X']: t for t in trows} if est else {}
        for k in ('coef', 't', 'p'):
            r[f'add_{k}'] = tmap[q['add_term']][k] if q['add_term'] in tmap else np.nan
        r.update(estimable=est, n_complete=n_complete, note=note)
        rows.append(r)
        if est:
            terms += [dict(cls=c, group=q['group'], measure=q['measure'], threshold=q['threshold'], case=q['case'], spec=q['spec'],
                           outcome=q['outcome'], y=q['y'], x=ren[q['x']], term=ren.get(t['X'], t['X']), is_core=int(t['X'] == q['x']),
                           coef=t['coef'], se=t['se'], t=t['t'], p=t['p'], stars=stars(t['p']), n=t['n']) for t in trows]
    return pd.DataFrame(rows)[S.REG_COLS], pd.DataFrame(terms)


def fama_macbeth(G, c, x='DIV_K3'):
    """与 category_semdiv_monthly 的 fama_macbeth 同一写法（设定 3 去掉月份 FE，DIV 月内标准化，公司聚类；汇总只用当月回归观测数 ≥ FM_MIN 的月份）。"""
    xn = cname(x, c)
    out = []
    for y in YS:
        rows = []
        for m, g in G.groupby('month', sort=True):
            try:
                r, _ = fit(g, y, [x], CTRL, ['sw'], 'stock_code', standardize=True)
            except Exception:
                r = []
            r = r[0] if r else {}
            rows.append(dict(cls=c, x=xn, y=y, y_name=Y_NAME[y], row='month', month=m, coef=r.get('coef', np.nan), se=r.get('se', np.nan),
                             t=r.get('t', np.nan), p=r.get('p', np.nan), n=r.get('n', np.nan),
                             n_obs_month=int(g[[y, x] + CTRL + ['sw']].notna().all(axis=1).sum())))
        g = pd.DataFrame(rows)
        g['used'] = (g.n >= FM_MIN) & g.coef.notna()
        out.append(g)
        u = g[g.used]
        v = u.coef
        k = len(v)
        se = v.std(ddof=1) / np.sqrt(k) if k >= 2 else np.nan
        tt = v.mean() / se if k >= 2 else np.nan
        out.append(pd.DataFrame([dict(cls=c, x=xn, y=y, y_name=Y_NAME[y], row='summary', month=f'回归观测数 ≥ {FM_MIN} 的月份',
                                      coef=v.mean() if k else np.nan, se=se, t=tt, p=t_pvalue(tt, k - 1) if k >= 2 else np.nan,
                                      n=int(u.n.sum()), n_months=k, n_pos=int((v > 0).sum()), n_neg=int((v < 0).sum()),
                                      n_min=int(u.n.min()) if k else np.nan, n_max=int(u.n.max()) if k else np.nan,
                                      months_used='、'.join(g.month[g.used]), months_dropped='、'.join(g.month[~g.used]),
                                      estimable=k >= 2, note='' if k >= 2 else f'不可估计：观测数 ≥ {FM_MIN} 的月份只有 {k} 个')]))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- 描述
DESC_VARS = [v for k in (1, 2) for v in (f'DISP_H{k}', f'DISP_H{k}_W', f'DISP_H{k}_B3_W', f'LN_DISP_H{k}', f'N_H{k}')]


def describe(P):
    """desc.csv：section = 全部公司月（326 × 12）、主样本（各类 DIV_c_Kn 有定义）、主样本券商数（各类主样本按月 t+1 内的券商数分组的公司月数）。"""
    rows = []

    def add(section, c, sample, d):
        for v in DESC_VARS:
            rows.append(dict(section=section, cls=c, **H.dist_row(v, sample, d[v], int(d.loc[d[v].notna(), 'stock_code'].nunique()))))

    add('全部公司月', '', '326 家公司 × 12 个月', P)
    for c in CLS:
        for th in XS:
            x = cname(f'DIV_{th}', c)
            d = P[P[x].notna()]
            add('主样本' if th == 'K3' else '门槛样本', c, f'{x} 有定义（K ≥ {th[1]}）', d)
            for k in (1, 2):
                n = d[f'N_H{k}']
                for lab, mask in (('公司月数', n >= 0), ('券商数 = 0', n == 0), ('券商数 = 1', n == 1), ('券商数 ≥ 2', n >= 2),
                                  ('券商数 ≥ 2 但 |均值| < 0.10 元', (n >= 2) & (d[f'CUT_H{k}'] == 1)), ('DISP 有定义', d[f'DISP_H{k}'].notna()),
                                  ('券商数 ≥ 3 且 DISP 有定义', d[f'DISP_H{k}_B3'].notna())):
                    rows.append(dict(section='券商数分组', cls=c, variable=f'H{k}：{lab}', sample=f'{x} 有定义（K ≥ {th[1]}）', n=int(mask.sum()),
                                     n_firms=int(d.loc[mask, 'stock_code'].nunique())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 自检
def selfcheck(P, old, reg, lg_dates, sample, version):
    """old = category_semdiv_monthly 的 panel（有 h12 算的 AFD_Hk_NEXT_FLOW 各列）和 reg.csv。"""
    from src.config import study_dir
    chk = []

    def add(item, ok, detail):
        chk.append(dict(item=item, ok=bool(ok), detail=str(detail)))

    o = old.set_index(['code', 'month']).reindex(pd.MultiIndex.from_frame(P[['code', 'month']]))

    def same(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return bool((np.isnan(a) == np.isnan(b)).all()), float(np.nanmax(np.abs(a - b))) if np.isfinite(a - b).any() else 0.0

    worst, miss = 0.0, True
    for k in (1, 2):
        for mine, ref in ((f'DISP_H{k}', f'AFD_H{k}_NEXT_FLOW'), (f'DISP_H{k}_W', f'AFD_H{k}_NEXT_FLOW_W'), (f'N_H{k}', f'N_H{k}_NEXT_FLOW'),
                          (f'MEAN_H{k}', f'MEAN_H{k}_NEXT_FLOW'), (f'SDF_H{k}', f'SDF_H{k}_NEXT_FLOW')):
            m, d = same(P[mine], o[ref])
            miss, worst = miss and m, max(worst, d)
    add('DISP_Hk、缩尾值、券商数、均值、标准差与 h12 面板的 AFD_Hk_NEXT_FLOW 各列逐格相同', miss and worst < 1e-9, f'最大差 {worst:.1e}，缺失位置相同 {miss}')

    ok, n = True, 0
    for k in (1, 2):
        e = P.month_t1.map(lambda m: pd.Period(m, 'M'))
        has = P[f'N_H{k}'] > 0
        lo, hi = pd.to_datetime(P.loc[has, f'DMIN_H{k}']), pd.to_datetime(P.loc[has, f'DMAX_H{k}'])
        ok = ok and bool((lo.dt.to_period('M') == e[has]).all() and (hi.dt.to_period('M') == e[has]).all())
        n += int(has.sum())
    add('每个公司月所用预测的最早、最晚发布日都在月 t+1 当月内', ok, f'{n} 个有预测的公司月 × 期限')
    add('读入的预测文件只有 2024-02 至 2025-01 这 12 个月', lg_dates == [H.next_month(m) for m in MONTHS], '、'.join(lg_dates))

    ok = True
    for k in (1, 2):
        b3 = P[f'DISP_H{k}'].where(P[f'N_H{k}'] >= 3)
        ok = ok and same(P[f'DISP_H{k}_B3'], b3) == (True, 0.0) and same(P[f'LN_DISP_H{k}'], np.log1p(P[f'DISP_H{k}']))[1] == 0.0
        ok = ok and bool((P[f'DISP_H{k}'].isna() | ((P[f'N_H{k}'] >= 2) & (P[f'MEAN_H{k}'].abs() >= A.CUT))).all())
        ok = ok and same(P[f'DISP_H{k}'], (100 * P[f'SDF_H{k}'] / P[f'MEAN_H{k}'].abs()).where(P[f'DISP_H{k}'].notna()))[1] < 1e-9
    add('DISP = 100 × 标准差 ÷ |均值|，有定义的都满足券商数 ≥ 2 且 |均值| ≥ 0.10；B3 版 = 券商数 ≥ 3 时的 DISP；LN 版 = ln(1 + DISP)', ok, '')

    ref = pd.read_csv(study_dir(UP, sample, version) / 'reg.csv', encoding='utf-8-sig')
    ref = ref[(ref.case == 'flow')].assign(yk=lambda t: t.y.str.extract(r'(H\d)', expand=False))
    mine = reg[(reg.group == 'main') & reg.spec.isin([3, 4])].assign(yk=lambda t: t.y.str.extract(r'(H\d)', expand=False))
    m = mine.merge(ref, on=['cls', 'spec', 'yk'], suffixes=('', '_ref'), how='outer', indicator=True)
    both = bool((m._merge == 'both').all())
    e = m[m.estimable & m.estimable_ref]
    mx = max(float((e[v] - e[v + '_ref']).abs().max()) for v in ('coef', 't', 'n', 'n_clusters', 'r2')) if both else np.nan
    add(f'主回归（K3、设定 3 / 4）与 {UP} 的 reg.csv 中 case = flow 的各行逐格相同', both and mx < 1e-9 and bool((m.estimable == m.estimable_ref).all()),
        f'{len(mine)} 行，两边都有 {int((m._merge == "both").sum())}，可估计 {len(e)}，最大差 {mx:.1e}')

    cols =['stock_code', 'sw', 'LN_MKCAP', 'CD', 'n_sel'] + [cname(g, c) for c in CLS for g in GEN if not g.startswith('SEL_DATE')]
    ndiff = 0
    for c in cols:
        a, b = P[c], o[c].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(a):
            ndiff += int((~np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=0, atol=0, equal_nan=True)).sum())
        else:
            na, nb = a.isna().to_numpy(), b.isna().to_numpy()  # 两边都缺失算相同（缺失值在两边的写法可能不同）
            ndiff += int(((na != nb) | (~na & ~nb & (a.astype(str).to_numpy() != b.astype(str).to_numpy()))).sum())
    add(f'解释变量、控制变量、行业、CD 各列与 {UP} 的 panel.parquet 逐格相同', ndiff == 0, f'{len(cols)} 列，不同的格 {ndiff}')
    return pd.DataFrame(chk)


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.config import study_dir
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    fu = study_dir(UP, sample, version) / 'panel.parquet'
    if not fu.exists():
        raise SystemExit(f'缺少 {fu}。请先运行 python run.py study {UP}')
    old = pd.read_parquet(fu)
    codes = sorted(old.code.unique())
    if len(old) != len(codes) * len(MONTHS) or old.duplicated(['code', 'month']).any() or sorted(old.month.unique()) != MONTHS:
        raise SystemExit(f'{UP} 的面板不是公司 × 12 个月')
    dd = H.disclosure(codes)
    ends = [str(pd.Period(MONTHS[0], 'M') + i) for i in range(13)]
    y1 = H.y1_targets(codes, ends, dd)
    D, files, q = disp_table(codes, y1)
    print(f'预测分歧度完成：' + '、'.join(f'{k} 有定义 {v["n_defined"]}' for k, v in q.items()) + f'（{time.perf_counter() - t0:.1f} 秒）')
    keep = ['code', 'stock_code', 'month', 'sw', 'LN_MKCAP', 'CD', 'n_sel'] + [cname(g, c) for c in CLS for g in GEN]
    P = old[keep].merge(D, on=['code', 'month'], how='left', validate='1:1')
    regs, terms, fms = [], [], []
    for c in CLS:
        G = generic(P, c)
        r, tm = regress(G, c)
        regs.append(r)
        terms.append(tm)
        fms.append(fama_macbeth(G, c))
        print(f'{c}：回归 {len(r)} 个（不可估计 {int((~r.estimable).sum())} 个）（{time.perf_counter() - t0:.1f} 秒）')
    reg, terms, fm_tab = pd.concat(regs, ignore_index=True), pd.concat(terms, ignore_index=True), pd.concat(fms, ignore_index=True)
    chk = selfcheck(P, old, reg, [f['month'] for f in files], sample, version)
    for f in out.iterdir():  # 覆盖本研究自己的输出目录
        if f.is_file():
            f.unlink()
    P.to_parquet(out / 'panel.parquet', index=False)
    for k, t in dict(reg=reg, reg_terms=terms, fm=fm_tab, desc=describe(P), selfcheck=chk).items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1),
               upstream=dict(panel=fu.as_posix(), forecasts='src.config.EST_DIR', financial='src.config.FINANCIAL'), est_files=files,
               n_panel=len(P), n_codes=len(codes), disp_winsor=q, n_regressions=len(reg), n_not_estimable=int((~reg.estimable).sum()),
               n_main_defined={c: {y: int((P[cname('DIV_K3', c)].notna() & P[y].notna()).sum()) for y in YS} for c in CLS},
               params=dict(specs={k: dict(fe=v[0]) for k, v in SPECS.items()}, ys=YS, alt=ALT, xs=XS, controls=CTRL, winsor=WP,
                           min_brokers=2, cut=A.CUT, drop_dec=H.DROP_DEC, q1=list(H.Q1), fm_min=FM_MIN),
               selfcheck=dict(n=len(chk), n_ok=int(chk.ok.sum()), failed=chk.loc[~chk.ok, 'item'].tolist()))
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.max_colwidth', 150):
        print(reg[reg.group == 'main'][['cls', 'spec', 'y', 'coef', 't', 'p', 'stars', 'n', 'n_clusters']].to_string(index=False))
        print(chk.to_string(index=False))
    print(f'自检 {int(chk.ok.sum())}/{len(chk)} 项通过；输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
