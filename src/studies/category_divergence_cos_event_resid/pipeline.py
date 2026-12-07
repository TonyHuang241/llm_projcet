"""category_divergence_cos_event_resid 的主流程：读上游 panel → 重新选出入选研报（上游 event_cd）并核对 CD_B5 → 同一批研报的 AFD_SAME →
第一步（分事件类型的 RES、合并的 RES2）→ 第二步回归 → 核对 → 写输出（口径见本目录 __init__.py 开头）。

复用（只调用、不修改）：category_divergence_cos_event.pipeline 的 load_reports、event_cd、CTRL、SPECS、SPEC_NOTE、ETYPES；
category_divergence_monthly.afd.finish（门槛 MIN_AFD_BROKERS、CUT）；回归 category_divergence_volume.compute.reg；src.ols 的 ols、
drop_singletons、fe_dummies、t_pvalue、stars。"""
import time

import numpy as np
import pandas as pd

from src.ols import drop_singletons, fe_dummies, ols, stars, t_pvalue
from src.studies.category_divergence_cos_event import pipeline as E
from src.studies.category_divergence_monthly import afd as A
from src.studies.category_divergence_volume import compute as V

STUDY = 'category_divergence_cos_event_resid'
UP = 'category_divergence_cos_event'
CSV_KW = dict(index=False, encoding='utf-8-sig', lineterminator='\n')
CD = 'CD_B5'
CALIBERS = {'A': 'AFD_W', 'B': 'AFD_SAME_W'}  # A = 上游窗口 [d − 8, d − 2] 内预测表的预测；B = 同一批研报自己的预测
CAL_NOTE = {'A': '口径 A：AFD_W（窗口 [d − 8, d − 2] 内预测表、各券商最新一条）', 'B': '口径 B：AFD_SAME_W（算 CD 的同一批研报自己的预测）'}
CTRL = E.CTRL
SPECS, SPEC_NOTE, ETYPES = E.SPECS, E.SPEC_NOTE, E.ETYPES
MINB, WIN_P = A.MIN_AFD_BROKERS, 0.01
YS = ['CAR_CAPM', 'CAR_FF3', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E', 'ABS_CAR_CAPM', 'ABS_CAR_FF3']
Y_SUPP = {'ABS_CAR_CAPM', 'ABS_CAR_FF3'}  # 补充的被解释变量
CHECKS = []


def check(item, expected, actual, ok, note=''):
    CHECKS.append(dict(item=item, expected=expected, actual=actual, ok=bool(ok), note=note))


# ---------------------------------------------------------------- 上游、同一批研报
def load_panel(sample, version):
    from src.config import study_dir
    f = study_dir(UP, sample, version) / 'panel.parquet'
    if not f.exists():
        raise SystemExit(f'缺少 {f}。请先运行 python run.py study {UP} --sample {sample} --version {version}')
    P = pd.read_parquet(f)
    if P.event_id.duplicated().any():
        raise SystemExit('上游 panel 的 event_id 有重复')
    return P, f


def same_batch(P, xr):
    """按上游规则重新选出入选研报，核对 CD_B5、n_sel、n_sel_nonempty，返回每个事件的 N、MEAN、SDF、AFD、CUT（同一批图非空入选研报
    自己的 2024 财年 EPS 预测）和图非空但没有预测的篇数。"""
    ev = P[['event_id', 'stock_code', 'c', 'prev_lo', 'pre_lo_excl']]
    cd, sel = E.event_cd(xr, ev)
    m = P[['event_id', CD, 'n_sel', 'n_sel_nonempty']].merge(cd[['event_id', CD, 'n_sel', 'n_sel_nonempty']], on='event_id',
                                                               suffixes=('', '_re'), validate='1:1')
    same_na = (m[CD].isna() == m[f'{CD}_re'].isna()).all()
    diff = float((m[CD] - m[f'{CD}_re']).abs().max())
    ok = same_na and diff < 1e-12 and (m.n_sel == m.n_sel_re).all() and (m.n_sel_nonempty == m.n_sel_nonempty_re).all()
    check('(a) 重算的 CD_B5 与上游 panel 一致（缺失位置、数值、n_sel、n_sel_nonempty）', '一致，最大差 < 1e-12',
          f'缺失位置一致={same_na}；最大差={diff:.3g}；有定义 {int(m[CD].notna().sum())} 个', ok)
    if not ok:
        raise SystemExit('重算的 CD_B5 与上游不一致')
    if (sel.date > sel.event_id.map(P.set_index('event_id').c)).any():
        raise SystemExit('入选研报发布日晚于截止日')
    ne = sel[sel.m > 0]
    s = ne[ne.F.notna()]
    g = s.groupby('event_id').F
    sm = pd.DataFrame({'N': g.size(), 'MEAN': g.mean(), 'SDF': g.std(ddof=1)}).reindex(P.event_id)
    f = A.finish(sm, MINB, 'eps')
    out = pd.DataFrame({'event_id': P.event_id.to_numpy()})
    for k, col in (('N', 'N_SAME'), ('MEAN', 'MEAN_SAME'), ('SDF', 'SDF_SAME'), ('AFD', 'AFD_SAME'), ('CUT', 'CUT_SAME')):
        out[col] = f[k].to_numpy()
    out['N_NE_NOF'] = P.event_id.map(ne[ne.F.isna()].groupby('event_id').size()).fillna(0).astype('int64').to_numpy()
    return out, sel


# ---------------------------------------------------------------- 第一步
def first_by_type(P, main, cal):
    """主样本内每种事件类型：AFD = a + b CD_B5 + e（AFD = CALIBERS[cal]）。返回 (每类一行的表, 残差 Series)。"""
    AFD = CALIBERS[cal]
    rows, res = [], pd.Series(np.nan, index=P.index)
    for t in ETYPES:
        d = P[main & (P.etype == t)]
        if d.stock_code.duplicated().any():
            raise SystemExit(f'{t}：同一事件类型内同一公司有多个事件')
        y, x = d[AFD].to_numpy(float), d[CD].to_numpy(float)
        X = np.column_stack([np.ones(len(d)), x])
        r = ols(y, X, d.stock_code.to_numpy())
        n, k = len(d), r['k']
        s2 = (r['e'] @ r['e']) / (n - k)
        se_ols = float(np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1]))
        b = float(r['b'][1])
        res[d.index] = r['e']
        t_ols, t_hc = b / se_ols, b / r['se_hc1'][1]
        rows.append(dict(caliber=cal, afd=AFD, step='RES', etype=t, n=n, a=float(r['b'][0]), b=b, se_ols=se_ols, t_ols=t_ols, p_ols=t_pvalue(t_ols, n - k),
                         stars_ols=stars(t_pvalue(t_ols, n - k)), se_hc1=float(r['se_hc1'][1]), t_hc1=t_hc, p_hc1=t_pvalue(t_hc, n - k),
                         stars_hc1=stars(t_pvalue(t_hc, n - k)), r2=float(r['r2']), b_per_sd_cd=b * float(np.std(x, ddof=1)),
                         corr_res_afd=float(np.corrcoef(r['e'], y)[0, 1]), corr_res_cd=float(np.corrcoef(r['e'], x)[0, 1]),
                         mean_res=float(r['e'].mean()), mean_afd=float(y.mean()), sd_afd=float(y.std(ddof=1)), mean_cd=float(x.mean()),
                         sd_cd=float(x.std(ddof=1))))
    d = P[main]
    rows.append(dict(caliber=cal, afd=AFD, step='RES', etype='合计（各类残差合并）', n=int(main.sum()),
                     corr_res_afd=float(np.corrcoef(res[main], d[AFD])[0, 1]), corr_res_cd=float(np.corrcoef(res[main], d[CD])[0, 1]),
                     mean_res=float(res[main].mean()), mean_afd=float(d[AFD].mean()), sd_afd=float(d[AFD].std()),
                     mean_cd=float(d[CD].mean()), sd_cd=float(d[CD].std())))
    return pd.DataFrame(rows), res


def first_pooled(P, main, cal):
    """主样本合并：AFD 对 CD_B5 + 控制变量 + 事件类型 FE + 行业 FE（先剔除单例），残差 RES2。返回 (表, 残差, 全部系数)。"""
    AFD = CALIBERS[cal]
    fe = ['etype', 'sw']
    s = P.loc[main, [AFD, CD] + CTRL + fe + ['stock_code']].dropna()
    s, n_single = drop_singletons(s, fe)
    X = np.column_stack([np.ones(len(s)), s[[CD] + CTRL].to_numpy(float), fe_dummies(s, fe)])
    r = ols(s[AFD].to_numpy(float), X, s.stock_code.to_numpy())
    res = pd.Series(np.nan, index=P.index)
    res[s.index] = r['e']
    rows = []
    for i, v in enumerate([CD] + CTRL, start=1):
        t = r['b'][i] / r['se_cl'][i]
        rows.append(dict(caliber=cal, afd=AFD, step='RES2', etype='合并（事件类型 FE + 行业 FE + 控制变量）', term=v, n=r['n'], n_clusters=r['G'],
                         n_singletons=n_single, b=float(r['b'][i]), se_cl=float(r['se_cl'][i]), t_cl=float(t),
                         p_cl=t_pvalue(t, r['G'] - 1), stars_cl=stars(t_pvalue(t, r['G'] - 1)), r2=float(r['r2']),
                         b_per_sd_cd=float(r['b'][i] * s[CD].std()) if v == CD else np.nan,
                         corr_res_afd=float(np.corrcoef(r['e'], s[AFD])[0, 1]), corr_res_cd=float(np.corrcoef(r['e'], s[CD])[0, 1]),
                         mean_res=float(r['e'].mean())))
    return pd.DataFrame(rows), res


# ---------------------------------------------------------------- 第二步
def reg_list(P, cal):
    """(分析, 样本键, 数据, x, xs_extra, 设定)。样本列 in_main_<cal>、in_afd_ctrl_<cal>，残差列 RES_<cal>、RES2_<cal>。"""
    AFD = CALIBERS[cal]
    main, supp, r2ok = P[f'in_main_{cal}'], P[f'in_afd_ctrl_{cal}'], P[f'RES2_{cal}'].notna()
    out = [('afd', 'main', P[main], AFD, [], no) for no in SPECS]
    out += [('afd', 'afd_ctrl', P[supp], AFD, [], no) for no in SPECS]
    out += [('res', 'main', P[main], f'RES_{cal}', [], no) for no in SPECS]
    out += [('res2', 'res2', P[r2ok], f'RES2_{cal}', [], no) for no in SPECS]
    out += [('joint', 'main', P[main], AFD, [CD], no) for no in (3, 4)]
    return out


def regress(P):
    rows, terms = [], []
    for cal in CALIBERS:
        for y in YS:
            for an, sk, d, x, extra, no in reg_list(P, cal):
                fe, has_c = SPECS[no]
                ctrl = CTRL if has_c else []
                core, trows, s = V.reg(d, y, x, ctrl, fe, 'stock_code', xs_extra=extra)
                base = dict(caliber=cal, analysis=an, sample=sk, y=y, y_supplement=int(y in Y_SUPP), spec=no, spec_note=SPEC_NOTE[no],
                            xs='+'.join([x] + extra), controls_list='+'.join(ctrl) or '无', fe_list='+'.join(fe))
                for t in trows:
                    is_core = t['X'] in [x] + extra
                    terms.append(dict(base, term=t['X'], is_core=int(is_core), coef=t['coef'], se=t['se'], t=t['t'], p=t['p'],
                                      stars=stars(t['p']), n=t['n'], n_clusters=t['n_clusters'], r2=t['r2'], adj_r2=t['adj_r2']))
                    if is_core:
                        rows.append(dict(base, x=t['X'], coef=t['coef'], se=t['se'], t=t['t'], p=t['p'], stars=stars(t['p']), n=t['n'],
                                         n_firms=core['n_firms'], n_clusters=t['n_clusters'], n_singletons=t['n_singletons'], r2=t['r2'],
                                         adj_r2=t['adj_r2'], r2_within=core['r2_within'], y_mean=t['y_mean'], y_sd=t['y_sd'], k=t['k']))
    return pd.DataFrame(rows), pd.DataFrame(terms)


def numpy_spec1(d, y, x):
    """设定 ① 的独立重算：去缺失、剔除事件类型单例、x 样本内标准化（ddof = 1），常数 + x + 事件类型虚拟变量，lstsq；CR1 标准误手算。"""
    s = d[[y, x, 'etype', 'stock_code']].dropna()
    while True:
        c = s.etype.map(s.etype.value_counts())
        if (c > 1).all():
            break
        s = s[c > 1]
    z = (s[x] - s[x].mean()) / s[x].std(ddof=1)
    types = sorted(s.etype.unique())
    X = np.column_stack([np.ones(len(s)), z.to_numpy()] + [(s.etype == t).to_numpy(float) for t in types[1:]])
    yv = s[y].to_numpy(float)
    b = np.linalg.lstsq(X, yv, rcond=None)[0]
    e = yv - X @ b
    n, k = X.shape
    inv = np.linalg.inv(X.T @ X)
    _, gi = np.unique(s.stock_code.to_numpy(), return_inverse=True)
    G = gi.max() + 1
    S = np.zeros((G, k))
    np.add.at(S, gi, X * e[:, None])
    se = np.sqrt((inv @ S.T @ S @ inv)[1, 1] * G / (G - 1) * (n - 1) / (n - k))
    return float(b[1]), float(se), n


# ---------------------------------------------------------------- 样本、描述
def dist(v):
    v = pd.to_numeric(v, errors='coerce').astype(float).dropna()
    q = v.quantile([0.01, 0.25, 0.5, 0.75, 0.99]).to_numpy() if len(v) else np.full(5, np.nan)
    return dict(n=len(v), mean=v.mean(), sd=v.std(ddof=1), min=v.min(), p01=q[0], p25=q[1], p50=q[2], p75=q[3], p99=q[4], max=v.max())


def sample_desc(P):
    rows = []
    masks = [('全部事件', pd.Series(True, index=P.index)), ('CD_B5 有定义', P[CD].notna()), ('AFD_W 有定义', P.AFD_W.notna()),
             ('AFD_SAME 有定义', P.AFD_SAME.notna())]
    for cal in CALIBERS:
        masks += [(f'{cal} 主样本：CD_B5 与 {CALIBERS[cal]} 都有定义', P[f'in_main_{cal}']),
                  (f'{cal} 补充样本：{CALIBERS[cal]} 与控制变量都有定义', P[f'in_afd_ctrl_{cal}']),
                  (f'{cal} RES2 有定义', P[f'RES2_{cal}'].notna())]
    masks += [('A、B 主样本的交集', P.in_main_A & P.in_main_B),
              ('同一批研报有预测的够 2 篇但 |均值| < 0.10 元被剔除', P.CUT_SAME == 1)]
    for name, mk in masks:
        r = dict(section='sample', item=name)
        for t in ETYPES:
            r[t] = int((mk & (P.etype == t)).sum())
        r['合计'] = int(mk.sum())
        rows.append(r)
    out = pd.DataFrame(rows)
    drows = []
    for sname, mk in (('AFD_SAME 有定义的全部事件', P.AFD_SAME.notna()), ('AFD_W 有定义的全部事件', P.AFD_W.notna()),
                      ('A 主样本', P.in_main_A), ('B 主样本', P.in_main_B)):
        for g, gm in [('合计', mk)] + [(t, mk & (P.etype == t)) for t in ETYPES]:
            for v in ['AFD_W', 'AFD', 'N_AFD', 'AFD_SAME', 'AFD_SAME_W', 'N_SAME', 'N_NE_NOF', CD, 'RES_A', 'RES2_A', 'RES_B', 'RES2_B']:
                drows.append(dict(section='desc', sample=sname, group=g, variable=v, **dist(P.loc[gm, v])))
    crow = []
    for sname, mk in (('AFD_SAME_W 与 AFD_W 都有定义的全部事件', P.AFD_SAME_W.notna() & P.AFD_W.notna()),
                      ('A、B 主样本的交集', P.in_main_A & P.in_main_B)):
        d = P[mk]
        crow.append(dict(section='corr', sample=sname, n=len(d), pearson_W=d.AFD_SAME_W.corr(d.AFD_W),
                         spearman_W=d.AFD_SAME_W.rank().corr(d.AFD_W.rank()), pearson_raw=d.AFD_SAME.corr(d.AFD),
                         corr_AFD_SAME_W_CD=d.AFD_SAME_W.corr(d[CD]), corr_AFD_W_CD=d.AFD_W.corr(d[CD])))
    for cal in CALIBERS:
        d = P[P[f'in_main_{cal}']]
        crow.append(dict(section='corr', sample=f'{cal} 主样本', n=len(d), corr_AFD_W_CD=d.AFD_W.corr(d[CD]) if cal == 'A' else np.nan,
                         corr_AFD_SAME_W_CD=d.AFD_SAME_W.corr(d[CD]) if cal == 'B' else np.nan))
    return pd.concat([out, pd.DataFrame(drows), pd.DataFrame(crow)], ignore_index=True)


# ---------------------------------------------------------------- 说明
NOTE = """{study} 输出说明（运行时自动生成；探索性附加分析）

口径全文见 src/studies/{study}/__init__.py 开头。两套口径都跑：
  口径 A：AFD = AFD_W（上游：窗口 [d − 8, d − 2] 内预测表、每家券商最新一条 2024 财年 EPS 预测，≥ 2 家、|均值| ≥ 0.10 元，1%/99% 缩尾）；
  口径 B：AFD = AFD_SAME_W（算 CD_B5 的同一批研报：截止日 c = d − 9 之前每家券商最新一份、图非空的入选研报，自己的 2024 财年 EPS 预测）。
  CD 两套都是上游 CD_B5（入选规则直接调用上游 event_cd 重新选出，重算的 CD_B5 与上游一致）。
注意：RES、RES2 是第一步回归生成的回归元，第二步的标准误没有做生成回归元修正（Murphy-Topel 或自助法），t 值偏乐观。

文件：
  panel.parquet：上游 panel 全部列 + 下列新列，每个 公司 × 财报披露事件 一行（1168 个事件）。
    N_SAME、MEAN_SAME、SDF_SAME：同一批图非空入选研报中有 2024 财年 EPS 预测的篇数、均值（元）、样本标准差
    N_NE_NOF：图非空入选研报中没有 2024 财年 EPS 预测的篇数
    AFD_SAME：100 × SDF_SAME ÷ |MEAN_SAME|（N_SAME ≥ 2 且 |均值| ≥ 0.10 元）；CUT_SAME：篇数够但 |均值| < 0.10 元被剔除记 1
    AFD_SAME_W：AFD_SAME 在有定义的全部事件上按 1%、99% 分位缩尾（分位 {lo:.4f}、{hi:.4f}，基数 {nb}）
    ABS_CAR_CAPM、ABS_CAR_FF3：|CAR_CAPM|、|CAR_FF3|（补充的被解释变量）
    in_main_A / in_main_B：主样本（CD_B5 与该口径 AFD 都有定义）；in_afd_ctrl_A / in_afd_ctrl_B：补充样本（该口径 AFD 与四个控制变量都有定义）
    RES_A / RES_B：主样本内按事件类型分别做 AFD 对 CD_B5 的截面回归的残差
    RES2_A / RES2_B：主样本内 AFD 对 CD_B5 + 控制变量 + 事件类型 FE + 行业 FE 的合并回归残差（先剔除事件类型、行业单例）
  first_stage.csv：第一步（caliber 列区分口径）。step = RES 时每种事件类型一行：n、a、b（原始单位）、se_ols / t_ols / p_ols（普通 OLS）、
    se_hc1 / t_hc1 / p_hc1（HC1；同一事件类型内每家公司一个事件，按公司聚类与 HC1 相同）、r2、b_per_sd_cd（CD 增加一个标准差对应的 AFD 变化）、
    corr_res_afd、corr_res_cd、mean_res，以及 AFD、CD 的均值和标准差；“合计”行是各类残差合并后的相关系数。
    step = RES2 时每个系数一行（按公司聚类 CR1，p 用 t(G − 1)）。
  reg.csv：每个回归的核心系数一行（joint 每个回归两行：AFD、CD_B5）：caliber（A / B）、analysis（afd / res / res2 / joint）、sample
    （main = 主样本；afd_ctrl = 补充样本；res2 = RES2 有定义）、y、y_supplement（1 = 补充的绝对值被解释变量）、spec（1–4）、xs、x、
    controls_list、fe_list、coef（x 在回归样本内标准化后的系数）、se（按公司聚类 CR1）、t、p（t(G − 1)）、stars（* 10%、** 5%、*** 1%）、
    n、n_firms、n_clusters、n_singletons、r2、adj_r2、r2_within、y_mean、y_sd、k。
  reg_terms.csv：每个回归的全部系数（核心变量为标准化后，控制变量为原始单位；常数项和固定效应不列）。
  sample_desc.csv：section = sample：各样本的事件数（五种事件类型和合计）；desc：描述统计；corr：AFD_SAME 与 AFD_W、CD_B5 的相关系数。

设定：""" + '；'.join(f'{"①②③④"[k - 1]} {v}' for k, v in SPEC_NOTE.items()) + """。控制变量 = """ + '、'.join(CTRL) + """。

核对：
"""


def run(sample, version, out):
    t0 = time.perf_counter()
    CHECKS.clear()
    P, pf = load_panel(sample, version)
    xr, _ = E.load_reports(sample, version)
    sb, sel = same_batch(P, xr)
    P = P.merge(sb, on='event_id', how='left', validate='1:1')
    base = P.AFD_SAME.dropna()
    lo, hi = base.quantile([WIN_P, 1 - WIN_P]).to_numpy()
    P['AFD_SAME_W'] = P.AFD_SAME.clip(lo, hi)
    P['ABS_CAR_CAPM'], P['ABS_CAR_FF3'] = P.CAR_CAPM.abs(), P.CAR_FF3.abs()
    print(f'同一批研报 AFD_SAME 有定义 {len(base)} 个事件（{time.perf_counter() - t0:.1f} 秒）')

    fss = []
    for cal, AFD in CALIBERS.items():
        main = P[CD].notna() & P[AFD].notna()
        P[f'in_main_{cal}'] = main
        P[f'in_afd_ctrl_{cal}'] = P[AFD].notna() & P[CTRL].notna().all(axis=1)
        fs1, res = first_by_type(P, main, cal)
        fs2, res2 = first_pooled(P, main, cal)
        fss += [fs1, fs2]
        rc, r2c = f'RES_{cal}', f'RES2_{cal}'
        P[rc], P[r2c] = res, res2
        for t in ETYPES:
            m = main & (P.etype == t)
            mr, cr = float(P.loc[m, rc].mean()), float(np.corrcoef(P.loc[m, rc], P.loc[m, CD])[0, 1])
            check(f'(d) {rc} 在 {t} 内均值为 0、与 CD_B5 不相关', '|均值| < 1e-10，|相关| < 1e-10', f'均值={mr:.2e}；相关={cr:.2e}',
                  abs(mr) < 1e-10 and abs(cr) < 1e-10)
        check(f'(d) {rc} 恰在主样本上有定义', int(main.sum()), int(P[rc].notna().sum()), P[rc].notna().eq(main).all())
        ok2 = P[r2c].notna()
        mx = max(abs(np.corrcoef(P.loc[ok2, r2c], P.loc[ok2, v])[0, 1]) for v in [CD] + CTRL)
        check(f'(d) {r2c} 与 CD_B5、控制变量不相关', '|相关| < 1e-10', f'最大 |相关| = {mx:.2e}；n = {int(ok2.sum())}', mx < 1e-10)
    n_a = int(P.in_main_A.sum())
    by_t = {t: int((P.in_main_A & (P.etype == t)).sum()) for t in ETYPES}
    up = {'年报': 29, E.MERGED: 29, '一季报': 129, '中报': 210, '三季报': 238}  # 上游 sample_steps.csv 第 9 步（CD_B5 有定义的事件中 AFD 有定义）
    check('(c) 口径 A 主样本数与上游一致', f'635；{up}', f'{n_a}；{by_t}', n_a == 635 and by_t == up)

    reg, terms = regress(P)
    for cal, an, sk, y, x in (('A', 'afd', 'main', 'CAR_CAPM', 'AFD_W'), ('A', 'res', 'main', 'LN_VOL_E', 'RES_A'),
                              ('A', 'res2', 'res2', 'ABS_CAR_FF3', 'RES2_A'), ('B', 'res', 'main', 'AB_E', 'RES_B')):
        d = P[P[f'in_main_{cal}']] if sk == 'main' else P[P[f'RES2_{cal}'].notna()]
        b, se, n = numpy_spec1(d, y, x)
        r = reg[(reg.caliber == cal) & (reg.analysis == an) & (reg['sample'] == sk) & (reg.y == y) & (reg.spec == 1)].iloc[0]
        check(f'(b) numpy 独立重算设定 ①（口径 {cal}）：{y} ~ {x}', f'coef={r.coef:.10f}，se={r.se:.10f}，n={r.n}',
              f'coef={b:.10f}，se={se:.10f}，n={n}', abs(b - r.coef) < 1e-9 and abs(se - r.se) < 1e-9 and n == r.n)
    sd = sample_desc(P)

    out.mkdir(parents=True, exist_ok=True)
    P.to_parquet(out / 'panel.parquet', index=False)
    pd.concat(fss, ignore_index=True).to_csv(out / 'first_stage.csv', **CSV_KW)
    reg.to_csv(out / 'reg.csv', **CSV_KW)
    terms.to_csv(out / 'reg_terms.csv', **CSV_KW)
    sd.to_csv(out / 'sample_desc.csv', **CSV_KW)
    lines = [NOTE.format(study=STUDY, lo=lo, hi=hi, nb=len(base))]
    lines += [f'  [{"通过" if c["ok"] else "未通过"}] {c["item"]}：应为 {c["expected"]}；实际 {c["actual"]}' + (f'（{c["note"]}）' if c['note'] else '')
              for c in CHECKS]
    lines += ['', f'上游：{pf.as_posix()}；入选研报来源 category_divergence_monthly 的 reports.parquet（F 列 = 本篇 2024 财年 EPS 预测，'
                  '已与 afd.own_value(…, 2024) 逐篇核对一致）。']
    (out / '说明.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    for c in CHECKS:
        print(('通过 ' if c['ok'] else '未通过 ') + c['item'] + '：' + str(c['actual']))
    if not all(c['ok'] for c in CHECKS):
        raise SystemExit('有核对未通过，见 说明.txt')
    print(f'输出在 {out}（{time.perf_counter() - t0:.1f} 秒）')
