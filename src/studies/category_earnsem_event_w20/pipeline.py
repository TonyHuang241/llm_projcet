"""category_earnsem_event_w20 的主流程（口径见本目录 __init__.py）。

复用（只调用、不修改）：category_divergence_cos_event.pipeline 的 load_reports、load_disclosures、make_events、select_event、event_afd、
load_factors、event_market、mkcap_at、ETYPES、ANNUAL_TYPES、SPECS；category_earnsem_event.pipeline 的 load_factors（因素集合）、report_sets、
report_vectors、pair_mean、soft_sim；category_earnsem_event 输出目录的因素向量缓存；category_divergence_cos_abvol.compute.cos_snapshot；
category_divergence_monthly.compute 的 SEL_SORT、one_snapshot；category_divergence_monthly.afd 的 load_est、valid_rows、to_long；
category_divergence_volume.compute 的 Market、reg；src.ols 的 winsor、stars。"""
import json
import time

import numpy as np
import pandas as pd

from src.ols import stars, winsor
from src.studies.category_divergence_cos_abvol import compute as K
from src.studies.category_divergence_cos_event import pipeline as E
from src.studies.category_divergence_monthly import afd as A
from src.studies.category_divergence_monthly import compute as C
from src.studies.category_divergence_volume import compute as V
from src.studies.category_earnsem_event import pipeline as ES

STUDY = 'category_earnsem_event_w20'
UP_EMB = 'category_earnsem_event'
CSV_KW = E.CSV_KW
EARN = ES.EARN
FIN = E.FIN
SEL_LO, CUT, W_LO, W_HI = -30, -10, -9, -2  # 相对 d 的日历日
POST_LO, POST_HI = -1, 30  # 修正方向的“披露后”窗口 [d − 1, d + 30]
PRE_DAYS = 105
FY = 2024
WIN_P = 0.01
KC = 100  # C100 的簇数
THS = {'K2': 2, 'K3': 3}
CD_THS = {'B3': 'CD_B3', 'B5': 'CD_B5'}
CTRL_E = ['LN_MKCAP', 'LN_NB_E', 'LN_UNITS_E', 'AGE_E']
CTRL_CD = ['LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']
SPECS = {k: v for k, v in E.SPECS.items() if k in (2, 3, 4)}
SPEC_NOTE = {2: '财报期 FE + 控制变量', 3: '② + 申万一级行业 FE', 4: '公司 + 财报期 FE + 控制变量'}
YS = ['AFD_W', 'SCAR_RAW', 'SCAR_CAPM', 'SCAR_FF3', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E']
CARS = ['RAW', 'CAPM', 'FF3', 'MKT']
Q_PREV = {'20231231': '20221231', '20240331': '20230331', '20240630': '20230630', '20240930': '20230930'}


def day(s, k=0):
    return (pd.Timestamp(s) + pd.Timedelta(days=k)).strftime('%Y%m%d')


# ---------------------------------------------------------------- 事件与窗口
def events(xr):
    code2stock = dict(zip(xr.stock_code.str[:6], xr.stock_code))
    codes = sorted(code2stock)
    ds = E.load_disclosures(codes)
    ev = E.make_events(ds, code2stock)
    # 覆盖成本研究的时点（event_afd 读 c、w_lo、w_hi、pre_lo_excl；w14、wl 两个口径不用，令其等于 W 以免多读文件）
    ev['sel_lo'] = [day(d, SEL_LO) for d in ev.d]
    ev['c'] = [day(d, CUT) for d in ev.d]
    ev['w_lo'] = [day(d, W_LO) for d in ev.d]
    ev['w_hi'] = [day(d, W_HI) for d in ev.d]
    for k in ('w14', 'wl'):
        ev[f'{k}_lo'], ev[f'{k}_hi'] = ev.w_lo, ev.w_hi
    ev['pre_lo_excl'] = [day(c, -PRE_DAYS) for c in ev.c]
    ev['post_lo'] = [day(d, POST_LO) for d in ev.d]
    ev['post_hi'] = [day(d, POST_HI) for d in ev.d]
    assert (ev.sel_lo < ev.c).all() and (ev.c < ev.w_lo).all() and (ev.w_hi < ev.post_lo).all()
    return ev, ds, codes


# ---------------------------------------------------------------- 因素向量
def factor_vectors(sample, version):
    """直接读 category_earnsem_event 的缓存（文本清单必须与现算的完全相同，否则报错，不重新计算、不写缓存）。"""
    from src.config import study_dir
    up = study_dir(UP_EMB, sample, version)
    ft, fv = up / 'factor_texts.parquet', up / 'factor_vectors.npy'
    if not (ft.exists() and fv.exists()):
        raise SystemExit(f'缺少因素向量缓存 {up}；请先运行 python run.py study {UP_EMB}')
    fac = ES.load_factors(sample, version)
    texts = sorted(fac.cause.unique())
    if pd.read_parquet(ft).text.tolist() != texts:
        raise SystemExit('缓存的因素文本清单与现算的不一致；不重新计算')
    v = np.load(fv).astype('float32')
    return fac, texts, v / np.linalg.norm(v, axis=1, keepdims=True), dict(cache=fv.as_posix(), n_texts=len(texts))


# ---------------------------------------------------------------- 入选研报与分歧度
def event_divergence(xr, ev, sets, pos, vec, Cc):
    xs = xr.sort_values(C.SEL_SORT, kind='mergesort', na_position='first')
    by = {sc: g for sc, g in xs.groupby('stock_code', sort=False)}
    rows, sels = [], []
    for r in ev.itertuples(index=False):
        g = by.get(r.stock_code, xs.iloc[:0])
        sel = E.select_event(g, r.c, lo=r.sel_lo)
        rec = {'event_id': r.event_id, 'n_sel': len(sel), 'sel_first_date': sel.date.min() if len(sel) else None,
               'sel_last_date': sel.date.max() if len(sel) else None}
        if len(sel):  # 整图口径（并排参考）
            snap = C.one_snapshot(r.stock_code, f'{r.c[:4]}-{r.c[4:6]}', sel, permute=False)
            cs = K.cos_snapshot(sel)
            assert cs['n_cd'] == snap['n_sel_nonempty']
            rec.update(n_sel_nonempty=snap['n_sel_nonempty'], AGE_MEAN=snap['AGE_MEAN'], units_mean=snap.get('units_mean', np.nan),
                       CD_B3=cs['CD_S'], CD_B5=cs['CD_S_B5'])
        else:
            rec.update(n_sel_nonempty=0)
        se = sel[sel.report_id.isin(pos)]
        k = len(se)
        rec['KE'] = k
        if k:
            rec['UNITS_E'] = float(np.mean([len(sets[x]) for x in se.report_id]))
            rec['AGE_E'] = float(se.age.mean())
            rec['sel_e_last_date'] = se.date.max()
        if k >= 2:
            idx = [pos[x] for x in se.report_id]
            for m in ('EMB', f'C{KC}'):
                rec[f'ED_{m}'] = 1 - ES.pair_mean(vec[m][idx] @ vec[m][idx].T)
            fs = [Cc[sets[x]] for x in se.report_id]
            rec['ED_SOFT'] = 1 - float(np.mean([ES.soft_sim(fs[a], fs[b]) for a in range(k) for b in range(a + 1, k)]))
        rows.append(rec)
        sels.append(sel[['report_id', 'broker', 'date', 'age', 'm', 'm_EARN']].assign(event_id=r.event_id, has_earn=sel.report_id.isin(pos)))
    out = pd.DataFrame(rows).rename(columns={f'ED_C{KC}': 'ED_C100'})
    for c in ('n_sel', 'n_sel_nonempty', 'KE'):
        out[c] = out[c].fillna(0).astype('int64')
    return out, pd.concat(sels, ignore_index=True)


# ---------------------------------------------------------------- 预测：AFD 与修正方向
def event_revision(ev, codes):
    """SIGN_REV：同一券商 [d − 1, d + 30] 内最新一条减 (c − 105, d − 2] 内最新一条 FY2024 EPS 预测，两窗口都有的券商取均值。"""
    first = pd.Timestamp(ev.pre_lo_excl.min()).to_period('M')
    last = pd.Timestamp(ev.post_hi.max()).to_period('M')
    months = [str(p) for p in pd.period_range(first, last, freq='M')]
    est, _ = A.load_est(months)
    lg = A.to_long(A.valid_rows(est, codes), 'EPS')
    lg = lg[lg.ty == FY].assign(dstr=lambda t: t.RPT_DT.dt.strftime('%Y%m%d'))
    by = {c: g for c, g in lg.groupby('SEC_CD', sort=False)}
    rows = []
    for r in ev.itertuples(index=False):
        g = by.get(r.code)
        rec = {'event_id': r.event_id, 'N_REV': 0}
        if g is not None:
            pre = g[(g.dstr > r.pre_lo_excl) & (g.dstr <= r.w_hi)].groupby('ORG_CL', sort=False).tail(1).set_index('ORG_CL').F
            post = g[(g.dstr >= r.post_lo) & (g.dstr <= r.post_hi)].groupby('ORG_CL', sort=False).tail(1).set_index('ORG_CL').F
            both = pre.index.intersection(post.index)
            rec['N_REV'] = len(both)
            if len(both):
                rec['REV'] = float((post[both] - pre[both]).mean())
        rows.append(rec)
    out = pd.DataFrame(rows)
    out['SIGN_REV'] = np.sign(out.REV).where(out.REV.notna() & (out.REV != 0))
    return out, months


def event_ue(ev):
    f = pd.read_parquet(FIN, columns=['code', 'report_date', 'np_parent_company_owners_q'])
    npq = f.set_index(['code', 'report_date']).np_parent_company_owners_q
    if npq.index.duplicated().any():
        raise SystemExit('财务表同一公司同一报告期有多行')
    rows = []
    for r in ev.itertuples(index=False):
        dn = []
        for p in r.report_dates.split('+'):
            a, b = npq.get((r.code, p), np.nan), npq.get((r.code, Q_PREV[p]), np.nan)
            dn.append(a - b)
        ue = float(np.sum(dn)) if all(np.isfinite(dn)) else np.nan
        rows.append(dict(event_id=r.event_id, UE=ue, n_ue_parts=len(dn), n_ue_missing=int(sum(not np.isfinite(x) for x in dn))))
    out = pd.DataFrame(rows)
    out['SIGN_UE'] = np.sign(out.UE).where(out.UE.notna() & (out.UE != 0))
    return out


# ---------------------------------------------------------------- 市场：原始与市场调整的 CAR
def event_car_extra(ev, mkt, mk, F):
    rm = F.set_index('date').RM
    rows = []
    for r, st in zip(ev.itertuples(index=False), mkt.mkt_status):
        rec = {}
        s = mk.by.get(r.code)
        if st != 'ok' or s is None:
            rows.append(rec)
            continue
        dt, ret, n = s['date'], s['ret'], len(s['date'])
        i0 = int(np.searchsorted(dt, r.d, 'left'))
        for suf, (a, b) in E.CAR_WIN.items():
            w = np.arange(i0 + a, i0 + b + 1)
            if w.min() < 0 or w.max() >= n or not np.isfinite(ret[w]).all():
                continue
            rec[f'CAR_RAW{suf}'] = 100 * float(ret[w].sum())
            m = rm.reindex(dt[w]).to_numpy(float)
            if np.isfinite(m).all():
                rec[f'CAR_MKT{suf}'] = 100 * float((ret[w] - m).sum())
        rows.append(rec)
    return pd.DataFrame(rows, index=ev.index).reindex(columns=['CAR_RAW', 'CAR_MKT', 'CAR_RAW_02', 'CAR_MKT_02'])


# ---------------------------------------------------------------- 面板
def build_panel(ev, dv, afd, rev, ue, mkt, extra, mkc, sw):
    P = ev.join(mkt).join(extra).join(mkc)
    for t in (dv, afd, rev, ue):
        P = P.merge(t, on='event_id', how='left', validate='1:1')
    P['sw'] = P.code.map(sw)
    P['LN_MKCAP'] = np.log(P.mkcap.where(P.mkcap > 0))
    P['LN_NB_E'] = np.log(P.KE.where(P.KE > 0).astype(float))
    P['LN_UNITS_E'] = np.log(P.UNITS_E)
    P['LN_NB'] = np.log(P.n_sel_nonempty.where(P.n_sel_nonempty > 0).astype(float))
    P['LN_UNITS'] = np.log(P.units_mean)
    for th, n in THS.items():
        for m in ('EMB', 'SOFT', 'C100'):
            P[f'ED_{m}_{th}'] = P[f'ED_{m}'].where(P.KE >= n)
    cut = {}
    for v in ('AFD', 'AFD_PRE'):
        base = P[v].dropna()
        lo, hi = base.quantile([WIN_P, 1 - WIN_P]).to_numpy()
        w = winsor(base, WIN_P)
        assert np.isclose(w.min(), lo) and np.isclose(w.max(), hi)
        P[f'{v}_W'] = P[v].clip(lo, hi)
        cut[v] = dict(p01=float(lo), p99=float(hi), n_base=int(len(base)), n_clipped_low=int((base < lo).sum()), n_clipped_high=int((base > hi).sum()))
    for a, b in (('VOL_E', 'LN_VOL_E'), ('IVOL_E', 'LN_IVOL_E')):
        v = P[a].astype(float)
        P[b] = np.log(v.where(v > 0))
    for x in CARS:
        for suf in ('', '_02'):
            c = f'CAR_{x}{suf}'
            P[f'SCAR_{x}{suf}'] = P.SIGN_UE * P[c]
            P[f'SCAR_REV_{x}{suf}'] = P.SIGN_REV * P[c]
            P[f'ACAR_{x}{suf}'] = P[c].abs()
    P['is_annual'] = P.etype.isin(E.ANNUAL_TYPES)
    P['is_q1'] = P.etype == '一季报'
    return P.sort_values(['stock_code', 'd'], kind='mergesort').reset_index(drop=True), cut


# ---------------------------------------------------------------- 回归
def reg_list():
    out = []

    def add(group, case, case_name, measure, th, x, y, ctrl, subset='all'):
        for no, (fe, _) in SPECS.items():
            out.append(dict(group=group, case=case, case_name=case_name, measure=measure, threshold=th, spec=no, y=y, x=x, ctrl=list(ctrl),
                            fe=list(fe), subset=subset))
    for th in THS:
        x = f'ED_EMB_{th}'
        for y in YS:
            add('main', 'main', '主回归', 'EMB', th, x, y, CTRL_E)
        for c in ('RAW', 'CAPM', 'FF3', 'MKT'):
            add('supp', 'unsigned', '不乘方向的 CAR', 'EMB', th, x, f'CAR_{c}', CTRL_E)
        for c in CARS:
            add('supp', 'abs', '|CAR|', 'EMB', th, x, f'ACAR_{c}', CTRL_E)
        for c in CARS:
            add('supp', 'rev_sign', '分析师修正定方向的 SCAR', 'EMB', th, x, f'SCAR_REV_{c}', CTRL_E)
        add('supp', 'mkt', '市场调整的 SCAR', 'EMB', th, x, 'SCAR_MKT', CTRL_E)
        for y in YS:
            add('robust', 'no_annual', '去掉年报类事件（年报、年报和一季报合并）', 'EMB', th, x, y, CTRL_E, subset='no_annual')
            add('robust', 'q1_only', '只保留一季报事件', 'EMB', th, x, y, CTRL_E, subset='q1_only')
            add('robust', 'add_cd', '加控制同窗口 CD_B3', 'EMB', th, x, y, CTRL_E + ['CD_B3'])
        add('robust', 'add_pre', 'AFD 加控制 AFD_PRE_W', 'EMB', th, x, 'AFD_W', CTRL_E + ['AFD_PRE_W'])
        for c in ('RAW', 'CAPM', 'FF3'):
            add('robust', 'win02', 'SCAR 窗口 [0, +2]', 'EMB', th, x, f'SCAR_{c}_02', CTRL_E)
        for m in ('SOFT', 'C100'):
            for y in YS:
                add('robust', m.lower(), f'对照指标 ED_{m}', m, th, f'ED_{m}_{th}', y, CTRL_E)
    for th, x in CD_THS.items():
        for y in YS:
            add('cd', 'cd_main', '整图口径 CD（并排参考）', 'CD', th, x, y, CTRL_CD)
    return out


def regress(P):
    rows, terms, samples = [], [], {}
    for q in reg_list():
        d = P[~P.is_annual] if q['subset'] == 'no_annual' else P[P.is_q1] if q['subset'] == 'q1_only' else P
        core, trows, s = V.reg(d, q['y'], q['x'], q['ctrl'], q['fe'], 'stock_code')
        r = {k: q[k] for k in ('group', 'case', 'case_name', 'measure', 'threshold', 'spec', 'y', 'x', 'subset')}
        r.update(controls_list='+'.join(q['ctrl']), fe_list='+'.join(q['fe']))
        for k in ('coef', 'se', 't', 'p', 'n', 'n_firms', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd', 'k'):
            r[k] = core.get(k, np.nan)
        r['stars'] = stars(r['p']) if np.isfinite(r['p']) else ''
        r['estimable'] = int(bool(core))
        if not core:  # 样本不足时也报去缺失后的观测数
            r['n_nonmissing'] = int(d[list(dict.fromkeys([q['y'], q['x']] + q['ctrl'] + q['fe']))].dropna().shape[0])
        rows.append(r)
        terms += [dict(group=q['group'], case=q['case'], measure=q['measure'], threshold=q['threshold'], spec=q['spec'], y=q['y'], x=q['x'],
                       term=t['X'], is_core=int(t['X'] == q['x']), coef=t['coef'], se=t['se'], t=t['t'], p=t['p'], stars=stars(t['p']),
                       n=t['n'], n_clusters=t['n_clusters'], r2=t['r2']) for t in trows]
        if q['case'] in ('main', 'cd_main'):
            samples[(q['threshold'], q['y'], q['spec'])] = set(d.loc[s.index, 'event_id']) if s is not None else set()
    return pd.DataFrame(rows), pd.DataFrame(terms), samples


# ---------------------------------------------------------------- 样本步骤、描述
def sample_steps(P, samples):
    rows = []

    def add(step, m):
        rec = {'step': step}
        rec.update({t: int((m & (P.etype == t)).sum()) for t in E.ETYPES})
        rec['合计'] = int(m.sum())
        rec['公司数'] = int(P.stock_code[m].nunique())
        rows.append(rec)
    T = pd.Series(True, index=P.index)
    add('全部事件', T)
    add('[d−30, d−10] 内有入选研报', P.n_sel > 0)
    for n in (2, 3, 5):
        add(f'有盈利类因素的入选研报 ≥ {n} 篇（KE ≥ {n}）', P.KE >= n)
    for n in (2, 3, 5):
        add(f'图非空的入选研报 ≥ {n} 篇', P.n_sel_nonempty >= n)
    add('AFD 有定义（全部事件）', P.AFD.notna())
    add('AFD_PRE 有定义（全部事件）', P.AFD_PRE.notna())
    add('SIGN_UE = +1', P.SIGN_UE == 1)
    add('SIGN_UE = −1', P.SIGN_UE == -1)
    add('SIGN_UE 缺失', P.SIGN_UE.isna())
    add('SIGN_REV 有定义', P.SIGN_REV.notna())
    add('CAR_RAW 有定义', P.CAR_RAW.notna())
    add('CAR_FF3 有定义', P.CAR_FF3.notna())
    for th, n in THS.items():
        k = P.KE >= n
        add(f'{th}：KE ≥ {n} 且 SIGN_UE = +1', k & (P.SIGN_UE == 1))
        add(f'{th}：KE ≥ {n} 且 SIGN_UE = −1', k & (P.SIGN_UE == -1))
        add(f'{th}：KE ≥ {n} 且 SIGN_UE 缺失', k & P.SIGN_UE.isna())
        for v in ['AFD_W', 'SCAR_RAW', 'SCAR_CAPM', 'SCAR_FF3', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E', 'SIGN_REV']:
            add(f'{th}：KE ≥ {n} 且 {v} 有定义', k & P[v].notna())
    for (th, y, no), key in samples.items():
        add(f'回归样本 {th} {y} 设定{"①②③④"[no - 1]}', P.event_id.isin(key))
    return pd.DataFrame(rows)


DESC_VARS = ['ED_EMB_K2', 'ED_EMB_K3', 'ED_SOFT_K2', 'ED_C100_K2', 'CD_B3', 'CD_B5', 'KE', 'UNITS_E', 'AGE_E', 'LN_MKCAP', 'LN_NB_E', 'LN_UNITS_E',
             'n_sel_nonempty', 'units_mean', 'AGE_MEAN', 'AFD', 'AFD_W', 'N_AFD', 'AFD_PRE_W', 'UE', 'SIGN_UE', 'REV', 'SIGN_REV', 'N_REV',
             'CAR_RAW', 'CAR_MKT', 'CAR_CAPM', 'CAR_FF3', 'SCAR_RAW', 'SCAR_MKT', 'SCAR_CAPM', 'SCAR_FF3', 'ACAR_FF3', 'VOL_E', 'IVOL_E',
             'LN_VOL_E', 'LN_IVOL_E', 'AB_E']


def describe(P):
    rows = []
    for skey, S in (('K2', P[P.KE >= 2]), ('K3', P[P.KE >= 3]), ('all', P)):
        for var in DESC_VARS:
            v = S[var] if var != 'KE' else S.KE[S.KE >= 1]
            if var == 'N_AFD':
                v = S[var][S.AFD.notna()]
            rows.append(dict(sample=skey, variable=var, **E.dist(v)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 说明
FILES = {
    'panel.parquet': '每个 公司 × 财报披露事件 一行（1168 个事件），列见下。',
    'reg.csv': '每个回归一行：group（main 主回归 / supp 备查 / robust 稳健性 / cd 整图口径并排参考）、case、case_name、measure、'
               'threshold（K2 = KE ≥ 2，K3 = KE ≥ 3；CD 为 B3、B5）、spec（2、3、4）、y、x、subset（all / no_annual / q1_only）、controls_list、'
               'fe_list、coef（解释变量在回归样本内标准化后的系数）、se（公司聚类 CR1）、t、p（t(G − 1)）、stars（* 0.10、** 0.05、*** 0.01）、n、'
               'n_firms、n_clusters、n_singletons（剔除的单例数）、r2、adj_r2、r2_within、y_mean、y_sd、k、estimable（0 = 样本不足无法估计）、'
               'n_nonmissing（不可估计时去缺失后的观测数）。',
    'reg_terms.csv': '每个回归的全部系数（解释变量和每个控制变量，控制变量为原始单位；常数项和固定效应不列）。',
    'sample_steps.csv': '样本步骤：每行一步，列为五种事件类型、合计和公司数。',
    'desc_vars.csv': '描述统计：sample（K2 = KE ≥ 2 的事件、K3 = KE ≥ 3 的事件、all = 全部事件）、variable、n、mean、sd、min、p01、p25、p50、'
                     'p75、p99、max。KE 只在 KE ≥ 1 的事件上统计，N_AFD 只在 AFD 有定义的事件上统计。',
    'selfcheck.csv': '独立自检（selfcheck.py）：item、expected、actual、ok、note。',
    'manifest.json': '参数、上游、缩尾分位、诊断计数、运行时间、自检汇总。',
}
COLS = {
    'event_id、code、stock_code、etype、d、d_last、report_dates、n_disc、gap_days、d_prev、prev_lo': '同 category_divergence_cos_event 的事件表',
    'sel_lo、c': '解释变量窗口 [d − 30, d − 10]（c = d − 10 也是控制变量的截止日）',
    'w_lo、w_hi': 'AFD 预测窗口 [d − 9, d − 2]（w14_*、wl_* 与之相同，仅供复用函数，不使用）', 'pre_lo_excl': 'c − 105（AFD_PRE 下限，不含）',
    'post_lo、post_hi': '修正方向的披露后窗口 [d − 1, d + 30]',
    'n_sel': '窗口内每家券商最新一份的入选研报数（含图为空的）', 'n_sel_nonempty': '其中图非空的篇数', 'units_mean': '图非空入选研报的平均因素个数 m',
    'AGE_MEAN': '入选研报（含图为空）距 c 的平均天数', 'sel_first_date、sel_last_date': '入选研报最早、最晚发布日',
    'CD_B3、CD_B5': '整图口径余弦分歧度（图非空入选研报 ≥ 3 / ≥ 5 篇）', 'LN_NB、LN_UNITS': 'ln(n_sel_nonempty)、ln(units_mean)（CD 的控制变量）',
    'KE': '入选研报中有盈利类因素的篇数', 'UNITS_E': '这些研报盈利类因素个数的均值', 'AGE_E': '这些研报距 c 的平均天数',
    'sel_e_last_date': '这些研报最晚的发布日', 'ED_EMB、ED_SOFT、ED_C100': 'KE ≥ 2 时的分歧度', 'ED_*_K2、ED_*_K3': '只在 KE ≥ 2 / ≥ 3 时有值',
    'LN_MKCAP、mkcap、mkcap_date': 'c 当日或之前最近 traded 日的总市值及其对数、取值日', 'LN_NB_E、LN_UNITS_E': 'ln KE、ln UNITS_E',
    'sw': '申万一级行业',
    'N_AFD、MEAN_AFD、SDF_AFD、AFD、CUT_AFD': 'W = [d − 9, d − 2] 内 FY2024 EPS 预测（每家券商最新一条）的券商数、均值、标准差、AFD、剔除标记',
    'N_AFD_PRE、…、AFD_PRE': '同上，(c − 105, c]', 'AFD_W、AFD_PRE_W': '在有定义的全部事件上 1%/99% 缩尾',
    'UE、SIGN_UE、n_ue_parts、n_ue_missing': '单季归母净利润同比变化（合并事件两季相加）、符号、季度数、缺失季度数',
    'REV、SIGN_REV、N_REV': '券商层面 FY2024 EPS 预测修正（[d − 1, d + 30] 最新 − (c − 105, d − 2] 最新）的均值、符号、券商数',
    'mkt_status、day0、gap、BETA_CAPM、B_MKT、B_SMB、B_HML、CAR_CAPM、CAR_FF3、VOL_E、IVOL_E、AB_E 等': '同 category_divergence_cos_event',
    'CAR_RAW、CAR_RAW_02': '100 × [−1, +1]（[0, +2]）日收益之和', 'CAR_MKT、CAR_MKT_02': '100 × Σ(日收益 − 因子表 RM)',
    'SCAR_x、SCAR_x_02': 'SIGN_UE × CAR_x', 'SCAR_REV_x': 'SIGN_REV × CAR_x', 'ACAR_x': '|CAR_x|',
    'LN_VOL_E、LN_IVOL_E': 'ln VOL_E、ln IVOL_E', 'is_annual、is_q1': '年报类事件、一季报事件标记',
    'in_<门槛>_<y>_spec<k>': '是否进入主回归（或 CD 并排回归）的该回归样本',
}


def write_readme(out):
    lines = [f'{STUDY} 输出说明（运行时自动生成）', '', '口径全文见 src/studies/category_earnsem_event_w20/__init__.py 开头。', '', '文件：']
    lines += [f'  {k}：{v}' for k, v in FILES.items()]
    lines += ['', 'panel.parquet 的列：'] + [f'  {k}：{v}' for k, v in COLS.items()]
    lines += ['', '回归设定：' + '；'.join(f'{"①②③④"[k - 1]} {v}' for k, v in SPEC_NOTE.items()) + f'。ED 控制变量 = {"、".join(CTRL_E)}；'
              f'CD 控制变量 = {"、".join(CTRL_CD)}。主回归被解释变量：{"、".join(YS)}。']
    (out / '说明.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.studies.category_earnsem_event_w20 import selfcheck
    from src.studies.forecast_accuracy.sample import load_industry
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    xr, rep_file = E.load_reports(sample, version)
    ev, ds, codes = events(xr)
    fac, texts, V0, emb_info = factor_vectors(sample, version)
    ix = {t: i for i, t in enumerate(texts)}
    sets = ES.report_sets(fac, ix, EARN)
    rids, vec, Cc, labels = ES.report_vectors(sets, V0, (KC,))
    pos = {r: i for i, r in enumerate(rids)}
    print(f'事件 {len(ev)} 个；有盈利类因素的研报 {len(sets)} 篇（{time.perf_counter() - t0:.1f} 秒）')
    dv, sel = event_divergence(xr, ev, sets, pos, vec, Cc)
    afd, files, ainfo = E.event_afd(ev, codes)
    afd = afd[['event_id'] + [c for c in afd.columns if c.endswith('AFD') or c.endswith('AFD_PRE')]]
    rev, rev_months = event_revision(ev, codes)
    ue = event_ue(ev)
    mk = V.Market()
    F = E.load_factors()
    mkt = E.event_market(ev, mk, F)
    extra = event_car_extra(ev, mkt, mk, F)
    mkc = E.mkcap_at(ev, mk)
    sw = load_industry().set_index('code').sw
    P, cut = build_panel(ev, dv, afd, rev, ue, mkt, extra, mkc, sw)
    print(f'面板 {len(P)} 行；KE ≥ 2 的 {int((P.KE >= 2).sum())} 个、≥ 3 的 {int((P.KE >= 3).sum())} 个（{time.perf_counter() - t0:.1f} 秒）')
    reg, terms, samp = regress(P)
    P = pd.concat([P, pd.DataFrame({f'in_{th}_{y}_spec{no}': P.event_id.isin(key) for (th, y, no), key in samp.items()})], axis=1)
    res = dict(reg=reg, reg_terms=terms, sample_steps=sample_steps(P, samp), desc_vars=describe(P))
    P.to_parquet(out / 'panel.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    # 诊断：一季报事件与年报披露的时间关系、上一个事件的披露是否落在解释变量窗口内
    ann = ds[ds.rtype == '年报'].set_index('code').d
    q1 = P[P.is_q1]
    lag = pd.Series([(pd.Timestamp(d) - pd.Timestamp(ann[c])).days for c, d in zip(q1.code, q1.d)], index=q1.index)
    k2 = q1.KE >= 2
    prev_in = P.d_prev.notna() & (P.d_prev.fillna('') >= P.sel_lo) & (P.d_prev.fillna('') <= P.c)
    diag = dict(q1_days_after_annual=dict(min=int(lag.min()), p25=float(lag.quantile(.25)), median=float(lag.median()), p75=float(lag.quantile(.75)),
                                          max=int(lag.max()), n_annual_in_sel_window=int(((lag >= 10) & (lag <= 30)).sum()), n=len(lag),
                                          n_K2_annual_in_sel_window=int(((lag >= 10) & (lag <= 30) & k2).sum()), n_K2=int(k2.sum())),
                prev_event_disclosure_in_sel_window=dict(all=int(prev_in.sum()), K2=int((prev_in & (P.KE >= 2)).sum()),
                                                         K3=int((prev_in & (P.KE >= 3)).sum())),
                kmeans_c100_matches_upstream_clusters=None)
    from src.config import study_dir
    fc = study_dir(UP_EMB, sample, version) / 'factor_clusters.parquet'
    if fc.exists():
        up = pd.read_parquet(fc).set_index('text').cluster_100
        mine = pd.Series(labels[KC], index=texts).reindex(up.index)
        diag['kmeans_c100_matches_upstream_clusters'] = bool((mine.to_numpy() == up.to_numpy()).all())
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1),
               upstream=dict(reports=rep_file.as_posix(), factor_vectors=emb_info, disclosures=FIN, forecasts='src.config.EST_DIR',
                             factors='category_divergence_cos_outcomes.factors（重新计算）', industry='forecast_accuracy.sample.load_industry'),
               n_reports=len(xr), n_reports_with_earn=len(sets), n_events=len(P), events_by_type={t: int((P.etype == t).sum()) for t in E.ETYPES},
               winsor_cutoffs=cut, est_files_afd=[f['month'] for f in files], est_months_revision=rev_months, afd_info=ainfo, diagnostics=diag,
               mkt_status=P.mkt_status.value_counts().to_dict(), n_regressions=len(reg),
               params=dict(sel_window=[SEL_LO, CUT], cut=CUT, afd_window=[W_LO, W_HI], pre_days=PRE_DAYS, post_window=[POST_LO, POST_HI],
                           fy=FY, winsor=[WIN_P, 1 - WIN_P], thresholds=THS, cd_thresholds=CD_THS, controls_ed=CTRL_E, controls_cd=CTRL_CD,
                           specs={k: dict(fe=v[0], note=SPEC_NOTE[k]) for k, v in SPECS.items()}, kmeans=KC, car_windows=E.CAR_WIN,
                           regression_function='category_divergence_volume.compute.reg（src.ols.fit）', cluster='stock_code'),
               files=FILES)
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    write_readme(out)
    selfcheck.main(out)
    print(f'输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return res
