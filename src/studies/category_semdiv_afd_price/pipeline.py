"""category_semdiv_afd_price 的计算（口径见本目录 __init__.py）。

DIV_c_K3、控制变量、sw、AFD 及其 N / MEAN / SDF 全部读 category_semdiv_monthly 的 panel.parquet（只读）；不复权收盘价 = 日行情
daily_stock_data.parquet 的后复权收盘价 close ÷ 复权因子 adj_factor（“未停牌交易日”与 month_end_mkcap 的 traded 相同：未停牌、收盘价 > 0、
总市值 > 0）；总股本 = 总市值 mkcap ÷ 不复权收盘价。回归用 category_divergence_volume.compute.reg、缩尾用 src.ols.winsor（与上游相同），
都只调用、不修改。每一类的回归在“通用列名”的面板上做（DIV_K3、LN_K、LN_NF、AGE 换成该类的列），输出时换回带类别后缀的名字。"""
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import DAILY
from src.ols import stars, winsor
from src.studies.category_divergence_volume import compute as V

STUDY = 'category_semdiv_afd_price'
UP = 'category_semdiv_monthly'
CSV_KW = dict(index=False, encoding='utf-8-sig', lineterminator='\n')
CLS = ['REV', 'COST', 'EXP', 'EARN', 'VAL']
CLS_CAT = {'REV': '收入', 'COST': '成本与毛利', 'EXP': '费用', 'EARN': '盈利与业绩', 'VAL': '公司估值'}
HS = ['H1', 'H2']
SPECS = {2: ['month'], 3: ['month', 'sw'], 4: ['stock_code', 'month']}
SPEC_NOTE = {2: '月份 FE + 控制变量', 3: '② + 申万一级行业 FE', 4: '公司 + 月份 FE + 控制变量'}
CTRL = ['LN_MKCAP', 'LN_K', 'LN_NF', 'AGE']  # 通用名
GEN = ['DIV_K3', 'LN_K', 'LN_NF', 'AGE']
WP = 0.01
CUT = 0.10  # AFD 的 |m| 门槛（与上游相同）
BIG_M = 0.50  # 补充检验：|m| ≥ 0.50 元
SHR_TOL = 0.05  # 股本变动门槛
SHR_WIN = 105  # 月 t+1 月末往前的天数（= AFD 的预测窗口）
NOT_EST = '不可估计：src.ols.fit 返回空（去缺失、剔除单例后观测数 < 解释变量数 + 5，或 n ≤ 设计矩阵的秩，或聚类数 < 2，或 DIV 在样本内无变化）'

# 被解释变量：outcome -> (列名模板, 说明)；{h} 换成 H1 / H2
YS = {'AFD': ('AFD_{h}_NEXT_W', '100·s/|m|（原有，缩尾）'),
      'SDP': ('SDP_{h}_NEXT_W', '100·s/P_t（样本同 AFD，缩尾）'),
      'SDP_T1': ('SDPT1_{h}_NEXT_W', '100·s/P_{t+1}（样本同 AFD，缩尾）'),
      'SDP_ALL': ('SDPALL_{h}_NEXT_W', '100·s/P_t（不要求 |m| ≥ 0.10，缩尾）'),
      'LN_AFD': ('LOG_AFD_{h}_NEXT', 'ln(s/|m|)（s > 0，不缩尾）'),
      'LN_S': ('LOG_S_{h}_NEXT', 'ln s（s > 0，不缩尾）'),
      'LN_ABSM': ('LOG_ABSM_{h}_NEXT', 'ln|m|（s > 0，不缩尾）'),
      'LN_SDP': ('LOG_SDP_{h}_NEXT', 'ln(s/P_t)（s > 0，不缩尾）'),
      'LN_MP': ('LOG_MP_{h}_NEXT', 'ln(|m|/P_t)（s > 0，不缩尾）')}
CASE_NAME = {'main': '主设定', 'add_lnabsm': 'AFD 基准加控制 ln|m|', 'absm050': 'AFD 基准只保留 |m| ≥ 0.50 元',
             'drop_share': 'SDP 剔除股本变动超过 5% 的公司月'}


def cname(g, c):
    """通用列名 -> 类别 c 的列名：DIV_K3 -> DIV_EARN_K3，LN_K -> LN_K_EARN。"""
    return f'DIV_{c}_{g[4:]}' if g.startswith('DIV_K') else f'{g}_{c}'


def month_end_str(m):
    return pd.Period(m, 'M').end_time.strftime('%Y%m%d')


# ---------------------------------------------------------------- 价格与股本
def load_daily(codes, start, end):
    """326 家公司的日行情：不复权收盘价 PX = close ÷ adj_factor、总股本 SH = mkcap ÷ PX；traded 与 month_end_mkcap 相同。"""
    d = pq.read_table(DAILY, columns=['date', 'code', 'close', 'is_suspended', 'mkcap', 'adj_factor'],
                      filters=[('date', '>=', start), ('date', '<=', end), ('code', 'in', list(codes))]).to_pandas()
    d = d.sort_values(['code', 'date']).reset_index(drop=True)
    d['traded'] = (~d.is_suspended) & (d.close > 0) & d.mkcap.notna() & (d.mkcap > 0)
    d['PX'] = d.close / d.adj_factor
    d['SH'] = d.mkcap / d.PX
    return d[d.traded].reset_index(drop=True)


def price_tables(P, d):
    """326 × 12 每格：P_t（月 t 月末当日或之前最后一个未停牌交易日的不复权收盘价）及其日期、当日总市值和总股本；P_{t+1} 同口径；
    股本变动标记：SHR_A = [P_t 日, P_{t+1} 日] 内总股本 max/min − 1 > 5%，SHR_B = (月 t+1 月末 − 105 天, 月 t+1 月末] 内同样，SHR_FLAG = 两者之一。"""
    by = {c: (g.date.to_numpy(), g.PX.to_numpy(), g.SH.to_numpy(), g.mkcap.to_numpy()) for c, g in d.groupby('code', sort=False)}
    emp = (np.array([], dtype=object),) + (np.array([]),) * 3
    rows = []
    for code, m, m1 in zip(P.code, P.month, P.month_t1):
        dt, px, sh, mk = by.get(code, emp)
        rec = {}
        for tag, mm in (('T', m), ('T1', m1)):
            i = np.searchsorted(dt, month_end_str(mm), 'right') - 1
            rec[f'P_{tag}'] = px[i] if i >= 0 else np.nan
            rec[f'P_{tag}_DATE'] = dt[i] if i >= 0 else None
            rec[f'SH_{tag}'] = sh[i] if i >= 0 else np.nan
            rec[f'MK_{tag}'] = mk[i] if i >= 0 else np.nan
        e1 = pd.Timestamp(month_end_str(m1))
        if rec['P_T_DATE'] is not None and rec['P_T1_DATE'] is not None:
            w = (dt >= rec['P_T_DATE']) & (dt <= rec['P_T1_DATE'])
            rec['SHR_RATIO_A'] = sh[w].max() / sh[w].min() if w.any() else np.nan
        else:
            rec['SHR_RATIO_A'] = np.nan
        w = (dt > (e1 - pd.Timedelta(days=SHR_WIN)).strftime('%Y%m%d')) & (dt <= e1.strftime('%Y%m%d'))
        rec['SHR_RATIO_B'] = sh[w].max() / sh[w].min() if w.any() else np.nan
        rows.append(rec)
    out = pd.DataFrame(rows, index=P.index)
    out['SHR_A'] = out.SHR_RATIO_A - 1 > SHR_TOL
    out['SHR_B'] = out.SHR_RATIO_B - 1 > SHR_TOL
    out['SHR_FLAG'] = out.SHR_A | out.SHR_B
    return out


# ---------------------------------------------------------------- 新的被解释变量
def outcomes(P):
    """每个期限 h：SDP / SDPT1 / SDPALL 原值（_NEXT）和缩尾（_NEXT_W）、对数分解五个变量、加控制用的 ln|m|（AFD 样本，含 s = 0）。
    返回 (加了新列的面板, 缩尾分位 dict, s = 0 个数 dict)。"""
    P = P.copy()
    q, nzero = {}, {}
    for h in HS:
        s, m, n, a = P[f'SDF_{h}_NEXT'], P[f'MEAN_{h}_NEXT'], P[f'N_{h}_NEXT'], P[f'AFD_{h}_NEXT']
        base = a.notna()  # N ≥ 2 且 |m| ≥ 0.10
        allb = (n >= 2) & s.notna()  # 只要求 N ≥ 2
        P[f'SDP_{h}_NEXT'] = (100 * s / P.P_T).where(base & (P.P_T > 0))
        P[f'SDPT1_{h}_NEXT'] = (100 * s / P.P_T1).where(base & (P.P_T1 > 0))
        P[f'SDPALL_{h}_NEXT'] = (100 * s / P.P_T).where(allb & (P.P_T > 0))
        for v in ('SDP', 'SDPT1', 'SDPALL'):
            raw = P[f'{v}_{h}_NEXT']
            lo, hi = raw.dropna().quantile([WP, 1 - WP])
            P[f'{v}_{h}_NEXT_W'] = winsor(raw, WP)
            q[f'{v}_{h}'] = dict(n_defined=int(raw.notna().sum()), p01=float(lo), p99=float(hi), n_clipped_low=int((raw < lo).sum()),
                                 n_clipped_high=int((raw > hi).sum()))
        pos = base & (s > 0)
        nzero[h] = dict(afd_sample=int(base.sum()), s_zero=int((base & (s == 0)).sum()), all_sample=int(allb.sum()),
                        s_zero_all=int((allb & (s == 0)).sum()), log_sample=int(pos.sum()), log_sample_with_price=int((pos & (P.P_T > 0)).sum()))
        with np.errstate(divide='ignore', invalid='ignore'):
            P[f'LOG_AFD_{h}_NEXT'] = np.log(s / m.abs()).where(pos)
            P[f'LOG_S_{h}_NEXT'] = np.log(s).where(pos)
            P[f'LOG_ABSM_{h}_NEXT'] = np.log(m.abs()).where(pos)
            P[f'LOG_SDP_{h}_NEXT'] = np.log(s / P.P_T).where(pos & (P.P_T > 0))
            P[f'LOG_MP_{h}_NEXT'] = np.log(m.abs() / P.P_T).where(pos & (P.P_T > 0))
            P[f'LOG_ABSM_ALL_{h}_NEXT'] = np.log(m.abs()).where(base)
        P[f'BIGM_{h}'] = m.abs() >= BIG_M
    return P, q, nzero


# ---------------------------------------------------------------- 回归
def reg_list():
    out = []
    for h in HS:
        for no, fe in SPECS.items():
            def add(outcome, case, sub=None, add_term=''):
                out.append(dict(horizon=h, outcome=outcome, case=case, spec=no, y=YS[outcome][0].format(h=h), x='DIV_K3',
                                ctrl=CTRL + ([add_term] if add_term else []), fe=fe, sub=sub, add_term=add_term))
            for o in YS:
                add(o, 'main')
            add('AFD', 'add_lnabsm', add_term=f'LOG_ABSM_ALL_{h}_NEXT')
            add('AFD', 'absm050', sub=f'BIGM_{h}')
            add('SDP', 'drop_share', sub='NO_SHR')
    return out


def subset(G, sub):
    if sub is None:
        return G
    if sub == 'NO_SHR':
        return G[G.SHR_FLAG != True]  # noqa: E712  标记为 True 的剔除（缺失不剔除）
    return G[G[sub] == True]  # noqa: E712


REG_COLS = ['cls', 'horizon', 'outcome', 'case', 'case_name', 'spec', 'y', 'y_name', 'x', 'coef', 'se', 't', 'p', 'stars', 'n', 'n_firms',
            'n_months', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd', 'controls_list', 'fe_list', 'add_term',
            'add_coef', 'add_t', 'add_p', 'estimable', 'n_complete', 'note']


def regress(G, c):
    ren = {g: cname(g, c) for g in GEN}
    rows, terms = [], []
    for q in reg_list():
        d = subset(G, q['sub'])
        n_complete = int(d[list(dict.fromkeys([q['y'], q['x']] + q['ctrl'] + q['fe'] + ['stock_code']))].notna().all(axis=1).sum())
        note = ''
        try:
            core, trows, s = V.reg(d, q['y'], q['x'], q['ctrl'], q['fe'], 'stock_code')
        except Exception as e:  # 不退出：记一行不可估计
            core, trows, s, note = {}, [], None, f'不可估计：回归报错 {type(e).__name__}: {e}'
        est = bool(core) and np.isfinite(core.get('coef', np.nan)) and np.isfinite(core.get('t', np.nan))
        if not est and not note:
            note = NOT_EST
        r = dict(cls=c, **{k: q[k] for k in ('horizon', 'outcome', 'case', 'spec', 'y', 'add_term')})
        r.update(x=ren[q['x']], case_name=CASE_NAME[q['case']], y_name=YS[q['outcome']][1],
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
            terms += [dict(cls=c, horizon=q['horizon'], outcome=q['outcome'], case=q['case'], spec=q['spec'], y=q['y'], x=ren[q['x']],
                           term=ren.get(t['X'], t['X']), is_core=int(t['X'] == q['x']), coef=t['coef'], se=t['se'], t=t['t'], p=t['p'],
                           stars=stars(t['p']), n=t['n']) for t in trows]
    return pd.DataFrame(rows)[REG_COLS], pd.DataFrame(terms)


# ---------------------------------------------------------------- 描述
def dist_row(v):
    v = pd.Series(v, dtype=float).dropna()
    if not len(v):
        return dict(n=0)
    qs = v.quantile([0.01, 0.25, 0.5, 0.75, 0.99]).to_numpy()
    return dict(n=len(v), mean=v.mean(), sd=v.std(ddof=1), min=v.min(), p01=qs[0], p25=qs[1], p50=qs[2], p75=qs[3], p99=qs[4], max=v.max())


def desc_vars_of(h):
    return [f'AFD_{h}_NEXT', f'AFD_{h}_NEXT_W', f'SDP_{h}_NEXT', f'SDP_{h}_NEXT_W', f'SDPT1_{h}_NEXT', f'SDPT1_{h}_NEXT_W', f'SDPALL_{h}_NEXT',
            f'SDPALL_{h}_NEXT_W', f'LOG_AFD_{h}_NEXT', f'LOG_S_{h}_NEXT', f'LOG_ABSM_{h}_NEXT', f'LOG_SDP_{h}_NEXT', f'LOG_MP_{h}_NEXT',
            f'SDF_{h}_NEXT', f'MEAN_{h}_NEXT']


def pair_corr(a, b):
    m = a.notna() & b.notna()
    n = int(m.sum())
    if n < 3:
        return np.nan, np.nan, n
    return float(a[m].corr(b[m])), float(a[m].corr(b[m], method='spearman')), n


def describe(P):
    """长表：section = dist（各类主样本 DIV_c_K3 有定义 / 全部 3912 个公司月里的分布）、corr（新变量与 AFD_h_NEXT_W、与 DIV_c_K3 的相关）。"""
    rows = []
    for h in HS:
        for v in desc_vars_of(h) + ['P_T', 'P_T1']:
            rows.append(dict(section='dist', cls='ALL', horizon=h, sample='全部 326 × 12 公司月', variable=v, **dist_row(P[v])))
    for c in CLS:
        x = cname('DIV_K3', c)
        k3 = P[P[x].notna()]
        for h in HS:
            for v in desc_vars_of(h) + ['P_T', 'P_T1']:
                rows.append(dict(section='dist', cls=c, horizon=h, sample=f'{x} 有定义（主样本）', variable=v, **dist_row(k3[v])))
            for v in desc_vars_of(h):
                for ref in (f'AFD_{h}_NEXT_W', x):
                    if v == ref:
                        continue
                    pe, sp, n = pair_corr(k3[v], k3[ref])
                    rows += [dict(section='corr', cls=c, horizon=h, sample=f'{x} 有定义（主样本）', variable=v, var2=ref, method=mth, corr=val,
                                  n_pairs=n) for mth, val in (('pearson', pe), ('spearman', sp))]
    for h in HS:
        for v in desc_vars_of(h):
            ref = f'AFD_{h}_NEXT_W'
            if v == ref:
                continue
            pe, sp, n = pair_corr(P[v], P[ref])
            rows += [dict(section='corr', cls='ALL', horizon=h, sample='全部 326 × 12 公司月', variable=v, var2=ref, method=mth, corr=val, n_pairs=n)
                     for mth, val in (('pearson', pe), ('spearman', sp))]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 说明
def write_notes(out, man):
    q, nz, sh = man['winsor'], man['s_zero'], man['share_change']
    lines = [
        'category_semdiv_afd_price：预测离散度换分母（股价）与对数分解，检验五类语义分歧度 DIV_c 与下月预测离散度的关系是否来自 AFD 的分母 |m|',
        '',
        '一、输入：category_semdiv_monthly 的 panel.parquet（只读；DIV_c_K3、LN_MKCAP、LN_K_c、LN_NF_c、AGE_c、sw、AFD_h_NEXT(_W)、N / MEAN / SDF_h_NEXT）。',
        '  s = SDF_h_NEXT（各券商对目标年度 EPS 最新预测的样本标准差），m = MEAN_h_NEXT（均值），N = N_h_NEXT（券商数）；期限 h = H1、H2。',
        '  P_t：月 t 月末当日或之前最后一个未停牌交易日的不复权收盘价 = daily_stock_data 的后复权 close ÷ adj_factor，取价日与 MKCAP_DATE 相同；',
        '  P_{t+1}：月 t+1 月末同口径。总股本 = mkcap ÷ 不复权收盘价。',
        '',
        '二、被解释变量（列名，{h} = H1 / H2）',
        '  AFD_{h}_NEXT_W：原有 100·s/|m|（N ≥ 2 且 |m| ≥ 0.10，缩尾），基准。',
        '  SDP_{h}_NEXT(_W)：100·s/P_t，样本同 AFD；SDPT1_{h}_NEXT(_W)：100·s/P_{t+1}；SDPALL_{h}_NEXT(_W)：100·s/P_t，只要求 N ≥ 2。',
        '    缩尾都在 326 × 12 全部有定义的公司月上按 1%/99%：' + '；'.join(f'{k} n = {v["n_defined"]}，[{v["p01"]:.4f}, {v["p99"]:.4f}]' for k, v in q.items()) + '。',
        '  LOG_AFD / LOG_S / LOG_ABSM / LOG_SDP / LOG_MP_{h}_NEXT：ln(s/|m|)、ln s、ln|m|、ln(s/P_t)、ln(|m|/P_t)，样本 = AFD 有定义且 s > 0，不缩尾。',
        '    s = 0 的公司月：' + '；'.join(f'{h} AFD 样本 {v["s_zero"]} / {v["afd_sample"]}，N ≥ 2 样本 {v["s_zero_all"]} / {v["all_sample"]}' for h, v in nz.items()) + '。',
        '  LOG_ABSM_ALL_{h}_NEXT：ln|m|，AFD 有定义的全部公司月（含 s = 0），作为补充检验的控制变量。',
        '  SHR_A：[P_t 日, P_{t+1} 日] 内总股本 max/min − 1 > 5%；SHR_B：(月 t+1 月末 − 105 天, 月 t+1 月末] 内同样；SHR_FLAG = 两者之一。',
        f'    326 × 12 中 SHR_A {sh["n_A"]}、SHR_B {sh["n_B"]}、SHR_FLAG {sh["n_flag"]} 个；EARN 主样本（SDP_H1 有定义）中 SHR_FLAG {sh["n_flag_earn_h1"]} 个。',
        '',
        '三、回归：category_divergence_volume.compute.reg（DIV_c_K3 在回归样本内标准化；控制 LN_MKCAP、LN_K_c、LN_NF_c、AGE_c；反复剔除单例；公司聚类 CR1）。',
        '  设定 2 月份 FE；3 月份 + 申万一级行业 FE；4 公司 + 月份 FE。五类 × H1 / H2 × 设定 2/3/4。',
        '  reg.csv：outcome = AFD、SDP、SDP_T1、SDP_ALL、LN_AFD、LN_S、LN_ABSM、LN_SDP、LN_MP（case = main）；补充 case = add_lnabsm（AFD 加控制',
        '  LOG_ABSM_ALL）、absm050（AFD，|m| ≥ 0.50）、drop_share（SDP，剔除 SHR_FLAG）。estimable = False 的行无法估计（note 写原因）。',
        '  reg_terms.csv：全部控制变量的系数、t。desc_vars.csv：section = dist（分布）、corr（与 AFD_h_NEXT_W、与 DIV_c_K3 的相关）。',
        '',
        '四、文件：panel.parquet（原 panel 全部列 + 新变量，3912 行）、reg.csv、reg_terms.csv、desc_vars.csv、selfcheck.csv、manifest.json。',
        '',
        f"运行时间 {man['runtime_seconds']} 秒；自检 {man['selfcheck']['n_ok']}/{man['selfcheck']['n']} 项通过。",
    ]
    (out / '说明.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.config import study_dir
    from src.studies.category_semdiv_afd_price import selfcheck as SC
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    fp = study_dir(UP, sample, version) / 'panel.parquet'
    if not fp.exists():
        raise SystemExit(f'缺少 {fp}。请先运行 python run.py study {UP}')
    P0 = pd.read_parquet(fp)
    if len(P0) != 3912 or P0.duplicated(['code', 'month']).any():
        raise SystemExit('上游面板不是 326 家公司 × 12 个月')
    codes = sorted(P0.code.unique())
    d = load_daily(codes, '20231001', '20250131')
    pt = price_tables(P0, d)
    P = pd.concat([P0, pt], axis=1)
    bad_date = int((P.MKCAP.notna() & (P.P_T_DATE != P.MKCAP_DATE)).sum())
    if bad_date:
        raise SystemExit(f'P_t 的取价日与 MKCAP_DATE 不同的公司月 {bad_date} 个')
    P, q, nzero = outcomes(P)
    print(f'价格与新变量完成（{time.perf_counter() - t0:.1f} 秒）；缩尾分位 {q}；s = 0：{nzero}')
    regs, terms = [], []
    for c in CLS:
        G = P.assign(**{g: P[cname(g, c)] for g in GEN})
        r, tm = regress(G, c)
        regs.append(r)
        terms.append(tm)
        print(f'{c}：回归 {len(r)} 个（不可估计 {int((~r.estimable).sum())} 个）（{time.perf_counter() - t0:.1f} 秒）')
    reg, terms = pd.concat(regs, ignore_index=True), pd.concat(terms, ignore_index=True)
    desc = describe(P)
    for f in out.iterdir():  # 覆盖本研究自己的输出目录
        if f.is_file():
            f.unlink()
    P.to_parquet(out / 'panel.parquet', index=False)
    reg.to_csv(out / 'reg.csv', **CSV_KW)
    terms.to_csv(out / 'reg_terms.csv', **CSV_KW)
    desc.to_csv(out / 'desc_vars.csv', **CSV_KW)
    t_main = round(time.perf_counter() - t0, 1)
    chk = SC.run_checks(out, sample, version)
    chk.to_csv(out / 'selfcheck.csv', **CSV_KW)
    earn_h1 = P.DIV_EARN_K3.notna() & P.SDP_H1_NEXT_W.notna()
    share = dict(n_A=int(P.SHR_A.sum()), n_B=int(P.SHR_B.sum()), n_flag=int(P.SHR_FLAG.sum()),
                 n_flag_earn_h1=int((earn_h1 & P.SHR_FLAG).sum()), n_earn_h1=int(earn_h1.sum()),
                 n_flag_earn_h2=int((P.DIV_EARN_K3.notna() & P.SDP_H2_NEXT_W.notna() & P.SHR_FLAG).sum()),
                 n_flag_by_class_h1={c: int((P[cname('DIV_K3', c)].notna() & P.SDP_H1_NEXT_W.notna() & P.SHR_FLAG).sum()) for c in CLS},
                 n_missing_ratio_B=int(P.SHR_RATIO_B.isna().sum()))
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1), runtime_before_selfcheck=t_main,
               upstream=dict(panel=fp.as_posix(), daily=DAILY.as_posix()),
               price=dict(source='daily_stock_data.parquet：不复权收盘价 = close（后复权）÷ adj_factor；取价日 = 月末当日或之前最后一个未停牌交易日',
                          n_P_T=int(P.P_T.notna().sum()), n_P_T1=int(P.P_T1.notna().sum()), daily_range=[d.date.min(), d.date.max()]),
               winsor=q, s_zero=nzero, share_change=share,
               n_defined={k: int(P[k].notna().sum()) for h in HS for k in desc_vars_of(h)},
               n_regressions=len(reg), n_not_estimable=int((~reg.estimable).sum()),
               params=dict(specs={k: dict(fe=v, note=SPEC_NOTE[k]) for k, v in SPECS.items()}, ys={k: v[0] for k, v in YS.items()},
                           controls=CTRL, winsor=WP, cut=CUT, big_m=BIG_M, share_tol=SHR_TOL, share_window_days=SHR_WIN),
               selfcheck=dict(n=len(chk), n_ok=int(chk.ok.sum()), failed=chk.loc[~chk.ok, 'item'].tolist()))
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    write_notes(out, man)
    print(f'自检 {int(chk.ok.sum())}/{len(chk)} 项通过；输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return reg
