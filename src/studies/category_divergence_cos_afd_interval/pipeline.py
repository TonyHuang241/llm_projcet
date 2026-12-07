"""category_divergence_cos_afd_interval 的主流程：按定期报告披露日切区间 → 每个公司 × 区间的余弦分歧度、预测离散度（各口径）、控制变量
→ 表甲（下一区间）、表乙（同一区间）的主回归和稳健性 → 样本步骤、描述统计、相关系数 → 写输出，最后运行独立自检（口径见本目录 __init__.py 开头）。

复用（只调用、不修改）：入选规则的排序键 category_divergence_monthly.compute.SEL_SORT、单个快照的计数类指标 one_snapshot（n_sel、n_sel_nonempty、
AGE_MEAN、units_mean）；余弦分歧度 category_divergence_cos_abvol.compute.cos_snapshot；预测表 category_divergence_monthly.afd 的 load_est、
valid_rows、to_long、summarize、finish；日行情 src.accuracy.controls.load_daily（同月度研究的月末总市值）；行业 forecast_accuracy.sample.load_industry；
回归 category_divergence_volume.compute.reg（cos_abvol 的 reg_row 经 abvol 的 spec_desc 把固定效应列名硬编码成 month、sw、stock_code、date0，
区间编号这一列用不了，所以直接调用它底层的 reg）；缩尾 src.ols.winsor。"""
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import DAILY
from src.ols import stars, winsor
from src.studies.category_divergence_cos_abvol import compute as K
from src.studies.category_divergence_monthly import afd as A
from src.studies.category_divergence_monthly import compute as C
from src.studies.category_divergence_volume import compute as V

STUDY = 'category_divergence_cos_afd_interval'
CSV_KW = dict(index=False, encoding='utf-8-sig', lineterminator='\n')
UP_REPORTS = 'category_divergence_monthly'  # reports.parquet
FIN = 'data/market_data/financial_data.parquet'
RPT = {'A': '20231231', 'Q1': '20240331', 'H': '20240630', 'Q3': '20240930'}  # 2023 年报、2024 一季报、中报、三季报
RPT_NAME = {'A': '2023年报', 'Q1': '2024一季报', 'H': '2024中报', 'Q3': '2024三季报'}
DEADLINE = {'A': '20240430', 'Q1': '20240430', 'H': '20240831', 'Q3': '20241031'}  # 法定披露截止日（核对用）
YEAR_START, YEAR_END = '20240101', '20241231'
EST_MONTHS = [f'2024-{m:02d}' for m in range(1, 13)]  # 区间都在 2024 年内
FY, FY_ROB = 2024, 2025  # 主口径目标年度、稳健性
MIN_N, MIN_N_HIGH = K.MIN_N, K.MIN_N_HIGH  # 3、5
MINB, MINB_ROB = A.MIN_AFD_BROKERS, 3  # AFD 至少几家券商
WIN_P = 0.01

PERIODS = ['P0', 'P1', 'P2', 'P3', 'P1a', 'P1b']
CHRONO = ['P0', 'P1', 'P1a', 'P1b', 'P2', 'P3']  # 按时间先后（写 periods 列用）
MAIN = ['P1', 'P2', 'P3']
FOUR = ['P1a', 'P1b', 'P2', 'P3']
NEXT = {'P0': 'P1', 'P1': 'P2', 'P2': 'P3', 'P1a': 'P1b', 'P1b': 'P2'}  # 下一区间（两种口径共用 P2→P3）
PERIOD_NOTE = {'P0': '[2024-01-01, 2023 年报披露日)', 'P1': '[2023 年报披露日, 2024 中报披露日)', 'P2': '[2024 中报披露日, 2024 三季报披露日)',
               'P3': '[2024 三季报披露日, 2024-12-31]', 'P1a': '[2023 年报披露日, 2024 一季报披露日)（一季报披露日晚于年报的公司才有）',
               'P1b': '[2024 一季报披露日, 2024 中报披露日)（一季报与年报同日披露的公司 = P1）'}

X, X3 = 'CD_B5', 'CD_B3'
BASE = ['LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN']
FE_P, FE_SW, FE_F = 'period', 'sw', 'stock_code'
SPECS = {1: ([FE_P], []), 2: ([FE_P], BASE), 3: ([FE_P, FE_SW], BASE), 4: ([FE_F, FE_P], BASE)}
SPEC_NOTE = {1: '区间 FE，无控制变量', 2: '① + 基础控制变量', 3: '② + 申万一级行业 FE', 4: '公司 + 区间 FE + 基础控制变量'}
FE_LABEL = {FE_P: '区间', FE_SW: '申万一级行业', FE_F: '公司'}
AFD_VARS = ['AFD24', 'AFD25', 'AFD24B3', 'AFDP24', 'SB24']  # 进回归前缩尾的离散度（列名加 _W）
SNAP_KEEP = ['n_sel', 'n_sel_nonempty', 'AGE_MEAN', 'AGE_MAX', 'units_mean']


# ---------------------------------------------------------------- 上游与区间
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
    return x, f


def load_disclosures(codes):
    """326 家公司 × 四个报告期的披露日（财务表的 date）。缺失或重复就报错。返回 (宽表 code × A/Q1/H/Q3, 合理性检查 dict)。"""
    f = pd.read_parquet(FIN, columns=['code', 'report_date', 'date'])
    f = f[f.code.isin(set(codes)) & f.report_date.isin(set(RPT.values()))]
    if f.duplicated(['code', 'report_date']).any():
        raise SystemExit('财务表同一公司同一报告期有多行')
    w = f.pivot(index='code', columns='report_date', values='date').rename(columns={v: k for k, v in RPT.items()})
    w = w.reindex(index=sorted(codes), columns=list(RPT))
    if w.isna().any().any():
        raise SystemExit(f'有公司缺少披露日：{w[w.isna().any(axis=1)]}')
    if not w.stack().str.fullmatch(r'\d{8}').all():
        raise SystemExit('披露日不是 YYYYMMDD')
    chk = {}
    for k in RPT:
        d = w[k]
        late = d[d > DEADLINE[k]]
        chk[k] = dict(report_date=RPT[k], name=RPT_NAME[k], first=d.min(), last=d.max(), deadline=DEADLINE[k],
                      n_after_deadline=int(len(late)), after_deadline={c: v for c, v in late.items()},
                      n_on_or_before_period_end=int((d <= RPT[k]).sum()),
                      weekday_counts={str(i): int(v) for i, v in pd.to_datetime(d).dt.weekday.value_counts().sort_index().items()})
    chk['n_q1_same_day_as_annual'] = int((w.Q1 == w.A).sum())
    chk['n_q1_before_annual'] = int((w.Q1 < w.A).sum())
    chk['order_ok'] = bool(((w.A > YEAR_START) & (w.A <= w.Q1) & (w.Q1 < w.H) & (w.H < w.Q3) & (w.Q3 <= YEAR_END)).all())
    return w.reset_index(), chk


def day(s, k=0):
    return (pd.to_datetime(s, format='%Y%m%d') + pd.Timedelta(days=k)).strftime('%Y%m%d')


def make_intervals(w, code2stock):
    """每家公司的区间：start、end 都是区间内的日期（含首尾，YYYYMMDD）。P1a 只在一季报披露日晚于年报披露日时有。"""
    rows = []
    for r in w.itertuples(index=False):
        b = {'P0': (YEAR_START, day(r.A, -1)), 'P1': (r.A, day(r.H, -1)), 'P2': (r.H, day(r.Q3, -1)), 'P3': (r.Q3, YEAR_END),
             'P1b': (max(r.A, r.Q1), day(r.H, -1))}
        if r.Q1 > r.A:
            b['P1a'] = (r.A, day(r.Q1, -1))
        for p in PERIODS:
            if p in b:
                s, e = b[p]
                rows.append(dict(stock_code=code2stock[r.code], code=r.code, period=p, start=s, end=e))
    iv = pd.DataFrame(rows)
    iv['days'] = (pd.to_datetime(iv.end, format='%Y%m%d') - pd.to_datetime(iv.start, format='%Y%m%d')).dt.days + 1
    if (iv.days < 1).any():
        raise SystemExit('有空区间')
    iv['LN_LEN'] = np.log(iv.days)
    iv['in_main_scheme'] = iv.period.isin(MAIN)
    iv['in_four_scheme'] = iv.period.isin(FOUR)
    iv['period_next'] = iv.period.map(NEXT)
    iv['p1b_equals_p1'] = (iv.period == 'P1b') & ~iv.stock_code.isin(set(iv.stock_code[iv.period == 'P1a']))
    return iv.sort_values(['stock_code', 'period'], key=lambda s: s.map(PERIODS.index) if s.name == 'period' else s,
                          kind='mergesort').reset_index(drop=True)


# ---------------------------------------------------------------- 入选研报与分歧度
def select_interval(xr, iv):
    """每个 公司 × 区间、每家券商（reports 表的 broker）在研报日期落在 [start, end] 内的样本研报中取最新的一份；同一券商同一天有多篇时
    依次按 CREAT_TM、SEQ（缺失排在最前）、report_id 取排在最后的一份（= 月度研究 select_latest 的规则，只把“月末前 105 天”换成区间）。
    图为空的最新一份照样入选（不回头找更早的非空研报）。age = 区间最后一天 − 研报日期（天）。"""
    base = xr.sort_values(C.SEL_SORT, kind='mergesort', na_position='first')
    parts = []
    for p in PERIODS:
        b = iv[iv.period == p].set_index('stock_code')
        lo, hi = base.stock_code.map(b.start), base.stock_code.map(b.end)
        ok = lo.notna() & (base.date >= lo) & (base.date <= hi)
        sel = base[ok].groupby(['stock_code', 'broker'], sort=False).tail(1)
        end = pd.to_datetime(sel.stock_code.map(b.end), format='%Y%m%d')
        parts.append(sel.assign(period=p, age=(end - pd.to_datetime(sel.date, format='%Y%m%d')).dt.days))
    sel = pd.concat(parts, ignore_index=True)
    if sel.duplicated(['stock_code', 'period', 'broker']).any():
        raise SystemExit('同一公司区间同一券商入选了不止一份研报')
    return sel


def interval_cd(sel):
    """每个有入选研报的公司区间：one_snapshot 的计数类指标 + cos_snapshot 的余弦分歧度（CD_B3 = 图非空入选研报 ≥ 3 份，CD_B5 ≥ 5 份）。"""
    rows = []
    for (sc, p), g in sel.groupby(['stock_code', 'period'], sort=True):
        snap = C.one_snapshot(sc, p, g, permute=False)
        cs = K.cos_snapshot(g)
        rows.append(dict(stock_code=sc, period=p, **{k: snap.get(k, np.nan) for k in SNAP_KEEP},
                         n_cd=cs['n_cd'], COS=cs['COS_S'], CD_B3=cs['CD_S'], CD_B5=cs['CD_S_B5']))
    out = pd.DataFrame(rows)
    if not (out.n_cd == out.n_sel_nonempty).all():
        raise SystemExit('cos_snapshot 的 n_cd 与 one_snapshot 的 n_sel_nonempty 不一致')
    return out.drop(columns=['n_cd'])


# ---------------------------------------------------------------- 预测离散度
def afd_summary(lg, iv, year):
    """每个公司区间：发布日 RPT_DT 在 [start, end] 内、目标年度 ty == year 的有效 EPS 预测，每家券商（ORG_CL）取最后一条（lg 已按
    LONG_KEYS 排序，= 最新），summarize 给出 N、MEAN、SDF。返回 (stock_code、period 一行的表, 入选预测行)。"""
    lg = lg[lg.ty == year]
    parts, lasts = [], []
    for p in PERIODS:
        b = iv[iv.period == p].set_index('code')
        lo = pd.to_datetime(lg.SEC_CD.map(b.start), format='%Y%m%d')
        hi = pd.to_datetime(lg.SEC_CD.map(b.end), format='%Y%m%d')
        sel = lg[lo.notna() & (lg.RPT_DT >= lo) & (lg.RPT_DT <= hi)]
        last = sel.groupby(['SEC_CD', 'ORG_CL'], sort=False).tail(1)
        lasts.append(last.assign(period=p))
        parts.append(A.summarize(last, 'SEC_CD').reset_index().rename(columns={'SEC_CD': 'code'}).assign(period=p))
    return pd.concat(parts, ignore_index=True), pd.concat(lasts, ignore_index=True)


def afd_all(codes, iv):
    est, files = A.load_est(EST_MONTHS)
    lg = A.to_long(A.valid_rows(est, codes), 'EPS')
    base = iv[['stock_code', 'code', 'period']].copy()
    out = base.copy()
    lasts = {}
    for year, tag in ((FY, '24'), (FY_ROB, '25')):
        s, lasts[tag] = afd_summary(lg, iv, year)
        t = base.merge(s, on=['code', 'period'], how='left', validate='1:1')
        f = A.finish(t, MINB, 'eps')
        for c in ('N', 'MEAN', 'SDF', 'AFD', 'CUT'):
            out[f'{c}{tag}'] = f[c].to_numpy()
        if tag == '24':
            f3 = A.finish(t, MINB_ROB, 'eps')
            out['AFD24B3'] = f3.AFD.to_numpy()
            out['CUT24B3'] = f3.CUT.to_numpy()
    info = dict(n_est_rows=len(est), n_valid_sample_rows=int(len(A.valid_rows(est, codes))), n_long_rows=len(lg),
                n_forecasts_used_fy2024=len(lasts['24']), n_forecasts_used_fy2025=len(lasts['25']))
    return out, files, info


def same_batch(sel):
    """同一批研报：入选研报（每家券商一份，不论图是否为空）自己对 2024 财年的 EPS 预测 F（reports.parquet 的 F 列，即 afd.own_value 取的
    本篇 2024 年预测；没有的券商不参与，不回头找更早的研报），至少 2 家，|均值| ≥ 0.10 元，= 100 × 样本标准差 ÷ |均值|。"""
    s = sel[sel.F.notna()]
    g = s.groupby(['stock_code', 'period']).F
    sm = pd.DataFrame({'N': g.size(), 'MEAN': g.mean(), 'SDF': g.std(ddof=1)})
    f = A.finish(sm, MINB, 'eps').reset_index()
    return f.rename(columns={'N': 'NSB24', 'MEAN': 'MEANSB24', 'SDF': 'SDFSB24', 'AFD': 'SB24', 'CUT': 'CUTSB24'})


# ---------------------------------------------------------------- 行情
def market_at(iv):
    """区间最后一天及之前最近一个 traded 日（load_daily：未停牌、收盘价 > 0、总市值 > 0）的总市值 mkcap 和未复权收盘价
    close / adj_factor（日行情的 close 是后复权价）。"""
    from src.accuracy.controls import load_daily
    codes = sorted(set(iv.code))
    d = load_daily('20231201', YEAR_END)
    d = d[d.traded & d.code.isin(codes)][['code', 'date', 'close', 'mkcap']]
    adj = pq.read_table(DAILY, columns=['date', 'code', 'adj_factor'],
                        filters=[('date', '>=', '20231201'), ('date', '<=', YEAR_END), ('code', 'in', codes)]).to_pandas()
    d = d.merge(adj, on=['code', 'date'], how='left', validate='1:1')
    if d.adj_factor.isna().any() or (d.adj_factor <= 0).any():
        raise SystemExit('日行情 adj_factor 缺失或非正')
    d['close_raw'] = d.close / d.adj_factor
    by = {c: (g.date.to_numpy(), g.mkcap.to_numpy(float), g.close_raw.to_numpy(float)) for c, g in d.groupby('code', sort=False)}
    mk, md, pr = [], [], []
    for c, e in zip(iv.code, iv.end):
        dt, m, p = by.get(c, (np.array([], dtype=object), np.array([]), np.array([])))
        i = np.searchsorted(dt, e, 'right') - 1
        mk.append(m[i] if i >= 0 else np.nan)
        pr.append(p[i] if i >= 0 else np.nan)
        md.append(dt[i] if i >= 0 else None)
    out = pd.DataFrame({'mkcap': mk, 'mkcap_date': md, 'PRICE': pr}, index=iv.index)
    return out, adjusted_evidence(d)


def adjusted_evidence(d):
    """close 是否复权的佐证：adj_factor 变动的日子（除权除息），mkcap ÷ close（后复权）与 mkcap ÷ (close / adj_factor)（未复权）推出的股本
    相对前一 traded 日变动超过 0.1% 的比例。未复权价推出的股本在除权除息日应基本不变。"""
    d = d.sort_values(['code', 'date'], kind='mergesort')
    same = d.code.eq(d.code.shift())
    chg = same & (d.adj_factor != d.adj_factor.shift())
    sh_adj = d.mkcap / d.close
    sh_raw = d.mkcap / d.close_raw
    j_adj = (sh_adj / sh_adj.shift() - 1).abs() > 0.001
    j_raw = (sh_raw / sh_raw.shift() - 1).abs() > 0.001
    ex = d[d.code == '600519']
    ex = ex[ex.date == ex.date.max()]
    return dict(n_adj_factor_change_days=int(chg.sum()),
                share_jump_using_close_on_change_days=float(j_adj[chg].mean()) if chg.any() else np.nan,
                share_jump_using_close_div_adj_on_change_days=float(j_raw[chg].mean()) if chg.any() else np.nan,
                example_600519=dict(date=ex.date.iloc[0], close=float(ex.close.iloc[0]), adj_factor=float(ex.adj_factor.iloc[0]),
                                    close_div_adj=float(ex.close_raw.iloc[0])) if len(ex) else None)


# ---------------------------------------------------------------- 面板
def build_panel(iv, cd, afd, sb, mkt, sw):
    P = iv.join(mkt)
    P = P.merge(cd, on=['stock_code', 'period'], how='left', validate='1:1')
    P = P.merge(afd.drop(columns=['code']), on=['stock_code', 'period'], how='left', validate='1:1')
    P = P.merge(sb, on=['stock_code', 'period'], how='left', validate='1:1')
    P['n_sel'] = P.n_sel.fillna(0).astype('int64')
    P['n_sel_nonempty'] = P.n_sel_nonempty.fillna(0).astype('int64')
    P['sw'] = P.code.map(sw)
    for name, col in (('LN_MKCAP', 'mkcap'), ('LN_NB', 'n_sel_nonempty'), ('LN_UNITS', 'units_mean')):
        v = P[col].astype(float)
        P[name] = np.log(v.where(v > 0))
    P['AFDP24'] = (100 * P.SDF24 / P.PRICE).where((P.N24 >= MINB) & P.SDF24.notna() & (P.PRICE > 0))
    P['LN_AFD24'] = np.log1p(P.AFD24)
    P['LN_AFD25'] = np.log1p(P.AFD25)
    cut = {}
    m = P.in_main_scheme
    for v in AFD_VARS:  # 缩尾分位：主口径 P1–P3 合并、该变量有定义的全部公司区间；同一组分位用于所有区间
        lo, hi = P.loc[m, v].dropna().quantile([WIN_P, 1 - WIN_P]).to_numpy()
        w = winsor(P.loc[m, v], WIN_P)
        assert np.isclose(w.min(), lo) and np.isclose(w.max(), hi)
        P[f'{v}_W'] = P[v].clip(lo, hi)
        cut[v] = dict(p01=float(lo), p99=float(hi), n_base=int(P.loc[m, v].notna().sum()),
                      n_clipped_low=int((P.loc[m, v] < lo).sum()), n_clipped_high=int((P.loc[m, v] > hi).sum()),
                      n_clipped_all_periods=int(((P[v] < lo) | (P[v] > hi)).sum()))
    # 下一区间的值
    ys = [f'{v}_W' for v in AFD_VARS] + AFD_VARS + ['LN_AFD24', 'LN_AFD25', 'N24', 'N25']
    nx = P[['stock_code', 'period'] + ys].rename(columns={'period': 'period_next', **{c: f'{c}_NEXT' for c in ys}})
    P = P.merge(nx, on=['stock_code', 'period_next'], how='left', validate='m:1')
    return P, cut


# ---------------------------------------------------------------- 回归
def reg_one(d, y, x, ctrl, fe, **meta):
    core, rows, s = V.reg(d, y, x, ctrl, fe, 'stock_code')
    r = dict(**meta, y=y, x=x, controls_list='+'.join(ctrl) or '无', fe_list='+'.join(fe),
             fe_period=int(FE_P in fe), fe_industry=int(FE_SW in fe), fe_firm=int(FE_F in fe),
             periods='+'.join(sorted(d.period.unique(), key=CHRONO.index)))
    for k in ('coef', 'se', 't', 'p', 'n', 'n_firms', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd', 'k'):
        r[k] = core.get(k, np.nan)
    r['stars'] = stars(r['p'])
    terms = [dict(table=meta['table'], case=meta['case'], spec=meta['spec'], y=y, term=t['X'], is_core=int(t['X'] == x), coef=t['coef'],
                  se=t['se'], t=t['t'], p=t['p'], stars=stars(t['p']), n=t['n'], n_clusters=t['n_clusters'], r2=t['r2'],
                  adj_r2=t['adj_r2']) for t in rows]
    return r, terms, (None if s is None else s.index)


TABLES = {'A': ('表甲', '下一区间：AFD_{f,p+1} ~ CD_{f,p}'), 'B': ('表乙', '同一区间：AFD_{f,p} ~ CD_{f,p}')}
ROBUST = [  # (编号, 键, 说明, 仅表甲?)
    (1, 'B3', '分歧度改为至少 3 份研报（CD_B3）', False),
    (2, 'fy2025', '目标年度换成 2025 财年（AFD25_W）', False),
    (3, 'ln', '被解释变量换成 ln(1 + AFD)（不缩尾）', False),
    (4, 'raw', '原值不缩尾（AFD24）', False),
    (5, 'price', '除以股价的离散度：100 × 标准差 ÷ 区间最后一个交易日未复权收盘价（AFDP24_W）', False),
    (6, 'minb3', '离散度要求至少 3 家券商（AFD24B3_W）', False),
    (7, 'same', '同一批研报的离散度（SB24_W）', False),
    (8, 'no_ctrl', '不加控制变量', False),
    (9, 'add_len', '加 LN_LEN = ln(区间天数)', False),
    (10, 'four', '四区间口径（P1a、P1b、P2、P3）', False),
    (11, 'add_afd_cur', '控制当期的 AFD_{f,p}（AFD24_W）', True),
    (12, 'add_p0', '加入 P0→P1 这一对', True),
]
Y_OF = {'fy2025': 'AFD25_W', 'ln': 'LN_AFD24', 'raw': 'AFD24', 'price': 'AFDP24_W', 'minb3': 'AFD24B3_W', 'same': 'SB24_W'}


def table_data(P, tb, scheme='main'):
    if tb == 'A':
        keep = {'main': ['P1', 'P2'], 'four': ['P1a', 'P1b', 'P2'], 'p0': ['P0', 'P1', 'P2']}[scheme]
    else:
        keep = {'main': MAIN, 'four': FOUR}[scheme]
    return P[P.period.isin(keep)].reset_index(drop=True)


def yname(tb, ybase):
    return f'{ybase}_NEXT' if tb == 'A' else ybase


def regress(P):
    rows, terms, samples = [], [], {}
    for tb in TABLES:
        d = table_data(P, tb)
        for no, (fe, ctrl) in SPECS.items():
            r, t, idx = reg_one(d, yname(tb, 'AFD24_W'), X, ctrl, fe, table=tb, table_name=TABLES[tb][0], case='main', case_no=0,
                                case_name=SPEC_NOTE[no], spec=no)
            rows.append(r)
            terms += t
            samples[(tb, no)] = set(zip(d.loc[idx, 'stock_code'], d.loc[idx, 'period'])) if idx is not None else set()
        for no_r, key, lab, only_a in ROBUST:
            if only_a and tb == 'B':
                continue
            for spec in (3, 4):
                fe, ctrl = SPECS[spec]
                x, yb, dd = X, 'AFD24_W', d
                if key == 'B3':
                    x = X3
                elif key in Y_OF:
                    yb = Y_OF[key]
                elif key == 'no_ctrl':
                    ctrl = []
                elif key == 'add_len':
                    ctrl = ctrl + ['LN_LEN']
                elif key == 'four':
                    dd = table_data(P, tb, 'four')
                elif key == 'add_afd_cur':
                    ctrl = ctrl + ['AFD24_W']
                elif key == 'add_p0':
                    dd = table_data(P, tb, 'p0')
                r, t, idx = reg_one(dd, yname(tb, yb), x, ctrl, fe, table=tb, table_name=TABLES[tb][0], case=key, case_no=no_r,
                                    case_name=lab, spec=spec)
                rows.append(r)
                terms += t
                if key in ('four', 'add_p0'):
                    samples[(tb, key, spec)] = set(zip(dd.loc[idx, 'stock_code'], dd.loc[idx, 'period'])) if idx is not None else set()
    return pd.DataFrame(rows), pd.DataFrame(terms), samples


# ---------------------------------------------------------------- 描述统计
def dist(v):
    v = pd.to_numeric(v, errors='coerce').astype(float)
    n_base = len(v)
    v = v.dropna()
    q = v.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_numpy() if len(v) else np.full(7, np.nan)
    return dict(n_base=n_base, n=len(v), mean=v.mean(), sd=v.std(ddof=1), min=v.min(), p01=q[0], p05=q[1], p25=q[2], p50=q[3], p75=q[4],
                p95=q[5], p99=q[6], max=v.max(), skew=v.skew())


DESC_VARS = ['days', 'n_sel', 'n_sel_nonempty', 'N24', 'N25', 'CD_B5', 'CD_B3', 'AFD24', 'AFD24_W', 'AFD25', 'AFD25_W', 'LN_AFD24', 'LN_AFD25',
             'AFDP24', 'AFDP24_W', 'AFD24B3', 'SB24', 'PRICE', 'LN_MKCAP', 'LN_NB', 'LN_UNITS', 'AGE_MEAN', 'LN_LEN']


def describe(P):
    """两种样本 × (P1–P3 合并、各区间)。N24 / N25 只在对应 AFD 有定义的行上统计（= 参与 AFD 的券商数）。"""
    rows = []
    for skey, sname, S in (('all', '全部公司区间', P), ('cd5', 'CD_B5 有定义的公司区间', P[P[X].notna()])):
        for var in DESC_VARS:
            groups = [('P1–P3 合并', S[S.in_main_scheme])] + [(p, S[S.period == p]) for p in PERIODS]
            for g, d in groups:
                v = d[var]
                if var in ('N24', 'N25'):
                    v = v[d[f'AFD{var[1:]}'].notna()]
                rows.append(dict(sample=skey, sample_name=sname, variable=var, group=g, **dist(v)))
    return pd.DataFrame(rows)


def corr_one(d, a, b):
    d = d[[a, b]].astype(float).dropna()
    if len(d) < 3:
        return dict(n=len(d), pearson=np.nan, spearman=np.nan)
    return dict(n=len(d), pearson=float(d[a].corr(d[b])), spearman=float(d[a].rank().corr(d[b].rank())))


def corr(P):
    rows = []
    specs = [  # (类别, 变量1, 变量2, 合并的区间, 样本)
        ('CD 与同区间 AFD', X, 'AFD24_W', MAIN, 'cd5'), ('CD 与同区间 AFD', X, 'LN_AFD24', MAIN, 'cd5'),
        ('CD 与同区间 AFD', X, 'AFD25_W', MAIN, 'cd5'),
        ('CD 与下一区间 AFD', X, 'AFD24_W_NEXT', ['P1', 'P2'], 'cd5'), ('CD 与下一区间 AFD', X, 'LN_AFD24_NEXT', ['P1', 'P2'], 'cd5'),
        ('CD 与下一区间 AFD', X, 'AFD25_W_NEXT', ['P1', 'P2'], 'cd5'),
        ('AFD 相邻区间持续性', 'AFD24_W', 'AFD24_W_NEXT', ['P1', 'P2'], 'all'), ('AFD 相邻区间持续性', 'AFD24', 'AFD24_NEXT', ['P1', 'P2'], 'all'),
        ('AFD 相邻区间持续性', 'LN_AFD24', 'LN_AFD24_NEXT', ['P1', 'P2'], 'all'),
        ('AFD 相邻区间持续性', 'AFD24_W', 'AFD24_W_NEXT', ['P1', 'P2'], 'cd5'), ('AFD 相邻区间持续性', 'LN_AFD24', 'LN_AFD24_NEXT', ['P1', 'P2'], 'cd5'),
        ('AFD 相邻区间持续性', 'AFD25_W', 'AFD25_W_NEXT', ['P1', 'P2'], 'all'), ('AFD 相邻区间持续性', 'LN_AFD25', 'LN_AFD25_NEXT', ['P1', 'P2'], 'all'),
        ('AFD 相邻区间持续性（P0→P1）', 'AFD24_W', 'AFD24_W_NEXT', ['P0'], 'all'), ('AFD 相邻区间持续性（P0→P1）', 'LN_AFD24', 'LN_AFD24_NEXT', ['P0'], 'all'),
        ('AFD 相邻区间持续性（四区间）', 'AFD24_W', 'AFD24_W_NEXT', ['P1a', 'P1b', 'P2'], 'all'),
        ('AFD 相邻区间持续性（四区间）', 'LN_AFD24', 'LN_AFD24_NEXT', ['P1a', 'P1b', 'P2'], 'all'),
        ('2024 与 2025 目标年度', 'AFD24_W', 'AFD25_W', MAIN, 'all'), ('2024 与 2025 目标年度', 'LN_AFD24', 'LN_AFD25', MAIN, 'all'),
        ('2024 与 2025 目标年度', 'AFD24_W', 'AFD25_W', MAIN, 'cd5'), ('2024 与 2025 目标年度', 'LN_AFD24', 'LN_AFD25', MAIN, 'cd5'),
        ('AFD 与其他口径', 'AFD24_W', 'AFDP24_W', MAIN, 'all'), ('AFD 与其他口径', 'AFD24_W', 'SB24_W', MAIN, 'all'),
        ('AFD 与其他口径', 'AFD24_W', 'AFD24B3_W', MAIN, 'all'),
    ]
    for cat, a, b, ps, skey in specs:
        S = P if skey == 'all' else P[P[X].notna()]
        sname = '全部公司区间' if skey == 'all' else 'CD_B5 有定义的公司区间'
        groups = ([('合并（' + '+'.join(f'{p}→{NEXT[p]}' if 'NEXT' in b else p for p in ps) + '）', S[S.period.isin(ps)])] if len(ps) > 1 else []) \
            + [((f'{p}→{NEXT[p]}' if 'NEXT' in b else p), S[S.period == p]) for p in ps]
        for g, d in groups:
            rows.append(dict(category=cat, var1=a, var2=b, sample=skey, sample_name=sname, group=g, **corr_one(d, a, b)))
    return pd.DataFrame(rows)


def sample_steps(P, samples):
    cols = PERIODS
    rows = []

    def add(step, f, is_reg=True):
        r = {'step': step}
        for p in cols:
            r[p] = int(f(P[P.period == p]))
        r['P1–P3 合计'] = int(f(P[P.in_main_scheme]))
        r['回归观测数合计'] = int(sum(r[p] for p in cols)) if is_reg and step[0] == '表' else np.nan
        rows.append(r)
    add('1 公司数（有该区间的公司）', len)
    add('2 区间内有样本研报的', lambda d: (d.n_sel > 0).sum())
    add('3 其中图非空入选研报 ≥ 3 份（CD_B3 有定义）', lambda d: d[X3].notna().sum())
    add('4 其中图非空入选研报 ≥ 5 份（CD_B5 有定义）', lambda d: d[X].notna().sum())
    add('5 4 中同区间 AFD（2024 财年）有定义', lambda d: (d[X].notna() & d.AFD24.notna()).sum())
    add('6 4 中同区间 AFD（2025 财年）有定义', lambda d: (d[X].notna() & d.AFD25.notna()).sum())
    add('7 4 中下一区间 AFD（2024 财年）有定义', lambda d: (d[X].notna() & d.AFD24_NEXT.notna()).sum())
    add('8 4 中基础控制变量和行业都有定义', lambda d: (d[X].notna() & d[BASE + ['sw']].notna().all(axis=1)).sum())
    add('9 全部公司中同区间 AFD（2024 财年）有定义', lambda d: d.AFD24.notna().sum())
    add('10 全部公司中同区间 AFD（2025 财年）有定义', lambda d: d.AFD25.notna().sum())
    for tb in TABLES:
        for no in SPECS:
            key = samples[(tb, no)]
            add(f'{TABLES[tb][0]} 设定{"①②③④"[no - 1]} 回归样本（按解释变量所在区间计）',
                lambda d, key=key: sum((s, p) in key for s, p in zip(d.stock_code, d.period)))
    for tb in TABLES:
        for spec in (3, 4):
            key = samples[(tb, 'four', spec)]
            add(f'{TABLES[tb][0]} 稳健性 10 四区间 设定{"③④"[spec - 3]} 回归样本', lambda d, key=key: sum((s, p) in key for s, p in zip(d.stock_code, d.period)))
    for spec in (3, 4):
        key = samples[('A', 'add_p0', spec)]
        add(f'表甲 稳健性 12 加 P0→P1 设定{"③④"[spec - 3]} 回归样本', lambda d, key=key: sum((s, p) in key for s, p in zip(d.stock_code, d.period)))
    return pd.DataFrame(rows)


def flag_samples(P, samples):
    keys = list(zip(P.stock_code, P.period))
    for (tb, *rest), s in samples.items():
        name = f'in_{tb}_' + ('spec' + str(rest[0]) if len(rest) == 1 else f'{rest[0]}_spec{rest[1]}')
        P[name] = [k in s for k in keys]
    return P


# ---------------------------------------------------------------- 输出说明
COLS = {
    'stock_code': '股票代码（带交易所后缀）', 'code': '6 位代码', 'period': '区间编号 P0、P1、P2、P3、P1a、P1b（见上）',
    'start': '区间第一天（YYYYMMDD，含）', 'end': '区间最后一天（YYYYMMDD，含）', 'days': '区间天数（含首尾的自然日数）',
    'LN_LEN': 'ln(区间天数)（稳健性 9 的控制变量）', 'in_main_scheme': '是否主口径区间（P1、P2、P3）',
    'in_four_scheme': '是否四区间口径的区间（P1a、P1b、P2、P3）', 'period_next': '下一区间（P0→P1、P1→P2、P2→P3、P1a→P1b、P1b→P2；P3 无）',
    'p1b_equals_p1': 'P1b 行且该公司没有 P1a（一季报与年报同日披露，P1b 与 P1 完全相同）',
    'mkcap': '区间最后一天及之前最近一个交易日（未停牌、收盘价 > 0、总市值 > 0）的总市值（元）', 'mkcap_date': '上述取值日',
    'PRICE': '同一交易日的未复权收盘价 = close ÷ adj_factor（日行情的 close 是后复权价）',
    'n_sel': '入选研报数：区间内每家券商（broker）最新一份样本研报（含图为空的）', 'n_sel_nonempty': '其中图非空（m ≥ 1）的篇数',
    'AGE_MEAN': '入选研报（含图为空的）发布日距区间最后一天的平均天数（控制变量）', 'AGE_MAX': '同上的最大值',
    'units_mean': '图非空入选研报的影响因素单位数 m 的均值', 'COS': '图非空入选研报五类计数向量两两余弦相似度的均值（≥ 3 份时有定义）',
    'CD_B3': '余弦分歧度 1 − COS，图非空入选研报 ≥ 3 份（稳健性 1）', 'CD_B5': '余弦分歧度 1 − COS，图非空入选研报 ≥ 5 份（主口径）',
    'N24': '2024 财年 EPS 预测：发布日在区间内、每家券商（ORG_CL）最新一条的券商数', 'MEAN24': '这些预测的均值（元）',
    'SDF24': '这些预测的样本标准差（ddof = 1）', 'AFD24': '预测离散度原值 = 100 × SDF24 ÷ |MEAN24|（N24 ≥ 2 且 |MEAN24| ≥ 0.10 元，否则缺失）',
    'CUT24': '券商数够但因 |均值| < 0.10 元被剔除记 1', 'N25': '同 N24，目标年度 2025 财年', 'MEAN25': '同上', 'SDF25': '同上',
    'AFD25': '同 AFD24，目标年度 2025 财年（稳健性 2）', 'CUT25': '同 CUT24，2025 财年',
    'AFD24B3': '同 AFD24 但要求 N24 ≥ 3（稳健性 6）', 'CUT24B3': '同 CUT24，至少 3 家的版本',
    'NSB24': '同一批研报：入选研报中有本篇 2024 财年 EPS 预测的篇数', 'MEANSB24': '其均值', 'SDFSB24': '其样本标准差',
    'SB24': '同一批研报的离散度 = 100 × SDFSB24 ÷ |MEANSB24|（NSB24 ≥ 2、|均值| ≥ 0.10 元）（稳健性 7）', 'CUTSB24': '同 CUT24',
    'sw': '申万一级行业（2021），行业固定效应用', 'LN_MKCAP': 'ln(mkcap)（控制变量）', 'LN_NB': 'ln(n_sel_nonempty)（控制变量）',
    'LN_UNITS': 'ln(units_mean)（控制变量）',
    'AFDP24': '除以股价的离散度 = 100 × SDF24 ÷ PRICE（N24 ≥ 2；不做 0.10 元的均值门槛）（稳健性 5）',
    'LN_AFD24': 'ln(1 + AFD24)，不缩尾（稳健性 3）', 'LN_AFD25': 'ln(1 + AFD25)，不缩尾',
    'AFD24_W': 'AFD24 缩尾（主口径被解释变量）：在 P1–P3 合并、AFD24 有定义的全部公司区间上取 1%、99% 分位，同一组分位用于所有区间',
    'AFD25_W': 'AFD25 缩尾（同上规则，自己的分位）', 'AFD24B3_W': 'AFD24B3 缩尾（同上）', 'AFDP24_W': 'AFDP24 缩尾（同上）', 'SB24_W': 'SB24 缩尾（同上）',
    '*_NEXT': '下一区间（period_next）同名变量的值（表甲的被解释变量）',
    'in_A_spec1..4': '是否进入表甲设定①–④的回归样本（剔除缺失和单例后；按解释变量所在区间的行标记）',
    'in_B_spec1..4': '是否进入表乙设定①–④的回归样本', 'in_A_four_spec3/4、in_B_four_spec3/4': '是否进入稳健性 10（四区间）设定③/④的回归样本',
    'in_A_add_p0_spec3/4': '是否进入表甲稳健性 12（加 P0→P1）设定③/④的回归样本',
}
FILES = {
    'panel.parquet': '每个 公司 × 区间 一行（P0、P1、P2、P3、P1a、P1b 全在这一张表里，用 period 区分；P2、P3 两种口径共用），列见下。',
    'reg.csv': '每个回归一行（核心解释变量的结果，解释变量在回归样本内标准化）：table（A = 表甲下一区间，B = 表乙同一区间）、table_name、case（main = 主表；'
               '其余为稳健性键）、case_no（0 = 主表，1–12 = 稳健性编号）、case_name、spec（1–4）、y、x、controls_list、fe_list、fe_period / fe_industry / fe_firm'
               '（1 = 有该固定效应）、periods（样本所含区间）、coef、se（按公司聚类 CR1）、t、p（t(G − 1)）、stars、n、n_firms、n_clusters、n_singletons'
               '（剔除的单例数）、r2、adj_r2、r2_within、y_mean、y_sd、k（设计矩阵秩）。',
    'reg_terms.csv': '每个回归的全部系数（核心变量和每个控制变量；控制变量为原始单位；常数项和固定效应不列）：table、case、spec、y、term、is_core、coef、se、t、p、'
                     'stars、n、n_clusters、r2、adj_r2。用 table + case + spec 与 reg.csv 对应。',
    'sample_steps.csv': '样本步骤：每行一步，各列为区间（P0、P1、P2、P3、P1a、P1b）和 P1–P3 合计；回归样本按解释变量所在区间的行计，回归观测数合计 = 该回归各区间之和（= reg.csv 的 n；只对回归行填）。',
    'desc_vars.csv': '变量分布：sample（all = 全部公司区间，cd5 = CD_B5 有定义的）、variable、group（P1–P3 合并或单个区间）、n_base、n、mean、sd、min、p01、p05、'
                     'p25、p50、p75、p95、p99、max、skew。N24 / N25 只在对应 AFD 有定义的行上统计（= 参与 AFD 的券商数）。',
    'desc_corr.csv': '相关系数：category、var1、var2、sample、group（合并或单个区间 / 区间对）、n、pearson、spearman（秩的 Pearson，并列取平均秩）。'
                     '“*_NEXT” 表示下一区间的值。',
    'selfcheck.csv': '独立自检（selfcheck.py）：item、expected、actual、ok、note。',
    'manifest.json': '参数、披露日来源和合理性检查、预测文件清单、缩尾分位、close 是否复权的佐证、自检汇总。',
}


def write_readme(out):
    lines = [f'{STUDY} 输出说明（运行时自动生成）', '',
             '余弦分歧度 → 分析师预测离散度：公司 × 定期报告区间（不重叠）面板，预测离散度用原值并缩尾，主口径目标年度固定为 2024 财年。',
             '口径全文见 src/studies/category_divergence_cos_afd_interval/__init__.py 开头。', '', '区间（各公司按自己的披露日；披露当天发布的研报、预测算在新区间）：']
    lines += [f'  {p}：{PERIOD_NOTE[p]}' for p in PERIODS]
    lines += ['', '文件：'] + [f'  {k}：{v}' for k, v in FILES.items()]
    lines += ['', 'panel.parquet 的列：'] + [f'  {k}：{v}' for k, v in COLS.items()]
    lines += ['', '回归设定：① 区间 FE、无控制变量；② ① + LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN；③ ② + 申万一级行业 FE；④ 公司 + 区间 FE + 基础控制变量。'
              '按公司聚类（CR1，p 用 t(G − 1)），先反复剔除固定效应单例，核心解释变量在回归样本内标准化（系数 = CD 上升一个标准差时 AFD 的变化）。',
              '稳健性（每列都在设定③、④下各跑一次）：' + '；'.join(f'{n} {lab}' + ('（仅表甲）' if a else '') for n, _, lab, a in ROBUST) + '。']
    (out / '说明.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.studies.category_divergence_cos_afd_interval import selfcheck
    from src.studies.forecast_accuracy.sample import load_industry
    t0 = time.perf_counter()
    xr, rep_file = load_reports(sample, version)
    code2stock = dict(zip(xr.stock_code.str[:6], xr.stock_code))
    codes = sorted(code2stock)
    w, disc_chk = load_disclosures(codes)
    iv = make_intervals(w, code2stock)
    sel = select_interval(xr, iv)
    cd = interval_cd(sel)
    print(f'研报 {len(xr)} 篇、公司 {len(codes)} 家；公司区间 {len(iv)} 个，入选研报 {len(sel)} 份（{time.perf_counter() - t0:.1f} 秒）')
    afd, files, ainfo = afd_all(codes, iv)
    sb = same_batch(sel)
    mkt, adj_ev = market_at(iv)
    sw = load_industry().set_index('code').sw
    P, cut = build_panel(iv, cd, afd, sb, mkt, sw)
    print(f'面板 {len(P)} 行（{time.perf_counter() - t0:.1f} 秒）')
    reg, terms, samp = regress(P)
    P = flag_samples(P, samp)
    res = dict(reg=reg, reg_terms=terms, sample_steps=sample_steps(P, samp), desc_vars=describe(P), desc_corr=corr(P))

    out.mkdir(parents=True, exist_ok=True)
    P.to_parquet(out / 'panel.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    sel_counts = {p: int((P[(P.period == p)][X].notna()).sum()) for p in PERIODS}
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1),
               upstream=dict(reports=rep_file.as_posix(), disclosures=FIN + '（列 report_date、code、date）', forecasts='src.config.EST_DIR 的 2024-01 至 2024-12',
                             daily=str(DAILY), industry='forecast_accuracy.sample.load_industry'),
               n_reports=len(xr), n_companies=len(codes), n_rows_panel=len(P), n_selected_reports=len(sel),
               n_cd_b5_by_period=sel_counts, n_cd_b3_by_period={p: int(P[P.period == p][X3].notna().sum()) for p in PERIODS},
               user_rough_counts_b5=dict(P0=74, P1=290, P2=241, P3=209, P1a=167, P1b=239),
               disclosure_checks=disc_chk, close_adjustment_evidence=adj_ev, winsor_cutoffs=cut, est_files=files, afd_info=ainfo,
               params=dict(periods=PERIOD_NOTE, report_periods=RPT, fy_main=FY, fy_robust=FY_ROB, min_reports=MIN_N_HIGH, min_reports_robust=MIN_N,
                           afd_min_brokers=MINB, afd_min_brokers_robust=MINB_ROB, afd_mean_cut=A.CUT, winsor=[WIN_P, 1 - WIN_P],
                           winsor_base='主口径 P1–P3 合并、该变量有定义的全部公司区间（326 家公司，不限 CD 有定义），同一组分位用于所有区间',
                           selection_sort=C.SEL_SORT, broker_id_selection='reports.broker', broker_id_afd='ORG_CL',
                           base_controls=BASE, specs={k: dict(fe=v[0], controls=v[1], note=SPEC_NOTE[k]) for k, v in SPECS.items()},
                           robust=[dict(no=n, key=k, label=l, only_table_A=a) for n, k, l, a in ROBUST], cluster='stock_code',
                           regression_function='category_divergence_volume.compute.reg（src.ols.fit）'),
               files=FILES)
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    write_readme(out)
    selfcheck.main(out)
    print(f'输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return res
