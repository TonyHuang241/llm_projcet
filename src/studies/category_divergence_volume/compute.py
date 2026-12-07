"""category_divergence_volume 的计算：读上游、行情、事件（定期报告披露）、事件口径的逻辑分歧指标和预测离散度、事件窗口的异常成交额、
月度面板的下月成交量、回归工具（口径见本目录 __init__.py 开头）。

复用：每篇研报的五大类计数用 category_divergence.compute.report_counts；“每家券商取最新一份”的排序键、单个快照的指标用
category_divergence_monthly.compute 的 SEL_SORT、one_snapshot（不做置换，置换另用事件自己的种子调 category_divergence 的 null_js_x）；
预测表的读法和 AFD 的计算用 category_divergence_monthly.afd 的 load_est、valid_rows、to_long、summarize、finish；回归用 src.ols.fit。
都只调用、不修改上游模块。"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import DAILY
from src.ols import fit, ols, t_pvalue, winsor, within
from src.studies.category_divergence import compute as cd
from src.studies.category_divergence_monthly import afd as A
from src.studies.category_divergence_monthly import compute as C

UPSTREAM = 'category_divergence_monthly'
UP_FILES = ('company_month_stock.parquet', 'reports.parquet')

# ---------------------------------------------------------------- 参数
MAIN_PERIODS = {'20231231': '2023年报', '20240331': '2024一季报', '20240630': '2024半年报', '20240930': '2024三季报'}
SUPP_PERIODS = {'20241231': '2024年报', '20250331': '2025一季报'}
MERGED_LABEL = '年报和一季报合并'
MAX_GAP = 5  # 第 0 天离公告日超过这么多个交易日的剔除
MERGE_GAP = 2  # 同一公司两次披露的第 0 天相差不超过这么多个交易日的合并
BASE = (-60, -11)  # 基准期（该股未停牌交易日的相对序号）
MIN_BASE = 30  # 基准期至少这么多个有效交易日
WINDOW = 105  # 事件口径研报窗口 [D − 105 天, D)
EVENT_VARIANTS = {'': WINDOW, '_WALL': None, '_W180': 180}  # 列名后缀 -> 窗口天数（None = 不设上限，样本研报从 2024-01-01 起）
FREQ_ID_EVENT = 5  # 置换种子里的版本编号（季度版 1、2，月度流量 3、存量 4）
AFD_YEAR = 2024
DAILY_START, DAILY_END = '20221201', '20250630'
MIN_NEXT_DAYS = 10  # 乙：下月有效交易日少于这么多天的剔除
SNAP_COLS = ['n_sel', 'n_sel_nonempty', 'AGE_MEAN', 'AGE_MAX', 'units_mean'] + [f'SHARE_{s}' for s in C.SUFFIXES] + \
    ['ENT_POOL', 'JS_S', 'JS_S_B2', 'JS_S_B5', 'SD_MEAN_S', 'JS_S_NULL', 'JS_S_NULLSD', 'EJS_S', 'ZJS_S']
QD_MIN_UNITS = 2  # 修正平方距离只用因素个数 ≥ 2 的研报
QD_MIN_N, QD_MIN_N_HIGH = 3, 5  # 这样的研报至少 3 份才有定义（QD_S_B5：至少 5 份）
QD_COLS = ['QD_S', 'QD_S_B5', 'n_qd', 'units_mean_qd']


# ---------------------------------------------------------------- 上游
def load_upstream(sample, version):
    """category_divergence_monthly 的输出目录；缺文件就报错。返回 (目录, 快照表, 研报表)。"""
    from src.config import study_dir
    up = study_dir(UPSTREAM, sample, version)
    miss = [f for f in UP_FILES if not (up / f).exists()]
    if miss:
        raise SystemExit(f'缺少上游月度研究的输出 {up}：{miss}。请先运行 python run.py study {UPSTREAM} --sample {sample} '
                         f'--version {version}')
    return up, pd.read_parquet(up / 'company_month_stock.parquet'), pd.read_parquet(up / 'reports.parquet')


def load_stock_selected(up):
    """上游月度研究主口径（variant == S）的入选研报表 stock_selected.parquet（乙算修正平方距离用；只读）。"""
    f = up / 'stock_selected.parquet'
    if not f.exists():
        raise SystemExit(f'缺少上游月度研究的输出 {f}')
    t = pd.read_parquet(f)
    t = t[t.variant == 'S'].reset_index(drop=True)
    if t.duplicated(['stock_code', 'month', 'broker']).any():
        raise SystemExit('stock_selected.parquet（variant == S）同一公司月同一券商有不止一份研报')
    return t


def report_table(sample, version, up_reports):
    """每篇样本研报：report_counts 现算的五大类计数，加上上游 reports.parquet 里同一券商同日排序用的 CREAT_TM、SEQ。
    现算计数与上游逐篇逐列核对，不一致就报错。返回 (表, 核对信息)。"""
    x, info = cd.report_counts(sample, version)
    cols = ['report_id', 'stock_code', 'date', 'broker', 'm'] + C.MCOLS + C.DCOLS
    u = up_reports[cols + ['CREAT_TM', 'SEQ']]
    m = x[cols + ['company']].merge(u, on='report_id', how='outer', suffixes=('', '_up'), validate='1:1', indicator=True)
    if (m._merge != 'both').any():
        raise SystemExit(f'report_counts 与上游 reports.parquet 的研报对不上：{m._merge.value_counts().to_dict()}')
    bad = [c for c in cols[1:] if not (m[c].astype(str) == m[f'{c}_up'].astype(str)).all()]
    if bad:
        raise SystemExit(f'report_counts 与上游 reports.parquet 这些列不一致：{bad}')
    xr = m[['report_id', 'stock_code', 'company', 'date', 'broker', 'm'] + C.MCOLS + C.DCOLS + ['CREAT_TM', 'SEQ']]
    return xr.reset_index(drop=True), dict(n_reports=len(xr), counts_equal_upstream=True,
                                           report_dates=[xr.date.min(), xr.date.max()], report_counts_info=info)


# ---------------------------------------------------------------- 行情
class Market:
    """日行情（沪深 A 股，代码 0、3、6 开头）。交易日历 cal = 这些股票出现过的全部日期。
    traded：未停牌、收盘价 > 0、总市值非缺失且 > 0（同 src/accuracy/controls.load_daily）；有效日 valid = traded 且成交额、成交量 > 0。
    全 A 成交额 M_money / 成交量 M_volume：当天全部沪深 A 股行的成交额 / 成交量之和（停牌行的缺失值不计）。
    个股日收益：traded 日相对同一股票上一个 traded 日的收盘价（后复权价，直接用）；市场日收益 rm：当天有收益的全部沪深 A 股以上一个
    traded 日的总市值加权。每只股票的 traded 行存成数组（by[code]）。"""

    def __init__(self, start=DAILY_START, end=DAILY_END):
        cols = ['date', 'code', 'close', 'volume', 'money', 'is_suspended', 'mkcap']
        d = pq.read_table(DAILY, columns=cols, filters=[('date', '>=', start), ('date', '<=', end)]).to_pandas()
        if d.date.max() < end:
            raise SystemExit(f'日行情只到 {d.date.max()}，不够 {end}')
        d = d[d.code.str[0].isin(['0', '3', '6'])].sort_values(['code', 'date'], kind='mergesort').reset_index(drop=True)
        d['traded'] = (~d.is_suspended.astype(bool)) & (d.close > 0) & d.mkcap.notna() & (d.mkcap > 0)
        self.cal = np.array(sorted(d.date.unique()))
        self.cal_pos = {v: i for i, v in enumerate(self.cal)}
        g = d.groupby('date')
        self.M_money = g.money.sum().reindex(self.cal).to_numpy(float)
        self.M_volume = g.volume.sum().reindex(self.cal).to_numpy(float)
        t = d[d.traded].copy()
        same = t.code.eq(t.code.shift())
        t['ret'] = np.where(same, t.close / t.close.shift() - 1, np.nan)
        t['mk_lag'] = np.where(same, t.mkcap.shift(), np.nan)
        r = t[t.ret.notna()]
        rm = (r.ret * r.mk_lag).groupby(r.date).sum() / r.mk_lag.groupby(r.date).sum()
        self.rm = rm.reindex(self.cal).to_numpy(float)
        t['valid'] = (t.money > 0) & (t.volume > 0)
        t['ci'] = t.date.map(self.cal_pos).astype(int)
        self.by = {c: {k: x[k].to_numpy() for k in ('date', 'ci', 'close', 'money', 'volume', 'mkcap', 'ret', 'valid')}
                   for c, x in t.groupby('code', sort=False)}
        self.n_rows, self.n_codes = len(d), d.code.nunique()

    def first_cal_on_or_after(self, day):
        return int(np.searchsorted(self.cal, day, 'left'))


# ---------------------------------------------------------------- 事件
def disclosures(codes, mk):
    """样本公司 × 报告期（主样本四类、补充样本两类）的披露：D = 财务表的 date；第 0 天 = D 当天或之后该股第一个 traded 日；
    gap = 第 0 天与 D 当天或之后第一个市场交易日之间相差的交易日数（市场日历）。status：ok、no_fin（财务表没有这一行）、
    no_day0（D 之后没有 traded 日）、gap_gt5（gap > 5）。返回每个 公司 × 报告期 一行。"""
    f = pq.read_table('data/market_data/financial_data.parquet',
                      columns=['code', 'report_date', 'date', 'np_parent_company_owners_q']).to_pandas()
    per = {**{p: (n, 'main') for p, n in MAIN_PERIODS.items()}, **{p: (n, 'supp') for p, n in SUPP_PERIODS.items()}}
    prev = {p: str(int(p[:4]) - 1) + p[4:] for p in per}
    f = f[f.code.isin(set(codes))]
    if f.duplicated(['code', 'report_date']).any():
        raise SystemExit('财务表同一公司同一报告期有多行')
    npq = f.set_index(['code', 'report_date']).np_parent_company_owners_q
    ann = f.set_index(['code', 'report_date']).date
    rows = []
    for c in sorted(codes):
        for p, (name, samp) in per.items():
            rec = dict(code=c, report_date=p, type=name, sample=samp, D=ann.get((c, p)),
                       NPQ=npq.get((c, p), np.nan), NPQ_PREV=npq.get((c, prev[p]), np.nan))
            if rec['D'] is None or pd.isna(rec['D']):
                rec.update(D=None, status='no_fin')
                rows.append(rec)
                continue
            s = mk.by.get(c)
            i0 = int(np.searchsorted(s['date'], rec['D'], 'left')) if s is not None else 0
            if s is None or i0 >= len(s['date']):
                rec['status'] = 'no_day0'
                rows.append(rec)
                continue
            gap = int(s['ci'][i0]) - mk.first_cal_on_or_after(rec['D'])
            rec.update(day0=s['date'][i0], gap=gap, status='ok' if gap <= MAX_GAP else 'gap_gt5')
            rows.append(rec)
    out = pd.DataFrame(rows)
    out['DNP'] = out.NPQ - out.NPQ_PREV  # 单季归母净利润同比变化
    return out


def merge_events(ds, mk):
    """status == ok 的披露按公司、第 0 天排序；与当前事件第一次披露的第 0 天相差不超过 MERGE_GAP 个交易日（市场日历）的并入该事件。
    合并事件：D 取较早的公告日（第 0 天随之取较早的那个），类型记“年报和一季报合并”（由别的类型组成时记“类型+类型”），
    报告期列出全部。返回 (事件表, 披露表加 event_id)。"""
    ok = ds[ds.status == 'ok'].copy()
    ok['ci0'] = ok.day0.map(mk.cal_pos).astype(int)
    ok = ok.sort_values(['code', 'ci0', 'D', 'report_date'], kind='mergesort')
    ev_id, rows = {}, []
    for c, g in ok.groupby('code', sort=True):
        groups, cur = [], []
        for idx, r in g.iterrows():
            if cur and r.ci0 - g.loc[cur[0], 'ci0'] <= MERGE_GAP:
                cur.append(idx)
            else:
                if cur:
                    groups.append(cur)
                cur = [idx]
        groups.append(cur)
        for k in groups:
            gg = g.loc[k]
            eid = f'{c}_{gg.report_date.min()}'
            for idx in k:
                ev_id[idx] = eid
            types = list(gg.type)
            if len(k) == 1:
                tp = types[0]
            elif sorted(t[-2:] for t in types) == sorted(['年报', '季报']) and any('一季报' in t for t in types):
                tp = MERGED_LABEL
            else:
                tp = '+'.join(types)
            j = gg.D.idxmin()
            samp = gg['sample'].unique()
            rows.append(dict(event_id=eid, code=c, type=tp, sample=samp[0] if len(samp) == 1 else 'mixed', merged=int(len(k) > 1),
                             n_disclosures=len(k), report_dates='+'.join(gg.report_date), D=gg.D.min(), day0=gg.day0[j]
                             if gg.D[j] == gg.D.min() else gg.day0.min(), gap=int(gg.gap[j]),
                             D_all='+'.join(gg.D), day0_all='+'.join(gg.day0),
                             ABS_DNP=float(gg.DNP.abs().max()) if gg.DNP.notna().any() else np.nan,
                             n_dnp_missing=int(gg.DNP.isna().sum())))
    ds = ds.copy()
    ds['event_id'] = ds.index.map(ev_id)
    ev = pd.DataFrame(rows)
    ev['day0'] = [mk.by[c]['date'][int(np.searchsorted(mk.by[c]['date'], d, 'left'))] for c, d in zip(ev.code, ev.D)]
    return ev, ds


# ---------------------------------------------------------------- 事件窗口的成交额、收益和控制变量
def event_market_vars(ev, mk):
    """每个事件：被解释变量（各版本的异常成交额 / 成交量）、公告期价格变动、基准期换手率和波动、第 −11 天总市值。
    相对序号按该股 traded 日数（第 0 天序号 0）。有效日 = traded 且成交额、成交量 > 0。
      share_t = 该股成交额 ÷ 全 A 成交额；AV_MA_ab = ln(事件窗 [a, b] 的 share 均值 ÷ 基准期 share 均值)，事件窗每天都要有效，
      基准期 [−60, −11] 至少 MIN_BASE 个有效日（只用有效日求均值）。AV_RAW_01 用成交额本身，AV_VOL_01 用成交量 ÷ 全 A 成交量。
      R01 = 第 +1 天收盘价 ÷ 第 −1 天收盘价 − 1，RM01 = 市场日收益在 (第 −1 天, 第 +1 天] 的市场交易日上连乘 − 1，ABS_CAR = |R01 − RM01|。
      TURN_BASE = 基准期有效日的 成交额 ÷ 总市值 的均值，VOL_BASE = 基准期 traded 日日收益的标准差（ddof = 1），
      MKCAP_M11 = 第 −11 天的总市值。"""
    rows = []
    for c, d0 in zip(ev.code, ev.day0):
        s = mk.by[c]
        i0 = int(np.searchsorted(s['date'], d0, 'left'))
        n = len(s['date'])
        ci = s['ci']
        rec = {}
        b0, b1 = i0 + BASE[0], i0 + BASE[1]
        lo = max(b0, 0)
        bidx = np.arange(lo, b1 + 1) if b1 >= 0 else np.array([], dtype=int)
        bval = bidx[s['valid'][bidx]] if len(bidx) else bidx
        rec['n_base_valid'] = len(bval)
        rec['base_start'] = s['date'][lo] if b1 >= 0 else None
        rec['base_end'] = s['date'][b1] if b1 >= 0 else None
        rec['base_first_rel'] = lo - i0
        share = lambda idx: s['money'][idx] / mk.M_money[ci[idx]]  # noqa: E731
        vshare = lambda idx: s['volume'][idx] / mk.M_volume[ci[idx]]  # noqa: E731
        base_ok = len(bval) >= MIN_BASE
        for name, (a, b), fn in (('AV_MA_01', (0, 1), share), ('AV_MA_02', (0, 2), share), ('AV_MA_M11', (-1, 1), share),
                                 ('AV_RAW_01', (0, 1), lambda idx: s['money'][idx]), ('AV_VOL_01', (0, 1), vshare)):
            widx = np.arange(i0 + a, i0 + b + 1)
            if base_ok and widx.min() >= 0 and widx.max() < n and s['valid'][widx].all():
                rec[name] = float(np.log(fn(widx).mean() / fn(bval).mean()))
        if base_ok:
            rec['TURN_BASE'] = float((s['money'][bval] / s['mkcap'][bval]).mean())
        rr = s['ret'][bidx] if len(bidx) else np.array([])
        rr = rr[np.isfinite(rr)]
        if len(rr) >= MIN_BASE:
            rec['VOL_BASE'] = float(rr.std(ddof=1))
        if i0 - 11 >= 0:
            rec['MKCAP_M11'] = float(s['mkcap'][i0 - 11])
            rec['date_m11'] = s['date'][i0 - 11]
        if i0 >= 1 and i0 + 1 < n:
            rec['R01'] = float(s['close'][i0 + 1] / s['close'][i0 - 1] - 1)
            rm = mk.rm[ci[i0 - 1] + 1: ci[i0 + 1] + 1]
            rec['RM01'] = float(np.prod(1 + rm) - 1)
            rec['ABS_CAR'] = abs(rec['R01'] - rec['RM01'])
            rec['date_m1'], rec['date_p1'] = s['date'][i0 - 1], s['date'][i0 + 1]
        if i0 + 2 < n:
            rec['date_p2'] = s['date'][i0 + 2]
        rows.append(rec)
    out = pd.DataFrame(rows, index=ev.index)
    cols = ['n_base_valid', 'base_start', 'base_end', 'base_first_rel', 'AV_MA_01', 'AV_MA_02', 'AV_MA_M11', 'AV_RAW_01',
            'AV_VOL_01', 'TURN_BASE', 'VOL_BASE', 'MKCAP_M11', 'date_m11', 'R01', 'RM01', 'ABS_CAR', 'date_m1', 'date_p1', 'date_p2']
    return out.reindex(columns=cols)


# ---------------------------------------------------------------- 事件口径的逻辑分歧指标
def event_seed(code, D):
    return [C.SEED, FREQ_ID_EVENT, int(code[:6]), int(D[:4]), int(D[4:6]), int(D[6:8])]


def select_before(g, D, window):
    """一家公司的研报 g（已按 SEL_SORT 排好）里，研报日期在 [D − window 天, D) 内（window 为 None 时为 D 之前全部）的，每家券商取
    排在最后（最新）的一份；age = D − 研报日期的天数（≥ 1）。"""
    dts = pd.to_datetime(g.date, format='%Y%m%d')
    Dt = pd.Timestamp(D)
    ok = dts < Dt
    if window is not None:
        ok &= dts >= Dt - pd.Timedelta(days=window)
    sel = g[ok].groupby('broker', sort=False).tail(1)
    return sel.assign(age=(Dt - pd.to_datetime(sel.date, format='%Y%m%d')).dt.days)


def snapshot(code, D, sel, permute, n_perm=cd.B):
    """入选研报 sel -> 指标一行：用月度研究的 one_snapshot（不置换），置换另用事件种子 event_seed（版本编号 5）。"""
    if len(sel) == 0:
        return dict(n_sel=0, n_sel_nonempty=0)
    rec = C.one_snapshot(code, f'{D[:4]}-{D[4:6]}', sel, permute=False)
    rec.pop('n_new', None)
    rec.pop('has_new', None)
    if permute and 'JS_S' in rec:
        ne = sel[sel.m > 0]
        null = cd.null_js_x(ne[C.MCOLS].to_numpy(dtype=np.int64), ne.broker.to_numpy(), event_seed(code, D), n_perm)
        rec['JS_S_NULL'] = float(null.mean())
        rec['JS_S_NULLSD'] = float(null.std(ddof=1))
        rec['EJS_S'] = rec['JS_S'] - rec['JS_S_NULL']
        rec['ZJS_S'] = rec['EJS_S'] / rec['JS_S_NULLSD'] if rec['JS_S_NULLSD'] > cd.ZERO_SD else np.nan
    return rec


def qd_snapshot(sel):
    """修正平方距离（第四个指标，有闭式的小样本无偏修正，不做置换）。sel：一个观测的入选研报（每家券商一份，含 C.MCOLS 五列计数）。
    只用因素个数 m_i = Σ_c n_ic ≥ 2 的研报，记 w_ic = n_ic ÷ m_i：
      同份相似度 S_i = Σ_c n_ic (n_ic − 1) ÷ [m_i (m_i − 1)]；跨份相似度 C_ij = Σ_c w_ic w_jc；
      研报对的修正平方距离 D_ij = (S_i + S_j) ÷ 2 − C_ij（多项抽样下是 ½ Σ_c (p_ic − p_jc)² 的无偏估计，可以为负，不截断）；
      QD_S = 全部不重复研报对的 D_ij 的均值，至少 QD_MIN_N 份才有定义（QD_S_B5 只在至少 QD_MIN_N_HIGH 份时有定义）。
    另存 n_qd（参与计算的研报数）、units_mean_qd（这些研报的平均因素个数，n_qd ≥ 1 时有定义）。"""
    M = sel[C.MCOLS].to_numpy(dtype=float) if len(sel) else np.zeros((0, len(C.MCOLS)))
    mi = M.sum(axis=1)
    keep = mi >= QD_MIN_UNITS
    M, mi = M[keep], mi[keep]
    n = len(M)
    rec = dict(n_qd=n, units_mean_qd=float(mi.mean()) if n else np.nan, QD_S=np.nan, QD_S_B5=np.nan)
    if n < QD_MIN_N:
        return rec
    S = (M * (M - 1)).sum(axis=1) / (mi * (mi - 1))
    W = M / mi[:, None]
    i, j = np.triu_indices(n, 1)
    v = float(((S[i] + S[j]) / 2 - (W[i] * W[j]).sum(axis=1)).mean())
    rec['QD_S'] = v
    if n >= QD_MIN_N_HIGH:
        rec['QD_S_B5'] = v
    return rec


def month_qd(stock_sel):
    """乙：上游月度研究主口径（variant == S）的入选研报表 -> 每个 公司 × 月末 一行的 QD_COLS。"""
    rows = [dict(stock_code=c, month=m, **qd_snapshot(g)) for (c, m), g in stock_sel.groupby(['stock_code', 'month'], sort=True)]
    return pd.DataFrame(rows)


def month_js_recheck(stock_sel, stock, xr):
    """用同一张入选研报表按月度研究的 one_snapshot（不置换）重算 JS_S、SD_MEAN_S、n_sel、n_sel_nonempty、units_mean，与上游
    company_month_stock（variant == S）逐格比较，确认用对了表和口径。入选表没有 SD_MEAN_S 用的 D_* 五列，按 report_id 从研报表 xr
    补上（同时核对两表的 m_* 五列相同）。返回核对信息。"""
    s = stock_sel.merge(xr[['report_id'] + C.MCOLS + C.DCOLS], on='report_id', how='left', suffixes=('', '_xr'), validate='m:1')
    m_bad = int(sum((s[c] != s[f'{c}_xr']).sum() for c in C.MCOLS))
    rows = []
    for (c, m), g in s.groupby(['stock_code', 'month'], sort=True):
        r = C.one_snapshot(c, m, g, permute=False)
        rows.append(dict(stock_code=c, month=m, **{k: r.get(k, np.nan) for k in ('JS_S', 'SD_MEAN_S', 'n_sel', 'n_sel_nonempty', 'units_mean')}))
    t = pd.DataFrame(rows)
    up = stock[stock.variant == 'S']
    j = t.merge(up, on=['stock_code', 'month'], how='outer', suffixes=('', '_up'), indicator=True)
    out = dict(n_snapshots_recomputed=len(t), n_snapshots_upstream=len(up), n_matched=int((j._merge == 'both').sum()),
               m_cells_unequal_vs_report_table=m_bad)
    for k in ('JS_S', 'SD_MEAN_S', 'n_sel', 'n_sel_nonempty', 'units_mean'):
        a, b = j[k].astype(float).to_numpy(), j[f'{k}_up'].astype(float).to_numpy()
        out[f'{k}_cells_unequal'] = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
    out['n_js_defined'] = int(t.JS_S.notna().sum())
    return out


def event_indicators(ev, xr, n_perm=cd.B):
    """每个事件、每个窗口变体（EVENT_VARIANTS）的指标（含修正平方距离 QD_COLS），列名加变体后缀；另返回主窗口的入选研报表。"""
    xs = xr.sort_values(C.SEL_SORT, kind='mergesort', na_position='first')
    by = {c[:6]: g for c, g in xs.groupby('stock_code', sort=False)}
    out, sels = [], []
    for eid, c, D in zip(ev.event_id, ev.code, ev.D):
        g = by.get(c)
        rec = {'event_id': eid}
        for suf, w in EVENT_VARIANTS.items():
            sel = select_before(g, D, w) if g is not None else xr.iloc[:0].assign(age=[])
            r = snapshot(c, D, sel, permute=True, n_perm=n_perm)
            rec.update({f'{k}{suf}': r.get(k, np.nan) for k in SNAP_COLS})
            rec.update({f'{k}{suf}': v for k, v in qd_snapshot(sel).items()})
            if suf == '':
                sels.append(sel.assign(event_id=eid))
        out.append(rec)
    t = pd.DataFrame(out)
    for suf in EVENT_VARIANTS:
        for k in ('n_sel', 'n_sel_nonempty', 'n_qd'):
            t[f'{k}{suf}'] = t[f'{k}{suf}'].fillna(0).astype('int64')
    return t, pd.concat(sels, ignore_index=True)


# ---------------------------------------------------------------- 事件口径的预测离散度
def event_afd(ev, codes):
    """主口径 AFD 的时点换成公告日：EPS、目标年度 2024、发布日在 [D − 105 天, D)、每家券商（ORG_CL）最新一条（预测表按
    公司、目标年度、ORG_CL、RPT_DT、CREAT_TM、SEQ 排序后取最后一条）、至少 2 家、|均值| ≥ 0.10 元，AFD = 100 × 样本标准差 ÷ |均值|。
    只算主样本（补充样本不用）。返回 (event_id、AFD_E、N_AFD_E、MEAN_AFD_E、CUT_AFD_E 的表, 预测文件信息)。"""
    e = ev[ev['sample'] == 'main']
    first = (pd.Timestamp(e.D.min()) - pd.Timedelta(days=WINDOW)).to_period('M')
    last = pd.Timestamp(e.D.max()).to_period('M')
    months = [str(p) for p in pd.period_range(first, last, freq='M')]
    est, files = A.load_est(months)
    lg = A.to_long(A.valid_rows(est, codes), 'EPS')
    lg = lg[lg.ty == AFD_YEAR]
    by = {c: g for c, g in lg.groupby('SEC_CD', sort=False)}
    parts = []
    for eid, c, D in zip(e.event_id, e.code, e.D):
        g = by.get(c)
        if g is None:
            continue
        Dt = pd.Timestamp(D)
        s = g[(g.RPT_DT < Dt) & (g.RPT_DT >= Dt - pd.Timedelta(days=WINDOW))]
        last_rows = s.groupby('ORG_CL', sort=False).tail(1)
        if len(last_rows):
            parts.append(last_rows.assign(event_id=eid))
    last_all = pd.concat(parts, ignore_index=True)
    sm = A.summarize(last_all, 'event_id')
    fz = A.finish(sm, A.MIN_AFD_BROKERS, 'eps')
    out = fz.rename(columns={'AFD': 'AFD_E', 'N': 'N_AFD_E', 'MEAN': 'MEAN_AFD_E', 'SDF': 'SDF_AFD_E', 'CUT': 'CUT_AFD_E'}).reset_index()
    return out, files


# ---------------------------------------------------------------- 乙：月度面板
def month_end(m):
    return pd.Period(m, 'M').end_time.strftime('%Y%m%d')


def month_start(m):
    return pd.Period(m, 'M').start_time.strftime('%Y%m%d')


def month_vars(P, mk):
    """P：公司月（code、month）。每行：
      下月（t + 1）：n_next = 有效交易日数；TURN_NEXT = 有效日 成交额 ÷ 总市值 的均值；MONEY_NEXT = 有效日成交额均值；
      当月（t）：n_cur、TURN_CUR 同上；RET_SD_CUR = 当月 traded 日日收益的标准差（ddof = 1，至少 5 个）；
                RET_CUR = 月末当天或之前最后一个 traded 日收盘价 ÷ 上月末当天或之前最后一个 traded 日收盘价 − 1；
      此前 12 个月（t − 11 至 t）：n_prev12、MONEY_PREV12 = 有效日成交额均值。"""
    rows = []
    for c, m in zip(P.code, P.month):
        s = mk.by.get(c)
        rec = {}
        nm, pm, m11 = str(pd.Period(m, 'M') + 1), str(pd.Period(m, 'M') - 1), str(pd.Period(m, 'M') - 11)
        dt = s['date']
        idx = lambda a, b: np.arange(np.searchsorted(dt, a, 'left'), np.searchsorted(dt, b, 'right'))  # noqa: E731
        for tag, mm in (('NEXT', nm), ('CUR', m)):
            k = idx(month_start(mm), month_end(mm))
            kv = k[s['valid'][k]]
            rec[f'n_{tag.lower()}'] = len(kv)
            if len(kv):
                rec[f'TURN_{tag}'] = float((s['money'][kv] / s['mkcap'][kv]).mean())
                rec[f'MONEY_{tag}'] = float(s['money'][kv].mean())
            if tag == 'CUR':
                r = s['ret'][k]
                r = r[np.isfinite(r)]
                if len(r) >= 5:
                    rec['RET_SD_CUR'] = float(r.std(ddof=1))
        k = idx(month_start(m11), month_end(m))
        kv = k[s['valid'][k]]
        rec['n_prev12'] = len(kv)
        if len(kv):
            rec['MONEY_PREV12'] = float(s['money'][kv].mean())
        i1 = int(np.searchsorted(dt, month_end(m), 'right')) - 1
        i0 = int(np.searchsorted(dt, month_end(pm), 'right')) - 1
        if i0 >= 0 and i1 >= 0:
            rec['RET_CUR'] = float(s['close'][i1] / s['close'][i0] - 1)
            rec['ret_cur_from'], rec['ret_cur_to'] = dt[i0], dt[i1]
        rows.append(rec)
    return pd.DataFrame(rows, index=P.index)


# ---------------------------------------------------------------- 回归
def reg(d, y, x, controls, fe, cluster='stock_code', extra_cluster=None, standardize=True, xs_extra=()):
    """y ~ x（在回归样本内标准化）+ controls + 固定效应虚拟变量，按 cluster 聚类（src.ols.fit，CR1，p 用 t(G − 1)，先反复剔除单例）。
    返回 (核心变量一行的 dict, 全部控制变量的行, 回归样本)。dict 另有 r2_within = 1 − SSR ÷ 扣除全部固定效应后的 y 平方和，
    extra_cluster 给出时另报按它聚类的标准误、t、p（同一样本）。"""
    xs = [x] + list(xs_extra)
    rows, s = fit(d, y, xs, list(controls), list(fe), cluster, standardize=standardize, terms=True)
    if not rows:
        return {}, [], None
    core = dict(rows[0])
    tss = float(((s[y] - s[y].mean()) ** 2).sum())
    ssr = (1 - core['r2']) * tss
    if fe:
        z = within(s, [y], list(fe))
        core['r2_within'] = 1 - ssr / float((z ** 2).sum())
    else:
        core['r2_within'] = core['r2']
    core['n_firms'] = int(s.stock_code.nunique())
    if extra_cluster:
        r2, _ = fit(d, y, xs, list(controls), list(fe), extra_cluster, standardize=standardize)
        if r2:
            core.update(se_c2=r2[0]['se'], t_c2=r2[0]['t'], p_c2=r2[0]['p'], n_clusters_c2=r2[0]['n_clusters'])
    return core, rows, s


def mean_test(v, cl1=None, cl2=None):
    """均值、普通 t、按 cl1 / cl2 聚类的 t（对常数项回归，CR1）。"""
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    v = v[ok]
    n = len(v)
    out = dict(n=n, mean=float(v.mean()), sd=float(v.std(ddof=1)), t=float(v.mean() / (v.std(ddof=1) / np.sqrt(n))))
    out['p'] = t_pvalue(out['t'], n - 1)
    X = np.ones((n, 1))
    for tag, cl in (('firm', cl1), ('date', cl2)):
        if cl is not None:
            r = ols(v, X, np.asarray(cl)[ok])
            out[f't_cl_{tag}'] = float(r['b'][0] / r['se_cl'][0])
            out[f'p_cl_{tag}'] = t_pvalue(out[f't_cl_{tag}'], r['G'] - 1)
            out[f'n_cl_{tag}'] = int(r['G'])
    out['share_pos'] = float((v > 0).mean())
    return out


def winsor_by(v, mask, p=0.01):
    """只在 mask 为真的行里按 p、1 − p 缩尾，其余行不变（缺失照旧）。"""
    out = v.copy().astype(float)
    out[mask] = winsor(v[mask], p)
    return out
