"""category_divergence_monthly 的分歧度：公司 × 自然月的 JS_X / JS_ALL / JS_POOL、置换得到的 EJS_X、稳健性 JS_X_B2 / JS_X_B5、
framework_divergence 口径的 SD_MEAN、大类构成和月末总市值（口径见本目录 __init__.py 开头）。

每篇研报的 m_ic 直接用 category_divergence.compute.report_counts（与季度版同一个函数、同一张表），JS 散度、置换函数也直接 import
它的；这里只把分期换成自然月、把券商数门槛做成参数。"""
import numpy as np
import pandas as pd

from src.studies.category_divergence import compute as cd

SUFFIXES = cd.SUFFIXES  # REV、COST、EXP、EARN、VAL
K = cd.K
MCOLS = [f'm_{s}' for s in SUFFIXES]
DCOLS = [f'D_{s}' for s in SUFFIXES]
MIN_BROKERS = cd.MIN_BROKERS  # 3：主口径，与季度版相同
MIN_BROKERS_LOW = 2  # 稳健性 JS_X_B2
MIN_BROKERS_HIGH = cd.MIN_BROKERS_ROBUST  # 5：稳健性 JS_X_B5
B = cd.B  # 置换次数 500
SEED = cd.SEED  # 20241231
FREQ_ID_MONTH = 3  # 种子里的版本编号：季度版的 half = 1、quarter = 2 之后，月度记 3
ZERO_SD = cd.ZERO_SD
SD_MIN_N = 2  # SD 至少 2 篇研报才有定义（framework_divergence 的 MIN_N）
ROUND = 12  # SD 四舍五入到 12 位（framework_divergence 的 ROUND）

COLS = (['n_reports', 'n_nonempty', 'n_brokers', 'n_pairs_x', 'n_pairs_all', 'n_broker_pairs', 'units_total', 'units_mean',
         'units_median'] + [f'SHARE_{s}' for s in SUFFIXES]
        + ['ENT_POOL', 'JS_X', 'JS_ALL', 'JS_POOL', 'JS_X_NULL', 'JS_X_NULLSD', 'EJS_X', 'ZJS_X', 'JS_X_B2', 'JS_X_B5'])


def month_label(dates):
    """YYYYMMDD -> 'YYYY-MM'；不是 8 位日期就报错。"""
    d = dates.astype(str)
    mon = pd.to_numeric(d.str[4:6], errors='coerce')
    ok = d.str.fullmatch(r'\d{8}').fillna(False).astype(bool) & mon.between(1, 12)
    if not ok.all():
        raise SystemExit(f'reports 表的 date 有不是 YYYYMMDD 的值，例如：{d[~ok].head(5).tolist()}')
    return d.str[:4] + '-' + d.str[4:6]


def month_seed(code, month):
    """公司月的稳定随机数种子（与遍历顺序无关）：[SEED, 3, 6 位代码, 年, 月]。"""
    return [SEED, FREQ_ID_MONTH, int(code[:6]), int(month[:4]), int(month[5:7])]


def one_month(code, month, g, n_perm=B):
    """一个公司月（g：该月全部研报，含图为空的）-> 一行指标。JS 在至少 2 家券商时就算（给 JS_X_B2 用），JS_X / JS_ALL / JS_POOL /
    置换类指标只在至少 MIN_BROKERS 家时保留。"""
    ne = g[g.m > 0]
    n_ne = len(ne)
    rec = dict(n_reports=len(g), n_nonempty=n_ne, n_brokers=int(ne.broker.nunique()))
    M = ne[MCOLS].to_numpy(dtype=np.int64)
    br = ne.broker.to_numpy()
    if n_ne:
        mi = M.sum(axis=1)
        rec.update(units_total=int(mi.sum()), units_mean=float(mi.mean()), units_median=float(np.median(mi)))
        tot = M.sum(axis=0) / mi.sum()
        rec.update({f'SHARE_{s}': float(v) for s, v in zip(SUFFIXES, tot)})
        rec['ENT_POOL'] = float(cd.entropy2(tot))
    i, j, cross = cd.pair_index(br)
    nb = rec['n_brokers']
    rec.update(n_pairs_x=int(cross.sum()), n_pairs_all=len(i), n_broker_pairs=nb * (nb - 1) // 2)
    if nb < MIN_BROKERS_LOW:
        return rec
    W = M / M.sum(axis=1, keepdims=True)
    H = cd.entropy2(W)
    v = cd.js(W[i], W[j], H[i], H[j])
    jsx = float(v[cross].mean())
    rec['JS_X_B2'] = jsx
    if nb >= MIN_BROKERS_HIGH:
        rec['JS_X_B5'] = jsx
    if nb < MIN_BROKERS:
        return rec
    rec['JS_X'] = jsx
    rec['JS_ALL'] = float(v.mean())
    pool = ne.groupby('broker', sort=True)[MCOLS].sum().to_numpy(dtype=float)
    pool = pool / pool.sum(axis=1, keepdims=True)
    bi, bj = np.triu_indices(len(pool), 1)
    rec['JS_POOL'] = float(cd.js(pool[bi], pool[bj]).mean())
    null = cd.null_js_x(M, br, month_seed(code, month), n_perm)
    rec['JS_X_NULL'] = float(null.mean())
    rec['JS_X_NULLSD'] = float(null.std(ddof=1))
    rec['EJS_X'] = rec['JS_X'] - rec['JS_X_NULL']
    rec['ZJS_X'] = rec['EJS_X'] / rec['JS_X_NULLSD'] if rec['JS_X_NULLSD'] > ZERO_SD else np.nan
    return rec


def sd_indicators(x):
    """framework_divergence 口径的 0/1 标准差，按公司月：全部研报（图为空的五类都记 0）的 D_c，SD_c = sqrt(k(n−k)/(n(n−1)))
    （= ddof = 1 的样本标准差），n ≥ 2 有定义；SD_MEAN 用四舍五入前的五个值求平均再四舍五入到 12 位，五个 SD 也四舍五入到 12 位
    （同 framework_divergence.compute.indicators；它的 period_label 不支持月度，这里按同样的公式另写），并与 pandas std 核对。"""
    g = x.groupby(['stock_code', 'month'], sort=True)
    out = g.size().rename('n_reports').reset_index()
    k = g[DCOLS].sum().reset_index(drop=True)
    n = out.n_reports.to_numpy(dtype=float)
    for s in SUFFIXES:
        out[f'P_{s}'] = k[f'D_{s}'].to_numpy() / n
    for s in SUFFIXES:
        kk = k[f'D_{s}'].to_numpy(dtype=float)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[f'SD_{s}'] = np.where(n >= SD_MIN_N, np.sqrt(kk * (n - kk) / (n * (n - 1))), np.nan)
    sd5 = [f'SD_{s}' for s in SUFFIXES]
    out['SD_MEAN'] = out[sd5].mean(axis=1, skipna=False).round(ROUND)
    chk = g[DCOLS].std(ddof=1).reset_index(drop=True)
    for s in SUFFIXES:
        if not np.allclose(out[f'SD_{s}'], chk[f'D_{s}'], atol=1e-12, equal_nan=True):
            raise SystemExit(f'月度 SD_{s} 与 pandas std 不一致')
        out[f'SD_{s}'] = out[f'SD_{s}'].round(ROUND)
    return out


def month_end_mkcap(cm, end='20241231'):
    """月末总市值：controls.load_daily 的日行情（traded = 未停牌且有收盘价和总市值），取月末当天或之前最后一个 traded 日的
    mkcap（月内没有交易时沿用之前最近的一个，取价日记在 mkcap_date）。cm 要有 code（6 位）和 month 两列。"""
    from src.accuracy.controls import load_daily
    start = str(int(cm.month.min()[:4]) - 1) + '1201'
    d = load_daily(start, end)
    d = d[d.traded][['code', 'date', 'mkcap']]
    by = {c: (g.date.to_numpy(), g.mkcap.to_numpy()) for c, g in d.groupby('code', sort=False)}
    mk, md = [], []
    for code6, m in zip(cm.code, cm.month):
        me = (pd.Period(m, 'M').end_time).strftime('%Y%m%d')
        dt, v = by.get(code6, (np.array([], dtype=object),) * 2)
        i = np.searchsorted(dt, me, 'right') - 1
        mk.append(v[i] if i >= 0 else np.nan)
        md.append(dt[i] if i >= 0 else None)
    return np.array(mk, dtype=float), md


def indicators(x, n_perm=B):
    """x：report_counts 的表（每篇研报一行）。每个公司月一行（含只有图为空研报的公司月）：stock_code、company、month 和 COLS，
    再加 P_*、SD_*、SD_MEAN 和月末总市值。"""
    x = x.assign(month=month_label(x.date))
    rows = []
    for (code, m), g in x.groupby(['stock_code', 'month'], sort=True):
        rows.append(dict(stock_code=code, company=g.company.iloc[0], month=m, **one_month(code, m, g, n_perm)))
    out = pd.DataFrame(rows).reindex(columns=['stock_code', 'company', 'month'] + COLS)
    for c in ('n_reports', 'n_nonempty', 'n_brokers', 'n_pairs_x', 'n_pairs_all', 'n_broker_pairs'):
        out[c] = out[c].astype('int64')
    out['units_total'] = out.units_total.astype('Int64')
    sd = sd_indicators(x)
    chk = out[['stock_code', 'month', 'n_reports']].merge(sd[['stock_code', 'month', 'n_reports']], on=['stock_code', 'month'],
                                                          how='outer', validate='1:1', suffixes=('', '_sd'))
    if chk.isna().any().any() or not (chk.n_reports == chk.n_reports_sd).all():
        raise SystemExit('公司月与 SD 表对不上')
    out = out.merge(sd.drop(columns=['n_reports']), on=['stock_code', 'month'], how='left', validate='1:1')
    out.insert(3, 'code', out.stock_code.str[:6])
    return out, x


# ---------------------------------------------------------------- 存量口径（主口径）

FREQ_ID_STOCK = 4  # 存量口径置换种子里的版本编号
WINDOW_STOCK = 105  # 主口径：研报日期在 (月末 − 105 天, 月末]
STOCK_VARIANTS = {  # 名称 -> (窗口天数，None = 不设上限（样本从 2024-01-01 起）, 是否只在图非空的研报里取最新一份, 是否做置换)
    'S': (WINDOW_STOCK, False, True),
    'S_R1': (WINDOW_STOCK, True, False),
    'S_R2': (180, False, False),
    'S_R3': (None, False, False),
}
SEL_SORT = ['stock_code', 'broker', 'date', 'CREAT_TM', 'SEQ', 'report_id']  # 同一券商取排在最后的一份


def stock_seed(code, month):
    return [SEED, FREQ_ID_STOCK, int(code[:6]), int(month[:4]), int(month[5:7])]


def select_latest(xr, months, window, nonempty_only=False):
    """存量口径的选研报：每个月末 t、每家公司、每家券商（reports 表的 broker），在研报日期落在 (月末 − window 天, 月末] 内（window
    为 None 时为 (−∞, 月末]）的样本研报中取最新的一份；同一券商同一天有多篇时依次按预测表的 CREAT_TM、SEQ（对应不到预测表的
    研报这两项为空，排在最前）、report_id 取排在最后的一份。nonempty_only=True（稳健性 R1）时只在图非空的研报里取。
    xr：每篇研报一行（report_counts 的表加上 CREAT_TM、SEQ、F 等）。返回入选研报表（加 month、age = 月末 − 研报日期的天数）。"""
    base = xr[xr.m > 0] if nonempty_only else xr
    base = base.sort_values(SEL_SORT, kind='mergesort', na_position='first')
    dts = pd.to_datetime(base.date, format='%Y%m%d')
    parts = []
    for m in months:
        me = pd.Period(m, 'M').end_time.normalize()
        ok = dts <= me
        if window is not None:
            ok &= dts > me - pd.Timedelta(days=window)
        sel = base[ok].groupby(['stock_code', 'broker'], sort=False).tail(1)
        parts.append(sel.assign(month=m, age=(me - pd.to_datetime(sel.date, format='%Y%m%d')).dt.days))
    return pd.concat(parts, ignore_index=True)


STOCK_COLS = (['n_sel', 'n_sel_nonempty', 'n_new', 'has_new', 'AGE_MEAN', 'AGE_MAX', 'units_mean'] + [f'SHARE_{s}' for s in SUFFIXES]
              + ['ENT_POOL', 'JS_S', 'JS_S_NULL', 'JS_S_NULLSD', 'EJS_S', 'ZJS_S', 'JS_S_B2', 'JS_S_B5'] + ['SD_MEAN_S'])


def one_snapshot(code, month, g, permute, n_perm=B):
    """一个公司月快照（g：入选研报，每家券商一份）-> 一行。JS_S 用其中图非空的研报，券商两两之间（每家只有一篇，所以就是全部研报对）；
    至少 MIN_BROKERS 家时有定义（另存 JS_S_B2、JS_S_B5）。SD_MEAN_S 用全部入选研报（图为空记 0），至少 2 篇。"""
    ne = g[g.m > 0]
    rec = dict(n_sel=len(g), n_sel_nonempty=len(ne), n_new=int((g.date.str[:6] == month.replace('-', '')).sum()),
               AGE_MEAN=float(g.age.mean()), AGE_MAX=int(g.age.max()))
    rec['has_new'] = int(rec['n_new'] > 0)
    if len(g) >= SD_MIN_N:
        D = g[DCOLS].to_numpy(dtype=float)
        rec['SD_MEAN_S'] = round(float(D.std(axis=0, ddof=1).mean()), ROUND)
    if len(ne):
        M = ne[MCOLS].to_numpy(dtype=np.int64)
        mi = M.sum(axis=1)
        rec['units_mean'] = float(mi.mean())
        tot = M.sum(axis=0) / mi.sum()
        rec.update({f'SHARE_{s}': float(v) for s, v in zip(SUFFIXES, tot)})
        rec['ENT_POOL'] = float(cd.entropy2(tot))
    nb = len(ne)
    if nb < MIN_BROKERS_LOW:
        return rec
    W = M / mi[:, None]
    H = cd.entropy2(W)
    i, j = np.triu_indices(nb, 1)
    v = float(cd.js(W[i], W[j], H[i], H[j]).mean())
    rec['JS_S_B2'] = v
    if nb >= MIN_BROKERS_HIGH:
        rec['JS_S_B5'] = v
    if nb < MIN_BROKERS:
        return rec
    rec['JS_S'] = v
    if permute:
        null = cd.null_js_x(M, ne.broker.to_numpy(), stock_seed(code, month), n_perm)
        rec['JS_S_NULL'] = float(null.mean())
        rec['JS_S_NULLSD'] = float(null.std(ddof=1))
        rec['EJS_S'] = v - rec['JS_S_NULL']
        rec['ZJS_S'] = rec['EJS_S'] / rec['JS_S_NULLSD'] if rec['JS_S_NULLSD'] > ZERO_SD else np.nan
    return rec


def stock_indicators(xr, months, n_perm=B):
    """全部存量口径变体（STOCK_VARIANTS）的公司月快照表：每个 变体 × 公司 × 月末 一行（窗口内至少有一份样本研报的公司月），
    列 variant、stock_code、code、company、month 和 STOCK_COLS，另有 n_sel_empty（入选研报中图为空的篇数）。返回 (快照表, 入选研报表)。"""
    rows, sels = [], []
    for name, (window, ne_only, permute) in STOCK_VARIANTS.items():
        sel = select_latest(xr, months, window, ne_only)
        if sel.duplicated(['stock_code', 'month', 'broker']).any():
            raise SystemExit(f'{name}：同一公司月同一券商入选了不止一份研报')
        sels.append(sel.assign(variant=name))
        for (code, m), g in sel.groupby(['stock_code', 'month'], sort=True):
            rows.append(dict(variant=name, stock_code=code, company=g.company.iloc[0], month=m,
                             **one_snapshot(code, m, g, permute, n_perm)))
    out = pd.DataFrame(rows).reindex(columns=['variant', 'stock_code', 'company', 'month'] + STOCK_COLS)
    out.insert(2, 'code', out.stock_code.str[:6])
    out['n_sel_empty'] = out.n_sel - out.n_sel_nonempty
    js_all = out[['JS_S', 'JS_S_B2', 'JS_S_NULL']].stack()
    if js_all.min() < -1e-12 or js_all.max() > 1 + 1e-12:
        raise SystemExit(f'JS_S 超出 [0, 1]：{js_all.min()}、{js_all.max()}')
    return out, pd.concat(sels, ignore_index=True)


def check_against_quarterly(cm, x, sample, version):
    """一致性核对：(1) 各月研报数之和 = 样本研报数；(2) 月度的 m_ic 与季度版是同一张表——把月度的研报数、非空研报数、因素单位数和
    各类单位数按季度加总，与 category_divergence 输出的季度版 company_period.parquet 逐行比较（季度版的 SHARE_* 由单位数还原）。
    输出不存在时只做 (1)。返回核对结果 dict。"""
    from src.config import study_dir
    info = dict(sum_month_reports=int(cm.n_reports.sum()), n_reports=len(x),
                sum_month_reports_equals_n_reports=bool(int(cm.n_reports.sum()) == len(x)))
    if not info['sum_month_reports_equals_n_reports']:
        raise SystemExit(f'各月研报数之和 {cm.n_reports.sum()} ≠ 样本研报数 {len(x)}')
    path = study_dir('category_divergence', sample, version) / 'company_period.parquet'
    if not path.exists():
        info['quarterly_check'] = f'没有 {path}，未核对'
        return info
    q = pd.read_parquet(path)
    q = q[q.freq == 'quarter']
    units = x.assign(quarter=x.date.str[:4] + 'Q' + ((x.date.str[4:6].astype(int) - 1) // 3 + 1).astype(str))
    agg = units.groupby(['stock_code', 'quarter']).agg(n_reports=('report_id', 'size'), n_nonempty=('m', lambda s: int((s > 0).sum())),
                                                        units_total=('m', 'sum'), **{c: (c, 'sum') for c in MCOLS}).reset_index()
    # 月度表加总（不经过每篇研报）：研报数、非空数、单位数、各类单位数（= SHARE × units_total）
    cmq = cm.assign(quarter=cm.month.str[:4] + 'Q' + ((cm.month.str[5:7].astype(int) - 1) // 3 + 1).astype(str))
    for s in SUFFIXES:
        cmq[f'u_{s}'] = (cmq[f'SHARE_{s}'] * cmq.units_total.astype(float)).fillna(0)
    a2 = cmq.groupby(['stock_code', 'quarter']).agg(n_reports=('n_reports', 'sum'), n_nonempty=('n_nonempty', 'sum'),
                                                    units_total=('units_total', 'sum'),
                                                    **{f'u_{s}': (f'u_{s}', 'sum') for s in SUFFIXES}).reset_index()
    m = q[['stock_code', 'period', 'n_reports', 'n_nonempty', 'units_total'] + [f'SHARE_{s}' for s in SUFFIXES]].merge(
        a2, left_on=['stock_code', 'period'], right_on=['stock_code', 'quarter'], how='outer', suffixes=('_q', '_m'),
        validate='1:1', indicator=True)
    ok_rows = (m._merge == 'both').all()
    same_counts = ok_rows and (m.n_reports_q == m.n_reports_m).all() and (m.n_nonempty_q == m.n_nonempty_m).all() and \
        (m.units_total_q.fillna(0).astype(int) == m.units_total_m.fillna(0).astype(int)).all()
    share_diff = 0.0
    for s in SUFFIXES:
        uq = (m[f'SHARE_{s}'] * m.units_total_q.astype(float)).fillna(0)
        share_diff = max(share_diff, float((uq - m[f'u_{s}']).abs().max()))
    a3 = agg.merge(q[['stock_code', 'period', 'units_total']], left_on=['stock_code', 'quarter'], right_on=['stock_code', 'period'])
    info.update(quarterly_rows=len(q), quarterly_rows_matched=bool(ok_rows), quarterly_counts_equal=bool(same_counts),
                quarterly_category_units_max_abs_diff=share_diff,
                quarterly_units_from_reports_equal=bool((a3.units_total_x.astype(int) == a3.units_total_y.fillna(0).astype(int)).all()))
    if not (ok_rows and same_counts and share_diff < 1e-6 and info['quarterly_units_from_reports_equal']):
        raise SystemExit(f'月度与季度版的计数对不上：{info}')
    return info


def build(sample, version, n_perm=B):
    """返回 (公司月表, 每篇研报的计数表（带 month）, manifest 用的信息)。"""
    x, info = cd.report_counts(sample, version)
    cm, x = indicators(x, n_perm)
    js_all = cm[['JS_X', 'JS_ALL', 'JS_POOL', 'JS_X_NULL', 'JS_X_B2']].stack()
    if js_all.min() < -1e-12 or js_all.max() > 1 + 1e-12:
        raise SystemExit(f'JS 超出 [0, 1]：{js_all.min()}、{js_all.max()}')
    info.update(n_reports=len(x), n_nonempty=int((x.m > 0).sum()), n_companies=int(x.stock_code.nunique()),
                report_dates=[str(x.date.min()), str(x.date.max())],
                n_zero_null_sd=int((cm.JS_X.notna() & cm.ZJS_X.isna()).sum()))
    info['consistency'] = check_against_quarterly(cm, x, sample, version)
    return cm, x, info
