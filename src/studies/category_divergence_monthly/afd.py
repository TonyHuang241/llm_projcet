"""category_divergence_monthly 的月度分析师盈利预测离散度 AFD（Goulding, Harvey & Kurtović 2026 的口径，沿用 Diether, Malloy &
Scherbina 2002）和各稳健性口径，以及样本研报与预测表的对应诊断（口径见本目录 __init__.py 开头）。

读法和清洗照 src/accuracy/forecasts.py 和 category_divergence/dispersion.py：只读规范文件名 <年>/<年>-<月>.parquet，缺文件就报错，
核对每个文件的 RPT_DT 都在该月内；只留 IS_VLD == 1、SEC_CD 在样本公司里的行；第 k 年预测的目标年度 ty = RPT_YR_T + k；去掉预测值
缺失的；按 LONG_KEYS（公司、目标年度、券商 ORG_CL、RPT_DT、CREAT_TM、SEQ）稳定排序，同一券商取排在最后的一条。
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.accuracy.forecasts import LONG_KEYS
from src.config import EST_DIR

READ_COLS = ['SEQ', 'CREAT_TM', 'IS_VLD', 'RPT_ID', 'SEC_CD', 'ORG_CL', 'RPT_DT', 'RPT_YR_T', 'SHR_CAP_CHG_DT',
             'EPS_T1', 'EPS_T2', 'EPS_T3', 'PROFIT_T1', 'PROFIT_T2', 'PROFIT_T3']
METRIC_COL = {'EPS': 'EPS_T', 'NP': 'PROFIT_T'}
WINDOW_MAIN = 105  # 沿用期：发布日在 (月末 − 105 天, 月末] 内
WINDOW_LONG = 180  # V2
MIN_AFD_BROKERS = 2
CUT = 0.10  # |平均 EPS 预测| < 0.10 元的公司月剔除（论文是 0.10 美元）

# 各口径：名称 -> (中文说明, 设定)。设定的键：metric（EPS / NP）、target（'Y' = 月所在日历年，'Y1' = 尚未公布的当前财年，
# 'Y+1' = 下一年）、window（天数；'flow' = 只用当月发布的）、minb（至少几家券商）、cut（'eps' = |均值| ≥ 0.10；'none' = 只排除
# 均值为 0；'main' = 与主口径剔除同样的公司月）、source（'all' = 预测表全部券商；'same' = 只用进入 JS 计算的样本研报自己的预测）
VARIANTS = {
    'MAIN': ('主口径', dict(metric='EPS', target='Y', window=WINDOW_MAIN, minb=2, cut='eps', source='all')),
    'V1': ('目标年度 = 尚未公布的当前财年', dict(metric='EPS', target='Y1', window=WINDOW_MAIN, minb=2, cut='eps', source='all')),
    'V2': ('沿用期 180 天', dict(metric='EPS', target='Y', window=WINDOW_LONG, minb=2, cut='eps', source='all')),
    'V3': ('流量口径：只用当月发布的预测', dict(metric='EPS', target='Y', window='flow', minb=2, cut='eps', source='all')),
    'V4': ('同批研报：只用进入 JS 计算的样本研报', dict(metric='EPS', target='Y', window='flow', minb=2, cut='eps', source='same')),
    'V5': ('预测对象换成净利润', dict(metric='NP', target='Y', window=WINDOW_MAIN, minb=2, cut='main', source='all')),
    'V6': ('不做 0.10 元的剔除', dict(metric='EPS', target='Y', window=WINDOW_MAIN, minb=2, cut='none', source='all')),
    'V7': ('至少 3 家券商', dict(metric='EPS', target='Y', window=WINDOW_MAIN, minb=3, cut='eps', source='all')),
    'V8': ('目标年度 = 下一年', dict(metric='EPS', target='Y+1', window=WINDOW_MAIN, minb=2, cut='eps', source='all')),
}


# ---------------------------------------------------------------- 读预测表

def months_needed(months, max_window=WINDOW_LONG):
    """各月月末往前 max_window 天覆盖到的全部月份（'YYYY-MM'）。"""
    first = min(pd.Period(m, 'M').end_time.normalize() for m in months) - pd.Timedelta(days=max_window)
    last = max(pd.Period(m, 'M') for m in months)
    return [str(p) for p in pd.period_range(first.to_period('M'), last, freq='M')]


def load_est(months, est_dir=EST_DIR):
    """读这些月份的预测文件的 READ_COLS（不按 IS_VLD 和公司筛，诊断要用全部行）。缺文件就报错；每个文件的 RPT_DT 必须都在该月内。
    返回 (表, 每个文件的行数和日期范围)。RPT_DT 保持为日期时间。"""
    parts, files = [], []
    for ym in sorted(months):
        f = est_dir / ym[:4] / f'{ym}.parquet'
        if not f.exists():
            raise SystemExit(f'预测文件缺失：{f}')
        t = pq.read_table(f, columns=READ_COLS).to_pandas()
        if t.RPT_DT.isna().any() or (t.RPT_DT.dt.strftime('%Y-%m') != ym).any():
            raise SystemExit(f'{f} 里有 RPT_DT 不在 {ym} 的行')
        files.append(dict(month=ym, n_rows=len(t), n_valid=int((t.IS_VLD == 1).sum()), first_date=str(t.RPT_DT.min().date()),
                          last_date=str(t.RPT_DT.max().date())))
        parts.append(t)
    e = pd.concat(parts, ignore_index=True)
    e['RID'] = e.RPT_ID.str.upper()
    return e, files


def valid_rows(est, codes):
    """IS_VLD == 1 且 SEC_CD 在样本公司里的行。"""
    return est[(est.IS_VLD == 1) & est.SEC_CD.isin(set(codes))].copy()


def to_long(v, metric):
    """预测长表（同 forecasts.to_long，换成 metric 的三列）：F、k、ty = RPT_YR_T + k，去掉 F 缺失，按 LONG_KEYS 排序。
    另带 PROFIT（同一行同一 k 的净利润预测，股本口径核对用）和 SHR_CAP_CHG_DT。"""
    keep = ['RPT_ID', 'RID', 'SEC_CD', 'ORG_CL', 'RPT_DT', 'RPT_YR_T', 'CREAT_TM', 'SEQ', 'SHR_CAP_CHG_DT']
    pre = METRIC_COL[metric]
    lg = pd.concat([v[keep + [f'{pre}{k}', f'PROFIT_T{k}']].rename(columns={f'{pre}{k}': 'F', f'PROFIT_T{k}': 'NP'}).assign(k=k)
                    if pre != 'PROFIT_T' else
                    v[keep + [f'{pre}{k}']].rename(columns={f'{pre}{k}': 'F'}).assign(k=k, NP=v[f'{pre}{k}'])
                    for k in (1, 2, 3)], ignore_index=True)
    lg['ty'] = lg.RPT_YR_T + lg.k
    return lg[lg.F.notna()].sort_values(LONG_KEYS, kind='mergesort').reset_index(drop=True)


def month_end(m):
    return pd.Period(m, 'M').end_time.normalize()


# ---------------------------------------------------------------- 目标年度 Y1（V1）

def fy1_targets(v, codes, months):
    """V1 的目标年度 Y1：公司 f、月 t 内发布的有效预测行（IS_VLD == 1，不论有没有 EPS）的 RPT_YR_T + 1 的众数，并列取较大年份；
    月内没有预测时取截至月末最近一篇（按 RPT_DT、CREAT_TM、SEQ 排在最后的一行）的 RPT_YR_T + 1。返回 {(code, month): Y1}
    和来源计数。"""
    v = v.sort_values(['SEC_CD', 'RPT_DT', 'CREAT_TM', 'SEQ'], kind='mergesort')
    v = v.assign(month=v.RPT_DT.dt.strftime('%Y-%m'), y1=v.RPT_YR_T + 1)
    cnt = v.groupby(['SEC_CD', 'month', 'y1']).size().rename('n').reset_index()
    cnt = cnt.sort_values(['SEC_CD', 'month', 'n', 'y1'], kind='mergesort')  # 并列时较大年份排后
    mode = cnt.groupby(['SEC_CD', 'month']).tail(1).set_index(['SEC_CD', 'month']).y1.to_dict()
    by = {c: g for c, g in v.groupby('SEC_CD', sort=False)}
    out, src = {}, {'mode_in_month': 0, 'latest_before': 0, 'none': 0}
    for c in codes:
        g = by.get(c)
        for m in months:
            if (c, m) in mode:
                out[(c, m)] = int(mode[(c, m)])
                src['mode_in_month'] += 1
                continue
            if g is not None:
                h = g[g.RPT_DT <= month_end(m)]
                if len(h):
                    out[(c, m)] = int(h.y1.iloc[-1])
                    src['latest_before'] += 1
                    continue
            src['none'] += 1
    return out, src


# ---------------------------------------------------------------- 计算

def latest_by_broker(lg, m, window, target):
    """月 m：发布日在窗口内（window 为天数：发布日在 (月末 − window 天, 月末] 内；'flow'：发布日在月 m 内）、目标年度符合 target
    （整数，或 {code: 年} 的字典）的预测，每家券商（ORG_CL）只留最新一条。返回 (SEC_CD, ORG_CL) 一行的表。"""
    me = month_end(m)
    if window == 'flow':
        sel = lg[(lg.RPT_DT >= pd.Period(m, 'M').start_time) & (lg.RPT_DT <= me)]
    else:
        sel = lg[(lg.RPT_DT <= me) & (lg.RPT_DT > me - pd.Timedelta(days=window))]
    if isinstance(target, dict):
        want = sel.SEC_CD.map(lambda c: target.get((c, m), -1))
        sel = sel[sel.ty == want]
    else:
        sel = sel[sel.ty == target]
    return sel.groupby(['SEC_CD', 'ORG_CL'], sort=False).tail(1)  # 已按 RPT_DT、CREAT_TM、SEQ 排序：最新一条


def summarize(last, key):
    """每个 key 一组：券商数 N、预测均值 MEAN、样本标准差 SDF（ddof = 1）。"""
    g = last.groupby(key).F
    return pd.DataFrame({'N': g.size(), 'MEAN': g.mean(), 'SDF': g.std(ddof=1)})


def finish(s, minb, cut, ref_mean=None):
    """N、MEAN、SDF -> AFD = 100 × SDF / |MEAN|；cut：'eps'（|MEAN| < 0.10 剔除）、'none'（只排除 MEAN = 0）、'main'（ref_mean
    即主口径的 EPS 均值缺失或 |ref_mean| < 0.10 时剔除）。CUT 列：券商数够、但因门槛被剔除记 1。"""
    n = s.N.fillna(0).astype('int64')
    mean, sd = s.MEAN, s.SDF
    enough = (n >= minb) & mean.notna()
    if cut == 'eps':
        keep = mean.abs() >= CUT
    elif cut == 'none':
        keep = mean != 0
    else:
        keep = (mean != 0) & ref_mean.notna() & (ref_mean.abs() >= CUT)
    with np.errstate(divide='ignore', invalid='ignore'):
        afd = 100 * sd / mean.abs()
    out = pd.DataFrame({'N': n, 'MEAN': mean, 'SDF': sd})
    out['AFD'] = afd.where(enough & keep & np.isfinite(afd))
    out['CUT'] = (enough & ~keep).astype('int64')
    return out


def same_batch_forecasts(x, v):
    """每篇样本研报本身的预测行：按 (RPT_ID 转大写, 6 位代码) 对应到有效预测行（IS_VLD == 1）；同一对应有多行时按
    RPT_DT、CREAT_TM、SEQ 取最后一行（同 forecasts.match_own）。返回研报表（report_id、stock_code、code、month、date、broker、m）
    加上 RPT_YR_T、EPS_T1..3、PROFIT_T1..3、ORG_CL、CREAT_TM、SEQ、n_match（对应到的有效行数）。"""
    own = v.sort_values(['RPT_DT', 'CREAT_TM', 'SEQ'], kind='mergesort').rename(columns={'SEC_CD': 'code'})
    nm = own.groupby(['RID', 'code']).size().rename('n_match')
    own = own.drop_duplicates(['RID', 'code'], keep='last')
    d = x[['report_id', 'stock_code', 'month', 'date', 'broker', 'm']].copy()
    d['code'] = d.stock_code.str[:6]
    d['RID'] = d.report_id.str.upper()
    cols = ['RID', 'code', 'ORG_CL', 'RPT_YR_T', 'CREAT_TM', 'SEQ'] + [f'EPS_T{k}' for k in (1, 2, 3)] + [f'PROFIT_T{k}' for k in (1, 2, 3)]
    d = d.merge(own[cols], on=['RID', 'code'], how='left', validate='m:1')
    d = d.merge(nm.reset_index(), on=['RID', 'code'], how='left', validate='m:1')
    d['n_match'] = d.n_match.fillna(0).astype('int64')
    return d


def own_value(d, year, metric='EPS'):
    """每篇研报本身对目标年度 year 的预测值（k = year − RPT_YR_T ∈ {1, 2, 3}，取 <metric>_Tk；没有就缺失）。"""
    pre = METRIC_COL[metric]
    k = year - d.RPT_YR_T
    out = pd.Series(np.nan, index=d.index)
    for kk in (1, 2, 3):
        sel = k == kk
        out[sel] = d.loc[sel, f'{pre}{kk}']
    return out


def compute_all(x, codes, months, est):
    """全部口径的 AFD：每个 (code, month) 一行（326 家公司 × 12 个月，不论有没有样本研报），列 AFD_<口径>、N_<口径>、MEAN_<口径>、
    SDF_<口径>、CUT_<口径>、Y_<口径>（目标年度）；另有股本口径核对的列。返回 (表, 诊断信息)。"""
    v = valid_rows(est, codes)
    lgs = {m: to_long(v, m) for m in METRIC_COL}
    y1, y1_src = fy1_targets(v, codes, months)
    base = pd.DataFrame([(c, m) for c in sorted(codes) for m in months], columns=['code', 'month'])
    res = {}
    share_rows = []
    for name, (_, s) in VARIANTS.items():
        if s['source'] == 'same':
            continue
        lg = lgs[s['metric']]
        parts, tys = [], []
        for m in months:
            yr = int(m[:4])
            tgt = {'Y': yr, 'Y+1': yr + 1}.get(s['target'], y1)
            last = latest_by_broker(lg, m, s['window'], tgt)
            sm = summarize(last, 'SEC_CD').reset_index().rename(columns={'SEC_CD': 'code'}).assign(month=m)
            parts.append(sm)
            if name == 'MAIN':  # 股本口径核对：同一行同一 k 的净利润 ÷ EPS
                w = last[(last.F != 0) & last.NP.notna()]
                w = w.assign(SHR=w.NP / w.F, month=m)
                share_rows.append(w[['SEC_CD', 'month', 'ORG_CL', 'F', 'NP', 'SHR', 'SHR_CAP_CHG_DT']])
        t = base.merge(pd.concat(parts, ignore_index=True), on=['code', 'month'], how='left', validate='1:1')
        res[name] = t
    # V4：同批研报（当月图非空的样本研报）
    d = same_batch_forecasts(x, v)
    d['F'] = own_value(d, d.month.str[:4].astype(int).to_numpy())
    dd = d[d.F.notna() & (d.m > 0)].sort_values(['code', 'month', 'broker', 'date', 'CREAT_TM', 'SEQ'], kind='mergesort')
    last = dd.groupby(['code', 'month', 'broker'], sort=False).tail(1)
    sm = summarize(last, ['code', 'month']).reset_index()
    res['V4'] = base.merge(sm, on=['code', 'month'], how='left', validate='1:1')

    out = base.copy()
    for name, (_, s) in VARIANTS.items():
        ref = res['MAIN'].MEAN if s['cut'] == 'main' else None
        f = finish(res[name], s['minb'], s['cut'], ref)
        for c in ('AFD', 'N', 'MEAN', 'SDF', 'CUT'):
            out[f'{c}_{name}'] = f[c].to_numpy()
        yrs = out.month.str[:4].astype(int)
        out[f'Y_{name}'] = {'Y': yrs, 'Y+1': yrs + 1}.get(s['target'], pd.Series([y1.get((c, m), np.nan) for c, m in
                                                                                   zip(out.code, out.month)], dtype=float))
    # 股本口径：同一公司月内各券商 净利润 ÷ EPS 的最大值 / 最小值
    sh = pd.concat(share_rows, ignore_index=True)
    g = sh[sh.SHR > 0].groupby(['SEC_CD', 'month'])
    sr = pd.DataFrame({'SHR_N': g.size(), 'SHR_RATIO': g.SHR.max() / g.SHR.min(), 'SHR_MIN_ABS_EPS': g.F.apply(lambda s: s.abs().min()),
                       'SHR_NDATES': g.SHR_CAP_CHG_DT.nunique()}).reset_index().rename(columns={'SEC_CD': 'code'})
    out = out.merge(sr, on=['code', 'month'], how='left', validate='1:1')
    info = dict(fy1_target_source=y1_src, n_share_rows=len(sh), n_share_nonpositive=int((sh.SHR <= 0).sum()))
    return out, d, info


# ---------------------------------------------------------------- 诊断：研报与预测表的对应、券商名与 ORG_CL、股本口径

def match_diagnostics(x, est):
    """每篇样本研报按 (RPT_ID 转大写, 6 位代码) 与预测表（读入的全部月份、全部行）的对应情况。返回 (每篇一行的表, 汇总 dict)。
    状态：matched_valid（有 IS_VLD == 1 的行）、matched_invalid_only（只有无效行）、rid_other_codes_only（RPT_ID 在表里，但对应的
    都是别的股票）、rid_absent（RPT_ID 不在表里）。"""
    r = x[['report_id', 'stock_code', 'date', 'broker', 'm']].copy()
    r['code'] = r.stock_code.str[:6]
    r['RID'] = r.report_id.str.upper()
    n_rid = est.groupby('RID').size()
    n_rid_codes = est.groupby('RID').SEC_CD.nunique()
    pair = est.groupby(['RID', 'SEC_CD']).agg(n_rows=('IS_VLD', 'size'), n_valid=('IS_VLD', lambda s: int((s == 1).sum())),
                                              rpt_dt=('RPT_DT', 'max')).reset_index().rename(columns={'SEC_CD': 'code'})
    r = r.merge(pair, on=['RID', 'code'], how='left', validate='m:1')
    r['n_rows'] = r.n_rows.fillna(0).astype('int64')
    r['n_valid'] = r.n_valid.fillna(0).astype('int64')
    r['rid_rows'] = r.RID.map(n_rid).fillna(0).astype('int64')
    r['rid_codes'] = r.RID.map(n_rid_codes).fillna(0).astype('int64')
    r['status'] = np.select([r.n_valid > 0, r.n_rows > 0, r.rid_rows > 0], ['matched_valid', 'matched_invalid_only',
                                                                             'rid_other_codes_only'], 'rid_absent')
    same_date = r.rpt_dt.dt.strftime('%Y%m%d') == r.date
    info = dict(n_reports=len(r), status=r.status.value_counts().to_dict(),
                n_rid_multi_codes=int((r.rid_codes > 1).sum()),
                n_pair_multi_rows=int((r.n_rows > 1).sum()), n_pair_multi_valid=int((r.n_valid > 1).sum()),
                n_matched_date_differs=int(((r.n_rows > 0) & ~same_date).sum()))
    return r.drop(columns=['RID']), info


def broker_orgcl(d, cm_keys=None):
    """券商名（reports 表的 broker）与预测表的 ORG_CL：在按 (RPT_ID, 代码) 对应到有效行的样本研报上统计。
    d：same_batch_forecasts 的结果，但这里传入全部样本研报（含图为空的）对应后的表。返回 (每个 ORG_CL 一行的表, 每个 broker 一行的表,
    汇总 dict)。“众数券商名”是该 ORG_CL 下篇数最多的 broker（并列取名字排序在前的）。"""
    m = d[d.ORG_CL.notna()].copy()
    m['ORG_CL'] = m.ORG_CL.astype('int64')
    c = m.groupby(['ORG_CL', 'broker']).size().rename('n').reset_index().sort_values(['ORG_CL', 'n', 'broker'],
                                                                                       ascending=[True, False, True])
    top = c.groupby('ORG_CL').head(1).set_index('ORG_CL')
    org = c.groupby('ORG_CL').agg(n_reports=('n', 'sum'), n_broker_names=('broker', 'size')).join(
        top.rename(columns={'broker': 'modal_broker', 'n': 'n_modal'}))
    org['share_modal'] = org.n_modal / org.n_reports
    org['other_names'] = [';'.join(f'{b}:{n}' for b, n in zip(g.broker.iloc[1:], g.n.iloc[1:]))
                          for _, g in c.groupby('ORG_CL', sort=True)]
    c2 = m.groupby(['broker', 'ORG_CL']).size().rename('n').reset_index().sort_values(['broker', 'n', 'ORG_CL'],
                                                                                        ascending=[True, False, True])
    top2 = c2.groupby('broker').head(1).set_index('broker')
    brk = c2.groupby('broker').agg(n_reports=('n', 'sum'), n_orgcl=('ORG_CL', 'size')).join(
        top2.rename(columns={'ORG_CL': 'modal_orgcl', 'n': 'n_modal'}))
    brk['other_orgcl'] = [';'.join(f'{o}:{n}' for o, n in zip(g.ORG_CL.iloc[1:], g.n.iloc[1:])) for _, g in c2.groupby('broker', sort=True)]
    m['modal_broker'] = m.ORG_CL.map(org.modal_broker)
    m['modal_orgcl'] = m.broker.map(brk.modal_orgcl)
    info = dict(n_reports_matched=len(m), n_orgcl=len(org), n_orgcl_multi_names=int((org.n_broker_names > 1).sum()),
                n_broker_names=len(brk), n_broker_multi_orgcl=int((brk.n_orgcl > 1).sum()),
                n_reports_broker_not_modal_of_orgcl=int((m.broker != m.modal_broker).sum()),
                n_reports_orgcl_not_modal_of_broker=int((m.ORG_CL != m.modal_orgcl).sum()))
    return org.reset_index(), brk.reset_index(), info, m


def share_summary(a, keys=None):
    """股本口径核对的汇总：主口径所用的“每家券商最新一条”里，同一行同一 k 的 净利润 ÷ EPS 推出股本，同一公司月内最大值 / 最小值。
    a：compute_all 的表（可先限定到某个样本）。"""
    s = a[a.SHR_N >= 2]
    r = s.SHR_RATIO - 1
    big = s[s.SHR_MIN_ABS_EPS >= 0.5]
    rb = big.SHR_RATIO - 1
    rows = []
    for name, rr, ss in (('all', r, s), ('min_abs_eps_ge_0.5', rb, big)):
        rows.append(dict(subset=name, n_company_months=len(ss), median_ratio_minus1=rr.median(), p90=rr.quantile(0.9),
                         p99=rr.quantile(0.99), max=rr.max(), share_le_0p5pct=float((rr <= 0.005).mean()),
                         share_le_1pct=float((rr <= 0.01).mean()), share_le_5pct=float((rr <= 0.05).mean()),
                         share_gt_10pct=float((rr > 0.10).mean()), share_multi_shr_dates=float((ss.SHR_NDATES > 1).mean())))
    return pd.DataFrame(rows)


def same_snapshot(sel, nonempty_only=False):
    """存量口径的 AFD_SAME_S：sel 是 compute.select_latest 的入选研报（每个公司月每家券商一份，带本篇对目标年度的 EPS 预测 F，
    目标年度 = 研报年份 = 月末所在年 2024）。每个公司月用入选研报自己的 F（没有 F 的券商不参与，不回头找更早的研报），至少 2 家，
    |均值| ≥ 0.10 元，AFD = 100 × 样本标准差 ÷ |均值|。nonempty_only=True（稳健性 R8）时只用图非空的入选研报。
    返回 (stock_code, month) 一行：N、MEAN、SDF、AFD、CUT。"""
    s = sel[sel.F.notna()]
    if nonempty_only:
        s = s[s.m > 0]
    sm = s.groupby(['stock_code', 'month']).F.agg(N='size', MEAN='mean', SDF=lambda v: v.std(ddof=1))
    return finish(sm, MIN_AFD_BROKERS, 'eps').reset_index()
