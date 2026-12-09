"""每篇研报本身的预测、目标财年、基础样本和同行时滞（从仓库的 src/accuracy/forecasts.py、peers.py 移植，只留本回归要用的部分，
算法和结果与之相同）。全部是原始值，不缩尾。

  本篇预测    预测表（OWN_YEARS 各年文件）里 RPT_ID 转大写后等于 report_id 转大写、SEC_CD 等于研报公司代码的那一行；同一（RPT_ID，
              公司）有多条时按 RPT_DT、CREAT_TM、SEQ 稳定排序取最后一条。给出 ORG_CL（券商编号）和 RPT_YR_T（记为 T）。
  目标财年    窗口 h 的 TY_Hh = T + h（第 h 年预测 PROFIT_Th 的目标财年），逐篇不同：T = 2022 的研报 H1、H2 = FY2023、FY2024，
              T = 2023 的研报 H1、H2 = FY2024、FY2025。
  基础样本    base = 匹配到本篇预测 & 有 H1 的预测值 F_H1 = PROFIT_T1 和 TY_H1 财年的实际值 A_H1 & 研报日早于 TY_H1 年报的公告日
              （YYYYMMDD 字符串比较）。
  同行时滞    只对 base 研报计算。研报 i（公司 f、券商 o、发布日 d）在窗口 h 的同行 = 其他券商（ORG_CL ≠ o）对公司 f、目标财年 TY_Hh
              发布日在 [d − 90, d]（含两端，自然日）内的预测（预测长表口径：同行自己是第几年预测都算），每家券商取窗口内最新的一条。
              PEERLAG_Hh = 各同行 (d − 同行预测发布日) 天数的平均；同行不足 MIN_PEERS = 3 家时缺失。
"""
import numpy as np
import pandas as pd

from . import MIN_PEERS, OWN_YEARS, PEER_BACK


def match_own(reports, est):
    """每篇研报本身的预测行。reports：report_id、code、date；est：data.load_est 的结果（这里只用 OWN_YEARS 的文件）。
    返回 reports 的副本（行序不变），加 ORG_CL、RPT_YR_T、PROFIT_T1..3、matched。"""
    own = est[est.file_year.isin(list(OWN_YEARS))].rename(columns={'RPT_ID': 'RID', 'SEC_CD': 'code'})
    own['RID'] = own.RID.str.upper()
    own = own.sort_values(['RPT_DT', 'CREAT_TM', 'SEQ'], kind='mergesort')
    own = own.drop_duplicates(['RID', 'code'], keep='last')[['RID', 'code', 'ORG_CL', 'RPT_YR_T', 'PROFIT_T1', 'PROFIT_T2', 'PROFIT_T3']]
    d = reports[['report_id', 'code', 'date']].copy()
    d['RID'] = d.report_id.str.upper()
    d = d.merge(own, on=['RID', 'code'], how='left').drop(columns='RID')
    d['matched'] = d.RPT_YR_T.notna()
    return d


def report_forecasts(reports, est, ann, horizons):
    """每篇研报一行（行序同 reports）：本篇预测（match_own）、T（Int64）、各窗口的 TY_Hh、基础样本 base，以及控制变量要用的
    T 年归母净利润 A_T、总资产 TA_T、净资产 EQ_T。ann：data.load_annual 的结果。"""
    d = match_own(reports, est)
    d['T'] = d.RPT_YR_T.astype('Int64')
    lut = {c: ann[c].to_dict() for c in ann.columns}
    get = lambda col, fy: [lut[col].get((c, int(y)), np.nan) if pd.notna(y) else np.nan for c, y in zip(d.code, fy)]  # noqa: E731
    for h in sorted(set(horizons) | {1}):
        d[f'TY_H{h}'] = d['T'] + h
    a1, ann1 = get('A', d.TY_H1), get('ANN', d.TY_H1)
    has_act1 = d.matched & d.PROFIT_T1.notna() & pd.Series(a1, index=d.index).notna()
    d['base'] = has_act1 & (pd.Series(ann1, index=d.index).fillna('') > d.date)
    d['A_T'], d['TA_T'], d['EQ_T'] = get('A', d['T']), get('TA', d['T']), get('EQ', d['T'])
    return d


def day_number(ymd):
    """YYYYMMDD（字符串或整数的数组）-> 自 1970-01-01 起的天数（int64 数组）。"""
    return pd.to_datetime(pd.Series(np.asarray(ymd)).astype(str), format='%Y%m%d').to_numpy().astype('datetime64[D]').astype('int64')


def code_ty_slices(lg):
    """预测长表（已按公司、目标财年、券商、时间排序，索引为 0..n−1）里每个（公司，目标财年）的切片
    {(code, ty): (日期 int 数组 YYYYMMDD, 券商数组, 天数数组)}。"""
    code_a, ty_a = lg.SEC_CD.to_numpy(), lg.ty.to_numpy()
    start = np.flatnonzero(np.r_[True, (code_a[1:] != code_a[:-1]) | (ty_a[1:] != ty_a[:-1])])
    stop = np.r_[start[1:], len(lg)]
    dt, org, dn = lg.RPT_DT.astype(int).to_numpy(), lg.ORG_CL.to_numpy(), day_number(lg.RPT_DT)
    return {(code_a[a], int(ty_a[a])): (dt[a:b], org[a:b], dn[a:b]) for a, b in zip(start, stop)}


def pick_peers(sl, org, day, back=PEER_BACK):
    """sl = (日期 int 数组, 券商数组, 天数数组)；其他券商在 [day − back, day] 内每家最新一条在切片里的位置。"""
    dt, o, _ = sl
    ts = pd.Timestamp(day)
    m = (o != org) & (dt <= int(ts.strftime('%Y%m%d'))) & (dt >= int((ts - pd.Timedelta(days=back)).strftime('%Y%m%d')))
    idx = np.flatnonzero(m)
    if not len(idx):
        return idx
    oo = o[idx]
    return idx[np.r_[oo[1:] != oo[:-1], True]]  # 同一券商的最后一条（切片已按券商、时间排序）


def peer_lag(rep, lg, horizons):
    """rep：base 研报（report_id、code、ORG_CL、date、各窗口的 TY_Hh）；lg：data.to_long 的预测长表。
    返回 rep 每篇一行：report_id、各窗口的 N_PEERS_Hh（同行家数）和 PEERLAG_Hh（同行不足 MIN_PEERS 家时缺失）。"""
    assert lg.index.equals(pd.RangeIndex(len(lg)))
    slices = code_ty_slices(lg)
    days = day_number(rep.date)
    out = rep[['report_id']].copy()
    for h in horizons:
        ns, lags = [], []
        for code, ty, org, day, dn in zip(rep.code, rep[f'TY_H{h}'], rep.ORG_CL, rep.date, days):
            sl = slices.get((code, int(ty))) if pd.notna(ty) else None
            p = pick_peers(sl, org, day) if sl is not None else np.array([], int)
            ns.append(len(p))
            lags.append((dn - sl[2][p]).mean() if len(p) >= MIN_PEERS else np.nan)
        out[f'N_PEERS_H{h}'] = ns
        out[f'PEERLAG_H{h}'] = np.array(lags, float)
    return out
