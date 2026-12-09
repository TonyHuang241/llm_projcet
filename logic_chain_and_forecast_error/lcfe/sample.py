"""第一步：研究范围、回归样本、被解释变量、缩尾和换单位。每次运行都从原始数据重新计算，只在内存里交给 regress，不写文件。

口径同仓库的旧研究 src/studies/category_accuracy（sample.py）及其上游 src/accuracy、src/studies/forecast_accuracy：
  研究范围    reports.parquet 的全部研报（17748 篇），包括没有抽出任何边的研报（“没有逻辑链 = 0”本身就是比较对象）。
              broker_g：在研究范围内按 broker 计数，不少于 MIN_BROKER = 5 篇的用券商名，否则记“其他”。
  回归样本    研究范围里基础样本 base 为真的研报（定义见 forecasts.py；17718 篇），行序同 reports.parquet（按 report_id 排序）。
  被解释变量  窗口 h 的 PMED180_NP_Hh = (|A − F| − M180) / M180：取预测误差文件里 report_id（大写）相同、sec == 本研报公司代码、
              metric = PROFIT、horizon = h 的那一行；M180 = 0 或缺失、error_status 非空时缺失。越大越不准确。
  缩尾        在回归样本内按 1% / 99% 分位（各列各自缩尾，只用该列的非缺失值求分位数）：PMED180_NP_Hh、PEERLAG_Hh、六个控制变量
              和五个影响因素个数 N_c（在整个回归样本上缩尾，含 N_c = 0 的研报）；MOM、VOL、ROA_T 先缩尾、再乘 100（换成 %）。D_c 是 0/1，
              不缩尾。列 <变量>_RAW 是缩尾前的值（控制变量已换成 %）。
"""
import time

import numpy as np
import pandas as pd

from . import CTRL, DV, MIN_BROKER, NV, PCT, WINSOR, hv, yname
from . import controls, data, forecasts
from .ols import winsor


def scope(cfg):
    """研究范围（每篇研报一行，行序同 reports.parquet）：研报表的列、broker_g、五个 N_c（整数）和 D_c（bool）、本篇预测（ORG_CL、RPT_YR_T）、
    各窗口的 TY_Hh、base，base 研报的 PEERLAG_Hh 和全部研报的六个控制变量原始值（小数）。"""
    t0 = time.perf_counter()
    R = data.load_reports(cfg)
    bc = R.broker.value_counts()
    R['broker_g'] = np.where(R.broker.map(bc) >= MIN_BROKER, R.broker, '其他')
    codes = sorted(set(R.code))
    est = data.load_est(cfg, codes)
    lg = data.to_long(est)
    ann = data.load_annual(cfg, codes)
    print(f'  研报 {len(R)} 篇、{len(codes)} 家公司；预测表 {len(est)} 行（预测长表 {len(lg)} 行），年报 {len(ann)} 行'
          f'（{time.perf_counter() - t0:.1f} 秒）')

    F = forecasts.report_forecasts(R[['report_id', 'code', 'date']], est, ann, cfg.horizons)
    b = F[F.base].reset_index(drop=True)  # base 研报（行序同 R）
    pl = forecasts.peer_lag(b, lg, cfg.horizons)
    ctl = controls.controls_at(cfg, F.assign(key=F.report_id)[['key', 'code', 'date', 'A_T', 'TA_T', 'EQ_T']])
    ctl = ctl.rename(columns={'key': 'report_id'})
    cats = data.load_categories(cfg, R.report_id)
    tys = [hv('TY', h) for h in cfg.horizons]
    S = (R.merge(F[['report_id', 'ORG_CL', 'RPT_YR_T', 'base'] + tys], on='report_id', how='left', validate='1:1')
         .merge(pl[['report_id'] + [hv('PEERLAG', h) for h in cfg.horizons]], on='report_id', how='left', validate='1:1')
         .merge(ctl, on='report_id', how='left', validate='1:1')
         .merge(cats, on='report_id', how='left', validate='1:1'))
    assert (S.report_id.to_numpy() == R.report_id.to_numpy()).all() and S[DV + NV].notna().all().all()
    S['base'] = S.base.astype(bool)
    print(f'  匹配到本篇预测 {int(F.matched.sum())} 篇，基础样本 {int(S.base.sum())} 篇（{time.perf_counter() - t0:.1f} 秒）')
    return S


def y_columns(cfg, D):
    """D（列 report_id、code）每篇一行：各窗口的 PMED180_NP_Hh（未缩尾），行序同 D。"""
    rows = data.read_errors(cfg, set(D.report_id))
    keys = D[['report_id', 'code']].assign(report_id=D.report_id.str.upper())
    m = rows.merge(keys, on='report_id', how='inner')
    m = m[(m.sec == m.code) & (m.metric == 'PROFIT')]  # 一篇研报覆盖多家公司时文件可能取了另一家，此时记缺失
    m = m.assign(Y=data.pmed180(m))
    out = pd.DataFrame(index=D.index)
    key = D.report_id.str.upper()
    for h in cfg.horizons:
        s = m[m.horizon == h].set_index('report_id').Y
        out[yname(h)] = key.map(s).astype(float).to_numpy()
    return out


def report_sample(cfg, S):
    """回归样本（base 研报，行序同 S）：被解释变量、PEERLAG、控制变量、N_c 各自缩尾（<变量>_RAW 为缩尾前），D_c 存成 0/1 浮点数。"""
    D = S[S.base].reset_index(drop=True)
    D = pd.concat([D, y_columns(cfg, D)], axis=1)
    ys, lags = [yname(h) for h in cfg.horizons], [hv('PEERLAG', h) for h in cfg.horizons]
    new = {}
    for c in ys + lags + NV:
        new[c + '_RAW'] = D[c]
        new[c] = winsor(D[c], WINSOR)
    for c in CTRL:  # 先缩尾，再换成 %
        scale = 100 if c in PCT else 1
        new[c + '_RAW'] = D[c] * scale
        new[c] = winsor(D[c], WINSOR) * scale
    for d in DV:
        new[d] = D[d].astype(float)
    D = pd.concat([D.drop(columns=[c for c in new if c in D.columns]), pd.DataFrame(new)], axis=1)
    cols = (['report_id', 'stock_code', 'code', 'date', 'broker', 'broker_g', 'n_edges', 'ORG_CL', 'RPT_YR_T']
            + [hv('TY', h) for h in cfg.horizons] + [c for v in ys + lags + CTRL + NV for c in (v + '_RAW', v)] + DV)
    return D[cols]


def build(cfg):
    """从原始数据算出回归样本 D（每篇研报一行），返回 D；不写文件。"""
    S = scope(cfg)
    D = report_sample(cfg, S)
    ny = ', '.join(f'{yname(h)} 非缺失 {int(D[yname(h)].notna().sum())} 篇' for h in cfg.horizons)
    print(f'  研究范围 {len(S)} 篇（图非空 {int((S.n_edges > 0).sum())} 篇），回归样本 {len(D)} 篇（{ny}）')
    print('  回归样本内 N_c 的缩尾区间和取 0 的占比：'
          + '，'.join(f'{n} [{D[n].min():g}, {D[n].max():g}] {(D[n + "_RAW"] == 0).mean():.1%}' for n in NV))
    return D
