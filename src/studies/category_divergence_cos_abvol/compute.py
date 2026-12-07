"""category_divergence_cos_abvol 的计算：读上游（abvol 的面板、月度研究的入选研报表），算每个公司月的余弦分歧度；
从日行情算上月异常成交额 AB_PREV（沿用 category_divergence_abvol.compute 的 money_vars / ab，口径见本目录 __init__.py）。

入选研报表用 category_divergence_volume.compute.load_stock_selected 读（variant == S），五列计数列名用 category_divergence_monthly.compute.MCOLS，
门槛用其 MIN_BROKERS / MIN_BROKERS_HIGH（与 JS_S / JS_S_B5 同一规则），都只调用、不修改。"""
import numpy as np
import pandas as pd

from src.studies.category_divergence_abvol import compute as AK
from src.studies.category_divergence_monthly import compute as C
from src.studies.category_divergence_volume import compute as V

UP_PANEL = 'category_divergence_abvol'
UP_SEL = 'category_divergence_monthly'
MIN_N = C.MIN_BROKERS  # 3：至少这么多份图非空研报才有定义（同 JS_S）
MIN_N_HIGH = C.MIN_BROKERS_HIGH  # 5：CD_S_B5（同 JS_S_B5）
CD_COLS = ['n_cd', 'COS_S', 'CD_S', 'CD_S_B5', 'CD_S_SHARE']


def load_upstream(sample, version):
    """返回 (abvol 输出目录, abvol 面板, 入选研报表 variant == S)。"""
    from src.config import study_dir
    up = study_dir(UP_PANEL, sample, version)
    f = up / 'panel.parquet'
    if not f.exists() or not (up / 'reg.csv').exists():
        raise SystemExit(f'缺少上游研究的输出 {f} 或 reg.csv。请先运行 python run.py study {UP_PANEL} --sample {sample} --version {version}')
    P = pd.read_parquet(f)
    if P.duplicated(['stock_code', 'month']).any():
        raise SystemExit(f'上游 {f} 同一公司月有多行')
    sel = V.load_stock_selected(study_dir(UP_SEL, sample, version))
    if not (sel.m == sel[C.MCOLS].sum(axis=1)).all():
        raise SystemExit('stock_selected.parquet 的 m 列不等于五类数量之和')
    return up, P, sel


def mean_pair_cos(M):
    """M：n × 5（n ≥ 2，每行非零）。全部不重复行对的余弦相似度的均值。"""
    U = M / np.linalg.norm(M, axis=1, keepdims=True)
    i, j = np.triu_indices(len(M), 1)
    return float((U[i] * U[j]).sum(axis=1).mean())


def cos_snapshot(sel):
    """一个公司月的入选研报（每家券商一份）-> n_cd（图非空研报数）、COS_S、CD_S、CD_S_B5、CD_S_SHARE（比例版，应与 CD_S 相同）。"""
    ne = sel[sel.m > 0]
    M = ne[C.MCOLS].to_numpy(dtype=float)
    n = len(M)
    rec = dict(n_cd=n, COS_S=np.nan, CD_S=np.nan, CD_S_B5=np.nan, CD_S_SHARE=np.nan)
    if n < MIN_N:
        return rec
    c = mean_pair_cos(M)
    rec.update(COS_S=c, CD_S=1 - c, CD_S_SHARE=1 - mean_pair_cos(M / M.sum(axis=1, keepdims=True)))
    if n >= MIN_N_HIGH:
        rec['CD_S_B5'] = 1 - c
    return rec


def month_cd(sel):
    rows = [dict(stock_code=c, month=m, **cos_snapshot(g)) for (c, m), g in sel.groupby(['stock_code', 'month'], sort=True)]
    return pd.DataFrame(rows, columns=['stock_code', 'month'] + CD_COLS)


PREV_COLS = ['n_PREV', 'MONEY_PREV', 'n_P12LL', 'MONEY_P12LL', 'AB_PREV']


def ab_prev(P, mk):
    """上月异常成交额 AB_PREV（AB_CUR 整体前移一个月）：把每行的月份换成 t−1，调用 abvol 的 money_vars（同一日行情 mk、同一有效日定义），
    取其 CUR 窗口（= 月 t−1）和 P12L 窗口（= t−13 至 t−2），再用 abvol 的 ab 按 AB_CUR 的同一规则：月 t−1 有效日 ≥ 1、分母有效日 ≥ MIN_P12（60）。
    mk = category_divergence_volume.compute.Market。只调用 abvol 的函数、不修改。"""
    Q = pd.DataFrame({'code': P.code.to_numpy(), 'month': [AK.shift(m, -1) for m in P.month]}, index=P.index)
    mv = AK.money_vars(Q, mk)
    out = pd.DataFrame({'n_PREV': mv.n_CUR, 'MONEY_PREV': mv.MONEY_CUR, 'n_P12LL': mv.n_P12L, 'MONEY_P12LL': mv.MONEY_P12L}, index=P.index)
    out['AB_PREV'] = AK.ab(out.MONEY_PREV, out.MONEY_P12LL, (out.n_PREV >= 1) & (out.n_P12LL >= AK.MIN_P12))
    return out[PREV_COLS]
