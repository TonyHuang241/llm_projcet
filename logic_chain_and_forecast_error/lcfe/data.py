"""读原始数据（都在 config.json 的 data_root 下，只读）。

研报      cn_analyst_reports_logic_chain/reports.parquet 的全部 17748 篇（含没有抽出任何边的研报）：report_id、stock_code、date、
          broker、n_edges；公司代码 code = stock_code 前 6 位。表按 report_id 排序，后面各步都保持这个行序。
五类逻辑链  edges.parquet 的每条边证据（数据集只往回找一层，边全是第 0 层；effect 是财务种子词，effect_category 是它的大类）。
          每篇研报、每个大类 c 的影响因素个数 N_c（即 n_factors）= 连到这一类财务词的不同影响因素（cause）个数，没有这一类逻辑链时
          为 0；D_c = 1{N_c ≥ 1}。
          同仓库 src/studies/category_describe/describe.py 的 compute（它读的 v3 库就是这个数据集的来源，只用 layer = 0 的边，
          category 取 effect 在同篇 nodes 里的种子词大类）；这里按同样的办法用 nodes 核对 effect_category。
预测表    cn_analyst_reports_forecasts/EST_COMP_TN/<年>/<年>-<月>.parquet（只读规范文件名），IS_VLD == 1、SEC_CD 在研报公司里的行。
年报      cn_financial_data/financial_data.parquet 里 report_date = <财年>1231 的行：归母净利润 A（np_parent_company_owners_ttm）、
          公告日 ANN（date）、总资产 TA、净资产 EQ = 总资产 − 总负债；同一（公司，report_date）有多行时取最后一行。
日行情    cn_market_data/daily_stock_data.parquet，只留沪深 A 股（代码 0、3、6 开头）。
预测误差  cn_analyst_reports_forecasts/forecast_errors.parquet，只按 report_id 读需要的行（约 380 万行，不整表读入）。
"""
import glob
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from . import CATEGORIES, DV, LONG_YEARS, NV

EST_COLS = ['SEQ', 'CREAT_TM', 'RPT_ID', 'SEC_CD', 'ORG_CL', 'RPT_DT', 'RPT_YR_T', 'PROFIT_T1', 'PROFIT_T2', 'PROFIT_T3']
LONG_KEYS = ['SEC_CD', 'ty', 'ORG_CL', 'RPT_DT', 'CREAT_TM', 'SEQ']
FE_READ_COLS = ['report_id', 'sec', 'horizon', 'metric', 'error_status', 'signed_error', 'M180']


# ---------------------------------------------------------------- 研报和逻辑链
def load_reports(cfg):
    """研报表：report_id、stock_code、code、date、broker、n_edges（行序同文件，按 report_id 排序）。"""
    r = pd.read_parquet(cfg.logic_dir / 'reports.parquet', columns=['report_id', 'stock_code', 'date', 'broker', 'n_edges'])
    if r.report_id.duplicated().any():
        raise SystemExit('reports.parquet 的 report_id 有重复')
    if r[['stock_code', 'date', 'broker']].isna().any().any() or (r.broker == '').any():
        raise SystemExit('reports.parquet 有研报缺股票代码、日期或券商')
    return r.assign(code=r.stock_code.str[:6])[['report_id', 'stock_code', 'code', 'date', 'broker', 'n_edges']]


def load_categories(cfg, rids):
    """rids（研报 ID，Series）每篇一行：report_id、五个 N_c（影响因素个数，整数，没有这一类逻辑链时为 0）和五个 D_c（bool），
    行序同 rids。"""
    d = cfg.logic_dir
    edges = pd.read_parquet(d / 'edges.parquet', columns=['report_id', 'cause', 'effect', 'effect_category'])
    nodes = pd.read_parquet(d / 'nodes.parquet', columns=['report_id', 'node', 'is_seed', 'category'])
    seeds = nodes[nodes.is_seed.astype(bool)][['report_id', 'node', 'category']].rename(columns={'node': 'effect'})
    if seeds.duplicated(['report_id', 'effect']).any():
        raise SystemExit('nodes 表里同一篇研报的同一个种子词出现了多行')
    if not set(edges.report_id) <= set(rids):
        raise SystemExit('edges 表里有不在 reports 表里的研报')
    e = edges.merge(seeds, on=['report_id', 'effect'], how='left', validate='m:1')
    if e.category.isna().any():
        raise SystemExit(f'edges 表里有 {int(e.category.isna().sum())} 条边的 effect 不是同篇的种子词节点')
    if (e.category != e.effect_category).any():
        raise SystemExit('edges.effect_category 与 nodes 里种子词的 category 不一致')
    bad = set(e.category) - set(CATEGORIES)
    if bad:
        raise SystemExit(f'edges 里有本研究没有登记的大类 {sorted(bad)}，请更新 lcfe.CATEGORIES')
    nf = e.groupby(['report_id', 'category']).cause.nunique()  # n_factors：连到这一类的不同影响因素个数
    w = nf.unstack('category').reindex(index=rids.to_numpy(), columns=list(CATEGORIES)).fillna(0).astype(int)
    out = pd.DataFrame({'report_id': rids.to_numpy()})
    for c, nv in zip(CATEGORIES, NV):
        out[nv] = w[c].to_numpy()
    for nv, dv in zip(NV, DV):
        out[dv] = out[nv] >= 1
    return out


# ---------------------------------------------------------------- 预测和年报
def est_files(cfg, years=LONG_YEARS):
    """years 各年的规范文件 <年>/<年>-<月>.parquet（按文件名排序），[(年, Path)]。"""
    return [(y, Path(f)) for y in years for f in sorted(glob.glob(str(cfg.est_dir / str(y) / f'{y}-[0-9][0-9].parquet')))]


def load_est(cfg, codes, years=LONG_YEARS):
    """若干年的预测表（只读 EST_COLS），只留 IS_VLD == 1 且 SEC_CD 在 codes 里的行；file_year = 行所在文件的年份；
    RPT_DT 转成 YYYYMMDD 字符串。"""
    parts = []
    for y, f in est_files(cfg, years):
        t = pq.read_table(f, columns=EST_COLS, filters=[('IS_VLD', '=', 1), ('SEC_CD', 'in', list(codes))]).to_pandas()
        parts.append(t.assign(file_year=y))
    if not parts:
        raise SystemExit(f'{cfg.est_dir} 下没有找到 <年>/<年>-<月>.parquet')
    e = pd.concat(parts, ignore_index=True)
    e['RPT_DT'] = e.RPT_DT.dt.strftime('%Y%m%d')
    return e


def to_long(est):
    """预测长表：一行一个（预测行 × k），列 RPT_ID、SEC_CD、ORG_CL、RPT_DT、RPT_YR_T、CREAT_TM、SEQ、F（第 k 年预测 PROFIT_Tk）、
    k、ty（目标财年 RPT_YR_T + k），去掉 F 缺失的行，按 LONG_KEYS 排序（多列排序是稳定排序），所以同一券商同一天有多条时排在
    最后的是 CREAT_TM、SEQ 最大的那条。"""
    keep = ['RPT_ID', 'SEC_CD', 'ORG_CL', 'RPT_DT', 'RPT_YR_T', 'CREAT_TM', 'SEQ']
    lg = pd.concat([est[keep + [f'PROFIT_T{k}']].rename(columns={f'PROFIT_T{k}': 'F'}).assign(k=k) for k in (1, 2, 3)],
                   ignore_index=True)
    lg['ty'] = lg.RPT_YR_T + lg.k
    return lg[lg.F.notna()].sort_values(LONG_KEYS).reset_index(drop=True)


def load_annual(cfg, codes):
    """年报：(code, 财年 fy) -> 归母净利润 A、公告日 ANN、总资产 TA、净资产 EQ。"""
    cols = ['report_date', 'code', 'date', 'total_assets', 'total_liability', 'np_parent_company_owners_ttm']
    f = pq.read_table(cfg.financial, columns=cols).to_pandas()
    f = f[f.code.isin(codes) & f.report_date.str.endswith('1231')].drop_duplicates(['code', 'report_date'], keep='last')
    return pd.DataFrame({'code': f.code, 'fy': f.report_date.str[:4].astype(int), 'A': f.np_parent_company_owners_ttm,
                         'ANN': f.date, 'TA': f.total_assets, 'EQ': f.total_assets - f.total_liability}).set_index(['code', 'fy'])


# ---------------------------------------------------------------- 日行情
def load_daily(cfg, start, end):
    """日行情按日期裁剪，只留沪深 A 股（代码 0、3、6 开头），按公司、日期排序；traded = 未停牌且收盘价 > 0、总市值非缺失且 > 0。"""
    cols = ['date', 'code', 'close', 'is_suspended', 'mkcap']
    d = pq.read_table(cfg.daily, columns=cols, filters=[('date', '>=', start), ('date', '<=', end)]).to_pandas()
    d = d[d.code.str[0].isin(['0', '3', '6'])].sort_values(['code', 'date']).reset_index(drop=True)
    d['traded'] = (~d.is_suspended) & (d.close > 0) & d.mkcap.notna() & (d.mkcap > 0)
    return d


def first_days(cfg, codes):
    """每家公司在全部日行情里首个未停牌（且收盘价 > 0）的交易日：Series，code -> YYYYMMDD。"""
    f = pq.read_table(cfg.daily, columns=['code', 'date', 'close', 'is_suspended'], filters=[('code', 'in', list(codes))]).to_pandas()
    return f[~f.is_suspended & (f.close > 0)].groupby('code').date.min()


# ---------------------------------------------------------------- 预测误差
def read_errors(cfg, report_ids):
    """预测误差文件里 report_id 属于 report_ids（两边都按大写比较）的全部行（不管 sec），report_id 转大写；只读 FE_READ_COLS。"""
    import pyarrow.dataset as ds
    ids = sorted({str(x).upper() for x in report_ids if pd.notna(x)})
    r = ds.dataset(cfg.forecast_errors).to_table(columns=FE_READ_COLS, filter=ds.field('report_id').isin(ids)).to_pandas()
    r['report_id'] = r.report_id.str.upper()
    if r.duplicated(['report_id', 'metric', 'horizon']).any():
        raise SystemExit('预测误差文件里同一研报、口径、horizon 有重复行')
    return r


def pmed180(rows):
    """文件行 -> PMED180 = (|signed_error| − M180) / M180；M180 = 0 或缺失、error_status 非空时缺失。"""
    m = rows.M180.where(rows.M180 != 0)
    return ((rows.signed_error.abs() - m) / m).where(rows.error_status.isna())
