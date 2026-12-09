"""读原始数据（都在 config.json 的 data_root 下，只读）：研报逻辑链（reports、edges、nodes）、个股日行情、财务数据、多因子模型月 / 日收益率。

研报      reports.parquet 的 17748 篇；公司代码 code = stock_code 前 6 位。
因素表    每篇研报每个大类的不同影响因素（report_id、category、cause 去重）：edges 的每条边（全是第 0 层）按 (report_id, effect)
          对上同篇 nodes 里的种子词节点，category 取该种子词的大类；同时核对它与 edges.effect_category 相同。行序保持 edges 的行序。
日行情    沪深 A 股（代码 0、3、6 开头），按公司、日期排序；traded = 未停牌、收盘价 > 0、总市值非缺失且 > 0；close 为后复权收盘价。
财务      financial_data.parquet 的沪深 A 股季度报告：报告期 report_date、公告日 date、总资产、总负债、营业收入 / 营业成本 TTM。
因子文件  cn_market_factors 下 9 个模型（经典算法）的收益率文件，列为 date、RF、MKT 和各模型的因子。月度直接取月收益率文件；周度取
          日收益率文件，每个因子（含 RF、MKT）在持有周的交易日上连乘 ∏(1 + f_d) − 1。最后加一列 MKT_RF = MKT − RF。
行业      industry.xlsx（Wind 导出：证券代码、证券简称、申万一级行业（2021）、证监会门类）只取证券代码形如 000001.SZ / 600000.SH 的行，
          再补上 config 的 manual_industry（行业表里没有的公司）。"""
import os
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

MKT_X = 'MKT_RF'


def ymd(t):
    """Timestamp -> YYYYMMDD。"""
    return t.strftime('%Y%m%d')


# ---------------------------------------------------------------- 研报逻辑链
def load_reports(cfg):
    """研报表：report_id、code。"""
    xr = pd.read_parquet(cfg.logic_dir / 'reports.parquet', columns=['report_id', 'stock_code', 'date'])
    if xr.report_id.duplicated().any():
        raise SystemExit('reports.parquet 的 report_id 有重复')
    if not xr.date.str[:4].eq('2024').all():
        raise SystemExit('研报不全是 2024 年发布的')
    xr = xr.assign(code=xr.stock_code.str[:6])
    if xr.drop_duplicates('stock_code').code.duplicated().any():
        raise SystemExit('有 6 位代码对应不止一个 stock_code')
    return xr[['report_id', 'code']]


def load_factors(cfg):
    """每篇研报每个大类的不同影响因素：report_id、category、cause。"""
    d = cfg.logic_dir
    nodes = pd.read_parquet(d / 'nodes.parquet', columns=['report_id', 'node', 'is_seed', 'category'])
    seeds = nodes[nodes.is_seed.astype(bool)][['report_id', 'node', 'category']].rename(columns={'node': 'effect'})
    edges = pd.read_parquet(d / 'edges.parquet', columns=['report_id', 'cause', 'effect', 'effect_category'])
    e = edges.merge(seeds, on=['report_id', 'effect'], how='left', validate='m:1')
    if e.category.isna().any():
        raise SystemExit('edges 表里有边的 effect 不是同篇的种子词节点')
    if (e.category != e.effect_category).any():
        raise SystemExit('edges.effect_category 与 nodes 种子词的 category 不一致')
    return e[['report_id', 'category', 'cause']].drop_duplicates().reset_index(drop=True)


# ---------------------------------------------------------------- 行情
def load_market(cfg):
    """日行情从 daily_start 读到最后一个持有期之后 20 天（确认行情覆盖整个最后一个持有期），再截到该期期末。
    返回 (全部行 d, 交易日历 cal)。"""
    end = ymd(cfg.hold_periods[-1].end_time)
    read_end = (pd.Timestamp(end) + pd.Timedelta(days=20)).strftime('%Y%m%d')
    cols = ['date', 'code', 'close', 'is_suspended', 'mkcap']
    d = pq.read_table(cfg.daily, columns=cols, filters=[('date', '>=', cfg.daily_start), ('date', '<=', read_end)]).to_pandas()
    d = d[d.code.str[0].isin(['0', '3', '6'])].sort_values(['code', 'date']).reset_index(drop=True)
    d['traded'] = (~d.is_suspended) & (d.close > 0) & d.mkcap.notna() & (d.mkcap > 0)
    if d.date.max() <= end:
        raise SystemExit(f'日行情只到 {d.date.max()}，不够覆盖最后一个持有期 {cfg.hold_periods[-1]}')
    d = d[d.date <= end].reset_index(drop=True)
    return d, np.array(sorted(d.date.unique()))


# ---------------------------------------------------------------- 财务数据
FIN_COLS = ['code', 'report_date', 'date', 'total_assets', 'total_liability', 'operating_revenue_ttm', 'operating_cost_ttm']


def load_financial(cfg):
    """财务数据（fm 的 BM、AG、GP 用）：沪深 A 股的 code、report_date（报告期末）、date（公告日）、总资产、总负债、营业收入 TTM、
    营业成本 TTM，金额单位为元（与日行情的总市值相同）。两个日期都要是 YYYYMMDD，(code, report_date) 不能重复。"""
    f = pd.read_parquet(cfg.financial, columns=FIN_COLS)
    f = f[f.code.str[0].isin(['0', '3', '6'])].reset_index(drop=True)
    if not (f.date.str.fullmatch(r'\d{8}') & f.report_date.str.fullmatch(r'\d{8}')).all():
        raise SystemExit(f'{cfg.financial.name}：date 或 report_date 不全是 YYYYMMDD')
    if f.duplicated(['code', 'report_date']).any():
        raise SystemExit(f'{cfg.financial.name}：(code, report_date) 有重复')
    return f


# ---------------------------------------------------------------- 因子文件
def load_factor_files(cfg, holds, cal):
    """{模型: 持有期的因子表}，index = 持有期标签 str(Period)，与 holds 同序。月度：月收益率文件按月对齐，持有月有缺失时报错。
    周度：日收益率文件在每个持有周的交易日（交易日历 cal 中落在该周的日子）上连乘，文件缺其中某天或多出该周的非交易日时报错。"""
    if not cfg.factor_dir.exists():
        raise SystemExit(f'缺少因子数据目录 {cfg.factor_dir}')
    monthly = cfg.frequency == 'month'
    kind = '月收益率' if monthly else '日收益率'
    labels = [str(p) for p in holds]
    names = sorted(f for f in os.listdir(cfg.factor_dir) if f.lower().endswith('.csv'))
    out = {}
    for m, (pat, fs) in cfg.models.items():
        hit = [f for f in names if re.match(pat, f) and '（经典算法）' in f and kind in f]
        if len(hit) != 1:
            raise SystemExit(f'{m} {kind}：找到 {len(hit)} 个文件 {hit}')
        d = pd.read_csv(cfg.factor_dir / hit[0], encoding='utf-8-sig')
        if list(d.columns[:3]) != ['date', 'RF', 'MKT'] or set(d.columns[3:]) != set(fs):
            raise SystemExit(f'{hit[0]}：列不对 {list(d.columns)}')
        dt = pd.to_datetime(d.date, format='%Y-%m-%d')
        if monthly and not (dt == dt + pd.offsets.MonthEnd(0)).all():
            raise SystemExit(f'{hit[0]}：日期不全是月末')
        d.index = dt.dt.strftime('%Y-%m' if monthly else '%Y%m%d')
        d = d.drop(columns='date').astype(float)
        if d.index.duplicated().any():
            raise SystemExit(f'{hit[0]}：日期重复')
        if monthly:
            d = d.reindex(labels)
            if d.isna().any().any():
                miss = d.index[d.isna().any(axis=1)].tolist()
                raise SystemExit(f'{hit[0]}：持有月 {miss} 缺因子（文件只到 {dt.max():%Y-%m}）')
        else:
            rows = []
            for p in holds:
                lo, hi = ymd(p.start_time), ymd(p.end_time)
                days = cal[(cal >= lo) & (cal <= hi)]
                have = d.index[(d.index >= lo) & (d.index <= hi)]
                miss, extra = sorted(set(days) - set(have)), sorted(set(have) - set(days))
                if miss or extra:
                    raise SystemExit(f'{hit[0]}：持有周 {p} 缺交易日 {miss}、多出非交易日 {extra}（文件只到 {dt.max():%Y-%m-%d}）')
                if d.loc[days].isna().any().any():
                    raise SystemExit(f'{hit[0]}：持有周 {p} 有缺失值')
                rows.append((1 + d.loc[days]).prod() - 1)
            d = pd.DataFrame(rows, index=labels)
        d[MKT_X] = d.MKT - d.RF
        out[m] = d
    return out


# ---------------------------------------------------------------- 行业
def load_industry(cfg):
    """申万一级行业：index = 6 位代码，值 = 行业名（Series）。仓库环境没有 openpyxl，pandas.read_excel 读不了 xlsx，这里直接解析
    第一张表的 XML（单元格为 t="str" / t="inlineStr" 的文本或共享字符串）。行业为空的行不要；manual_industry 补行业表里没有的代码。"""
    m = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    z = zipfile.ZipFile(cfg.industry)
    shared = ([''.join(t.text or '' for t in si.iter(m + 't')) for si in ET.fromstring(z.read('xl/sharedStrings.xml')).iter(m + 'si')]
              if 'xl/sharedStrings.xml' in z.namelist() else [])
    rows = []
    for row in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).iter(m + 'row'):
        r = {}
        for c in row.iter(m + 'c'):
            v = c.find(m + 'v')
            v = ''.join(t.text or '' for t in c.iter(m + 't')) if v is None else shared[int(v.text)] if c.get('t') == 's' else v.text
            r[re.match(r'[A-Z]+', c.get('r')).group(0)] = (v or '').strip()
        if re.fullmatch(r'\d{6}\.(SZ|SH)', r.get('A', '')) and r.get('C'):
            rows.append((r['A'][:6], r['C']))
    ind = pd.DataFrame(rows, columns=['code', 'sw'])
    if ind.code.duplicated().any():
        raise SystemExit(f'{cfg.industry.name}：证券代码重复')
    ind = ind.set_index('code').sw
    clash = sorted(c for c in cfg.manual_industry if c in ind.index)
    if clash:
        raise SystemExit(f'manual_industry 里的 {clash} 在行业表里已有行业')
    return pd.concat([ind, pd.Series(cfg.manual_industry, name='sw')])
