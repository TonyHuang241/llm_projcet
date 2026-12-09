"""六个公司层面的控制变量在研报发布日上的取值（从仓库的 src/accuracy/controls.py 移植，算法和结果与之相同）。
全部是原始值：不缩尾，MOM、VOL、ROA_T 是小数（sample 里先缩尾、再乘 100）。

  前一交易日  研报日之前（不含当天）最后一个市场交易日（市场日历 = 读入的日行情里沪深 A 股出现过的全部日期）；个股取该日或之前
              最后一个未停牌交易日的值。未停牌 = 非停牌、收盘价 > 0、总市值非缺失且 > 0。日行情从最早的研报日往前 LOOKBACK_DAYS
              = 500 天读起；市场日历上前一交易日之前不足 249 个交易日时 MKCAP、MOM、VOL 都缺失。
  SIZE_M      ln(前一交易日总市值 MKCAP)。
  BM          T 年年报的净资产（总资产 − 总负债）÷ MKCAP，T = 本篇预测行的 RPT_YR_T。
  MOM         前第 21 个交易日收盘价 ÷ 前第 250 个交易日收盘价 − 1（后复权收盘价；某日停牌取该日或之前最后一个未停牌收盘价）。
  VOL         前第 1–120 个交易日内未停牌日的日收益（相对上一个未停牌收盘价）的标准差（ddof = 1），不足 MIN_VOL_DAYS = 60 个日收益时缺失。
  ROA_T       T 年归母净利润 ÷ T 年末总资产。
  LNAGE       ln((研报日 − 行情里首个未停牌交易日) 的天数 ÷ 30.4375)，月数 ≤ 0 时缺失。首个交易日在全部日行情里找（行情始于
              2010 年 1 月，此前上市的公司取同一上限）。
"""
import numpy as np
import pandas as pd

from . import CTRL, LOOKBACK_DAYS, MIN_VOL_DAYS
from .data import first_days, load_daily


def daily_returns(d):
    """未停牌交易日的个股日收益 ret（相对同一公司上一个未停牌交易日的收盘价；每家公司第一行缺失）。"""
    t = d[d.traded].copy()
    same = t.code.eq(t.code.shift())
    t['ret'] = np.where(same, t.close / t.close.shift() - 1, np.nan)
    return t


def market_vars(cfg, rows):
    """rows：key、code、date（YYYYMMDD）。每行：MKCAP（前一交易日总市值）、MOM、VOL、FIRST_DAY（行情里首个未停牌交易日）。"""
    codes = sorted(set(rows.code))
    start = (pd.Timestamp(rows.date.min()) - pd.Timedelta(days=LOOKBACK_DAYS)).strftime('%Y%m%d')
    d = load_daily(cfg, start, rows.date.max())
    cal = np.array(sorted(d.date.unique()))
    t = daily_returns(d[d.code.isin(codes)])
    by = {c: (g.date.to_numpy(), g.close.to_numpy(), g.mkcap.to_numpy(), g.ret.to_numpy()) for c, g in t.groupby('code')}
    first = first_days(cfg, codes)
    out = []
    for key, code, date in zip(rows.key, rows.code, rows.date):
        rec = {'key': key, 'FIRST_DAY': first.get(code)}
        i0 = np.searchsorted(cal, date, 'left') - 1  # 前一交易日在日历里的位置
        if code in by and i0 >= 249:
            dt, cl, mk, rt = by[code]
            at = lambda day: np.searchsorted(dt, day, 'right') - 1  # noqa: E731  该日或之前最后一个未停牌交易日
            j = at(cal[i0])
            if j >= 0:
                rec['MKCAP'] = mk[j]
            j21, j250 = at(cal[i0 - 20]), at(cal[i0 - 249])
            if j250 >= 0:
                rec['MOM'] = cl[j21] / cl[j250] - 1
            w = (dt >= cal[i0 - 119]) & (dt <= cal[i0]) & np.isfinite(rt)
            if w.sum() >= MIN_VOL_DAYS:
                rec['VOL'] = rt[w].std(ddof=1)
        out.append(rec)
    return pd.DataFrame(out, columns=['key', 'FIRST_DAY', 'MKCAP', 'MOM', 'VOL'])


def controls_at(cfg, rows):
    """rows：key（唯一）、code、date、A_T、TA_T、EQ_T（T 年年报的归母净利润、总资产、净资产，可缺失）。
    返回 key 和六个控制变量（CTRL），行序同 rows。"""
    mv = market_vars(cfg, rows[['key', 'code', 'date']])
    o = rows[['key', 'code', 'date', 'A_T', 'TA_T', 'EQ_T']].merge(mv, on='key', how='left', validate='1:1')
    o['SIZE_M'] = np.log(o.MKCAP)
    o['BM'] = o.EQ_T.astype(float) / o.MKCAP
    o['ROA_T'] = o.A_T.astype(float) / o.TA_T.astype(float)
    age = (-(pd.to_datetime(o.FIRST_DAY, format='%Y%m%d', errors='coerce') - pd.to_datetime(o.date, format='%Y%m%d')).dt.days) / 30.4375
    o['LNAGE'] = np.log(age.where(age > 0))
    return o[['key'] + CTRL]
