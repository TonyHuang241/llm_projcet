"""category_divergence_monthly_returns 的独立手算核对（不经过主流程）：直接读日行情原始文件（pyarrow，只按日期过滤）和
category_divergence_monthly 的 company_month_stock.parquet，用纯 Python 的循环和算术重算，与本研究的输出逐个比较。不 import 本研究、
framework_divergence 和 src/accuracy 的代码。

  一  个股月收益：按条件从输出里挑若干公司月（挑选读输出，计算不读）——贵州茅台持有月内有除息日的两个月、排序月末在停牌的、持有月末
      在停牌的、2024-01 的创业板和科创板各一家、最后一个持有月（2025-01）的、市场里持有月整月停牌的和持有月内退市的；比较取价日、
      排序月末总市值和月收益，并核对持有月内日收益连乘 − 1 = 月收益。
  二  大类有无分歧度在 2024-04、2024-12 两个月末（两月都有被组界拆开的并列值）的五组成员、等权和市值加权收益、高减低。
  三  2024-04、2024-08 两个排序月（持有月 2024-05 停牌较多、2024-09 大涨）的市场收益和样本公司市值加权收益。
  四  逻辑分歧度在两个交易日（20240930、20250127）的第 1、5 组和高减低的日收益（等权、市值加权），以及当天的市场日收益。
  五  两条月度序列（逻辑分歧度等权高减低、大类有无分歧度市值加权第 3 组）：均值、t、Newey-West(1) t、CAPM α、α 的 t 和
      Newey-West(1) t、β，用闭式公式重算（序列取自输出的 portfolio_monthly.csv 和 market_monthly.csv）。

    python -m src.studies.category_divergence_monthly_returns.selfcheck
"""
import calendar
import math

import pandas as pd
import pyarrow.parquet as pq

from src.config import DAILY, OUTPUT_DIR

OUT = OUTPUT_DIR / 'studies' / 'category_divergence_monthly_returns' / 'hs300_full_v3'
SRC = OUTPUT_DIR / 'studies' / 'category_divergence_monthly' / 'hs300_full_v3' / 'company_month_stock.parquet'
START, END = '20230101', '20250131'
RF_MONTH = 1.015 ** (1 / 12) - 1
TOL = 1e-12


def month_end(ym):
    y, m = int(ym[:4]), int(ym[5:7])
    return f'{y:04d}{m:02d}{calendar.monthrange(y, m)[1]:02d}'


def next_month(ym):
    y, m = int(ym[:4]), int(ym[5:7])
    return f'{y + (m == 12):04d}-{m % 12 + 1:02d}'


class Raw:
    """日行情原始文件的沪深 A 股（代码首位 0、3、6），每只股票按日期排好的行 (date, close, mkcap, 未停牌)；未停牌 = 非停牌、
    收盘价 > 0、总市值非缺失且 > 0。交易日历 = 这些股票出现过的全部日期。"""

    def __init__(self):
        t = pq.read_table(DAILY, columns=['date', 'code', 'close', 'is_suspended', 'mkcap'],
                          filters=[('date', '>=', START), ('date', '<=', END)])
        d = t.to_pandas()
        d = d[d.code.str[0].isin(['0', '3', '6'])]
        self.rows = {}
        for code, date, close, susp, mk in zip(d.code, d.date, d.close, d.is_suspended, d.mkcap):
            ok = (not susp) and close > 0 and mk == mk and mk > 0
            self.rows.setdefault(code, []).append((date, float(close), float(mk) if mk == mk else None, ok))
        for v in self.rows.values():
            v.sort()
        self.cal = sorted({r[0] for v in self.rows.values() for r in v})

    def last_td(self, ym):
        e = month_end(ym)
        return max(d for d in self.cal if d <= e)

    def listed(self, code, day):
        return any(r[0] == day for r in self.rows.get(code, ()))

    def last_traded(self, code, day):
        """该日或之前最后一个未停牌行 (date, close, mkcap)，没有时 None。"""
        best = None
        for r in self.rows.get(code, ()):
            if r[0] > day:
                break
            if r[3]:
                best = r
        return best

    def month_ret(self, code, f):
        """排序月 f、持有月 f + 1 的月收益：(取价日, 取价日 close, 取价日 mkcap, 持有月末取价日, ret)。"""
        h = next_month(f)
        a, b = self.last_traded(code, month_end(f)), self.last_traded(code, month_end(h))
        return a[0], a[1], a[2], b[0], b[1] / a[1] - 1

    def daily_rets(self, code, h):
        """持有月 h 内每个未停牌日的日收益（相对上一个未停牌日的 close）。"""
        out, prev = [], None
        for r in self.rows.get(code, ()):
            if not r[3]:
                continue
            if prev is not None and r[0][:6] == h.replace('-', ''):
                out.append(r[1] / prev[1] - 1)
            prev = r
        return out

    def day_ret(self, code, day):
        """该日的日收益和权重（上一个未停牌日的 mkcap）；该日不是未停牌日或之前没有未停牌日时 None。"""
        prev = None
        for r in self.rows.get(code, ()):
            if r[0] > day:
                break
            if r[3]:
                if r[0] == day and prev is not None:
                    return r[1] / prev[1] - 1, prev[2]
                prev = r
        return None


def same(a, b, tol=TOL):
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


class Log:
    def __init__(self):
        self.items, self.n, self.bad = [], 0, 0

    def add(self, part, key, item, hand, output, tol=TOL):
        ok = same(hand, output, tol)
        self.n += 1
        self.bad += not ok
        self.items.append(dict(part=part, key=key, item=item, hand=hand, output=output, same=bool(ok)))
        print(f'  {key:<34} {item:<16} 手算 {hand!r:<26} 输出 {output!r:<26} {"一致" if ok else "不一致"}')


def pick_stocks(sr, mem):
    """挑选读输出：贵州茅台 2024-05、2024-11（持有月 6 月、12 月有除息日），主口径样本里第一个排序月末在停牌的、第一个持有月末在
    停牌的，2024-01 第一家创业板、第一家科创板，2024-12 第一家，市场里第一个持有月整月停牌的、第一个持有月内退市且月内有交易的。"""
    x = mem[(mem.scope == 'main') & (mem.variable == 'JS_S')][['code', 'month']].merge(sr, on=['code', 'month'])
    x = x.sort_values(['month', 'code'])
    cases = [('600519', '2024-05'), ('600519', '2024-11')]
    for cond in (x.start_stale.fillna(False).astype(bool), x.end_stale.fillna(False).astype(bool),
                 (x.month == '2024-01') & x.code.str.startswith('3'), (x.month == '2024-01') & x.code.str.startswith('688'),
                 x.month == '2024-12'):
        r = x[cond].iloc[0]
        cases.append((r.code, r.month))
    y = sr[sr.has_price].sort_values(['month', 'code'])
    for cond in (y.full_month_suspended.fillna(False).astype(bool), y.delisted_in_hold & (y.n_traded_hold > 0)):
        r = y[cond].iloc[0]
        cases.append((r.code, r.month))
    return cases


def groups_by_hand(vals):
    """vals：[(值, 代码)]。按（round(值, 12)，代码）排序，五组的名次区间 [ceil((g−1)N/5), ceil(gN/5))。返回 {代码: 组号}。"""
    s = sorted((round(v, 12), c) for v, c in vals)
    n = len(s)
    out = {}
    for g in range(1, 6):
        lo, hi = -(-(g - 1) * n // 5), -(-g * n // 5)
        for _, c in s[lo:hi]:
            out[c] = g
    return out


def ols2(y, x):
    """y = a + b·x 的 OLS 闭式解；普通标准误（自由度 n − 2）和 Newey-West(1) 标准误（Bartlett 权 1/2，不做小样本修正）。"""
    n = len(y)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((v - mx) ** 2 for v in x)
    b = sum((u - mx) * (v - my) for u, v in zip(x, y)) / sxx
    a = my - b * mx
    e = [v - a - b * u for u, v in zip(x, y)]
    s2 = sum(v * v for v in e) / (n - 2)
    se_a, se_b = math.sqrt(s2 * (1 / n + mx * mx / sxx)), math.sqrt(s2 / sxx)
    # (X'X)⁻¹ 和 S（2×2）
    sx, sxx0 = sum(x), sum(v * v for v in x)
    det = n * sxx0 - sx * sx
    inv = [[sxx0 / det, -sx / det], [-sx / det, n / det]]
    g = [[e[t], e[t] * x[t]] for t in range(n)]
    S = [[sum(g[t][i] * g[t][j] for t in range(n)) for j in range(2)] for i in range(2)]
    for i in range(2):
        for j in range(2):
            S[i][j] += 0.5 * sum(g[t][i] * g[t - 1][j] + g[t - 1][i] * g[t][j] for t in range(1, n))
    V = [[sum(inv[i][k] * S[k][m] * inv[m][j] for k in range(2) for m in range(2)) for j in range(2)] for i in range(2)]
    return a, b, se_a, se_b, math.sqrt(V[0][0]), math.sqrt(V[1][1])


def main():
    sr = pd.read_parquet(OUT / 'stock_returns.parquet')
    mem = pd.read_parquet(OUT / 'members.parquet')
    pm = pd.read_csv(OUT / 'portfolio_monthly.csv', encoding='utf-8-sig')
    mk = pd.read_csv(OUT / 'market_monthly.csv', encoding='utf-8-sig', dtype={'month': str})
    summ = pd.read_csv(OUT / 'summary.csv', encoding='utf-8-sig')
    dp = pd.read_parquet(OUT / 'daily_portfolios.parquet')
    mkd = pd.read_csv(OUT / 'market_daily.csv', encoding='utf-8-sig', dtype={'date': str})
    st = pd.read_parquet(SRC, columns=['variant', 'code', 'month', 'JS_S', 'SD_MEAN_S'])
    raw = Raw()
    log = Log()
    S = st[(st.variant == 'S') & st.JS_S.notna()]
    sample_codes = set(st.code)

    print('[一 个股月收益]')
    srx = sr.set_index(['code', 'month'])
    for code, f in pick_stocks(sr, mem):
        p0, c0, m0, p1, ret = raw.month_ret(code, f)
        o = srx.loc[(code, f)]
        key = f'{code} {f}→{next_month(f)}'
        log.add('stock', key, 'price_date_form', p0, o.price_date_form)
        log.add('stock', key, 'price_date_end', p1, o.price_date_end)
        log.add('stock', key, 'mkcap_form', m0, float(o.mkcap_form))
        log.add('stock', key, 'ret', ret, float(o.ret))
        comp = math.prod(1 + v for v in raw.daily_rets(code, next_month(f))) - 1
        log.add('stock', key, '日收益连乘−1', comp, float(o.ret), tol=1e-10)

    print('[二 大类有无分歧度两个月末的五组收益]')
    for f in ('2024-04', '2024-12'):
        x = S[S.month == f]
        grp = groups_by_hand(list(zip(x.SD_MEAN_S, x.code)))
        o = mem[(mem.scope == 'main') & (mem.variable == 'SD_MEAN_S') & (mem.month == f)]
        n_diff = sum(grp.get(c) != g for c, g in zip(o.code, o.group)) + abs(len(o) - len(grp))
        log.add('group', f'SD_MEAN_S {f}', '分组不同的公司数', 0, n_diff)
        rets = {c: raw.month_ret(c, f) for c in grp}
        res = {}
        for g in range(1, 6):
            cs = [c for c in grp if grp[c] == g]
            res[('EW', g)] = sum(rets[c][4] for c in cs) / len(cs)
            res[('VW', g)] = sum(rets[c][4] * rets[c][2] for c in cs) / sum(rets[c][2] for c in cs)
        for w in ('EW', 'VW'):
            for g in list(range(1, 6)) + ['H-L']:
                hand = res[(w, 5)] - res[(w, 1)] if g == 'H-L' else res[(w, g)]
                gname = g if g == 'H-L' else f'G{g}'
                out = pm[(pm.scope == 'main') & (pm.variable == 'SD_MEAN_S') & (pm.month == f) & (pm.weighting == w) & (pm.group == gname)]
                log.add('group', f'SD_MEAN_S {f} {w} {gname}', 'ret', hand, float(out.ret.iloc[0]))

    print('[三 市场收益]')
    for f in ('2024-04', '2024-08'):
        h = next_month(f)
        day_f, day_h = raw.last_td(f), raw.last_td(h)
        num = den = num_s = den_s = 0.0
        n = n_s = 0
        for code, rows in raw.rows.items():
            if not raw.listed(code, day_f):
                continue
            a = raw.last_traded(code, month_end(f))
            if a is None:
                continue
            b = raw.last_traded(code, month_end(h))
            r = b[1] / a[1] - 1
            num, den, n = num + a[2] * r, den + a[2], n + 1
            if code in sample_codes:
                num_s, den_s, n_s = num_s + a[2] * r, den_s + a[2], n_s + 1
        o = mk[mk.month == f].iloc[0]
        log.add('market', f'{f}→{h}', 'rm', num / den, float(o.rm))
        log.add('market', f'{f}→{h}', 'n', n, int(o.n))
        log.add('market', f'{f}→{h}', 'rm_sample', num_s / den_s, float(o.rm_sample))
        log.add('market', f'{f}→{h}', 'n_sample', n_s, int(o.n_sample))

    print('[四 日度组合收益]')
    for day in ('20240930', '20250127'):
        f = [m for m in sorted(set(S.month)) if raw.last_td(m) < day][-1]
        x = S[S.month == f]
        grp = groups_by_hand(list(zip(x.JS_S, x.code)))
        dr = {c: raw.day_ret(c, day) for c in grp}
        res = {}
        for g in (1, 5):
            cs = [c for c in grp if grp[c] == g and dr[c] is not None]
            res[('EW', g)] = sum(dr[c][0] for c in cs) / len(cs)
            res[('VW', g)] = sum(dr[c][0] * dr[c][1] for c in cs) / sum(dr[c][1] for c in cs)
        for w in ('EW', 'VW'):
            for g, gname in ((1, 'G1'), (5, 'G5'), ('H-L', 'H-L')):
                hand = res[(w, 5)] - res[(w, 1)] if g == 'H-L' else res[(w, g)]
                out = dp[(dp.variable == 'JS_S') & (dp.date == day) & (dp.weighting == w) & (dp.group == gname)]
                log.add('daily', f'JS_S {day} {w} {gname}', 'ret', hand, float(out.ret.iloc[0]))
        num = den = 0.0
        for code in raw.rows:
            v = raw.day_ret(code, day)
            if v is not None:
                num, den = num + v[0] * v[1], den + v[1]
        log.add('daily', f'市场 {day}', 'rm', num / den, float(mkd[mkd.date == day].rm.iloc[0]))

    print('[五 均值检验和 CAPM]')
    rm = dict(zip(mk.month, mk.rm))
    for v, w, g in (('JS_S', 'EW', 'H-L'), ('SD_MEAN_S', 'VW', 'G3')):
        s = pm[(pm.scope == 'main') & (pm.variable == v) & (pm.weighting == w) & (pm.group == g)].sort_values('month')
        r = [float(z) for z in s.ret]
        n = len(r)
        mean = sum(r) / n
        sd = math.sqrt(sum((z - mean) ** 2 for z in r) / (n - 1))
        u = [z - mean for z in r]
        g0, g1 = sum(z * z for z in u) / n, sum(u[t] * u[t - 1] for t in range(1, n)) / n
        y = [z - (0 if g == 'H-L' else RF_MONTH) for z in r]
        xx = [rm[m] - RF_MONTH for m in s.month]
        a, b, se_a, se_b, nw_a, nw_b = ols2(y, xx)
        o = summ[(summ.scope == 'main') & (summ.variable == v) & (summ.weighting == w) & (summ.group == g)].iloc[0]
        key = f'{v} {w} {g}'
        for item, hand, out in (('mean_pct', mean * 100, o.mean_pct), ('t', mean / (sd / math.sqrt(n)), o.t),
                                ('nw1_t', mean / math.sqrt((g0 + g1) / n), o.nw1_t), ('alpha_pct', a * 100, o.alpha_pct),
                                ('alpha_t', a / se_a, o.alpha_t), ('alpha_nw1_t', a / nw_a, o.alpha_nw1_t), ('beta', b, o.beta),
                                ('beta_t', b / se_b, o.beta_t), ('beta_nw1_t', b / nw_b, o.beta_nw1_t)):
            log.add('stats', key, item, hand, float(out), tol=1e-9)

    print(f'合计比较 {log.n} 项，不一致 {log.bad} 项（容差：相对 {TOL}；日收益连乘 1e−10；统计量 1e−9）')
    record(OUT, 'selfcheck', dict(n_compared=log.n, n_mismatch=log.bad, tol=TOL, items=log.items))
    return log.bad


def record(out, key, value):
    """把核对结果写进输出目录的 manifest.json（键 key；主流程重跑会覆盖 manifest，需要重新运行核对）。"""
    import json
    import time
    p = out / 'manifest.json'
    m = json.loads(p.read_text(encoding='utf-8'))
    m[key] = {**value, 'run_at': time.strftime('%Y-%m-%d %H:%M:%S')}
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')


if __name__ == '__main__':
    raise SystemExit(1 if main() else 0)
