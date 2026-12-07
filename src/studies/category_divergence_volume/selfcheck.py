"""category_divergence_volume 的独立手算核对（不经过主流程，不 import 本研究和 category_divergence* 的代码）：直接读日行情原始文件
（pyarrow，按日期 / 代码过滤）、上游 reports.parquet 的每篇计数、financial_data，用纯 Python / numpy 重算，与本研究的输出比较。

  一  事件的被解释变量：挑若干事件（合并事件、半年报、三季报、2023 年报、补充样本各取几个；挑选读输出，计算不读），从原始日行情重算
      第 0 天、基准期、AV_MA_01、AV_RAW_01、AV_MA_02、AV_MA_M11、AV_VOL_01、ABS_CAR、TURN_BASE、VOL_BASE、MKCAP_M11。
  二  事件口径的逻辑分歧度：同一批事件，从每篇研报的五大类计数重选 [D−105, D) 内每家券商最新一份，重算 JS_S（log2 的 JS 散度）、
      SD_MEAN_S、ENT_POOL、n_sel、n_sel_nonempty、units_mean、AGE_MEAN（不重算置换）。
  三  公司月：挑若干公司月，从原始日行情重算下月 / 当月换手率、此前 12 个月成交额、当月收益和日收益标准差。
  四  设定①（只有第 0 天日期固定效应）的系数：按日期去均值（Frisch-Waugh），y 对标准化后的指标做一元回归的斜率，与 reg_event.csv 比较
      （先按同样规则反复剔除单个日期的观测）；乙设定①同理（月份固定效应 + 当月换手率，两步去均值后回归）。
  五  乙的面板指标与月度研究 company_month_stock.parquet（variant == S）逐格比较（JS_S、EJS_S、SD_MEAN_S、AFD_MAIN、ENT_POOL、
      n_sel_nonempty、units_mean、AGE_MEAN），行数是否等于 JS_S 有定义的公司月数。
  六  D 恰好是月末次日的事件：入选研报集合与月度研究同月末的 stock_selected.parquet（variant == S）完全相同，JS_S、SD_MEAN_S 相等，
      AGE_MEAN 恰好大 1；D 恰好是月末当天的事件：入选集合与月度快照不一定相同，报告相同的比例。
  七  修正平方距离 QD_S：用逐对的二重循环（与实现的矩阵写法不同）从重选的入选研报手算若干事件的 QD_S、QD_S_B5、n_qd、units_mean_qd
      （含 _WALL、_W180 窗口），从上游 stock_selected.parquet（variant == S）手算若干公司月的 QD_S，与输出比较。
  八  模拟：两份研报从同一分布多项抽样时 D_ij 的均值应接近 0，从两个不同分布抽样时应接近 ½ Σ_c (p_c − q_c)²，m = 2、3、5、10
      （各 200000 对，容差 4 个蒙特卡洛标准误）。
  九  QD_S 的设定①系数（甲：日期固定效应；乙：月份固定效应 + 当月换手率）按 Frisch-Waugh 手算，与 reg_event.csv / reg_month.csv 比较。

    python -m src.studies.category_divergence_volume.selfcheck
"""
import json
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.config import DAILY, OUTPUT_DIR

OUT = OUTPUT_DIR / 'studies' / 'category_divergence_volume' / 'hs300_full_v3'
UP = OUTPUT_DIR / 'studies' / 'category_divergence_monthly' / 'hs300_full_v3'
TOL = 1e-9
SUF = ['REV', 'COST', 'EXP', 'EARN', 'VAL']


class Raw:
    def __init__(self, codes, start, end):
        t = pq.read_table(DAILY, columns=['date', 'code', 'close', 'volume', 'money', 'is_suspended', 'mkcap'],
                          filters=[('date', '>=', start), ('date', '<=', end)]).to_pandas()
        t = t[t.code.str[0].isin(['0', '3', '6'])]
        self.cal = sorted(t.date.unique())
        self.Mm = t.groupby('date').money.sum().to_dict()
        self.Mv = t.groupby('date').volume.sum().to_dict()
        # 市场日收益：全部 A 股，上一个未停牌日总市值加权
        t = t.sort_values(['code', 'date'])
        ok = (~t.is_suspended.astype(bool)) & (t.close > 0) & t.mkcap.notna() & (t.mkcap > 0)
        u = t[ok]
        prev_c = u.groupby('code').close.shift()
        prev_m = u.groupby('code').mkcap.shift()
        r = (u.close / prev_c - 1)
        w = pd.DataFrame({'date': u.date, 'rw': r * prev_m, 'w': prev_m})[r.notna()]
        g = w.groupby('date')
        self.rm = (g.rw.sum() / g.w.sum()).to_dict()
        self.rows = {}
        for c, g in u[u.code.isin(codes)].groupby('code'):
            self.rows[c] = list(zip(g.date, g.close.astype(float), g.money.astype(float), g.volume.astype(float), g.mkcap.astype(float)))


def check(name, a, b, res, tol=TOL):
    ok = (a is None and b is None) or (a is not None and b is not None and not (isinstance(a, float) and math.isnan(a)) and
                                       abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b))))
    if (a is None or (isinstance(a, float) and math.isnan(a))) and (b is None or (isinstance(b, float) and math.isnan(b))):
        ok = True
    res.append(dict(item=name, mine=a, output=b, ok=bool(ok)))


def nanv(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def event_dv(raw, e):
    rows = raw.rows[e.code]
    dates = [r[0] for r in rows]
    i0 = next(i for i, d in enumerate(dates) if d >= e.D)
    out = {'day0': dates[i0]}
    valid = lambda r: r[2] > 0 and r[3] > 0  # noqa: E731
    base = [rows[i] for i in range(max(0, i0 - 60), i0 - 10) if valid(rows[i])]
    sh = lambda r: r[2] / raw.Mm[r[0]]  # noqa: E731
    vsh = lambda r: r[3] / raw.Mv[r[0]]  # noqa: E731
    if len(base) >= 30:
        for name, a, b, f in (('AV_MA_01', 0, 1, sh), ('AV_MA_02', 0, 2, sh), ('AV_MA_M11', -1, 1, sh), ('AV_RAW_01', 0, 1, lambda r: r[2]),
                              ('AV_VOL_01', 0, 1, vsh)):
            w = [rows[i] for i in range(i0 + a, i0 + b + 1)]
            if all(valid(r) for r in w):
                out[name] = math.log((sum(f(r) for r in w) / len(w)) / (sum(f(r) for r in base) / len(base)))
        out['TURN_BASE'] = sum(r[2] / r[4] for r in base) / len(base)
    rets = [rows[i][1] / rows[i - 1][1] - 1 for i in range(max(0, i0 - 60), i0 - 10) if i >= 1]
    if len(rets) >= 30:
        out['VOL_BASE'] = float(np.std(rets, ddof=1))
    out['MKCAP_M11'] = rows[i0 - 11][4]
    r01 = rows[i0 + 1][1] / rows[i0 - 1][1] - 1
    span = [d for d in raw.cal if rows[i0 - 1][0] < d <= rows[i0 + 1][0]]
    rm = 1.0
    for d in span:
        rm *= 1 + raw.rm[d]
    out['ABS_CAR'] = abs(r01 - (rm - 1))
    return out


def ent2(p):
    return -sum(x * math.log2(x) for x in p if x > 0)


def js2(p, q):
    m = [(a + b) / 2 for a, b in zip(p, q)]
    return ent2(m) - (ent2(p) + ent2(q)) / 2


def qd_loop(counts):
    """修正平方距离的逐对手算：counts 是每篇研报五大类计数的列表。"""
    rows = [list(map(int, c)) for c in counts if sum(c) >= 2]
    out = dict(n_qd=len(rows), units_mean_qd=(sum(sum(r) for r in rows) / len(rows)) if rows else None)
    if len(rows) < 3:
        return out | dict(QD_S=None, QD_S_B5=None)
    S = []
    for r in rows:
        m = sum(r)
        S.append(sum(n * (n - 1) for n in r) / (m * (m - 1)))
    tot, k = 0.0, 0
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            mi, mj = sum(rows[i]), sum(rows[j])
            c = sum((a / mi) * (b / mj) for a, b in zip(rows[i], rows[j]))
            tot += (S[i] + S[j]) / 2 - c
            k += 1
    v = tot / k
    return out | dict(QD_S=v, QD_S_B5=v if len(rows) >= 5 else None)


def qd_simulation(res, n_pairs=200000, seed=20241231):
    """同分布 / 不同分布的多项抽样下 D_ij 的均值。"""
    rng = np.random.default_rng(seed)
    p = np.array([0.45, 0.25, 0.15, 0.10, 0.05])
    q = np.array([0.10, 0.15, 0.20, 0.25, 0.30])
    for m in (2, 3, 5, 10):
        for tag, a, b in (('同分布', p, p), ('不同分布', p, q)):
            X = rng.multinomial(m, a, size=n_pairs).astype(float)
            Y = rng.multinomial(m, b, size=n_pairs).astype(float)
            Sx = (X * (X - 1)).sum(axis=1) / (m * (m - 1))
            Sy = (Y * (Y - 1)).sum(axis=1) / (m * (m - 1))
            D = (Sx + Sy) / 2 - ((X / m) * (Y / m)).sum(axis=1)
            target = 0.5 * float(((a - b) ** 2).sum())
            mc = D.std(ddof=1) / math.sqrt(n_pairs)
            res.append(dict(item=f'模拟 m = {m}，{tag}：D 的均值（目标 {target:.5f}，蒙特卡洛标准误 {mc:.5f}）', mine=float(D.mean()), output=target,
                            ok=abs(float(D.mean()) - target) <= 4 * mc))


def event_js(rep, code, D, window=105):
    Dt = pd.Timestamp(D)
    g = rep[rep.stock_code.str[:6] == code].copy()
    dt = pd.to_datetime(g.date, format='%Y%m%d')
    g = g[(dt < Dt) & (dt >= Dt - pd.Timedelta(days=window))] if window is not None else g[dt < Dt]
    g = g.sort_values(['broker', 'date', 'CREAT_TM', 'SEQ', 'report_id'], na_position='first')
    sel = g.groupby('broker').tail(1)
    out = dict(n_sel=len(sel), ids=set(sel.report_id), counts=sel[[f'm_{s}' for s in SUF]].to_numpy().tolist())
    ne = sel[sel.m > 0]
    out['n_sel_nonempty'] = len(ne)
    if len(sel):
        out['AGE_MEAN'] = float((Dt - pd.to_datetime(sel.date, format='%Y%m%d')).dt.days.mean())
    if len(sel) >= 2:
        D5 = (sel[[f'm_{s}' for s in SUF]].to_numpy() > 0).astype(float)
        out['SD_MEAN_S'] = float(np.mean([np.std(D5[:, k], ddof=1) for k in range(5)]))
    if len(ne):
        M = ne[[f'm_{s}' for s in SUF]].to_numpy(float)
        out['units_mean'] = float(M.sum(axis=1).mean())
        tot = M.sum(axis=0) / M.sum()
        out['ENT_POOL'] = ent2(tot)
        W = M / M.sum(axis=1, keepdims=True)
        if len(ne) >= 3:
            v = [js2(W[i], W[j]) for i in range(len(W)) for j in range(i + 1, len(W))]
            out['JS_S'] = float(np.mean(v))
    return out


def month_turn(raw, code, m):
    rows = raw.rows[code]
    p = pd.Period(m, 'M')
    def rng(a, b):
        return [r for r in rows if a <= r[0] <= b and r[2] > 0 and r[3] > 0]
    nxt = p + 1
    fmt = lambda q, end: (q.end_time if end else q.start_time).strftime('%Y%m%d')  # noqa: E731
    n = rng(fmt(nxt, 0), fmt(nxt, 1))
    c = rng(fmt(p, 0), fmt(p, 1))
    pr = rng(fmt(p - 11, 0), fmt(p, 1))
    out = dict(n_next=len(n), n_cur=len(c))
    if n:
        out['TURN_NEXT'] = sum(r[2] / r[4] for r in n) / len(n)
        out['MONEY_NEXT'] = sum(r[2] for r in n) / len(n)
    if c:
        out['TURN_CUR'] = sum(r[2] / r[4] for r in c) / len(c)
    out['MONEY_PREV12'] = sum(r[2] for r in pr) / len(pr)
    last = lambda day: [r for r in rows if r[0] <= day][-1]  # noqa: E731
    out['RET_CUR'] = last(fmt(p, 1))[1] / last(fmt(p - 1, 1))[1] - 1
    idx = [i for i, r in enumerate(rows) if fmt(p, 0) <= r[0] <= fmt(p, 1) and i >= 1]
    rets = [rows[i][1] / rows[i - 1][1] - 1 for i in idx]
    out['RET_SD_CUR'] = float(np.std(rets, ddof=1))
    return out


def demean_drop_single(d, g):
    while True:
        cnt = d.groupby(g)[g].transform('size')
        if (cnt > 1).all():
            return d
        d = d[cnt > 1]


def main():
    res = []
    ev = pd.read_parquet(OUT / 'events.parquet')
    P = pd.read_parquet(OUT / 'panel_month.parquet')
    rep = pd.read_parquet(UP / 'reports.parquet')
    # 挑事件
    pick = []
    for cond in (ev.merged == 1, ev.type == '2024半年报', ev.type == '2024三季报', ev.type == '2023年报', ev['sample'] == 'supp',
                 ev.D_is_month_end_plus1):
        cand = ev[cond & ev.AV_MA_01.notna() & ev.JS_S.notna()]
        pick += list(cand.sample(min(2, len(cand)), random_state=7).index)
    E = ev.loc[sorted(set(pick))]
    codes = set(E.code) | set(P.code.sample(6, random_state=3))
    raw = Raw(codes, '20230101', '20250630')
    for _, e in E.iterrows():
        m = event_dv(raw, e)
        res.append(dict(item=f'{e.event_id} day0', mine=m['day0'], output=e.day0, ok=m['day0'] == e.day0))
        for k in ('AV_MA_01', 'AV_MA_02', 'AV_MA_M11', 'AV_RAW_01', 'AV_VOL_01', 'TURN_BASE', 'VOL_BASE', 'MKCAP_M11', 'ABS_CAR'):
            check(f'{e.event_id} {k}', nanv(m.get(k)), nanv(e[k]), res)
        j = event_js(rep, e.code, e.D)
        for k in ('n_sel', 'n_sel_nonempty', 'AGE_MEAN', 'SD_MEAN_S', 'units_mean', 'ENT_POOL', 'JS_S'):
            check(f'{e.event_id} {k}', nanv(j.get(k)), nanv(e[k]), res)
    # 公司月
    Pp = P[P.code.isin(codes)].sample(8, random_state=5)
    for _, r in Pp.iterrows():
        m = month_turn(raw, r.code, r.month)
        for k in ('n_next', 'n_cur', 'TURN_NEXT', 'MONEY_NEXT', 'TURN_CUR', 'MONEY_PREV12', 'RET_CUR', 'RET_SD_CUR'):
            check(f'{r.code} {r.month} {k}', nanv(m.get(k)), nanv(r[k]), res)
    # 设定①的系数
    re_ = pd.read_csv(OUT / 'reg_event.csv', encoding='utf-8-sig')
    Em = ev[(ev['sample'] == 'main') & ev.JS_S.notna()]
    for x in ('JS_S', 'EJS_S', 'SD_MEAN_S'):
        d = Em[['AV_MA_01', x, 'date0']].dropna()
        d = demean_drop_single(d, 'date0')
        z = (d[x] - d[x].mean()) / d[x].std()
        yt = d.AV_MA_01 - d.groupby('date0').AV_MA_01.transform('mean')
        zt = z - z.groupby(d.date0).transform('mean')
        b = float((zt * yt).sum() / (zt * zt).sum())
        out = re_[(re_.x == x) & (re_.spec == 1)].iloc[0]
        check(f'甲设定① {x} 系数', b, float(out.coef), res, 1e-8)
        res.append(dict(item=f'甲设定① {x} 观测数', mine=len(d), output=int(out.n), ok=len(d) == int(out.n)))
    rm_ = pd.read_csv(OUT / 'reg_month.csv', encoding='utf-8-sig')
    for x in ('JS_S',):
        d = P[['LN_TURN_NEXT', x, 'LN_TURN_CUR', 'month']].dropna()
        z = (d[x] - d[x].mean()) / d[x].std()
        dm = lambda s: s - s.groupby(d.month).transform('mean')  # noqa: E731
        y, zz, c = dm(d.LN_TURN_NEXT), dm(z), dm(d.LN_TURN_CUR)
        # 再对 c 做 FWL
        ry = y - c * (c * y).sum() / (c * c).sum()
        rz = zz - c * (c * zz).sum() / (c * c).sum()
        b = float((rz * ry).sum() / (rz * rz).sum())
        out = rm_[(rm_.x == x) & (rm_.spec == 1)].iloc[0]
        check(f'乙设定① {x} 系数', b, float(out.coef), res, 1e-8)
    # 乙面板与月度研究逐格
    st = pd.read_parquet(UP / 'company_month_stock.parquet')
    S = st[(st.variant == 'S') & st.JS_S.notna()]
    mm = P.merge(S, on=['stock_code', 'month'], how='outer', indicator=True, suffixes=('', '_up'))
    res.append(dict(item='乙面板行数 = 月度 JS_S 有定义的公司月数', mine=len(P), output=len(S), ok=len(P) == len(S) and (mm._merge == 'both').all()))
    for k in ('JS_S', 'EJS_S', 'SD_MEAN_S', 'AFD_MAIN', 'ENT_POOL', 'n_sel_nonempty', 'units_mean', 'AGE_MEAN', 'LN_MKCAP'):
        a, b = mm[k].astype(float).to_numpy(), mm[f'{k}_up'].astype(float).to_numpy()
        bad = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
        res.append(dict(item=f'乙面板 {k} 逐格（{len(mm)} 格）不一致数', mine=bad, output=0, ok=bad == 0))
    # 月末次日 / 月末当天的事件与月度快照
    ss = pd.read_parquet(UP / 'stock_selected.parquet', columns=['variant', 'stock_code', 'month', 'report_id'])
    ss = ss[ss.variant == 'S']
    snap_ids = {k: set(g.report_id) for k, g in ss.groupby(['stock_code', 'month'])}
    Sfull = st[st.variant == 'S'].set_index(['stock_code', 'month'])
    for tag, shift in (('月末次日', 1), ('月末当天', 0)):
        col = 'D_is_month_end_plus1' if shift else 'D_is_month_end'
        sub = ev[ev[col]]
        n, same, js_eq, age1 = 0, 0, 0, 0
        for _, e in sub.iterrows():
            mth = (pd.Timestamp(e.D) - pd.Timedelta(days=shift)).strftime('%Y-%m')
            key = (e.stock_code, mth)
            if mth > '2024-12' or key not in snap_ids:
                continue
            n += 1
            j = event_js(rep, e.code, e.D)
            same += j['ids'] == snap_ids[key]
            u = Sfull.loc[key]
            js_eq += (pd.isna(e.JS_S) and pd.isna(u.JS_S)) or (abs(e.JS_S - u.JS_S) < 1e-12 if pd.notna(e.JS_S) and pd.notna(u.JS_S) else False)
            age1 += abs(e.AGE_MEAN - u.AGE_MEAN - 1) < 1e-9
        if shift:
            res.append(dict(item=f'D = {tag}的事件（{n} 个）：入选研报与月度快照相同', mine=same, output=n, ok=same == n))
            res.append(dict(item=f'D = {tag}的事件：JS_S 相同', mine=js_eq, output=n, ok=js_eq == n))
            res.append(dict(item=f'D = {tag}的事件：AGE_MEAN 恰好大 1 天', mine=age1, output=n, ok=age1 == n))
        else:
            res.append(dict(item=f'D = {tag}的事件（{n} 个，只报告）：入选研报与月度快照相同的个数', mine=same, output=n, ok=True))
            res.append(dict(item=f'D = {tag}的事件（只报告）：JS_S 相同的个数', mine=js_eq, output=n, ok=True))
    # 七 修正平方距离的逐对手算
    qd_ev = ev[ev.QD_S.notna()]
    qd_pick = sorted(set(qd_ev.sample(8, random_state=11).index) | set(qd_ev[qd_ev.n_qd >= 5].sample(2, random_state=12).index)
                     | set(ev[ev.JS_S.notna() & ev.QD_S.isna()].sample(2, random_state=13).index))
    for _, e in ev.loc[qd_pick].iterrows():
        for suf, w in (('', 105), ('_WALL', None), ('_W180', 180)):
            q = qd_loop(event_js(rep, e.code, e.D, w)['counts'])
            for k in ('QD_S', 'QD_S_B5', 'n_qd', 'units_mean_qd'):
                check(f'{e.event_id} {k}{suf}（逐对手算）', nanv(q[k]), nanv(e[f'{k}{suf}']), res, 1e-10)
    es = pd.read_parquet(OUT / 'event_selected.parquet')
    for eid in ev.loc[qd_pick, 'event_id']:
        q = qd_loop(es[es.event_id == eid][[f'm_{s}' for s in SUF]].to_numpy().tolist())
        check(f'{eid} QD_S（由 event_selected.parquet 逐对手算）', nanv(q['QD_S']), nanv(ev.set_index('event_id').QD_S[eid]), res, 1e-10)
    ssq = pd.read_parquet(UP / 'stock_selected.parquet')
    ssq = ssq[ssq.variant == 'S']
    pq_pick = pd.concat([P[P.QD_S.notna()].sample(8, random_state=21), P[P.QD_S.isna()].sample(2, random_state=22)])
    for _, r in pq_pick.iterrows():
        g = ssq[(ssq.stock_code == r.stock_code) & (ssq.month == r.month)]
        q = qd_loop(g[[f'm_{s}' for s in SUF]].to_numpy().tolist())
        for k in ('QD_S', 'QD_S_B5', 'n_qd', 'units_mean_qd'):
            check(f'{r.stock_code} {r.month} {k}（逐对手算）', nanv(q[k]), nanv(r[k]), res, 1e-10)
    # 八 模拟
    qd_simulation(res)
    # 九 QD_S 的设定①系数
    d = Em[['AV_MA_01', 'QD_S', 'date0']].dropna()
    d = demean_drop_single(d, 'date0')
    z = (d.QD_S - d.QD_S.mean()) / d.QD_S.std()
    yt = d.AV_MA_01 - d.groupby('date0').AV_MA_01.transform('mean')
    zt = z - z.groupby(d.date0).transform('mean')
    b = float((zt * yt).sum() / (zt * zt).sum())
    out = re_[(re_.x == 'QD_S') & (re_.spec == 1)].iloc[0]
    check('甲设定① QD_S 系数', b, float(out.coef), res, 1e-8)
    res.append(dict(item='甲设定① QD_S 观测数', mine=len(d), output=int(out.n), ok=len(d) == int(out.n)))
    d = P[['LN_TURN_NEXT', 'QD_S', 'LN_TURN_CUR', 'month']].dropna()
    z = (d.QD_S - d.QD_S.mean()) / d.QD_S.std()
    dm = lambda s: s - s.groupby(d.month).transform('mean')  # noqa: E731
    y, zz, c = dm(d.LN_TURN_NEXT), dm(z), dm(d.LN_TURN_CUR)
    ry = y - c * (c * y).sum() / (c * c).sum()
    rz = zz - c * (c * zz).sum() / (c * c).sum()
    b = float((rz * ry).sum() / (rz * rz).sum())
    out = rm_[(rm_.x == 'QD_S') & (rm_.spec == 1)].iloc[0]
    check('乙设定① QD_S 系数', b, float(out.coef), res, 1e-8)
    res.append(dict(item='乙设定① QD_S 观测数', mine=len(d), output=int(out.n), ok=len(d) == int(out.n)))
    r = pd.DataFrame(res)
    r.to_csv(OUT / 'selfcheck.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    bad = r[~r.ok]
    print(f'检查 {len(r)} 项，不一致 {len(bad)} 项')
    if len(bad):
        print(bad.to_string())
    p = OUT / 'manifest.json'
    man = json.loads(p.read_text(encoding='utf-8'))
    man['selfcheck'] = dict(n_checks=len(r), n_mismatch=len(bad), file='selfcheck.csv',
                            mismatches=bad.astype(str).to_dict('records'), events_checked=list(E.event_id),
                            company_months_checked=[f'{a} {b}' for a, b in zip(Pp.code, Pp.month)])
    p.write_text(json.dumps(man, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
