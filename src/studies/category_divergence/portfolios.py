"""category_divergence 的分组和组合日收益：framework_divergence 的 form_groups、daily_portfolios、sort_rows 依赖它的模块级常量
VARS（和分组样本条件 n ≥ 2），不能直接用于新变量，这里写成带参数的版本，逻辑逐行照搬；summarize、nw_t、add_holding、load_market
不依赖 VARS，直接 import 它的。另有 replicate_fd：用这里的函数重做 framework_divergence 的六个 SD，与它的输出逐值比较。"""
import numpy as np
import pandas as pd

from src.studies.framework_divergence import compute as fd

FREQS = fd.FREQS
N_BINS = fd.N_BINS
ROUND = fd.ROUND
HL = fd.HL
WEIGHTINGS = fd.WEIGHTINGS


def defined_notna(xp, v):
    """默认的“指标有定义”：该列非空（本研究的 JS 指标在券商数不足时已记空）。"""
    return xp[v].notna()


def form_groups(cp, variables, defined=defined_notna, extra=None, nd=ROUND):
    """fd.form_groups 的带参数版本。每个版本 × 期 × 指标五分位分组；分组样本 = defined(xp, v) 为真且持有期内至少有 1 个日收益。
    分组用的值是 round(指标, nd)（nd 为 None 时不四舍五入），指标均值也用它。extra：{特征列名: cp 的列名}，各组再加这些列的均值。
    返回 (成分表, 各组特征表, 各期 × 指标的计数列表)。"""
    extra = extra or {}
    mrows, grows, counts = [], [], []
    for f in FREQS:
        x = cp[cp.freq == f]
        for p in sorted(x.period.unique()):
            xp = x[x.period == p]
            for v in variables:
                ok = xp[defined(xp, v)]
                use = ok[ok.n_hold_days > 0]
                val = use[v].round(nd) if nd is not None else use[v]
                counts.append(dict(freq=f, period=p, variable=v, hold_period=fd.next_period(p), form_date=str(xp.form_date.iloc[0]),
                                   hold_start=str(xp.hold_start.iloc[0]), hold_end=str(xp.hold_end.iloc[0]),
                                   n_companies=len(xp), n_defined=len(ok), n_group_sample=len(use), n_dropped=len(ok) - len(use)))
                q = pd.qcut(val, N_BINS, labels=False, duplicates='drop')
                bins = sorted(q.dropna().unique())  # 实际非空的组，从低到高
                k = len(bins)
                for gi, b in enumerate(bins, 1):
                    sel = q == b
                    m = use[sel]
                    mrows.append(pd.DataFrame(dict(freq=f, period=p, variable=v, code=m.stock_code.str[:6].to_numpy(),
                                                   group=f'G{gi}', n_groups=k)))
                    rec = dict(freq=f, variable=v, period=p, hold_period=fd.next_period(p), n_groups=k, group=f'G{gi}',
                               n_stocks=len(m), mean_value=val[sel].mean(), mean_n_reports=m.n_reports.mean(),
                               mean_mkcap_yi=m.mkcap_form.mean() / 1e8)
                    rec.update({name: m[col].mean() for name, col in extra.items()})
                    grows.append(rec)
    members, groups = pd.concat(mrows, ignore_index=True), pd.DataFrame(grows)

    # 跨期均值（简单平均）
    agg = dict(n_periods=('period', 'size'), n_stocks=('n_stocks', 'mean'), mean_value=('mean_value', 'mean'),
               mean_n_reports=('mean_n_reports', 'mean'), mean_mkcap_yi=('mean_mkcap_yi', 'mean'))
    agg.update({name: (name, 'mean') for name in extra})
    gm = groups.groupby(['freq', 'variable', 'group'], sort=False).agg(**agg).reset_index()
    gm['period'], gm['hold_period'] = 'mean', ''
    gk = groups.groupby(['freq', 'variable']).n_groups.agg(lambda s: '/'.join(str(i) for i in sorted(s.unique())))
    gm['n_groups'] = [gk[(f, v)] for f, v in zip(gm.freq, gm.variable)]
    groups['n_periods'] = 1
    groups = pd.concat([groups, gm[groups.columns]], ignore_index=True)
    groups = sort_rows(groups, variables, ['period', 'group'])
    return members, groups, counts


def sort_rows(t, variables, rest):
    """fd.sort_rows 的带参数版本：按版本、指标（variables 的顺序）、period = mean 放最后、再按 rest 排序。"""
    order = {f: i for i, f in enumerate(FREQS)}
    vorder = {v: i for i, v in enumerate(variables)}
    t = t.assign(_f=t.freq.map(order), _v=t.variable.map(vorder), _p=t.period.eq('mean'))
    keys = ['_f', '_v', '_p'] + list(rest)
    return t.sort_values(keys, kind='stable').drop(columns=['_f', '_v', '_p']).reset_index(drop=True)


def daily_portfolios(cp, members, rets, cal, variables):
    """fd.daily_portfolios 的带参数版本（只有最后的排序用 variables 的顺序，其余逐行相同）。"""
    out = []
    for (f, p), mp in members.groupby(['freq', 'period'], sort=False):
        w = cp[(cp.freq == f) & (cp.period == p)].iloc[0]
        days = cal[(cal > w.form_date) & (cal <= w.hold_end)]
        rw = rets[(rets.date > w.form_date) & (rets.date <= w.hold_end)]
        for v, mv in mp.groupby('variable', sort=False):
            k = int(mv.n_groups.iloc[0])
            x = mv[['code', 'group']].merge(rw, on='code', how='inner')
            x['wr'] = x.ret * x.mk_lag
            a = x.groupby(['group', 'date']).agg(ew=('ret', 'mean'), wr=('wr', 'sum'), w=('mk_lag', 'sum'), n=('ret', 'size'))
            a['vw'] = a.wr / a.w
            full = pd.MultiIndex.from_product([[f'G{i}' for i in range(1, k + 1)], days], names=['group', 'date'])
            a = a.reindex(full)
            a['n'] = a.n.fillna(0).astype(int)
            n = a.n.unstack('group')
            for wt, col in zip(WEIGHTINGS, ('ew', 'vw')):
                s = a[col].unstack('group')
                for g in s.columns:
                    out.append(pd.DataFrame(dict(date=days, freq=f, variable=v, weighting=wt, group=g, period=p,
                                                 ret=s[g].reindex(days).to_numpy(), n_stocks=n[g].reindex(days).to_numpy())))
                if k >= 2:
                    hi, lo = f'G{k}', 'G1'
                    out.append(pd.DataFrame(dict(date=days, freq=f, variable=v, weighting=wt, group=HL, period=p,
                                                 ret=(s[hi] - s[lo]).reindex(days).to_numpy(),
                                                 n_stocks=(n[hi] + n[lo]).reindex(days).to_numpy())))
    d = pd.concat(out, ignore_index=True)
    gorder = {f'G{i}': i for i in range(1, N_BINS + 1)}
    gorder[HL] = N_BINS + 1
    d = d.assign(_f=d.freq.map({f: i for i, f in enumerate(FREQS)}), _v=d.variable.map({v: i for i, v in enumerate(variables)}),
                 _w=d.weighting.map({w: i for i, w in enumerate(WEIGHTINGS)}), _g=d.group.map(gorder))
    d = d.sort_values(['_f', '_v', '_w', '_g', 'date'], kind='stable').drop(columns=['_f', '_v', '_w', '_g'])
    return d.reset_index(drop=True)


def run_all(cp, rets, cal, variables, defined=defined_notna, extra=None):
    """分组 -> 组合日收益 -> 整段和分段统计（fd.summarize）。返回 (daily, summary, subperiod, groups, counts)。"""
    members, groups, counts = form_groups(cp, variables, defined, extra)
    daily = daily_portfolios(cp, members, rets, cal, variables)
    summary, sub = fd.summarize(daily)
    return daily, summary, sub, groups, counts


CSV_KW = dict(index=False, encoding='utf-8-sig', float_format='%.6f', lineterminator='\n')


def replicate_fd(sample, version, rets, cal):
    """用本文件的带参数函数，喂入 framework_divergence 输出的 company_period.parquet（六个 SD、它的样本条件 n ≥ 2），重做
    portfolio_summary、subperiod_hl、groups，与它的输出 csv 比较：按同样的 csv 格式写成文本后逐字节比较，另做数值比较。
    只读它的输出，不写。返回核对信息（找不到它的输出时返回 None）。"""
    from src.config import study_dir
    src = study_dir('framework_divergence', sample, version)
    if not (src / 'company_period.parquet').exists():
        return None
    cp = pd.read_parquet(src / 'company_period.parquet')
    _, summary, sub, groups, _ = run_all(cp, rets, cal, fd.VARS, defined=lambda xp, v: xp.n_reports >= fd.MIN_N)
    info = {}
    for name, mine in (('portfolio_summary.csv', summary), ('subperiod_hl.csv', sub), ('groups.csv', groups)):
        ref_text = (src / name).read_bytes()
        mine_text = mine.to_csv(**CSV_KW).encode('utf-8-sig')
        ref = pd.read_csv(src / name, encoding='utf-8-sig')
        back = pd.read_csv(__import__('io').BytesIO(mine_text), encoding='utf-8-sig')
        same_shape = ref.shape == back.shape and list(ref.columns) == list(back.columns)
        num = ref.select_dtypes('number').columns
        maxdiff = float(np.nanmax(np.abs(ref[num].to_numpy(float) - back[num].to_numpy(float)))) if same_shape else None
        info[name] = dict(bytes_identical=ref_text == mine_text, same_shape=same_shape, rows=len(ref),
                          max_abs_diff_numeric=maxdiff)
    return info
