"""category_peer_momentum 的计算（口径见本目录 __init__.py）。

因素表和因素向量读 category_earnsem_event（load_factors、embed.factor_vectors 的缓存），研报表用 category_earnsem_monthly_h12.pipeline.load_reports，
申万一级行业读 h12 的 panel.parquet；月收益、分组、组合收益和均值检验用 category_divergence_monthly_returns.compute；Newey-West t 用
framework_divergence.compute.nw_t。都只调用、不修改。"""
import json
import math
import time

import numpy as np
import pandas as pd

from src.ols import t_pvalue
from src.studies.category_divergence_monthly_returns import compute as MR
from src.studies.category_earnsem_monthly_h12 import pipeline as H
from src.studies.framework_divergence import compute as fd

STUDY = 'category_peer_momentum'
UP_H12 = 'category_earnsem_monthly_h12'
UP_EVENT = 'category_earnsem_event'
CLS = ['REV', 'COST', 'EXP', 'EARN', 'VAL']
CLS_CAT = {'REV': '收入', 'COST': '成本与毛利', 'EXP': '费用', 'EARN': '盈利与业绩', 'VAL': '公司估值'}
KS = (5, 10)  # 第一个是主 K
FORM_MONTHS = [str(p) for p in pd.period_range('2024-12', '2025-11', freq='M')]  # 排序月 t；持有月 t+1 = 2025-01 … 2025-12
RET_FORMS = [str(pd.Period(FORM_MONTHS[0], 'M') - 1)] + FORM_MONTHS  # 月收益表的排序月：持有月 2024-12 … 2025-12
FM_SPECS = {'PR': ['PR'], 'PR+RET1': ['PR', 'RET1'], 'FULL': ['PR', 'RET1', 'INDRET', 'LN_MKCAP']}
CSV_KW = dict(index=False, encoding='utf-8-sig')


# ---------------------------------------------------------------- 公司向量与同伴（2024 全年研报，一次构建）
def factor_table(sample, version, report_ids):
    """因素表（report_id、category、cause，限样本研报）和因素向量矩阵（读事件版缓存，因素文本清单不同就停止）。"""
    from src.config import study_dir
    from src.studies.category_earnsem_event import embed as EM
    from src.studies.category_earnsem_event import pipeline as EV
    cache = study_dir(UP_EVENT, sample, version)
    fac = EV.load_factors(sample, version)
    texts = sorted(fac.cause.unique())
    ft = cache / 'factor_texts.parquet'
    if not ft.exists() or pd.read_parquet(ft).text.tolist() != texts:
        raise SystemExit(f'因素文本清单与事件版缓存 {ft} 不同，停止（不重新计算向量）')
    V0, info = EM.factor_vectors(texts, cache)
    if info.get('cached') is not True:
        raise SystemExit(f'因素向量没有从缓存读取：{info}')
    fac = fac[fac.report_id.isin(report_ids)].drop_duplicates(['report_id', 'category', 'cause'])
    fac = fac.assign(ix=fac.cause.map({t: i for i, t in enumerate(texts)}))
    return fac, V0, dict(info=info, cache=cache, n_texts=len(texts))


def firm_vectors(fac, V0, xr):
    """{类: (公司代码 Index, 公司向量矩阵)}。因素向量 a_x 减去该类全样本均值 mu_c（每次“研报 × 因素”出现各计一次）后不再单位化；
    研报向量 = 研报内各因素去中心向量的均值（不单位化）；公司向量 = 公司 2024 年全部含该类因素的研报向量的均值（不单位化）。"""
    code_of = xr.set_index('report_id').code
    out, cnt = {}, []
    for c in CLS:
        f = fac[fac.category == CLS_CAT[c]]
        mu = V0[f.ix.to_numpy()].mean(axis=0)
        rids = pd.Index(sorted(f.report_id.unique()))
        r = rids.get_indexer(f.report_id)
        Z = np.zeros((len(rids), V0.shape[1]))
        np.add.at(Z, r, V0[f.ix.to_numpy()] - mu)
        Z /= np.bincount(r, minlength=len(rids))[:, None]  # 研报向量
        firm = code_of.reindex(rids).to_numpy()
        codes = pd.Index(sorted(set(firm)))
        fi = codes.get_indexer(firm)
        G = np.zeros((len(codes), V0.shape[1]))
        np.add.at(G, fi, Z)
        nrep = np.bincount(fi, minlength=len(codes))
        G /= nrep[:, None]  # 公司向量
        out[c] = (codes, G, nrep)
        cnt.append(dict(cls=c, n_firms=len(codes), n_reports=len(rids), n_occurrences=len(f), n_distinct_factors=int(f.ix.nunique()),
                        reports_per_firm_mean=float(nrep.mean()), reports_per_firm_min=int(nrep.min()), reports_per_firm_max=int(nrep.max())))
    return out, pd.DataFrame(cnt)


def peers(fv, sw):
    """每类、每个 K：每家公司在该类有向量的其他公司中余弦相似度最高的 K 家（固定，2025 全年不变）。"""
    rows = []
    for c in CLS:
        codes, G, nrep = fv[c]
        n = np.linalg.norm(G, axis=1, keepdims=True)
        U = G / np.where(n > 0, n, 1)
        S = U @ U.T
        np.fill_diagonal(S, -np.inf)
        swv = sw.reindex(codes).to_numpy()
        order = np.argsort(-S, axis=1, kind='stable')
        off = ~np.eye(len(codes), dtype=bool)
        for i in range(len(codes)):
            for k in KS:
                for rank, j in enumerate(order[i, :k], 1):
                    rows.append(dict(cls=c, K=k, code=codes[i], peer=codes[j], rank=rank, sim=float(S[i, j]), same_ind=bool(swv[j] == swv[i]),
                                     sim_all_mean=float(S[i][off[i]].mean()), same_ind_all=float((swv[off[i]] == swv[i]).mean())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 信号
def signals(pe, rlast, sw):
    """排序月 t：PR = K 家同伴月 t 收益的等权均值（有收益的同伴至少 ceil(K/2) 家）；RET1 = 本公司月 t 收益；INDRET = 326 家中同一申万
    一级行业其他公司月 t 收益的均值。rlast：index = 代码，列 = 月 t，值 = 月 t 收益（小数）。"""
    ind = {}
    for m in FORM_MONTHS:
        t = pd.DataFrame({'r': rlast[m]}).join(sw.rename('sw'), how='inner').dropna()
        g = t.groupby('sw').r
        s, n = g.transform('sum'), g.transform('count')
        ind[m] = ((s - t.r) / (n - 1)).where(n > 1)
    rows = []
    for (c, k), g in pe.groupby(['cls', 'K'], sort=False):
        for m in FORM_MONTHS:
            pr = g.assign(r=g.peer.map(rlast[m])).groupby('code').r.agg(['mean', 'count'])
            pr = pr[pr['count'] >= math.ceil(k / 2)]
            rows.append(pd.DataFrame(dict(cls=c, K=k, month=m, code=pr.index, PR=pr['mean'].to_numpy(), n_peer_ret=pr['count'].to_numpy())))
    sig = pd.concat(rows, ignore_index=True)
    sig['RET1'] = [rlast[m].get(c, np.nan) for m, c in zip(sig.month, sig.code)]
    sig['INDRET'] = [ind[m].get(c, np.nan) for m, c in zip(sig.month, sig.code)]
    return sig


# ---------------------------------------------------------------- 分组与截面回归
def sorts(sig, sr, scode, mk):
    """每个 K × 类别按 PR 五分组；对照 OWN_<类别>：主 K 下该类的同一批公司月按本公司月 t 收益 RET1 五分组。"""
    summ, pms, grps, mems = [], [], [], []
    tasks = [(k, c, c, 'PR') for k in KS for c in CLS] + [(KS[0], f'OWN_{c}', c, 'RET1') for c in CLS]
    for k, key, c, var in tasks:
        s = sig[(sig.K == k) & (sig.cls == c)][['code', 'month', var]].dropna()
        s = s.assign(stock_code=s.code.map(scode)).merge(sr[['code', 'month', 'has_price']], on=['code', 'month'], how='left')
        s = s[s.has_price.fillna(False).astype(bool)].drop(columns='has_price')
        mem, counts, _ = MR.form_groups(s, [var], sr, key)
        if not all(q['sum_ok'] and q['all_nonempty'] for q in counts):
            raise SystemExit(f'K={k} {key}：分组计数不对')
        pm = MR.portfolio_monthly(mem)
        gt = MR.group_table(mem)
        summ.append(MR.summarize_monthly(pm, mk, gt).assign(K=k))
        pms.append(pm.assign(K=k))
        grps.append(gt.assign(K=k))
        mems.append(mem.assign(K=k))
    cat = lambda t: pd.concat(t, ignore_index=True)
    return cat(summ), cat(pms), cat(grps), cat(mems)


def fama_macbeth(sig, sr):
    """逐月 OLS：100 × 月 t+1 收益对月内标准化的解释变量；返回逐月系数表和汇总表（每个解释变量一行）。"""
    nxt = sr.loc[sr.has_price, ['code', 'month', 'ret', 'mkcap_form']].rename(columns={'ret': 'RET_NEXT'})
    nxt['LN_MKCAP'] = np.log(nxt.mkcap_form)
    monthly, summ = [], []
    for (c, k), x in sig.groupby(['cls', 'K'], sort=False):
        x = x.merge(nxt[['code', 'month', 'RET_NEXT', 'LN_MKCAP']], on=['code', 'month'], how='inner')
        for spec, xs in FM_SPECS.items():
            rows = []
            for m, g in x.groupby('month', sort=True):
                g = g[['RET_NEXT'] + xs].dropna()
                Z = ((g[xs] - g[xs].mean()) / g[xs].std(ddof=1)).to_numpy()
                X = np.column_stack([np.ones(len(g)), Z])
                y = g.RET_NEXT.to_numpy() * 100
                b = np.linalg.lstsq(X, y, rcond=None)[0]
                e = y - X @ b
                rows.append(dict(cls=c, K=k, spec=spec, month=m, n=len(g), r2=1 - (e @ e) / ((y - y.mean()) @ (y - y.mean())), const=b[0],
                                 **dict(zip(xs, b[1:]))))
            mm = pd.DataFrame(rows)
            monthly.append(mm)
            for term in ['const'] + xs:
                v = mm[term].to_numpy(float)
                T = len(v)
                t = v.mean() / (v.std(ddof=1) / math.sqrt(T))
                summ.append(dict(cls=c, K=k, spec=spec, term=term, coef=v.mean(), t=t, p=t_pvalue(t, T - 1), nw1_t=fd.nw_t(v, lag=1)[2],
                                 n_months=T, n_pos=int((v > 0).sum()), mean_n=mm.n.mean(), mean_r2=mm.r2.mean()))
    return pd.concat(monthly, ignore_index=True), pd.DataFrame(summ)


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.config import study_dir
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    fh = study_dir(UP_H12, sample, version) / 'panel.parquet'
    if not fh.exists():
        raise SystemExit(f'缺少 {fh}。请先运行 python run.py study {UP_H12}')
    sw = pd.read_parquet(fh, columns=['code', 'sw']).drop_duplicates('code').set_index('code').sw
    xr, codes, scode, frep = H.load_reports(sample, version)
    xr = xr.assign(code=xr.stock_code.str[:6])
    if not xr.date.str[:4].eq('2024').all():
        raise SystemExit('样本研报不全是 2024 年发布的')
    fac, V0, vinfo = factor_table(sample, version, set(xr.report_id))
    fv, cnt = firm_vectors(fac, V0, xr)
    pe = peers(fv, sw)
    print(f'公司向量和同伴完成（{time.perf_counter() - t0:.1f} 秒）')

    d, cal, _ = MR.load_market(MR.next_month(FORM_MONTHS[-1]))
    sr, _, _ = MR.stock_month_returns(d, cal, RET_FORMS)
    sr = sr[sr.code.isin(set(codes))].reset_index(drop=True)
    rlast = sr[sr.has_price].pivot(index='code', columns='hold_month', values='ret')  # 列 = 收益所在月 2024-12 … 2025-12
    mk = MR.market_monthly(sr, set(codes))
    mk = mk[mk.month.isin(FORM_MONTHS)]

    sig = signals(pe, rlast, sw)
    print(f'信号完成：{len(sig)} 行（{time.perf_counter() - t0:.1f} 秒）')
    summ, pm, grp, mem = sorts(sig, sr, scode, mk)
    fm_m, fm = fama_macbeth(sig, sr)

    ps = pe.groupby(['cls', 'K']).agg(n_firms=('code', 'nunique'), sim_peer=('sim', 'mean'), sim_all=('sim_all_mean', 'mean'),
                                      same_ind_peer=('same_ind', 'mean'), same_ind_all=('same_ind_all', 'mean'),
                                      n_distinct_peers=('peer', 'nunique')).reset_index()
    rho = sig.groupby(['cls', 'K', 'month']).apply(lambda g: pd.Series(dict(rho_pr_ret1=g.PR.corr(g.RET1, method='spearman'),
                                                                             rho_pr_indret=g.PR.corr(g.INDRET, method='spearman'))),
                                                    include_groups=False)
    ps = ps.merge(rho.groupby(['cls', 'K']).mean().reset_index(), on=['cls', 'K'])
    for f in out.iterdir():
        if f.is_file():
            f.unlink()
    pe.to_csv(out / 'peers.csv', **CSV_KW)
    sig.to_parquet(out / 'signal.parquet', index=False)
    mem.to_parquet(out / 'members.parquet', index=False)
    summ.to_csv(out / 'summary.csv', **CSV_KW)
    pm.to_csv(out / 'portfolio_monthly.csv', **CSV_KW)
    grp.to_csv(out / 'groups.csv', **CSV_KW)
    fm.to_csv(out / 'fm.csv', **CSV_KW)
    fm_m.to_csv(out / 'fm_monthly.csv', **CSV_KW)
    ps.to_csv(out / 'peer_stats.csv', **CSV_KW)
    cnt.to_csv(out / 'counts.csv', **CSV_KW)
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1),
               upstream=dict(reports=frep.as_posix(), factor_vector_cache=vinfo['cache'].as_posix(), h12_panel=fh.as_posix()),
               embedding=vinfo['info'],
               params=dict(ks=list(KS), peer_window='2024 年全年样本研报，一次构建、2025 年不变', form_months=FORM_MONTHS,
                           hold_months=[MR.next_month(m) for m in FORM_MONTHS], signal='同伴月 t 收益等权均值（有收益的同伴至少 ceil(K/2) 家）',
                           vectors='因素向量减类别均值、不单位化；研报向量 = 因素均值；公司向量 = 研报均值；相似度 = 公司向量余弦',
                           fm_specs=FM_SPECS, nw_lag=1))
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    print(f'输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
