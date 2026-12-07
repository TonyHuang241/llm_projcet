"""category_semdiv_monthly 的独立自检（pipeline.run 最后调用，结果写 selfcheck.csv；也可单独运行）。

不 import 本研究的 pipeline、h12 的 pipeline，也不调用 category_divergence_monthly、category_earnsem_event 里算这些量的函数；只读输出文件
（panel.parquet、reg.csv、reg_terms.csv、fm.csv、desc_corr.csv）、原始成品（edges / nodes 表、category_divergence_monthly 的 reports.parquet、
category_earnsem_event 的向量缓存）和 h12 的输出（比对用），用 numpy / pandas 重算：
  一  面板的公司月与 h12 相同；被解释变量、LN_MKCAP、sw、CD 等共用列与 h12 面板逐格相同；
  二  五类各自：自选当月入选研报（每家券商最新一份）、K^c、NF^c、AGE^c、LN_K、LN_NF、发布日范围、自算 mu_c 和研报向量后的 SIM^c，全部公司月；
      K^c、NF^c 与 reports.parquet 的 m_c 列按同样选法得到的篇数、均值一致；DIV = −SIM 和门槛构造；
  三  EARN 一类的面板列、全部回归（主、门槛、恒等、稳健性）、控制变量系数、逐月截面与 h12 当前输出逐格相同；
  四  五类主回归 DIV_c_K3 × 8 × ②③④（共 120 个）的系数、t、观测数、聚类数用 numpy 重算（h12 自检的 own_reg，它不依赖任何 pipeline）；
      不可估计的行确实样本不足；EXRET 恒等；五类 DIV 两两相关系数重算。

    python -m src.studies.category_semdiv_monthly.selfcheck
"""
import numpy as np
import pandas as pd

from src.studies.category_earnsem_monthly_h12.selfcheck import mend, own_reg, same, unit

CLS = ['REV', 'COST', 'EXP', 'EARN', 'VAL']
CAT = {'REV': '收入', 'COST': '成本与毛利', 'EXP': '费用', 'EARN': '盈利与业绩', 'VAL': '公司估值'}
YS = ['AFD_H1_NEXT_W', 'AFD_H2_NEXT_W', 'RET_NEXT', 'AR_CAPM_NEXT', 'AR_FF3_NEXT', 'LN_VOL_NEXT', 'LN_IVOL_NEXT', 'AB_NEXT']
FES = {2: ['month'], 3: ['month', 'sw'], 4: ['stock_code', 'month']}
H12_CLASS = ['K', 'NF', 'AGE', 'SEL_DATE_MIN', 'SEL_DATE_MAX', 'SIM', 'SIM_C100', 'SIM_SOFT', 'DIV', 'DIV_SOFT', 'DIV_C100', 'DIV_K2', 'DIV_K3',
             'DIV_K5', 'DIV_SOFT_K3', 'DIV_C100_K3', 'LN_K', 'LN_NF']
GEN = ['SIM', 'DIV', 'DIV_K2', 'DIV_K3', 'DIV_K5', 'K', 'NF', 'AGE', 'LN_K', 'LN_NF', 'SEL_DATE_MIN', 'SEL_DATE_MAX']


def cn(g, c):
    return f'DIV_{c}_{g[4:]}' if g.startswith('DIV_K') else f'{g}_{c}'


def my_select(sample, version):
    """自己选：发布日在 2024 年某月 t，每家公司每家券商按 date、CREAT_TM、SEQ、report_id 取最后一份（缺失排最前）。"""
    from src.config import study_dir
    xr = pd.read_parquet(study_dir('category_divergence_monthly', sample, version) / 'reports.parquet',
                         columns=['report_id', 'stock_code', 'date', 'broker', 'CREAT_TM', 'SEQ'] + [f'm_{c}' for c in CLS])
    xr = xr.sort_values(['stock_code', 'broker', 'date', 'CREAT_TM', 'SEQ', 'report_id'], kind='mergesort', na_position='first')
    xr['ym'] = xr.date.str[:4] + '-' + xr.date.str[4:6]
    return xr.groupby(['stock_code', 'ym', 'broker'], sort=False).tail(1)


def my_class(c, edges, nodes, texts, Vf, sel):
    """类别 c：自算 mu_c、研报向量，每个有当月研报的公司月一行（n_sel、K、NF、AGE、dmin、dmax、SIM、K_M、NF_M）。"""
    seeds = nodes[nodes.is_seed.astype(bool) & (nodes.category == CAT[c])][['report_id', 'node']].drop_duplicates()
    e = edges.merge(seeds.rename(columns={'node': 'effect'}), on=['report_id', 'effect'])[['report_id', 'cause']].drop_duplicates()
    ti = {t: i for i, t in enumerate(texts)}
    e['i'] = e.cause.map(ti)
    nmiss = int(e.i.isna().sum())
    e = e.dropna(subset=['i'])
    mu = Vf[e.i.to_numpy(int)].mean(axis=0)
    Cc = unit(Vf - mu)
    rv = {r: g.to_numpy(int) for r, g in e.groupby('report_id').i}
    mcol = f'm_{c}'
    sel = sel.assign(_in=sel.report_id.isin(set(rv)))
    rows = []
    for (sc, m), g in sel.groupby(['stock_code', 'ym'], sort=False):
        rec = dict(stock_code=sc, month=m, n_sel=len(g))
        ge = g[g._in]
        k = len(ge)
        gm = g[g[mcol] > 0]
        rec['K'], rec['K_M'] = k, len(gm)
        if len(gm):
            rec['NF_M'] = float(gm[mcol].mean())
        if k:
            rec['AGE'] = float((mend(m) - pd.to_datetime(ge.date, format='%Y%m%d')).dt.days.mean())
            rec['NF'] = float(np.mean([len(rv[r]) for r in ge.report_id]))
            rec['dmin'], rec['dmax'] = ge.date.min(), ge.date.max()
            rec['same_set'] = set(ge.report_id) == set(gm.report_id)
        if k >= 2:
            U = unit(np.vstack([Cc[rv[r]].mean(axis=0) for r in ge.report_id]))
            S = U @ U.T
            rec['SIM'] = float(S[np.triu_indices(k, 1)].mean())
        rows.append(rec)
    out = pd.DataFrame(rows).rename(columns={k: f'{k}_mine' for k in ('n_sel', 'K', 'AGE', 'NF', 'SIM')})
    for k in ('AGE_mine', 'NF_mine', 'SIM_mine', 'NF_M', 'dmin', 'dmax', 'same_set'):
        if k not in out:
            out[k] = np.nan
    return out, nmiss


def run_checks(out, sample='hs300_full', version='v3'):
    from src.config import study_dir
    from src.graph.load import read_table
    rows = []

    def chk(item, ok, detail=''):
        rows.append(dict(item=item, ok=bool(ok), detail=str(detail)))
        print(f'  自检 {"通过" if ok else "不通过"}：{item}（{detail}）')

    P = pd.read_parquet(out / 'panel.parquet')
    reg = pd.read_csv(out / 'reg.csv', encoding='utf-8-sig')
    terms = pd.read_csv(out / 'reg_terms.csv', encoding='utf-8-sig')
    fm = pd.read_csv(out / 'fm.csv', encoding='utf-8-sig')
    corr = pd.read_csv(out / 'desc_corr.csv', encoding='utf-8-sig')
    hd = study_dir('category_earnsem_monthly_h12', sample, version)
    Hp = pd.read_parquet(hd / 'panel.parquet')
    Hr = pd.read_csv(hd / 'reg.csv', encoding='utf-8-sig')
    Ht = pd.read_csv(hd / 'reg_terms.csv', encoding='utf-8-sig')
    Hf = pd.read_csv(hd / 'fm.csv', encoding='utf-8-sig')

    # 一 面板与共用列
    ok = len(P) == 3912 and P.code.nunique() == 326 and not P.duplicated(['code', 'month']).any() and \
        (P[['code', 'stock_code', 'month']].to_numpy() == Hp[['code', 'stock_code', 'month']].to_numpy()).all()
    chk('一 面板 326 家公司 × 12 个月、无重复，公司月及顺序与 h12 面板相同', ok, f'{len(P)} 行、{P.code.nunique()} 家')
    shared = [c for c in Hp.columns if c not in H12_CLASS]
    nb = {c: int((~same(P[c], Hp[c], 0)[0]).sum()) if pd.api.types.is_numeric_dtype(Hp[c])
          else int(((P[c].isna() != Hp[c].isna()) | (P[c].notna() & (P[c].astype(str) != Hp[c].astype(str)))).sum())
          for c in shared if c not in ('code', 'stock_code', 'month')}
    chk('一 被解释变量（AFD、RET、AR、VOL、AB 及当月值、替代版本、EXRET）、LN_MKCAP、sw、CD、n_sel、n_cd 等共用列与 h12 面板逐格相同',
        all(c in P for c in shared) and not any(nb.values()), f'{len(shared)} 列，不同的格 {sum(nb.values())} 个')

    # 二 五类自算
    from src.config import study_dir as sd
    cache = sd('category_earnsem_event', sample, version)
    texts = pd.read_parquet(cache / 'factor_texts.parquet').text.tolist()
    Vf = unit(np.load(cache / 'factor_vectors.npy').astype(np.float32))
    nodes = read_table('nodes', sample, columns=['node', 'is_seed', 'category'], version=version)
    edges = read_table('edges', sample, columns=['cause', 'effect', 'layer'], version=version)
    edges = edges[edges.layer == 0][['report_id', 'cause', 'effect']]
    sel = my_select(sample, version)
    mine = {}
    km_det, km_ok = [], True
    for c in CLS:
        E, nmiss = my_class(c, edges, nodes, texts, Vf, sel)
        jj = P.merge(E, on=['stock_code', 'month'], how='left', suffixes=('', '_mine'), validate='1:1')
        mine[c] = jj
        for col in ('n_sel_mine', 'K_mine', 'K_M'):
            jj[col] = jj[col].fillna(0)
        det, allok = [], nmiss == 0 and len(E[E.month.str[:4] == '2024']) == int(jj.n_sel_mine.gt(0).sum())
        for g, mcol, tol in (('n_sel', 'n_sel_mine', 0), ('K', 'K_mine', 0), ('AGE', 'AGE_mine', 1e-12), ('NF', 'NF_mine', 1e-12)):
            pcol = g if g == 'n_sel' else cn(g, c)
            ok, _ = same(jj[mcol], jj[pcol], tol)
            allok &= ok.all()
            det.append(f'{g} 不一致 {int((~ok).sum())}')
        for g, v in (('LN_K', np.log(jj.K_mine.where(jj.K_mine > 0))), ('LN_NF', np.log(jj.NF_mine))):
            ok, _ = same(v, jj[cn(g, c)], 1e-12)
            allok &= ok.all()
            det.append(f'{g} 不一致 {int((~ok).sum())}')
        k1 = jj[cn('K', c)] >= 1
        ym = jj.month.str.replace('-', '')
        din = (jj[cn('SEL_DATE_MIN', c)].str[:6] == ym) & (jj[cn('SEL_DATE_MAX', c)].str[:6] == ym)
        dok = din[k1].all() and (jj.loc[k1, 'dmin'] == jj.loc[k1, cn('SEL_DATE_MIN', c)]).all() and (jj.loc[k1, 'dmax'] == jj.loc[k1, cn('SEL_DATE_MAX', c)]).all()
        m2 = jj[cn('K', c)] >= 2
        sok, sdd = same(jj.loc[m2, 'SIM_mine'], jj.loc[m2, cn('SIM', c)], 1e-6)
        sok = sok.all() and jj.loc[~m2, cn('SIM', c)].isna().all()
        chk(f'二 {c}（{CAT[c]}）全部 3912 个公司月自选当月入选研报，重算 n_sel、K、AGE、NF、LN_K、LN_NF、发布日范围（都在月 t 内）和 SIM（自算 mu_c，float32，差 ≤ 1e−6）',
            allok and dok and sok, '；'.join(det) + f'；K ≥ 1 {int(k1.sum())} 个、发布日不在月内 {int((~din[k1]).sum())}；K ≥ 2 {int(m2.sum())} 个、SIM 最大差 {sdd:.2e}；'
            f'因素不在缓存文本里 {nmiss} 个')
        okk = (jj.K_mine == jj.K_M).all() and same(jj.NF_mine, jj.NF_M, 1e-12)[0].all() and jj.loc[k1, 'same_set'].astype(bool).all()
        km_ok &= bool(okk)
        km_det.append(f'{c}: K≠K_m {int((jj.K_mine != jj.K_M).sum())}、NF≠均值 m {int((~same(jj.NF_mine, jj.NF_M, 1e-12)[0]).sum())}')
    chk('二 五类 K^c、NF^c 与 reports.parquet 的 m_c 列按同样选法得到的篇数（m_c > 0）、均值逐格一致，入选研报集合相同', km_ok, '；'.join(km_det))
    dok, det = True, []
    for c in CLS:
        d = P[cn('DIV', c)]
        ok = same(d, -P[cn('SIM', c)], 0)[0].all()
        for th, n in (('K2', 2), ('K3', 3), ('K5', 5)):
            ok &= same(P[cn(f'DIV_{th}', c)], d.where(P[cn('K', c)] >= n), 0)[0].all()
        dok &= bool(ok)
        det.append(f'{c} K2/K3/K5 = {int(P[cn("DIV_K2", c)].notna().sum())}/{int(P[cn("DIV_K3", c)].notna().sum())}/{int(P[cn("DIV_K5", c)].notna().sum())}')
    chk('二 五类 DIV = −SIM，DIV_c_K2 / K3 / K5 的门槛构造正确', dok, '；'.join(det))

    # 三 EARN 与 h12
    nb = {g: int((~same(P[cn(g, 'EARN')], Hp[g], 0)[0]).sum()) if g[:3] != 'SEL' else
          int(((P[cn(g, 'EARN')].isna() != Hp[g].isna()) | (Hp[g].notna() & (P[cn(g, 'EARN')].astype(str) != Hp[g].astype(str)))).sum()) for g in GEN}
    chk('三 EARN 的面板列（SIM、DIV、DIV_K2 / K3 / K5、K、NF、AGE、LN_K、LN_NF、发布日范围）与 h12 面板逐格相同（差为 0）', not any(nb.values()), str(nb))
    key = ['group', 'threshold', 'case', 'spec', 'y']
    hr = Hr[Hr.group != 'measure']
    er = reg[reg.cls == 'EARN']
    j = hr.merge(er, on=key, suffixes=('_h', ''), how='outer', validate='1:1', indicator=True)
    cols = ['coef', 'se', 't', 'p', 'n', 'n_firms', 'n_months', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd', 'add_coef', 'add_t', 'add_p']
    bad = {c: int((~same(j[c], j[f'{c}_h'], 1e-12)[0]).sum()) for c in cols}
    md = max(float(np.nanmax(np.abs(j[c] - j[f'{c}_h']))) if j[c].notna().any() else 0.0 for c in cols)
    chk('三 EARN 的全部回归（主、门槛、恒等、稳健性）与 h12 的 reg.csv 逐格相同（系数、标准误、t、p、观测数、聚类数、单例、R²、附加项）',
        (j._merge == 'both').all() and len(j) == len(hr) and not any(bad.values()) and er.estimable.all(),
        f'{len(j)} 个回归、两边都有 {int((j._merge == "both").sum())}；不同的格 {sum(bad.values())}；最大差 {md:.1e}')
    kt = ['group', 'threshold', 'case', 'spec', 'y', 'term']
    ht = Ht[Ht.group != 'measure'].assign(term=lambda t: t.term.replace({'LN_K': 'LN_K_EARN', 'LN_NF': 'LN_NF_EARN', 'AGE': 'AGE_EARN', 'DIV_K3': 'DIV_EARN_K3',
                                                                          'DIV_K2': 'DIV_EARN_K2', 'DIV_K5': 'DIV_EARN_K5'}))
    jt = ht.merge(terms[terms.cls == 'EARN'], on=kt, suffixes=('_h', ''), how='outer', validate='1:1', indicator=True)
    tb = sum(int((~same(jt[c], jt[f'{c}_h'], 1e-12)[0]).sum()) for c in ('coef', 'se', 't', 'p', 'n'))
    chk('三 EARN 的 reg_terms（含全部控制变量）与 h12 逐格相同', (jt._merge == 'both').all() and tb == 0, f'{len(jt)} 行，不同的格 {tb}')
    hf = Hf.copy()
    ef = fm[fm.cls == 'EARN']
    jf = hf.merge(ef, on=['y', 'row', 'month'], suffixes=('_h', ''), how='outer', validate='1:1', indicator=True)
    fcols = ['coef', 'se', 't', 'p', 'n', 'n_obs_month', 'n_months', 'n_pos', 'n_neg', 'n_min', 'n_max']
    fb = sum(int((~same(jf[c], jf[f'{c}_h'], 1e-12)[0]).sum()) for c in fcols)
    ub = int((jf.loc[jf.row == 'month', 'used'].astype(bool) != jf.loc[jf.row == 'month', 'used_h'].astype(bool)).sum())
    chk('三 EARN 的逐月截面（逐月系数、所用月份、汇总均值、t、正负月数）与 h12 的 fm.csv 逐格相同', (jf._merge == 'both').all() and fb == 0 and ub == 0,
        f'{len(jf)} 行，不同的格 {fb}，所用月份不同 {ub}')

    # 四 回归重算
    ctrl_g = ['LN_MKCAP', 'LN_K', 'LN_NF', 'AGE']
    for c in CLS:
        G = P.assign(**{g: P[cn(g, c)] for g in GEN})
        bad, n, ne, mb, mt = [], 0, 0, 0.0, 0.0
        for y in YS:
            for no, fe in FES.items():
                r = reg[(reg.cls == c) & (reg.group == 'main') & (reg.y == y) & (reg.spec == no)].iloc[0]
                n += 1
                if not r.estimable:
                    ne += 1
                    continue
                b0, t0, n0, g0 = own_reg(G, y, 'DIV_K3', ctrl_g, fe)
                mb, mt = max(mb, abs(b0 - r.coef)), max(mt, abs(t0 - r.t))
                if not (abs(b0 - r.coef) < 1e-8 * max(1, abs(r.coef)) and abs(t0 - r.t) < 1e-6 and n0 == r.n and g0 == r.n_clusters):
                    bad.append(f'{y} {no}: {b0:.8f}/{t0:.6f}/{n0}/{g0} vs {r.coef:.8f}/{r.t:.6f}/{r.n}/{r.n_clusters}')
        chk(f'四 {c} 主回归 DIV_{c}_K3 × 8 × ②③④ 共 {n} 个（其中可估计 {n - ne} 个）的系数、t、观测数、聚类数用 numpy 重算一致', not bad,
            '；'.join(bad) or f'系数最大差 {mb:.1e}，t 最大差 {mt:.1e}；不可估计 {ne} 个另在下面核对')

    # 不可估计的行：独立判断样本确实不足
    ne = reg[~reg.estimable]
    wrong = []
    for _, r in ne.iterrows():
        G = P.assign(**{g: P[cn(g, r.cls)] for g in GEN})
        if r.case == 'drop_dec':
            G = G[G.month != '2024-12']
        elif r.case == 'drop_q1':
            G = G[~G.month.isin(['2024-01', '2024-02', '2024-03'])]
        fe = FES[int(r.spec)]
        ctrl = ctrl_g + ([r.add_term] if isinstance(r.add_term, str) and r.add_term else [])
        d = G[list(dict.fromkeys([r.y, 'DIV_K3' if r.threshold == 'K3' else f'DIV_{r.threshold}'] + ctrl + fe + ['stock_code']))].dropna()
        while True:
            bad = np.zeros(len(d), dtype=bool)
            for f in fe:
                bad |= d.groupby(f)[f].transform('size').to_numpy() == 1
            if not bad.any():
                break
            d = d[~bad]
        k = 2 + len(ctrl) + sum(d[f].nunique() - 1 for f in fe) if len(d) else 0
        xcol = 'DIV_K3' if r.threshold == 'K3' else f'DIV_{r.threshold}'
        insufficient = len(d) < 1 + len(ctrl) + 5 or len(d) <= k or d.stock_code.nunique() < 2 or (len(d) and d[xcol].std() == 0)
        if not (insufficient and np.isnan(r.coef) and isinstance(r.note, str) and r.note.startswith('不可估计')):
            wrong.append(f'{r.cls} {r.group} {r.case} {r.spec} {r.y}: n={len(d)}, k={k}')
    chk('四 reg.csv 中不可估计的行（estimable = False）系数为空、写明原因，且独立重算的样本确实不足（去缺失、剔除单例后 n < 控制变量数 + 6，或 n ≤ 参数个数，或聚类数 < 2）',
        not wrong, f'不可估计 {len(ne)} 个；' + ('；'.join(wrong[:10]) or '全部确认') + '；按类 ' + str(ne.groupby('cls').size().to_dict()))
    det, iok = [], True
    for c in CLS:
        for th in ('K3', 'K2'):
            base = reg[(reg.cls == c) & reg.group.isin(['main', 'threshold']) & (reg.threshold == th) & (reg.y == 'RET_NEXT')].set_index('spec')
            for y in ('EXRET_RF_NEXT', 'EXRET_MKT_NEXT'):
                rr = reg[(reg.cls == c) & (reg.group == 'identity') & (reg.threshold == th) & (reg.y == y)].set_index('spec')
                for no in (2, 3, 4):
                    if not base.estimable[no]:
                        iok &= not rr.estimable[no]
                        continue
                    iok &= bool(abs(rr.coef[no] - base.coef[no]) < 1e-9 * max(1, abs(base.coef[no])) and abs(rr.t[no] - base.t[no]) < 1e-7 and rr.n[no] == base.n[no])
    chk('四 五类 EXRET_RF_NEXT、EXRET_MKT_NEXT 对 DIV 的系数、t、N 与 RET_NEXT 相同（K3、K2 × ②③④）', iok, '')
    cb = []
    for th in ('K3', 'K2', 'K5'):
        for i, a in enumerate(CLS):
            for b in CLS[i + 1:]:
                xa, xb = cn(f'DIV_{th}', a), cn(f'DIV_{th}', b)
                m = P[xa].notna() & P[xb].notna()
                r = corr[(corr.section == 'cross_class') & (corr.var1 == xa) & (corr.var2 == xb) & (corr.method == 'pearson')].iloc[0]
                v = np.corrcoef(P.loc[m, xa], P.loc[m, xb])[0, 1] if m.sum() >= 3 else np.nan
                if int(m.sum()) != r.n_pairs or not same([v], [r['corr']], 1e-10)[0].all():
                    cb.append(f'{xa}-{xb}')
    chk('四 desc_corr 中五类 DIV 两两 Pearson 相关系数和重合公司月数（K3、K2、K5）用 numpy 重算一致', not cb, '；'.join(cb) or '30 对全部一致')
    return pd.DataFrame(rows)


if __name__ == '__main__':
    from src.config import study_dir
    o = study_dir('category_semdiv_monthly', 'hs300_full', 'v3')
    c = run_checks(o)
    c.to_csv(o / 'selfcheck.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    print(f'{int(c.ok.sum())}/{len(c)} 通过')
