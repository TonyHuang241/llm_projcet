"""专题研究 category_accuracy_rfe：五类财务逻辑链与预测准确度，被解释变量换成“与同行离散度比较”的相对预测误差。

与 category_accuracy 的唯一区别是被解释变量：这里用数据文件 data/forecast_errors.parquet 直接给出的
RFE180_NP_Hh = relative_fe_180 = (|A − F| − M180) / S180（净利润口径，h = 1、2；M180、S180 是 180 天窗口内同行绝对误差的中位数
和离散度，S180 的具体算法数据文件未附说明），category_accuracy 的主变量是 PMED180_NP_Hh = (|A − F| − M180) / M180。
样本、缩尾、逻辑链变量、控制变量、固定效应、标准误全部照搬 category_accuracy（只 import 它的函数，不改它，也不写它的输出目录）。

回归（都用主设定 firm+broker：公司 + 目标财年 + 券商固定效应，六个控制变量 + 同一窗口的 PeerLag，按公司聚类）
  single   每个回归只放一个 D_c（五类各自估计），不标准化；
  joint    五个 D_c 同时放入，不标准化（只用于和 category_accuracy 的 definitions 块核对）；
  a2       每个大类 c，样本限 D_c = 1，X = N_c（已在回归样本中 D_c = 1 的研报内缩尾），在估计样本内标准化。

输出在 output/studies/category_accuracy_rfe/<样本>_<版本>/：
    reg.csv        全部回归系数的长表（列同 category_accuracy 的 reg_all.csv，block 为 single / joint / a2；原始单位，没有乘 100）
    y_desc.csv     回归样本中 RFE180_NP_Hh 有定义的研报：篇数、公司数、缩尾后的均值和标准差、缩尾前的均值和标准差、五类 D_c 的占比
    n_desc.csv     分析二各估计样本中 N_c（缩尾后、标准化前）的篇数、均值、标准差
    selfcheck.csv  自检：回归样本与 category_accuracy 的 sample_report.parquet 逐格相同；joint 和 a2 与 category_accuracy 的
                   reg_all.csv（definitions 块、同一 Y）逐格相同；RFE180 与数据文件的 relative_fe_180 一致
    manifest.json

在仓库根目录运行：
    python run.py study category_accuracy_rfe
"""
STUDY = 'category_accuracy_rfe'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'
DEFN = 'RFE180'
HS = [1, 2]


def add_args(ap):
    ap.description = '五类财务逻辑链与预测准确度：被解释变量换成与同行离散度比较的相对预测误差 RFE180'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}')


def run(args):
    import time

    import numpy as np
    import pandas as pd

    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_accuracy import regressions as R
    from src.studies.category_accuracy import sample as S0
    from src.studies.forecast_accuracy import errors
    from src.studies.forecast_accuracy.regressions import y_sample

    samples.spec(args.sample)
    version_spec(args.version)
    out = study_dir(STUDY, args.sample, args.version)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ys = [errors.yname(DEFN, 'NP', h) for h in HS]
    spec = R.FE_MAIN

    S, D = S0.build(args.sample, args.version)
    print(f'研究范围 {len(S)} 篇，回归样本 {len(D)} 篇（{time.perf_counter() - t0:.1f} 秒）')

    rows, nds = [], []
    for y in ys:
        d = y_sample(D, y)
        for dv in S0.DV:
            rows.extend(R.one('a1', 'single', R.ALL, d, y, [dv], spec, standardize=False)[0])
        rows.extend(R.one('a1', 'joint', R.ALL, d, y, S0.DV, spec, standardize=False)[0])
    for c in S0.CATS:
        for y in ys:
            d = y_sample(D[D[S0.D_OF[c]] == 1], y)
            r, s = R.one('a2', 'a2', c, d, y, [S0.N_OF[c]], spec, standardize=True)
            rows.extend(r)
            if s is not None:
                x = D.loc[s.index, S0.N_OF[c]]
                nds.append({'category': c, 'Y': y, 'n': len(x), 'mean': float(x.mean()), 'sd': float(x.std())})
    reg = pd.DataFrame(rows, columns=R.COLS)
    assert not reg.duplicated(['analysis', 'block', 'category', 'Y', 'fe', 'X', 'term']).any()
    reg.to_csv(out / 'reg.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(nds).to_csv(out / 'n_desc.csv', index=False, encoding='utf-8-sig')

    yd = []
    for h, y in zip(HS, ys):
        g = D[D[y].notna()]
        yd.append({'Y': y, 'h': h, 'n_reports': len(g), 'n_firms': int(g.code.nunique()), 'mean': float(g[y].mean()),
                   'sd': float(g[y].std()), 'mean_raw': float(g[y + '_RAW'].mean()), 'sd_raw': float(g[y + '_RAW'].std()),
                   'min': float(g[y].min()), 'max': float(g[y].max()),
                   **{f'share_{dv}': float(g[dv].mean()) for dv in S0.DV}})
    pd.DataFrame(yd).to_csv(out / 'y_desc.csv', index=False, encoding='utf-8-sig')

    # ---------------------------------------------------------------- 自检
    chk = []

    def add(item, ok, detail):
        chk.append({'item': item, 'ok': bool(ok), 'detail': str(detail)})

    base = study_dir('category_accuracy', args.sample, args.version)
    old = pd.read_parquet(base / 'sample_report.parquet')
    same_shape = old.shape == D.shape and list(old.columns) == list(D.columns)
    ndiff = -1
    if same_shape:
        ndiff = 0
        for c in D.columns:
            a, b = D[c], old[c]
            if pd.api.types.is_float_dtype(a):
                ndiff += int((~np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-12, atol=1e-12, equal_nan=True)).sum())
            else:
                na, nb = a.isna().to_numpy(), b.isna().to_numpy()  # 两边都缺失算相同（缺失值在两边的写法可能不同）
                ndiff += int(((na != nb) | (~na & ~nb & (a.astype(str).to_numpy() != b.astype(str).to_numpy()))).sum())
    add('重建的回归样本与 category_accuracy 的 sample_report.parquet 逐格相同', same_shape and ndiff == 0,
        f'{D.shape[0]} 行 × {D.shape[1]} 列，不同的格 {ndiff}')

    ra = pd.read_csv(base / 'reg_all.csv', encoding='utf-8-sig')
    key = ['analysis', 'category', 'Y', 'term']
    val = ['coef', 'se', 't', 'p', 'n', 'n_clusters', 'n_singletons', 'adj_r2', 'r2']
    for blk, an in (('joint', 'a1'), ('a2', 'a2')):
        mine = reg[reg.block == blk]
        ref = ra[(ra.block == 'definitions') & (ra.analysis == an) & ra.Y.isin(ys) & (ra.fe == spec)]
        m = mine.merge(ref, on=key, suffixes=('', '_ref'), how='outer', indicator=True)
        both = (m._merge == 'both').all()
        mx = max(float((m[v] - m[v + '_ref']).abs().max()) for v in val) if both else float('nan')
        add(f'{blk} 块与 category_accuracy 的 reg_all.csv（definitions 块、同一 Y、主设定）逐格相同', both and mx < 1e-9,
            f'{len(mine)} 行，两边都有 {int((m._merge == "both").sum())}，最大差 {mx:.1e}')

    rr = errors.read_rows(set(D.report_id), columns=['report_id', 'sec', 'horizon', 'metric', 'error_status', 'signed_error', 'M180',
                                                    'S180', 'relative_fe_180'])
    rr = rr[(rr.metric == 'PROFIT') & rr.horizon.isin(HS)].merge(D[['report_id', 'code']], on='report_id')
    rr = rr[(rr.sec == rr.code) & rr.error_status.isna()]
    for h, y in zip(HS, ys):
        g = rr[rr.horizon == h].drop_duplicates('report_id').set_index('report_id')
        raw = D.set_index('report_id')[y + '_RAW'].reindex(g.index)
        d1 = float((raw - g.relative_fe_180).abs().max())
        own = (g.signed_error.abs() - g.M180) / g.S180
        ok2 = g.relative_fe_180.notna() & own.notna() & np.isfinite(own)
        d2 = float(((own - g.relative_fe_180)[ok2].abs() / g.relative_fe_180[ok2].abs().clip(lower=1)).max())
        add(f'{y}（缩尾前）等于数据文件的 relative_fe_180，且等于 (|A − F| − M180) / S180', d1 < 1e-12 and d2 < 1e-6,
            f'{len(g)} 行；与文件列最大差 {d1:.1e}；与自算式最大相对差 {d2:.1e}（{int(ok2.sum())} 行可比）')
    chk = pd.DataFrame(chk)
    chk.to_csv(out / 'selfcheck.csv', index=False, encoding='utf-8-sig')

    x = reg[reg.role == 'x']
    samples.write_manifest(out, study=STUDY, sample=args.sample, version=args.version, n_scope=len(S), n_report_sample=len(D),
                           definition=DEFN, ys=ys, fe_main=spec, n_y_nonmissing={y: int(D[y].notna().sum()) for y in ys},
                           n_coef_x={b: int((x.block == b).sum()) for b in ('single', 'joint', 'a2')},
                           selfcheck_ok=int(chk.ok.sum()), selfcheck_total=len(chk))
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.max_colwidth', 120):
        print(x[['block', 'category', 'Y', 'term', 'coef', 't', 'p', 'n', 'n_clusters']].to_string(index=False))
        print(pd.DataFrame(yd).to_string(index=False))
        print(chk.to_string(index=False))
    print(f'\n输出在 {out}（共 {time.perf_counter() - t0:.1f} 秒）')
