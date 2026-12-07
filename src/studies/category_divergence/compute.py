"""category_divergence 的指标计算：每篇研报的五大类分布、JS 散度、公司 × 期的 JS_X / JS_ALL / JS_POOL、置换得到的 EJS_X
（口径见本目录 __init__.py 开头）。"""
import numpy as np
import pandas as pd

from src.studies.category_describe import describe
from src.studies.framework_divergence import compute as fd

FREQS = fd.FREQS  # half、quarter
SUFFIXES = fd.SUFFIXES  # REV、COST、EXP、EARN、VAL
K = len(SUFFIXES)
MIN_BROKERS = 3  # 至少这么多家券商有非空研报，JS 指标才有定义
MIN_BROKERS_ROBUST = 5  # 稳健性：收紧到至少 5 家券商
B = 500  # 置换次数
SEED = 20241231  # 置换的随机数种子；每个公司期用 default_rng([SEED, 版本编号, 代码, 年, 期序号])
FREQ_ID = {'half': 1, 'quarter': 2}
ZERO_SD = 1e-12  # 置换分布的标准差不超过它（数值上为 0）时 ZJS_X 记空
CHUNK = 2_000_000  # 置换时每块最多算多少个（置换 × 研报对），控制内存

JS_VARS = ['JS_X', 'JS_ALL', 'JS_POOL', 'JS_X_NULL', 'EJS_X', 'ZJS_X']
ROBUST_VARS = ['JS_X_B5', 'EJS_X_B5']  # 只在至少 5 家券商的公司期上有定义（值同 JS_X、EJS_X）
SD_VARS = fd.VARS  # SD_REV … SD_VAL、SD_MEAN（framework_divergence 口径）


# ---------------------------------------------------------------- JS 散度

def entropy2(p):
    """以 2 为底的香农熵，沿最后一维求和；0·log0 记 0。"""
    p = np.asarray(p, float)
    safe = np.where(p > 0, p, 1.0)
    return -(np.where(p > 0, p * np.log2(safe), 0.0)).sum(axis=-1)


def js(p, q, hp=None, hq=None):
    """JS(p, q) = H((p+q)/2) − (H(p) + H(q))/2，以 2 为底，取值 [0, 1]；沿最后一维，可广播。hp、hq 是预先算好的 H(p)、H(q)。"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    hp = entropy2(p) if hp is None else hp
    hq = entropy2(q) if hq is None else hq
    return entropy2((p + q) / 2) - (hp + hq) / 2


def js_selftest():
    """JS 函数的单元检查（每次运行都做，不通过就报错）。返回检查结果的说明列表。"""
    out = []
    p = np.array([0.2, 0.3, 0.5, 0, 0])
    v = float(js(p, p))
    assert v == 0.0, v
    out.append(f'相同分布：JS = {v}')
    v = float(js([1, 0, 0, 0, 0], [0, 0, 1, 0, 0]))
    assert v == 1.0, v
    out.append(f'不相交的独热分布：JS = {v}')
    v = float(js([0.5, 0.5, 0, 0, 0], [0, 0, 0.5, 0.5, 0]))
    assert abs(v - 1.0) < 1e-15, v
    out.append(f'不相交的两点分布：JS = {v}')
    a, b = np.array([0.5, 0.5, 0, 0, 0]), np.array([1.0, 0, 0, 0, 0])
    v1, v2 = float(js(a, b)), float(js(b, a))
    assert v1 == v2, (v1, v2)
    out.append(f'对称：JS(a,b) = {v1}，JS(b,a) = {v2}')
    # 手算：a = (1/2, 1/2)，b = (1, 0)，m = (3/4, 1/4)。H(m) = −(3/4)log2(3/4) − (1/4)log2(1/4) = 2 − (3/4)log2 3；
    # H(a) = 1，H(b) = 0，JS = 2 − (3/4)log2 3 − 1/2 = 1.5 − 0.75·log2 3 ≈ 0.31127812445913283
    hand = 1.5 - 0.75 * np.log2(3)
    assert abs(v1 - hand) < 1e-15, (v1, hand)
    out.append(f'手算例子 JS((1/2,1/2),(1,0)) = 1.5 − 0.75·log2(3) = {hand:.15f}，函数 = {v1:.15f}')
    rng = np.random.default_rng(0)  # 随机分布：对称、取值在 [0, 1]
    x, y = rng.dirichlet(np.ones(K), 1000), rng.dirichlet(np.ones(K), 1000)
    j1, j2 = js(x, y), js(y, x)
    assert np.allclose(j1, j2, atol=1e-15, rtol=0) and j1.min() >= -1e-15 and j1.max() <= 1 + 1e-15
    out.append(f'1000 对随机分布：对称，取值 [{j1.min():.4f}, {j1.max():.4f}]')
    return out


# ---------------------------------------------------------------- 每篇研报的 m_ic

def report_counts(sample, version):
    """每篇研报一行：report_id、stock_code、company、date、broker、m_REV … m_VAL（describe.compute 的 n_factors，即因素个数）、
    m（五类之和）、D_REV … D_VAL（describe 的 mentioned）。另按 edges / nodes 独立重算一遍 m_ic 并核对：
    重算值与 describe 的 n_factors 逐篇逐类相等，且 m_ic ≥ 1 ⇔ D_c = 1；category_describe 的输出目录里有 per_report.parquet 时
    也与它核对 mentioned。不一致就报错退出。返回 (表, 核对信息)。"""
    from src.config import study_dir
    from src.graph.load import read_table
    cats, per, *_ = describe.compute(sample, version)
    if list(cats) != list(describe.CAT_SUFFIX):
        raise SystemExit(f'变量名按五大类 {list(describe.CAT_SUFFIX)} 定义，现在的清单大类是 {list(cats)}')
    r = read_table('reports', sample, columns=['stock_code', 'company', 'date', 'broker'], version=version)
    if r.report_id.duplicated().any():
        raise SystemExit('reports 表里有重复的 report_id')
    if r.broker.isna().any() or (r.broker.astype(str).str.strip() == '').any():
        raise SystemExit('reports 表里有券商为空的研报')
    names = r.groupby('stock_code').company.nunique()
    if (names > 1).any():
        raise SystemExit(f'有 stock_code 对应多个公司名：{names[names > 1].index.tolist()[:10]}')
    m = per.pivot(index='report_id', columns='category', values='n_factors')[list(cats)]
    d = per.pivot(index='report_id', columns='category', values='mentioned')[list(cats)]
    m.columns = [f'm_{s}' for s in SUFFIXES]
    d.columns = [f'D_{s}' for s in SUFFIXES]

    # 独立重算：layer = 0 的边，effect 的大类取同篇种子节点的 category，每篇每类数不同的 cause
    e = read_table('edges', sample, columns=['cause', 'effect', 'layer'], version=version)
    e = e[e.layer == 0]
    nd = read_table('nodes', sample, columns=['node', 'is_seed', 'category'], version=version)
    nd = nd[nd.is_seed.astype(bool)][['report_id', 'node', 'category']].rename(columns={'node': 'effect'})
    e = e.merge(nd, on=['report_id', 'effect'], how='left', validate='m:1')
    if e.category.isna().any():
        raise SystemExit('有边的 effect 不是同篇的种子词节点')
    re = (e.drop_duplicates(['report_id', 'category', 'cause']).groupby(['report_id', 'category']).size()
          .unstack(fill_value=0).reindex(index=m.index, columns=list(cats), fill_value=0))
    if not (re.to_numpy() == m.to_numpy()).all():
        raise SystemExit('按 edges 独立重算的 m_ic 与 describe.compute 的 n_factors 不一致')
    if not ((m.to_numpy() >= 1) == d.to_numpy().astype(bool)).all():
        raise SystemExit('m_ic ≥ 1 与 category_describe 的 D_c = 1 不一致')
    info = dict(m_equals_recomputed=True, m_ge1_iff_D=True, n_report_category_cells=int(m.size))
    ref_path = study_dir('category_describe', sample, version) / 'per_report.parquet'
    if ref_path.exists():  # category_describe 已有的输出（只读）
        ref = pd.read_parquet(ref_path).pivot(index='report_id', columns='category', values='mentioned')
        ref = ref.reindex(index=m.index, columns=list(cats))
        if ref.isna().any().any() or not ((m.to_numpy() >= 1) == ref.to_numpy().astype(bool)).all():
            raise SystemExit(f'm_ic ≥ 1 与 {ref_path} 的 mentioned 不一致')
        info['m_ge1_iff_D_saved_per_report'] = True

    x = r[['report_id', 'stock_code', 'company', 'date', 'broker']].merge(m, left_on='report_id', right_index=True, how='left',
                                                                          validate='1:1')
    x = x.merge(d.astype(int), left_on='report_id', right_index=True, how='left', validate='1:1')
    if x[m.columns].isna().any().any():
        raise SystemExit('reports 表和 per_report 的研报对不上')
    x['m'] = x[m.columns].sum(axis=1).astype('int64')
    return x, info


# ---------------------------------------------------------------- 公司 × 期

def period_seed(freq, code, period):
    """公司期的稳定编号（与遍历顺序无关）：[SEED, 版本编号, 6 位代码, 年, 期序号]。"""
    return [SEED, FREQ_ID[freq], int(code[:6]), int(period[:4]), int(period[5:])]


def pair_index(brokers):
    """n 篇研报的全部 (i < j) 对和“不同券商”的标记。"""
    i, j = np.triu_indices(len(brokers), 1)
    return i, j, brokers[i] != brokers[j]


def null_js_x(M, brokers, seed, n_perm=B):
    """置换：把各篇的“因素-大类”单位（每篇 m_i 个，各带一个大类标签）汇到一起，保持每篇 m_i 不变，把标签不放回地随机重新
    分给各篇，用不同券商的研报对重算 JS 均值；重复 n_perm 次。返回长度 n_perm 的数组。"""
    n = len(M)
    mi = M.sum(axis=1)
    rep = np.repeat(np.arange(n), mi)  # 每个单位属于第几篇（顺序固定）
    labels = np.repeat(np.tile(np.arange(K), n), M.ravel())  # 每个单位原来的大类标签，按篇、按类排
    rng = np.random.default_rng(seed)
    L = rng.permuted(np.tile(labels, (n_perm, 1)), axis=1)  # 每行独立地打乱
    idx = (np.arange(n_perm)[:, None] * n + rep[None, :]) * K + L
    cnt = np.bincount(idx.ravel(), minlength=n_perm * n * K).reshape(n_perm, n, K)
    W = cnt / mi[None, :, None]
    H = entropy2(W)  # n_perm × n
    i, j, cross = pair_index(brokers)
    i, j = i[cross], j[cross]
    out = np.empty(n_perm)
    step = max(1, CHUNK // max(len(i), 1))
    for a in range(0, n_perm, step):
        b = min(a + step, n_perm)
        v = entropy2((W[a:b, i] + W[a:b, j]) / 2) - (H[a:b, i] + H[a:b, j]) / 2
        out[a:b] = v.mean(axis=1)
    return out


def one_period(freq, code, period, g, n_perm=B):
    """一个公司期（g：该期全部研报，含图为空的）-> 一行指标。"""
    ne = g[g.m > 0]
    n_ne = len(ne)
    rec = dict(n_reports=len(g), n_nonempty=n_ne, n_brokers=int(ne.broker.nunique()))
    mcols = [f'm_{s}' for s in SUFFIXES]
    M = ne[mcols].to_numpy(dtype=np.int64)
    br = ne.broker.to_numpy()
    if n_ne:
        mi = M.sum(axis=1)
        rec.update(units_total=int(mi.sum()), units_mean=float(mi.mean()), units_median=float(np.median(mi)))
        tot = M.sum(axis=0) / mi.sum()
        rec.update({f'SHARE_{s}': float(v) for s, v in zip(SUFFIXES, tot)})
    i, j, cross = pair_index(br)
    rec.update(n_pairs_x=int(cross.sum()), n_pairs_all=len(i), n_broker_pairs=rec['n_brokers'] * (rec['n_brokers'] - 1) // 2)
    if rec['n_brokers'] < MIN_BROKERS:
        return rec
    W = M / M.sum(axis=1, keepdims=True)
    H = entropy2(W)
    v = js(W[i], W[j], H[i], H[j])
    rec['JS_X'] = float(v[cross].mean())
    rec['JS_ALL'] = float(v.mean())
    pool = ne.groupby('broker', sort=True)[mcols].sum().to_numpy(dtype=float)
    pool = pool / pool.sum(axis=1, keepdims=True)
    bi, bj = np.triu_indices(len(pool), 1)
    rec['JS_POOL'] = float(js(pool[bi], pool[bj]).mean())
    null = null_js_x(M, br, period_seed(freq, code, period), n_perm)
    rec['JS_X_NULL'] = float(null.mean())
    rec['JS_X_NULLSD'] = float(null.std(ddof=1))
    rec['EJS_X'] = rec['JS_X'] - rec['JS_X_NULL']
    rec['ZJS_X'] = rec['EJS_X'] / rec['JS_X_NULLSD'] if rec['JS_X_NULLSD'] > ZERO_SD else np.nan
    return rec


COLS = (['n_reports', 'n_nonempty', 'n_brokers', 'n_pairs_x', 'n_pairs_all', 'n_broker_pairs', 'units_total', 'units_mean',
         'units_median'] + [f'SHARE_{s}' for s in SUFFIXES]
        + ['JS_X', 'JS_ALL', 'JS_POOL', 'JS_X_NULL', 'JS_X_NULLSD', 'EJS_X', 'ZJS_X'])


def indicators(x, freq, n_perm=B):
    """x：report_counts 的表。每个公司期一行（含只有图为空研报的公司期）：stock_code、company、period 和 COLS，
    再加稳健性的 JS_X_B5、EJS_X_B5，以及 framework_divergence 口径的 P_*、SD_*（fd.indicators 重算）。"""
    x = x.assign(period=fd.period_label(x.date, freq))
    rows = []
    for (code, p), g in x.groupby(['stock_code', 'period'], sort=True):
        rows.append(dict(stock_code=code, company=g.company.iloc[0], period=p, **one_period(freq, code, p, g, n_perm)))
    out = pd.DataFrame(rows).reindex(columns=['stock_code', 'company', 'period'] + COLS)
    for c in ('n_reports', 'n_nonempty', 'n_brokers', 'n_pairs_x', 'n_pairs_all', 'n_broker_pairs'):
        out[c] = out[c].astype('int64')
    out['units_total'] = out.units_total.astype('Int64')
    robust = out.n_brokers >= MIN_BROKERS_ROBUST
    out['JS_X_B5'] = out.JS_X.where(robust)
    out['EJS_X_B5'] = out.EJS_X.where(robust)
    # framework_divergence 口径的 SD（全部研报的 D_c，图为空记 0；n ≥ 2 有定义；四舍五入到 12 位）
    d = x.set_index('report_id')[[f'D_{s}' for s in SUFFIXES]]
    d.columns = SUFFIXES
    sd = fd.indicators(x[['report_id', 'stock_code', 'company', 'date']], d, freq)
    chk = out[['stock_code', 'period', 'n_reports']].merge(sd[['stock_code', 'period', 'n_reports']], on=['stock_code', 'period'],
                                                           how='outer', validate='1:1', suffixes=('', '_sd'))
    if chk.isna().any().any() or not (chk.n_reports == chk.n_reports_sd).all():
        raise SystemExit(f'{freq}：公司期与 framework_divergence 的 indicators 对不上')
    out = out.merge(sd.drop(columns=['company', 'n_reports']), on=['stock_code', 'period'], how='left', validate='1:1')
    return out


def build(sample, version, n_perm=B):
    """返回 (两个版本合在一起的公司期表（含持有期信息）, 个股日收益表, 交易日历, 每篇研报的计数表, manifest 用的信息)。"""
    x, info = report_counts(sample, version)
    tabs = {f: indicators(x, f, n_perm) for f in FREQS}
    last_end = max(fd.period_end(fd.next_period(p)) for t in tabs.values() for p in t.period.unique())
    cal, by, rets = fd.load_market(last_end)
    parts = [fd.add_holding(t, cal, by, rets).assign(freq=f) for f, t in tabs.items()]
    cp = pd.concat(parts, ignore_index=True)
    cp = cp[['freq'] + [c for c in cp.columns if c != 'freq']]
    js_all = cp[['JS_X', 'JS_ALL', 'JS_POOL', 'JS_X_NULL']].stack()
    if js_all.min() < -1e-12 or js_all.max() > 1 + 1e-12:
        raise SystemExit(f'JS 超出 [0, 1]：{js_all.min()}、{js_all.max()}')
    info.update(n_reports=len(x), n_nonempty=int((x.m > 0).sum()), n_companies=int(x.stock_code.nunique()),
                report_dates=[str(x.date.min()), str(x.date.max())], daily_loaded_until=str(cal[-1]),
                n_zero_null_sd={f: int(((cp.freq == f) & cp.JS_X.notna() & cp.ZJS_X.isna()).sum()) for f in FREQS})
    return cp, rets, cal, x, info
