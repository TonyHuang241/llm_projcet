"""category_earnvar_event 的主流程：读上游事件面板和研报表 → 每个事件各批次（主窗口、图非空、21 天、30 天窗口）的入选研报、五类和总数的方差、
控制变量 → 主回归、稳健性、补充对照 → 样本步骤、描述统计 → 写输出，最后运行独立自检（口径见本目录 __init__.py 开头）。

复用（只调用、不修改）：入选规则的排序键 category_divergence_monthly.compute.SEL_SORT；reports.parquet 的读取和校验
category_divergence_cos_event.pipeline.load_reports；事件研究的常数（事件类型、设定、被解释变量）和 dist；回归 category_divergence_volume.compute.reg。"""
import json
import time

import numpy as np
import pandas as pd

from src.config import study_dir
from src.ols import stars
from src.studies.category_divergence_cos_event import pipeline as E
from src.studies.category_divergence_monthly import compute as C
from src.studies.category_divergence_volume import compute as V

STUDY = 'category_earnvar_event'
UP_EVENT = 'category_divergence_cos_event'
CSV_KW = E.CSV_KW
ETYPES, ANNUAL_TYPES = E.ETYPES, E.ANNUAL_TYPES
YS, Y_NAME = E.YS, E.Y_NAME
FE_E, FE_SW, FE_F = E.FE_E, E.FE_SW, E.FE_F
SPECS, SPEC_NOTE = E.SPECS, E.SPEC_NOTE

# 批次：后缀 -> (窗口下界、上界相对 d 的日历日（含两端）, 是否只留图非空, 说明)
BATCHES = {'': ((-28, -9), False, '主窗口 [d − 28, d − 9]（截至 c 的 20 个日历日）'),
           '_NE': ((-28, -9), True, '主窗口、只用图非空（m ≥ 1）的入选研报'),
           '_W21': ((-21, -2), False, '窗口 [d − 21, d − 2]（紧挨披露期的 20 个日历日，与 AFD 预测窗口 [d − 8, d − 2] 重叠）'),
           '_W30': ((-38, -9), False, '窗口 [d − 38, d − 9]（30 个日历日）')}
CATS = {'EARN': 'm_EARN', 'REV': 'm_REV', 'COST': 'm_COST', 'EXP': 'm_EXP', 'VAL': 'm_VAL', 'M': 'm'}
CAT_NAME = {'EARN': '盈利与业绩类', 'REV': '营收类', 'COST': '成本类', 'EXP': '费用类', 'VAL': '估值类', 'M': '五类之和'}
THS = {'B2': 2, 'B3': 3}
CTRL_BASE = ['LN_NB', 'LN_UNITS', 'AGE_MEAN']


def ctrl_of(suf=''):
    return ['LN_MKCAP'] + [f'{c}{suf}' for c in CTRL_BASE]


CTRL = ctrl_of('')
# 从上游面板带来的列（不重算）
UP_COLS = ['event_id', 'code', 'stock_code', 'etype', 'etype_order', 'd', 'c', 'w_lo', 'w_hi', 'is_annual', 'sw', 'mkcap', 'LN_MKCAP',
           'mkt_status', 'N_AFD', 'AFD', 'AFD_W', 'AFD_PRE_W', 'CAR_CAPM', 'CAR_FF3', 'VOL_E', 'IVOL_E', 'LN_VOL_E', 'LN_IVOL_E', 'AB_E',
           'LN_VOL_PRE', 'LN_IVOL_PRE', 'CD_B5']
# 稳健性：(键, 说明, 适用的被解释变量（None = 全部）, 改动)；改动：x（后接门槛）、batch（控制变量后缀）、drop_annual、add_ctrl
ROBUST = [('add_mean', '加控制入选研报 m_EARN 的均值 MEAN_EARN', None, dict(add_ctrl=['MEAN_EARN'])),
          ('sd', '解释变量换成标准差 SD_EARN', None, dict(x='SD_EARN')),
          ('lnvar', '解释变量换成 ln(1 + VAR_EARN)', None, dict(x='LNVAR_EARN')),
          ('nonempty', '只用图非空（m ≥ 1）的入选研报（门槛按图非空篇数，控制变量按这批重算）', None, dict(x='VAR_EARN_NE', batch='_NE')),
          ('w21', '窗口 [d − 21, d − 2]（与 AFD 预测窗口重叠；控制变量按这批重算，AGE_MEAN 距 d − 2）', None, dict(x='VAR_EARN_W21', batch='_W21')),
          ('w30', '窗口 [d − 38, d − 9]（30 个日历日；控制变量按这批重算）', None, dict(x='VAR_EARN_W30', batch='_W30')),
          ('no_annual', '去掉年报类事件（年报、年报和一季报合并）', None, dict(drop_annual=True)),
          ('add_pre', '加控制此前的预测离散度 AFD_PRE_W', ['AFD_W'], dict(add_ctrl=['AFD_PRE_W'])),
          ('add_pre', '加控制事件前波动率 LN_VOL_PRE', ['LN_VOL_E'], dict(add_ctrl=['LN_VOL_PRE'])),
          ('add_pre', '加控制事件前特质波动率 LN_IVOL_PRE', ['LN_IVOL_E'], dict(add_ctrl=['LN_IVOL_PRE']))]
COMPARE = ['REV', 'COST', 'EXP', 'VAL', 'M']


def day(s, k=0):
    return (pd.Timestamp(s) + pd.Timedelta(days=k)).strftime('%Y%m%d')


# ---------------------------------------------------------------- 上游
def load_event_panel(sample, version):
    f = study_dir(UP_EVENT, sample, version) / 'panel.parquet'
    if not f.exists():
        raise SystemExit(f'缺少 {f}。请先运行 python run.py study {UP_EVENT} --sample {sample} --version {version}')
    P = pd.read_parquet(f)
    if P.event_id.duplicated().any():
        raise SystemExit('上游面板 event_id 有重复')
    if not (P.c == [day(d, E.CUT_LAG * -1) for d in P.d]).all():
        raise SystemExit('上游面板的 c 不等于 d − 9')
    return P[UP_COLS].copy(), f


# ---------------------------------------------------------------- 入选研报与方差
def select(g, lo, hi):
    """一家公司的研报 g（已按 SEL_SORT 排好）中发布日在 [lo, hi] 内的，每家券商取最新一份；age = hi − 发布日（天）。"""
    sel = g[(g.date >= lo) & (g.date <= hi)].groupby('broker', sort=False).tail(1)
    return sel.assign(age=(pd.Timestamp(hi) - pd.to_datetime(sel.date, format='%Y%m%d')).dt.days)


def batch_stats(sel, suf):
    """一批入选研报的篇数、各类均值和方差（ddof = 1）、控制变量。"""
    n = len(sel)
    rec = {f'n{suf}': n, f'lo_date{suf}': sel.date.min() if n else None, f'hi_date{suf}': sel.date.max() if n else None}
    for k, col in CATS.items():
        v = sel[col].astype(float)
        rec[f'MEAN_{k}{suf}'] = v.mean() if n else np.nan
        rec[f'VAR_{k}{suf}'] = v.var(ddof=1) if n >= 2 else np.nan
    rec[f'n_nonempty{suf}'] = int((sel.m > 0).sum())
    rec[f'LN_NB{suf}'] = np.log(n) if n else np.nan
    rec[f'LN_UNITS{suf}'] = np.log1p(sel.m.astype(float).mean()) if n else np.nan
    rec[f'AGE_MEAN{suf}'] = sel.age.astype(float).mean() if n else np.nan
    return rec


def event_vars(xr, ev):
    xs = xr.sort_values(C.SEL_SORT, kind='mergesort', na_position='first')
    by = {sc: g for sc, g in xs.groupby('stock_code', sort=False)}
    rows, sels = [], []
    for r in ev.itertuples(index=False):
        g = by.get(r.stock_code, xs.iloc[:0])
        rec = {'event_id': r.event_id}
        for suf, ((a, b), ne, _) in BATCHES.items():
            lo, hi = day(r.d, a), day(r.d, b)
            sel = select(g, lo, hi)
            if ne:
                sel = sel[sel.m > 0]
            rec[f'win_lo{suf}'], rec[f'win_hi{suf}'] = lo, hi
            rec.update(batch_stats(sel, suf))
            sels.append(sel.assign(event_id=r.event_id, batch=suf or 'main'))
        rows.append(rec)
    out = pd.DataFrame(rows)
    for suf in BATCHES:
        n = out[f'n{suf}']
        for k in CATS:
            for th, mn in THS.items():
                out[f'VAR_{k}{suf}_{th}'] = out[f'VAR_{k}{suf}'].where(n >= mn)
    for th in THS:
        out[f'SD_EARN_{th}'] = np.sqrt(out[f'VAR_EARN_{th}'])
        out[f'LNVAR_EARN_{th}'] = np.log1p(out[f'VAR_EARN_{th}'])
    return out, pd.concat(sels, ignore_index=True)


# ---------------------------------------------------------------- 回归
def reg_list():
    """全部回归：(门槛, case, case_name, spec, y, x, 控制变量, 固定效应, 是否去年报类)。"""
    out = []
    for th in THS:
        for yb in YS:
            for no, (fe, has_c) in SPECS.items():
                out.append((th, 'main', SPEC_NOTE[no], no, yb, f'VAR_EARN_{th}', CTRL if has_c else [], fe, False))
            for key, lab, only, ch in ROBUST:
                if only is not None and yb not in only:
                    continue
                for no in (3, 4):
                    x = f'{ch.get("x", "VAR_EARN")}_{th}'
                    ctrl = ctrl_of(ch.get('batch', '')) + ch.get('add_ctrl', [])
                    out.append((th, key, lab, no, yb, x, ctrl, SPECS[no][0], ch.get('drop_annual', False)))
            for k in COMPARE:
                for no in (2, 3, 4):
                    out.append((th, f'cmp_{k}', f'补充对照：{CAT_NAME[k]}（{CATS[k]}）的方差', no, yb, f'VAR_{k}_{th}', CTRL, SPECS[no][0], False))
    return out


def regress(P):
    rows, terms, samples = [], [], {}
    for th, case, lab, no, y, x, ctrl, fe, drop_a in reg_list():
        d = P[~P.is_annual] if drop_a else P
        core, trows, s = V.reg(d, y, x, ctrl, fe, 'stock_code')
        r = dict(threshold=th, case=case, case_name=lab, spec=no, y=y, y_name=Y_NAME[y], x=x, controls_list='+'.join(ctrl) or '无',
                 fe_list='+'.join(fe), fe_etype=int(FE_E in fe), fe_industry=int(FE_SW in fe), fe_firm=int(FE_F in fe), drop_annual=int(drop_a))
        for k in ('coef', 'se', 't', 'p', 'n', 'n_firms', 'n_clusters', 'n_singletons', 'r2', 'adj_r2', 'r2_within', 'y_mean', 'y_sd', 'k'):
            r[k] = core.get(k, np.nan)
        r['stars'] = stars(r['p']) if np.isfinite(r['p']) else ''
        rows.append(r)
        terms += [dict(threshold=th, case=case, spec=no, y=y, term=t['X'], is_core=int(t['X'] == x), coef=t['coef'], se=t['se'], t=t['t'],
                       p=t['p'], stars=stars(t['p']), n=t['n'], n_clusters=t['n_clusters'], r2=t['r2'], adj_r2=t['adj_r2']) for t in trows]
        if case == 'main':
            samples[(th, y, no)] = set(d.loc[s.index, 'event_id']) if s is not None else set()
    return pd.DataFrame(rows), pd.DataFrame(terms), samples


# ---------------------------------------------------------------- 样本步骤、描述统计
def sample_steps(P, samples):
    rows = []

    def add(step, f):
        r = {'step': step}
        for t in ETYPES:
            r[t] = int(f(P[P.etype == t]))
        r['合计'] = int(f(P))
        rows.append(r)
    add('1 事件数', len)
    add('2 主窗口内有样本研报（≥ 1 篇）的事件', lambda d: (d.n > 0).sum())
    for th, mn in THS.items():
        add(f'3 {th}：主窗口入选研报 ≥ {mn} 篇（VAR_EARN_{th} 有定义）', lambda d, th=th: d[f'VAR_EARN_{th}'].notna().sum())
        for y in YS:
            add(f'4 {th}：其中 {y} 有定义', lambda d, th=th, y=y: (d[f'VAR_EARN_{th}'].notna() & d[y].notna()).sum())
        add(f'5 {th}：其中控制变量和行业都有定义', lambda d, th=th: (d[f'VAR_EARN_{th}'].notna() & d[CTRL + ['sw']].notna().all(axis=1)).sum())
        for suf in ('_NE', '_W21', '_W30'):
            add(f'6 {th}：VAR_EARN{suf}_{th} 有定义（{BATCHES[suf][2]}）', lambda d, th=th, suf=suf: d[f'VAR_EARN{suf}_{th}'].notna().sum())
    for (th, y, no), key in samples.items():
        add(f'7 {th} {y} 设定{"①②③④"[no - 1]} 回归样本', lambda d, key=key: d.event_id.isin(key).sum())
    return pd.DataFrame(rows)


def desc_list():
    v = []
    for suf in BATCHES:
        v += [f'VAR_EARN{suf}', f'n{suf}', f'n_nonempty{suf}', f'MEAN_EARN{suf}', f'LN_NB{suf}', f'LN_UNITS{suf}', f'AGE_MEAN{suf}']
    v += ['SD_EARN_B2', 'LNVAR_EARN_B2'] + [f'VAR_{k}' for k in COMPARE] + ['LN_MKCAP']
    return v


def describe(P):
    """sample：B2 / B3 = 主窗口入选研报 ≥ 2 / ≥ 3 篇的事件；对 _NE、_W21、_W30 批次的变量，样本改为该批次满足同一门槛的事件。
    zero_share = 取值为 0 的比例。"""
    rows = []
    for th, mn in THS.items():
        for var in desc_list():
            suf = next((s for s in ('_NE', '_W21', '_W30') if var.endswith(s)), '')
            base = P[P[f'n{suf}'] >= mn]
            for g, d in [('合计', base)] + [(t, base[base.etype == t]) for t in ETYPES]:
                v = pd.to_numeric(d[var], errors='coerce').dropna()
                rows.append(dict(sample=th, sample_name=f'{BATCHES[suf][2]}入选研报 ≥ {mn} 篇', group=g, variable=var, **E.dist(v),
                                 zero_share=float((v == 0).mean()) if len(v) else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 输出说明
FILES = {
    'panel.parquet': '每个 公司 × 财报披露事件 一行（1168 个事件），列见下。',
    'reg.csv': '每个回归一行：threshold（B2 / B3）、case（main = 基本设定；add_mean、sd、lnvar、nonempty、w21、w30、no_annual、add_pre = 稳健性；'
               'cmp_REV 等 = 补充对照）、case_name、spec（1–4）、y、y_name、x、controls_list、fe_list、fe_etype / fe_industry / fe_firm、drop_annual、'
               'coef（解释变量在回归样本内标准化后的系数）、se（按公司聚类 CR1）、t、p（t(G − 1)）、stars、n、n_firms、n_clusters、n_singletons（剔除的单例数）、'
               'r2、adj_r2、r2_within、y_mean、y_sd、k（设计矩阵秩）。',
    'reg_terms.csv': '每个回归的全部系数（解释变量和每个控制变量；控制变量为原始单位；常数项和固定效应不列）：threshold、case、spec、y、term、is_core、coef、se、t、p、'
                     'stars、n、n_clusters、r2、adj_r2。',
    'sample_steps.csv': '样本步骤：每行一步，各列为五种事件类型和合计。',
    'desc_vars.csv': '描述统计：sample（B2 / B3）、group（合计或事件类型）、variable、n、mean、sd、min、p01、p25、p50、p75、p99、max（线性插值）、zero_share（= 0 的比例）。'
                     '批次 _NE、_W21、_W30 的变量在该批次满足同一门槛的事件上统计。',
    'selfcheck.csv': '独立自检（selfcheck.py）：item、expected、actual、ok、note。',
    'manifest.json': '参数、上游文件、样本计数、自检汇总。',
}
COLS = {
    'event_id … CD_B5': '从 category_divergence_cos_event 的 panel.parquet 原样带来（' + '、'.join(UP_COLS) + '），含义见该研究的 说明.txt',
    'win_lo、win_hi': '主窗口 [d − 28, d − 9] 的下界、上界（上界 = c）',
    'n': '主窗口入选研报篇数（每家券商最新一份，含图为空的）', 'n_nonempty': '其中图非空的篇数', 'lo_date、hi_date': '入选研报最早、最晚的发布日',
    'MEAN_<类>、VAR_<类>': '入选研报该类因素个数的均值、样本方差（ddof = 1，≥ 2 篇）；<类> = EARN（m_EARN）、REV、COST、EXP、VAL、M（五类之和 m）',
    'VAR_<类>_B2、VAR_<类>_B3': '同 VAR_<类>，只在入选研报 ≥ 2 / ≥ 3 篇时有定义（回归用）',
    'SD_EARN_B*、LNVAR_EARN_B*': 'sqrt(VAR_EARN_B*)、ln(1 + VAR_EARN_B*)',
    'LN_NB、LN_UNITS、AGE_MEAN': 'ln(入选研报篇数)、ln(1 + 入选研报 m 的均值)、入选研报发布日距窗口上界的平均天数',
    '*_NE': '同上各列，主窗口入选研报中只留图非空的（门槛 B2 / B3 按图非空篇数）',
    '*_W21': '同上各列，窗口 [d − 21, d − 2]（AGE_MEAN_W21 距 d − 2）', '*_W30': '同上各列，窗口 [d − 38, d − 9]',
    'in_<门槛>_<被解释变量>_spec1..4': '是否进入该门槛、该被解释变量设定①–④的回归样本',
}


def write_readme(out):
    lines = [f'{STUDY} 输出说明（运行时自动生成）', '',
             '盈利与业绩类因素个数的跨券商方差 → 披露前预测离散度、财报期累计超额回报、波动率、特质波动率、异常成交额：公司 × 财报披露事件面板。',
             '事件、被解释变量、市值、行业取自 category_divergence_cos_event 的 panel.parquet；口径全文见 src/studies/category_earnvar_event/__init__.py 开头。',
             '', '文件：']
    lines += [f'  {k}：{v}' for k, v in FILES.items()]
    lines += ['', 'panel.parquet 的列：'] + [f'  {k}：{v}' for k, v in COLS.items()]
    lines += ['', '回归设定：' + '；'.join(f'{"①②③④"[k - 1]} {v}' for k, v in SPEC_NOTE.items()) + '。控制变量 = ' + '、'.join(CTRL) + '。',
              '门槛：B2 = 主窗口入选研报 ≥ 2 篇，B3 = ≥ 3 篇（并列主结果）。',
              '稳健性（③、④ 上各一次，B2、B3 都做）：' + '；'.join(f'{k} {lab}' + (f'（只对 {"、".join(o)}）' if o else '') for k, lab, o, _ in ROBUST) + '。',
              '补充对照（②、③、④，主窗口，B2、B3）：把 VAR_EARN 换成 ' + '、'.join(f'VAR_{k}' for k in COMPARE) + '。']
    (out / '说明.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


# ---------------------------------------------------------------- 主流程
def run(sample, version, out):
    from src import samples as SM
    from src.studies.category_earnvar_event import selfcheck
    t0 = time.perf_counter()
    xr, rep_file = E.load_reports(sample, version)
    ev, ev_file = load_event_panel(sample, version)
    vv, sel = event_vars(xr, ev)
    P = ev.merge(vv, on='event_id', how='left', validate='1:1')
    if not (P.hi_date.dropna() <= P.c[P.hi_date.notna()]).all() or not (P.hi_date_W30.dropna() <= P.c[P.hi_date_W30.notna()]).all():
        raise SystemExit('主窗口或 30 天窗口的入选研报晚于截止日 c')
    if not (P.win_hi == P.c).all() or not (P.win_hi_W30 == P.c).all():
        raise SystemExit('主窗口或 30 天窗口的上界不等于 c')
    print(f'研报 {len(xr)} 篇；事件 {len(P)} 个；B2 {int(P.VAR_EARN_B2.notna().sum())} 个、B3 {int(P.VAR_EARN_B3.notna().sum())} 个'
          f'（{time.perf_counter() - t0:.1f} 秒）')
    reg, terms, samp = regress(P)
    P = pd.concat([P, pd.DataFrame({f'in_{th}_{y}_spec{no}': P.event_id.isin(key) for (th, y, no), key in samp.items()})], axis=1)
    res = dict(reg=reg, reg_terms=terms, sample_steps=sample_steps(P, samp), desc_vars=describe(P))
    out.mkdir(parents=True, exist_ok=True)
    P.to_parquet(out / 'panel.parquet', index=False)
    for k, t in res.items():
        t.to_csv(out / f'{k}.csv', **CSV_KW)
    man = dict(study=STUDY, sample=sample, version=version, runtime_seconds=round(time.perf_counter() - t0, 1),
               upstream=dict(reports=rep_file.as_posix(), event_panel=ev_file.as_posix(), event_panel_columns=UP_COLS),
               n_reports=len(xr), n_events=len(P), n_selected_rows={b: int((sel.batch == b).sum()) for b in sel.batch.unique()},
               events_by_threshold={f'{th}{suf}': {t: int(P[(P.etype == t) & (P[f'n{suf}'] >= mn)].shape[0]) for t in ETYPES}
                                    for th, mn in THS.items() for suf in BATCHES},
               params=dict(batches={k or 'main': dict(window_rel_d=v[0], nonempty_only=v[1], note=v[2]) for k, v in BATCHES.items()},
                           thresholds=THS, categories=CATS, variance_ddof=1, selection_sort=C.SEL_SORT, controls=CTRL,
                           specs={k: dict(fe=v[0], controls=CTRL if v[1] else [], note=SPEC_NOTE[k]) for k, v in SPECS.items()},
                           robust=[dict(key=k, label=lab, only=o, change=ch) for k, lab, o, ch in ROBUST], compare=COMPARE,
                           cluster='stock_code', regression_function='category_divergence_volume.compute.reg（src.ols.fit）'),
               n_regressions=len(reg), files=FILES)
    man = json.loads(json.dumps(man, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    SM.write_manifest(out, **man)
    write_readme(out)
    selfcheck.main(out)
    print(f'输出在 {out}（{round(time.perf_counter() - t0, 1)} 秒）')
    return res
