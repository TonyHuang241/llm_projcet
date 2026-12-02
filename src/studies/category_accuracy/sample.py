"""category_accuracy 的样本：研究范围、回归样本、逻辑链变量、缩尾（口径见本目录 __init__.py 开头）。

被解释变量、控制变量、同行时滞、券商分组、行业、缩尾的做法照搬 src/studies/forecast_accuracy/sample.py（只 import 它的函数和常量，
不改它）；不同的只有研究范围（不按图非空筛选）和逻辑链变量（五类财务词的 D_c、N_c，取自 category_describe 的计算函数）。
"""
import numpy as np
import pandas as pd

from src.accuracy.forecasts import HORIZONS
from src.config import DATA_DIR
from src.ols import winsor
from src.studies.forecast_accuracy import errors
from src.studies.forecast_accuracy.sample import CTRL, MIN_BROKER, PCT, hv, load_industry, ymain

# 五大类（顺序照 src/graph/v3/seed_terms.txt）-> 列名里用的英文标记；文档符号见 SYMBOL
TAGS = {'收入': 'REV', '成本与毛利': 'COST', '费用': 'EXP', '盈利与业绩': 'EARN', '公司估值': 'VAL'}
SYMBOL = {'REV': 'Rev', 'COST': 'Cost', 'EXP': 'Exp', 'EARN': 'Earn', 'VAL': 'Val'}
CATS = list(TAGS)
DV = [f'D_{t}' for t in TAGS.values()]  # 每类一个哑变量：该类有逻辑链（n_factors ≥ 1）
NV = [f'N_{t}' for t in TAGS.values()]  # 每类的影响因素个数 n_factors
D_OF = dict(zip(CATS, DV))
N_OF = dict(zip(CATS, NV))

HS = list(HORIZONS)  # 三个预测窗口 1、2、3
YS = [ymain(h) for h in HS]  # 主被解释变量 PMED180_NP_H1/H2/H3（errors.ALL_Y 的一部分）
Y_OTHER = [y for y in errors.ALL_Y if y not in YS]  # 其余 51 个准确度指标（不同准确度指标的稳健性）
LAGS = [hv('PEERLAG', h) for h in HS]  # 同一窗口的同行时滞
LEN = 'LNLEN'  # 研报长度 ln(n_chars)：只在“控制长度”一档加入控制变量

LEN_FILE = DATA_DIR / 'text' / 'v4' / 'reports.parquet'  # 文本版本 v4 的研报元数据表：n_chars 是 v3 抽取所读文本的清理后正文字数
NO_CALL, MIXED = '无调用', '混合'  # 抽取模型分组：没有任何句子需要提问的研报；一篇用了几个模型


def model_group(m):
    """reports.model -> 抽取模型分组：空字符串记“无调用”，含“、”（一篇用了几个模型）记“混合”，其余用模型名。"""
    m = '' if m is None or (isinstance(m, float) and np.isnan(m)) else str(m)
    return NO_CALL if m == '' else MIXED if '、' in m else m


def categories(sample, version):
    """每篇研报一行：report_id、D_*（bool）、N_*（int）。用 category_describe 的 describe.compute 重算（口径与它一致）；
    其输出目录里已有 per_report.parquet 时核对一次，不一致只提示、不中断（以重算结果为准）。"""
    from src.config import study_dir
    from src.studies.category_describe import describe
    cats, per, *_ = describe.compute(sample, version)
    if list(cats) != CATS:
        raise SystemExit(f'seed_terms.txt 的大类 {list(cats)} 与本研究登记的 {CATS} 不一致，请更新 sample.TAGS')
    p = study_dir('category_describe', sample, version) / 'per_report.parquet'
    if p.exists():
        old = pd.read_parquet(p)
        a = per.sort_values(['report_id', 'category']).reset_index(drop=True)
        b = old.sort_values(['report_id', 'category']).reset_index(drop=True)
        same = a[['report_id', 'category', 'mentioned', 'n_factors']].equals(b[['report_id', 'category', 'mentioned', 'n_factors']])
        print(f'  category_describe 的 per_report.parquet：{"与重算结果完全相同" if same else "与重算结果不同（以重算结果为准）"}')
    w = per.pivot(index='report_id', columns='category', values='n_factors')[CATS]
    out = pd.DataFrame({'report_id': w.index})
    for c in CATS:
        out[D_OF[c]] = (w[c].to_numpy() >= 1)
        out[N_OF[c]] = w[c].to_numpy().astype('int64')
    return out.reset_index(drop=True)


def scope(sample, version):
    """研究范围：样本在该版本库里的全部研报（reports 表，hs300_full 为 17,748 篇），包括图为空的研报（不按 n_edges 筛选）；
    样本登记了公司名单时限定在名单内（hs300_full 没有名单）。行序同 read_table('reports', 样本, version=版本)。
    合并 accuracy 的全部列、五类的 D_*、N_*，另加 broker_g（范围内按 broker 计数，少于 MIN_BROKER 篇记“其他”）、sw、month、
    model（reports.model 原文）、model_g（抽取模型分组）和 n_chars（LEN_FILE 按 report_id 并入的清理后正文字数；缺失或为 0
    时报错退出）。"""
    from src import samples
    from src.accuracy.load import report_accuracy
    from src.graph.load import read_table

    r = read_table('reports', sample, columns=['stock_code', 'date', 'broker', 'n_edges', 'model'], version=version)
    if r.report_id.duplicated().any():
        raise SystemExit('reports 表里有重复的 report_id')
    r = r.assign(code=r.stock_code.str[:6])
    companies = samples.spec(sample)['companies']
    if companies:
        r = r[r.code.isin(set(pd.read_csv(companies, dtype=str).stock_code.str[:6]))].reset_index(drop=True)
    bc = r.broker.value_counts()
    r['broker_g'] = np.where(r.broker.map(bc) >= MIN_BROKER, r.broker, '其他')
    r['sw'] = r.code.map(load_industry().set_index('code').sw)
    r['month'] = r.date.str[:4] + '-' + r.date.str[4:6]
    r['model'] = r.model.fillna('').astype(str)
    r['model_g'] = [model_group(m) for m in r.model]
    acc = report_accuracy(sample=sample).drop(columns=['code', 'date', 'broker'])
    S = (r[['report_id', 'code', 'date', 'month', 'broker', 'broker_g', 'sw', 'n_edges', 'model', 'model_g']]
         .merge(acc, on='report_id', how='left', validate='1:1')
         .merge(categories(sample, version), on='report_id', how='left', validate='1:1')
         .merge(pd.read_parquet(LEN_FILE, columns=['report_id', 'n_chars']), on='report_id', how='left', validate='1:1'))
    assert S.base.notna().all(), '研究范围内有研报不在 accuracy 的成品里'
    bad = S.n_chars.isna() | (S.n_chars <= 0)
    if bad.any():  # hs300_full 的 17,748 篇全部匹配上、最小 64 字；以后出现时直接报错，不悄悄处理
        raise SystemExit(f'研究范围内有 {int(bad.sum())} 篇研报在 {LEN_FILE} 里没有正文字数或字数为 0')
    assert S[DV].notna().all().all(), '研究范围内有研报没有五类的逻辑链变量'
    S['base'] = S.base.astype(bool)
    return S


def report_sample(S, rows):
    """回归样本：研究范围里 accuracy 的 base 为真的研报（行序同 S）。
    被解释变量 = errors.wide 的全部 54 列 errors.ALL_Y（9 个定义 × NP / EPS × 三个窗口，只取 sec == code 的行；主变量是其中的
    PMED180_NP_H1/H2/H3，其余 51 列用于“不同准确度指标”）。在回归样本内按 1%/99% 缩尾（src.ols.winsor，各列各自缩尾，只用该列的
    非缺失值，同 forecast_accuracy 的 report_sample）：Y、PEERLAG_Hh、研报长度 LNLEN = ln(n_chars)、六个控制变量（MOM、VOL、ROA_T 先缩尾、再乘 100）；N_c 只在“回归样本中 D_c = 1 的研报”内缩尾，D_c = 0 的研报
    N_c 记缺失（N_c_RAW 仍是 0）。D_c 存成 0/1 的浮点数，不缩尾。<变量>_RAW 是缩尾前的值（控制变量已换成 %）。"""
    D = S[S.base].reset_index(drop=True)
    W = errors.wide(rows, D[['report_id', 'code']])
    assert (W.report_id.to_numpy() == D.report_id.to_numpy()).all()
    D = pd.concat([D, W[errors.ALL_Y]], axis=1)
    D['LNLEN'] = np.log(D.n_chars.astype(float))  # 研报长度（稳健性检验的控制变量），下面和其他控制变量一样缩尾、不标准化
    new = {}
    for c in errors.ALL_Y + LAGS + [LEN]:
        new[c + '_RAW'] = D[c]
        new[c] = winsor(D[c])
    for c in CTRL:  # 先缩尾，再换成 %（同 forecast_accuracy 的 report_sample）
        scale = 100 if c in PCT else 1
        new[c + '_RAW'] = D[c] * scale
        new[c] = winsor(D[c]) * scale
    for d, n in zip(DV, NV):
        on = D[d].astype(bool)
        new[d] = on.astype(float)
        new[n + '_RAW'] = D[n].astype(float)
        new[n] = winsor(D[n].astype(float).where(on))  # 只用 D_c = 1 的研报求分位数；其余为缺失
    D = pd.concat([D.drop(columns=[c for c in new if c in D.columns]), pd.DataFrame(new)], axis=1)
    cols = (['report_id', 'code', 'ORG_CL', 'broker', 'broker_g', 'sw', 'date', 'month', 'base', 'RPT_YR_T', 'n_edges', 'model', 'model_g',
             'n_chars']
            + [hv(v, h) for h in HS for v in ('TY', 'LNHORIZON')]  # forecast_accuracy 的 y_sample 要读 LNHORIZON_Hh（不进回归）
            + [c for v in errors.ALL_Y + LAGS + CTRL + [LEN] for c in (v + '_RAW', v)]
            + DV + [c for n in NV for c in (n + '_RAW', n)])
    return D[cols]


def build(sample, version):
    """(研究范围, 回归样本)。数据文件的行只读 report_id 属于研究范围的。"""
    S = scope(sample, version)
    rows = errors.read_rows(set(S.report_id))
    return S, report_sample(S, rows)
