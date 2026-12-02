"""category_accuracy 的回归：分析一（五类哑变量）和分析二（只看有某类逻辑链的研报，因素个数），全部用 src.ols.fit。

估计、标准误、单例剔除、年度的取法照搬 forecast_accuracy（import 它的 y_sample、lag_of）：样本 = 回归样本中 Y、X、控制变量、
固定效应、聚类变量都不缺失的观测，再反复剔除固定效应单例；标准误按公司（code）聚类，CR1，p 值用 t(G−1)；年度 ty = 该窗口的
目标财年 TY_Hh。控制变量 = 六个控制变量 + 同一窗口的 PEERLAG_Hh（数据文件的各定义也用它，同旧研究）。
设定（SPECS，reg_all 的 fe 列）：none 无；industry 行业 + 年度；firm 公司 + 年度；firm+broker 公司 + 年度 + 券商（主设定，同旧研究
的基准）；firm+broker+model 再加抽取模型分组 model_g（稳健性）；firm+broker+len 固定效应同主设定、控制变量再加研报长度
LNLEN = ln(n_chars)（稳健性，不和抽取模型固定效应叠加）。

块（reg_all 的 block 列；行序同下）
  specs        分析一：主变量 PMED180_NP 三个窗口 × 六档设定，五个 D_c 同时放入，standardize=False。
               分析二：每个大类 c，样本限 D_c = 1，X = N_c（已在回归样本中 D_c = 1 的研报内缩尾），在估计样本内标准化
               （standardize=True）；大类 × 三个窗口 × 六档设定。
  single       分析一：主变量三个窗口 × 六档设定，每个回归只放一个 D_c（五个各自估计），standardize=False。
  definitions  不同准确度指标：数据文件其余 51 列（errors.ALL_Y 除主变量三列）× 主设定；分析一五个 D_c 同时放入，分析二每类
               D_c = 1 的研报放入 N_c（缩尾、标准化同 specs）。主变量三列的主设定结果就是 specs 块里的行，不重复估计。
另记两张辅助表：分析二各估计样本中 N_c（缩尾后、标准化前）的均值和标准差（n_sd，specs 和 definitions 块），以及分析一
（同时放入）主设定估计样本中 54 个 Y 的均值和标准差（y_sd）。
某格 fit 没有结果时 reg_all 里没有这一行，表里写 NA。

reg_all.csv 的列：analysis（a1 / a2）、block（上面的块名）、category（分析一为“全部”，分析二为样本限定的大类）、Y、fe（设定名）、
fe_cols、X（'+' 连接的变量名）、term、role（x 逻辑链变量 / peerlag 同行时滞 / control 控制变量，LNLEN 也记 control）、coef、se、t、
p、n、n_clusters、n_singletons、adj_r2、r2、k。系数是原始单位（没有乘 100）。
"""
import pandas as pd

from src.ols import fit
from src.studies.category_accuracy.sample import CATS, D_OF, DV, LAGS, LEN, N_OF, Y_OTHER, YS
from src.studies.forecast_accuracy.errors import ALL_Y
from src.studies.forecast_accuracy.regressions import lag_of, y_sample
from src.studies.forecast_accuracy.sample import CTRL

# 设定名 -> (固定效应列, 六个控制变量和 PeerLag 之外另加的控制变量)
SPECS = {'none': ([], []), 'industry': (['sw', 'ty'], []), 'firm': (['code', 'ty'], []),
         'firm+broker': (['code', 'ty', 'broker_g'], []),
         'firm+broker+model': (['code', 'ty', 'broker_g', 'model_g'], []),
         'firm+broker+len': (['code', 'ty', 'broker_g'], [LEN])}
FE_COLS = {k: v[0] for k, v in SPECS.items()}
FE5 = list(SPECS)  # 全部设定（名字沿用 FE5，现为六档）
FE_MAIN = 'firm+broker'
ALL = '全部'
BLOCKS = ['specs', 'single', 'definitions']
COLS = ['analysis', 'block', 'category', 'Y', 'fe', 'fe_cols', 'X', 'term', 'role', 'coef', 'se', 't', 'p', 'n', 'n_clusters',
        'n_singletons', 'adj_r2', 'r2', 'k']
KEEP = ('coef', 'se', 't', 'p', 'n', 'n_clusters', 'n_singletons', 'adj_r2', 'r2', 'k')


def controls(y, spec=FE_MAIN):
    return CTRL + [lag_of(y)] + SPECS[spec][1]


def role(term, xs):
    return 'x' if term in xs else 'peerlag' if term in LAGS else 'control'


def one(analysis, block, category, d, y, xs, spec, standardize):
    """一次回归 -> (reg_all 格式的行列表, 估计样本或 None)。"""
    res, s = fit(d, y, xs, controls(y, spec), FE_COLS[spec], 'code', standardize=standardize, terms=True)
    rows = [{'analysis': analysis, 'block': block, 'category': category, 'Y': y, 'fe': spec, 'fe_cols': '+'.join(FE_COLS[spec]),
             'X': '+'.join(xs), 'term': r['X'], 'role': role(r['X'], xs), **{k: r[k] for k in KEEP}} for r in res]
    return rows, s


def run_all(D):
    """全部回归 -> (reg_all 长表, n_sd, y_sd)。D = 回归样本（sample.report_sample）。"""
    rows, sds, ysd = [], [], []

    def a1(block, y, specs, xsets):
        d = y_sample(D, y)
        for spec in specs:
            for xs in xsets:
                r, s = one('a1', block, ALL, d, y, xs, spec, standardize=False)
                rows.extend(r)
                if block != 'single' and spec == FE_MAIN and s is not None:
                    ysd.append({'Y': y, 'n': len(s), 'mean': float(s[y].mean()), 'sd': float(s[y].std())})

    def a2(block, c, y, specs):
        d = y_sample(D[D[D_OF[c]] == 1], y)
        for spec in specs:
            r, s = one('a2', block, c, d, y, [N_OF[c]], spec, standardize=True)
            rows.extend(r)
            if s is not None:
                x = D.loc[s.index, N_OF[c]]  # 估计样本里缩尾后、标准化前的 N_c
                sds.append({'block': block, 'category': c, 'Y': y, 'fe': spec, 'n': len(x), 'mean': float(x.mean()),
                            'sd': float(x.std())})

    for y in YS:  # specs：分析一
        a1('specs', y, FE5, [DV])
    for c in CATS:  # specs：分析二（行序：大类在外、窗口在内）
        for y in YS:
            a2('specs', c, y, FE5)
    for y in YS:  # single
        a1('single', y, FE5, [[d] for d in DV])
    for y in Y_OTHER:  # definitions
        a1('definitions', y, [FE_MAIN], [DV])
        for c in CATS:
            a2('definitions', c, y, [FE_MAIN])
    reg = pd.DataFrame(rows, columns=COLS)
    assert not reg.duplicated(['analysis', 'block', 'category', 'Y', 'fe', 'X', 'term']).any()
    ysd = pd.DataFrame(ysd, columns=['Y', 'n', 'mean', 'sd']).set_index('Y').reindex(ALL_Y).reset_index()
    return reg, pd.DataFrame(sds, columns=['block', 'category', 'Y', 'fe', 'n', 'mean', 'sd']), ysd
