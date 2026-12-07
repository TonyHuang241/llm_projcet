"""category_divergence_cos_afd 的输出说明：每个输出文件是什么、每一列的中文含义，运行时写成输出目录里的 说明.txt（读输出文件的实际列，
没有登记含义的列会标出来），并把 NOTES、FILES 写进 manifest.json。沿用 category_divergence_cos_abvol.docs 的列说明，只补充和改写本研究的列。"""
from src.studies.category_divergence_abvol import docs as AD
from src.studies.category_divergence_cos_abvol import docs as CD

_AFD_RULE = ('EPS 预测，目标年度 = 月 t+1 所在日历年；预测发布日在 (月 t+1 月末 − 105 天, 月 t+1 月末] 内，每家券商（ORG_CL）只取最新一条'
             '（按发布日、创建时间、SEQ 排在最后的）')
COL = dict(CD.COL)
COL.update({
    'month_t1': '下一个自然月 t+1（YYYY-MM），下月预测离散度在这个月的月末计算（与沿用列 month_next 相同）',
    'month_next': '下一个自然月 t+1（YYYY-MM；沿用 cos_abvol 面板，与 month_t1 相同）',
    'Y_NEXT': '下月预测离散度的目标年度 = 月 t+1 所在日历年：月 t = 2024-01 至 2024-11 时为 2024，t = 2024-12（t+1 = 2025-01）时为 2025',
    'AFD_NEXT': f'下月预测离散度（原值，主口径）= 100 × SDF_NEXT ÷ |MEAN_NEXT|：afd.py 主口径 MAIN 用在月 t+1 上——{_AFD_RULE}；'
                '至少 2 家券商，|均值| ≥ 0.10 元才有定义',
    'N_NEXT': '下月预测离散度所用的券商数（窗口内对目标年度有 EPS 预测的券商家数；0 = 没有任何预测）',
    'MEAN_NEXT': '各券商最新 EPS 预测的均值（元；N_NEXT = 0 时缺失）',
    'SDF_NEXT': '各券商最新 EPS 预测的样本标准差（ddof = 1；N_NEXT ≤ 1 时缺失）',
    'CUT_NEXT': '1 = 券商数够（≥ 2）但 |MEAN_NEXT| < 0.10 元被剔除',
    'LN_AFD_NEXT': '【被解释变量】ln(1 + AFD_NEXT)',
    'AFD_NEXT_V2': '下月预测离散度，窗口 180 天（afd.py 的 V2 用在月 t+1 上；其余同 AFD_NEXT）',
    'N_NEXT_V2': 'AFD_NEXT_V2 所用的券商数', 'MEAN_NEXT_V2': 'AFD_NEXT_V2 的预测均值（元）', 'SDF_NEXT_V2': 'AFD_NEXT_V2 的样本标准差',
    'CUT_NEXT_V2': 'AFD_NEXT_V2 因 |均值| < 0.10 元被剔除记 1', 'LN_AFD_NEXT_V2': 'ln(1 + AFD_NEXT_V2)（稳健性第 9 行的被解释变量）',
    'AFD_NEXT_V3': '下月预测离散度，流量口径：只用月 t+1 当月（1 日至月末）发布的预测（afd.py 的 V3 用在月 t+1 上；其余同 AFD_NEXT）',
    'N_NEXT_V3': 'AFD_NEXT_V3 所用的券商数', 'MEAN_NEXT_V3': 'AFD_NEXT_V3 的预测均值（元）', 'SDF_NEXT_V3': 'AFD_NEXT_V3 的样本标准差',
    'CUT_NEXT_V3': 'AFD_NEXT_V3 因 |均值| < 0.10 元被剔除记 1', 'LN_AFD_NEXT_V3': 'ln(1 + AFD_NEXT_V3)（稳健性第 10 行的被解释变量）',
    'AFD_NEXT_V7': '下月预测离散度，至少 3 家券商（afd.py 的 V7 用在月 t+1 上；其余同 AFD_NEXT）',
    'N_NEXT_V7': 'AFD_NEXT_V7 所用的券商数（与 N_NEXT 相同）', 'MEAN_NEXT_V7': 'AFD_NEXT_V7 的预测均值（元）', 'SDF_NEXT_V7': 'AFD_NEXT_V7 的样本标准差',
    'CUT_NEXT_V7': 'AFD_NEXT_V7 因 |均值| < 0.10 元被剔除记 1（券商 ≥ 3 家时）', 'LN_AFD_NEXT_V7': 'ln(1 + AFD_NEXT_V7)（稳健性第 11 行的被解释变量）',
    'D_LN_AFD': '预测离散度的变化 = LN_AFD_NEXT − LN_AFD（稳健性第 12 行的被解释变量）',
    'MISS_NEXT': 'AFD_NEXT 的状态：defined = 有定义；brokers_lt2 = 券商不足 2 家；mean_cut = 券商 ≥ 2 家但 |均值| < 0.10 元被剔除；other = 其他（应没有）',
    'AFD_MAIN': '当月（月 t）预测离散度（原值，afd.py 主口径，沿用 cos_abvol 面板）',
    'LN_AFD': 'ln(1 + AFD_MAIN) 当月预测离散度：设定⑥和稳健性第 7 行的控制变量，稳健性第 8 行的被解释变量',
    'ENT_POOL': '大类分散度（沿用面板）：设定④和稳健性第 6 行的控制变量',
    'LN_TURN_CUR': 'ln(TURN_CUR) 当月换手率对数：设定④和稳健性第 6 行的当月市场变量',
    'RET_SD_CUR': '当月日收益标准差（当月市场变量：设定④、稳健性第 6 行）',
    'RET_CUR': '当月收益（月末收盘 ÷ 上月末收盘 − 1，后复权价；当月市场变量：设定④、稳健性第 6 行）',
    'ABS_RET_CUR': '|RET_CUR|（当月市场变量：设定④、稳健性第 6 行）',
    'AB_CUR': '当月异常成交额（cos_abvol 的被解释变量，沿用面板，本研究不用）',
    'AB_PREV': '上月异常成交额（沿用 cos_abvol 面板，本研究不用）',
    'n_PREV': '上月 t−1 的有效交易日数（沿用 cos_abvol 面板，本研究不用）', 'MONEY_PREV': '上月 t−1 有效日的日均成交额（沿用，本研究不用）',
    'n_P12LL': '月 t−13 至 t−2 的有效交易日数（沿用，本研究不用）', 'MONEY_P12LL': '月 t−13 至 t−2 有效日的日均成交额（沿用，本研究不用）',
    'AB_NEXT': '下月异常成交额（沿用面板，本研究不用）', 'AB6_CUR': '当月异常成交额，分母此前 6 个月（沿用面板，本研究不用）',
    'spec': '设定编号（被解释变量 LN_AFD_NEXT）：① 月份 FE、无控制变量；② ① + 基础控制变量（ln 总市值、ln 入选券商数、ln 平均图大小、平均研报年龄）；'
            '③ ② + 申万一级行业 FE；④ ③ + 当月市场变量（ln 当月换手率、当月日收益标准差、当月收益、当月收益绝对值）+ 大类分散度；'
            '⑤ 公司 + 月份 FE + 基础控制变量；⑥ ③ + 当月预测离散度 LN_AFD。robust.csv 各行都是 5',
    'x': '核心解释变量列名（CD_S_B5；robust.csv 第 2 行 B3 为 CD_S；compare_js.csv 里另有 JS_S_B5）',
    'y': '被解释变量列名（reg、robust、compare_js、fm 中；fe_r2 里为余弦分歧度本身：CD_S_B5 或 CD_S，原值不标准化）',
    'y_name': '被解释变量的中文名', 'x_name': '解释变量的中文名', 'controls': '控制变量（中文名）', 'note': '设定说明',
    'no': 'robust.csv 的行号 1–12（见 case）',
    'case': '稳健性编号（robust.csv 第 1–12 行：main 主设定；B3 至少 3 份；noQ1 去掉 1–3 月末；drop_dec 去掉月末 2024-12；no_ctrl 不加控制变量；'
            'add_mkt_ent 加当月市场变量和大类分散度；add_afd_cur 加当月预测离散度；y_cur 被解释变量换成当月预测离散度；y_v2 / y_v3 / y_v7 被解释变量换成'
            '窗口 180 天 / 只用下月当月发布 / 至少 3 家券商的下月预测离散度；y_change 被解释变量换成 LN_AFD_NEXT − LN_AFD）',
    'case_name': '稳健性说明',
    'group': '分组：全部 / 月末 t（YYYY-MM）/ 逐月平均（相关表）；desc_vars 全部在主样本上',
    'n_base': '该组的公司月数（主样本内）', 'n': '有定义的个数（回归表里为最终观测数，剔除单例之后）',
    'n_miss_brokers_lt2': '只在 AFD_NEXT 行：该组 AFD_NEXT 因券商不足 2 家缺失的个数',
    'n_miss_mean_cut': '只在 AFD_NEXT 行：该组 AFD_NEXT 因 |均值| < 0.10 元被剔除的个数',
    'var1': '变量 1', 'var2': '变量 2', 'var1_name': '变量 1 的中文名', 'var2_name': '变量 2 的中文名',
    'pearson': 'Pearson 相关系数（两者都有定义的观测上）', 'spearman': '秩相关 = x.rank().corr(y.rank())（并列取平均秩）',
    'step': '样本筛选步骤', 'term': '回归项列名', 'term_name': '回归项中文名',
    'item': '检查项（一 另法重算下月预测离散度；二 与月度研究 afd.parquet 逐格衔接；三 样本与变量构造；四 一致性；五 回归 numpy 手算；'
            '六 固定效应解释力与 cos_abvol 逐格相同；七 相关另算）',
    'mine': '自检另算的值', 'output': '输出文件里的值',
    'ok': 'True = 一致（相对容差 1e-9；numpy 最小二乘的系数 1e-8；计数精确相等）',
})

FILES = {
    'panel.parquet': '公司 × 月面板（全部变量）：category_divergence_cos_abvol 的 panel.parquet（CD_S 有定义的 2962 个公司月，月末 2024-01 至 2024-12；'
                     '余弦分歧度、控制变量、当月 AFD_MAIN / LN_AFD 原样沿用），加上本研究算的月 t+1 预测离散度（主口径 *_NEXT 和稳健性口径 *_NEXT_V2、'
                     '*_NEXT_V3、*_NEXT_V7）、目标年度 Y_NEXT、月 t+1（month_t1）、D_LN_AFD 和缺失原因 MISS_NEXT。主样本 = in_main（CD_S_B5 有定义）。',
    'reg.csv': '主回归：每行一个设定（①–⑥），主样本，被解释变量 LN_AFD_NEXT，核心解释变量 CD_S_B5（回归样本内标准化），按公司聚类。'
               '① 月份 FE；② ① + 基础控制变量；③ ② + 行业 FE；④ ③ + 当月市场变量 + ENT_POOL；⑤ 公司 + 月份 FE + 基础控制变量；⑥ ③ + LN_AFD。',
    'reg_controls.csv': '设定③、④、⑤、⑥里核心变量和每个控制变量的系数（常数项和固定效应不列）。',
    'compare_js.csv': '对照（只作参考）：同一批主样本上 CD_S_B5 和 JS_S_B5 各跑设定③、⑤、⑥（被解释变量 LN_AFD_NEXT）。',
    'fm.csv': '逐月截面回归（参考）：主样本，设定③ 去掉月份固定效应（保留行业固定效应和基础控制变量），指标在当月样本内标准化；每月一行（se、t 为当月'
              '按公司聚类，即异方差稳健），最后一行是 12 个月系数的均值（Fama-MacBeth）：se = 系数的标准差 ÷ √12，t = 均值 ÷ se，p 用 t(11)。'
              '做法同 cos_abvol（调用其 fama_macbeth）。',
    'robust.csv': '稳健性：12 行，全部是设定⑤的口径（公司 + 月份固定效应 + 基础控制变量，按公司聚类），每行只改一处（见 no、case、case_name）。'
                  '除第 2 行 B3（至少 3 份，解释变量 CD_S）外都在主样本上、解释变量 CD_S_B5。',
    'fe_r2.csv': '固定效应能解释多少余弦分歧度（与被解释变量无关）：调用 cos_abvol 的 fe_r2 在同一面板上重算，与 cos_abvol 的 fe_r2.csv 逐格相同'
                 '（manifest 的 link_checks 和自检第六组核对）。列含义同 cos_abvol。',
    'fe_r2_decomp.csv': '固定效应解释力的补充量（公司间 / 公司内方差占比、增量 R²、偏 R²），与 cos_abvol 的 fe_r2_decomp.csv 逐格相同。',
    'desc_vars.csv': '描述统计（主样本）：LN_AFD_NEXT、AFD_NEXT、N_NEXT、MEAN_NEXT、CD_S_B5、LN_AFD、AFD_MAIN、D_LN_AFD、三个稳健性口径的 LN_AFD_NEXT_*、'
                     'JS_S_B5 在全部公司月和每个月末的分布（n 为有定义个数，即逐月的定义数）；AFD_NEXT 行另给缺失原因计数。',
    'desc_corr.csv': '相关（主样本）：CD_S_B5 与 LN_AFD_NEXT、LN_AFD、D_LN_AFD，LN_AFD_NEXT 与 LN_AFD；全部、逐月、逐月平均的 Pearson 和秩相关。',
    'sample_steps.csv': '样本筛选每一步的公司月数：从主样本 2522 个公司月，到下月预测离散度有定义 / 缺失（券商不足 2 家、均值门槛剔除），'
                        '到各设定剔除单例前的样本，以及 reg.csv 各设定、robust.csv 各行、compare_js、fm、fe_r2 的最终观测数。',
    'manifest.json': '口径参数（AFD 各口径、设定、稳健性各行）、读入的预测文件清单（est_files）、运行时间、衔接核对（link_checks：与月度研究 afd.parquet '
                     '逐格相同、month_t1 = month_next、目标年度计数、fe_r2 与 cos_abvol 逐格相同等）、自检结果（selfcheck）。',
    'selfcheck.csv': '独立核对（主流程最后自动运行；也可 python -m src.studies.category_divergence_cos_afd.selfcheck 单独重跑）：每行一个检查项。',
    '说明.txt': '本文件。',
}

NOTES = [
    '本研究是 category_divergence_cos_abvol 的换被解释变量版：解释变量（余弦分歧度 CD_S_B5）、主样本（2522 个公司月）、基础控制变量都不变，'
    '面板直接读 cos_abvol 的 panel.parquet；被解释变量换成下一个月 t+1 的分析师 EPS 预测离散度 LN_AFD_NEXT = ln(1 + AFD_NEXT)。',
    'AFD_NEXT 把 category_divergence_monthly/afd.py 的主口径原样用在月 t+1 上（月末换成 t+1 的月末）：预测发布日在 (t+1 月末 − 105 天, t+1 月末] 内，'
    '每家券商取最新一条（即每家券商在下月月底之前最新一次的预测），至少 2 家，|均值| ≥ 0.10 元，AFD = 100 × 样本标准差 ÷ |均值|；'
    '读预测表和计算全部调用 afd.py 的 load_est、valid_rows、to_long、latest_by_broker、summarize、finish。',
    '目标年度 = 月 t+1 所在日历年。月 t = 2024-12 时 t+1 = 2025-01，目标年度变成 2025（其余月份都是 2024）：2025 年 1 月末时 2024 年报尚未公布，'
    '窗口内多数预测的基准年 RPT_YR_T 仍是 2023，2025 年是其第 2 年预测（EPS_T2）。这是主口径照搬的结果，保留；稳健性第 4 行去掉月末 2024-12。',
    '衔接核对：t+1 仍在 2024 年时（t = 2024-01 至 2024-11），本研究算出的月 t+1 的 AFD、券商数、均值、标准差、门槛剔除标记（主口径和 V2、V3、V7）'
    '与月度研究 afd.parquet 中该公司 t+1 月的对应列逐格相同（326 家公司 × 11 个月全部比较，见 manifest 的 link_checks.afd_next_vs_monthly_afd）。',
    '读入的预测文件为 2023-09 至 2025-01（月 t+1 = 2024-02 至 2025-01 的月末往前 180 天覆盖到的月份），清单见 manifest 的 est_files；'
    'load_est 核对每个文件的 RPT_DT 都在该月内。',
    '稳健性统一用设定⑤（公司 + 月份固定效应 + 基础控制变量），每行只改一处：第 2 行至少 3 份研报（解释变量 CD_S）；第 3 行去掉 2024 年 1–3 月末；'
    '第 4 行去掉月末 2024-12；第 5 行不加控制变量；第 6 行加当月市场变量和大类分散度；第 7 行加当月预测离散度 LN_AFD；第 8 行被解释变量换成 LN_AFD'
    '（同期关系）；第 9–11 行被解释变量换成窗口 180 天 / 只用下月当月发布 / 至少 3 家券商的下月预测离散度；第 12 行被解释变量换成 LN_AFD_NEXT − LN_AFD。',
    '设定⑥和稳健性第 7 行把当月预测离散度（被解释变量滞后一期）作控制变量；预测离散度持续性很强，系数反映的是在当月离散度之外对下月离散度的解释。'
    '设定⑤含公司固定效应，加滞后被解释变量（稳健性第 7 行）在 T = 12 时有动态面板（Nickell）偏误，只作参考。',
    '逐月截面回归无法放公司固定效应，不进 robust.csv；fm.csv 单独给设定③去掉月份固定效应后的逐月截面回归和 Fama-MacBeth 均值，只作参考。',
    'fe_r2.csv、fe_r2_decomp.csv 只涉及余弦分歧度本身，调用 cos_abvol 的 fe_r2 在同一面板上重算，与 cos_abvol 的输出逐格相同。',
    '核心解释变量在每个回归样本内标准化（均值 0、标准差 1；有单例剔除时在剔除之后标准化）；被解释变量是 ln(1 + AFD)，AFD 以百分比计。',
    '标准误：src.ols 的 CR1 聚类稳健标准误（按公司），p 值用 t(聚类数 − 1)。',
]


def write_readme(out):
    lines = ['category_divergence_cos_afd 输出说明（运行时自动生成；写简报只需看本文件和各输出文件）', '',
             '研究：分析师逻辑图的余弦分歧度（五大类影响因素数量向量两两余弦相似度均值的补数）与下一个月分析师 EPS 预测离散度的关系'
             '（公司 × 月面板，月末 t = 2024-01 至 2024-12，被解释变量在月 t+1 的月末计算）。',
             '详细口径见 src/studies/category_divergence_cos_afd/__init__.py 开头和 manifest.json 的 params、notes。', '',
             '一、变量',
             '  CD_S_B5（核心解释变量）：月 t 的余弦分歧度，至少 5 份图非空入选研报（同 cos_abvol）。',
             '  AFD_NEXT：月 t+1 的预测离散度 = 100 × 样本标准差 ÷ |均值|，预测为各券商在 (t+1 月末 − 105 天, t+1 月末] 内对 t+1 所在日历年 EPS 的最新一条，'
             '至少 2 家，|均值| ≥ 0.10 元。LN_AFD_NEXT = ln(1 + AFD_NEXT) 为被解释变量。',
             '  LN_AFD：月 t 的预测离散度 ln(1 + AFD_MAIN)（同一口径用在月 t 上）。D_LN_AFD = LN_AFD_NEXT − LN_AFD。',
             '  基础控制变量：LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN；当月市场变量：LN_TURN_CUR、RET_SD_CUR、RET_CUR、ABS_RET_CUR；大类分散度 ENT_POOL。', '',
             '二、设定（主样本；被解释变量 LN_AFD_NEXT；CD_S_B5 在回归样本内标准化；按公司聚类）',
             '  ① 月份固定效应，无控制变量；② ① + 基础控制变量；③ ② + 申万一级行业固定效应；④ ③ + 当月市场变量 + ENT_POOL；',
             '  ⑤ 公司 + 月份固定效应 + 基础控制变量；⑥ ③ + LN_AFD。稳健性（robust.csv 12 行）全部用 ⑤ 的口径；逐月截面（fm.csv）用 ③ 去掉月份固定效应。', '',
             '三、注意事项']
    lines += [f'  {i}. {n}' for i, n in enumerate(NOTES, 1)]
    lines += ['', '四、文件和列']
    missing = []
    for f, desc in FILES.items():
        p = out / f
        lines.append(f'【{f}】{desc}')
        if not p.exists():
            lines.append('')
            continue
        for c in AD.schema_cols(p):
            d = COL.get(c)
            if d is None:
                missing.append(f'{f}:{c}')
                d = '（未登记）'
            lines.append(f'    {c}：{d}')
        lines.append('')
    (out / '说明.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if missing:
        print(f'说明.txt 里有 {len(missing)} 列未登记含义：{missing[:30]}')
    return missing
