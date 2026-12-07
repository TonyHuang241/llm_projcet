"""category_divergence_cos_outcomes 的输出说明：每个输出文件是什么、每一列的中文含义，运行时写成输出目录里的 说明.txt（读输出文件的实际列，
没有登记含义的列会标出来），并把 NOTES、FILES 写进 manifest.json。沿用 category_divergence_cos_afd.docs 的列说明，只补充和改写本研究的列。"""
from src.studies.category_divergence_abvol import docs as AD
from src.studies.category_divergence_cos_afd import docs as KD

_NOT_USED = '（沿用 cos_afd 面板，本研究不用）'
COL = dict(KD.COL)
COL.update({
    # ---- 沿用列里需要改写说明的
    'LN_AFD': 'ln(1 + AFD_MAIN) 当月（月 t）预测离散度：被解释变量 1 的同期版本（robust.csv y_cur 行）',
    'AFD_MAIN': '当月（月 t）预测离散度（原值，afd.py 主口径，沿用 cos_abvol 面板）',
    'ENT_POOL': '大类分散度（沿用面板，本研究的回归不用）',
    'LN_TURN_CUR': 'ln(TURN_CUR) 当月换手率对数（沿用面板，本研究的回归不用）',
    'RET_SD_CUR': '当月日收益标准差（小数，ddof = 1，当月 traded 且有日收益的日子至少 5 个；沿用面板，本研究的回归不用）。'
                  'VOL_CUR = 100 × RET_SD_CUR（VOL_CUR 有定义时逐格相同，见自检）',
    'RET_CUR': '当月收益（月末收盘 ÷ 上月末收盘 − 1，后复权价；沿用面板，本研究的回归不用）',
    'ABS_RET_CUR': '|RET_CUR|（沿用面板，本研究的回归不用）',
    'LN_AFD_NEXT': '【被解释变量 1】下月预测离散度 ln(1 + AFD_NEXT)（cos_afd 的定义和算法，与 cos_afd 的 panel.parquet 逐格相同）',
    'LN_AFD_NEXT_V2': 'ln(1 + AFD_NEXT_V2)，窗口 180 天的下月预测离散度（robust_alt.csv 被解释变量 1 的替代口径）',
    'LN_AFD_NEXT_V3': 'ln(1 + AFD_NEXT_V3)，只用月 t+1 当月发布的预测' + _NOT_USED,
    'LN_AFD_NEXT_V7': 'ln(1 + AFD_NEXT_V7)，至少 3 家券商' + _NOT_USED,
    'D_LN_AFD': '【被解释变量 7】预测离散度的变化 = LN_AFD_NEXT − LN_AFD（月 t+1 与月 t 的 ln(1 + AFD) 之差；两期都有定义才有）',
    'AFD_PREV': '上月（月 t−1）预测离散度（原值，afd.py 主口径用在月 t−1 上，目标年度 = 月 t−1 所在日历年；t = 2024-01 时为 2023）',
    'LN_AFD_PREV': 'ln(1 + AFD_PREV)',
    'D_LN_AFD_CUR': '同期版本：预测离散度的变化 = LN_AFD − LN_AFD_PREV（月 t 与月 t−1 之差；被解释变量 7 的 y_cur 行）',
    # ---- 收益类
    'NEST_NEXT': 'β 估计窗口（月 t−11 至 t 这 12 个自然月）的有效日数（有效日 = traded 且有日收益）；≥ 120 时 β 有定义',
    'NDAY_NEXT': '月 t+1 的有效日数；≥ 10 时 RAWEX / VOL / IVOL（及 β 有定义时的 AR）有定义',
    'BETA_CAPM_NEXT': 'CAPM β：月 t−11 至 t 的有效日上，个股日超额收益（日收益 − RF）对 MKT 带截距 OLS 的斜率',
    'B_MKT_NEXT': 'FF3 的 MKT 系数：月 t−11 至 t 的有效日上，个股日超额收益对 MKT、SMB、HML 带截距 OLS',
    'B_SMB_NEXT': 'FF3 的 SMB 系数（同上）', 'B_HML_NEXT': 'FF3 的 HML 系数（同上）',
    'RAWEX_NEXT': '下月超额收益（%，未做风险调整）= 100 × Σ_{月 t+1 有效日}(日收益 − RF)，NDAY_NEXT ≥ 10（robust_alt.csv 被解释变量 2、3 的替代口径）',
    'AR_CAPM_NEXT': '【被解释变量 2】下月 CAPM 超额回报（%）= 100 × Σ_{月 t+1 有效日}(日超额收益 − BETA_CAPM_NEXT × MKT)，不减截距；'
                    'NEST_NEXT ≥ 120 且 NDAY_NEXT ≥ 10',
    'AR_FF3_NEXT': '【被解释变量 3】下月 FF3 超额回报（%）= 100 × Σ_{月 t+1 有效日}(日超额收益 − B_MKT × MKT − B_SMB × SMB − B_HML × HML)，'
                   '不减截距；NEST_NEXT ≥ 120 且 NDAY_NEXT ≥ 10',
    'VOL_NEXT': '下月波动率原值（%）= 100 × 月 t+1 有效日日收益的样本标准差（ddof = 1），NDAY_NEXT ≥ 10（robust_alt.csv 被解释变量 4 的替代口径）',
    'IVOL_NEXT': '下月 FF3 特质波动率原值（%）= 100 × sqrt(SSR ÷ (n − 4))，SSR 为月 t+1 有效日上日超额收益对 MKT、SMB、HML 带截距 OLS 的'
                 '残差平方和，n = NDAY_NEXT ≥ 10（robust_alt.csv 被解释变量 5 的替代口径）',
    'LN_VOL_NEXT': '【被解释变量 4】ln(VOL_NEXT)', 'LN_IVOL_NEXT': '【被解释变量 5】ln(IVOL_NEXT)',
    'NEST_CUR': '同期版本：β 估计窗口（月 t−12 至 t−1）的有效日数', 'NDAY_CUR': '同期版本：月 t 的有效日数',
    'BETA_CAPM_CUR': '同期版本的 CAPM β（月 t−12 至 t−1）', 'B_MKT_CUR': '同期版本的 FF3 MKT 系数（月 t−12 至 t−1）',
    'B_SMB_CUR': '同期版本的 FF3 SMB 系数', 'B_HML_CUR': '同期版本的 FF3 HML 系数',
    'RAWEX_CUR': '同期版本：当月超额收益（%，未做风险调整）', 'AR_CAPM_CUR': '同期版本：当月 CAPM 超额回报（%；被解释变量 2 的 y_cur 行）',
    'AR_FF3_CUR': '同期版本：当月 FF3 超额回报（%；被解释变量 3 的 y_cur 行）', 'VOL_CUR': '同期版本：当月波动率原值（%）',
    'IVOL_CUR': '同期版本：当月 FF3 特质波动率原值（%）', 'LN_VOL_CUR': 'ln(VOL_CUR)（被解释变量 4 的 y_cur 行）',
    'LN_IVOL_CUR': 'ln(IVOL_CUR)（被解释变量 5 的 y_cur 行）',
    'MISS_AR_NEXT': 'AR_CAPM_NEXT / AR_FF3_NEXT 的状态：defined；est_days_lt120 = 估计窗口有效日 < 120（月 t+1 够）；days_lt10 = 月 t+1 有效日 < 10'
                    '（估计窗口够）；both = 两者都不够',
    'MISS_VOL_NEXT': 'VOL_NEXT / IVOL_NEXT（及 RAWEX_NEXT）的状态：defined；days_lt10 = 月 t+1 有效日 < 10',
    'MISS_AR_CUR': '同期版本 AR 的状态（取值同 MISS_AR_NEXT）', 'MISS_VOL_CUR': '同期版本 VOL / IVOL 的状态（取值同 MISS_VOL_NEXT）',
    # ---- 背离度
    'NNEW_NEXT': '月 t+1 内对目标年度（月 t+1 所在日历年）发布过 EPS 预测的券商数（新预测）',
    'NOLD_NEXT': '在 (月 t 月末 − 180 天, 月 t 月末] 内对同一目标年度发布过 EPS 预测的券商数（旧预测）',
    'NPAIR_NEXT': '新旧预测都有的券商数 = U + D + SAME', 'U_NEXT': '上调家数 U（新 > 旧）', 'D_NEXT': '下调家数 D（新 < 旧）',
    'SAME_NEXT': '不变家数（新 = 旧，不计入背离度）',
    'RD_NEXT': '【被解释变量 6】下月预测调整背离度 = 1 − |2p − 1|，p = U ÷ (U + D)；U + D ≥ 3 时有定义（0 = 全部同向，1 = 上调下调各半）',
    'RD_NEXT_M2': '同 RD_NEXT，门槛 U + D ≥ 2（robust_alt.csv）', 'RD_NEXT_M5': '同 RD_NEXT，门槛 U + D ≥ 5（robust_alt.csv）',
    'NNEW_NEXT_L105': '旧预测回看 105 天口径的 NNEW', 'NOLD_NEXT_L105': '旧预测回看 105 天：(月 t 月末 − 105 天, 月 t 月末] 内有旧预测的券商数',
    'NPAIR_NEXT_L105': '旧预测回看 105 天口径的 NPAIR', 'U_NEXT_L105': '旧预测回看 105 天口径的 U', 'D_NEXT_L105': '旧预测回看 105 天口径的 D',
    'SAME_NEXT_L105': '旧预测回看 105 天口径的不变家数', 'RD_NEXT_L105': '旧预测回看 105 天的背离度（门槛 3，robust_alt.csv）',
    'NNEW_NEXT_NP': '净利润预测（PROFIT_T）口径的 NNEW', 'NOLD_NEXT_NP': '净利润预测口径的 NOLD', 'NPAIR_NEXT_NP': '净利润预测口径的 NPAIR',
    'U_NEXT_NP': '净利润预测口径的 U', 'D_NEXT_NP': '净利润预测口径的 D', 'SAME_NEXT_NP': '净利润预测口径的不变家数',
    'RD_NEXT_NP': '用净利润预测判断调整方向的背离度（回看 180 天、门槛 3，robust_alt.csv）',
    'NNEW_CUR': '同期版本：月 t 内发布新预测的券商数（目标年度 = 月 t 所在日历年）',
    'NOLD_CUR': '同期版本：(月 t−1 月末 − 180 天, 月 t−1 月末] 内有旧预测的券商数', 'NPAIR_CUR': '同期版本的 NPAIR',
    'U_CUR': '同期版本的 U', 'D_CUR': '同期版本的 D', 'SAME_CUR': '同期版本的不变家数',
    'RD_CUR': '同期版本：当月预测调整背离度（被解释变量 6 的 y_cur 行）',
    'MISS_RD_NEXT': 'RD_NEXT 的状态：defined；no_new = 月 t+1 没有任何券商发布新预测；no_pair = 有新预测但没有券商同时有旧预测；'
                    'all_same = 有配对但全部不变（U + D = 0）；ud_lt3 = U + D 为 1 或 2',
    'MISS_RD_CUR': '同期版本 RD 的状态（取值同 MISS_RD_NEXT）',
    # ---- 因子
    'date': '交易日（YYYYMMDD）', 'formation_year': '当天所用 SMB / HML 分组的年份（该年 6 月最后一个交易日分组）',
    'RF': '日度无风险利率 = (1 + 1.5%)^(1/242) − 1（category_divergence_monthly_returns 的 RF_DAY）',
    'RM': '市场日收益：当天有收益的全部沪深 A 股（60、00、30、68 开头）以上一个未停牌日的总市值加权',
    'MKT': '市场因子 = RM − RF', 'SMB': '规模因子 =（SL + SM + SH）÷ 3 −（BL + BM + BH）÷ 3',
    'HML': '价值因子 =（SH + BH）÷ 2 −（SL + BL）÷ 2', 'n_market': '当天参与市场收益计算的股票数',
    'SL': '小规模、低账面市值比组合的日收益（组内当天有收益的股票，以上一个未停牌日的总市值加权）', 'SM': '小规模、中账面市值比组合的日收益',
    'SH': '小规模、高账面市值比组合的日收益', 'BL': '大规模、低账面市值比组合的日收益', 'BM': '大规模、中账面市值比组合的日收益',
    'BH': '大规模、高账面市值比组合的日收益',
    'n_SL': '当天 SL 组合里有收益的股票数', 'n_SM': '当天 SM 组合里有收益的股票数', 'n_SH': '当天 SH 组合里有收益的股票数',
    'n_BL': '当天 BL 组合里有收益的股票数', 'n_BM': '当天 BM 组合里有收益的股票数', 'n_BH': '当天 BH 组合里有收益的股票数',
    'year': '分组年份 Y', 'form_date': '分组日：Y 年 6 月最后一个交易日（规模用这一天的总市值）',
    'dec_date': 'Y−1 年 12 月最后一个交易日（账面市值比的分母用这一天的总市值）',
    'hold_start': '持有期第一个交易日（分组日之后第一个交易日）', 'hold_end': '持有期最后一个交易日（Y+1 年 6 月最后一个交易日；2024 年分组截到 2025-01-31 前最后一个交易日）',
    'n_june_rows': '分组日的行情行数（股票池内，含停牌行）', 'n_june_mkcap_pos': '分组日有行情行且总市值 > 0 的股票数',
    'n_with_dec_mkcap_pos': '其中 Y−1 年 12 月最后一个交易日也有行情行且总市值 > 0 的股票数',
    'n_be_missing': '其中财务表没有 Y−1 年报（report_date = Y−1 年 1231）或总资产 / 总负债缺失的股票数',
    'n_be_nonpositive': '其中账面净资产（总资产 − 总负债）≤ 0 的股票数', 'n_eligible': '入池股票数（以上条件都满足）',
    'size_median': '入池股票分组日总市值的中位数（元）；≤ 中位数记小（S）',
    'bm_p30': '入池股票账面市值比的 30% 分位（numpy 线性插值）；≤ 记低（L）', 'bm_p70': '账面市值比的 70% 分位；> 记高（H），其余记中（M）',
    'financial_report_date': '所用年报的报告期', 'portfolio': '组合（SL、SM、SH、BL、BM、BH）', 'n_stocks': '组合的股票数（分组时）',
    'me_mean_yi': '组合内分组日总市值均值（亿元）', 'me_median_yi': '组合内分组日总市值中位数（亿元）', 'bm_mean': '组合内账面市值比均值',
    'bm_min': '组合内账面市值比最小值', 'bm_max': '组合内账面市值比最大值',
    'n_hold_days_in_factor_range': '持有期落在 factors_daily.csv 范围（2023-01-01 至 2025-01-31）内的交易日数',
    'daily_n_min': '这些交易日里组合当天有收益的股票数的最小值', 'daily_n_mean': '同上，均值', 'daily_n_max': '同上，最大值',
    # ---- 回归表
    'outcome_no': '被解释变量编号 1–7（1 LN_AFD_NEXT、2 AR_CAPM_NEXT、3 AR_FF3_NEXT、4 LN_VOL_NEXT、5 LN_IVOL_NEXT、6 RD_NEXT、7 D_LN_AFD）',
    'outcome': '被解释变量（这一行属于哪个被解释变量的结果）', 'outcome_name': '被解释变量的中文名',
    'y': '这一回归实际用的被解释变量列名（robust.csv 的 y_cur 行为同期版本，robust_alt.csv 为替代口径；fe_r2 里为余弦分歧度本身）',
    'spec': '设定编号：① 月份 FE、无控制变量；② ① + 基础控制变量（ln 总市值、ln 入选券商数、ln 平均图大小、平均研报年龄）；③ ② + 申万一级行业 FE；'
            '④ 公司 + 月份 FE + 基础控制变量（= cos_afd 的设定⑤）。所有设定都不加当月市场变量和大类分散度。'
            'robust.csv、robust_alt.csv 各行都是 4，fm.csv 为 3',
    'x': '核心解释变量列名（CD_S_B5；robust.csv 的 B3 行为 CD_S）',
    'coef': '系数（核心解释变量已在回归样本内标准化：CD_S_B5 高 1 个标准差，被解释变量变化多少，单位同被解释变量；'
            'reg_controls.csv 里控制变量的系数是原始单位，控制变量不标准化）',
    'note': '设定说明',
    'no': '行号（robust.csv 每个被解释变量内 1–6，见 case；robust_alt.csv 1–9）',
    'case': 'robust.csv：main 主设定；B3 至少 3 份研报；noQ1 去掉 2024 年 1–3 月末；drop_dec 去掉月末 2024-12；no_ctrl 不加控制变量；'
            'y_cur 被解释变量换成同期（月 t）版本。robust_alt.csv：替代口径的列名',
    'case_name': '稳健性 / 替代口径说明',
    'group': '分组：全部 / 月末 t（YYYY-MM）/ 逐月平均（相关表）；desc_vars 全部在主样本上',
    'n_base': '该组的公司月数（主样本内）', 'n': '有定义的个数（回归表里为最终观测数，剔除单例之后）',
    'step': '样本步骤（编号 k.x 的 k 为被解释变量编号）',
    'item': '检查项（一 因子；二 收益类变量另法重算；三 背离度另法重算；四 与 cos_afd / 现有面板的衔接；五 样本与变量构造；六 一致性；'
            '七 回归 numpy 手算；八 固定效应解释力；九 相关另算）',
    'mine': '自检另算的值', 'output': '输出文件里的值（或期望值）',
    'ok': 'True = 一致（相对容差 1e-9；numpy 最小二乘的系数 1e-8；计数精确相等）',
})

FILES = {
    'panel.parquet': '公司 × 月面板（全部变量）：cos_afd 的面板构造（cos_abvol 的 panel.parquet，CD_S 有定义的 2962 个公司月，月末 2024-01 至 2024-12；'
                     '加月 t+1 预测离散度），再加本研究的收益类变量（β、AR、RAWEX、VOL、IVOL，下月版本 *_NEXT 和同期版本 *_CUR）、预测调整背离度'
                     '（U、D、SAME、RD 及替代口径）、月 t−1 的预测离散度和预测离散度的变化（D_LN_AFD、D_LN_AFD_CUR）、缺失原因。主样本 = in_main（CD_S_B5 有定义）。',
    'factors_daily.csv': '日度因子（2023-01-01 至 2025-01-31 的每个交易日一行）：RF、RM、MKT、SMB、HML 和六个规模 × 账面市值比组合的日收益、股票数。',
    'factor_portfolios.csv': '三次分组（2022、2023、2024 年 6 月最后一个交易日）× 六个组合一行：入池各步的股票数、规模中位数、账面市值比 30% / 70% 分位、'
                             '组合股票数、市值和账面市值比、持有期内每天有收益的股票数的最小 / 均值 / 最大。',
    'reg.csv': '主回归：7 个被解释变量 × 设定①–④ = 28 行，主样本，核心解释变量 CD_S_B5（回归样本内标准化），按公司聚类。',
    'reg_controls.csv': '设定②③④里核心变量和每个基础控制变量的系数、标准误、t、p、n（常数项和固定效应不列），每个被解释变量分别列出：'
                        '7 × 3 × 5 = 105 行；fe 列为该回归的固定效应（同 reg.csv）。核心变量在回归样本内标准化，控制变量是原始单位、不标准化。',
    'robust.csv': '稳健性：每个被解释变量 6 行（共 42 行），全部是设定④的口径（公司 + 月份固定效应，按公司聚类），每行只改一处（见 no、case、case_name）。',
    'robust_alt.csv': '各被解释变量自己的替代口径（设定④）：预测离散度窗口 180 天；两个超额回报换成不做风险调整的下月超额收益（两行是同一回归）；'
                      '波动率、特质波动率用原值；背离度门槛 U + D ≥ 2、≥ 5，旧预测回看 105 天，用净利润预测。预测离散度的变化没有替代口径。',
    'fm.csv': '逐月截面回归（参考）：每个被解释变量，主样本，设定③去掉月份固定效应，指标在当月样本内标准化；每月一行，最后一行是 12 个月系数的均值'
              '（Fama-MacBeth：se = 系数标准差 ÷ √12，p 用 t(11)）。调用 cos_abvol 的 fama_macbeth。',
    'fe_r2.csv': '固定效应能解释多少余弦分歧度（与被解释变量无关）：调用 cos_abvol 的 fe_r2 在同一面板上重算，与 cos_afd 的 fe_r2.csv 逐格相同。',
    'fe_r2_decomp.csv': '固定效应解释力的补充量，与 cos_afd 的 fe_r2_decomp.csv 逐格相同。',
    'desc_vars.csv': '描述统计（主样本）：CD_S_B5、七个被解释变量、原值和中间量（AFD_NEXT、RAWEX、VOL、IVOL、U、D、SAME、β 等）、同期版本、替代口径，'
                     '全部公司月和每个月末（n 为有定义个数，即逐月定义数）。',
    'desc_corr.csv': '相关（主样本）：CD_S_B5 与七个被解释变量、七个被解释变量两两之间；全部、逐月、逐月平均的 Pearson 和秩相关（x.rank().corr(y.rank())）。',
    'sample_steps.csv': '主样本里每个被解释变量有定义多少、缺失原因，各设定剔除单例前的样本，以及 reg / robust / robust_alt 各行的最终观测数。',
    'manifest.json': '口径参数、读入的预测文件清单、因子概况（2024 年日均值、年化波动、相关，三次分组的分位点）、衔接核对（link_checks）、自检结果（selfcheck）。',
    'selfcheck.csv': '独立核对（主流程最后自动运行；也可 python -m src.studies.category_divergence_cos_outcomes.selfcheck 单独重跑）：每行一个检查项。',
    '说明.txt': '本文件。',
}

NOTES = [
    '本研究是 category_divergence_cos_afd 的扩展版：解释变量（余弦分歧度 CD_S_B5）、主样本（2522 个公司月）、基础控制变量都不变；去掉 cos_afd 的设定④'
    '（加当月市场变量和大类分散度）和设定⑥（加当月预测离散度），所有回归都不加当月市场变量和大类分散度；被解释变量扩展为七个'
    '（都是月 t+1 的值或月 t 到 t+1 的变化），每个都按设定①–④回归（本研究的④ = cos_afd 的⑤：公司 + 月份 FE + 基础控制变量）。',
    '有效日 = 个股 traded（未停牌、收盘价 > 0、总市值非缺失且 > 0，src/accuracy/controls.py 的口径）且有日收益的交易日。个股日收益 = 当日后复权收盘价 ÷ '
    '上一个 traded 日的收盘价 − 1（停牌日没有收益，复牌日相对停牌前最后一个收盘价）；行情从 2020-01-01 读起，所以只有真正的上市首日没有收益。'
    '股票池：沪深 A 股（代码 0、3、6 开头，即 60、00、30、68，不含北交所 92、83 开头）。',
    '无风险利率 RF = (1 + 1.5%)^(1/242) − 1（直接用 category_divergence_monthly_returns.compute.RF_DAY，按 242 个交易日复利折算；与 1.5% ÷ 242 的单利折算'
    '相差约 4.6 × 10⁻⁷/日）。市场因子 MKT = 当天有收益的全部股票池股票以上一个未停牌日总市值加权的日收益 − RF；与 monthly_returns 的 market_daily.csv '
    '在其覆盖的 238 个交易日上逐日相同。',
    'SMB、HML：Fama-French (1993) 2×3 分组。每年 6 月最后一个交易日分组（2022、2023、2024 年三次），从分组日之后第一个交易日用到次年 6 月最后一个交易日。'
    '入池：分组日有行情行且总市值 > 0；上一年 12 月最后一个交易日有行情行且总市值 > 0；财务表上一年年报（report_date = 上一年 1231）的账面净资产 = '
    '总资产 − 总负债 > 0。规模 = 分组日总市值，≤ 入池中位数记小；账面市值比 = 账面净资产 ÷ 上一年 12 月最后一个交易日的总市值，≤ 30% 分位记低、> 70% 分位记高、'
    '其余记中。组合日收益：组内当天有收益的股票以上一个未停牌日总市值加权。不剔除金融股，不做上市年限筛选（新股只要满足上面三个条件就入池）。'
    '账面净资产用总资产 − 总负债（含少数股东权益）；财务表一个报告期只有一行，不区分披露日（6 月末时上一年年报都已披露）。',
    '被解释变量 1 LN_AFD_NEXT 直接调用 cos_afd 的 afd_next 和面板构造，与 cos_afd 的 panel.parquet 逐格相同（manifest 的 link_checks 和自检）。',
    '被解释变量 2、3：β 用月 t−11 至 t 这 12 个自然月的有效日（≥ 120 个）估计，个股日超额收益对 MKT（或 MKT、SMB、HML）带截距 OLS；'
    '下月超额回报 = 100 × Σ_{月 t+1 有效日}(日超额收益 − β × 因子)，不减截距，月 t+1 至少 10 个有效日。单位 %（月度累计，非复利）。',
    '被解释变量 4：VOL_NEXT = 100 × 月 t+1 有效日日收益的样本标准差（ddof = 1，至少 10 个有效日），回归用 ln。现有面板的 RET_SD_CUR（月 t 的日收益标准差，小数）'
    '的有效日规则与本研究相同（traded 且有日收益），最少天数是 5；把本研究的算法用在月 t 上（VOL_CUR）与 100 × RET_SD_CUR 在 VOL_CUR 有定义的行上逐格相同，'
    '另有 RET_SD_CUR 有定义而 VOL_CUR 缺失的行（月 t 有效日 5–9 个），见自检。',
    '被解释变量 5：IVOL_NEXT = 100 × sqrt(SSR ÷ (n − 4))，SSR 为月 t+1 内有效日上日超额收益对 MKT、SMB、HML 带截距 OLS 的残差平方和，n ≥ 10，回归用 ln。',
    '被解释变量 6：预测表的读法、有效行（IS_VLD == 1）、排序（RPT_DT、CREAT_TM、SEQ）、目标年度（第 k 年预测的目标年度 = RPT_YR_T + k）调用 afd.py；'
    '目标年度 = 月 t+1 所在日历年（t = 2024-12 时为 2025）。每家券商（ORG_CL）新预测 = 月 t+1 内发布的最后一条，旧预测 = (月 t 月末 − 180 天, 月 t 月末] '
    '内发布的最后一条，两者都有才算；新 > 旧为上调、新 < 旧为下调、相等不计（直接比较浮点值）。U + D ≥ 3 时 p = U ÷ (U + D)，RD = 1 − |2p − 1|。',
    '被解释变量 7：D_LN_AFD = LN_AFD_NEXT − LN_AFD，月 t+1 与月 t 的 ln(1 + AFD) 之差（沿用 cos_afd 面板的列，与 cos_afd 稳健性 y_change 行的被解释变量相同），'
    '两期都有定义才有。两期各自按“月所在日历年”取目标年度，所以月末 2024-12 的变化是 2025 年预测的离散度减 2024 年预测的离散度（robust.csv 的 drop_dec 行去掉这个月）。'
    '同期版本 D_LN_AFD_CUR = LN_AFD − LN_AFD_PREV，LN_AFD_PREV 是同一口径用在月 t−1 上（对月 t−2 调用 cos_afd 的 afd_next；t−1 属 2024 年时与月度研究 '
    'afd.parquet 的值逐格相同，见 manifest 的 link_checks）；月末 2024-01 的同期变化是 2024 年预测的离散度减 2023 年预测的离散度。',
    '同期版本（后缀 _CUR，LN_AFD）把定义整体前移一个月：β 用月 t−12 至 t−1，AR、VOL、IVOL 用月 t，背离度的新预测在月 t、旧预测在 (月 t−1 月末 − 180 天, 月 t−1 月末]，'
    '预测离散度用月 t（LN_AFD，沿用面板）。只在 robust.csv 的 y_cur 行使用。',
    '稳健性（robust.csv）每个被解释变量 6 行，都用设定④（公司 + 月份 FE + 基础控制变量）：主设定；至少 3 份研报（解释变量 CD_S）；去掉 2024 年 1–3 月末；'
    '去掉月末 2024-12；不加控制变量；被解释变量换成同期版本。',
    '替代口径（robust_alt.csv，设定④）：预测离散度窗口 180 天；两个超额回报换成不做风险调整的下月超额收益 RAWEX_NEXT（两行是同一个回归）；'
    '波动率、特质波动率用原值；背离度门槛 U + D ≥ 2、≥ 5，旧预测回看 105 天，用净利润预测（PROFIT_T）判断方向。',
    '逐月截面回归无法放公司固定效应，fm.csv 单独给设定③去掉月份固定效应后的逐月截面回归和 Fama-MacBeth 均值，只作参考。',
    'fe_r2.csv、fe_r2_decomp.csv 只涉及余弦分歧度本身，调用 cos_abvol 的 fe_r2 在同一面板上重算，与 cos_afd 的输出逐格相同。',
    '核心解释变量在每个回归样本内标准化（有单例剔除时在剔除之后标准化），控制变量是原始单位、不标准化（reg_controls.csv 里的控制变量系数按原始单位读）；标准误为 src.ols 的 CR1 聚类稳健标准误（按公司），p 值用 t(聚类数 − 1)。',
]


def write_readme(out):
    lines = ['category_divergence_cos_outcomes 输出说明（运行时自动生成；写简报只需看本文件和各输出文件）', '',
             '研究：分析师逻辑图的余弦分歧度与下一个月七个结果变量（预测离散度及其变化、CAPM / FF3 超额回报、波动率、FF3 特质波动率、预测调整背离度）的关系'
             '（公司 × 月面板，月末 t = 2024-01 至 2024-12，被解释变量是月 t+1 的值）。',
             '详细口径见 src/studies/category_divergence_cos_outcomes/__init__.py 开头和 manifest.json 的 params、notes。', '',
             '一、变量',
             '  CD_S_B5（核心解释变量）：月 t 的余弦分歧度，至少 5 份图非空入选研报（同 cos_abvol / cos_afd）。',
             '  被解释变量：1 LN_AFD_NEXT；2 AR_CAPM_NEXT；3 AR_FF3_NEXT；4 LN_VOL_NEXT；5 LN_IVOL_NEXT；6 RD_NEXT；7 D_LN_AFD（定义见第三部分和第四部分 panel.parquet 的列）。',
             '  基础控制变量：LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN（原始单位，不标准化）。所有回归都不加当月市场变量和大类分散度'
             '（面板里沿用的 LN_TURN_CUR、RET_SD_CUR、RET_CUR、ABS_RET_CUR、ENT_POOL 不用）。', '',
             '二、设定（主样本；CD_S_B5 在回归样本内标准化；按公司聚类）',
             '  ① 月份固定效应，无控制变量；② ① + 基础控制变量；③ ② + 申万一级行业固定效应；④ 公司 + 月份固定效应 + 基础控制变量。',
             '  稳健性（robust.csv）和替代口径（robust_alt.csv）全部用 ④ 的口径；逐月截面（fm.csv）用 ③ 去掉月份固定效应。', '',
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
