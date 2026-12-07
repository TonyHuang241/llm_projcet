"""category_divergence_volume 的输出说明：每个输出文件是什么、每一列的中文含义，运行时写成输出目录里的 说明.txt（读输出文件的实际列，
没有登记含义的列会标出来），并把 NOTES、FILES 写进 manifest.json。"""
import json

import pandas as pd
import pyarrow.parquet as pq

SNAP = {
    'n_sel': '入选研报数（= 入选券商数，每家券商一份，含图为空的）',
    'n_sel_nonempty': '入选研报中图非空的篇数（= 逻辑分歧度所用的券商数）',
    'AGE_MEAN': '平均研报年龄：入选研报距时点的天数的均值（甲：D − 研报日期；乙：月末 − 研报日期）',
    'AGE_MAX': '入选研报距时点天数的最大值',
    'units_mean': '平均图大小：图非空入选研报的影响因素单位数（连到五大类的不同因素个数之和）的均值',
    'SHARE_REV': '图非空入选研报的单位数相加后收入类的占比', 'SHARE_COST': '同上，成本与毛利类占比', 'SHARE_EXP': '同上，费用类占比',
    'SHARE_EARN': '同上，盈利与业绩类占比', 'SHARE_VAL': '同上，公司估值类占比',
    'ENT_POOL': '大类分散度：SHARE_* 五类占比的熵（以 2 为底）',
    'JS_S': '逻辑分歧度：图非空的入选研报两两之间五大类连接占比分布的 JS 散度（以 2 为底）的均值；至少 3 家才有定义',
    'JS_S_B2': '同 JS_S，至少 2 家即有定义', 'JS_S_B5': '同 JS_S，只在至少 5 家时有定义',
    'SD_MEAN_S': '大类有无分歧度：全部入选研报（图为空的五类都记 0）五个“是否连到该大类”0/1 变量的样本标准差的均值',
    'JS_S_NULL': '置换基准：保持每篇单位数不变、随机重排大类标签后的 JS 均值（500 次的平均）', 'JS_S_NULLSD': '置换分布的标准差',
    'EJS_S': '净逻辑分歧度 = JS_S − JS_S_NULL', 'ZJS_S': 'EJS_S ÷ JS_S_NULLSD',
    'QD_S': '修正平方距离：只用因素个数 m_i ≥ 2 的入选研报，研报对 D_ij = (S_i + S_j)/2 − Σ_c w_ic w_jc（S_i = Σ_c n_ic(n_ic − 1) ÷ [m_i(m_i − 1)]，'
            'w_ic = n_ic ÷ m_i），全部研报对的均值；这样的研报 ≥ 3 份才有定义；可为负，不截断',
    'QD_S_B5': '同 QD_S，只在因素个数 ≥ 2 的研报至少 5 份时有定义',
    'n_qd': '修正平方距离所用的研报数（入选研报中因素个数 ≥ 2 的篇数）',
    'units_mean_qd': '修正平方距离所用研报的平均因素个数（n_qd ≥ 1 时有定义）',
}
COL = {
    # 事件、披露
    'event_id': '事件编号：6 位代码_最早的报告期', 'stock_code': '带交易所后缀的股票代码', 'code': '6 位股票代码',
    'report_date': '报告期（YYYYMMDD）', 'report_dates': '事件包含的报告期（合并事件用 + 连接）',
    'type': '事件类型：2023年报 / 2024一季报 / 2024半年报 / 2024三季报（主样本），2024年报 / 2025一季报（补充样本），年报和一季报合并',
    'sample': 'main = 主样本（2024 年披露的四类），supp = 补充样本（2025 年披露的两类）',
    'D': '公告日（财务表的披露日 date；合并事件取较早的一个）', 'D_all': '合并前各次披露的公告日', 'day0': '第 0 天：D 当天或之后该股第一个未停牌交易日',
    'day0_all': '合并前各次披露的第 0 天', 'date0': '第 0 天的日期（日期固定效应和第二种聚类用）',
    'gap': '第 0 天与 D 当天或之后第一个市场交易日之间相差的交易日数（> 5 的剔除）',
    'status': '披露的处理结果：ok 保留；no_fin 财务表无此行；no_day0 之后无交易日；gap_gt5 第 0 天离公告日超过 5 个交易日',
    'merged': '1 = 由两次披露合并而成', 'n_disclosures': '事件包含的披露次数',
    'NPQ': '该报告期单季归母净利润（元）', 'NPQ_PREV': '上年同期单季归母净利润（元）', 'DNP': '单季归母净利润同比变化 = NPQ − NPQ_PREV（元）',
    'ABS_DNP': '|单季归母净利润同比变化|（合并事件取两个报告期中较大者，元）', 'n_dnp_missing': '事件中缺单季净利润同比变化的报告期数',
    'n_base_valid': '基准期 [−60, −11] 内的有效交易日数（≥ 30 才算被解释变量）', 'base_start': '基准期第一天的日期', 'base_end': '基准期最后一天（第 −11 天）的日期',
    'base_first_rel': '基准期实际起点的相对序号（−60；上市不足时更晚）',
    'AV_MA_01': '【甲主被解释变量】市场调整的异常成交额 = ln(第 0、+1 天该股成交额占全 A 成交额比重的均值 ÷ 第 −60 到 −11 天该比重的均值)',
    'AV_MA_02': '同 AV_MA_01，事件窗 [0, +2]', 'AV_MA_M11': '同 AV_MA_01，事件窗 [−1, +1]',
    'AV_RAW_01': '不做市场调整：ln(第 0、+1 天日均成交额 ÷ 基准期日均成交额)', 'AV_VOL_01': '用成交量（股数）：ln(第 0、+1 天成交量占全 A 成交量比重均值 ÷ 基准期该比重均值)',
    'TURN_BASE': '基准期日均换手率（有效日 成交额 ÷ 总市值 的均值）', 'LN_TURN_BASE': 'ln(TURN_BASE)',
    'VOL_BASE': '基准期日收益（相对上一个未停牌日的后复权收盘价）的标准差', 'MKCAP_M11': '第 −11 天总市值（元）', 'date_m11': '第 −11 天的日期',
    'LN_MKCAP': 'ln 总市值（甲：第 −11 天；乙：月末，取自月度研究）',
    'R01': '第 −1 天收盘到第 +1 天收盘的个股累计收益（后复权价）', 'RM01': '同期全 A 市值加权市场收益（按市场交易日的日收益连乘）',
    'ABS_CAR': '公告期价格变动 = |R01 − RM01|', 'date_m1': '第 −1 天的日期', 'date_p1': '第 +1 天的日期', 'date_p2': '第 +2 天的日期',
    'SURP': '盈余意外大小 = ABS_DNP ÷ MKCAP_M11', 'SURP_W': 'SURP 在主样本、补充样本内分别按 1%/99% 缩尾（回归用这个）',
    'LN_NB': 'ln(n_sel_nonempty) 入选券商数（图非空）的对数', 'LN_UNITS': 'ln(units_mean) 平均图大小的对数',
    'AFD_E': '公告日时点的预测离散度：EPS、目标年度 2024、发布日在 [D−105 天, D)、每家券商最新一条、≥ 2 家、|均值| ≥ 0.10 元，100 × 标准差 ÷ |均值|（只算主样本）',
    'N_AFD_E': 'AFD_E 所用的券商数', 'MEAN_AFD_E': 'AFD_E 的 EPS 预测均值', 'SDF_AFD_E': 'AFD_E 的 EPS 预测标准差', 'CUT_AFD_E': '1 = 券商数够但 |均值| < 0.10 元被剔除',
    'LN_AFD': 'ln(1 + 预测离散度)（甲：AFD_E；乙：月度主口径 AFD_MAIN）', 'sw': '申万一级行业（2021）',
    'ABS_CAR_MED_TYPE': '同类型事件（主样本、JS_S 有定义）ABS_CAR 的中位数', 'SMALL': '价格变动小 = 1{ABS_CAR < 同类型中位数}',
    'D_is_month_end_plus1': 'D 恰好是某月末的次日（衔接核对用）', 'D_is_month_end': 'D 恰好是月末当天（衔接核对用）',
    # 入选研报
    'report_id': '研报编号', 'company': '公司简称', 'date': '研报日期', 'broker': '券商', 'm': '该篇五大类单位数之和（0 = 图为空）',
    'm_REV': '该篇连到收入类的不同因素个数', 'm_COST': '连到成本与毛利类的', 'm_EXP': '连到费用类的', 'm_EARN': '连到盈利与业绩类的', 'm_VAL': '连到公司估值类的',
    'CREAT_TM': '预测表的创建时间（同一券商同日多篇时排序用）', 'SEQ': '预测表的序号（同上）', 'age': '研报距公告日 D 的天数',
    # 乙
    'month': '月末 t（YYYY-MM）', 'month_next': '下一个自然月 t+1', 'n_next': '下月有效交易日数（< 10 剔除）', 'n_cur': '当月有效交易日数',
    'TURN_NEXT': '下月日均换手率（有效日 成交额 ÷ 总市值 的均值）', 'MONEY_NEXT': '下月日均成交额（元）', 'TURN_CUR': '当月日均换手率', 'MONEY_CUR': '当月日均成交额（元）',
    'RET_SD_CUR': '当月日收益标准差', 'RET_CUR': '当月收益（月末收盘 ÷ 上月末收盘 − 1，取当天或之前最后一个未停牌日）', 'ABS_RET_CUR': '|RET_CUR|',
    'ret_cur_from': 'RET_CUR 起点取价日', 'ret_cur_to': 'RET_CUR 终点取价日', 'n_prev12': '此前 12 个月（t−11 至 t）的有效交易日数',
    'MONEY_PREV12': '此前 12 个月日均成交额（元）', 'LN_TURN_NEXT': '【乙主被解释变量】ln(TURN_NEXT)', 'LN_TURN_CUR': 'ln(TURN_CUR)',
    'AB_NEXT': '下月异常成交额 = ln(MONEY_NEXT ÷ MONEY_PREV12)（此前有效日 ≥ 60）', 'D_TURN': 'LN_TURN_NEXT − LN_TURN_CUR',
    'next_ok': '下月有效交易日 ≥ 10（False 的行被解释变量置空）', 'AFD_MAIN': '月度研究主口径的预测离散度（月末时点）', 'N_MAIN': 'AFD_MAIN 所用券商数',
    'mkcap': '月末总市值（元，月度研究）', 'mkcap_date': '月末总市值的取价日',
    # 回归表
    'spec': '设定编号 ①–⑤', 'x': '核心解释变量列名', 'x_name': '核心解释变量中文名', 'y': '被解释变量列名', 'fe': '固定效应', 'controls': '控制变量',
    'coef': '系数（核心解释变量已在回归样本内标准化：指标每高 1 个标准差，被解释变量变化多少；被解释变量是对数，约等于百分比变化 ÷ 100）',
    'se': '按公司聚类的标准误（CR1）', 't': 't 值（按公司聚类）', 'p': 'p 值（t(公司数 − 1)）',
    'se_c2': '按第 0 天日期聚类的标准误（只有甲）', 't_c2': '按第 0 天日期聚类的 t 值', 'p_c2': '按日期聚类的 p 值', 'n_clusters_c2': '日期聚类数',
    'n': '观测数（剔除缺失和固定效应单例后）', 'n_firms': '公司数', 'n_clusters': '公司聚类数', 'n_singletons': '剔除的固定效应单例观测数',
    'r2': '整体 R²（含固定效应虚拟变量）', 'adj_r2': '调整 R²（自由度计入全部虚拟变量）', 'r2_within': '组内 R²：1 − 残差平方和 ÷ 扣除全部固定效应后的 y 平方和',
    'y_mean': '回归样本里被解释变量的均值', 'y_sd': '回归样本里被解释变量的标准差', 'se_hc1': '异方差稳健（HC1）标准误', 't_hc1': 'HC1 的 t 值',
    'note': '备注', 'term': '回归项列名', 'term_name': '回归项中文名', 'case': '稳健性编号', 'case_name': '稳健性说明',
    't_date': '按第 0 天日期聚类的 t 值', 'n_small': '价格变动小的事件数',
    'n_months': '月数', 'n_pos': '系数为正的月数',
    'group': '分组：全部 / 事件类型（甲）/ 月末（乙）', 'n_base': '所在样本（分组）的观测数（含 QD_S 无定义的）', 'share_neg': 'QD_S < 0 的占比（在有定义的里面）',
    'n_neg': 'QD_S < 0 的个数',
    # 描述统计
    'panel': '样本', 'variable': '变量', 'name': '变量含义', 'mean': '均值', 'sd': '标准差', 'min': '最小值', 'p01': '1% 分位', 'p05': '5% 分位', 'p25': '25% 分位',
    'p50': '中位数', 'p75': '75% 分位', 'p95': '95% 分位', 'p99': '99% 分位', 'max': '最大值', 'skew': '偏度',
    'bin_left': '分组左端（含）', 'bin_right': '分组右端（不含，最后一组含）', 'share': '占比',
    'level': '披露 = 合并前的每次披露；事件 = 合并后', 'n_ok': '保留的披露数', 'n_gap_gt5': '第 0 天离公告日超过 5 个交易日被剔除的', 'n_no_fin': '财务表无披露日的',
    'n_no_day0': '公告日后无交易日的', 'n_merged_into_combined': '并入合并事件的披露数', 'D_min': '最早公告日', 'D_max': '最晚公告日', 'n_av': 'AV_MA_01 有定义的事件数',
    'n_js': 'JS_S 有定义的事件数', 'n_av_js': '两者都有定义的', 'n_dates0': '不同的第 0 天日期数',
    't_cl_firm': '按公司聚类的 t（对常数项回归）', 'p_cl_firm': '按公司聚类的 p', 'n_cl_firm': '公司数', 't_cl_date': '按第 0 天日期聚类的 t',
    'p_cl_date': '按日期聚类的 p', 'n_cl_date': '日期数', 'share_pos': '大于 0 的占比',
    'step': '筛选步骤', 'row': '行变量', 'col': '列变量', 'pearson': 'Pearson 相关', 'spearman': 'Spearman 相关',
}
for k, v in SNAP.items():
    COL[k] = v
    COL[f'{k}_WALL'] = f'{v}——研报窗口不设上限（公告日之前的全部样本研报）'
    COL[f'{k}_W180'] = f'{v}——研报窗口 180 天'
for k in ('LN_NB', 'LN_UNITS'):
    COL[f'{k}_WALL'] = COL[k] + '——窗口不设上限'
    COL[f'{k}_W180'] = COL[k] + '——窗口 180 天'

FILES = {
    'events.parquet': '甲的事件表：每个事件一行（主样本和补充样本，列 sample 区分），含被解释变量、三个窗口的逻辑分歧指标、控制变量、预测离散度。'
                      '回归样本 = sample == main 且 JS_S 有定义（补充样本同理）。',
    'disclosures.parquet': '甲的候选披露：样本公司 × 报告期一行（合并前），含公告日、第 0 天、处理结果 status、所属 event_id。',
    'event_selected.parquet': '甲主窗口 [D−105 天, D) 的入选研报：每个 事件 × 券商 一行（复算逻辑分歧度用）。',
    'panel_month.parquet': '乙的面板：月度研究 variant == S、JS_S 有定义的 2962 个公司月，加下月 / 当月成交量、收益变量；QD_S、QD_S_B5、n_qd、'
                           'units_mean_qd 是本研究用上游 stock_selected.parquet（variant == S）的入选研报算的修正平方距离。',
    'reg_event.csv': '甲的主回归：每行一个（指标 × 设定①–⑤），被解释变量 AV_MA_01。QD_S 的行只用 QD_S 有定义的事件（样本更小，见 n）。',
    'reg_event_controls.csv': '甲设定③（主设定）里核心变量和每个控制变量的系数。',
    'interact_event.csv': '甲的交互项：设定③ + 价格变动小 SMALL + 指标 × SMALL；以及两组各自的斜率。',
    'robust_event.csv': '甲的稳健性：设定③下核心变量的系数（每行一个 稳健性 × 指标）。',
    'supp_event.csv': '甲的补充样本（2025 年披露的 2024 年报、2025 一季报）设定①–③。主窗口下只有 3 个事件逻辑分歧度有定义，回归无法估计；'
                      '另列 180 天窗口（case = W180）和不设上限（case = WALL）两种替代窗口，原设计外，只作参考。',
    'reg_month.csv': '乙的主回归：每行一个（指标 × 设定①–⑤），被解释变量 LN_TURN_NEXT。QD_S 的行只用 QD_S 有定义的公司月。',
    'reg_month_controls.csv': '乙设定③（主设定）里核心变量和每个控制变量的系数。',
    'fm_month.csv': '乙的逐月截面回归（设定③去掉月份固定效应）：每 指标 × 月 一行（se、t 为当月按公司聚类，一家公司一个观测，即异方差稳健），'
                    '最后三行是 12 个月系数的均值（Fama-MacBeth）：se = 12 个系数的标准差 ÷ √12，t = 均值 ÷ se，p 用 t(11)。',
    'robust_month.csv': '乙的稳健性：设定③下核心变量的系数。',
    'desc_event_counts.csv': '甲的事件数按类型（披露层面和事件层面）。',
    'desc_event_vars.csv': '甲各变量的描述统计。', 'desc_month_vars.csv': '乙各变量的描述统计。',
    'desc_dv_hist.csv': '被解释变量的分布（每 0.25 一组的频数）。',
    'desc_av_mean.csv': '公告期异常成交额的均值是否显著大于 0（各被解释变量版本、按类型）。',
    'sample_steps.csv': '样本筛选每一步剩多少（甲按主 / 补充样本，乙按面板）。',
    'corr_event.csv': '甲回归变量之间的相关系数。', 'corr_month.csv': '乙回归变量之间的相关系数。',
    'qd_same_sample.csv': '对照表：只在 QD_S 有定义的同一批样本上，四个指标（JS_S、EJS_S、SD_MEAN_S、QD_S）各跑一遍设定③（甲、乙，列 panel 区分；'
                          '指标在这批样本内标准化）。',
    'desc_qd.csv': '修正平方距离 QD_S 的分布：均值、标准差、分位数、为负的比例、有定义的个数；甲按事件类型、乙按月。',
    'corr_qd.csv': 'QD_S 与另外三个指标、平均图大小（units_mean 图非空研报；units_mean_qd 参与 QD 的研报）、券商数（n_sel_nonempty、n_qd）、'
                   '大类分散度的相关系数，只用 QD_S 有定义的观测（Spearman = 先在这批观测内取秩再算 Pearson）。',
    'manifest.json': '口径参数、样本筛选、运行时间、年报披露日核对、与月度研究的衔接核对、自查结果（selfcheck，运行 selfcheck.py 后写入）。',
    '说明.txt': '本文件。',
}

NOTES = [
    '甲的主样本是 2024 年内披露的 2023 年报、2024 一季报、半年报、三季报；补充样本是 2025 年披露的 2024 年报和 2025 一季报，因为样本研报只到 2024-12-31，'
    '补充样本公告前 105 天里缺 2025 年的研报，入选的是更旧的研报，只作参考，不并入主样本。',
    '样本研报从 2024-01-01 起，2024 年 3–4 月披露的事件（2023 年报和 2024 一季报）研报窗口 [D−105 天, D) 被截短（实际只覆盖 2024-01-01 之后），'
    '这是已知的；“不设上限”的 _WALL 变体在 2024 年下半年才与主窗口有区别。',
    '事件的研报窗口 [D−105 天, D) 与月度研究的 (月末−105 天, 月末] 在 D = 月末次日时是同一段日期（入选研报相同），只是平均研报年龄按 D 计，比月度（按月末计）大 1 天；'
    'D = 月末当天时事件窗口比该月末快照少当天、多 D−105 那一天。manifest 的 link_checks 有核对结果。',
    '被解释变量的相对交易日按该股未停牌的交易日计；全 A 成交额 = 当天代码 0、3、6 开头的沪深 A 股成交额之和。成交量（股数）版本的分母同样是全 A 成交量之和；'
    '股数在送转前后不可比，基准期与事件窗之间有送转的事件会受影响（成交额版本不受影响）。',
    '核心解释变量在每个回归样本内标准化（均值 0、标准差 1）；被解释变量是对数，系数 0.05 约等于指标高 1 个标准差时成交额高约 5%。'
    '大类有无分歧度的回归样本也限定在逻辑分歧度有定义的事件 / 公司月上，三个指标用同一批样本。',
    '各设定的样本是各自去掉缺失和固定效应单例之后的样本，① 和 ② 以后的样本可能不同（控制变量缺失），④ 因预测离散度缺失而更小；观测数见 n 列。',
    '乙的设定⑤同时有公司固定效应和滞后被解释变量（当月换手率），T 只有 12，存在动态面板（Nickell）偏误，只作参考。',
    '乙的稳健性“下月换手率对数 − 当月换手率对数”不再控制当月换手率：若仍控制，核心系数与主设定在数学上完全相同。',
    '甲的稳健性最后一项“预测离散度作核心解释变量”是对“把预测离散度换成……”一项的理解：在同一批事件上把 ln(1+AFD) 当作核心解释变量跑设定③，供对照。',
    '甲的预测离散度只算主样本（目标年度 2024）；补充样本的回归只到设定③，不用它。',
    '补充样本在主窗口 [D−105 天, D) 下只有 3 个事件的图非空入选券商 ≥ 3 家（公告多在 3–4 月，窗口大部分落在没有样本研报的 2025 年），设定①–③无法估计；'
    'supp_event.csv 另列 180 天窗口和不设上限两种替代窗口的结果（原设计外），入选研报更旧，只作参考。',
    '标准误：src.ols 的 CR1 聚类稳健标准误，自由度修正计入全部固定效应虚拟变量（比通行做法保守），p 值用 t(聚类数 − 1)。',
    '第四个指标“修正平方距离” QD_S（后加）：JS 散度在研报图很小（因素个数中位数约 3）时有很大的小样本偏差，EJS_S 用随机置换扣除；QD_S 改用有闭式的无偏修正。'
    '对入选研报（选法与其他指标完全相同）只用因素个数 m_i = Σ_c n_ic ≥ 2 的研报（n_ic = 研报 i 连到大类 c 的不同因素个数，即 m_REV 等五列），'
    'w_ic = n_ic ÷ m_i；同份相似度 S_i = Σ_c n_ic(n_ic − 1) ÷ [m_i(m_i − 1)]，跨份相似度 C_ij = Σ_c w_ic w_jc，研报对 D_ij = (S_i + S_j)/2 − C_ij，'
    'QD_S = 全部不重复研报对的均值。多项抽样下 D_ij 是 ½ Σ_c (p_ic − p_jc)² 的无偏估计，可以为负，不截断。m_i ≥ 2 的研报至少 3 份才有定义'
    '（QD_S_B5 至少 5 份），因此 QD_S 有定义的观测是 JS_S 有定义的观测的子集。',
    'QD_S 的回归（reg_*、interact_event、robust_*、fm_month、supp_event 里 x == QD_S 的行）样本是 QD_S 有定义的事件 / 公司月，比另外三个指标小；'
    '控制变量和 SMALL（价格变动小，中位数仍按 JS_S 有定义的事件算）沿用原定义。稳健性“至少 5 家券商”对 QD_S 用 QD_S_B5；窗口变体用 QD_S_WALL、QD_S_W180。'
    '要与另外三个指标在同一批样本上比较，看 qd_same_sample.csv。',
    '乙的 QD_S 由本研究用上游月度研究的 stock_selected.parquet（variant == S，主口径入选研报）计算；先用同一张表按月度研究的 one_snapshot 重算 JS_S、'
    'SD_MEAN_S、n_sel、n_sel_nonempty、units_mean 与上游 company_month_stock 逐格比较（manifest 的 link_checks.month_recheck_from_stock_selected），'
    '全部相同才继续。',
]


def schema_cols(p):
    if p.suffix == '.parquet':
        return pq.read_schema(p).names
    if p.suffix == '.csv':
        return list(pd.read_csv(p, nrows=0, encoding='utf-8-sig').columns)
    return []


def write_readme(out, *_):
    lines = ['category_divergence_volume 输出说明（运行时自动生成；写简报只需看本文件和各输出文件）', '',
             '研究：分析师逻辑图的分歧（逻辑分歧度 JS_S、净逻辑分歧度 EJS_S、大类有无分歧度 SD_MEAN_S、修正平方距离 QD_S）能否解释 甲、定期报告公告期的异常成交额；乙、下个月的换手率。',
             '详细口径见 src/studies/category_divergence_volume/__init__.py 开头和 manifest.json 的 params、notes。', '',
             '一、注意事项']
    lines += [f'  {i}. {n}' for i, n in enumerate(NOTES, 1)]
    lines += ['', '二、设定', '  甲（被解释变量 AV_MA_01；核心解释变量在回归样本内标准化；按公司聚类，另报按第 0 天日期聚类）：',
              '    ① 第 0 天日期固定效应；② ① + 控制变量（ABS_CAR、SURP_W、LN_TURN_BASE、VOL_BASE、LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN）；',
              '    ③ ② + 申万一级行业固定效应（主设定）；④ ③ + LN_AFD + ENT_POOL；⑤ 公司 + 日期固定效应 + ② 的控制变量。',
              '  乙（被解释变量 LN_TURN_NEXT；按公司聚类）：',
              '    ① 月份固定效应 + LN_TURN_CUR；② ① + RET_SD_CUR、RET_CUR、ABS_RET_CUR、LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN；',
              '    ③ ② + 申万一级行业固定效应（主设定）；④ ③ + LN_AFD + ENT_POOL；⑤ 公司 + 月份固定效应 + ② 的控制变量。',
              '  四个核心解释变量 JS_S、EJS_S、SD_MEAN_S、QD_S 各跑一遍；前三个用 JS_S 有定义的样本，QD_S 用它自己有定义的（更小的）样本。',
              '', '三、文件和列']
    missing = []
    for f, desc in FILES.items():
        p = out / f
        lines.append(f'【{f}】{desc}')
        if not p.exists():
            continue
        for c in schema_cols(p):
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


def manifest_update(out, key, value):
    p = out / 'manifest.json'
    m = json.loads(p.read_text(encoding='utf-8'))
    m[key] = value
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')
