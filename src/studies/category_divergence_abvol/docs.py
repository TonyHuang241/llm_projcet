"""category_divergence_abvol 的输出说明：每个输出文件是什么、每一列的中文含义，运行时写成输出目录里的 说明.txt（读输出文件的实际列，
没有登记含义的列会标出来），并把 NOTES、FILES 写进 manifest.json。"""
import json

import pandas as pd
import pyarrow.parquet as pq

WIN = {'NEXT': '下月 t+1', 'NEXT2': '下下月 t+2', 'CUR': '当月 t', 'P12': '此前 12 个月（t−11 至 t）', 'P12L': '此前 12 个月（t−12 至 t−1）',
       'P6': '此前 6 个月（t−5 至 t）', 'P6L': '此前 6 个月（t−6 至 t−1）'}

COL = {
    # 面板：标识和指标（沿用上游）
    'stock_code': '带交易所后缀的股票代码', 'code': '6 位股票代码', 'company': '公司简称', 'month': '月末 t（YYYY-MM）',
    'month_next': '下一个自然月 t+1（YYYY-MM）', 'sw': '申万一级行业（2021），行业固定效应用',
    'JS_S': '【核心解释变量】逻辑分歧度：月末往前 105 天内每家券商最新一份研报中，图非空的研报两两之间五大类连接占比分布的 JS 散度（以 2 为底）的均值；'
            '至少 3 家才有定义（沿用月度研究 / category_divergence_volume）',
    'JS_S_B5': '同 JS_S，只在图非空的入选研报至少 5 家时有定义（稳健性 B5 的样本筛选用）',
    'QD_S': '【核心解释变量】修正平方距离：同一批入选研报中只用因素个数 m_i ≥ 2 的，研报对 D_ij = (S_i + S_j)/2 − Σ_c w_ic w_jc'
            '（S_i = Σ_c n_ic(n_ic − 1) ÷ [m_i(m_i − 1)]，w_ic = n_ic ÷ m_i），全部研报对的均值；这样的研报 ≥ 3 份才有定义；JS 小样本偏差的闭式无偏修正，'
            '可为负，不截断（沿用 category_divergence_volume）',
    'QD_S_B5': '同 QD_S，只在因素个数 ≥ 2 的研报至少 5 份时有定义（稳健性 B5 的样本筛选用）',
    'n_qd': '修正平方距离所用的研报数（入选研报中因素个数 ≥ 2 的篇数）', 'units_mean_qd': '修正平方距离所用研报的平均因素个数',
    'ENT_POOL': '大类分散度：图非空入选研报的五大类单位数相加后五类占比的熵（以 2 为底），设定④的控制变量',
    'n_sel': '入选研报数（= 入选券商数，每家券商一份，含图为空的）', 'n_sel_nonempty': '入选研报中图非空的篇数',
    'units_mean': '平均图大小：图非空入选研报的影响因素单位数的均值', 'AGE_MEAN': '平均研报年龄：入选研报距月末的天数的均值（控制变量）',
    'AFD_MAIN': '月度研究主口径的 EPS 预测离散度（月末时点，100 × 标准差 ÷ |均值|）', 'LN_AFD': 'ln(1 + AFD_MAIN)，设定④的控制变量',
    'mkcap': '月末总市值（元，月度研究）', 'mkcap_date': '月末总市值的取价日', 'LN_MKCAP': 'ln 月末总市值（控制变量）',
    'LN_NB': 'ln(n_sel_nonempty) 入选券商数（图非空）的对数（控制变量）', 'LN_UNITS': 'ln(units_mean) 平均图大小的对数（控制变量）',
    'TURN_CUR': '当月日均换手率（有效日 成交额 ÷ 总市值 的均值）', 'LN_TURN_CUR': 'ln(TURN_CUR)（控制变量）',
    'RET_SD_CUR': '当月日收益标准差（控制变量）', 'RET_CUR': '当月收益（月末收盘 ÷ 上月末收盘 − 1，后复权价，控制变量）',
    'ABS_RET_CUR': '|RET_CUR|（控制变量）', 'TURN_NEXT': '下月日均换手率', 'LN_TURN_NEXT': 'ln(TURN_NEXT)：原研究乙的主被解释变量，本研究只在稳健性 y_turn 中使用',
    # 面板：本研究重算的成交额
    'AB_NEXT': '【被解释变量】下月异常成交额 = ln(MONEY_NEXT ÷ MONEY_P12)；n_NEXT ≥ 10 且 n_P12 ≥ 60 才有定义（与上游同名列逐格核对，见 manifest 的 link_checks）',
    'AB_CUR': '【新增控制变量】当月异常成交额 = ln(MONEY_CUR ÷ MONEY_P12L)；n_P12L ≥ 60 才有定义（当月有效日不设下限）。即 AB_NEXT 整体前移一个月',
    'AB6_NEXT': '稳健性：下月异常成交额，分母改为此前 6 个月 = ln(MONEY_NEXT ÷ MONEY_P6)；n_NEXT ≥ 10 且 n_P6 ≥ 30',
    'AB6_CUR': '稳健性：当月异常成交额，分母改为此前 6 个月 = ln(MONEY_CUR ÷ MONEY_P6L)；n_P6L ≥ 30',
    'AB_NEXT2': '稳健性：下下月异常成交额 = ln(MONEY_NEXT2 ÷ MONEY_P12)（分母仍为截至 t 的此前 12 个月）；n_NEXT2 ≥ 10 且 n_P12 ≥ 60',
    'in_qd_sample': 'True = QD_S 有定义（修正平方距离的回归样本）',
    # 回归表
    'spec': '设定编号：1–5 同原研究乙（① 月份 FE + 当月换手率；② ① + 其余控制变量；③ ② + 行业 FE；④ ③ + 预测离散度 + 大类分散度；'
            '⑤ 公司 + 月份 FE + ② 的控制变量），6 = ③ + 当月异常成交额',
    'x': '核心解释变量列名（QD_S 或 JS_S；每个回归只放一个）', 'x_name': '核心解释变量中文名', 'y': '被解释变量列名', 'y_name': '被解释变量中文名',
    'fe': '固定效应', 'controls': '控制变量（中文名）',
    'coef': '核心解释变量的系数（已在回归样本内标准化：指标高 1 个标准差，被解释变量变化多少；被解释变量是对数，0.03 约等于成交额高约 3%）',
    'se': '按公司聚类的标准误（CR1；逐月截面里一家公司一个观测，等同异方差稳健）', 't': 't 值（按公司聚类）', 'p': 'p 值（t(公司数 − 1)）',
    'n': '观测数（剔除缺失和固定效应单例后）', 'n_firms': '公司数', 'n_clusters': '聚类数（公司数）', 'n_singletons': '剔除的固定效应单例观测数',
    'r2': '整体 R²（含固定效应虚拟变量）', 'adj_r2': '调整 R²（自由度计入全部虚拟变量）',
    'r2_within': '组内 R²：1 − 残差平方和 ÷ 扣除全部固定效应后的 y 平方和', 'y_mean': '回归样本里被解释变量的均值', 'y_sd': '回归样本里被解释变量的标准差',
    'se_hc1': '异方差稳健（HC1）标准误', 't_hc1': 'HC1 的 t 值', 'note': '备注',
    'term': '回归项列名', 'term_name': '回归项中文名', 'sample': '样本', 'case': '编号', 'case_name': '说明',
    'month_fm': '', 'n_months': '月数', 'n_pos': '系数为正的月数', 'n_sig_pos_5pct': '系数为正且当月 p < 0.05 的月数', 'coef_median': '12 个月系数的中位数',
    # 描述统计
    'variable': '变量', 'name': '变量含义', 'group': '分组：全部 / 月末 t（YYYY-MM）/ 逐月平均（相关表：12 个月逐月相关的简单平均）',
    'n_base': '所在分组的公司月数（含该变量缺失的）', 'mean': '均值', 'sd': '标准差', 'min': '最小值', 'p01': '1% 分位', 'p05': '5% 分位', 'p25': '25% 分位',
    'p50': '中位数', 'p75': '75% 分位', 'p95': '95% 分位', 'p99': '99% 分位', 'max': '最大值', 'skew': '偏度', 'share_neg': '小于 0 的占比（在有定义的里面）',
    'var1': '变量一', 'var1_name': '变量一含义', 'var2': '变量二', 'var2_name': '变量二含义', 'pearson': 'Pearson 相关（两者都有定义的观测）',
    'spearman': 'Spearman 秩相关：在同一批观测内先取秩（并列取平均秩）再算 Pearson', 'step': '筛选步骤',
    # 自查
    'item': '检查项（一 成交额手算；二 设定③与原研究；三 回归手算；四 指标与原研究面板）', 'mine': '手算值', 'output': '输出文件里的值（或应有的值）',
    'ok': 'True = 一致（相对容差 1e-9，numpy 最小二乘的系数 1e-8）',
}
for tag, w in WIN.items():
    COL[f'n_{tag}'] = f'{w}的有效交易日数（有效日 = 未停牌、收盘价 > 0、总市值 > 0、成交额和成交量 > 0）'
    COL[f'MONEY_{tag}'] = f'{w}有效日的日均成交额（元；没有有效日时缺失）'
del COL['month_fm']

FILES = {
    'panel.parquet': '公司 × 月面板（全部变量）：上游 category_divergence_volume 的 panel_month.parquet 中逻辑分歧度 JS_S 有定义的 2962 个公司月'
                     '（2024-01 至 2024-12 月末），指标和控制变量沿用上游，成交额变量本研究从日行情重算。逻辑分歧度回归用全部行，修正平方距离回归用 QD_S 有定义的行。',
    'reg.csv': '主回归：每行一个 指标 × 设定（①–⑥），被解释变量 AB_NEXT。QD_S 的行只用 QD_S 有定义的公司月（n 更小）。',
    'reg_controls.csv': '设定③和⑥里核心变量和每个控制变量的系数（常数项和固定效应不列）。',
    'same_sample.csv': '同一批样本对照：只在 QD_S 有定义的公司月上，两个指标各跑设定③和⑥（指标在这批样本内标准化）。',
    'fm.csv': '逐月截面回归（设定③ / ⑥ 去掉月份固定效应，保留行业固定效应和控制变量）：每 指标 × 设定 × 月 一行（se、t 为当月按公司聚类），'
              '每个 指标 × 设定 的最后一行是 12 个月系数的均值（Fama-MacBeth）：se = 12 个系数的标准差 ÷ √12，t = 均值 ÷ se，p 用 t(11)。',
    'contemporaneous.csv': '同期关系：被解释变量换成当月异常成交额 AB_CUR，看分歧与当月成交的同期关联。case = full：设定③的固定效应和控制变量'
                           '（当月换手率、当月收益类变量与被解释变量同期，机械相关很强）；case = simple：月份 + 行业固定效应 + ln 市值、ln 券商数、ln 图大小、研报年龄。',
    'robust.csv': '稳健性：每行一个 稳健性 × 指标 × 设定（③ 或 ⑥），报核心系数；case 和 case_name 说明做了什么。',
    'desc_vars.csv': '描述统计：被解释变量、当月异常成交额、两个指标（及稳健性用的变体、换手率）在全部公司月和每个月末的分布。样本 = 面板全部 2962 行，'
                     'QD_S 只在有定义的行上统计（n 列）。',
    'desc_corr.csv': '相关：被解释变量与当月异常成交额、两个指标与当月异常成交额和当月换手率等，全部公司月、逐月、逐月平均的 Pearson 和 Spearman。',
    'sample_steps.csv': '样本筛选每一步的公司月数。',
    'manifest.json': '口径参数、样本、运行时间、衔接核对（link_checks：成交额变量与上游逐格比较、设定③复现上游 robust_month.csv 的 y_AB_NEXT、'
                     '稳健性 y_turn 的③复现上游 reg_month.csv 的③）、自查结果（selfcheck，运行 selfcheck.py 后写入）。',
    'selfcheck.csv': '独立手算核对（python -m src.studies.category_divergence_abvol.selfcheck 生成，主流程重跑后要重新运行）：每行一个检查项。',
    '说明.txt': '本文件。',
}

NOTES = [
    '本研究是 category_divergence_volume 乙部分的收窄版：只保留修正平方距离 QD_S 和逻辑分歧度 JS_S 两个指标，每个回归只放一个；只做公司 × 月面板；'
    '被解释变量统一为下月异常成交额 AB_NEXT（原研究乙的一项稳健性）。指标、控制变量直接读原研究输出的 panel_month.parquet，不重算。',
    '设定①–⑤与原研究乙完全相同，只是被解释变量换了，因此设定③复现原研究 robust_month.csv 里 case = y_AB_NEXT 的一行（manifest 的 link_checks）。',
    '设定⑥ = ③ + 当月异常成交额 AB_CUR（AB_NEXT 整体前移一个月，即滞后被解释变量）。下月异常成交额与当月的高度相关（相关见 desc_corr.csv），'
    '不控制当月水平时，系数可能只是反映“分歧高的公司当月成交已经放大”。⑥ 的样本要求 AB_CUR 有定义，比 ③ 略小；robust.csv 的 spec3_on_spec6_sample '
    '给出 ③ 在 ⑥ 样本上的系数，用来区分变化来自控制变量还是样本。',
    '注意 AB_NEXT 与 AB_CUR 的分母（此前 12 个月）大部分重叠、只错开一个月；AB_CUR 的分子（当月 t）也包含在 AB_NEXT 的分母里。',
    '核心解释变量在每个回归样本内标准化（均值 0、标准差 1）；被解释变量是对数，系数 0.03 约等于指标高 1 个标准差时下月成交额（相对过去 12 个月水平）高约 3%。',
    '逻辑分歧度的回归样本是它有定义的公司月（2962 个），修正平方距离的回归样本是它有定义的公司月（2785 个，前者的子集），两者的系数不是在同一批样本上；'
    '同一批样本的比较看 same_sample.csv。各设定的实际观测数是去掉缺失和固定效应单例后的（n 列）。',
    '设定⑤同时有公司固定效应和滞后被解释变量（当月换手率），T 只有 12，存在动态面板（Nickell）偏误，只作参考。',
    '2024 年 9 月底起全市场成交剧烈放大，下月为 2024 年 10 月的公司月 AB_NEXT 普遍很大；月份固定效应吸收全市场共同部分，'
    '稳健性 drop_next_sep_nov 去掉下月为 9–11 月的公司月。',
    '同期关系 contemporaneous.csv 的完整版把当月换手率、当月收益类变量放在右边，它们与被解释变量（当月异常成交额）同期且机械相关，核心系数的含义是'
    '“控制了当月换手率水平后的剩余同期关联”；简化版只控制与成交无关的变量。',
    '稳健性 den6 把被解释变量和 ⑥ 的控制变量同时换成分母为此前 6 个月的版本（分母有效日 ≥ 30，按 60 × 6/12）；y_t2 的被解释变量是 t+2 月相对截至 t 的'
    '此前 12 个月，⑥ 仍控制 AB_CUR；y_turn 的被解释变量是原研究的 ln 下月换手率，③ 与原研究 reg_month.csv 的③相同（衔接核对），⑥ 加 AB_CUR。',
    '标准误：src.ols 的 CR1 聚类稳健标准误（按公司），自由度修正计入全部固定效应虚拟变量（比通行做法保守），p 值用 t(聚类数 − 1)。',
    '成交额变量从日行情 data/market_data/daily_stock_data.parquet 重算（有效日定义同原研究）；当月异常成交额对当月有效日数不设下限（当月有效日 < 10 的个数见 sample_steps）。',
]


def schema_cols(p):
    if p.suffix == '.parquet':
        return pq.read_schema(p).names
    if p.suffix == '.csv':
        return list(pd.read_csv(p, nrows=0, encoding='utf-8-sig').columns)
    return []


def write_readme(out):
    lines = ['category_divergence_abvol 输出说明（运行时自动生成；写简报只需看本文件和各输出文件）', '',
             '研究：分析师逻辑图的分歧（修正平方距离 QD_S、逻辑分歧度 JS_S，两个指标各自单独回归）能否预测下个月的异常成交额 AB_NEXT（公司 × 月面板，'
             '月末 2024-01 至 2024-12）。',
             '详细口径见 src/studies/category_divergence_abvol/__init__.py 开头和 manifest.json 的 params、notes。', '',
             '一、变量', '  AB_NEXT = ln(下月 t+1 有效日日均成交额 ÷ 此前 12 个月 t−11 至 t 有效日日均成交额)，下月有效日 ≥ 10、此前有效日 ≥ 60。',
             '  AB_CUR = ln(当月 t 有效日日均成交额 ÷ 此前 12 个月 t−12 至 t−1 有效日日均成交额)，分母有效日 ≥ 60。', '',
             '二、设定（被解释变量 AB_NEXT；核心解释变量在回归样本内标准化；按公司聚类）',
             '  ① 月份固定效应 + LN_TURN_CUR；② ① + RET_SD_CUR、RET_CUR、ABS_RET_CUR、LN_MKCAP、LN_NB、LN_UNITS、AGE_MEAN；',
             '  ③ ② + 申万一级行业固定效应；④ ③ + LN_AFD + ENT_POOL；⑤ 公司 + 月份固定效应 + ② 的控制变量；⑥ ③ + AB_CUR（当月异常成交额）。', '',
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
