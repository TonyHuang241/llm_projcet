"""analize_logic_chain 的代码包：读 config.json，给出各步共用的路径；口径常量（五大类、种子词、配色、自检用的 D 占比）也写在这里。

模块（流水线：原始数据 → data → describe、explorer）：
  data      读逻辑链数据集的五张表（只读），核对表间关系，算每篇研报五类的影响因素个数 N_ic 和 D_ic，并做 D 占比自检
  describe  (A) 描述性统计：图 1（每类逻辑链在全部研报中的占比）、图 2（每类影响因素个数 N_ic 的分布）和对应的 csv
  explorer  (B) 逐篇逻辑链浏览页：把 explorer.html 复制成 output/explorer/index.html，写 data/index.js 和每篇一个的 data/reports/…/<id>.js
  explorer.html  浏览页模板（不含数据、不引用外部资源）

本包只用相对导入，不 import 仓库根目录的 src，也不读仓库的 data/、output/。全程不调用大模型。
"""
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_KW = dict(index=False, encoding='utf-8-sig')

# ==================== 口径常量 ====================

# 五大类及其种子词（顺序同数据集 README 附录一）。图、表、浏览页都按这个顺序。
CATEGORIES = {
    '收入': ['收入', '营收', '销售额', '营业额'],
    '成本与毛利': ['成本', '毛利', '毛利润'],
    '费用': ['费用', '费率'],
    '盈利与业绩': ['利润', '净利', '净利润', '业绩', '盈利', '亏损', '扭亏', '减亏'],
    '公司估值': ['估值', '市盈率', '市净率', 'PE', 'PB', '目标价', '市值', '股价'],
}
CAT_NAMES = list(CATEGORIES)
CAT_KEYS = ['REV', 'COST', 'EXP', 'EARN', 'VAL']  # csv 列名里的英文标记：N_REV … N_VAL

# 五大类的配色（dataviz 参考调色板的前五个分类色，按固定顺序分配；浏览页的 CSS 用同一组值）
COLORS_LIGHT = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']
COLORS_DARK = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b']
NEUTRAL = '#9c9c9c'  # 参照柱“任一类”、图 2 中 N = 0 的柱：中性灰
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'  # 正文、次要文字、网格线、坐标轴

# 自检：全部 17748 篇中 D_ic = 1 的占比（%，1 位小数），取自 logic_chain_and_forecast_error/README.md 的“五类逻辑链变量”一条
# 注意：收入的精确值是 5510 / 17748 = 31.0458%，直接四舍五入到 1 位是 31.0%；README 的 31.1% 是先取 2 位（31.05）再取 1 位的结果。
# 所以自检对每类接受两种舍入：直接四舍五入到 1 位，或先四舍五入到 2 位再到 1 位（都按“四舍五入”而不是银行家舍入）。
EXPECTED_D_SHARE = {'收入': 31.1, '成本与毛利': 28.5, '费用': 16.6, '盈利与业绩': 53.0, '公司估值': 6.4}
# 自检的严格部分：D_ic = 1 的篇数。取自 2026-12-09 直接运行 logic_chain_and_forecast_error 的 lcfe.data.load_categories
# （那边另用 nodes 表核对大类，代码路径与本包独立）得到的 D_REV … D_VAL 之和。
EXPECTED_D_COUNT = {'收入': 5510, '成本与毛利': 5057, '费用': 2944, '盈利与业绩': 9406, '公司估值': 1143}
EXPECTED_N_REPORTS = 17748
EXPECTED_N_WITH_EDGES = 13034

TAIL_Q = 0.99  # 图 2：尾部按该类 N_ic 的 99 分位数截断，≥ k 的合并成一根柱（k = 99 分位数向上取整）


class Config:
    """config.json 的内容加上派生路径。logic_chain_dir 相对 data_root，output_dir 相对 config.json 所在目录。"""

    def __init__(self, path=None):
        self.path = Path(path).resolve() if path else PROJECT_DIR / 'config.json'
        c = json.loads(self.path.read_text(encoding='utf-8'))
        self.data_root = Path(c['data_root'])
        self.logic_dir = self.data_root / c['logic_chain_dir']
        out = Path(c['output_dir'])
        self.out = out if out.is_absolute() else self.path.parent / out
        if self.out.resolve().is_relative_to(self.data_root.resolve()):
            raise SystemExit(f'output_dir 不能在 data_root（{self.data_root}）下面：本子项目不往 academic_data 里写任何东西')
        self.figures = self.out / 'figures'
        self.tables = self.out / 'tables'
        self.explorer = self.out / 'explorer'
