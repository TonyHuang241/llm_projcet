"""logic_chain_and_forecast_error 的代码包：读 config.json，给出各步共用的路径和参数；口径常量（影响结果的规则）也写在这里。

模块（流水线：原始数据 → sample → regress）：
  data      读原始数据（都在 config.json 的 data_root 下，只读）：研报表、逻辑链的边（五类哑变量 D_c 和影响因素个数 N_c）、分析师预测 EST_COMP_TN、
            年报实际值、日行情、预测误差文件 forecast_errors.parquet
  forecasts 每篇研报本身的预测行（ORG_CL、T = RPT_YR_T）、目标财年 TY_Hh、基础样本 base、同行时滞 PEERLAG_Hh
            （从仓库的 src/accuracy/forecasts.py、peers.py 移植，只留本回归要用的部分）
  controls  六个控制变量 SIZE_M、BM、MOM、VOL、ROA_T、LNAGE 的原始值（从仓库的 src/accuracy/controls.py 移植）
  sample    第一步：研究范围、回归样本、被解释变量、缩尾和换单位（每次从原始数据重算，只在内存里交给 regress，不写文件）
  ols       OLS + 固定效应虚拟变量 + 公司聚类 CR1 标准误、反复剔除固定效应单例、缩尾（从仓库的 src/ols.py 移植）
  regress   第二步：各窗口 × 两种逻辑链变量（D_c、N_c）× 六列（单独放入一类、五类同时放入）的回归，写 output/reg_long.csv 和 output/regression_tables.csv（表 1–4）

口径常量（下面的大写常量）与仓库的旧研究 src/studies/category_accuracy（分析一）及其上游 src/accuracy、
src/studies/forecast_accuracy 完全相同；改了就不再是同一个回归，所以不放进 config.json。config.json 只放数据路径、
预测窗口和输出目录。

本包内部只用相对导入，不 import 仓库根目录的 src，也不读仓库的 data/、output/。
"""
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_KW = dict(index=False, encoding='utf-8-sig')

# ==================== 口径常量 ====================

# 五大类（顺序同抽取种子词清单）-> 列名里的英文标记；表里的变量名为 D_<大类>
CATEGORIES = {'收入': 'REV', '成本与毛利': 'COST', '费用': 'EXP', '盈利与业绩': 'EARN', '公司估值': 'VAL'}
DV = [f'D_{t}' for t in CATEGORIES.values()]  # 五个哑变量 D_REV … D_VAL（D_c = 1{N_c ≥ 1}）
NV = [f'N_{t}' for t in CATEGORIES.values()]  # 五个影响因素个数 N_REV … N_VAL（没有这一类逻辑链时为 0）
LC_LABEL = {f'{p}_{t}': f'{p}_{c}' for p in 'DN' for c, t in CATEGORIES.items()}  # 表里的变量名 D_收入 …、N_收入 …
LC_VARS = {'dummy': DV, 'count': NV}  # 逻辑链变量的两种口径：是否存在（哑变量）、影响因素个数

CTRL = ['SIZE_M', 'BM', 'MOM', 'VOL', 'ROA_T', 'LNAGE']  # 六个控制变量（列名）
CTRL_LABEL = {'SIZE_M': 'Size', 'BM': 'BM', 'MOM': 'Mom', 'VOL': 'Vol', 'ROA_T': 'ROA', 'LNAGE': 'LnAge'}  # 表里的变量名
PCT = ['MOM', 'VOL', 'ROA_T']  # 先缩尾、再乘 100（小数 -> %）
ALL_HORIZONS = (1, 2, 3)  # 数据支持的预测窗口；config.json 的 horizons 从中选（本研究用 1、2）

MIN_BROKER = 5  # 研究范围内不足这么多篇的券商并成“其他”（broker_g）
WINSOR = 0.01  # 在回归样本内按 1% / 99% 分位缩尾（各列各自缩尾，只用非缺失值求分位数；N_c 也缩尾，D_c 不缩尾）
FE_COLS = ['code', 'ty', 'broker_g']  # 固定效应：公司、目标财年（该窗口的 TY_Hh）、券商分组
FE_NAME = 'firm+broker'  # 设定名（同旧研究 reg_all.csv 的 fe 列）
CLUSTER = 'code'  # 标准误按公司聚类

# 预测表：只读 <年>/<年>-<月>.parquet 这种规范文件名（目录里还有备份文件、category/ 子目录等，不能一起读）
OWN_YEARS = range(2018, 2025)  # 匹配本篇预测时读这些年份的文件
LONG_YEARS = range(2018, 2026)  # 预测长表（同行比较组）读这些年份的文件
MIN_PEERS = 3  # 同行比较组至少几家（不含本篇），否则 PEERLAG 缺失
PEER_BACK = 90  # 同行比较组的日期窗口 [d − 90, d]（自然日，含两端）

LOOKBACK_DAYS = 500  # 控制变量：日行情从最早的研报日往前读多少个自然日
MIN_VOL_DAYS = 60  # VOL 至少几个日收益

Y_DEF = 'PMED180'  # 被解释变量的定义：(|A − F| − M180) / M180，净利润口径（metric = PROFIT）


def yname(h):
    """窗口 h 的被解释变量列名：yname(2) -> 'PMED180_NP_H2'。"""
    return f'{Y_DEF}_NP_H{h}'


def hv(var, h):
    """窗口 h 的变量名：hv('PEERLAG', 2) -> 'PEERLAG_H2'。"""
    return f'{var}_H{h}'


class Config:
    """config.json 的内容加上派生量。数据路径相对 data_root，output_dir 相对 config.json 所在目录。"""

    def __init__(self, path=None):
        self.path = Path(path).resolve() if path else PROJECT_DIR / 'config.json'
        c = json.loads(self.path.read_text(encoding='utf-8'))
        root = Path(c['data_root'])
        self.data_root = root
        self.logic_dir = root / c['data']['logic_chain_dir']
        self.est_dir = root / c['data']['est_dir']
        self.forecast_errors = root / c['data']['forecast_errors']
        self.daily = root / c['data']['daily']
        self.financial = root / c['data']['financial']
        self.horizons = [int(h) for h in c['horizons']]
        if not self.horizons or not set(self.horizons) <= set(ALL_HORIZONS) or len(set(self.horizons)) != len(self.horizons):
            raise SystemExit(f'horizons 只能取 {list(ALL_HORIZONS)} 中不重复的几个，现在是 {c["horizons"]}')
        out = Path(c['output_dir'])
        self.out = out if out.is_absolute() else self.path.parent / out
        self.reg_file = self.out / 'reg_long.csv'
        self.table_file = self.out / 'regression_tables.csv'  # 表 1–4 自上而下放在同一个 csv 里，表与表之间空一行
        if self.out.resolve().is_relative_to(root.resolve()):
            raise SystemExit(f'output_dir 不能在 data_root（{root}）下面：本子项目不往 academic_data 里写任何东西')
