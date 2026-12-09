"""目录约定和跨步骤共用的数据文件路径：src/ 只放代码、提示词和样本清单；数据、输出、文献和 .env 都在仓库根目录。

各步骤自己的默认运行参数写在该步骤的目录里（src/<步骤>/），不放这里；下游步骤读上游的成品时通过上游目录里的 load.py，
不自己拼路径。

三个概念（详见 README）：
  文本版本             一套文本清洗、筛选规则（src/text/<文本版本>/），产物是给下游的最终段落表和元数据表：v1 在 data/ 下的历史位置
                       （下面的 PARAGRAPHS、REPORTS，只读），新文本版本在 data/text/<文本版本>/。登记在 src/text/__init__.py 的
                       TEXT_VERSIONS；文本的筛选全部在这一步做完，下游只按 src/text/load.py 读。
  抽取版本（version）  一套抽取规则（代码 + 提示词 + 每块字数等规则参数），并声明自己读哪个文本版本（版本包的 TEXT_VERSION）；
                       每个版本一个抽取库 output/graph/<版本>/，同一版本下每篇研报的逻辑结构只存一份。版本登记在
                       src/graph/__init__.py 的 VERSIONS。
  样本（sample）       分析用哪些研报：一张“研报 ID → 取自哪个版本的库”的清单，登记在 src/samples/__init__.py 的 SAMPLES。
输出目录按抽取版本和样本组织，统一由下面的函数给出：
  output/graph/<版本>/                     抽取库（与样本无关）
  output/measure/<版本>/                   逻辑结构变量（与样本无关，库里每篇一行）
  output/accuracy/<样本>/                  预测准确度（只和研报范围有关，与抽取版本无关）
  output/studies/<研究>/<样本>_<版本>[_后缀]/   专题研究的输出和文档
  output/experiments/<名字>/               一次性的实验（如抽取稳定性）
  output/archive/                          已不维护的旧文档
"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / 'data'  # 原始数据与中间数据（不入 git）
OUTPUT_DIR = ROOT_DIR / 'output'  # 各步骤的结果（只有研究文档和 archive/ 入 git，见 .gitignore）

# 跨步骤共用的数据文件
TXT_DIR = Path(r'C:\Users\win11\projects\academic_research\academic_data\cn_analyst_reports\2024')  # 研报纯文本（MM/DD/<GUID>.txt）；
#   2026-12-08 从 data/HS300_reports_2024/ 移到 academic_data 的 cn_analyst_reports/<年>/ 下（目录名含年份，meta.parse_meta 从中取年）
PARAGRAPHS = DATA_DIR / 'hs300_2024_paragraphs.parquet'  # 文本版本 v1 的正文段落表（历史位置，不搬；旁边有同名 .txt 便于人工检查）
REPORTS = DATA_DIR / 'hs300_2024_reports.parquet'  # 文本版本 v1 的研报元数据表（历史位置，不搬；旁边有同名 .csv）；样本清单按这张表建
FORECASTS_DIR = Path(r'C:\Users\win11\projects\academic_research\academic_data\cn_analyst_reports_forecasts')  # 2026-12-08 从 data/ 移来
EST_DIR = FORECASTS_DIR / 'EST_COMP_TN'  # 分析师盈利预测，按发布日期分月：<年>/<年>-<月>.parquet
FORECAST_ERRORS = FORECASTS_DIR / 'forecast_errors.parquet'  # 外部提供的预测误差文件
FINANCIAL = DATA_DIR / 'market_data' / 'financial_data.parquet'  # 财务数据（年报实际值、公告日、总资产、负债）
DAILY = DATA_DIR / 'market_data' / 'daily_stock_data.parquet'  # 个股日行情（收盘价、总市值、停牌）
INDEX_STOCK = DATA_DIR / 'market_data' / 'index_stock.parquet'  # 指数成分股（date、code、index_code、index_name）

DEFAULT_TEXT_VERSION = 'v1'  # 默认的文本版本（text 步骤和读段落表的默认值）
DEFAULT_VERSION = 'v1'  # 默认的抽取版本（graph、unify、measure 和研究的默认值）
DEFAULT_SAMPLE = 'hs300_deep'  # 默认的样本（graph 读成品、accuracy 和研究的默认值）


def out_dir(step, sub=None):
    """步骤的输出目录 output/<步骤>/，给了 sub 时是 output/<步骤>/<sub>/。"""
    d = OUTPUT_DIR / step
    return d / sub if sub else d


def text_dir(version):
    """新文本版本的产物目录 data/text/<文本版本>/（段落表、元数据表；v1 在历史位置，见 src/text/__init__.py 的 TEXT_VERSIONS）。"""
    return DATA_DIR / 'text' / version


def graph_dir(version):
    """抽取版本的库 output/graph/<版本>/（布局见 src/graph/store.py 的 DagOut）。"""
    return out_dir('graph', version)


def measure_dir(version):
    """抽取版本的逻辑结构变量 output/measure/<版本>/。"""
    return out_dir('measure', version)


def accuracy_dir(sample):
    """样本的预测准确度 output/accuracy/<样本>/。"""
    return out_dir('accuracy', sample)


def study_dir(study, sample, version, suffix=''):
    """专题研究的输出目录 output/studies/<研究>/<样本>_<版本><后缀>/（如 hs300_deep_v1、hs300_deep_v1_log1p）。"""
    return out_dir('studies', study) / f'{sample}_{version}{suffix}'


EXPERIMENTS_DIR = OUTPUT_DIR / 'experiments'  # 一次性的实验：graph_stability/ 是同一批研报重复抽取的结果（衡量抽取噪声）
ARCHIVE_DIR = OUTPUT_DIR / 'archive'  # 已不维护的旧文档（原先文档目录下的 archive/ 搬来的，2026-11-23 之前的文档），入 git
