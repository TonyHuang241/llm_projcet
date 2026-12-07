"""专题研究 category_earnsem_event：同一公司不同券商在财报披露前最新研报中，盈利与业绩类影响因素的语义分歧度，
与披露前预测离散度、财报期累计超额回报、波动率、特质波动率、异常成交额的回归（公司 × 财报披露事件）。

事件、被解释变量、市值、行业全部取自 category_divergence_cos_event 的 panel.parquet，不重算。

每篇研报的向量
  盈利与业绩类因素集合 F_i：研报 i 的边（layer = 0）中 effect 属于盈利与业绩类种子词的不同 cause（同 category_describe 的口径，
  个数等于 reports.parquet 的 m_EARN）。
  因素向量 v_x：BAAI/bge-base-zh-v1.5 对因素短语 x 的 [CLS] 向量，单位化（768 维）。全部不同的因素（不分大类）都算，缓存在输出目录。
  去中心：mu = 全样本（研报, 盈利类因素）各出现一次的 v_x 的均值；c_x = (v_x − mu) 再单位化。
  EMB   研报向量 = F_i 中各因素 c_x 的均值（主指标）。
  RAW   研报向量 = F_i 中各因素 v_x 的均值（不去中心，对照）。
  C30 / C100 / C300   对全部不同的盈利类因素的 c_x 做 k-means（簇数 30 / 100 / 300，random_state = 0），研报向量 = 各簇上的因素个数。
  BIG   研报向量 = 因素短语的字符二元组的 TF-IDF（二元组不跨因素；idf 在有盈利类因素的研报上算）。
  SOFT  不是单个向量：两篇研报的相似度 = 0.5 × (A 中每个因素在 B 中最相似因素的余弦的均值 + 反过来的均值)，用 c_x。
  EMB_ALLCAT   对照：因素集合换成研报的全部因素（不分大类），mu 相应换成全部（研报, 因素）的均值。

事件层面的分歧度
  入选研报：发布日 ≤ c = d − 9 的样本研报中每家券商最新一份（同 CD 的事件研究，口径 ALL）；另有只用上次披露以来的研报（PREV）。
  在入选研报中只留有盈利类因素的（K_E 篇），分歧度 ED = 1 − 两两余弦相似度的均值；K_E ≥ 3 和 K_E ≥ 5 两个门槛并列。
  控制变量：LN_MKCAP（上游）、LN_NB_E = ln K_E、LN_UNITS_E = ln(这些研报盈利类因素个数的均值)、AGE_E = 这些研报距 c 的平均天数。

效度检验（validity.csv）
  同一事件内的研报对的相似度，对比：同一研报与另一家公司同类型事件入选研报的相似度（随机抽一篇）、与同行业另一家公司的相似度。

回归
  设定 ①–④ 同事件研究；解释变量在回归样本内标准化，公司聚类。各指标 × 两种入选口径 × 两个门槛 × 六个被解释变量；
  主指标 EMB 另做：加控制 CD_B5、去掉年报类事件、AFD 加控制 AFD_PRE_W。

在仓库根目录运行：
    python run.py study category_earnsem_event
输出在 output/studies/category_earnsem_event/<样本>_<版本>/：panel.parquet、reg.csv、reg_terms.csv、validity.csv、desc_vars.csv、
desc_corr.csv、sample_steps.csv、examples.txt（分歧度最高、最低的事件及各券商的因素清单）、selfcheck.csv、manifest.json，
以及因素向量缓存 factor_texts.parquet、factor_vectors.npy（约 38 MB，可删，删后重跑会重新计算）。
"""
STUDY = 'category_earnsem_event'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '盈利与业绩类影响因素的语义分歧度与财报披露事件：公司 × 财报披露事件'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_cos_event 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_earnsem_event import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
