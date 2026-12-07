"""专题研究 category_earnsent_monthly：月 t 当月发布研报的盈利与业绩类逻辑链“原句”的语义分歧度 ED_SENT（公司 × 月），预测月 t+1 的
按预测期限定义的预测离散度（AFD_H1、AFD_H2）、个股收益、风险调整后超额收益、波动率和异常成交额。探索性计算。

与 category_earnsem_monthly_h12 的两处不同
  (1) 研报向量改用逻辑链的原句：研报全部盈利与业绩类边的 sentence、factor_sentence，按 (report_id, 句子序号) 去重、按序号拼接成一段
      （句末不是“。”的句子后补“。”，最后一句除外），整段送进 bge-base-zh-v1.5（[CLS]、单位化、max_length = 512，超长截断）得 a_i。
      SENT（主）= unit(a_i − mu)，mu = 全部有原句研报的 a_i 均值；SENT_RAW = a_i；SENT_AVG = 逐句向量（单位化）在研报内取均值，再同样
      去中心、单位化；FAC = category_earnsem_event 的因素短语向量 EMB（只读缓存）。
  (2) 入选研报：发布日在月 t 自然月内，每家券商最新一份（category_divergence_monthly.compute.select_latest），只留有盈利类边的，篇数 K；
      ED = 1 − 两两余弦相似度均值；主门槛 K ≥ 3，并列 K ≥ 2。样本不限于现有 2962 个公司月。
  备查：LAG（被解释变量取月 t+2）、S105（SENT 用月末往前 105 天的入选口径，K ≥ 3）。

控制变量：LN_MKCAP、LN_NB = ln K、LN_LEN = ln(入选研报拼接原句字数均值)、AGE（发布日距月末平均天数）；稳健性另加 LN_NF。
回归（category_divergence_volume.compute.reg）：② 月份 FE；③ ② + 申万一级行业 FE；④ 公司 + 月份 FE；均含控制变量，公司聚类。

在仓库根目录运行（需 PYTHONUTF8=1；HF_HUB_OFFLINE=1，模型已缓存）：
    python run.py study category_earnsent_monthly
输出在 output/studies/category_earnsent_monthly/<样本>_<版本>/，文件说明见其中的 说明.txt。
"""
STUDY = 'category_earnsent_monthly'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '当月研报盈利类逻辑链原句的语义分歧度与下月预测离散度、收益等：公司 × 月（探索性）'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION,
                    help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_monthly、category_earnsem_event、category_earnsem_monthly_h12 的输出）')


def run(args):
    import os
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_earnsent_monthly import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
