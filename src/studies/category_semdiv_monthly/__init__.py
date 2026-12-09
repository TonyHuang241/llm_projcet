"""专题研究 category_semdiv_monthly：把 category_earnsem_monthly_h12 的“当月研报口径语义分歧度”原样扩展到五个大类（收入 REV、成本与毛利 COST、
费用 EXP、盈利与业绩 EARN、公司估值 VAL），每一类单独构造分歧度 DIV^c、单独做与 h12 相同的检验（公司 × 月）。

解释变量（类别 c = REV、COST、EXP、EARN、VAL；326 家公司 × 12 个月）
  因素集合      研报 i 的类别 c 因素集合 F_i^c = layer = 0 的边中 effect 属于类别 c 种子词的不同 cause（category_earnsem_event.load_factors）。
  研报向量      因素向量读事件版缓存（category_earnsem_event 的 factor_texts.parquet、factor_vectors.npy，只读）；mu_c = 全样本每一次
                “研报 × 类别 c 因素”出现各计一次时因素向量的均值（每一类用自己的 mu_c）；z = a − mu_c，不单位化；研报向量 = F_i^c 中各 z 的均值，
                不单位化（与 category_peer_momentum 同一口径）；两篇研报的相似度为研报向量的余弦。
  入选研报      公司 f、月 t 发布日在月 t 当月内的样本研报，每家券商最新一份（h12 的 select_month），其中 F_i^c 非空的为入选研报，篇数 K^c。
  SIM、DIV      SIM^c = 入选研报向量两两余弦相似度的均值（K^c ≥ 2）；DIV^c = −SIM^c；DIV_c_K2、DIV_c_K3（主）、DIV_c_K5。
  控制变量      LN_MKCAP（各类相同）、LN_K_c = ln K^c、LN_NF_c = ln(入选研报类别 c 因素个数的均值)、AGE_c = 入选研报发布日距月 t 月末的平均天数。
  CD            与 h12 相同（同一批当月研报中图非空的 ≥ 3 篇、五类因素个数向量），各类共用。

被解释变量、缩尾、目标年度、当月值、替代版本、LN_MKCAP、sw、CD 全部读 category_earnsem_monthly_h12 的 panel.parquet，不重新定义。

回归与 h12 相同，每一类各做一套：主 DIV_c_K3 × 8 × ②③④；门槛 K2、K5；恒等核对 EXRET；稳健性（③④：add_cur、drop_dec、drop_q1、add_cd、
b3、ln_afd、flow）；逐月截面（③ 去掉月份 FE，只用当月回归观测数 ≥ 30 的月份）。不做对照指标 SOFT、C100。无法估计的回归在 reg.csv 留一行，estimable = False。

在仓库根目录运行：
    python run.py study category_semdiv_monthly
输出在 output/studies/category_semdiv_monthly/<样本>_<版本>/：panel.parquet（3912 行）、reg.csv、reg_terms.csv、fm.csv、sample_steps.csv、
desc_vars.csv、desc_corr.csv、selfcheck.csv、manifest.json、说明.txt。
"""
STUDY = 'category_semdiv_monthly'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '五个大类各自的当月研报语义分歧度 DIV^c 与下月预测离散度、收益等：公司 × 月'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION,
                    help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_divergence_monthly、category_earnsem_event、category_earnsem_monthly_h12 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_semdiv_monthly import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
