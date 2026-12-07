"""专题研究 category_semdiv_afd_price：检验 category_semdiv_monthly 中“盈利与业绩类 DIV 越高、下月预测离散度 AFD 越低”是否由 AFD 的分母 |m| 造成。

解释变量与控制变量全部读 category_semdiv_monthly 的 panel.parquet（五类 c = REV、COST、EXP、EARN、VAL 的 DIV_c_K3、LN_K_c、LN_NF_c、AGE_c、
LN_MKCAP），不加载向量模型。

被解释变量（期限 h = H1、H2，都是月 t+1 的预测离散度；s、m = 各券商对目标年度 EPS 最新预测的样本标准差、均值，N = 券商数）
  AFD       原有的 AFD_h_NEXT_W = 100 × s / |m|（N ≥ 2 且 |m| ≥ 0.10，1%/99% 缩尾），作为基准原样重跑。
  SDP       100 × s / P_t，样本与 AFD 相同，在 326 × 12 中全部有定义的公司月上 1%/99% 缩尾（主检验：只换分母）。
            P_t = 月 t 月末当日或之前最后一个未停牌交易日的不复权收盘价（与 LN_MKCAP 同一天，= 后复权收盘价 ÷ 复权因子）。
  SDP_T1    同 SDP，分母用 P_{t+1}（月 t+1 月末同样口径）。
  SDP_ALL   同 SDP，但不要求 |m| ≥ 0.10（只要求 N ≥ 2），自己的分位缩尾。
  对数分解  同一样本（AFD 有定义且 s > 0），不缩尾：LN_AFD = ln(s/|m|)、LN_S = ln s、LN_ABSM = ln|m|、LN_SDP = ln(s/P_t)、LN_MP = ln(|m|/P_t)。
补充：AFD 基准加控制 ln|m|；AFD 基准只保留 |m| ≥ 0.50；SDP 剔除股本变动超过 5% 的公司月。

回归沿用 category_divergence_volume.compute.reg：DIV 在回归样本内标准化，控制 LN_MKCAP、LN_K_c、LN_NF_c、AGE_c，反复剔除固定效应单例，
公司聚类；设定 2 = 月份 FE，3 = 月份 + 申万一级行业 FE，4 = 公司 + 月份 FE。无法估计的回归留一行，estimable = False。

在仓库根目录运行：
    python run.py study category_semdiv_afd_price
输出在 output/studies/category_semdiv_afd_price/<样本>_<版本>/：panel.parquet、reg.csv、reg_terms.csv、desc_vars.csv、selfcheck.csv、
manifest.json、说明.txt。
"""
STUDY = 'category_semdiv_afd_price'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '预测离散度换分母（股价）与对数分解：五类当月研报语义分歧度 DIV^c 与下月预测离散度'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_semdiv_monthly 的输出）')


def run(args):
    from src import samples
    from src.config import study_dir
    from src.graph import version_spec
    from src.studies.category_semdiv_afd_price import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version, study_dir(STUDY, args.sample, args.version))
