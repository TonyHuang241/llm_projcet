"""专题研究 category_peer_momentum_export：把成本与毛利类（COST）的 cross-firm 动量信号导出成个股 × 日期的因子表，一直算到日行情的最新日期。

同伴          直接读 category_peer_momentum 的 peers.csv（2024 年全年研报构建、之后不变），cls = COST，K = 5 和 K = 10 各一套。
因子值        月 t 的 PEERMOM_COST_K{K} = K 家同伴月 t 收益的等权均值（小数），有收益的同伴至少 ceil(K/2) 家，否则缺失；与
              category_peer_momentum 的 signals() 完全相同。月收益用 category_divergence_monthly_returns.stock_month_returns
              （上月最后一个交易日之前最后一个未停牌收盘价到本月最后一个交易日之前最后一个未停牌收盘价，后复权）。
日期          月 t 日历上最后一个交易日，即信号可用的日期。最后一个月若日行情还没到月末，就用最新交易日，因子值为月初至今的收益。
月份范围      2024-12（2024 年报告之后的第一个月）到日行情最新日期所在的月。
核对          2024-12 至 2025-11 的值与 category_peer_momentum 的 signal.parquet（cls = COST）逐行完全相同。

在仓库根目录运行：
    python run.py study category_peer_momentum_export
输出 output/factors/peer_momentum_cost.parquet，列 stock_code（如 000001.SZ）、date、PEERMOM_COST_K5、PEERMOM_COST_K10。
"""
STUDY = 'category_peer_momentum_export'
DEFAULT_SAMPLE = 'hs300_full'
DEFAULT_VERSION = 'v3'


def add_args(ap):
    ap.description = '导出成本与毛利类 cross-firm 动量因子（K = 5、10，2024 年同伴，到日行情最新日期）'
    ap.add_argument('--sample', default=DEFAULT_SAMPLE, help=f'样本，默认 {DEFAULT_SAMPLE}')
    ap.add_argument('--version', default=DEFAULT_VERSION, help=f'抽取版本，默认 {DEFAULT_VERSION}（要有 category_peer_momentum 的输出）')


def run(args):
    from src import samples
    from src.graph import version_spec
    from src.studies.category_peer_momentum_export import pipeline
    samples.spec(args.sample)
    version_spec(args.version)
    pipeline.run(args.sample, args.version)
