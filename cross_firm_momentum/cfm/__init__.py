"""cross_firm_momentum 的代码包：读 config.json，给出各步共用的参数和路径。

模块：data（读原始数据）、peers（因素向量、公司向量、同伴，写 peers.csv）、momentum（PR 信号、五分组、月度或周度组合收益、
时间序列 α，写 alpha_table_<频率>.csv、alpha_details_<频率>.csv）、double_sort（行业动量 IND × PR 的 5 × 5 条件双重排序，写
double_sort_table_<频率>.csv、double_sort_details_<频率>.csv）、stats（t 分布 p 值、带 NW 标准误的 OLS）。"""
import json
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_KW = dict(index=False, encoding='utf-8-sig')
FREQS = {'month': 'M', 'week': 'W-FRI'}  # 频率 -> pandas Period 频率


class Config:
    """config.json 的内容加上派生量。数据路径相对 data_root，output_dir 相对 config.json 所在目录；frequency 非空时覆盖 config 的 frequency。"""

    def __init__(self, path=None, frequency=None):
        self.path = Path(path).resolve() if path else PROJECT_DIR / 'config.json'
        c = json.loads(self.path.read_text(encoding='utf-8'))
        root = Path(c['data_root'])
        self.logic_dir = root / c['data']['logic_chain_dir']
        self.daily = root / c['data']['daily']
        self.factor_dir = root / c['data']['factor_dir']
        self.industry = root / c['data']['industry']
        self.manual_industry = dict(c['manual_industry'])  # 行业表里没有的公司：代码 -> 申万一级行业
        self.emb = c['embedding']
        self.cls_cat = dict(c['categories'])  # 类别代码 -> 种子词大类
        self.cls = list(self.cls_cat)
        self.ks = tuple(c['ks'])
        # 频率：month（自然月）或 week（周六至周五，pandas W-FRI）；持有期 = 期末（月末、周五）落在 [hold_start, hold_end] 内的期，
        # 排序期为前一期；没有交易日的期在 momentum 里按交易日历跳过
        self.frequency = frequency or c['frequency']
        if self.frequency not in FREQS:
            raise SystemExit(f'frequency 只能是 {list(FREQS)}，现在是 {self.frequency!r}')
        self.pfreq = FREQS[self.frequency]
        self.hold_start, self.hold_end = pd.Timestamp(c['hold_start']), pd.Timestamp(c['hold_end'])
        self.hold_periods = [p for p in pd.period_range(self.hold_start, self.hold_end, freq=self.pfreq)
                             if self.hold_start <= p.end_time.normalize() <= self.hold_end]
        if not self.hold_periods:
            raise SystemExit(f'[{c["hold_start"]}, {c["hold_end"]}] 内没有完整的持有期（{self.frequency}）')
        self.t_stat = c['t_stat'][self.frequency]
        # 信号窗口：PR 用同伴过去几期的累计收益（月度 1 个月；周度 4 周，约一个月，每周滚动更新）
        self.signal_periods = int(c['signal_periods'][self.frequency])
        if self.signal_periods < 1:
            raise SystemExit(f'signal_periods.{self.frequency} 至少为 1')
        if self.t_stat not in ('nw', 'ols'):
            raise SystemExit(f't_stat.{self.frequency} 只能是 nw 或 ols，现在是 {self.t_stat!r}')
        self.n_groups = int(c['n_groups'])
        self.groups = [f'G{i}' for i in range(1, self.n_groups + 1)]
        self.round_digits = int(c['round_digits'])
        self.nw_lag = int(c['nw_lag'])
        self.daily_start = c['daily_start']
        self.models = {m: (v['pattern'], list(v['factors'])) for m, v in c['factor_models'].items()}
        self.ds_models = list(c['double_sort_models'])  # 双重排序展示表的 α 列 / 行用的模型
        if not set(self.ds_models) <= set(self.models):
            raise SystemExit(f'double_sort_models {self.ds_models} 里有 factor_models 没有的模型')
        out = Path(c['output_dir'])
        self.out = out if out.is_absolute() else self.path.parent / out
        self.peers_csv = self.out / 'peers.csv'
