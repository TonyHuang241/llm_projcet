"""extract_logic_chain 的唯一入口（从任意工作目录都能运行）：

    python extract_logic_chain/run.py [--config 路径] [--step all|text|extract|export] [--dry-run] [--limit N]
                                      [--report-ids ID ...] [--out-dir 目录] [--retry-failed] [--workers N] [--no-adaptive]

text：扫描 academic_data/cn_analyst_reports/<YYYY>/ 下的原始 txt，只清洗新增或改动过的文件（分片写到 output/text/，可断点接续），
再在整个语料上补公司和分析师，写 output/text/reports.parquet。
extract：样本（沪深300 等成分股的个股研报，见 config.json 的 universe）里还不在最终数据集、也没有有效存档的研报调用大模型，
各篇存档写到 output/extract/reports/（调用缓存和存档两层断点接续）。
export：把还不在最终数据集里的有效存档追加进 academic_data/cn_analyst_reports_logic_chain/ 的五张表（全部写好临时文件后再替换）。
all（默认）依次跑 text、extract、export。--dry-run 时各步都只统计、不写文件（extract 不读 .env、不发请求）。
--limit、--report-ids 对各步都起作用：text 只看这些文件 / 只处理前 N 个待处理文件；extract 只抽这些研报 / 前 N 篇；export 只导出
这些研报 / 前 N 篇。--out-dir 换掉最终数据集目录（extract 按它跳过已有的研报，export 读它已有的表、也只写它；测试时指向副本）。"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from elc import Config  # noqa: E402

STEPS = ['text', 'extract', 'export']


def main(argv=None):
    ap = argparse.ArgumentParser(description='研报逻辑链：原始 txt → 清洗切句 → 大模型抽取 → 追加进最终数据集')
    ap.add_argument('--config', default=None, help='配置文件，默认本目录的 config.json')
    ap.add_argument('--step', default='all', choices=['all'] + STEPS)
    ap.add_argument('--dry-run', action='store_true', help='只统计要处理多少，不写文件；extract 不读 .env、不发请求')
    ap.add_argument('--limit', type=int, default=None, help='text：只处理前 N 个待处理文件；extract：只抽前 N 篇；export：只导出前 N 篇')
    ap.add_argument('--report-ids', nargs='+', default=None, metavar='ID', help='只处理这些研报（report_id = txt 文件名）')
    ap.add_argument('--out-dir', type=Path, default=None, help='最终数据集目录（默认 config 的 data_root/logic_chain_dir）')
    ap.add_argument('--retry-failed', action='store_true', help='extract：还没导出的、带未完成调用的研报重新走一遍')
    ap.add_argument('--workers', type=int, default=None, help='extract 的并发上限（覆盖 config.json 的 workers）')
    ap.add_argument('--no-adaptive', action='store_true', help='extract 固定并发为上限，不动态调整')
    a = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):  # 输出重定向到文件时 Windows 默认 cp1252，写不了中文
        if hasattr(s, 'reconfigure'):
            s.reconfigure(encoding='utf-8')
    if a.limit is not None and a.limit < 1:
        ap.error('--limit 至少为 1')
    cfg = Config(a.config)
    t_all = time.perf_counter()
    for s in STEPS if a.step == 'all' else [a.step]:
        t0 = time.perf_counter()
        print(f'[{s}] 开始')
        if s == 'text':
            from elc import text
            text.run(cfg, report_ids=a.report_ids, limit=a.limit, dry_run=a.dry_run)
        elif s == 'extract':
            from elc import extract
            extract.run(cfg, report_ids=a.report_ids, limit=a.limit, dry_run=a.dry_run, retry_failed=a.retry_failed,
                        workers=a.workers, adaptive=False if a.no_adaptive else None, final_dir=a.out_dir)
        else:
            from elc import export
            export.run(cfg, report_ids=a.report_ids, limit=a.limit, dry_run=a.dry_run, out_dir=a.out_dir)
        print(f'[{s}] 完成（{time.perf_counter() - t0:.1f} 秒）')
    print(f'全部完成（{time.perf_counter() - t_all:.1f} 秒）')


if __name__ == '__main__':
    main()
