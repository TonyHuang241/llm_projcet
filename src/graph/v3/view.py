"""抽取版本 v3 的查看页面：只读库的成品（<库>/data/ 的 edges、nodes、calls、reports.parquet）和文本版本的句子表，
生成一个自包含的 HTML（不引用任何外部资源，双击离线能打开），不调用大模型。

页面内容：
  顶部     标题、看的是哪些研报、抽取参数（模型、思考强度取自 reports 表的 model、reasoning_effort 列，旧数据没有时不显示；
           往回找几层等取自 __init__.py）、生成时间、总数（研报、提问、边、证据句）
  总览     每篇一行（点一下跳到那一篇），和“各财务词拿到多少条边”的条形图
  每篇     主体是分层逻辑链图（原因在左、财务词在右，线越粗证据句越多；研报展开时才画）；点线或词，图正下方显示对应的
           证据句（逻辑词、原因、结果词分别标出）；按结果分组的“全部证据句”文字列表默认收起（更深层的“原因的原因”缩进
           挂在对应原因下面）；最下面是可折叠的“问过但没有提取到的句子”（目标词、逻辑词、句子原文；接口没有返回、
           等于没问的提问单独标出并排在最前）
  搜索框实时筛选（命中的研报自动展开文字列表、图上命中的词和线加框）；超过 30 篇时各篇默认收起

财务词大类：抽取和数据都按具体的词，只在页面上合并。默认“按大类”（同一大类的词并成一个节点，一个原因指向同一类里几个词的边
并成一条线，证据句仍标具体的词；同一大类内部财务词之间的边不画、另列），顶部可切到“按具体的词”。大类和顺序取自
rules.read_seed_categories()，取不到时用本文件的 FALLBACK_CATEGORIES；节点表没有 category 列时按这份清单给财务词定大类。

calls.parquet 的 failed、reports.parquet 的 n_failed_calls、n_pending_calls、nodes.parquet 的 category 都是可选列，
旧数据没有时当作 False / 0 / 按清单。

原因出自前后句：提问时可以把目标句的前后句一起交给模型（__init__.py 的 CONTEXT，取不到当 0），原因可以从前后句里抄。
edges.parquet 的 factor_sent_id（原因所在句的句号）、factor_sentence（那一句的原文）记这件事，也是可选列：没有时当作原因都在
目标句里（sentence 仍是目标句）。原因不在目标句里的证据，页面上把两句按原文顺序排在同一个证据块里，原因标在它所在的那一句，
结果词和逻辑词标在目标句，并加“原因在上一句 / 下一句”的标签；没有这样的证据时页面和以前一样。

在仓库根目录运行：
    python -m src.graph.v3.view --report-ids <ID1,ID2>
    python -m src.graph.v3.view --sample hs300_long5000 --limit 10 --seed 0     和 graph --sample … --limit 10 --seed 0 抽到同一批
    加 --out <路径.html> 指定输出，默认 output/graph/v3/查看_<时间>.html
    加 --data-dir <目录> 读别处的成品（默认库的 data/），比如一份备份
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

from src.config import graph_dir

VERSION = 'v3'
COLLAPSE_OVER = 30  # 研报超过这么多篇时，各篇默认收起

EFFORT_NAMES = {'minimal': '最低', 'low': '低', 'medium': '中', 'high': '高', 'xhigh': '很高', 'max': '最高'}
UNCATEGORIZED = '未分类'
# 财务词大类：以 rules.read_seed_categories()（读 seed_terms.txt）为准；取不到时用这份兜底（顺序即显示顺序）
FALLBACK_CATEGORIES = {
    '收入': ['收入', '营收', '销售额', '营业额'],
    '成本与毛利': ['成本', '毛利', '毛利润'],
    '费用': ['费用', '费率'],
    '盈利与业绩': ['利润', '净利', '净利润', '业绩', '盈利', '亏损', '扭亏', '减亏'],
    '公司估值': ['估值', '市盈率', '市净率', 'PE', 'PB', '目标价', '市值', '股价'],
}


def seed_categories():
    """{大类名: [词, …]}，按清单顺序。只在展示时用：抽取仍按具体的词。"""
    try:
        from .rules import read_seed_categories
        cats = read_seed_categories()
        if cats:
            return {str(k): [str(w) for w in v] for k, v in cats.items()}
    except (SystemExit, Exception):  # noqa: BLE001  清单文件正在改或格式不对时，页面照样生成
        pass
    return {k: list(v) for k, v in FALLBACK_CATEGORIES.items()}


def sample_targets(sample, limit, seed):
    """和 python run.py graph --version v3 --sample <样本> --limit N --seed S 选同一批研报（src/graph/__init__.py 的 run 和
    extract.main 的筛法：样本里取自 v3 的、在文本版本 v4 下能用的，再按 md5(种子:report_id) 排序取前 N 篇）。"""
    from src import samples
    from src.graph.store import in_library
    from src.text.load import select_reports

    from . import TEXT_VERSION
    t, _ = samples.assignment(sample, VERSION)
    targets = list(t.report_id[t.version == VERSION])
    info = select_reports(TEXT_VERSION, in_library)[0]
    by_upper = {rid.upper(): rid for rid in info}
    only = {by_upper[x.upper()] for x in targets if x.upper() in by_upper}
    if limit is not None:
        only = set(sorted(only, key=lambda rid: hashlib.md5(f'{seed}:{rid}'.encode('utf-8')).hexdigest())[:limit])
    return only


def _int(v):
    return None if v is None or pd.isna(v) else int(v)


def _date(s):
    s = str(s or '')
    return f'{s[:4]}-{s[4:6]}-{s[6:8]}' if len(s) == 8 and s.isdigit() else s


def load_sentence_text(ids):
    """{(report_id, sent_id): (章节, 句子原文)}；句子表读不到时返回空字典和一句说明。"""
    from src.text.load import load_sentences

    from . import TEXT_VERSION
    try:
        s = load_sentences(TEXT_VERSION, sorted(ids))
    except (SystemExit, Exception) as e:  # noqa: BLE001  句子表不在时页面照样生成，只是没提取到的句子没有原文
        return {}, f'读不到文本版本 {TEXT_VERSION} 的句子表（{e}），“问过但没有提取到的句子”只能显示句子编号'
    return {(r, int(i)): (sec or '', t or '') for r, i, sec, t in zip(s.report_id, s.sent_id, s.section, s.text)}, None


def build_data(ids, data_dir, cats=None):
    reports = pd.read_parquet(data_dir / 'reports.parquet')
    edges = pd.read_parquet(data_dir / 'edges.parquet')
    nodes = pd.read_parquet(data_dir / 'nodes.parquet')
    calls = pd.read_parquet(data_dir / 'calls.parquet')
    reports = reports[reports.report_id.isin(ids)].sort_values(['company', 'date', 'report_id'])
    missing = sorted(set(ids) - set(reports.report_id))
    keep = set(reports.report_id)
    edges = edges[edges.report_id.isin(keep)]
    nodes = nodes[nodes.report_id.isin(keep)]
    calls = calls[calls.report_id.isin(keep)]
    text, text_note = load_sentence_text(keep)
    e_by = dict(tuple(edges.groupby('report_id', sort=False)))
    n_by = dict(tuple(nodes.groupby('report_id', sort=False)))
    c_by = dict(tuple(calls.groupby('report_id', sort=False)))
    empty_e, empty_n, empty_c = edges.iloc[:0], nodes.iloc[:0], calls.iloc[:0]
    w2c = {}
    for c, ws in (cats or {}).items():
        for w in ws:
            w2c.setdefault(w, c)
    has_cat = 'category' in nodes.columns
    has_fs = 'factor_sent_id' in edges.columns
    has_ft = 'factor_sentence' in edges.columns

    def factor_sid(x):
        """原因所在句的句号：没有这一列或是空值时就是目标句。"""
        v = getattr(x, 'factor_sent_id', None) if has_fs else None
        return int(x.sent_id) if v is None or pd.isna(v) else int(v)

    def node_cat(x):
        """财务词节点的大类：节点表有 category 列就用它，否则按清单给；不是财务词的是空字符串。"""
        if not bool(x.is_seed):
            return ''
        c = getattr(x, 'category', None) if has_cat else None
        if isinstance(c, str) and c.strip():
            return c.strip()
        return w2c.get(x.node, UNCATEGORIZED)
    out = []
    for r in reports.to_dict('records'):
        rid = r['report_id']
        e = e_by.get(rid, empty_e).sort_values(['layer', 'sent_id'], kind='stable')
        n = n_by.get(rid, empty_n)
        c = c_by.get(rid, empty_c).sort_values(['layer', 'target', 'sent_id'], kind='stable')
        sents = {}  # sent_id -> [章节, 原文]
        for x in e.itertuples():
            sid = int(x.sent_id)
            sents[sid] = [text.get((rid, sid), ('', ''))[0], x.sentence]
        for x in e.itertuples():  # 原因所在的前后句（目标句已经有的不覆盖）
            fsid = factor_sid(x)
            if fsid != int(x.sent_id) and fsid not in sents:
                ft = getattr(x, 'factor_sentence', None) if has_ft else None
                ft = ft if isinstance(ft, str) and ft else text.get((rid, fsid), ('', ''))[1]
                sents[fsid] = [text.get((rid, fsid), ('', ''))[0], ft]
        # 未完成的提问（接口没有返回）：旧数据没有这一列，当作全是 False
        failed = (c['failed'].fillna(False).astype(bool) if 'failed' in c.columns
                  else pd.Series(False, index=c.index, dtype=bool))
        none = c[c.n_accepted == 0].assign(is_failed=failed)
        none = none.sort_values('is_failed', ascending=False, kind='stable')  # 没问成的排最前
        for sid in none.sent_id:
            sid = int(sid)
            if sid not in sents:
                sents[sid] = list(text.get((rid, sid), ('', '')))
        stats = {k: _int(r.get(k)) for k in ('n_sentences', 'n_calls', 'n_empty_replies', 'n_edges', 'n_nodes', 'max_layer',
                                             'prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'n_pending_calls')}
        stats['capped'] = bool(r.get('capped')) if r.get('capped') is not None and not pd.isna(r.get('capped')) else False
        nf = _int(r.get('n_failed_calls'))
        stats['n_failed_calls'] = nf if nf is not None else int(failed.sum())
        # “回复为空”：模型答了但没给因素；没问成的不算
        stats['n_empty'] = (int(((~failed) & (c.n_raw_factors == 0)).sum()) if len(c)
                            else max(0, (stats['n_empty_replies'] or 0) - stats['n_failed_calls']))
        out.append({
            'id': rid, 'company': r.get('company') or '', 'code': r.get('stock_code') or '', 'date': _date(r.get('date')),
            'broker': r.get('broker') or '', 'title': r.get('title') or '', 'type': r.get('report_type') or '',
            'st': stats,
            'S': {str(k): v for k, v in sorted(sents.items())},
            # 节点：名称 -> [层, 是否财务词, 状态（原样）, 往回问了几句, 财务词的大类（其余为空）]
            'N': {x.node: [int(x.layer), bool(x.is_seed), x.status or '', int(x.n_calls), node_cat(x)] for x in n.itertuples()},
            # 边证据：[原因, 结果, 结果所在层, 目标句编号, 本句逻辑词, 模型原样给的写法(, 原因所在句的编号：只在不是目标句时才有)]
            'E': [[x.cause, x.effect, int(x.layer), int(x.sent_id), x.logic_words or '', x.raw_factor or '']
                  + ([factor_sid(x)] if factor_sid(x) != int(x.sent_id) else []) for x in e.itertuples()],
            # 问过但没有通过的提问：[目标词, 句子编号, 目标词所在层, 本句逻辑词, 模型给了几个因素, 是否没问成（1/0）]
            'U': [[x.target, int(x.sent_id), int(x.layer), x.logic_words or '', int(x.n_raw_factors), int(bool(x.is_failed))]
                  for x in none.itertuples()],
        })
    return out, missing, text_note, has_fs


def context_n():
    """提问时带目标句的前后各几句：__init__.py 的 CONTEXT，取不到或不是非负整数时当 0。"""
    from src.graph import v3 as pkg
    try:
        return max(0, int(getattr(pkg, 'CONTEXT', 0) or 0))
    except (TypeError, ValueError):
        return 0


def used_values(data_dir, ids, col):
    """这批研报 reports 表里某一列出现过的非空值（按出现次数从多到少）；没有这一列时返回 None。
    一篇里混用了几个模型时，这一列是用顿号连接的几个值，这里拆开分别计数。"""
    r = pd.read_parquet(data_dir / 'reports.parquet')
    if col not in r.columns:
        return None
    v = r.loc[r.report_id.isin(ids), col].dropna().astype(str).str.split('、').explode().str.strip()
    return list(v[v != ''].value_counts().index)


def params_text(models=None, efforts=None):
    """models、efforts：这批研报实际用的模型名、思考强度（取自 reports 表）；为 None（旧数据没有这两列）时退回包里的常量，
    包里也没有就不显示。"""
    from src.graph import v3 as pkg
    model = '、'.join(models) if models is not None else getattr(pkg, 'MODEL', '')
    effort = ('、'.join(EFFORT_NAMES.get(e, e) for e in efforts) if efforts is not None
              else EFFORT_NAMES.get(str(getattr(pkg, 'REASONING_EFFORT', '') or ''), str(getattr(pkg, 'REASONING_EFFORT', '') or '')))
    depth = getattr(pkg, 'DEPTH', None)
    if depth is None:
        depth_s = '不限（一直往回找）'
    elif depth == 1:
        depth_s = '1 层（只找财务词的直接原因）'
    else:
        depth_s = f'{depth} 层'
    ctx = context_n()
    items = []  # 模型名、思考强度取自运行环境、记在 reports 表里；取不到就不显示，页面不读 .env
    if model:
        items.append(['模型', str(model)])
    if effort:
        items.append(['思考强度', effort])
    items += [['往回找', depth_s], ['提问时', f'带目标句的前后各 {ctx} 句' if ctx > 0 else '只给目标句']]
    if getattr(pkg, 'TEMPERATURE', None) is not None:
        items.append(['温度', str(pkg.TEMPERATURE)])
    if getattr(pkg, 'CAP', None) is not None:
        items.append(['每篇最多提问', f'{pkg.CAP} 次'])
    return items


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>反向查找逻辑链查看</title>
<style>
/* 版式：单栏阅读区，顶部说明 → 粘顶搜索条 → 总览（表 + 条形图）→ 每篇一张卡片：逻辑链图为主体，图下方是点中的线或词的证据，文字列表收起在后面 */
:root{
  --bg:#f4f6f8; --surface:#ffffff; --sunk:#eef1f5; --ink:#18212c; --ink2:#3f4b5a; --muted:#677384;
  --line:#dde2e9; --line2:#c4ccd6; --accent:#285d92; --accent-soft:#e2ecf7;
  --cause-bg:#d8e9fa; --cause-ink:#0d4a80; --cause-line:#9cc2e8;
  --eff-ink:#8f4a00; --eff-line:#e3973a; --eff-bg:#fdf0de; --edge:#a3afbe;
  --lw-ink:#653a96; --lw-line:#c9b4e4; --lw-bg:#f5f0fb;
  --hit:#d9a400; --warn:#b3261e; --warn-bg:#fdecea;
  --sans:"PingFang SC","Hiragino Sans GB","Microsoft YaHei UI","Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC",system-ui,sans-serif;
  --mono:"Cascadia Mono","SF Mono",Consolas,Menlo,monospace;
  color-scheme:light;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --bg:#11151b; --surface:#191e26; --sunk:#141920; --ink:#e3e8ee; --ink2:#bac3ce; --muted:#8c97a5;
  --line:#29303a; --line2:#3a4451; --accent:#88b8e8; --accent-soft:#1d2f44;
  --cause-bg:#1c3957; --cause-ink:#c2e0ff; --cause-line:#33689c;
  --eff-ink:#f3b462; --eff-line:#c47f27; --eff-bg:#3a2a14; --edge:#56637a;
  --lw-ink:#d2baf3; --lw-line:#5e4a86; --lw-bg:#251e34;
  --hit:#f2cf2a; --warn:#ff8f85; --warn-bg:#3a1f1d; color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#11151b; --surface:#191e26; --sunk:#141920; --ink:#e3e8ee; --ink2:#bac3ce; --muted:#8c97a5;
  --line:#29303a; --line2:#3a4451; --accent:#88b8e8; --accent-soft:#1d2f44;
  --cause-bg:#1c3957; --cause-ink:#c2e0ff; --cause-line:#33689c;
  --eff-ink:#f3b462; --eff-line:#c47f27; --eff-bg:#3a2a14; --edge:#56637a;
  --lw-ink:#d2baf3; --lw-line:#5e4a86; --lw-bg:#251e34;
  --hit:#f2cf2a; --warn:#ff8f85; --warn-bg:#3a1f1d; color-scheme:dark}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.6 var(--sans);font-variant-numeric:tabular-nums}
.wrap{max-width:1080px;margin:0 auto;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
a{color:var(--accent);text-decoration:none} a:hover{text-decoration:underline}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:3px}
h1,h2,h3{margin:0;text-wrap:balance}
.small{font-size:12px;color:var(--muted)}
.mono{font-family:var(--mono);font-size:11.5px;letter-spacing:0}

/* 顶部 */
.top{padding-block:28px 18px}
.eyebrow{font-size:12px;letter-spacing:.08em;color:var(--muted)}
.top h1{font-size:26px;font-weight:700;letter-spacing:.02em;margin-top:4px}
.scope{margin-top:6px;color:var(--ink2);overflow-wrap:anywhere}
.notice{overflow-wrap:anywhere}
.params{display:flex;flex-wrap:wrap;gap:6px 18px;margin-top:12px;font-size:13px}
.params div{display:flex;gap:6px} .params dt{color:var(--muted)} .params dd{margin:0;font-weight:600}
.params dl{margin:0;display:contents}
.totals{display:flex;flex-wrap:wrap;gap:8px 28px;margin-top:16px;padding-top:14px;border-top:1px solid var(--line)}
.totals div{display:flex;flex-direction:column}
.totals b{font-size:22px;font-weight:700;line-height:1.2}
.totals span{font-size:12px;color:var(--muted)}
.notice{margin-top:12px;padding:8px 12px;border-radius:6px;background:var(--warn-bg);color:var(--warn);font-size:13px}

/* 图例 */
.legend{margin-top:16px;padding:12px 14px;background:var(--surface);border:1px solid var(--line);border-radius:8px;font-size:13px;color:var(--ink2)}
.legend summary{cursor:pointer;font-weight:600;color:var(--ink)}
.legend ul{margin:8px 0 0;padding-left:18px;display:grid;gap:4px}
.legend .ex{margin-top:8px;padding:8px 10px;background:var(--sunk);border-radius:6px;line-height:1.9}

/* 粘顶搜索条 */
body::before{content:"";position:fixed;inset:0 0 auto;height:env(safe-area-inset-top,0px);z-index:10;background:var(--bg)}
.bar{position:sticky;top:env(safe-area-inset-top,0px);z-index:5;background:color-mix(in srgb,var(--bg) 92%,transparent);backdrop-filter:blur(6px);border-bottom:1px solid var(--line)}
.bar .wrap{display:flex;flex-wrap:wrap;align-items:center;gap:8px 12px;padding-block:10px}
.bar input{flex:1 1 260px;min-width:0;padding:7px 12px;font:inherit;color:var(--ink);background:var(--surface);border:1px solid var(--line2);border-radius:6px}
.bar input:focus{outline:2px solid var(--accent);outline-offset:-1px}
.bar .cnt{font-size:12px;color:var(--muted);white-space:nowrap}
.btn{font:inherit;font-size:12.5px;padding:5px 10px;border:1px solid var(--line2);background:var(--surface);color:var(--ink2);border-radius:6px;cursor:pointer}
.btn:hover{border-color:var(--accent);color:var(--accent)}
.seg{display:inline-flex;border:1px solid var(--line2);border-radius:6px;overflow:hidden;flex:none}
.seg button{font:inherit;font-size:12.5px;padding:5px 10px;border:0;background:var(--surface);color:var(--ink2);cursor:pointer}
.seg button+button{border-left:1px solid var(--line2)}
.seg button[aria-pressed="true"]{background:var(--accent);color:var(--surface);font-weight:600}
.seg button:hover:not([aria-pressed="true"]){color:var(--accent)}

/* 总览 */
.overview{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:16px;margin-top:20px}
@media (max-width:820px){.overview{grid-template-columns:minmax(0,1fr)}}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:14px 16px;min-width:0}
.panel h2{font-size:14px;font-weight:700;margin-bottom:8px}
.panel h2 .small{font-weight:400;margin-left:6px}
.tscroll{overflow-x:auto}
table.ov{border-collapse:collapse;width:100%;font-size:13px}
.ov th{font-weight:400;font-size:12px;color:var(--muted);text-align:left;padding:4px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
.ov td{padding:6px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
.ov tr:last-child td{border-bottom:0}
.ov .n{text-align:right}
.ov tbody tr{cursor:pointer}
.ov tbody tr:hover td{background:var(--sunk)}
.ov .zero{color:var(--warn)}
.ov .fm{margin-left:5px;font-size:11px;font-weight:600;color:var(--warn)}
.ov .eb{display:flex;align-items:center;gap:8px;justify-content:flex-end}
.ov .eb i{display:block;height:6px;border-radius:3px;background:var(--accent);opacity:.75}
.bars{display:grid;grid-template-columns:auto minmax(60px,1fr) auto;gap:6px 10px;align-items:center;font-size:13px}
.bars .lab{color:var(--eff-ink);font-weight:600;white-space:nowrap}
.bars .track{height:10px;background:var(--sunk);border-radius:2px;position:relative}
.bars .track i{position:absolute;inset:0 auto 0 0;background:var(--accent);border-radius:0 4px 4px 0}
.bars .val{font-size:12px;color:var(--muted);white-space:nowrap}
.bars .val b{color:var(--ink);font-weight:600}
.bars-note{margin-top:10px;font-size:12px;color:var(--muted)}
.bars .brk{grid-column:1/-1;margin:-3px 0 4px;font-size:11.5px;color:var(--muted);line-height:1.5}

/* 每篇 */
main{padding-block:8px 60px}
.rep{margin-top:18px;background:var(--surface);border:1px solid var(--line);border-radius:10px;scroll-margin-top:72px}
.cause{scroll-margin-top:72px}
@media (max-width:560px){.rep,.grp>h3,.cause{scroll-margin-top:104px}}
.rep>details>summary{list-style:none;cursor:pointer;padding:14px 18px;display:grid;grid-template-columns:auto minmax(0,1fr);gap:2px 10px;border-radius:10px}
.rep>details>summary::-webkit-details-marker{display:none}
.rep>details>summary:hover{background:var(--sunk)}
.rep>details[open]>summary{border-bottom:1px solid var(--line);border-radius:10px 10px 0 0}
.chev{grid-row:1/span 3;width:14px;height:14px;margin-top:6px;color:var(--muted);transition:transform .15s}
details[open]>summary .chev{transform:rotate(90deg)}
.rh1{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 10px}
.rh1 .co{font-size:18px;font-weight:700}
.rh1 .meta{color:var(--ink2);font-size:13px}
.rh2{display:flex;flex-wrap:wrap;gap:2px 14px;font-size:12.5px;color:var(--muted)}
.rh2 b{color:var(--ink);font-weight:600}
.rh3{font-size:11px;color:var(--muted)}
.tag{display:inline-block;font-size:11.5px;line-height:1.5;padding:0 6px;border-radius:4px;border:1px solid var(--line2);color:var(--ink2);white-space:nowrap}
.tag.warn{border-color:transparent;background:var(--warn-bg);color:var(--warn)}
.tag.hitc{border-color:var(--hit);color:var(--ink)}
.tag.fail{border-color:var(--warn);background:var(--warn);color:var(--surface);font-weight:600}
.rb{padding:6px 18px 18px}
.rtitle{color:var(--ink2);margin-top:8px}
.empty-note{margin-top:12px;padding:12px 14px;border:1px dashed var(--line2);border-radius:8px;color:var(--ink2)}
.empty-note b{color:var(--warn)}
.notes{margin-top:8px;font-size:12.5px;color:var(--muted);display:grid;gap:2px}

/* 折叠栏 */
.sub-d{margin-top:14px;border-top:1px solid var(--line);padding-top:10px}
.sub-d>summary{cursor:pointer;font-size:13px;color:var(--ink2);font-weight:600;list-style:none;display:flex;align-items:baseline;gap:6px}
.sub-d>summary::-webkit-details-marker{display:none}
.sub-d>summary .chev{width:12px;height:12px;margin:0;flex:none;align-self:center}
.sub-d>summary .small{font-weight:400}
.sub-d>summary .nw{white-space:nowrap;flex:none}

/* 逻辑链图 */
.gcap{display:flex;flex-wrap:wrap;align-items:center;gap:4px 12px;margin-top:14px;font-size:12px;color:var(--muted)}
.gcap b{color:var(--ink);font-weight:600}
.sw{display:inline-block;padding:0 7px;border-radius:4px;font-size:11.5px;line-height:1.6}
.sw.c{background:var(--cause-bg);color:var(--cause-ink);border:1px solid var(--cause-line)}
.sw.e{background:var(--eff-bg);color:var(--eff-ink);border:1.5px solid var(--eff-line);font-weight:600}
.gwrap{overflow-x:auto;margin-top:6px;padding:4px 0}
.gwrap svg{display:block;margin:0 auto}
svg.lg .bgc{fill:transparent}
svg.lg .gcol{fill:var(--muted);font-size:11px;font-family:var(--sans)}
svg.lg .ge{cursor:pointer}
svg.lg .ge .hit{fill:none;stroke:transparent;stroke-width:12}
svg.lg .ge .ln{fill:none;stroke:var(--edge);stroke-linecap:round}
svg.lg .ge .ah{fill:var(--edge)}
svg.lg .ge.side .ln{stroke-dasharray:5 4}
svg.lg .gn{cursor:pointer}
svg.lg .gn rect{fill:var(--cause-bg);stroke:var(--cause-line);stroke-width:1}
svg.lg .gn text{fill:var(--cause-ink);font-size:12px;font-family:var(--sans)}
svg.lg .gn.seed rect{fill:var(--eff-bg);stroke:var(--eff-line);stroke-width:1.5}
svg.lg .gn.seed text{fill:var(--eff-ink);font-weight:600}
svg.lg .gn:focus{outline:none} svg.lg .gn:focus-visible rect{stroke:var(--accent);stroke-width:2.5}
svg.lg .ge.qhit .ln{stroke:var(--hit)} svg.lg .ge.qhit .ah{fill:var(--hit)}
svg.lg .gn.qhit rect{stroke:var(--hit);stroke-width:2.5}
svg.lg.hov .ge,svg.lg.dim .ge{opacity:.16} svg.lg.hov .gn,svg.lg.dim .gn{opacity:.32}
svg.lg.hov .ge.hv,svg.lg.hov .gn.hv,svg.lg.dim .ge.on,svg.lg.dim .gn.on{opacity:1}
svg.lg .ge.hv .ln,svg.lg .ge.on .ln{stroke:var(--accent)} svg.lg .ge.hv .ah,svg.lg .ge.on .ah{fill:var(--accent)}
svg.lg .gn.hv rect,svg.lg .gn.on rect{stroke:var(--accent);stroke-width:2}
@media (prefers-reduced-motion:no-preference){svg.lg .ge,svg.lg .gn{transition:opacity .12s}}

svg.lg .gn .gs{font-size:11px;font-weight:400;fill:var(--eff-ink);opacity:.85}
.inner-note{margin-top:6px;font-size:12.5px;color:var(--muted)}
.inner-note a{margin-left:4px}

/* 图下方的证据区 */
.gsel{margin-top:8px;padding:12px 14px;border:1px solid var(--line2);border-radius:8px;background:var(--surface)}
.gsel.idle{border-style:dashed;background:transparent;padding:10px 14px}
.sel-hint{font-size:13px;color:var(--muted);text-align:center}
.sel-head{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px}
.sel-head .sel-x{margin-left:auto}
.effn{color:var(--eff-ink);font-weight:700;box-shadow:inset 0 -2px 0 var(--eff-line)}
.gsel h4{margin:14px 0 0;font-size:13px;font-weight:600;color:var(--ink2)}
.gsel>.evs{margin-top:8px}
.sel-pair{padding-top:10px}

/* 按结果分组 */
.grp{margin-top:22px}
.grp>h3{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 10px;font-size:15px;padding-bottom:6px;border-bottom:1px solid var(--line);scroll-margin-top:72px}
.grp>h3 .eff{color:var(--eff-ink);font-size:17px;border-bottom:2px solid var(--eff-line);line-height:1.3}
.grp>h3 .small{font-weight:400}
.cause{padding-top:12px}
.ch{display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px}
.cname{font-weight:700;color:var(--cause-ink);background:var(--cause-bg);padding:1px 7px;border-radius:4px}
.arrow{color:var(--muted);font-size:12px}
.arrow .to{color:var(--eff-ink)}
.ch .small{white-space:nowrap}
.ch a.small{color:var(--accent)}
.evs{margin-top:6px;display:grid;gap:6px}
.ev{display:grid;grid-template-columns:76px minmax(0,1fr);gap:10px;padding:8px 10px;background:var(--sunk);border-radius:6px}
.ev .where{font-size:11.5px;color:var(--muted);line-height:1.45;padding-top:2px;overflow-wrap:anywhere}
.ev .where b{display:block;font-weight:600;color:var(--ink2);font-size:12px}
.ev .where .ew{display:block;color:var(--eff-ink);font-weight:600;font-size:12px}
.catp{display:inline-block;font-size:11px;line-height:1.5;padding:0 5px;margin-right:3px;border-radius:3px;background:var(--eff-bg);color:var(--eff-ink);border:1px solid var(--eff-line);font-weight:400;vertical-align:1px}
.ev p{margin:0;line-height:1.85;overflow-wrap:anywhere}
.ev .warnline{display:block;margin-top:2px;font-size:11.5px;color:var(--warn)}
/* 原因出自前后句：几句按原文顺序排在同一个证据块里 */
.tag.ctx{border-color:var(--cause-line);color:var(--cause-ink);background:var(--surface);white-space:normal;margin-top:3px}
.ev .where .tag.ctx{display:block;width:min-content}  /* 左栏窄：折成“原因在 / 上一句”两行，框贴着字 */
.tag.ctx>span,.ev .where .rng>span{white-space:nowrap}
.ev .cbody{display:grid;gap:6px;min-width:0}
.ev .cs{padding-left:9px;border-left:2px solid var(--line2)}
.ev .cs.fac{border-left-color:var(--cause-line)}
.ev .csl{display:block;font-size:11.5px;line-height:1.5;color:var(--muted)}
.ev .cs.fac .csl{color:var(--cause-ink)}
@media (max-width:560px){.ev{grid-template-columns:minmax(0,1fr);gap:2px}.ev .where{display:flex;flex-wrap:wrap;align-items:center;gap:0 8px}.ev .where b,.ev .where .ew{display:inline}.ev .where .tag.ctx{display:inline-block;width:auto;margin-top:0}.ev .cbody{margin-top:4px}}
.subtree{margin:10px 0 0 10px;padding-left:14px;border-left:2px solid var(--line2)}
.subtree>.subh{font-size:12px;color:var(--muted)}
.subtree>.subh b{color:var(--cause-ink);font-weight:600}

/* 句中标记 */
.m-c{background:var(--cause-bg);color:var(--cause-ink);border-radius:3px;padding:1px 0}
.m-e{color:var(--eff-ink);font-weight:600;box-shadow:inset 0 -2px 0 var(--eff-line)}
.m-lw{color:var(--lw-ink);background:var(--lw-bg);box-shadow:inset 0 0 0 1px var(--lw-line);border-radius:3px;padding:1px 0}
.m-q{outline:2px solid var(--hit);outline-offset:0;border-radius:2px}
.k-c,.k-e,.k-lw{padding:1px 4px}

/* 没有提取到的句子 */
.urows{margin-top:8px;display:grid;gap:6px}
.urow{padding:8px 10px;border:1px solid var(--line);border-radius:6px}
.urow .uh{display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px;font-size:12px;color:var(--muted)}
.urow.failed{border-color:var(--warn)}
.urow .uh .tgt{font-weight:700;font-size:13px;color:var(--eff-ink)}
.urow p{margin:4px 0 0;line-height:1.85;overflow-wrap:anywhere}
.none{padding:30px 0;text-align:center;color:var(--muted)}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
@media (max-width:560px){.top h1{font-size:22px}.rb{padding:4px 12px 14px}.rep>details>summary{padding:12px}}
</style></head><body>
<header class="wrap top" id="top"></header>
<div class="bar"><div class="wrap">
  <input id="q" type="search" placeholder="筛选：公司、券商、原因、结果、逻辑词、句子里的字" autocomplete="off" aria-label="筛选">
  <div class="seg" id="mode" role="group" aria-label="财务词怎么展示"><button type="button" data-mode="cat">按大类</button><button type="button" data-mode="word">按具体的词</button></div>
  <span class="cnt" id="cnt"></span>
  <button class="btn" id="openAll" type="button">全部展开</button>
  <button class="btn" id="closeAll" type="button">全部收起</button>
</div></div>
<div class="wrap"><section class="overview" id="ov"></section></div>
<main class="wrap" id="main"></main>
<script id="data" type="application/json">__DATA__</script>
<script>
(function(){
'use strict';
const D = JSON.parse(document.getElementById('data').textContent);
const M = D.meta, R = D.reports;
const SEP = '\u0001', CATP = '大类:';
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const lower = s => String(s || '').toLowerCase();
const splitLw = s => s ? s.split('、').filter(Boolean) : [];
const CHEV = '<svg class="chev" viewBox="0 0 16 16" aria-hidden="true"><path d="M6 3.5 10.5 8 6 12.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const CATS = M.categories.map(c => c[0]);
const W2C = {}, WORD_ORDER = {};
M.categories.forEach(([c, ws]) => ws.forEach(w => { if (!(w in W2C)) { W2C[w] = c; WORD_ORDER[w] = Object.keys(WORD_ORDER).length; } }));
let MODE = 'cat';  // 'cat' 按大类，'word' 按具体的词
try { const m = localStorage.getItem('v3-view-mode'); if (m === 'cat' || m === 'word') MODE = m; } catch (e) {}

/* ---------- 预处理（具体的词） ---------- */
R.forEach((r, ri) => {
  r.ri = ri;
  r._lay = {};
  for (const e of r.E) {
    if (!(e[1] in r._lay)) r._lay[e[1]] = e[2];
    if (!(e[0] in r._lay)) r._lay[e[0]] = e[2] + 1;
  }
  const pm = new Map();
  for (const [cause, effect, layer, sid, lw, raw, fsid] of r.E) {
    const k = cause + SEP + effect;
    let p = pm.get(k);
    if (!p) { p = {cause, effect, layer, ev: [], raws: []}; pm.set(k, p); }
    p.ev.push({sid, fsid: fsid == null ? sid : fsid, lw: splitLw(lw), raw, p});  // fsid：原因所在的句子（不是目标句时才和 sid 不同）
    if (raw && raw !== cause && !p.raws.includes(raw)) p.raws.push(raw);
  }
  r.pairs = [...pm.values()];
  r.views = {};
  r._head = lower([r.company, r.code, r.broker, r.date, r.id, r.title, r.type].join(' '));
  r.nEv = r.E.length;
  r.nCtx = r.E.filter(e => e[6] != null && e[6] !== e[3]).length;  // 原因出自前后句的证据句
  r.open = r.pairs.length === 0 ? true : R.length <= M.collapse_over;
});
function lay(r, n) { const x = r.N[n]; if (x) return x[0]; return n in r._lay ? r._lay[n] : 1; }
function isFin(r, n) { return lay(r, n) === 0; }  // 财务词（种子词）都在第 0 层
function catOf(r, n) { const x = r.N[n]; return (x && x[4]) || W2C[n] || '未分类'; }
function catOrder(c) { const i = CATS.indexOf(c); return i < 0 ? CATS.length : i; }
function wordOrder(w) { return w in WORD_ORDER ? WORD_ORDER[w] : 1e4; }
function sent(r, sid) { return r.S[sid] || ['', '']; }
function secLabel(sec) {  // 章节名有时是一长段表头或正文，截短，全文放在悬停提示里
  if (!sec) return '';
  const s = [...sec];
  return s.length <= 12 ? esc(sec) : `<span title="${esc(sec)}">${esc(s.slice(0, 11).join(''))}…</span>`;
}
function catPre(r, n) { return MODE === 'cat' && isFin(r, n) ? `<span class="catp">${esc(catOf(r, n))}</span>` : ''; }
function ctxName(d) { return d === -1 ? '上一句' : d === 1 ? '下一句' : d < 0 ? `前面第 ${-d} 句` : `后面第 ${d} 句`; }  // d = 原因所在句 − 目标句
function nCtxOf(evs) { return evs.filter(e => e.fsid !== e.sid).length; }
function ctxNote(n) { return n ? `其中 ${n} 句的原因出自前后句` : ''; }

/* ---------- 两种展示：按具体的词 / 按大类 ----------
   按大类时，财务词节点换成它的大类节点；同一原因指向同一大类里几个词的边并成一条线（证据句合并，每句仍记着具体的边）；
   同一大类内部财务词之间的边不画线，另列。 */
function view(r, mode) {
  mode = mode || MODE;
  if (r.views[mode]) return r.views[mode];
  const cat = mode === 'cat';
  const id = n => cat && isFin(r, n) ? CATP + catOf(r, n) : n;
  const pm = new Map(), inner = [];
  for (const p of r.pairs) {
    const a = id(p.cause), b = id(p.effect);
    if (a === b) { inner.push(p); continue; }
    const k = a + SEP + b;
    let v = pm.get(k);
    if (!v) { v = {cause: a, effect: b, ev: [], raws: [], src: []}; pm.set(k, v); }
    v.src.push(p); v.ev.push(...p.ev);
    p.raws.forEach(x => { if (!v.raws.includes(x)) v.raws.push(x); });
  }
  const pairs = [...pm.values()];
  pairs.forEach(v => { v.ev.sort((x, y) => x.sid - y.sid); v.src.sort((x, y) => y.ev.length - x.ev.length || x.ev[0].sid - y.ev[0].sid); });
  const V = {cat, pairs, inner, byEffect: new Map(), innerBy: new Map(), words: new Map(), id};
  V.isCat = n => cat && n.startsWith(CATP);
  V.lay = n => V.isCat(n) ? 0 : lay(r, n);
  V.label = n => V.isCat(n) ? n.slice(CATP.length) : n;
  if (cat) for (const p of r.pairs) for (const n of [p.cause, p.effect]) if (isFin(r, n)) {
    const c = id(n); if (!V.words.has(c)) V.words.set(c, new Set()); V.words.get(c).add(n);
  }
  V.sub = n => { const s = V.words.get(n); return s ? [...s].sort((a, b) => wordOrder(a) - wordOrder(b) || a.localeCompare(b, 'zh')) : []; };
  for (const v of pairs) { if (!V.byEffect.has(v.effect)) V.byEffect.set(v.effect, []); V.byEffect.get(v.effect).push(v); }
  for (const l of V.byEffect.values()) l.sort((a, b) => b.ev.length - a.ev.length || a.ev[0].sid - b.ev[0].sid);
  for (const p of inner) { const c = id(p.effect); if (!V.innerBy.has(c)) V.innerBy.set(c, []); V.innerBy.get(c).push(p); }
  V.nestable = v => V.lay(v.cause) > V.lay(v.effect) && V.byEffect.has(v.cause);
  // 分组：第 0 层的结果；从它们按“层数递增”挂不上的结果另起一组
  const reached = new Set();
  const walk = name => { for (const v of V.byEffect.get(name) || []) if (V.nestable(v) && !reached.has(v.cause)) { reached.add(v.cause); walk(v.cause); } };
  const roots = [...new Set([...V.byEffect.keys(), ...V.innerBy.keys()])].filter(n => V.lay(n) === 0);
  roots.forEach(n => { reached.add(n); walk(n); });
  const extra = [...V.byEffect.keys()].filter(n => !reached.has(n));
  const score = n => { const l = V.byEffect.get(n) || []; return [l.length, l.reduce((s, v) => s + v.ev.length, 0)]; };
  if (cat) roots.sort((a, b) => catOrder(V.label(a)) - catOrder(V.label(b)) || V.label(a).localeCompare(V.label(b), 'zh'));
  else roots.sort((a, b) => { const x = score(a), y = score(b); return y[0] - x[0] || y[1] - x[1]; });
  V.groups = roots.map(n => ({name: n, root: true})).concat(extra.map(n => ({name: n, root: false})));
  V.groupIdx = {}; V.groups.forEach((g, gi) => V.groupIdx[g.name] = gi);
  r.views[mode] = V;
  return V;
}

/* ---------- 句中标记 ---------- */
function hl(t, o) {
  const n = t.length, f = new Uint8Array(n);
  const mark = (w, bit, src) => {
    if (!w) return false;
    let i = src.indexOf(w), hit = false;
    while (i >= 0) { for (let k = i; k < i + w.length; k++) f[k] |= bit; hit = true; i = src.indexOf(w, i + w.length); }
    return hit;
  };
  const missLw = (o.lw || []).filter(w => !mark(w, 1, t));
  let causeHit = true;
  if (o.cause && o.cause.length) { causeHit = false; for (const c of o.cause) if (mark(c, 2, t)) { causeHit = true; break; } }
  const tl = t.toLowerCase(), sameLen = tl.length === n;  // 英文结果词（PE、PB）原文可能写作 pe、Pe：不分大小写找
  if (o.eff) { if (!(sameLen && mark(o.eff.toLowerCase(), 4, tl))) mark(o.eff, 4, t); }
  if (o.q && sameLen) mark(o.q, 8, tl);
  const cls = b => [(b & 2) && 'm-c', (b & 4) && 'm-e', (b & 1) && 'm-lw', (b & 8) && 'm-q'].filter(Boolean).join(' ');
  let out = '', cur = 0, buf = '';
  for (let k = 0; k <= n; k++) {
    const b = k < n ? f[k] : -1;
    if (b !== cur) { if (buf) out += cur ? `<span class="${cls(cur)}">${esc(buf)}</span>` : esc(buf); buf = ''; cur = b; }
    if (k < n) buf += t[k];
  }
  return {html: out, missLw, causeHit};
}

/* ---------- 顶部、总览 ---------- */
function renderTop() {
  const nEdges = R.reduce((s, r) => s + r.pairs.length, 0), nEv = R.reduce((s, r) => s + r.nEv, 0);
  const nCalls = R.reduce((s, r) => s + (r.st.n_calls || 0), 0);
  let h = `<div class="eyebrow">抽取版本 ${esc(M.version)} · 结果查看</div><h1>反向查找逻辑链</h1>`;
  h += `<div class="scope">${esc(M.scope)}</div>`;
  h += '<dl class="params">' + M.params.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join('') +
       `<div><dt>生成于</dt><dd>${esc(M.generated)}</dd></div></dl>`;
  const nCtx = R.reduce((s, r) => s + r.nCtx, 0);
  h += '<div class="totals">' + [[R.length, '篇研报'], [nCalls, '次提问'], [nEdges, '条边（不同的“原因 → 具体的财务词”）'],
                                 [nEv, '条证据句' + (nCtx ? '，' + ctxNote(nCtx) : '')]]
       .map(([v, t]) => `<div><b>${v}</b><span>${t}</span></div>`).join('') + '</div>';
  const nFail = R.reduce((s, r) => s + (r.st.n_failed_calls || 0), 0), rFail = R.filter(r => r.st.n_failed_calls > 0).length;
  if (nFail) h += `<div class="notice">有 ${nFail} 次提问没有得到模型的回复（接口卡住或连续超时），涉及 ${rFail} 篇研报。这些句子等于没问，抽取时加 --retry-failed 可以重试。</div>`;
  for (const w of M.notices) h += `<div class="notice">${esc(w)}</div>`;
  const catList = M.categories.map(([c, ws]) => `<b>${esc(c)}</b>（${ws.map(esc).join('、')}）`).join('；');
  h += `<details class="legend" open><summary>怎么看</summary>
  <div class="ex">示例：今年<span class="m-e k-e">收入</span>增长<span class="m-lw k-lw">主要受益于</span><span class="m-c k-c">海外订单放量</span>。</div>
  <ul>
   <li>每句话是研报原文。<span class="m-e k-e">结果词</span>是被解释的财务词（或上一层的原因），<span class="m-c k-c">原因</span>是模型从这句里逐字抄出的因素，<span class="m-lw k-lw">逻辑词</span>是这句里出现的因果连接词（选句子就是靠它）。</li>
   <li>财务词分 ${M.categories.length} 个大类：${catList}。抽取时按具体的词逐个提问，数据里记的也是具体的词；页面默认按大类展示：同一大类的词并成一个节点，一个原因指向同一类里几个词时并成一条线，线的粗细按合并后的证据句数，每句证据仍写明具体是哪个词。用上方的“按大类 / 按具体的词”切换。</li>
   ${(M.ctx_cols && M.context > 0) || nCtx ? `<li>提问时模型除了目标句（同时含财务词和逻辑词的那一句），还能看到${M.context > 1 ? `它前后各 ${M.context} 句` : '它的上一句和下一句'}，原因也可以从这些句子里抄（比如上一句讲原因，目标句用“因此”接着说收入下降）。这样的证据把几句按原文顺序排在一起，标着“原因在上一句”或“原因在下一句”：<span class="m-c k-c">原因</span>标在它所在的那一句上，<span class="m-e k-e">结果词</span>和<span class="m-lw k-lw">逻辑词</span>标在目标句上。</li>\n   ` : ''}<li>层：财务词在第 0 层；直接影响它的因素是第 1 层；如果再追问“这个因素又受什么影响”，答案在第 2 层，依此类推。</li>
   <li>每篇的图：左边是原因，右边是财务词（或大类），箭头从原因指向结果，线越粗证据句越多。点一条线或一个词，图下方就显示对应的原文；完整的文字列表收在“全部证据句”里。原因旁的“原文写作……”是模型给出的原样写法，程序削掉了词尾的“增长、提升”之类。</li>
   <li>每篇最后的“问过但没有提取到的句子”列出问了模型、却没有得到能通过核对的原因的句子，用来判断没抽到是否合理。</li>
   ${nFail ? '<li>“没有得到回复”是指接口卡住或连续超时，这次提问没有拿到模型的回答，这句等于没问；它和“模型回复为空”（模型答了，但说句中没有原因）不是一回事，以后可以重试。</li>' : ''}
   <li>上方搜索框会同时筛选研报、原因、结果、逻辑词和句子，命中的字加框。</li>
  </ul></details>`;
  document.getElementById('top').innerHTML = h;
}

function renderOverview() {
  const maxE = Math.max(1, ...R.map(r => r.pairs.length));
  let t = '<div class="panel"><h2>研报<span class="small">点一行跳到那一篇</span></h2><div class="tscroll"><table class="ov"><thead><tr>' +
    '<th>公司</th><th>券商</th><th>日期</th><th class="n">句子</th><th class="n">提问</th><th class="n">边</th></tr></thead><tbody>';
  for (const r of R) {
    const ne = r.pairs.length;
    t += `<tr data-go="${r.ri}"><td><a href="#r${r.ri}">${esc(r.company)}</a></td><td>${esc(r.broker)}</td><td>${esc(r.date)}</td>` +
      `<td class="n">${r.st.n_sentences ?? '—'}</td><td class="n">${r.st.n_calls ?? '—'}` +
      (r.st.n_failed_calls ? `<span class="fm" title="其中 ${r.st.n_failed_calls} 次提问没有得到模型的回复（接口卡住或连续超时），等于没问">${r.st.n_failed_calls} 次没回</span>` : '') + '</td>' +
      `<td class="n"><span class="eb"><i style="width:${Math.round(48 * ne / maxE)}px"></i><span class="${ne ? '' : 'zero'}">${ne}</span></span></td></tr>`;
  }
  t += '</tbody></table></div></div>';
  // 各财务词（或大类）拿到多少条边：具体的词的口径
  const W = new Map();
  const getW = n => { if (!W.has(n)) W.set(n, {edges: 0, ev: 0, reps: new Set(), asked: 0}); return W.get(n); };
  let deeper = 0;
  for (const r of R) {
    for (const [n, x] of Object.entries(r.N)) if (x[1] && x[3] > 0) getW(n).asked += x[3];
    for (const p of r.pairs) {
      if (isFin(r, p.effect)) { const a = getW(p.effect); a.edges += 1; a.ev += p.ev.length; a.reps.add(r.ri); }
      else deeper += 1;
    }
  }
  let c;
  if (MODE === 'word') {
    const rows = [...W.entries()].sort((a, b) => b[1].edges - a[1].edges || b[1].asked - a[1].asked);
    const mx = Math.max(1, ...rows.map(x => x[1].edges));
    c = '<div class="panel"><h2>各财务词拿到的边<span class="small">边数 · 证据句 · 来自几篇 · 问过几句</span></h2>';
    if (!rows.length) c += '<div class="small">没有可显示的财务词。</div>';
    else {
      c += '<div class="bars">';
      for (const [n, a] of rows) {
        const tip = `${n}（${W2C[n] || '未分类'}）：${a.edges} 条边、${a.ev} 句证据，来自 ${a.reps.size} 篇研报；以它为目标问过 ${a.asked} 句`;
        c += `<span class="lab">${esc(n)}</span><span class="track" title="${esc(tip)}"><i style="width:${(100 * a.edges / mx).toFixed(1)}%"></i></span>` +
             `<span class="val" title="${esc(tip)}" data-word="${esc(n)}" data-edges="${a.edges}" data-ev="${a.ev}"><b>${a.edges}</b> 条 · ${a.ev} 句 · ${a.reps.size} 篇 · 问 ${a.asked} 句</span>`;
      }
      c += '</div>';
    }
    c += `<div class="bars-note">只算以财务词为结果的边。` + (deeper ? `另有 ${deeper} 条更深层的边（原因的原因）不在图里。` : '没有更深层的边。') + '</div></div>';
  } else {
    // 按大类：线 = 同一原因指向同一大类算一条（大类内部财务词之间的边不算线）；边数、证据句 = 各具体词之和
    const C = new Map();
    const order = CATS.slice();
    const getC = k => { if (!C.has(k)) { C.set(k, {lines: 0, edges: 0, ev: 0, reps: new Set(), asked: 0, words: []}); if (!order.includes(k)) order.push(k); } return C.get(k); };
    CATS.forEach(getC);
    for (const r of R) {
      const V = view(r, 'cat');
      for (const [eff, list] of V.byEffect) if (V.isCat(eff)) { getC(V.label(eff)).lines += list.length; }
    }
    // 词归属：用各篇节点表里记的大类（没有时按清单）
    const wcat = new Map();
    for (const r of R) for (const [n, x] of Object.entries(r.N)) if (x[1] && x[0] === 0 && !wcat.has(n)) wcat.set(n, catOf(r, n));
    for (const [n, a] of W) {
      const k = wcat.get(n) || W2C[n] || '未分类', ca = getC(k);
      ca.edges += a.edges; ca.ev += a.ev; ca.asked += a.asked; a.reps.forEach(x => ca.reps.add(x));
      if (a.edges || a.asked) ca.words.push([n, a]);
    }
    const mx = Math.max(1, ...[...C.values()].map(x => x.lines));
    c = '<div class="panel"><h2>各大类拿到的原因<span class="small">条形长度是线的条数</span></h2><div class="bars">';
    for (const k of order) {
      const a = C.get(k); if (!a) continue;
      a.words.sort((x, y) => wordOrder(x[0]) - wordOrder(y[0]));
      const brk = a.words.map(([n, w]) => `${esc(n)} ${w.edges} 条 / ${w.ev} 句`).join('　');
      const tip = `${k}：${a.lines} 条线（同一原因指向这一类的几个词算一条），合并前 ${a.edges} 条边，${a.ev} 句证据，来自 ${a.reps.size} 篇；以这一类的词为目标问过 ${a.asked} 句`;
      c += `<span class="lab">${esc(k)}</span><span class="track" title="${esc(tip)}"><i style="width:${(100 * a.lines / mx).toFixed(1)}%"></i></span>` +
           `<span class="val" title="${esc(tip)}" data-cat="${esc(k)}" data-lines="${a.lines}" data-edges="${a.edges}" data-ev="${a.ev}"><b>${a.lines}</b> 条线</span>` +
           `<span class="brk">合并前 ${a.edges} 条边 · ${a.ev} 句证据 · 来自 ${a.reps.size} 篇 · 问过 ${a.asked} 句<br>${brk ? '其中 ' + brk : '这批研报里没有这一类的边'}</span>`;
    }
    c += '</div>';
    c += `<div class="bars-note">只算以财务词为结果的边。“线”是按大类合并后的条数：同一原因指向同一大类的几个词算一条；同一大类内部财务词之间的边不算线，但算在边数和证据句里。` +
      (deeper ? `另有 ${deeper} 条更深层的边（原因的原因）不在这里。` : '') + '</div></div>';
  }
  document.getElementById('ov').innerHTML = t + c;
}

/* ---------- 结构图（SVG） ---------- */
function textW(s) { let w = 0; for (const ch of s) w += /[\x00-\xff]/.test(ch) ? 7 : 12.4; return w; }
const MEAS = {};
function meas(kind) {  // 'n' 12px 常规，'b' 12px 加粗，'s' 11px
  if (!MEAS[kind]) {
    const px = kind === 's' ? 11 : 12;
    let f = s => textW(s) * px / 12 * (kind === 'b' ? 1.04 : 1);
    try {
      const c = document.createElement('canvas').getContext('2d');
      c.font = `${kind === 'b' ? 600 : 400} ${px}px ${getComputedStyle(document.body).fontFamily}`;
      if (c.measureText('收入').width > 0) f = s => c.measureText(s).width;
    } catch (e) {}
    MEAS[kind] = f;
  }
  return MEAS[kind];
}
function wrapLabel(s, mw, f) {
  const toks = s.match(/[A-Za-z0-9.%+\-]+|[\s\S]/gu) || [s];
  const lines = []; let cur = '';
  for (const t of toks) { if (cur && f(cur + t) > mw) { lines.push(cur); cur = t; } else cur += t; }
  if (cur) lines.push(cur);
  return lines;
}
function wrapWords(words, mw, f) {  // 按整个词折行，顿号留在行尾
  const lines = []; let cur = '';
  words.forEach((w, i) => {
    const piece = w + (i < words.length - 1 ? '、' : '');
    if (cur && f(cur + piece) > mw) { lines.push(cur); cur = piece; } else cur += piece;
  });
  if (cur) lines.push(cur);
  return lines;
}
function balancedWrap(s, mw, f) {
  const full = f(s);
  if (full <= mw) return [s];
  const k = Math.ceil(full / mw);
  let lines = wrapLabel(s, full / k + 13, f);
  if (lines.length > k) lines = wrapLabel(s, mw, f);
  return lines;
}
function colName(l, maxL, cat) { return l === 0 ? (cat ? '财务词大类（第 0 层）' : '财务词（第 0 层）') : l === 1 ? (maxL > 1 ? '直接原因（第 1 层）' : '原因（第 1 层）') : `原因的原因（第 ${l} 层）`; }
function graphSVG(r, V, q, avail) {
  const P = V.pairs; if (!P.length) return '';
  const L = n => V.lay(n);
  const names = [...new Set(P.flatMap(p => [p.cause, p.effect]))];
  const maxL = Math.max(...names.map(L));
  const cols = Array.from({length: maxL + 1}, () => []);
  names.forEach(n => cols[L(n)].push(n));
  const outs = new Map(), ins = new Map();
  const add = (m, k, v) => { if (!m.has(k)) m.set(k, []); m.get(k).push(v); };
  P.forEach(p => { if (L(p.cause) > L(p.effect)) { add(outs, p.cause, p); add(ins, p.effect, p); } });
  // 节点大小：字完整显示，太长的折成两行；大类节点下面小字列出这篇里出现的具体词
  const NB = {}, MW = 128;
  for (const n of names) {
    const fin = L(n) === 0, isC = V.isCat(n), f = meas(fin ? 'b' : 'n');
    const lines = balancedWrap(V.label(n), MW, f);
    const sub = isC ? wrapWords(V.sub(n), Math.max(110, ...lines.map(f)), meas('s')) : [];
    const w = Math.ceil(Math.max(...lines.map(f), ...sub.map(meas('s')))) + (fin ? 20 : 16);
    let h = lines.length * 15 + sub.length * 13 + (sub.length ? 11 : 9);
    if (fin) h = Math.max(h + 2, Math.min(10 + (ins.get(n) || []).length * 5, 110));
    NB[n] = {lines, sub, w, h, fin, isC};
  }
  const evOf = p => p.ev.length;
  const primary = n => { const o = outs.get(n); return o ? o.slice().sort((a, b) => evOf(b) - evOf(a))[0].effect : ''; };
  const gapOf = (l, a, b) => l === 0 ? 14 : (primary(a) !== primary(b) ? 18 : 7);
  const pos = new Map();
  const ctr = n => pos.get(n) + NB[n].h / 2;
  const colH = l => { const c = cols[l]; let y = 0; c.forEach((n, i) => { if (i) y += gapOf(l, c[i - 1], n); y += NB[n].h; }); return y; };
  const stackAll = () => {
    const Href = Math.max(...cols.map((c, l) => colH(l)));
    cols.forEach((c, l) => { let y = (Href - colH(l)) / 2; c.forEach((n, i) => { if (i) y += gapOf(l, c[i - 1], n); pos.set(n, y); y += NB[n].h; }); });
  };
  const wavg = (list, key) => { let s = 0, w = 0; for (const p of list) { s += ctr(key(p)) * evOf(p); w += evOf(p); } return w ? s / w : null; };
  // 顺序：按大类时大类按清单顺序，按具体的词时按证据多少；原因按它指向的结果的位置（重心法）排，指向同一个结果的排在一起
  const evIn = n => (ins.get(n) || []).reduce((s, p) => s + evOf(p), 0);
  if (V.cat) cols[0].sort((a, b) => catOrder(V.label(a)) - catOrder(V.label(b)) || evIn(b) - evIn(a));
  else cols[0].sort((a, b) => evIn(b) - evIn(a) || a.localeCompare(b, 'zh'));
  stackAll();
  const resort = (l, nb, key) => {
    const b = new Map(cols[l].map(n => { const v = wavg(nb.get(n) || [], key); return [n, v == null ? ctr(n) : v]; }));
    cols[l].sort((x, z) => b.get(x) - b.get(z) || (primary(x) < primary(z) ? -1 : 1));
    stackAll();
  };
  for (let it = 0; it < 3; it++) {
    for (let l = 1; l <= maxL; l++) resort(l, outs, p => p.effect);
    for (let l = maxL - 1; l >= 1; l--) resort(l, ins, p => p.cause);
  }
  // 纵向位置：最高的一列紧排，其余各列向相连的词对齐，再推开重叠
  const heights = cols.map((c, l) => colH(l)), T = heights.indexOf(Math.max(...heights)), Href = heights[T];
  const settle = (l, nb, key) => {
    const c = cols[l]; if (!c.length) return;
    const want = c.map(n => { const v = wavg(nb.get(n) || [], key); return (v == null ? ctr(n) : v) - NB[n].h / 2; });
    const tops = want.slice();
    for (let i = 1; i < c.length; i++) tops[i] = Math.max(tops[i], tops[i - 1] + NB[c[i - 1]].h + gapOf(l, c[i - 1], c[i]));
    let shift = 0; for (let i = 0; i < c.length; i++) shift += tops[i] - want[i]; shift /= c.length;
    const bottom = tops[c.length - 1] + NB[c[c.length - 1]].h;
    shift = Math.min(shift, tops[0]); if (bottom - shift > Href) shift = Math.max(shift, bottom - Href); if (tops[0] - shift < 0) shift = tops[0];
    c.forEach((n, i) => pos.set(n, tops[i] - shift));
  };
  for (let l = T - 1; l >= 0; l--) settle(l, ins, p => p.cause);
  for (let l = T + 1; l <= maxL; l++) settle(l, outs, p => p.effect);
  // 横向
  const colW = cols.map((c, l) => Math.max(Math.ceil(meas('n')(colName(l, maxL, V.cat)) * 0.95) + 2, ...c.map(n => NB[n].w)));
  const PADX = 2, TOP = 26;
  const side = P.filter(p => L(p.cause) <= L(p.effect));
  const padL = side.some(p => L(p.effect) > 0 && L(p.effect) === maxL) ? 60 : 0, padR = side.some(p => L(p.effect) === 0) ? 60 : 4;
  // 列间距：宽屏按边数放宽；容器放不下时收窄（最少 56），尽量不用横向滚动
  let GAP = Math.min(150, 96 + Math.max(0, P.length - 10) * 1.5);
  if (avail && maxL > 0) { const fixed = 2 * PADX + padL + padR + colW.reduce((s, v) => s + v, 0); GAP = Math.max(56, Math.min(GAP, (avail - fixed) / maxL)); }
  const colX = []; let x = PADX + padL;
  for (let l = maxL; l >= 0; l--) { colX[l] = x; x += colW[l] + GAP; }
  const W = Math.ceil(x - GAP + PADX + padR);
  const H = Math.ceil(TOP + Math.max(...names.map(n => pos.get(n) + NB[n].h)) + 6);
  const bx = n => L(n) === 0 ? colX[0] : colX[L(n)] + colW[L(n)] - NB[n].w;
  const top = n => TOP + pos.get(n);
  // 端口：一个词上的多条线按另一端的高低分开
  const port = new Map();
  names.forEach(n => {
    const i = ins.get(n), o = outs.get(n);
    if (i) { const s = i.slice().sort((a, b) => ctr(a.cause) - ctr(b.cause)), h = NB[n].h, k = s.length, pad = Math.min(6, h / 4);
      s.forEach((p, j) => { const e = port.get(p) || {}; e.in = top(n) + pad + (h - 2 * pad) * (k === 1 ? 0.5 : j / (k - 1)); port.set(p, e); }); }
    if (o) { const s = o.slice().sort((a, b) => ctr(a.effect) - ctr(b.effect)), h = NB[n].h, k = s.length, pad = Math.min(5, h / 4);
      s.forEach((p, j) => { const e = port.get(p) || {}; e.out = top(n) + pad + (h - 2 * pad) * (k === 1 ? 0.5 : j / (k - 1)); port.set(p, e); }); }
  });
  let edges = '', nodes = '';
  P.forEach((p, k) => {
    const a = p.cause, b = p.effect, sw = (1.2 + 0.9 * Math.min(p.ev.length - 1, 4)).toFixed(1);
    let d, ah;
    const isSide = L(a) <= L(b);
    if (!isSide) {
      const pt = port.get(p), x1 = bx(a) + NB[a].w, y1 = pt.out, x2 = bx(b) - 5, y2 = pt.in, dx = (x2 - x1) * 0.5;
      d = `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2},${y2}`;
      ah = `M${x2 + 5},${y2} l-6.5,-3.6 v7.2 z`;
    } else if (L(b) === 0) {  // 财务词（大类）之间：从右侧绕
      const x1 = bx(a) + NB[a].w, y1 = top(a) + NB[a].h / 2, x2 = bx(b) + NB[b].w + 5, y2 = top(b) + NB[b].h / 2;
      const bulge = 22 + Math.min(34, Math.abs(y2 - y1) / 5);
      d = `M${x1},${y1} C${x1 + bulge},${y1} ${x2 + bulge},${y2} ${x2},${y2}`;
      ah = `M${x2 - 5},${y2} l6.5,-3.6 v7.2 z`;
    } else {  // 同一层的原因之间：从左侧绕，避开右边密集的扇形
      const x1 = bx(a), y1 = top(a) + NB[a].h / 2, x2 = bx(b) - 5, y2 = top(b) + NB[b].h / 2;
      const bulge = 22 + Math.min(34, Math.abs(y2 - y1) / 5);
      d = `M${x1},${y1} C${x1 - bulge},${y1} ${x2 - bulge},${y2} ${x2},${y2}`;
      ah = `M${x2 + 5},${y2} l-6.5,-3.6 v7.2 z`;
    }
    const hit = q && pairMatch(r, V, p, q);
    const det = p.src.length > 1 ? '：' + p.src.map(s => `${s.cause} → ${s.effect} ${s.ev.length} 句`).join('；') : '';
    edges += `<g class="ge${isSide ? ' side' : ''}${hit ? ' qhit' : ''}" data-k="${k}"><title>${esc(V.label(a))} → ${esc(V.label(b))}，${p.ev.length} 句证据${esc(det)}</title>` +
      `<path class="hit" d="${d}"/><path class="ln" d="${d}" style="stroke-width:${sw}"/><path class="ah" d="${ah}"/></g>`;
  });
  names.forEach(n => {
    const nb = NB[n], X = bx(n), Y = top(n);
    const hit = q && (lower(V.label(n)).includes(q) || (nb.isC && V.sub(n).some(w => lower(w).includes(q))));
    const lh = 15, sh = 13, total = nb.lines.length * lh + nb.sub.length * sh + (nb.sub.length ? 2 : 0);
    const ty = Y + (nb.h - total) / 2 + 11.5;
    const nIn = (ins.get(n) || []).length;
    const tip = nb.isC ? `${V.label(n)}：${V.sub(n).join('、')}；${nIn} 个原因` : nb.fin ? `${n}：${nIn} 个原因` : n;
    nodes += `<g class="gn${nb.fin ? ' seed' : ''}${nb.isC ? ' catn' : ''}${hit ? ' qhit' : ''}" data-n="${esc(n)}" tabindex="0" role="button" aria-label="${esc(tip)}"><title>${esc(tip)}</title>` +
      `<rect x="${X}" y="${Y}" width="${nb.w}" height="${nb.h}" rx="${nb.fin ? 6 : 4}"/>` +
      `<text>${nb.lines.map((s, i) => `<tspan x="${X + nb.w / 2}" y="${ty + i * lh}" text-anchor="middle">${esc(s)}</tspan>`).join('')}` +
      nb.sub.map((s, i) => `<tspan class="gs" x="${X + nb.w / 2}" y="${ty + nb.lines.length * lh + 2 + i * sh}" text-anchor="middle">${esc(s)}</tspan>`).join('') + '</text></g>';
  });
  let colLab = '';
  for (let l = maxL; l >= 0; l--) colLab += `<text class="gcol" x="${l === 0 ? colX[0] : colX[l] + colW[l]}" y="13" text-anchor="${l === 0 ? 'start' : 'end'}">${colName(l, maxL, V.cat)}</text>`;
  return `<svg class="lg" xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="group" aria-label="${esc(r.company)} 的逻辑链图">` +
    `<rect class="bgc" x="0" y="0" width="${W}" height="${H}"/>${colLab}${edges}${nodes}</svg>`;
}

/* ---------- 证据句 ---------- */
function origMatch(r, p, q) {
  if (lower(p.cause).includes(q) || lower(p.effect).includes(q) || p.raws.some(x => lower(x).includes(q))) return true;
  return p.ev.some(e => e.lw.some(x => lower(x).includes(q)) || lower(sent(r, e.sid)[1]).includes(q) ||
                        (e.fsid !== e.sid && lower(sent(r, e.fsid)[1]).includes(q)));
}
function pairMatch(r, V, v, q) {
  if (lower(V.label(v.cause)).includes(q) || lower(V.label(v.effect)).includes(q)) return true;
  return v.src.some(p => origMatch(r, p, q));
}
function evHTML(r, e, q, showEdge) {  // e.p 是这句所属的具体的边
  const p = e.p, [sec, text] = sent(r, e.sid);
  const edge = showEdge ? `<span class="ew">${isFin(r, p.cause) ? esc(p.cause) + ' ' : ''}→ ${esc(p.effect)}</span>` : '';
  if (e.fsid !== e.sid) return ctxEvHTML(r, e, q, edge);
  const m = hl(text, {lw: e.lw, cause: [e.raw, p.cause].filter(Boolean), eff: p.effect, q});
  let warn = '';
  if (m.missLw.length) warn += `<span class="warnline">句中没找到逻辑词：${esc(m.missLw.join('、'))}</span>`;
  if (!m.causeHit) warn += '<span class="warnline">句中没找到这个原因的原文</span>';
  return `<div class="ev"><div class="where"><b>第 ${e.sid} 句</b>${edge}${secLabel(sec)}</div><p>${m.html}${warn}</p></div>`;
}
function ctxEvHTML(r, e, q, edge) {  // 原因出自前后句：目标句和原因所在的那一句按原文顺序上下排
  const p = e.p, d = e.fsid - e.sid, [sec, text] = sent(r, e.sid), ftext = sent(r, e.fsid)[1];
  const mt = hl(text, {lw: e.lw, eff: p.effect, q});
  const mf = ftext ? hl(ftext, {cause: [e.raw, p.cause].filter(Boolean), q}) : {html: '<span class="small">（取不到这句原文）</span>', causeHit: false};
  let warn = '';
  if (mt.missLw.length) warn += `<span class="warnline">目标句里没找到逻辑词：${esc(mt.missLw.join('、'))}</span>`;
  if (!mf.causeHit) warn += `<span class="warnline">${ctxName(d)}里没找到这个原因的原文</span>`;
  const tgt = `<div class="cs tgt"><span class="csl">目标句 · 第 ${e.sid} 句</span><p>${mt.html}</p></div>`;
  const fac = `<div class="cs fac"><span class="csl">${ctxName(d)} · 第 ${e.fsid} 句 · 原因在这句</span><p>${mf.html}</p></div>`;
  const lo = Math.min(e.sid, e.fsid), hi = Math.max(e.sid, e.fsid);
  const tag = `<span class="tag ctx"><span>原因在</span><span>${ctxName(d)}</span></span>`;
  return `<div class="ev ctx"><div class="where"><b class="rng"><span>第 ${lo}–</span><span>${hi} 句</span></b>${tag}${edge}${secLabel(sec)}</div>` +
    `<div class="cbody">${d < 0 ? fac + tgt : tgt + fac}${warn ? `<div>${warn}</div>` : ''}</div></div>`;
}
function pairHead(r, p) {  // 具体的边
  return `${catPre(r, p.cause)}<span class="cname">${esc(p.cause)}</span><span class="arrow">→ ${catPre(r, p.effect)}<span class="to">${esc(p.effect)}</span></span>` +
    `<span class="small">${p.ev.length} 句</span>` +
    (p.raws.length ? `<span class="small">原文写作「${p.raws.map(esc).join('」「')}」</span>` : '');
}
function origBlock(r, p, q) { return `<div class="sel-pair"><div class="ch">${pairHead(r, p)}</div><div class="evs">${p.ev.map(e => evHTML(r, e, q, false)).join('')}</div></div>`; }
function statusNote(r, V, v) {
  const c = v.cause;
  if (V.lay(c) === 0) {
    const what = V.isCat(c) ? '财务词大类' : '财务词';
    return V.groupIdx[c] != null ? `<a class="small" href="#g${r.ri}-${V.groupIdx[c]}" data-jump>${what}，看它的原因 ↗</a>` : `<span class="small">${what}</span>`;
  }
  if (V.byEffect.has(c)) return `<a class="small" href="#" data-node-jump="${esc(c)}">它的原因在别处展开 ↗</a>`;
  const x = r.N[c];
  if (!x || !x[2]) return '';
  if (x[2].includes('深度')) return '';
  if (x[2] === '已展开') return x[3] > 0 ? `<span class="small">往回问了 ${x[3]} 句，没找到它的原因</span>` : '';
  return `<span class="small">${esc(x[2])}</span>`;
}
function sumEv(list) { return list.reduce((s, p) => s + p.ev.length, 0); }

/* ---------- 图下方：点中的线或词的证据 ---------- */
function selPanel(r) {
  const V = r.V, s = r.sel, q = r._q || '';
  if (!s) return '<div class="sel-hint">点图上的线或词，在这里看对应的原文。线越粗，证据句越多；再点一次或点空白处取消。</div>';
  const lab = n => `<span class="${V.lay(n) === 0 ? 'effn' : 'cname'}">${esc(V.label(n))}</span>`;
  let head = '', body = '';
  if (s.t === 'e') {
    const v = V.pairs[s.k];
    head = `${lab(v.cause)}<span class="arrow">→</span>${lab(v.effect)}<span class="small">${v.ev.length} 句证据${v.src.length > 1 ? `，由 ${v.src.length} 条具体的边合成` : ''}</span>`;
    body = v.src.length === 1 && !V.isCat(v.cause) && !V.isCat(v.effect)
      ? (v.raws.length ? `<div class="small">原文写作「${v.raws.map(esc).join('」「')}」</div>` : '') + `<div class="evs">${v.ev.map(e => evHTML(r, e, q, false)).join('')}</div>`
      : v.src.map(p => origBlock(r, p, q)).join('');
  } else if (s.t === 'inner') {
    head = `<b>同一大类内部的财务词之间</b><span class="small">${V.inner.length} 条边，${sumEv(V.inner)} 句证据；图上不画</span>`;
    for (const [c, list] of [...V.innerBy.entries()].sort((a, b) => catOrder(V.label(a[0])) - catOrder(V.label(b[0])))) {
      body += `<h4>${esc(V.label(c))}：${list.length} 条，${sumEv(list)} 句</h4>` + list.map(p => origBlock(r, p, q)).join('');
    }
  } else {
    const n = s.n, fin = V.lay(n) === 0;
    const inV = V.byEffect.get(n) || [], outV = V.pairs.filter(v => v.cause === n), innerL = V.innerBy.get(n) || [];
    const merged = list => { const k = list.reduce((a, v) => a + v.src.length, 0); return k > list.length ? `（合并前 ${k} 条边）` : ''; };
    head = lab(n) + `<span class="small">${V.isCat(n) ? '财务词大类：' + V.sub(n).map(esc).join('、') : fin ? '财务词' : '第 ' + V.lay(n) + ' 层的原因'}</span>`;
    const blocks = list => list.flatMap(v => v.src).map(p => origBlock(r, p, q)).join('');
    const secIn = inV.length ? `<h4>影响「${esc(V.label(n))}」的原因：${inV.length} 条线${merged(inV)}，${sumEv(inV)} 句</h4>${blocks(inV)}` : '';
    const secOut = outV.length ? `<h4>「${esc(V.label(n))}」影响的结果：${outV.length} 条线${merged(outV)}，${sumEv(outV)} 句</h4>${blocks(outV)}` : '';
    const secInner = innerL.length ? `<h4>这一类内部的财务词之间：${innerL.length} 条边，${sumEv(innerL)} 句（图上不画）</h4>${innerL.map(p => origBlock(r, p, q)).join('')}` : '';
    body = fin ? secIn + secOut + secInner : secOut + secIn;
    if (!body) body = '<div class="small">没有相连的边。</div>';
  }
  return `<div class="sel-head">${head}<button class="btn sel-x" type="button" data-act="clear">取消选择</button></div>${body}`;
}

/* ---------- 全部证据句（按结果分组的文字列表） ---------- */
function renderPair(r, V, v, ctx, inherited) {
  const self = inherited || !ctx.q || pairMatch(r, V, v, ctx.q);
  let kids = '';
  // 同一个原因挂在几个结果下面时，它自己的原因只在第一次出现处展开，其余处给链接
  if (V.nestable(v) && !ctx.done.has(v.cause)) {
    ctx.done.add(v.cause);
    for (const c of V.byEffect.get(v.cause)) kids += renderPair(r, V, c, ctx, self);
    if (!kids) ctx.done.delete(v.cause);
  }
  if (!self && !kids) return '';
  ctx.nEv += v.ev.length;
  const showEdge = V.cat && (V.isCat(v.effect) || V.isCat(v.cause));
  let h = `<div class="cause" data-node="${esc(v.cause)}"${kids ? ' data-nested="1"' : ''}><div class="ch">` +
    `<span class="${V.lay(v.cause) === 0 ? 'effn' : 'cname'}">${esc(V.label(v.cause))}</span><span class="arrow">→ <span class="to">${esc(V.label(v.effect))}</span></span>` +
    `<span class="small">${v.ev.length} 句${v.src.length > 1 ? `，合并了 ${v.src.length} 条边` : ''}</span>` +
    (v.raws.length ? `<span class="small">原文写作「${v.raws.map(esc).join('」「')}」</span>` : '') +
    (kids ? '' : statusNote(r, V, v)) + '</div><div class="evs">' + v.ev.map(e => evHTML(r, e, ctx.q, showEdge)).join('') + '</div>';
  if (kids) h += `<div class="subtree"><div class="subh"><b>${esc(V.label(v.cause))}</b> 的原因 · 第 ${V.lay(v.cause) + 1} 层</div>${kids}</div>`;
  return h + '</div>';
}
function renderGroup(r, V, g, gi, ctx) {
  const list = V.byEffect.get(g.name) || [];
  const isC = V.isCat(g.name);
  const rootHit = !ctx.q || lower(V.label(g.name)).includes(ctx.q) || (isC && V.sub(g.name).some(w => lower(w).includes(ctx.q)));
  let items = '';
  for (const v of list) items += renderPair(r, V, v, ctx, rootHit);
  const innerL = (V.innerBy.get(g.name) || []).filter(p => rootHit || origMatch(r, p, ctx.q));
  if (innerL.length) {
    ctx.nEv += sumEv(innerL);
    items += `<div class="subtree inner"><div class="subh">这一类内部的财务词之间（图上不画）：${innerL.length} 条边</div>${innerL.map(p => origBlock(r, p, ctx.q)).join('')}</div>`;
  }
  if (!items) return '';
  const nSrc = list.reduce((s, v) => s + v.src.length, 0), nEv = sumEv(list) + sumEv(V.innerBy.get(g.name) || []);
  const lbl = g.root ? '' : `<span class="tag">第 ${V.lay(g.name)} 层，挂不到财务词上</span>`;
  const cnt = isC ? `${list.length} 条线${nSrc > list.length ? `（合并前 ${nSrc} 条边）` : ''} · ${nEv} 句证据` : `${list.length} 个原因 · ${nEv} 句证据`;
  return `<div class="grp"><h3 id="g${r.ri}-${gi}"><span class="eff">${esc(V.label(g.name))}</span>` +
    (isC ? `<span class="small">${V.sub(g.name).map(esc).join('、')}</span>` : catPre(r, g.name)) + `${lbl}<span class="small">${cnt}</span></h3>${items}</div>`;
}

/* ---------- 问过但没有提取到的句子 ---------- */
function uMatch(r, u, q) { return lower(u[0]).includes(q) || lower(u[3]).includes(q) || lower(sent(r, u[1])[1]).includes(q); }
function renderU(r, rows, q, open) {
  const total = r.U.length, nf = r.U.filter(u => u[5]).length;
  let h = `<details class="sub-d" data-sec="u"${open ? ' open' : ''}><summary>${CHEV}<span class="nw">问过但没有提取到的句子</span>` +
    `<span class="small">${q ? rows.length + ' / ' : ''}${total} 句${nf ? `，其中 ${nf} 句接口没有返回` : ''}</span></summary>`;
  if (!total) return h + '<div class="small" style="margin-top:6px">没有：问过的句子都提取到了原因。</div></details>';
  h += '<div class="urows">';
  for (const [tgt, sid, layer, lw, nraw, failed] of rows) {
    const [sec, text] = sent(r, sid);
    const lws = splitLw(lw);
    const m = text ? hl(text, {lw: lws, eff: tgt, q}) : {html: '<span class="small">（取不到句子原文）</span>'};
    const tag = failed ? '<span class="tag fail">接口没有返回，这句等于没问</span>'
      : nraw > 0 ? `<span class="tag warn">模型给了 ${nraw} 个，都没通过核对</span>` : '<span class="tag">模型回复为空</span>';
    h += `<div class="urow${failed ? ' failed' : ''}"><div class="uh">${catPre(r, tgt)}<span class="tgt">${esc(tgt)}</span>` + (layer > 0 ? `<span class="tag">第 ${layer} 层</span>` : '') +
      tag + `<span>逻辑词 ${lws.map(w => `<span class="m-lw k-lw">${esc(w)}</span>`).join(' ')}</span>` +
      `<span>第 ${sid} 句${sec ? ' · ' + secLabel(sec) : ''}</span></div><p>${m.html}</p></div>`;
  }
  return h + '</div></details>';
}

/* ---------- 每篇 ---------- */
function renderReport(r, q) {
  const V = view(r); r.V = V;
  const head = !q || r._head.includes(q);
  const ctx = {q: head ? '' : q, nEv: 0, done: new Set()};  // 研报本身命中时整篇照常显示，不再按搜索词筛
  r._q = ctx.q;
  let groups = '';
  V.groups.forEach((g, gi) => { groups += renderGroup(r, V, g, gi, ctx); });
  const uRows = head ? r.U : r.U.filter(u => uMatch(r, u, q));
  if (!head && !groups && !uRows.length) return '';
  const st = r.st, np = r.pairs.length, nf = st.n_failed_calls || 0;
  const open = q ? true : r.open;
  let s = `<section class="rep" id="r${r.ri}"><details data-ri="${r.ri}"${open ? ' open' : ''}><summary>${CHEV}` +
    `<div class="rh1"><span class="co">${esc(r.company)}</span><span class="mono">${esc(r.code)}</span>` +
    `<span class="meta">${esc(r.broker)} · ${esc(r.date)}${r.type ? ' · ' + esc(r.type) : ''}</span>` +
    (np ? '' : '<span class="tag warn">没有提取到</span>') +
    (nf ? `<span class="tag fail" title="接口卡住或连续超时，这些提问没有拿到模型的回答，等于没问；可以重新运行抽取时重试">有 ${nf} 次提问没有得到回复</span>` : '') + '</div>' +
    `<div class="rh2"><span>句子 <b>${st.n_sentences ?? '—'}</b></span>` +
    `<span title="输入 / 输出 / 思考 token：${st.prompt_tokens ?? '—'} / ${st.completion_tokens ?? '—'} / ${st.reasoning_tokens ?? '—'}">提问 <b>${st.n_calls ?? '—'}</b>（回复为空 ${st.n_empty ?? '—'}）</span>` +
    `<span>边 <b>${np}</b></span><span>证据句 <b>${r.nEv}</b></span>` +
    (np ? `<span>最深第 <b>${st.max_layer ?? '—'}</b> 层</span>` : '') +
    (st.capped ? `<span class="tag warn">碰到每篇提问上限，后面的没有追</span>` : '') +
    (st.n_pending_calls ? `<span class="tag" title="现在只找财务词的直接原因；要继续找这些原因的原因，这一篇还要再问这么多次">再往回找一层要问 ${st.n_pending_calls} 次</span>` : '') +
    (q && !head ? `<span class="tag hitc">筛出 ${ctx.nEv} 条证据、${uRows.length} 句没提取到的</span>` : '') +
    `</div><div class="rh3 mono">${esc(r.id)}</div></summary><div class="rb">`;
  if (r.title) s += `<div class="rtitle">${esc(r.title)}</div>`;
  if (!np) {
    const asked = st.n_calls || 0;
    if (!asked) s += '<div class="empty-note"><b>没有提取到。</b>这篇没有可问的句子：没有一句同时含财务词和因果逻辑词。</div>';
    else if (nf) s += `<div class="empty-note"><b>没有提取到。</b>这篇问了模型 ${asked} 句，其中 ${nf} 句接口没有返回、其实没问成；其余 ${asked - nf} 句都没有得到能通过核对的原因。这些句子都列在下面。</div>`;
    else s += `<div class="empty-note"><b>没有提取到。</b>这篇问了模型 ${asked} 句，没有一句得到能通过核对的原因；这些句子都列在下面。</div>`;
  }
  const notes = [];
  const quiet = Object.entries(r.N).filter(([n, x]) => x[1] && x[0] === 0 && !r.pairs.some(p => p.effect === n));
  const askedNo = quiet.filter(([, x]) => x[3] > 0), noQ = quiet.filter(([, x]) => x[3] === 0);
  if (askedNo.length) notes.push('问过但没找到原因的财务词：' + askedNo.map(([n, x]) => `${catPre(r, n)}${esc(n)}（${x[3]} 句）`).join('、'));
  if (noQ.length) notes.push('出现了、但所在句子没有逻辑词所以没问的财务词：' + noQ.map(([n]) => catPre(r, n) + esc(n)).join('、'));
  const deep = Object.values(r.N).filter(x => x[2] && x[2].includes('深度')).length;
  if (deep) notes.push(`有 ${deep} 个原因因为“往回找几层”的限制没有继续追。`);
  if (np) {
    const gNames = new Set(V.pairs.flatMap(v => [v.cause, v.effect]));
    const nc = [...gNames].filter(n => V.lay(n) > 0).length, nr = [...gNames].filter(n => V.lay(n) === 0).length;
    const nLines = V.pairs.length, nSrc = V.pairs.reduce((a, v) => a + v.src.length, 0), nGEv = sumEv(V.pairs);
    const nGCtx = V.pairs.reduce((a, v) => a + nCtxOf(v.ev), 0);
    s += `<div class="gcap" data-lines="${nLines}" data-edges="${nSrc}" data-ev="${nGEv}"${nGCtx ? ` data-ctx="${nGCtx}"` : ''}><span><b>${nc}</b> 个原因 → <b>${nr}</b> 个${V.cat ? '大类' : '财务词'} · ` +
      (V.cat ? `<b>${nLines}</b> 条线${nSrc > nLines ? `（合并前 ${nSrc} 条边）` : ''}` : `<b>${nLines}</b> 条边`) + ` · <b>${nGEv}</b> 句证据${nGCtx ? '，' + ctxNote(nGCtx) : ''}</span>` +
      `<span class="sw c">原因</span><span class="sw e">${V.cat ? '财务词大类' : '财务词'}</span>` +
      `<span>箭头指向结果，线越粗证据句越多${V.pairs.some(v => V.lay(v.cause) <= V.lay(v.effect)) ? '，虚线连的是同一层的两个词' : ''}</span></div>` +
      `<div class="gwrap" data-ri="${r.ri}"></div>`;
    if (V.inner.length) {
      const ex = V.inner[0];
      s += `<div class="inner-note">同一大类内部的财务词之间还有 ${V.inner.length} 条边、${sumEv(V.inner)} 句证据（如 ${esc(ex.cause)} → ${esc(ex.effect)}），图上不画。<a href="#" data-act="inner">看原文</a></div>`;
    }
    s += `<div class="gsel${r.sel ? '' : ' idle'}" data-ri="${r.ri}">${selPanel(r)}</div>`;
  }
  if (notes.length && (!q || head)) s += '<div class="notes">' + notes.map(x => `<div>${x}</div>`).join('') + '</div>';
  if (np) {
    const aOpen = (q && !head && groups) || (!q && r.aopen);
    s += `<details class="sub-d" data-sec="all"${aOpen ? ' open' : ''}><summary>${CHEV}<span class="nw">全部证据句（${r.nEv} 句）</span>` +
      `<span class="small">${V.cat ? '按大类分组，每句写明具体的财务词' : '按具体的财务词分组'}，更深的层缩进挂在对应原因下面${q && !head ? `；筛出 ${ctx.nEv} 句` : ''}</span></summary>${groups || '<div class="small" style="margin-top:6px">没有符合筛选的证据句。</div>'}</details>`;
  }
  s += renderU(r, uRows, q, !np || (q && !head && uRows.length > 0) || r.uopen);
  return s + '</div></details></section>';
}

/* ---------- 交互 ---------- */
const main = document.getElementById('main'), qEl = document.getElementById('q'), cnt = document.getElementById('cnt');
let Q = '';
function render() {
  Q = lower(qEl.value.trim());
  let h = '', shown = 0;
  for (const r of R) { const x = renderReport(r, Q); if (x) { h += x; shown++; } }
  main.innerHTML = h || '<div class="none">没有符合筛选的内容。</div>';
  cnt.textContent = Q ? `${shown} / ${R.length} 篇有命中` : `${R.length} 篇`;
  main.querySelectorAll('details[data-ri][open]').forEach(fillGraph);
}
function fillGraph(d) {  // 研报展开时才画图
  const box = d.querySelector('.gwrap');
  if (!box || box.firstChild) return;
  const r = R[+box.dataset.ri];
  box.innerHTML = graphSVG(r, r.V, r._q, box.clientWidth);
  if (box.scrollWidth > box.clientWidth) box.scrollLeft = box.scrollWidth;  // 窄屏：先露出财务词一侧，往左滑看更深的层
  applySel(r);
}
function applySel(r) {
  const sec = document.getElementById('r' + r.ri); if (!sec) return;
  const svg = sec.querySelector('svg.lg'); if (!svg) return;
  svg.querySelectorAll('.on').forEach(x => x.classList.remove('on'));
  const s = r.sel, V = r.V;
  svg.classList.toggle('dim', !!s && s.t !== 'inner');
  if (!s || s.t === 'inner') return;
  const nodes = new Set();
  svg.querySelectorAll('.ge').forEach(g => {
    const v = V.pairs[+g.dataset.k];
    const on = s.t === 'e' ? +g.dataset.k === s.k : (v.cause === s.n || v.effect === s.n);
    if (on) { g.classList.add('on'); nodes.add(v.cause); nodes.add(v.effect); }
  });
  if (s.t === 'n') nodes.add(s.n);
  svg.querySelectorAll('.gn').forEach(g => { if (nodes.has(g.dataset.n)) g.classList.add('on'); });
}
function select(r, s) {
  const same = r.sel && s && r.sel.t === s.t && (s.t === 'e' ? r.sel.k === s.k : s.t === 'n' ? r.sel.n === s.n : true);
  r.sel = same ? null : s;
  applySel(r);
  const panel = document.querySelector(`.gsel[data-ri="${r.ri}"]`);
  if (!panel) return;
  panel.innerHTML = selPanel(r);
  panel.classList.toggle('idle', !r.sel);
  if (r.sel) {  // 证据区在屏幕下方看不到时，轻轻滚到能看见它的开头（不离开这篇）
    const b = panel.getBoundingClientRect();
    if (b.top > innerHeight - 90) window.scrollBy({top: b.top - innerHeight + Math.min(b.height, innerHeight * 0.6), behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
  }
}
main.addEventListener('toggle', ev => {
  const d = ev.target;
  if (d.dataset.ri != null) { if (!Q) R[+d.dataset.ri].open = d.open; if (d.open) fillGraph(d); return; }
  const topD = d.closest('details[data-ri]'); if (!topD) return;
  const r = R[+topD.dataset.ri];
  if (d.dataset.sec === 'all' && !Q) r.aopen = d.open;
  if (d.dataset.sec === 'u' && !Q) r.uopen = d.open;
}, true);
function openReport(ri) {
  const sec = document.getElementById('r' + ri); if (!sec) return null;
  const d = sec.querySelector('details[data-ri]'); if (!d.open) d.open = true;
  fillGraph(d);
  return sec;
}
function go(el) { if (el) el.scrollIntoView({behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start'}); }
document.getElementById('ov').addEventListener('click', ev => {
  const tr = ev.target.closest('tr[data-go]'); if (!tr) return;
  ev.preventDefault();
  const ri = +tr.dataset.go;
  if (Q && !document.getElementById('r' + ri)) { qEl.value = ''; render(); }
  go(openReport(ri));
  try { history.replaceState(null, '', '#r' + ri); } catch (e) {}
});
main.addEventListener('click', ev => {
  const t = ev.target;
  const sec = t.closest('section.rep'); if (!sec) return;
  const r = R[+sec.querySelector('details[data-ri]').dataset.ri];
  if (t.closest('[data-act="clear"]')) { select(r, null); return; }
  if (t.closest('[data-act="inner"]')) { ev.preventDefault(); select(r, {t: 'inner'}); return; }
  const a = t.closest('a[data-jump], a[data-node-jump]');
  if (a) {
    ev.preventDefault();
    let el = null;
    if (a.dataset.nodeJump != null) {
      const n = a.dataset.nodeJump;
      el = [...sec.querySelectorAll('.cause[data-nested]')].find(x => x.dataset.node === n) ||
           [...sec.querySelectorAll('.grp > h3 .eff')].find(x => x.textContent === r.V.label(n));
    } else el = document.getElementById(a.getAttribute('href').slice(1));
    go(el); flash(el); return;
  }
  const ge = t.closest('svg.lg .ge');
  if (ge) { select(r, {t: 'e', k: +ge.dataset.k}); return; }
  const gn = t.closest('svg.lg .gn');
  if (gn) { select(r, {t: 'n', n: gn.dataset.n}); return; }
  if (t.closest('.gwrap')) select(r, null);
});
main.addEventListener('keydown', ev => {
  if (ev.key !== 'Enter' && ev.key !== ' ') return;
  const gn = ev.target.closest && ev.target.closest('svg.lg .gn'); if (!gn) return;
  ev.preventDefault();
  const r = R[+gn.closest('details[data-ri]').dataset.ri];
  select(r, {t: 'n', n: gn.dataset.n});
});
function flash(el) {
  if (!el) return;
  el.animate && el.animate([{background: 'var(--accent-soft)'}, {background: 'transparent'}], {duration: 1400});
}
function hover(ev, on) {  // 没有点中东西时，悬停临时亮出相连的线
  const g = ev.target.closest && ev.target.closest('svg.lg .gn, svg.lg .ge'); if (!g) return;
  const svg = g.ownerSVGElement;
  if (svg.classList.contains('dim')) return;
  svg.querySelectorAll('.hv').forEach(x => x.classList.remove('hv'));
  if (!on) { svg.classList.remove('hov'); return; }
  const V = R[+svg.closest('details[data-ri]').dataset.ri].V;
  svg.classList.add('hov');
  const nodes = new Set();
  if (g.classList.contains('ge')) { g.classList.add('hv'); const v = V.pairs[+g.dataset.k]; nodes.add(v.cause); nodes.add(v.effect); }
  else {
    const n = g.dataset.n; nodes.add(n);
    svg.querySelectorAll('.ge').forEach(e => { const v = V.pairs[+e.dataset.k]; if (v.cause === n || v.effect === n) { e.classList.add('hv'); nodes.add(v.cause); nodes.add(v.effect); } });
  }
  svg.querySelectorAll('.gn').forEach(x => { if (nodes.has(x.dataset.n)) x.classList.add('hv'); });
}
main.addEventListener('mouseover', ev => hover(ev, true));
main.addEventListener('mouseout', ev => hover(ev, false));
main.addEventListener('focusin', ev => hover(ev, true));
main.addEventListener('focusout', ev => hover(ev, false));
let timer = 0;
qEl.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(render, 150); });
document.getElementById('openAll').addEventListener('click', () => { R.forEach(r => r.open = true); main.querySelectorAll('details[data-ri]').forEach(d => { d.open = true; fillGraph(d); }); });
document.getElementById('closeAll').addEventListener('click', () => { R.forEach(r => r.open = false); main.querySelectorAll('details[data-ri]').forEach(d => d.open = false); });
const seg = document.getElementById('mode');
function setMode(m) {
  MODE = m;
  try { localStorage.setItem('v3-view-mode', m); } catch (e) {}
  seg.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.mode === m)));
  R.forEach(r => { r.sel = null; });
  renderOverview();
  render();
}
seg.addEventListener('click', ev => { const b = ev.target.closest('button[data-mode]'); if (b && b.dataset.mode !== MODE) setMode(b.dataset.mode); });
seg.querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.mode === MODE)));

renderTop();
renderOverview();
render();
const m = /^#r(\d+)$/.exec(location.hash);
if (m) go(openReport(+m[1]));
})();
</script></body></html>
'''


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, 'reconfigure'):
            s.reconfigure(encoding='utf-8', errors='replace')
    ap = argparse.ArgumentParser(prog='python -m src.graph.v3.view', description='抽取版本 v3 的查看页面（只读库的成品，不调用大模型）')
    ap.add_argument('--report-ids', default=None, help='这几篇（report_id，逗号分隔）')
    ap.add_argument('--sample', default=None, help='样本名；配合 --limit、--seed 选和 graph 同样的一批')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None, help='输出的 HTML；默认 output/graph/v3/查看_<时间>.html')
    ap.add_argument('--data-dir', default=None, help='读这个目录里的成品（edges、nodes、calls、reports.parquet）；默认库的 data/')
    args = ap.parse_args(argv)
    if bool(args.report_ids) == bool(args.sample):
        raise SystemExit('--report-ids 和 --sample 要给一个（只给一个）')
    lib = graph_dir(VERSION)
    data_dir = Path(args.data_dir) if args.data_dir else lib / 'data'
    for name in ('reports', 'edges', 'nodes', 'calls'):
        if not (data_dir / f'{name}.parquet').exists():
            raise SystemExit(f'{data_dir} 里没有 {name}.parquet，先运行 python run.py graph --version {VERSION} …')
    if args.report_ids:
        ids = {x.strip() for x in args.report_ids.split(',') if x.strip()}
        scope = f'指定的 {len(ids)} 篇研报'
    else:
        ids = sample_targets(args.sample, args.limit, args.seed)
        scope = f'样本 {args.sample}' + (f' 按种子 {args.seed} 随机抽的 {len(ids)} 篇' if args.limit is not None else f' 的全部 {len(ids)} 篇')
    cats = seed_categories()
    reports, missing, text_note, has_fs = build_data(ids, data_dir, cats)
    n_ev = sum(len(r['E']) for r in reports)
    notices = []
    if missing:
        notices.append(f'{len(missing)} 篇还没有抽取结果，没有显示：' + '、'.join(m[:8] for m in missing[:10]) + ('……' if len(missing) > 10 else ''))
    if text_note:
        notices.append(text_note)
    meta = {
        'version': VERSION,
        'scope': f'{scope}，有抽取结果的 {len(reports)} 篇' + ('' if args.data_dir is None else f'（数据取自 {data_dir.as_posix()}）'),
        'params': params_text(used_values(data_dir, {r['id'] for r in reports}, 'model'),
                              used_values(data_dir, {r['id'] for r in reports}, 'reasoning_effort')),
        'generated': time.strftime('%Y-%m-%d %H:%M'),
        'notices': notices,
        'collapse_over': COLLAPSE_OVER,
        'context': context_n(),
        'ctx_cols': has_fs,  # 数据里有没有“原因所在句”这一列（旧数据没有：那时提问只给目标句）
        'categories': [[c, ws] for c, ws in cats.items()],
    }
    blob = json.dumps({'meta': meta, 'reports': reports}, ensure_ascii=False, separators=(',', ':'))
    blob = blob.replace('</', '<\\/').replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    page = PAGE.replace('__DATA__', blob)
    out = Path(args.out) if args.out else lib / f'查看_{time.strftime("%Y%m%d_%H%M%S")}.html'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding='utf-8')
    print(f'写出 {out}（{len(reports)} 篇、边证据 {n_ev} 条，{out.stat().st_size / 1024:.0f} KB）')
    return out


if __name__ == '__main__':
    main()
