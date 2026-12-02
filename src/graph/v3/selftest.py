"""抽取版本 v3 的离线自测：假客户端（不联网、不读 .env），产出写系统临时目录、跑完删除（--keep DIR 时写到 DIR、不删）。
运行（仓库根目录）：python -m src.graph.v3.selftest

由反向查找实验第八轮的 selftest_offline.py 移植：去掉“两遍稳定性”、判断表、汇总和总览页等 r8 独有的项，补上本版本新增的东西。
清单：期望值取决于具体逻辑词、种子词的检查一律用本脚本自带的固定清单 FIXED_LOGIC、FIXED_SEEDS（写到临时目录再经 Rules 读），
      本目录的两份真实清单只做格式检查；提示词和削词尾清单用本目录的真实文件。所以以后改清单不会让自测失败。
覆盖：
  1. 真实清单的格式（种子词清单五大类 25 个词）；种子词清单的大类（格式检查、read_seed_categories、新清单的固定副本下长词盖短词、
     nodes 的 category 列）；逻辑词匹配（屏蔽、被更长词盖住、部分重叠、去重排序）；种子词最长匹配和英文词规则；提示词占位符检查；
     回复数组的解析；版本参数（模型名、思考强度、温度覆盖 .env 的值，stream_idle）；src/llm.py 的 stream_idle 默认不变。
  2. 自造研报：一句多个逻辑词只问一次、User 的填法；第 0 层；重问（非法 JSON、截断、不是数组的对象）、接口报错、回复是对象；
     validate 的每个分支；往回追（种子/非种子、未追溯、无句可问、成环）；统计手算核对；调用缓存（命中、失败的重问、键随逻辑词
     列表变化）；上限按调用次数截断；第 0 层没有可问句子的研报。
  3. 整个流程（run_reports，自造研报 + 假客户端）：四张输出表；重跑全部读存档、0 次请求、输出相同；删掉存档后全部走缓存重建、
     0 次请求、输出相同；存档指纹随提示词、三份清单、模型、思考强度、上限、句子文字变化；有调用失败的研报不存档、不进输出、
     记进 failed_reports.jsonl，下次补齐时已成功的调用不再请求；调用缓存最后一行不完整时跳过并另起一行；同时在途的请求不超过
     workers；同一次运行里相同的调用只请求一次；致命错误让整个运行停下、已完成的存档保留；碰到上限的研报照样存档、标出 capped；
     试跑统计（dry_run）不调用模型。
  4. 真实研报（文本版本 v4 的两篇比亚迪研报，假回复）：每个（目标词, 句子）只问一次，User 里的逻辑词就是这句的逻辑词列表，第 0 层与 layer0 一致；
     深度 1、2、3 的结果都是不限深度的结果截断。
  5. 深度 DEPTH：版本默认值 1、main 和 run_reports 的默认取它；非法的值报错；expand 在 depth=1、2、None 下的结果；没碰到上限时
     depth=k 的结果 = depth=None 的结果截到前 k 层（调用 layer<k、边证据 layer<k、节点 layer≤k，只有第 k 层被展开过的节点的状态、
     调用数和统计不同）；“超出深度、未追溯”的状态和 n_pending_calls（= 不限深度时第 k 层的调用数）；存档指纹随深度变化；
     同一个库先 depth=1 再 2 再 None：每步已问过的调用 0 次新请求、只有更深一层是新请求，最后的输出和直接 depth=None 的相同；
     改回 depth=1 全部走缓存、输出和第一次相同；只处理一部分研报时改深度触发试跑保护；dry_run 和日志里的深度说明。
  6. 未完成的调用：一次调用最终失败时研报照常存档、进输出（calls 的 failed、reports 的 n_failed_calls、不进缓存、不产生边、
     n_empty_replies 不含它、存档记出错原因）；超过 MAX_FAILED_CALLS 整篇失败、恰好等于时照常存档；默认重跑不发请求；dry_run 的
     报告；retry_failed 只重发未完成的：又失败时存档和结果不变、整篇失败时保留原来的存档、成功时等于从没失败过的；深度 2 时
     第 0 层有未完成的、后面的层照常；同一个键同时在途且失败时两篇都记未完成。原来“有调用失败就整篇失败”的检查（第 3 项）
     改在 MAX_FAILED_CALLS=0 下跑。
  7. 带前后各一句（2026-11-30）：User 五行（目标概念、逻辑词、上一句、目标句、下一句）的填法，第一句、最后一句填“（无）”；
     上一句留尾、下一句留头的截短（恰好 CONTEXT_MAX_CHARS 字不截），目标句不截；因素出自目标句 / 上一句 / 下一句都通过核对、
     factor_sid 对、几处都有时优先目标句其次上一句；只出现在被截掉部分的、跨两句拼接的被拒；缓存键随上一句或下一句的文字变化、
     缓存记录存这两段；深度 2 时回溯的提问也带上下文；CONTEXT 写成别的值、提示词缺 {prev} 或 {next} 报错；edges 的新列
     factor_sent_id、factor_sentence 的位置和取值，存档往返后结果不变。
  8. 模型名、思考强度取自 .env（自测传固定值 TEST_MODEL、TEST_EFFORT，不读 .env）：make_client 用 env 的模型和思考强度、温度
     覆盖成 0；env_model、default_workers（CONCURRENCY）；模型名或思考强度不同 → 缓存键不同（存档指纹 2026-11-30 起不含模型，
     换模型后存档仍有效，见第 11 项）。
 11. 不同模型的结果混用（2026-11-30）：换模型后已有存档仍有效（0 次请求）；没有存档的研报里别的模型已缓存的调用直接命中、回复取
     那条的，只有没问过的用当前模型发请求；calls 和 reports 的模型列（纯 A、纯 B、混用按次数从多到少用顿号连接）；同一输入两个
     模型都有记录时不管当前模型是谁都取文件里最先出现的（先 A 后 B、当前是 B 时重建仍取 A 的、0 次请求）；不含模型的索引只收能按当前提示词、温度验证的记录；旧格式（版本 4）
     存档按自己记的模型验指纹通过、文件不改写，句子、深度变了或记的模型对不上时无效；新存档是版本 5；未完成的调用记当时的
     模型，--retry-failed 用当前模型。
  9. 第五类“公司估值”：真实清单五大类 25 个词；固定副本下 PE、PB 的英文词规则（25倍PE、PE估值法问 PE，PEG、PET、1xPB 不问，
     “评估值”会匹配到估值是字符串匹配的已知局限）。
 10. 动态并发（2026-11-30）：参数值、不进存档指纹和缓存键、main / run_reports 的 adaptive 默认 None；判定纯函数 judge 的各分支
     （数据不足、正常且用满 +10、没用满不变、到上限不加、慢请求占比 / 平均用时翻倍（仍在途的按已等秒数计入）触发减半、
     翻倍但不到 20 秒不触发、接口重发再多也不触发、减半向下取整不低于下限、基准的指数平滑、上限小于初始并发时从上限开始）
     和“并发调整：”一行的写法；假时钟下的样本口径（只看 45–105 秒前、且在上次调整之后发出的请求：刚发出的快请求不稀释占比；
     在上限长时间不调整时样本不累积、出现两成卡住两轮内判明显降速；调整前发出、调整后才返回或仍在途的慢请求不进样本、不会
     连续减半；请求记录定期清掉、有上界；接口重发只写进日志）；闸门（调低后在途数逐步降到新限额以下、期间不放
     新请求，调高后等待者立刻放行，并发地改限额不死锁，每次放行时在途数不超过当时的限额）；端到端（假客户端先快后慢再快、
     评估周期 0.15 秒：上升、减半、再上升，结果表和固定并发的相同）；命令行 --no-adaptive（v3 传 adaptive=False，v1、v2 报错）。
     原来第 3 项“同时在途不超过 workers”的检查改在 adaptive=False 下跑，另加一项默认（动态）下的。
原有的第 3 项各检查按不限深度（depth=None，r8 的做法）跑，助手函数 run 的默认就是 None；版本默认深度的整个流程在第 5 项里测。
"""
import contextlib
import inspect
import io
import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import pandas as pd

import src.llm
from src.text.load import load_sentences

import src.graph.v3 as PKG

from . import CAP, CONTEXT, CONTEXT_MAX_CHARS, DEPTH, MAX_FAILED_CALLS, STREAM_IDLE, TEMPERATURE
from . import extract as X
from . import rules as m

TEST_MODEL, TEST_EFFORT = 'selftest-model', 'low'  # 自测用的固定模型名、思考强度（真实运行取自 .env）


def _no_env(*a, **k):
    raise AssertionError('自测不应读 .env')


X.load_env = _no_env  # 自测里任何地方读 .env 都会报错（make_client 的测试临时换成假的 env）

CHECKS = []


def check(cond, msg):
    CHECKS.append(msg)
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------- 假客户端
USER_RE = re.compile(r'目标概念：(.*)\n逻辑词：(.*)\n上一句：(.*)\n目标句：(.*)\n下一句：(.*)')


def parse_user_full(user):
    """User 文本 →（目标词, 逻辑词列表的文字, 上一句, 目标句, 下一句）。"""
    mt = USER_RE.fullmatch(user.strip())
    assert mt, user
    return mt.groups()


def parse_user(user):
    """User 文本 →（目标词, 逻辑词列表的文字, 目标句）（假客户端按目标词和目标句查脚本）。"""
    t, lws, _, s, _ = parse_user_full(user)
    return t, lws, s


class FakeClient:
    """按 (目标词, 句子) 查脚本给回复；脚本里的值是一个列表，第 k 次提问用第 k 项（不够时用最后一项）。
    项可以是 list / dict（自动转 JSON）、str（原样）、('length', 内容)（finish=length）、Exception（抛出）。没有脚本的：default(...)
    或 []。delay：每次请求停这么多秒（测并发）；记下同时在途的最大数 peak。"""

    def __init__(self, script=None, default=None, delay=0.0):
        self.body = {'model': 'fake', 'temperature': 0.2, 'reasoning_effort': 'low'}
        self.http_retries = self.timeouts = 0
        self.script, self.default, self.delay = script or {}, default, delay
        self.n, self.seen, self.users = 0, {}, []
        self.lock, self.now, self.peak = threading.Lock(), 0, 0

    def chat(self, system, user):
        with self.lock:
            self.n += 1
            self.users.append(user)
            self.now += 1
            self.peak = max(self.peak, self.now)
            target, lws, sentence = parse_user(user)
            k = (target, sentence)
            i = self.seen.get(k, 0)
            self.seen[k] = i + 1
        try:
            if self.delay:
                time.sleep(self.delay)
            seq = self.script.get(k)
            if seq is None:
                item = self.default(target, lws, sentence) if self.default else []
            else:
                item = seq[min(i, len(seq) - 1)]
            usage = {'prompt_tokens': len(system) + len(user), 'completion_tokens': 10,
                     'completion_tokens_details': {'reasoning_tokens': 7}}
            if isinstance(item, Exception):
                if isinstance(item, src.llm.FatalAPIError):
                    src.llm.STOP.set()  # 同真客户端：致命错误置位 STOP
                raise item
            if isinstance(item, tuple):
                return item[1], 'length', usage
            return (item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)), 'stop', usage
        finally:
            with self.lock:
                self.now -= 1


FIXED_LOGIC = '''# 自测用的固定清单（一行一个词；# 开头是注释；- 开头是屏蔽写法）
导致
致使
使得
促使
带动
拉动
推动
驱动
带来
助推
助力
促进
提振
拖累
支撑

由于
因为
受益于
得益于
受益
归因于
归功于
源于
源自
主要系
主要因
主因
主要受
所致
原因在于
原因是
  影响

因此
从而
因而
所以
进而
带动
-来源于
-影响力
'''
# 故意保留互相包含的词（毛利/毛利率、利润/净利润/净利、EBIT/EBITDA），以测最长匹配的代码；[大类名] 行分大类
FIXED_SEEDS = '''# 自测用的固定种子词清单
[收入]
收入

[成本与毛利]
成本
毛利
毛利率

[盈利与业绩]
利润
净利润
净利

[回报]
EBIT
EBITDA
ROE
'''
# 和 2026-11-30 用户定的真实清单相同内容的固定副本（测新清单下的长词盖短词；以后改真实清单不会让这些检查失败）
FIXED_SEEDS_17 = '''[收入]
收入
营收
销售额
营业额

[成本与毛利]
成本
毛利
毛利润

[费用]
费用
费率

[盈利与业绩]
利润
净利
净利润
业绩
盈利
亏损
扭亏
减亏
'''
CATS_17 = {'收入': ['收入', '营收', '销售额', '营业额'], '成本与毛利': ['成本', '毛利', '毛利润'], '费用': ['费用', '费率'],
           '盈利与业绩': ['利润', '净利', '净利润', '业绩', '盈利', '亏损', '扭亏', '减亏']}
# 2026-11-30 用户又加第五类“公司估值”后的真实清单的固定副本（测 PE、PB 的英文词规则）
FIXED_SEEDS_25 = FIXED_SEEDS_17 + '''
[公司估值]
估值
市盈率
市净率
PE
PB
目标价
市值
股价
'''
CATS_25 = {**CATS_17, '公司估值': ['估值', '市盈率', '市净率', 'PE', 'PB', '目标价', '市值', '股价']}
FIXED = {}


def fixed_rules(tmp, logic=FIXED_LOGIC, seeds=FIXED_SEEDS, tag=''):
    lp, sp = Path(tmp) / f'logic_selftest{tag}.txt', Path(tmp) / f'seeds_selftest{tag}.txt'
    lp.write_text(logic, encoding='utf-8')
    sp.write_text(seeds, encoding='utf-8')
    return m.Rules(logic_file=lp, seeds_file=sp)


# ---------------------------------------------------------------- 1. 清单格式、匹配、提示词、解析、版本参数
def test_real_list_format():
    words, blocks, empty = [], [], []
    for i, line in enumerate(m.LOGIC_FILE.read_text(encoding='utf-8').splitlines(), 1):
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        if s.startswith('-'):
            (blocks if m.squash(s[1:]) else empty).append((i, m.squash(s[1:])))
        else:
            (words if m.squash(s) else empty).append((i, m.squash(s)))
    check(words and not empty, f'真实清单 logic_words.txt：有逻辑词（{len(words)} 个）、没有空词')
    dup = sorted({w for _, w in words if sum(1 for _, x in words if x == w) > 1})
    dupb = sorted({b for _, b in blocks if sum(1 for _, x in blocks if x == b) > 1})
    check(not dup and not dupb, f'真实清单：没有重复的逻辑词和屏蔽写法（重复：{dup + dupb or "无"}）')
    check(not ({b for _, b in blocks} & {w for _, w in words}), '真实清单：屏蔽写法不与清单词完全相同')
    W, B = m.read_logic_words(m.LOGIC_FILE)
    check(W == [w for _, w in words] and B == [b for _, b in blocks], '真实清单：程序读入的词和屏蔽写法与文件逐行一致')
    raw = [line.strip() for line in m.SEEDS_FILE.read_text(encoding='utf-8').splitlines()]
    body = [x for x in raw if x and not x.startswith('#')]
    keys = [m.squash(x).casefold() for x in body if not m.CATEGORY_RE.fullmatch(x)]
    cats = m.read_seed_categories()
    check(list(cats) == ['收入', '成本与毛利', '费用', '盈利与业绩', '公司估值'] and cats == CATS_25 and len(keys) == 25
          and m.CATEGORY_RE.fullmatch(body[0]),
          '真实种子词清单：五大类（收入、成本与毛利、费用、盈利与业绩、公司估值，按这个顺序）25 个词，词和顺序同用户定的清单，'
          '第一行内容是大类')
    check(keys and all(keys) and len(set(keys)) == len(keys), f'真实种子词清单：有词（{len(keys)} 个）、没有空词、没有重复')
    contain = sorted((a, b) for a in keys for b in keys if a != b and a in b and (a, b) != ('ebit', 'ebitda'))
    check(contain == [('净利', '净利润'), ('利润', '净利润'), ('利润', '毛利润'), ('毛利', '毛利润')],
          f'真实种子词清单：互相包含的只有净利润、毛利润这两个例外带来的四对（{contain}）')
    rules = m.Rules()
    check([s.casefold() for s in rules.seeds] == keys and rules.logic_words == W and rules.change,
          '真实清单：Rules 读入的种子词（顺序同文件）、逻辑词与文件一致，削词尾清单非空')
    check(rules.seed_categories == cats and all(rules.seed_category[w] == c for c, ws in cats.items() for w in ws)
          and len(rules.seed_category) == 25 and set(rules.seed_category) == rules.seed_names,
          'Rules.seed_category：每个种子词 → 它的大类')
    check(set(rules.texts) == {'prompt', 'seeds', 'logic', 'change'} and all(rules.texts.values()), 'Rules 记下四个文件的全文（进存档指纹）')


def test_seed_categories(tmp):
    """种子词清单的大类：格式检查、read_seed_categories、新清单（固定副本）下的长词盖短词、种子词写法、nodes 的 category 列。"""
    tmp = Path(tmp)

    def cats_of(text, tag):
        p = tmp / f'seedcat_{tag}.txt'
        p.write_text(text, encoding='utf-8')
        return m.read_seed_categories(p)
    check(cats_of(FIXED_SEEDS_17, 'ok') == CATS_17 and list(cats_of(FIXED_SEEDS_17, 'ok')) == list(CATS_17)
          and cats_of('# 注释\n[甲]\n收 入\n“ROE”\n[乙]\n#x\nEBIT\n', 'sq') == {'甲': ['收入', 'ROE'], '乙': ['EBIT']},
          'read_seed_categories：按文件顺序返回 {大类: [词]}，词是 squash 之后的写法，注释和空行跳过')
    bad = {'nocat': '收入\n[甲]\n成本\n', 'empty': '[]\n收入\n', 'dupcat': '[甲]\n收入\n[甲]\n成本\n',
           'dupword': '[甲]\n收入\n[乙]\n收入\n', 'dupcase': '[甲]\nROE\n[乙]\nroe\n', 'emptycat': '[甲]\n[乙]\n收入\n', 'none': '# 空\n'}
    res = {k: raises_exit(lambda v=v, k=k: cats_of(v, k)) for k, v in bad.items()}
    check(all(res.values()), f'种子词清单格式检查：第一个词前没有大类、大类名为空、大类名重复、同一个词出现两次（含只差英文大小写）、'
                             f'大类下面没有词、没有词，都报错退出（{res}）')
    sp = tmp / 'seedcat_bad_rules.txt'
    sp.write_text('收入\n', encoding='utf-8')
    check(raises_exit(lambda: m.Rules(seeds_file=sp)), 'Rules 读到格式不对的种子词清单时报错退出')

    # 新清单（固定副本）下的长词盖短词：只看第 0 层问哪些目标词
    r17 = fixed_rules(tmp, seeds=FIXED_SEEDS_17, tag='_17')
    check(r17.seeds == [w for ws in CATS_17.values() for w in ws] and r17.seed_category['毛利润'] == '成本与毛利'
          and r17.seed_category['扭亏'] == '盈利与业绩', '固定副本：Rules.seeds 按文件顺序，seed_category 对')

    def asked(text):
        d = m.Doc('S17', [(1, 1, 1, text)], r17)
        return sorted(t['target'] for t in m.layer0(d)[0])
    cases = [('受益于需求回暖，公司净利润增长。', ['净利润']), ('受益于价格上涨，毛利润提升。', ['毛利润']),
             ('受益于降本，归母净利增长。', ['净利']), ('受益于降本，净利润率提升。', ['净利润']),
             ('受益于新品放量，公司扭亏为盈。', ['扭亏']), ('受益于降本，净利润增长，利润总额也提升。', sorted(['净利润', '利润'])),
             ('受益于补贴，亏损收窄、减亏明显。', sorted(['亏损', '减亏']))]
    got = [(t, asked(t)) for t, _ in cases]
    check(all(g == want for (_, g), (_, want) in zip(got, cases)),
          '新清单下长词盖短词：只有净利润 → 只问净利润（不问净利、利润）；毛利润 → 只问毛利润；归母净利 → 问净利；净利润率 → 只问净利润；'
          f'扭亏为盈 → 问扭亏；同一句有净利润和单独的利润 → 两个都问；亏损、减亏各问（实际：{got}）')

    # 第五类“公司估值”（固定副本 FIXED_SEEDS_25）：PE、PB 按英文词规则（不分大小写、两侧不能紧挨英文字母）
    r25 = fixed_rules(tmp, seeds=FIXED_SEEDS_25, tag='_25')
    check(r25.seed_categories == CATS_25 and r25.seed_category['PE'] == r25.seed_category['估值'] == '公司估值',
          '固定副本（五大类 25 个词）：PE、估值 等属于公司估值')

    def seeds_in(text):
        return sorted({o[2] for o in m.Doc('S25', [(1, 1, 1, text)], r25).match_seeds(m.squash(text))})
    pe_cases = [('给予25倍PE', ['PE']), ('动态pe为20倍', ['PE']), ('ＰＥ约15倍', ['PE']), ('PEG约1.2X', []), ('PET膜放量', []),
                ('1xPB', []), ('对应2025年1.2倍PB', ['PB']), ('PE估值法', sorted(['PE', '估值'])),
                ('市盈率(PE)处于低位', sorted(['PE', '市盈率'])), ('上调目标价，市值有望提升，股价', sorted(['目标价', '市值', '股价']))]
    got = [(t, seeds_in(t)) for t, _ in pe_cases]
    check(all(g == want for (_, g), (_, want) in zip(got, pe_cases)),
          '公司估值类的匹配：“给予25倍PE”、小写 pe、全角ＰＥ 都匹配 PE；“PEG约1.2X”“PET膜”不匹配 PE（两侧紧挨英文字母）；'
          '“1xPB”的 x 是英文字母，按现有规则不匹配 PB；“PE估值法”PE 和估值都匹配；“市盈率(PE)”两个都匹配；'
          f'目标价、市值、股价各自匹配（实际：{got}）')
    d25 = m.Doc('S25B', rows_of([(1, 1, '受益于需求回暖，给予25倍PE。'), (1, 2, '受益于新品，PEG约1.2X。'),
                                 (1, 3, '受益于PE估值法，上调目标价。')]), r25)
    asked25 = [(t['target'], t['sid']) for t in m.layer0(d25)[0]]
    check(asked25 == [('估值', 3), ('PE', 1), ('PE', 3), ('目标价', 3)],
          f'公司估值类的提问（第 0 层，按清单顺序）：25倍PE 问 PE；PEG 那句不问 PE；PE估值法那句 PE 和估值都问（实际：{asked25}）')
    check(seeds_in('上市公司评估值较高') == ['估值'],
          '已知局限（现状）：字符串匹配下“评估值”里会匹配到“估值”（中文词不看两侧的字，没有为它改规则）')

    # 因素名等于新词（削词尾后）时用种子词写法、是种子词节点
    d = m.Doc('S17B', [(1, 1, 1, '受益于降本，净利润增长带动收入提升。')], r17)

    def fake(tasks):
        return [{'result': ['净利润增长'] if t['target'] == '收入' else [], 'reply_is_object': False, 'failed': False} for t in tasks]
    rr = m.expand(d, CAP, fake)
    e = [(x['cause'], x['effect'], x['factor']) for x in rr['edges']]
    check(e == [('净利润', '收入', '净利润增长')] and rr['nodes']['净利润']['is_seed'] and rr['nodes']['净利润']['layer'] == 0,
          '因素“净利润增长”削词尾后等于种子词“净利润”：边记成 净利润 → 收入，净利润是种子词节点')

    # nodes.parquet 的 category 列（固定清单 FIXED_SEEDS 的大类）
    rules = fixed_rules(tmp, tag='_cat')
    lib = tmp / 'seedcat_lib'
    run(lib, FakeClient(default=generic_default), rules=rules)
    nd = pd.read_parquet(lib / 'data' / 'nodes.parquet')
    cols = list(nd.columns)
    check(cols.index('category') == cols.index('is_seed') + 1 and nd.is_seed.any() and (~nd.is_seed).any()
          and all(c == (rules.seed_category[n] if s else '') for n, s, c in zip(nd.node, nd.is_seed, nd.category))
          and set(nd.category[nd.is_seed]) <= set(rules.seed_categories),
          f'nodes.parquet 的 category 列在 is_seed 后面：种子词节点填大类（{sorted(set(nd.category[nd.is_seed]))}），其余为空字符串')
    arch = json.loads(next((lib / 'cache' / 'reports').glob('*.json')).read_text(encoding='utf-8'))
    check(all('category' not in n for n in arch['result']['nodes']), '大类不存进存档（写输出时按当前清单现算）')


def test_match():
    W, B = m.read_logic_words(FIXED['logic'])
    check('受益' in W and '受益于' in W and '来源于' in B and '影响力' in B and '来源于' not in W and '影响' in W
          and W.count('带动') == 1 and len(W) == 37, '读逻辑词清单：普通行、屏蔽写法、注释、去行首空白、重复的词去重')
    r = m.match_logic(m.squash('公司收入来源于华东，品牌影响力强'), W, B)
    check(r['words'] == [] and len(r['blocked']) == 2, '屏蔽写法盖住的出现不算（来源于、影响力）')
    r = m.match_logic(m.squash('受益于需求回暖，收入增长；收入源于华东'), W, B)
    check(r['words'] == ['受益于', '源于'] and [(o[2], p[2]) for o, p in r['covered']] == [('受益', '受益于')],
          '被更长逻辑词盖住的只算长的；不在屏蔽写法里的“源于”算')
    r = m.match_logic(m.squash('主要因为渠道扩张'), W, B)
    check(r['words'] == ['主要因', '因为'] and len(r['partial_overlaps']) == 1, '部分重叠（主要因×因为）两个都算，并记下')
    r = m.match_logic(m.squash('带动 收入，进而带动利润，影响因此'), W, B)
    check(r['words'] == ['带动', '进而', '影响', '因此'] and sum(1 for o in r['occ'] if o[2] == '带动') == 2,
          '去重（带动出现两次只列一次）、按第一次出现的位置排序；squash 去空白后匹配')
    check(m.match_logic(m.squash('收入受益明显'), W, B)['words'] == ['受益'], '“受益”单独出现时算')
    r = m.match_logic('甲乙丙丁', ['乙丙', '甲乙丙'], ['甲乙丙丁'])
    check(r['words'] == [] and len(r['blocked']) == 2 and r['covered'] == [], '屏蔽优先于被盖住')
    r = m.match_logic('甲乙丙', ['乙丙', '甲乙丙'], ['甲乙'])
    check(r['words'] == ['甲乙丙'] and len(r['covered']) == 1 and r['covered_by_blocked'] == 0, '屏蔽写法只盖住一部分时不算屏蔽')
    r = m.match_logic('甲乙丙丁', ['甲乙', '乙丙', '丙丁', '乙丙丁'], [])
    check(r['words'] == ['甲乙', '乙丙丁'] and len(r['partial_overlaps']) == 1 and [(o[2], p[2]) for o, p in r['covered']]
          == [('乙丙', '乙丙丁'), ('丙丁', '乙丙丁')], '自造的互相重叠的清单：被盖住的去掉，部分重叠的都留下')
    r = m.match_logic('甲乙丙', ['乙丙', '甲乙丙'], ['乙丙'])
    check(r['words'] == ['甲乙丙'] and r['covered_by_blocked'] == 0 and len(r['blocked']) == 1, '屏蔽写法盖住短词的出现、长词照算')

    p = m.read_prompt(m.PROMPT_FILE)
    check(set(re.findall(r'\{\w+\}', p['User'])) == {'{target}', '{logic_words}', '{prev}', '{sentence}', '{next}'},
          'prompts/extract.md 通过占位符检查（恰好 {target}、{logic_words}、{prev}、{sentence}、{next}）')
    check(p['User'] == '目标概念：{target}\n逻辑词：{logic_words}\n上一句：{prev}\n目标句：{sentence}\n下一句：{next}',
          'prompts/extract.md 的 User 模板是五行：目标概念、逻辑词、上一句、目标句、下一句')

    def rejects(user):
        try:
            m.check_prompt({'System': 's', 'User': user}, 'x')
        except SystemExit:
            return True
        return False
    ok5 = '目标概念：{target}\n逻辑词：{logic_words}\n上一句：{prev}\n目标句：{sentence}\n下一句：{next}'
    check(not rejects(ok5), '提示词检查：五个占位符都有、只含 {logic_words} 时不会被当成 {logic_word}')
    check(rejects('{target} {sentence} {logic_word} {prev} {next}') and rejects(ok5 + '{logic_word}'),
          '提示词检查：用旧的单数 {logic_word}、或单复数都有，报错')
    check(rejects('{target} {logic_words} {prev} {next}') and rejects('{logic_words} {prev} {sentence} {next}')
          and rejects(ok5 + '{window}'), '提示词检查：缺 {sentence}、缺 {target}、含未知占位符都报错')
    check(rejects('{target} {logic_words} {sentence} {next}') and rejects('{target} {logic_words} {prev} {sentence}')
          and rejects('目标概念：{target}\n逻辑词：{logic_words}\n句子：{sentence}'),
          '提示词检查：缺 {prev}、缺 {next}（含原来只发目标句的三行模板）都报错')
    try:
        m.check_prompt({'System': 's'}, 'x')
        ok = False
    except SystemExit:
        ok = True
    check(ok, '提示词检查：缺 ## User 报错')

    P = m.parse_factor_array
    check(P('[]') == ([], False) and P('["客座率","油价"]') == (['客座率', '油价'], False), '解析：[] 和正常数组')
    check(P('```json\n["a"]\n```') == (['a'], False) and P('好的，结果如下：["a", "b"]。') == (['a', 'b'], False)
          and P('<think>先想想 [x]</think>["a"]') == (['a'], False), '解析：容忍代码块标记、前后说明文字、<think>')
    check(P('{"factors": ["a"]}') == (['a'], True) and P('说明：{"factors": []}') == ([], True), '解析：回复是对象时取 factors，并标出')
    check(P('[1, "a", null]') == ([1, 'a', None], False), '解析：数组里的非字符串元素原样交给核对')
    bad = 0
    for s in ('["a"', '这不是 JSON', '"abc"', '{"items": []}', '{"factors": "a"}', '', '[1, 2'):
        try:
            P(s)
        except ValueError:
            bad += 1
    check(bad == 7, '解析：不完整数组、非法 JSON、字符串、没有 factors 数组的对象、空回复都抛错（会再问）')


def test_params():
    check((TEMPERATURE, CAP, STREAM_IDLE, DEPTH, CONTEXT, CONTEXT_MAX_CHARS) == (0, 3000, 90, 1, 1, 600)
          and not hasattr(PKG, 'MODEL') and not hasattr(PKG, 'REASONING_EFFORT')
          and not hasattr(X, 'MODEL') and not hasattr(X, 'REASONING_EFFORT'),
          '版本参数：温度 0、上限 3000、卡住 90 秒重发、深度 1、上下文前后各 1 句、每句最多 600 字；包里不再写死 MODEL、REASONING_EFFORT')
    check(PKG.WORKERS == 100 and PKG.default_workers({'CONCURRENCY': '200'}) == 200 and PKG.default_workers({}) == 100
          and PKG.default_workers({'CONCURRENCY': ''}) == 100 and PKG.default_workers({'CONCURRENCY': ' 7 '}) == 7
          and raises_exit(lambda: PKG.default_workers({'CONCURRENCY': 'abc'})) and raises_exit(lambda: PKG.default_workers({'CONCURRENCY': '0'}))
          and inspect.signature(X.main).parameters['workers'].default is None
          and inspect.signature(X.run_reports).parameters['workers'].default is None,
          'default_workers：.env 有 CONCURRENCY 时用它（200），没有或为空时 WORKERS = 100，不是正整数时报错；main、run_reports 的 workers 默认 None（取它）')
    check(X.env_model({'MODEL': 'glm-x', 'REASONING_EFFORT': 'low'}) == ('glm-x', 'low') and X.env_model({'MODEL': 'glm-x'}) == ('glm-x', '')
          and X.env_model({'MODEL': 'glm-x', 'REASONING_EFFORT': ''}) == ('glm-x', '') and raises_exit(lambda: X.env_model({}))
          and raises_exit(lambda: X.env_model({'MODEL': ' '})),
          'env_model：模型名、思考强度取自 .env 的 MODEL、REASONING_EFFORT（为空或没有时按空字符串），缺 MODEL 报错')
    check(inspect.signature(X.main).parameters['depth'].default == DEPTH
          and inspect.signature(X.run_reports).parameters['depth'].default == DEPTH
          and inspect.signature(m.expand).parameters['depth'].default is None,
          'main、run_reports 的 depth 默认取版本的 DEPTH；expand 的 depth 默认 None（不限）')
    check(MAX_FAILED_CALLS == 3 and inspect.signature(X.main).parameters['retry_failed'].default is False
          and inspect.signature(X.run_reports).parameters['retry_failed'].default is False,
          '运行参数 MAX_FAILED_CALLS = 3；main、run_reports 的 retry_failed 默认不重试')
    check(src.llm.STREAM_IDLE == 300, 'src/llm.py 的模块常量 STREAM_IDLE 仍是 300')
    fake_env = {'API_KEY': 'k', 'BASE_URL': 'http://127.0.0.1:9/v1', 'MODEL': 'other-model', 'REASONING_EFFORT': 'low',
                'TEMPERATURE': '0.7'}
    plain = src.llm.LLMClient(dict(fake_env))
    check(plain.stream_idle == src.llm.STREAM_IDLE and plain.body['model'] == 'other-model'
          and plain.body['reasoning_effort'] == 'low' and plain.body['temperature'] == 0.7,
          'LLMClient 默认行为不变：stream_idle 等于 STREAM_IDLE，模型等取 env')
    old = X.load_env
    X.load_env = lambda: dict(fake_env)
    try:
        c = X.make_client()
    finally:
        X.load_env = old
    c2 = X.make_client(dict(fake_env, REASONING_EFFORT=''))
    check(c.body['model'] == 'other-model' and c.body['reasoning_effort'] == 'low' and c.body['temperature'] == 0
          and c.stream_idle == STREAM_IDLE and fake_env['TEMPERATURE'] == '0.7'
          and c2.body['model'] == 'other-model' and 'reasoning_effort' not in c2.body and c2.body['temperature'] == 0,
          'make_client：模型名、思考强度取自 .env（思考强度为空时不传），温度用版本的 0 覆盖（只改内存里的副本），stream_idle 设成 90')

    def lines(n, gap):
        for _ in range(n):
            time.sleep(gap)
            yield b': keepalive\n'
        yield b'data: [DONE]\n'
    try:
        src.llm.read_stream(lines(3, 0.05), 0.01)
        raised = ''
    except src.llm.StreamError as e:
        raised = str(e)
    check('0.01 秒没有新内容' in raised, 'read_stream：按传入的 idle 判断卡住（只有保活行、超过 idle 秒就断开）')
    ok = src.llm.read_stream(iter([b'data: {"choices":[{"delta":{"content":"[]"},"finish_reason":"stop"}]}\n', b'data: [DONE]\n']))
    check(ok[0] == '[]' and ok[1] == 'stop', 'read_stream：不传 idle 时照旧（用 STREAM_IDLE）')


# ---------------------------------------------------------------- 2. 自造研报
SENTS = [  # (段落, 段内句号, 文字)
    (1, 1, '受益于客座率回升和油价回落，公司收入快速增长。'),
    (1, 2, '渠道改革带动销量增长，销量增长进而拉动收入。'),
    (2, 1, '销量提升主要因为渠道扩张。'),
    (2, 2, '公司收入来源于华东地区。'),
    (2, 3, '品牌影响力持续提升，因此净利润提高。'),
    (3, 1, '毛利率保持稳定。'),
    (3, 2, '渠道扩张推动净利润增长。'),
    (3, 3, 'ROE提升使得估值修复。'),
    (4, 1, '成本下降导致净利润改善。'),
    (4, 2, '公司roe提升带动收入增长，“收入”增速快。'),
    (4, 3, '由于  渠道扩张，销量  提升。'),
    (5, 1, '收入受益明显。'),
    (5, 2, '渠道扩张带动门店扩张，渠道扩张也带动客流。'),
]


def rows_of(sents):
    return [(i + 1, p, k, t) for i, (p, k, t) in enumerate(sents)]


def synth_doc(rules, sents=SENTS):
    return m.Doc('SELFTEST', rows_of(sents), rules)


def S(doc, sid):
    return doc.sent(sid)['show']


def script_run(doc):
    s = lambda t, sid: (t, S(doc, sid))
    return {
        s('收入', 1): [['客座率回升', '油价', '收入', '油', '', '华东地区', 5, '客座率']],  # 重复、等于目标词、少于 2 字、空串、不在句中、非字符串
        s('收入', 2): [['销量增长']],
        s('收入', 10): [{'factors': ['roe提升']}],  # 回复是对象
        s('收入', 12): ['{"items": []}', []],  # 不是数组的对象 → 再问
        s('成本', 9): ['这不是 JSON', ('length', '["成本下'), '[]'],  # 非法 JSON → 截断 → 合法
        s('净利润', 5): ['```json\n["品牌影响力"]\n```'],
        s('净利润', 7): ['好的，结果如下：[] 。'],
        s('净利润', 9): [['成本下降', '利润', '成本']],  # 削词尾后重复
        s('ROE', 8): ['["ROE提升"'],  # 不完整数组，三次都不行 → 失败调用
        s('客座率', 1): [['华东地区']],  # 回复非空但没有因素通过
        s('销量增长', 2): [['渠道改革', '收入']],
        s('品牌影响力', 5): [[]],
        s('渠道改革', 2): [RuntimeError('接口连续 6 次没有成功（假）')],
    }


def new_ctx(out, rules, client, workers=4, model=TEST_MODEL, effort=TEST_EFFORT):
    out = X.DagOut(out).make()
    return X.Ctx(out, workers, rules, client, model, effort)


def plain_call_many(ctx):
    """不因失败抛出的 call_many（同 r8：失败的调用记下、照样往下展开），用来对照 r8 的行为。"""
    return lambda tasks: [ctx.call(t) for t in tasks]


def test_synthetic(tmp, rules):
    doc = synth_doc(rules)
    check(doc.sent(4)['lw'] == [] and doc.sent(6)['lw'] == [] and doc.sent(3)['lw'] == ['主要因', '因为']
          and doc.sent(2)['lw'] == ['带动', '进而', '拉动'] and doc.sent(13)['lw'] == ['带动'], '自造研报的逻辑词')
    check(doc.sent(11)['show'] == '由于 渠道扩张，销量 提升。', '目标句连续空白压成一个空格')
    check(doc.seeds == ['收入', '成本', '毛利', '毛利率', '利润', '净利润', '净利', 'EBIT', 'EBITDA', 'ROE'], '读自测固定种子词清单')
    check(doc.seed_sents.get('利润', []) == [] and doc.seed_sents.get('毛利', []) == [] and doc.seed_sents['ROE'] == [8, 10]
          and doc.seed_sents['净利润'] == [5, 7, 9], '种子词最长匹配（利润、净利被净利润盖住，毛利被毛利率盖住；ROE 不分大小写）')
    occ = lambda s: [o[2] for o in doc.match_seeds(m.squash(s))]
    check(occ('净利润和毛利率提升，利润改善') == ['净利润', '毛利率', '利润'], '最长匹配：被更长种子词盖住的不算，单独出现的短词照算')
    check(occ('EBITDA增长，ebit率提高') == ['EBITDA', 'EBIT'] and occ('xEBIT、EBITx、ROEs') == [] and occ('roe与Roe') == ['ROE', 'ROE'],
          '英文种子词不分大小写、不能紧挨字母（EBIT 匹配不到 EBITDA，xEBIT、ROEs 不算）')
    try:
        m.Doc('BAD', [(1, 1, 1, '甲。'), (3, 1, 2, '乙。')], rules)
        bad = False
    except ValueError:
        bad = True
    check(bad and m.Doc('EMPTY', [], rules).sents == [], 'sent_id 不连续时报错；0 句的研报可以建 Doc')

    t = m.make_task(doc, 0, '收入', True, 2)
    check(parse_user(m.fill_user(rules.prompt, t)) == ('收入', '带动、进而、拉动', S(doc, 2)),
          '填 User：目标概念、逻辑词（按首次出现顺序、顿号连接）、句子')
    check(parse_user(m.fill_user(rules.prompt, m.make_task(doc, 0, '渠道扩张', False, 3)))[1] == '主要因、因为'
          and parse_user(m.fill_user(rules.prompt, m.make_task(doc, 0, '渠道扩张', False, 13)))[1] == '带动',
          '部分重叠的两个逻辑词都列出；同一逻辑词出现两次只列一次')
    l0, nolw = m.layer0(doc)
    check([(x['target'], x['sid']) for x in l0] == [('收入', 1), ('收入', 2), ('收入', 10), ('收入', 12), ('成本', 9),
                                                     ('净利润', 5), ('净利润', 7), ('净利润', 9), ('ROE', 8), ('ROE', 10)]
          and nolw == ['毛利率'], '第 0 层：10 次调用（收入 2 号句三个逻辑词也只一次），按种子词清单和句子顺序；毛利率无句可问')

    out = Path(tmp) / 'synthetic'
    client = FakeClient(script_run(doc))
    ctx = new_ctx(out, rules, client)
    try:
        check(client.body['temperature'] == 0, 'Ctx：请求体的温度设成 0')
        r1 = m.expand(doc, CAP, plain_call_many(ctx))
    finally:
        ctx.close()
    calls = {(c['task']['target'], c['task']['sid']): c for c in r1['calls']}
    check(len(calls) == len(r1['calls']) == 14, '共 14 次调用（第 0 层 10、第 1 层 3、第 2 层 1），没有重复的（目标词, 句子）')
    u2 = [parse_user(u) for u in client.users if parse_user(u)[0] == '收入' and parse_user(u)[2] == S(doc, 2)]
    check(u2 == [('收入', '带动、进而、拉动', S(doc, 2))], '收入 × 2 号句：模型只收到一次提问，带全部三个逻辑词')
    a = calls[('成本', 9)]['rec']['attempts']
    check(len(a) == 3 and 'parse_error' in a[0] and a[1]['finish'] == 'length' and 'parse_error' in a[1]
          and not calls[('成本', 9)]['rec']['failed'] and calls[('成本', 9)]['rec']['result'] == [], '非法 JSON → 截断 → 第三次合法')
    a = calls[('收入', 12)]['rec']['attempts']
    check(len(a) == 2 and 'parse_error' in a[0] and calls[('收入', 12)]['rec']['result'] == [], '回复是没有 factors 数组的对象：再问')
    f = calls[('ROE', 8)]['rec']
    check(f['failed'] and len(f['attempts']) == 3 and all(x.get('parse_error') for x in f['attempts']), '不完整数组：三次都不合法，记失败调用')
    e = calls[('渠道改革', 2)]['rec']
    check(e['failed'] and len(e['attempts']) == 1 and e['attempts'][0]['error'], '接口报错：不重问，记失败')
    o = calls[('收入', 10)]['rec']
    check(o['reply_is_object'] and len(o['attempts']) == 1 and o['result'] == ['roe提升'], '回复是对象：取数组、标出、不重问')
    check(calls[('净利润', 5)]['rec']['result'] == ['品牌影响力'] and calls[('净利润', 7)]['rec']['result'] == [], '代码块、前后说明文字都能取出数组')

    rj = pd.DataFrame(r1['rejected'])
    reasons = lambda t, sid: sorted(rj[(rj.target == t) & (rj.sid == sid)]['reason'])
    check(reasons('收入', 1) == sorted([m.R_SELF, m.R_SHORT, m.R_EMPTY, m.R_NOT_IN_SENT, m.R_FACTOR_NOT_STR, m.R_DUP]),
          '因素：等于目标词、少于 2 字、规范化后为空、不在句中、不是字符串、重复，各记一条')
    check(reasons('净利润', 9) == [m.R_DUP], '削词尾后重复只记一次')
    check(reasons('客座率', 1) == [m.R_NOT_IN_SENT] and not calls[('客座率', 1)]['good'], '回复非空但因素不在句中：没有边')
    check([g['name'] for g in calls[('收入', 1)]['good']] == ['客座率', '油价'], '收入 × 1 号句：通过的是客座率（削词尾）、油价')
    evs = {(x['cause'], x['effect'], x['sid']) for x in r1['edges']}
    check(('销量增长', '收入', 2) in evs, '削词尾保护（销量增长 不削成 2 字的“销量”）')
    check(('ROE', '收入', 10) in evs, '因素等于种子词时用种子词写法（roe提升→roe→ROE）')
    check(('成本', '净利润', 9) in evs and ('利润', '净利润', 9) in evs, '种子词作为因素')
    eg = [x for x in r1['edges'] if x['cause'] == '销量增长' and x['effect'] == '收入'][0]
    check(eg['logic_words'] == ['带动', '进而', '拉动'] and eg['factor'] == '销量增长' and eg['sid'] == 2, '边证据带本句逻辑词列表、sent_id、原始 factor')

    nd = r1['nodes']
    check(nd['毛利率']['status'] == m.ST_NOLW and nd['毛利率']['layer'] == 0, '第 0 层种子词没有含逻辑词的句子：无句可问')
    check(nd['油价']['status'] == m.ST_SHORT, '非种子、≤2 字：未追溯')
    check(nd['利润']['status'] == m.ST_NOSENT, '种子词最长匹配后没有出现：无句可问')
    check(nd['客座率']['layer'] == 1 and nd['客座率']['status'] == m.ST_DONE and nd['渠道改革']['layer'] == 2, '广度优先，层数正确')
    pairs = {(x['cause'], x['effect']) for x in r1['edges']}
    check(('收入', '销量增长') in pairs and sum(1 for (a, b) in pairs if (b, a) in pairs) == 2, '成环的边照记')
    check(nd['收入']['status'] == m.ST_DONE and len(nd['收入']['calls']) == 4, '已展开的种子词不再展开（收入问 4 次 = 4 句）')
    ls = r1['layer_stats']
    check([x['pairs_with_target'] for x in ls] == [12, 3, 1] and [x['pairs_with_logic_word'] for x in ls] == [10, 3, 1]
          and [x['calls'] for x in ls] == [10, 3, 1], '各层：含目标词的对、含逻辑词的对、实际调用')
    ok = [c for c in r1['calls'] if not c['rec']['failed']]
    check(sum(1 for c in ok if not c['rec']['result']) == 5 and sum(1 for c in ok if c['rec']['reply_is_object']) == 1
          and sum(len(c['rec']['result']) for c in ok) == 17 and len(r1['edges']) == 9
          and sum(1 for c in ok if c['rec']['result'] and not c['good']) == 1
          and sum(1 for c in r1['calls'] if len(c['rec']['attempts']) > 1) == 3,
          '统计：未失败的 12 次里回复为空 5、回复是对象 1、回复里的因素 17、通过 9、回复非空但没有通过的 1、重问过的调用 3')
    check(sum(c['rec']['completion_tokens'] for c in r1['calls']) == 180 and ctx.n['requests'] == 19 and ctx.n['new'] == 14
          and ctx.n['failed'] == 2, 'token 和请求数：14 次调用共 19 次提问（接口报错的 1 次没有 token，输出 18 × 10）')

    cache_file = out / 'cache' / X.CACHE_NAME
    lines = cache_file.read_text(encoding='utf-8').splitlines()
    recs = [json.loads(x) for x in lines]
    need = {'key', 'target', 'sentence', 'logic_words', 'attempts', 'result', 'reply_is_object', 'prompt_tokens',
            'completion_tokens', 'reasoning_tokens', 'seconds'}
    check(len(lines) == 12 and all(need <= set(r) for r in recs) and all(not r['failed'] for r in recs)
          and all({'reply', 'finish', 'prompt_tokens', 'completion_tokens', 'seconds', 'error'} <= set(a) for r in recs for a in r['attempts']),
          '调用缓存：成功的 12 次各一行（失败的 2 次不写），记录带要求的各字段和每次尝试')
    check(next(r for r in recs if r['target'] == '收入' and r['logic_words'] == ['带动', '进而', '拉动'])['reasoning_tokens'] == 7,
          '调用缓存：思考 token 取 completion_tokens_details.reasoning_tokens')

    # 缓存：同样输入再跑全部命中；失败的重新提问
    n_before = client.n
    ctx2 = new_ctx(out, rules, client)
    try:
        rb = m.expand(doc, CAP, plain_call_many(ctx2))
        k1 = X.call_key(ctx2.sig, t)
        check(k1 in ctx2.cache.rows and k1 != X.call_key(ctx2.sig, {**t, 'logic_words': ['带动']})
              and k1 != X.call_key(ctx2.sig, {**t, 'logic_words': ['进而', '带动', '拉动']}), '缓存键随逻辑词列表（内容和顺序）不同而不同')
        check(k1 == X.call_key(ctx2.sig, {**t, 'layer': 3, 'is_seed': False}), '缓存键不含层数')
    finally:
        ctx2.close()
    hits = sum(c['rec']['cache_hit'] for c in rb['calls'])
    check(client.n - n_before == 3 + 1 and hits == len(rb['calls']) - 2, '重跑：成功的调用全部命中缓存，失败的（ROE/8 三次、渠道改革/2 一次）重新提问')
    check(X.call_sig(rules, TEST_MODEL, TEST_EFFORT) == src.llm.text_hash(rules.prompt['System'], rules.prompt['User'], TEST_MODEL,
                                                                          TEST_EFFORT, 'temperature=0'),
          '缓存键的公共部分 = 提示词（System、User 模板）、模型、思考强度（运行时给的）、温度（同 r8）')
    sigs = {X.call_sig(rules, mo, ef) for mo, ef in ((TEST_MODEL, TEST_EFFORT), ('other', TEST_EFFORT), (TEST_MODEL, 'high'), (TEST_MODEL, ''))}
    check(len(sigs) == 4 and len({X.call_key(s, t) for s in sigs}) == 4, '模型名或思考强度（含空字符串）不同 → 缓存键不同')

    # 上限（按调用次数计）
    ctx3 = new_ctx(Path(tmp) / 'synthetic_cap', rules, FakeClient(script_run(doc)))
    try:
        rc = m.expand(doc, 11, plain_call_many(ctx3))
    finally:
        ctx3.close()
    nc = rc['nodes']
    check(rc['cap_hit'] and rc['used'] == 11 and len(rc['calls']) == 11, '碰到上限：按调用次数截断（10 + 1）')
    check(nc['客座率']['status'] == m.ST_DONE and nc['销量增长']['status'] == m.ST_CAP and nc['销量增长']['unexpanded'] == [2]
          and nc['品牌影响力']['unexpanded'] == [5] and rc['unfinished'] == ['销量增长', '品牌影响力'], '上限截断：没问的句子记在节点上、概念记“上限未展开”')

    doc0 = synth_doc(rules, [SENTS[3], SENTS[5]])
    z = m.expand(doc0, CAP, lambda tasks: (_ for _ in ()).throw(AssertionError('不应调用')))
    check(z['used'] == 0 and z['calls'] == [] and z['layer_stats'][0]['pairs_with_target'] == 2, '第 0 层没有可问句子的研报：0 次调用')


# ---------------------------------------------------------------- 3. 整个流程
def generic_default(target, lws, sentence):
    """确定的假回复：一半的调用给出逻辑词后面的 2–5 个字（往回追能走几层）。"""
    sq = m.squash(sentence)
    h = int(hashlib.md5(f'{target}|{sentence}'.encode()).hexdigest(), 16)
    w = lws.split('、')[0]
    i = sq.find(w)
    if h % 2 == 0 and i >= 0:
        frag = sq[i + len(w): i + len(w) + 2 + h % 4] or sq[max(0, i - 4): i]
        return [frag]
    return []


CHAIN = {'收入': '销量增长', '销量增长': '渠道扩张', '渠道扩张': '加盟政策放开', '加盟政策放开': '监管松绑'}
DOC_D = [(1, 1, '需求回暖带动销量增长，因此收入提升。'), (1, 2, '销量增长主要因为渠道扩张。'),
         (2, 1, '渠道扩张得益于加盟政策放开。'), (2, 2, '加盟政策放开源于监管松绑。')]  # 收入←销量增长←渠道扩张←加盟政策放开←监管松绑


def chain_default(target, lws, sentence):
    """深度检查用的假回复：DOC_D 的句子只在 CHAIN 的下一环出现在句中时给出它（否则空数组），DOC_D 能追到第 4 层；
    别的句子同 generic_default。"""
    if sentence in {t for _, _, t in DOC_D}:
        nxt = CHAIN.get(target)
        return [nxt] if nxt and nxt in m.squash(sentence) else []
    return generic_default(target, lws, sentence)


def generic_rec(task, default=None):
    """不经过客户端、直接给出和 generic_default（或给定的假回复函数）相同结果的调用记录（只测 expand 时用）。"""
    return {'result': (default or generic_default)(task['target'], m.LW_SEP.join(task['logic_words']), task['sentence']),
            'reply_is_object': False, 'failed': False}


def generic_many(tasks):
    return [generic_rec(t) for t in tasks]


def chain_many(tasks):
    return [generic_rec(t, chain_default) for t in tasks]


def truncation_problems(rk, rN, k):
    """没碰到上限时，depth=k 的 expand 结果应当是 depth=None 的结果截到前 k 层：调用是 layer<k 的那些（同序、同回复），边证据和
    被拒记录是 layer<k 的那些，节点是 layer≤k 的那些且各项相同；不同的只有第 k 层被 None 展开过的节点（这里应是“超出深度、
    未追溯”、没有调用），pending 就是这些节点，pending_calls = None 在第 k 层的调用数。返回不一致之处（空 = 一致）。"""
    p = []
    if rN['cap_hit'] or rk['cap_hit']:
        p.append('碰到上限')
    sig = lambda c: (c['task']['layer'], c['task']['target'], c['task']['sid'], json.dumps(c['rec']['result'], ensure_ascii=False),
                     [g['name'] for g in c['good']], [b['reason'] for b in c['bad']])
    if [sig(c) for c in rk['calls']] != [sig(c) for c in rN['calls'] if c['task']['layer'] < k]:
        p.append('调用')
    if rk['edges'] != [e for e in rN['edges'] if e['layer'] < k]:
        p.append('边证据')
    if rk['rejected'] != [x for x in rN['rejected'] if x['layer'] < k]:
        p.append('被拒记录')
    nk, nN = rk['nodes'], rN['nodes']
    if list(nk) != [x for x, n in nN.items() if n['layer'] <= k]:
        p.append('节点集合或顺序')
    pend = [x for x, n in nN.items() if n['layer'] == k and n['status'] == m.ST_DONE]
    for x, a in nk.items():
        b = nN.get(x)
        if b is None:
            continue
        if any(a[f] != b[f] for f in ('layer', 'is_seed', 'sents', 'ask_sents', 'unexpanded')):
            p.append(f'节点 {x} 的属性')
        if x in pend:
            if a['status'] != m.ST_DEPTH or a['calls']:
                p.append(f'节点 {x} 应为超出深度、没有调用')
        elif a['status'] != b['status'] or a['calls'] != b['calls']:
            p.append(f'节点 {x} 的状态或调用')
    if rk['pending'] != pend or sum(1 for n in nk.values() if n['status'] == m.ST_DEPTH) != len(pend):
        p.append('pending')
    if rk['pending_calls'] != sum(1 for c in rN['calls'] if c['task']['layer'] == k):
        p.append('pending_calls')
    return p


DOC_A = SENTS
DOC_B = [(1, 1, '受益于渠道扩张和品牌力提升，公司收入持续增长。'), (1, 2, '原材料价格下降带动成本改善。'),
         (2, 1, '渠道扩张主要因为门店数量增加。'), (2, 2, '品牌力提升带动销量增长，因此净利润增长。'),
         (3, 1, '门店数量增加得益于加盟政策放开。')]
DOC_C = [(1, 1, '海外订单放量推动收入高增，进而带动利润改善。'), (1, 2, '海外订单放量源于产能释放。'),
         (2, 1, '产能释放受益于新工厂投产。'), (2, 2, '费用率下降使得净利润提升。')]
DEPTH_DOCS = (('RA0001', DOC_A), ('RB0002', DOC_B), ('RC0003', DOC_C), ('RD0004', DOC_D))  # 深度检查的整个流程用这四篇


def synth_reports(docs=(('RA0001', DOC_A), ('RB0002', DOC_B), ('RC0003', DOC_C))):
    return [X.Report(rid, {'company': f'公司{rid[:2]}', 'stock_code': f'00000{k}.SZ', 'date': '20240301', 'broker': '自测证券',
                           'title': '', 'report_type': '公司研究'}, rows_of(s)) for k, (rid, s) in enumerate(docs)]


def read_outputs(out, drop_hit=True):
    d = {n: pd.read_parquet(Path(out) / 'data' / f'{n}.parquet') for n in ('edges', 'nodes', 'calls', 'reports')}
    if drop_hit:
        d['calls'] = d['calls'].drop(columns=['cache_hit'])
    return d


def same_outputs(a, b):
    return all(a[k].equals(b[k]) for k in a)


def cache_lines(out):
    p = Path(out) / 'cache' / X.CACHE_NAME
    return len(p.read_text(encoding='utf-8').splitlines()) if p.exists() else 0


def run(out, client, reports=None, only=None, rules=None, workers=4, depth=None, model=TEST_MODEL, effort=TEST_EFFORT, **kw):
    """整个流程；默认不限深度（原有检查按 r8 的做法写的），深度的检查显式传 depth。模型名、思考强度传固定值（不读 .env）。"""
    reports = reports if reports is not None else synth_reports()
    only = only if only is not None else {r.rid for r in reports}
    return X.run_reports(Path(out), reports, only, workers=workers, rules=rules, client=client, depth=depth, model=model,
                         effort=effort, **kw)


def test_pipeline(tmp, rules):
    out = Path(tmp) / 'lib'
    c1 = FakeClient(default=generic_default)
    res = run(out, c1, rules=rules)
    o1 = read_outputs(out)
    full = read_outputs(out, drop_hit=False)
    lib = X.DagOut(out)
    check(res['finished'] == 3 and not res['failed'] and all((lib.reports / f'{rid}.json').exists() for rid in ('RA0001', 'RB0002', 'RC0003')),
          '整个流程：3 篇都做完、各写一份存档 cache/reports/<report_id>.json')
    check(list(o1['edges'].columns) == X.EDGE_COLS and list(o1['nodes'].columns) == X.NODE_COLS
          and list(full['calls'].columns) == X.CALL_COLS and list(o1['reports'].columns) == X.REPORT_COLS,
          '四张输出表的列（edges、nodes、calls、reports）')
    rep = o1['reports'].set_index('report_id')
    check(len(o1['edges']) > 0 and o1['calls'].layer.max() >= 1 and set(full['calls'].cache_hit) == {False}
          and rep.n_calls.sum() == len(o1['calls']) == c1.n == cache_lines(out) and rep.loc['RA0001', 'quarter'] == '2024Q1'
          and rep.n_sentences.tolist() == [len(DOC_A), len(DOC_B), len(DOC_C)],
          '输出：有边、往回追到第 1 层以上，调用数 = 请求数 = 缓存行数，cache_hit 全为假，研报表的句子数、季度')
    e = o1['edges']
    check(all(set(lw.split('、')) <= set(rules.logic_words) and all(w in m.squash(s) for w in lw.split('、'))
              for lw, s in zip(e.logic_words, e.sentence)) and (e.raw_factor.str.len() > 0).all(),
          'edges：本句逻辑词都来自清单、都在目标句里，带原始 factor')
    n = o1['nodes']
    ea = e[e.report_id == 'RA0001']
    na = n[n.report_id == 'RA0001'].set_index('node')
    pairs = set(zip(ea.cause, ea.effect))
    check(all(na.loc[x, 'n_out_edges'] == sum(1 for a, b in pairs if a == x) and na.loc[x, 'n_in_edges'] == sum(1 for a, b in pairs if b == x)
              for x in na.index) and rep.loc['RA0001', 'n_edges'] == len(pairs) and rep.loc['RA0001', 'n_nodes'] == len(na),
          'nodes：入边、出边按不同的 (cause, effect) 计；reports 的 n_edges、n_nodes 对得上')
    log1 = lib.log.read_text(encoding='utf-8')
    check('已做完 3/3 篇' in log1 and '命中缓存' in log1 and '墙钟用时' in log1 and '待抽 3 篇' in log1, '进度日志：开始的范围、每篇一行、结束的合计')

    # 再跑：全部读存档、0 次请求、输出相同
    c2 = FakeClient(default=lambda *a: (_ for _ in ()).throw(AssertionError('不应请求')))
    run(out, c2, rules=rules)
    check(c2.n == 0 and same_outputs(o1, read_outputs(out)) and read_outputs(out, False)['calls'].cache_hit.isna().all(),
          '再跑同一条命令：全部读存档、0 次请求，输出相同（读存档的研报 cache_hit 为空）')

    # 删掉一篇存档：全部走缓存重建、0 次请求、输出相同
    (lib.reports / 'RB0002.json').unlink()
    lines_before = cache_lines(out)
    c3 = FakeClient(default=lambda *a: (_ for _ in ()).throw(AssertionError('不应请求')))
    run(out, c3, rules=rules)
    o3 = read_outputs(out, False)
    check(c3.n == 0 and same_outputs(o1, read_outputs(out)) and (lib.reports / 'RB0002.json').exists()
          and o3['calls'][o3['calls'].report_id == 'RB0002'].cache_hit.all() and cache_lines(out) == lines_before,
          '删掉一篇存档再跑：这篇全部走缓存重建（cache_hit 全为真）、0 次请求，输出相同，缓存没有新行')

    # 只用存档；不给 targets 时只重写输出
    run(out, FakeClient(), only=set(), rules=rules)
    check(same_outputs(o1, read_outputs(out)), '不给要处理的研报时只用存档重写输出，内容相同')

    # 指纹
    reps = synth_reports()
    AB = lambda rr, d=None: X.archive_base(rr, d)
    b0 = AB(rules)
    s0 = X.archive_sig(reps[0], b0)
    changed = []
    for k in ('prompt', 'seeds', 'logic', 'change'):
        r2 = m.Rules(**{f'{n}_file': p for n, p in rules.files.items()})
        r2.texts = {**r2.texts, k: r2.texts[k] + '\n# 改一下'}
        changed.append(AB(r2) != b0)
    for name, val in (('CAP', 10), ('ARCHIVE_VERSION', 99), ('TEMPERATURE', 1)):
        old = getattr(X, name)
        setattr(X, name, val)
        try:
            changed.append(AB(rules) != b0)
        finally:
            setattr(X, name, old)
    r3 = m.Rules(**{f'{n}_file': p for n, p in rules.files.items()})
    r3.context_max_chars = 300
    changed.append(AB(r3) != b0)
    bd = [AB(rules, d) for d in (None, 1, 2, 3)]
    changed.append(len(set(bd)) == 4)
    old_m, old_f = X.MAX_FAILED_CALLS, X.FAIL_FAST_AFTER
    X.MAX_FAILED_CALLS, X.FAIL_FAST_AFTER = 99, 5
    try:
        same_m = AB(rules) == b0
    finally:
        X.MAX_FAILED_CALLS, X.FAIL_FAST_AFTER = old_m, old_f
    check(same_m, '存档指纹不含运行参数 MAX_FAILED_CALLS、FAIL_FAST_AFTER')
    r_mod = X.Report('RA0001', reps[0].meta, [*reps[0].rows[:-1], (*reps[0].rows[-1][:3], reps[0].rows[-1][3] + '改')])
    check(all(changed) and AB(rules) == b0 and X.archive_sig(r_mod, b0) != s0
          and X.archive_sig(synth_reports()[0], b0) == s0,
          '存档指纹随提示词、三份清单的全文、上限、ARCHIVE_VERSION、温度、CONTEXT_MAX_CHARS、'
          f'深度（None、1、2、3 各不同）、句子文字变化，不变时相同（{changed}）')
    tampered = json.loads((lib.reports / 'RA0001.json').read_text(encoding='utf-8'))
    tampered['sig'] = 'x'
    (lib.reports / 'RA0001.json').write_text(json.dumps(tampered, ensure_ascii=False), encoding='utf-8')
    c4 = FakeClient(default=lambda *a: (_ for _ in ()).throw(AssertionError('不应请求')))
    run(out, c4, rules=rules)
    check(c4.n == 0 and json.loads((lib.reports / 'RA0001.json').read_text(encoding='utf-8'))['sig'] != 'x'
          and same_outputs(o1, read_outputs(out)), '指纹对不上的存档当作没有：重新处理（走缓存）并重写存档')


def _failure_and_resume(tmp, rules):
    """原来的“整篇失败”检查，在 MAX_FAILED_CALLS=0（任何一次未完成都整篇失败，即原来的做法）下跑。"""
    out = Path(tmp) / 'fail'
    lib = X.DagOut(out)
    reps = synth_reports()
    docb = m.Doc('RB0002', reps[1].rows, rules)
    bad = (('收入', docb.sent(1)['show']))  # RB0002 第 0 层的一次调用：接口一直失败
    c1 = FakeClient(script={bad: [RuntimeError('接口连续 6 次没有成功（假）')]}, default=generic_default)
    res = run(out, c1, reports=reps, rules=rules)
    failed = [json.loads(x) for x in lib.failed.read_text(encoding='utf-8').splitlines()]
    o1 = read_outputs(out)
    l0b = len(m.layer0(docb)[0])
    check(set(res['failed']) == {'RB0002'} and [x['report_id'] for x in failed] == ['RB0002'] and 'ReportFailed' in failed[0]['error']
          and not (lib.reports / 'RB0002.json').exists() and (lib.reports / 'RA0001.json').exists()
          and 'RB0002' not in set(o1['reports'].report_id) and 'RB0002' not in set(o1['calls'].report_id),
          '有调用失败的研报：不存档、不进输出，记进 failed_reports.jsonl；其他研报照常存档')
    cached = [json.loads(x) for x in (lib.cache / X.CACHE_NAME).read_text(encoding='utf-8').splitlines()]
    nb_cached = sum(1 for r in cached if r['sentence'] in {s['show'] for s in docb.sents})
    check(nb_cached == l0b - 1, f'失败的研报：这一层其余 {l0b - 1} 次成功的调用已进缓存，没有往下一层展开')
    c2 = FakeClient(default=generic_default)
    res2 = run(out, c2, reports=synth_reports(), rules=rules)
    o2 = read_outputs(out, False)
    cb = o2['calls'][o2['calls'].report_id == 'RB0002']
    check(not res2['failed'] and (lib.reports / 'RB0002.json').exists() and c2.n == (cb.cache_hit == False).sum() == len(cb) - nb_cached
          and (cb.cache_hit == True).sum() == nb_cached, '下次运行补齐：只请求没缓存的调用（已成功的走缓存），这篇存档、进输出')
    ref = Path(tmp) / 'fail_ref'
    run(ref, FakeClient(default=generic_default), reports=synth_reports(), rules=rules)
    check(same_outputs(read_outputs(out), read_outputs(ref)), '中途失败再补齐的结果和一次跑完的相同')

    # 调用缓存最后一行不完整（进程被杀时写了一半）
    p = lib.cache / X.CACHE_NAME
    n0 = len(p.read_text(encoding='utf-8').splitlines())
    with p.open('a', encoding='utf-8') as f:
        f.write('{"key": "abc", "target": "半行')
    cc = X.CallCache(p)
    check(cc.bad == 1 and cc.n_lines == n0 and p.read_bytes().endswith(b'\n'), '缓存最后一行不完整：跳过（记 1 行坏行），并补一个换行')
    rec = {**cached[0], 'key': 'NEWKEY'}
    cc.put(rec)
    cc.close()
    cc2 = X.CallCache(p)
    check(cc2.bad == 1 and 'NEWKEY' in cc2.rows and cc2.n_lines == n0 + 1, '补换行后新记录另起一行，下次读得到')
    (lib.reports / 'RA0001.json').unlink()
    c3 = FakeClient(default=lambda *a: (_ for _ in ()).throw(AssertionError('不应请求')))
    run(out, c3, reports=synth_reports(), rules=rules)
    check(c3.n == 0 and same_outputs(read_outputs(out), read_outputs(ref)) and '不完整或不合法' in lib.log.read_text(encoding='utf-8'),
          '缓存有坏行时照常运行（日志里记一句），删掉的存档走缓存重建')


def test_failure_and_resume(tmp, rules):
    old = X.MAX_FAILED_CALLS
    X.MAX_FAILED_CALLS = 0
    try:
        _failure_and_resume(tmp, rules)
    finally:
        X.MAX_FAILED_CALLS = old


def no_request(*a):
    raise AssertionError('不应请求')


def test_failed_calls(tmp, rules):
    """未完成的调用：一次调用最终失败时研报照常存档、进输出；超过 MAX_FAILED_CALLS 时整篇失败；默认不重试；retry_failed 只重发未完成的。"""
    tmp = Path(tmp)

    def R(*a, depth=1, **k):  # 这一组检查默认按版本的深度 1 跑（重试时新请求恰好是未完成的那几次）；深度 2 另外显式给
        return run(*a, depth=depth, **k)
    ERR = RuntimeError('接口连续 6 次没有成功（假）')
    reps = synth_reports()
    doca, docb, docc = (m.Doc(r.rid, r.rows, rules) for r in reps)
    ref = tmp / 'holes_ref'
    R(ref, FakeClient(default=generic_default), rules=rules)  # 从没失败过的参照
    oref = read_outputs(ref)
    e0 = oref['edges'][(oref['edges'].report_id == 'RB0002') & (oref['edges'].layer == 0)].iloc[0]
    bt, bs = e0.effect, int(e0.sent_id)
    bad = (bt, docb.sent(bs)['show'])  # RB0002 第 0 层的一次调用（参照库里它产生了边）

    lib = tmp / 'holes'
    L = X.DagOut(lib)
    c1 = FakeClient(script={bad: [ERR]}, default=generic_default)
    res = R(lib, c1, rules=rules)
    o1 = read_outputs(lib)
    full = read_outputs(lib, False)
    rep = o1['reports'].set_index('report_id')
    cb = full['calls'][full['calls'].report_id == 'RB0002']
    fr = cb[cb.failed]
    check(not res['failed'] and (L.reports / 'RB0002.json').exists() and not L.failed.exists() and 'RB0002' in rep.index
          and list(full['calls'].columns) == X.CALL_COLS and list(o1['reports'].columns) == X.REPORT_COLS
          and X.CALL_COLS.index('failed') == X.CALL_COLS.index('n_accepted') + 1
          and X.REPORT_COLS.index('n_failed_calls') == X.REPORT_COLS.index('n_pending_calls') + 1,
          '一次调用最终失败：研报照常存档、进输出，不记 failed_reports；calls 有 failed 列、reports 有 n_failed_calls 列（在 n_pending_calls 后面）')
    check(len(fr) == 1 and fr.iloc[0].target == bt and fr.iloc[0].sent_id == bs and fr.iloc[0].n_raw_factors == 0
          and fr.iloc[0].n_accepted == 0 and not fr.iloc[0].cache_hit and fr.iloc[0].layer == 0
          and full['calls'].failed.sum() == 1 and full['calls'].failed.dtype == bool,
          '未完成的调用：calls 里这一行 failed 为真、n_raw_factors 和 n_accepted 为 0、cache_hit 为假，其余行 failed 为假')
    check(rep.loc['RB0002', 'n_failed_calls'] == 1 and (rep.drop('RB0002').n_failed_calls == 0).all()
          and rep.loc['RB0002', 'n_calls'] == len(cb) == len(oref['calls'][oref['calls'].report_id == 'RB0002'])
          and rep.loc['RB0002', 'n_empty_replies'] == oref['reports'].set_index('report_id').loc['RB0002', 'n_empty_replies']
          and all(rep.loc[rid, 'n_empty_replies'] == ((g.n_raw_factors == 0) & ~g.failed).sum()
                  for rid, g in full['calls'].groupby('report_id')),
          'reports：n_failed_calls 为 1（其余 0），n_calls 含未完成的，n_empty_replies 不含未完成的')
    eb = o1['edges']
    check(eb[(eb.report_id == 'RB0002') & (eb.effect == bt) & (eb.sent_id == bs)].empty,
          '未完成的调用不产生边（参照库里这次调用有边）')
    cached = {(r['target'], r['sentence']) for r in map(json.loads, (L.cache / X.CACHE_NAME).read_text(encoding='utf-8').splitlines())}
    arch = json.loads((L.reports / 'RB0002.json').read_text(encoding='utf-8'))['result']
    ac = [c for c in arch['calls'] if c['failed']]
    check(bad not in cached and len(cached) == len(full['calls']) - 1 and len(ac) == 1 and '接口连续 6 次' in ac[0]['error']
          and arch['stats']['n_failed_calls'] == 1 and all(c['error'] is None for c in arch['calls'] if not c['failed']),
          '未完成的调用不写调用缓存；存档里这次调用记 failed 和出错原因')
    check(all(o1[n][o1[n].report_id != 'RB0002'].reset_index(drop=True).equals(oref[n][oref[n].report_id != 'RB0002'].reset_index(drop=True))
              for n in ('edges', 'nodes', 'calls', 'reports')), '别的研报的结果和从没失败过的一样')
    log1 = L.log.read_text(encoding='utf-8')
    check('未完成 1 次' in log1 and '未完成的调用合计 1 次、涉及 1 篇' in log1 and '--retry-failed' in log1 and '接口连续 6 次' in log1,
          '日志：每篇写未完成几次（并列出未完成的调用和原因），结束时写合计未完成多少次、涉及几篇，提示 --retry-failed')

    # 默认重跑：有未完成调用的存档是有效存档，直接读回，不发请求
    c2 = FakeClient(default=no_request)
    R(lib, c2, rules=rules)
    check(c2.n == 0 and same_outputs(o1, read_outputs(lib)), '默认重跑：带未完成调用的存档直接读回，0 次请求，输出不变')

    # dry_run 的报告
    for rf, word in ((False, '默认不重试'), (True, '加了 --retry-failed')):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            R(lib, FakeClient(default=no_request), rules=rules, dry_run=True, retry_failed=rf)
        txt = buf.getvalue()
        check('有 1 篇带未完成的调用（合计 1 次）' in txt and word in txt and (f'待抽 {1 if rf else 0} 篇' in txt),
              f'dry_run（retry_failed={rf}）：报告这次要处理的研报里有 1 篇带未完成的调用，' + ('算进待抽' if rf else '不重试'))

    # 重试又失败（没超过上限）：存档仍在，结果不变，只请求那 1 次
    c3 = FakeClient(script={bad: [ERR]}, default=no_request)
    res3 = R(lib, c3, rules=rules, retry_failed=True)
    check(c3.n == 1 and res3['counts']['new'] == 1 and res3['counts']['hits'] == len(cb) - 1 and (L.reports / 'RB0002.json').exists()
          and same_outputs(o1, read_outputs(lib)),
          '--retry-failed 又失败：只重发未完成的那 1 次（其余走缓存），存档仍在，结果不变')

    # 重试时整篇失败（这里把上限设成 0）：保留原来的存档和输出
    h0 = file_hashes([L.reports / 'RB0002.json'])
    old = X.MAX_FAILED_CALLS
    X.MAX_FAILED_CALLS = 0
    try:
        c4 = FakeClient(script={bad: [ERR]}, default=no_request)
        res4 = R(lib, c4, rules=rules, retry_failed=True)
    finally:
        X.MAX_FAILED_CALLS = old
    check(set(res4['failed']) == {'RB0002'} and c4.n == 1 and file_hashes([L.reports / 'RB0002.json']) == h0
          and same_outputs(o1, read_outputs(lib)) and '保留原来的存档和输出' in L.log.read_text(encoding='utf-8'),
          '--retry-failed 时整篇失败（未完成超过上限）：原来的存档文件不动，输出里照旧是原来的结果')

    # 重试成功：只请求那 1 次，结果和从没失败过的一样
    c5 = FakeClient(default=generic_default)
    res5 = R(lib, c5, rules=rules, retry_failed=True)
    o5 = read_outputs(lib)
    check(c5.n == 1 and res5['counts']['new'] == 1 and same_outputs(o5, oref) and (o5['reports'].n_failed_calls == 0).all()
          and cache_lines(lib) == len(oref['calls']),
          '--retry-failed 成功：只重发未完成的那 1 次，结果和从没失败过的完全一样（cache_hit 除外），缓存补上这一行')
    c6 = FakeClient(default=no_request)
    R(lib, c6, rules=rules, retry_failed=True)
    check(c6.n == 0 and same_outputs(o5, read_outputs(lib)), '没有未完成调用时 --retry-failed 什么都不重做，0 次请求')

    # 超过 MAX_FAILED_CALLS：整篇失败（同原来）；恰好等于上限时照常存档
    t0 = m.layer0(doca)[0]
    keys = [(t['target'], t['sentence']) for t in t0]
    for nbad, ok in ((X.MAX_FAILED_CALLS + 1, False), (X.MAX_FAILED_CALLS, True)):
        libn = tmp / f'holes_{nbad}'
        Ln = X.DagOut(libn)
        cn = FakeClient(script={k: [ERR] for k in keys[:nbad]}, default=generic_default)
        rn = R(libn, cn, rules=rules)
        on = read_outputs(libn)
        if ok:
            check(not rn['failed'] and (Ln.reports / 'RA0001.json').exists()
                  and on['reports'].set_index('report_id').loc['RA0001', 'n_failed_calls'] == nbad,
                  f'RA0001 第 0 层 {nbad} 次未完成（等于上限 {X.MAX_FAILED_CALLS}）：照常存档，n_failed_calls = {nbad}')
        else:
            fl = [json.loads(x) for x in Ln.failed.read_text(encoding='utf-8').splitlines()]
            check(set(rn['failed']) == {'RA0001'} and not (Ln.reports / 'RA0001.json').exists() and 'RA0001' not in set(on['reports'].report_id)
                  and [x['report_id'] for x in fl] == ['RA0001'] and 'MAX_FAILED_CALLS' in fl[0]['error']
                  and (Ln.reports / 'RB0002.json').exists(),
                  f'RA0001 第 0 层 {nbad} 次未完成（超过上限 {X.MAX_FAILED_CALLS}）：整篇失败，不存档、不进输出、记 failed_reports.jsonl，'
                  '别的研报照常')

    # 深度 2：第 0 层有一次未完成，后面的层照常展开；重试成功后等于从没失败过的深度 2
    fullc = m.expand(docc, CAP, generic_many, depth=2)
    c0 = [c for c in fullc['calls'] if c['task']['layer'] == 0 and not c['good']][0]['task']
    check(any(c['task']['layer'] == 1 for c in fullc['calls']), 'RC0003 在深度 2 下有第 1 层的调用（下面的检查用）')
    ref2 = tmp / 'holes_ref_d2'
    R(ref2, FakeClient(default=generic_default), rules=rules, depth=2)
    lib2 = tmp / 'holes_d2'
    c7 = FakeClient(script={(c0['target'], c0['sentence']): [ERR]}, default=generic_default)
    R(lib2, c7, rules=rules, depth=2)
    o7 = read_outputs(lib2)
    cc = o7['calls'][o7['calls'].report_id == 'RC0003']
    check(cc.failed.sum() == 1 and cc[cc.failed].layer.tolist() == [0] and (cc.layer == 1).any()
          and o7['reports'].set_index('report_id').loc['RC0003', 'n_failed_calls'] == 1
          and same_outputs({k: v[v.report_id != 'RC0003'].reset_index(drop=True) for k, v in o7.items()},
                           {k: v[v.report_id != 'RC0003'].reset_index(drop=True) for k, v in read_outputs(ref2).items()}),
          '深度 2：第 0 层有一次未完成时，第 1 层照常展开，研报照常存档')
    c8 = FakeClient(default=generic_default)
    R(lib2, c8, rules=rules, depth=2, retry_failed=True)
    check(c8.n == 1 and same_outputs(read_outputs(lib2), read_outputs(ref2)), '深度 2 下 --retry-failed 成功：只重发 1 次，结果等于从没失败过的')

    # 同一个键在两篇里同时在途、最终失败：两篇都记未完成，都照常存档，不进缓存
    twins = synth_reports((('RT0001', DOC_C), ('RT0002', DOC_C)))
    kc = ('收入', docc.sent(1)['show'])
    lib3 = tmp / 'holes_twins'
    c9 = FakeClient(script={kc: [ERR]}, default=generic_default, delay=0.05)
    r9 = R(lib3, c9, reports=twins, rules=rules, workers=4)
    o9 = read_outputs(lib3, False)
    f9 = o9['calls'][o9['calls'].failed]
    cached3 = {(r['target'], r['sentence']) for r in map(json.loads, (lib3 / 'cache' / X.CACHE_NAME).read_text(encoding='utf-8').splitlines())}
    check(not r9['failed'] and sorted(f9.report_id) == ['RT0001', 'RT0002'] and not f9.cache_hit.any() and kc not in cached3
          and c9.seen.get(kc, 0) in (1, 2),
          f'同一个键在两篇里同时在途、最终失败：两篇都记未完成（cache_hit 为假）、都照常存档，不进缓存（实际请求 {c9.seen.get(kc, 0)} 次）')


def test_concurrency_and_fatal(tmp, rules):
    # 同时在途不超过 workers；同一调用只请求一次
    many = [(f'R{k:05d}', DOC_A if k % 2 else DOC_C) for k in range(8)]  # 8 篇，两种内容：相同的调用只该请求一次
    out = Path(tmp) / 'conc'
    c = FakeClient(default=generic_default, delay=0.02)
    res = run(out, c, reports=synth_reports(many), rules=rules, workers=3, adaptive=False)
    calls = read_outputs(out, False)['calls']
    check(c.peak <= 3 and res['peak'] <= 3 and c.peak >= 2 and res['concurrency']['adaptive'] is False
          and res['concurrency']['max_over'] <= 0,
          f'固定并发（adaptive=False）：同时在途的请求不超过 workers（3；实测最多 {c.peak}）')
    ca = FakeClient(default=generic_default, delay=0.02)
    resa = run(Path(tmp) / 'conc_adaptive', ca, reports=synth_reports(many), rules=rules, workers=3)  # 不传 adaptive：取 ADAPTIVE
    check(PKG.ADAPTIVE and resa['concurrency']['adaptive'] and resa['concurrency']['start'] == 3 and ca.peak <= 3 and resa['peak'] <= 3
          and same_outputs(read_outputs(out), read_outputs(Path(tmp) / 'conc_adaptive')),
          f'动态并发（默认）：上限 3 小于初始并发 20 时从 3 开始，同时在途不超过 3（实测最多 {ca.peak}），结果和固定并发的相同')
    ka = {(r['target'], r['sentence']) for r in map(json.loads, (out / 'cache' / X.CACHE_NAME).read_text(encoding='utf-8').splitlines())}
    check(c.n == len(ka) == cache_lines(out) and len(calls) == 4 * (len(calls[calls.report_id == 'R00000']) + len(calls[calls.report_id == 'R00001']))
          and calls.cache_hit.sum() == len(calls) - c.n,
          '内容相同的研报：同一调用（同一次运行里同时在途的也算）只请求一次，其余记命中缓存')

    # 致命错误：整个运行停下，已完成的存档保留
    out2 = Path(tmp) / 'fatal'
    reps = synth_reports()
    docc = m.Doc('RC0003', reps[2].rows, rules)
    fatal_key = ('收入', docc.sent(1)['show'])
    cf = FakeClient(script={fatal_key: [src.llm.FatalAPIError('余额不足（假）')]}, default=generic_default)
    try:
        run(out2, cf, reports=reps, rules=rules, workers=1)
        stopped = False
    except SystemExit as e:
        stopped = e.code == 1
    finally:
        src.llm.STOP.clear()
    lib2 = X.DagOut(out2)
    done = sorted(p.stem for p in lib2.reports.glob('*.json')) if lib2.reports.exists() else []
    check(stopped and 'RC0003' not in done and len(done) >= 1 and not (lib2.data / 'reports.parquet').exists()
          and '致命错误' in lib2.log.read_text(encoding='utf-8'),
          f'致命错误：整个运行停下（SystemExit 1），已完成的存档保留（{"、".join(done)}），不写输出')
    c2 = FakeClient(default=generic_default)
    run(out2, c2, reports=synth_reports(), rules=rules)
    check(sorted(p.stem for p in lib2.reports.glob('*.json')) == ['RA0001', 'RB0002', 'RC0003'], '处理后重新运行：接着把剩下的做完')

    # 碰到上限：照样存档、标出 capped
    out3 = Path(tmp) / 'capped'
    old = X.CAP
    X.CAP = 3
    try:
        run(out3, FakeClient(default=generic_default), reports=synth_reports(), rules=rules)
        rep = read_outputs(out3)['reports'].set_index('report_id')
        arch = json.loads((X.DagOut(out3).reports / 'RA0001.json').read_text(encoding='utf-8'))
        st = read_outputs(out3)['nodes']
    finally:
        X.CAP = old
    check(bool(rep.loc['RA0001', 'capped']) and rep.loc['RA0001', 'n_calls'] == 3 and arch['result']['stats']['capped']
          and (st[st.report_id == 'RA0001'].status == m.ST_CAP).any() and '碰到上限' in X.DagOut(out3).log.read_text(encoding='utf-8'),
          '碰到上限的研报：截断、算完成并存档，reports 的 capped 为真，日志里标出，节点记“上限未展开”')

    # 试跑统计：不调用模型、不建库
    out4 = Path(tmp) / 'dry'
    cd = FakeClient(default=lambda *a: (_ for _ in ()).throw(AssertionError('不应请求')))
    run(out4, cd, rules=rules, dry_run=True)
    check(cd.n == 0 and not out4.exists(), '试跑统计（dry_run）：不调用模型、不建库目录')


# ---------------------------------------------------------------- 5. 深度
def raises_exit(f):
    try:
        f()
    except SystemExit:
        return True
    return False


def file_hashes(paths):
    return {str(p): hashlib.md5(Path(p).read_bytes()).hexdigest() for p in paths}


def test_depth(tmp, rules):
    tmp = Path(tmp)
    # 非法的值
    bad_vals = (0, -1, 1.5, '1', True, False, [1])
    check(all(raises_exit(lambda v=v: m.check_depth(v)) for v in bad_vals) and all(m.check_depth(v) == v for v in (1, 2, 10, None)),
          '深度只能是 ≥1 的整数或 None：0、-1、1.5、"1"、True、False、[1] 都报错退出，1、2、10、None 通过')
    doc = synth_doc(rules)
    check(raises_exit(lambda: m.expand(doc, CAP, generic_many, depth=0))
          and raises_exit(lambda: run(tmp / 'bad_depth', FakeClient(), rules=rules, depth=0))
          and raises_exit(lambda: X.main(tmp / 'bad_depth2', depth='2'))
          and not (tmp / 'bad_depth').exists() and not (tmp / 'bad_depth2').exists(),
          '非法的深度：expand、run_reports、main 都在开始时报错退出，不建库目录')

    # expand：自造研报（假回复含重问、失败调用），depth = 1、2、3、None
    res = {}
    for d in (1, 2, 3, None):
        ctx = new_ctx(tmp / f'depth_syn_{d}', rules, FakeClient(script_run(doc)))
        try:
            res[d] = m.expand(doc, CAP, plain_call_many(ctx), depth=d)
        finally:
            ctx.close()
    rN, r1, r2 = res[None], res[1], res[2]
    check([len(res[d]['calls']) for d in (1, 2, 3, None)] == [10, 13, 14, 14]
          and [res[d]['pending_calls'] for d in (1, 2, 3, None)] == [3, 1, 0, 0],
          '自造研报：调用数 depth=1/2/3/None 为 10/13/14/14，加深一层要问的调用数为 3/1/0/0')
    n1 = r1['nodes']
    check(n1['客座率']['status'] == n1['销量增长']['status'] == n1['品牌影响力']['status'] == m.ST_DEPTH
          and all(not n1[x]['calls'] for x in ('客座率', '销量增长', '品牌影响力'))
          and r1['pending'] == ['客座率', '销量增长', '品牌影响力']
          and n1['油价']['status'] == m.ST_SHORT and n1['利润']['status'] == m.ST_NOSENT and n1['毛利率']['status'] == m.ST_NOLW
          and '渠道改革' not in n1 and n1['收入']['status'] == m.ST_DONE,
          'depth=1：第 1 层本来会展开的（客座率、销量增长、品牌影响力）记“超出深度、未追溯”、没有调用；短词、无句可问的状态照旧；'
          '第 2 层的节点不出现')
    n2 = r2['nodes']
    check(n2['渠道改革']['status'] == m.ST_DEPTH and n2['客座率']['status'] == m.ST_DONE and r2['pending'] == ['渠道改革'],
          'depth=2：第 1 层已展开，第 2 层的渠道改革记“超出深度、未追溯”')
    ls1 = {s['layer']: s for s in r1['layer_stats']}
    check(ls1[1]['calls'] == 0 and ls1[1]['concepts_pending'] == 3 and ls1[1]['pairs_with_logic_word'] == 3 and ls1[0]['calls'] == 10,
          'depth=1 的分层统计：第 1 层 0 次调用、3 个待展开概念、3 个待问的对')
    for k in (1, 2, 3):
        pr = truncation_problems(res[k], rN, k)
        check(not pr, f'自造研报：depth={k} 的结果 = depth=None 的结果截到前 {k} 层' + (f'；问题：{pr}' if pr else ''))
    check(all(n['status'] == rN['nodes'][x]['status'] for x, n in res[3]['nodes'].items()) and list(res[3]['nodes']) == list(rN['nodes']),
          'depth 不小于实际层数时（3）结果和 None 完全相同，没有“超出深度”的节点')

    # expand：四篇自造研报（chain_default；DOC_D 能追到第 4 层）
    for rid, sents in DEPTH_DOCS:
        d = m.Doc(rid, rows_of(sents), rules)
        full = m.expand(d, CAP, chain_many)
        mx = max(c['task']['layer'] for c in full['calls'])
        for k in range(1, mx + 3):
            rk = m.expand(d, CAP, chain_many, depth=k)
            pr = truncation_problems(rk, full, k)
            check(not pr, f'{rid}：depth={k} 的结果 = 不限深度的结果截到前 {k} 层（调用 {len(rk["calls"])}/{len(full["calls"])} 次、'
                          f'加深一层要问 {rk["pending_calls"]} 次）' + (f'；问题：{pr}' if pr else ''))
    dd = m.Doc('RD0004', rows_of(DOC_D), rules)
    rd = {k: m.expand(dd, CAP, chain_many, depth=k) for k in (1, 2, 3, 4, 5, None)}
    check([len(rd[k]['calls']) for k in (1, 2, 3, 4, 5, None)] == [1, 3, 5, 7, 8, 8]
          and [rd[k]['pending_calls'] for k in (1, 2, 3, 4, 5, None)] == [2, 2, 2, 1, 0, 0]
          and [rd[k]['pending'] for k in (1, 2, 3, 4)] == [['销量增长'], ['渠道扩张'], ['加盟政策放开'], ['监管松绑']],
          'DOC_D（收入←销量增长←渠道扩张←加盟政策放开←监管松绑）：depth=1…5、None 的调用数 1/3/5/7/8/8，'
          '加深一层要问 2/2/2/1/0/0 次，超出深度的依次是销量增长、渠道扩张、加盟政策放开、监管松绑')

    # 整个流程：参照库直接 depth=None（四篇：三篇自造研报 + 一条能追到第 4 层的链 DOC_D）
    reps4 = lambda: synth_reports(DEPTH_DOCS)
    ids = {rid for rid, _ in DEPTH_DOCS}
    ref = tmp / 'depth_ref'
    run(ref, FakeClient(default=chain_default), reports=reps4(), rules=rules, depth=None)
    oN = read_outputs(ref)
    cN = oN['calls']
    by_layer = cN.layer.value_counts().to_dict()
    check(max(by_layer) >= 3, f'参照库（depth=None）的调用分层：{dict(sorted(by_layer.items()))}，至少追到第 3 层')

    def cut(df, cond):
        return df[cond].reset_index(drop=True)

    # 同一个库：默认深度（版本的 DEPTH = 1）
    lib = tmp / 'depth_lib'
    L = X.DagOut(lib)
    c1 = FakeClient(default=chain_default)
    X.run_reports(lib, reps4(), ids, workers=4, rules=rules, client=c1, model=TEST_MODEL, effort=TEST_EFFORT)  # 不传 depth：取版本默认
    o1 = read_outputs(lib)
    full1 = read_outputs(lib, False)
    check(c1.n == by_layer[0] and set(full1['calls'].cache_hit) == {False} and set(o1['calls'].layer) == {0},
          f'默认深度 1：只问第 0 层（{by_layer[0]} 次请求）')
    check(o1['calls'].equals(cut(cN, cN.layer < 1)) and o1['edges'].equals(cut(oN['edges'], oN['edges'].layer < 1)),
          '默认深度 1：calls、edges 等于不限深度的结果截到第 0 层')
    nN = oN['nodes']
    nN1 = cut(nN, nN.layer <= 1)
    exp_depth = (nN1.layer == 1) & (nN1.status == m.ST_DONE)
    stable = ['report_id', 'stock_code', 'node', 'is_seed', 'layer', 'n_sentences']
    n1o = o1['nodes']
    check(n1o[stable].equals(nN1[stable]) and n1o[~exp_depth].status.equals(nN1[~exp_depth].status)
          and n1o[~exp_depth].n_calls.equals(nN1[~exp_depth].n_calls)
          and (n1o[exp_depth].status == m.ST_DEPTH).all() and (n1o[exp_depth].n_calls == 0).all()
          and (n1o.status == m.ST_DEPTH).sum() == exp_depth.sum() > 0,
          'nodes：等于不限深度的结果截到第 1 层；只有第 1 层被展开过的节点改记“超出深度、未追溯”、调用数 0')
    pend = o1['reports'].set_index('report_id').n_pending_calls
    exp_pend = cN[cN.layer == 1].groupby('report_id').size().reindex(pend.index, fill_value=0)
    check(pend.equals(exp_pend.astype(pend.dtype)) and (oN['reports'].n_pending_calls == 0).all() and pend.sum() == by_layer.get(1, 0),
          f'reports 的 n_pending_calls = 不限深度时这篇第 1 层的调用数（合计 {pend.sum()}）；不限深度时全为 0')
    log1 = L.log.read_text(encoding='utf-8')
    check('深度 1 层（只问第 0 层的目标词' in log1 and '这就是待抽研报的全部调用数' in log1 and f'加深一层合计要新问 {pend.sum()} 次' in log1,
          '日志：开头写明深度 1，第 0 层调用数是准确数，结束时写加深一层合计要问的调用数')
    c1b = FakeClient(default=lambda *a: (_ for _ in ()).throw(AssertionError('不应请求')))
    run(lib, c1b, reports=reps4(), rules=rules, depth=1)
    check(c1b.n == 0 and same_outputs(o1, read_outputs(lib)), '深度 1 再跑：全部读存档、0 次请求、输出不变')

    # 加深到 2：存档失效、已问过的全部命中缓存，只有第 1 层是新请求
    arch_sig1 = json.loads((L.reports / 'RA0001.json').read_text(encoding='utf-8'))['sig']
    c2 = FakeClient(default=chain_default)
    res2 = run(lib, c2, reports=reps4(), rules=rules, depth=2)
    o2 = read_outputs(lib)
    arch2 = json.loads((L.reports / 'RA0001.json').read_text(encoding='utf-8'))
    check(arch2['sig'] != arch_sig1 and arch2['result']['depth'] == 2,
          '改深度后存档指纹对不上：各篇重新走一遍、存档按新深度重写')
    check(c2.n == res2['counts']['new'] == by_layer.get(1, 0) and res2['counts']['hits'] == by_layer[0],
          f'深度 1 → 2：已问过的第 0 层 {by_layer[0]} 次全部命中缓存，新请求只有第 1 层的 {by_layer.get(1, 0)} 次')
    check(o2['calls'].equals(cut(cN, cN.layer < 2)) and o2['edges'].equals(cut(oN['edges'], oN['edges'].layer < 2)),
          '深度 2 的 calls、edges = 不限深度的结果截到前 2 层')
    # 再加深到不限
    c3 = FakeClient(default=chain_default)
    res3 = run(lib, c3, reports=reps4(), rules=rules, depth=None)
    deeper = sum(v for k, v in by_layer.items() if k >= 2)
    check(c3.n == res3['counts']['new'] == deeper and res3['counts']['hits'] == by_layer[0] + by_layer.get(1, 0),
          f'深度 2 → 不限：前两层全部命中缓存，新请求只有第 2 层及以后的 {deeper} 次')
    check(same_outputs(read_outputs(lib), oN) and cache_lines(lib) == len(cN),
          '先 1 再 2 再不限，最后的输出和直接不限深度跑的完全相同（cache_hit 除外），缓存行数 = 全部调用数（没有重复请求）')
    # 改回深度 1：全部走缓存、和第一次的输出相同
    c4 = FakeClient(default=lambda *a: (_ for _ in ()).throw(AssertionError('不应请求')))
    run(lib, c4, reports=reps4(), rules=rules, depth=1)
    check(c4.n == 0 and same_outputs(read_outputs(lib), o1), '改回深度 1：0 次请求，输出和第一次深度 1 的相同')

    # 只处理一部分研报时改深度：试跑保护（不存档、不写输出）
    watch = [*L.data.glob('*.parquet'), *L.reports.glob('*.json')]
    h0 = file_hashes(watch)
    c5 = FakeClient(default=chain_default)
    run(lib, c5, reports=reps4(), rules=rules, depth=2, only={'RA0001'})
    log5 = L.log.read_text(encoding='utf-8')
    check(file_hashes(watch) == h0 and c5.n == 0 and '试跑' in log5 and '含深度 DEPTH' in log5,
          '只处理一部分研报时改深度：试跑保护，存档和输出都不变（日志里说明深度也可能变了）；这篇的调用全部命中缓存')

    # dry_run 的说明
    for d, word in ((1, '这就是待抽研报的全部调用数'), (None, '这是下限'), (2, '这是下限')):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            run(tmp / f'depth_dry_{d}', FakeClient(default=lambda *a: (_ for _ in ()).throw(AssertionError('不应请求'))),
                rules=rules, depth=d, dry_run=True)
        txt = buf.getvalue()
        check(word in txt and f'深度 {X.depth_text(d)}' in txt and not (tmp / f'depth_dry_{d}').exists(),
              f'dry_run，深度 {d}：写明深度，第 0 层调用数是“{word}”，不建库目录')


# ---------------------------------------------------------------- 7. 带前后各一句
CTX_SENTS = [(1, 1, '原材料价格持续上涨。'),  # 1
             (1, 2, '因此公司毛利率承压。'),  # 2：毛利率 × 因此（因素在上一句）
             (1, 3, '收入增长受益于两点。'),  # 3：收入 × 受益于（因素在下一句）
             (1, 4, '一是渠道下沉，二是新品放量。'),  # 4
             (2, 1, '渠道改革和品牌升级带动收入增长。'),  # 5：收入 × 带动
             (2, 2, '品牌升级推动净利润提升，渠道下沉也有贡献。'),  # 6：净利润 × 推动
             (2, 3, '品牌升级是长期战略。')]  # 7


def test_context(tmp, rules):
    tmp = Path(tmp)
    doc = m.Doc('CTX', rows_of(CTX_SENTS), rules)
    check([doc.sent(i)['lw'] for i in (2, 3, 5, 6)] == [['因此'], ['受益于'], ['带动'], ['推动']], '带上下文的自造研报：逻辑词')

    # User 五行
    t2 = m.make_task(doc, 0, '毛利率', True, 2)
    u2 = m.fill_user(rules.prompt, t2)
    check(u2 == f'目标概念：毛利率\n逻辑词：因此\n上一句：{S(doc, 1)}\n目标句：{S(doc, 2)}\n下一句：{S(doc, 3)}'
          and parse_user_full(u2) == ('毛利率', '因此', S(doc, 1), S(doc, 2), S(doc, 3))
          and (t2['prev_sid'], t2['next_sid']) == (1, 3) and t2['prev_part'] == S(doc, 1) and t2['next_part'] == S(doc, 3),
          'User 五行：目标概念、逻辑词（目标句里的）、上一句（sent_id−1）、目标句、下一句（sent_id+1），用显示写法')
    tf, tl = m.make_task(doc, 0, '原材料', False, 1), m.make_task(doc, 0, '品牌升级', False, 7)
    one = m.make_task(m.Doc('ONE', [(1, 1, 1, '受益于降本，收入增长。')], rules), 0, '收入', True, 1)
    check(tf['prev'] == m.NO_SENT == '（无）' and tf['prev_sid'] is None and tf['prev_part'] == '' and tf['next'] == S(doc, 2)
          and tl['next'] == '（无）' and tl['next_sid'] is None and tl['prev'] == S(doc, 6)
          and parse_user_full(m.fill_user(rules.prompt, tf))[2] == '（无）' and parse_user_full(m.fill_user(rules.prompt, tl))[4] == '（无）'
          and (one['prev'], one['next']) == ('（无）', '（无）'),
          '第一句没有上一句、最后一句没有下一句时填“（无）”（只有一句的研报两边都是“（无）”）')
    sp = m.make_task(m.Doc('SP', rows_of([(1, 1, '原材料  价格\n上涨。'), (1, 2, '因此毛利率承压。')]), rules), 0, '毛利率', True, 2)
    check(sp['prev'] == '原材料 价格 上涨。', '上一句、下一句和目标句一样用显示写法（连续空白压成一个空格）')

    # 截短（CONTEXT_MAX_CHARS = 600）
    mx = rules.context_max_chars
    long_prev = '前文开头' + '甲' * 700 + '前文结尾。'
    long_tgt = '受益于' + '丙' * 700 + '新品放量，收入增长。'
    long_next = '后文开头' + '乙' * 700 + '后文结尾。'
    dl = m.Doc('LONG', rows_of([(1, 1, long_prev), (1, 2, long_tgt), (1, 3, long_next)]), rules)
    tl2 = m.make_task(dl, 0, '收入', True, 2)
    check(mx == 600 and tl2['prev'] == '……' + long_prev[-600:] and tl2['prev_part'] == long_prev[-600:] and len(tl2['prev']) == 602
          and tl2['prev'].endswith('前文结尾。') and '前文开头' not in tl2['prev']
          and tl2['next'] == long_next[:600] + '……' and tl2['next_part'] == long_next[:600] and tl2['next'].startswith('后文开头')
          and '后文结尾' not in tl2['next'] and tl2['sentence'] == long_tgt and len(tl2['sentence']) > 600
          and parse_user_full(m.fill_user(rules.prompt, tl2))[3] == long_tgt,
          '超过 600 字的上一句只留最后 600 字、前面加“……”，下一句只留最前面 600 字、后面加“……”；目标句不截')
    b600, b601 = '丁' * 599 + '。', '丁' * 600 + '。'
    tb = m.make_task(m.Doc('B600', rows_of([(1, 1, b600), (1, 2, '因此收入增长。'), (1, 3, b600)]), rules), 0, '收入', True, 2)
    tc = m.make_task(m.Doc('B601', rows_of([(1, 1, b601), (1, 2, '因此收入增长。'), (1, 3, b601)]), rules), 0, '收入', True, 2)
    check(tb['prev'] == b600 == tb['next'] and tc['prev'] == '……' + b601[-600:] and tc['next'] == b601[:600] + '……',
          '恰好 600 字不截，601 字截短')

    # 核对：因素出自哪一句
    def V(d, task, factors):
        return m.validate(d, {'result': factors}, task)
    g, b = V(doc, t2, ['原材料价格', '承压。收入', '上涨。因此', '油价'])
    check([(x['name'], x['factor_sid'], x['factor_from']) for x in g] == [('原材料价格', 1, 'prev')]
          and [x['reason'] for x in b] == [m.R_NOT_IN_SENT] * 3,
          '因素出自上一句：通过、factor_sid = 上一句；跨两句拼接的（目标句尾 + 下一句头、上一句尾 + 目标句头）和三句里都没有的被拒')
    t3 = m.make_task(doc, 0, '收入', True, 3)
    g, b = V(doc, t3, ['渠道下沉', '新品'])
    check([(x['name'], x['factor_sid'], x['factor_from']) for x in g] == [('渠道下沉', 4, 'next'), ('新品', 4, 'next')] and not b,
          '因素出自下一句：通过、factor_sid = 下一句')
    t5 = m.make_task(doc, 0, '收入', True, 5)
    g, b = V(doc, t5, ['品牌升级', '渠道下沉', '渠道改革'])
    check([(x['name'], x['factor_sid']) for x in g] == [('品牌升级', 5), ('渠道下沉', 4), ('渠道改革', 5)] and not b,
          '优先顺序：品牌升级在目标句和下一句都有 → 认目标句；渠道下沉在上一句和下一句都有（目标句没有）→ 认上一句；只在目标句 → 目标句')
    t6 = m.make_task(doc, 0, '净利润', True, 6)
    g, b = V(doc, t6, ['品牌升级', '长期战略'])
    check([(x['name'], x['factor_sid'], x['factor_from']) for x in g] == [('品牌升级', 6, 'target'), ('长期战略', 7, 'next')],
          '三句里都有的（品牌升级在上一句、目标句、下一句）认目标句；只在下一句的认下一句')
    g, b = V(dl, tl2, ['前文结尾', '前文开头', '后文开头', '后文结尾', '新品放量'])
    check([(x['factor'], x['factor_sid']) for x in g] == [('前文结尾', 1), ('后文开头', 3), ('新品放量', 2)]
          and [(x['factor'], x['reason']) for x in b] == [('前文开头', m.R_NOT_IN_SENT), ('后文结尾', m.R_NOT_IN_SENT)],
          '截短后：只出现在被截掉部分的因素（上一句开头、下一句结尾）被拒；留下的部分里的通过')
    g, b = V(doc, t2, ['毛利率', '原材料价格', '原材料价格'])
    check([x['reason'] for x in b] == [m.R_SELF, m.R_DUP] and len(g) == 1, '其余核对规则不变（等于目标词、重复）')

    # 缓存键随上一句或下一句变化
    T, P1, P2, N1, N2 = '受益于降本，收入增长。', '甲句。', '乙句。', '丙句。', '丁句。'
    docs = {k: m.Doc(k, rows_of([(1, 1, p), (1, 2, T), (1, 3, n)]), rules)
            for k, p, n in (('A', P1, N1), ('B', P2, N1), ('C', P1, N2), ('D', P1, N1))}
    tasks = {k: m.make_task(d, 0, '收入', True, 2) for k, d in docs.items()}
    sig = X.call_sig(rules, TEST_MODEL, TEST_EFFORT)
    keys = {k: X.call_key(sig, t) for k, t in tasks.items()}
    check(keys['A'] != keys['B'] and keys['A'] != keys['C'] and keys['B'] != keys['C'] and keys['A'] == keys['D'],
          '缓存键：同一个目标词、同一句目标句，上一句或下一句不同 → 键不同；完全相同 → 键相同')
    ck = FakeClient(default=lambda *a: [])
    ctx = new_ctx(tmp / 'ctx_cache', rules, ck)
    try:
        recs = {k: m.expand(docs[k], CAP, ctx.call_many)['calls'][0]['rec'] for k in 'ABCD'}
    finally:
        ctx.close()
    lines = [json.loads(x) for x in (tmp / 'ctx_cache' / 'cache' / X.CACHE_NAME).read_text(encoding='utf-8').splitlines()]
    check(ck.n == 3 and [recs[k]['cache_hit'] for k in 'ABCD'] == [False, False, False, True]
          and sorted((parse_user_full(u)[2], parse_user_full(u)[4]) for u in ck.users) == sorted([(P1, N1), (P2, N1), (P1, N2)])
          and len(lines) == 3 and all({'prev', 'next', 'model', 'reasoning_effort'} <= set(r) for r in lines)
          and sorted((r['prev'], r['next']) for r in lines) == sorted([(P1, N1), (P2, N1), (P1, N2)])
          and all(r['model'] == TEST_MODEL and r['reasoning_effort'] == TEST_EFFORT for r in lines),
          '同一个目标词和目标句：前后句不同的三篇各请求一次，和第一篇完全相同的第四篇命中缓存；缓存记录存 prev、next、模型、思考强度')

    # 深度 2：回溯的提问也带上下文
    seen = []

    def fake_many(ts):
        seen.extend(ts)
        return [{'result': ['渠道改革'] if (t['target'], t['sid']) == ('收入', 5) else [], 'reply_is_object': False, 'failed': False}
                for t in ts]
    r2 = m.expand(doc, CAP, fake_many, depth=2)
    l1 = [t for t in seen if t['layer'] == 1]
    check([(t['target'], t['sid'], t['prev'], t['next']) for t in l1] == [('渠道改革', 5, S(doc, 4), S(doc, 6))]
          and all({'prev', 'next', 'prev_sid', 'next_sid'} <= set(t) for t in seen) and r2['layers_run'] >= 2,
          '深度 2：第 1 层的提问（渠道改革 × 第 5 句）同样带上一句、下一句')

    # CONTEXT、CONTEXT_MAX_CHARS 的检查
    check(m.check_context(1) == 1 and all(raises_exit(lambda v=v: m.check_context(v)) for v in (0, 2, -1, True, '1', None, 1.0))
          and m.check_context_max_chars(600) == 600 and all(raises_exit(lambda v=v: m.check_context_max_chars(v)) for v in (0, -5, '600', True)),
          'CONTEXT 只能是 1（0、2、-1、True、"1"、None、1.0 都报错退出）；CONTEXT_MAX_CHARS 要是正整数')
    old = m.CONTEXT
    m.CONTEXT = 2
    try:
        bad_rules = raises_exit(lambda: m.Rules())
    finally:
        m.CONTEXT = old
    oldx = X.CONTEXT
    X.CONTEXT = 2
    try:
        bad_run = raises_exit(lambda: run(tmp / 'ctx_bad', FakeClient(default=no_request), rules=rules))
        bad_main = raises_exit(lambda: X.main(tmp / 'ctx_bad2'))
    finally:
        X.CONTEXT = oldx
    check(bad_rules and bad_run and bad_main and not (tmp / 'ctx_bad').exists() and not (tmp / 'ctx_bad2').exists(),
          'CONTEXT 写成 2：建 Rules、run_reports、main 启动时都报错退出，不建库目录')
    for ph in ('{prev}', '{next}'):
        pf = tmp / f'prompt_no_{ph[1:-1]}.md'
        pf.write_text(m.PROMPT_FILE.read_text(encoding='utf-8').replace(ph, ''), encoding='utf-8')
        check(raises_exit(lambda pf=pf: m.Rules(prompt_file=pf, logic_file=rules.files['logic'], seeds_file=rules.files['seeds'])),
              f'提示词的 User 缺 {ph}：建 Rules 时报错退出')

    # 整个流程：edges 的新列、存档往返
    script = {('毛利率', S(doc, 2)): [['原材料价格']], ('收入', S(doc, 3)): [['渠道下沉', '新品']],
              ('收入', S(doc, 5)): [['品牌升级', '渠道下沉']], ('净利润', S(doc, 6)): [['长期战略', '品牌升级']]}
    reps = synth_reports((('RX0001', CTX_SENTS), ('RX0002', [(1, 1, long_prev), (1, 2, long_tgt), (1, 3, long_next)])))
    script[('收入', S(dl, 2))] = [['前文结尾', '前文开头', '后文开头', '新品放量']]
    lib = tmp / 'ctx_lib'
    c1 = FakeClient(script=script)
    run(lib, c1, reports=reps, rules=rules, depth=1)
    o1 = read_outputs(lib)
    e = o1['edges']
    cols = list(e.columns)
    got = sorted(zip(e.report_id, e.effect, e.cause, e.sent_id, e.factor_sent_id))
    want = sorted([('RX0001', '毛利率', '原材料价格', 2, 1), ('RX0001', '收入', '渠道下沉', 3, 4), ('RX0001', '收入', '新品', 3, 4),
                   ('RX0001', '收入', '品牌升级', 5, 5), ('RX0001', '收入', '渠道下沉', 5, 4), ('RX0001', '净利润', '长期战略', 6, 7),
                   ('RX0001', '净利润', '品牌升级', 6, 6), ('RX0002', '收入', '前文结尾', 2, 1), ('RX0002', '收入', '后文开头', 2, 3),
                   ('RX0002', '收入', '新品放量', 2, 2)])
    shows = {('RX0001', i + 1): s['show'] for i, s in enumerate(doc.sents)} | {('RX0002', i + 1): s['show'] for i, s in enumerate(dl.sents)}
    check(cols == X.EDGE_COLS and cols.index('factor_sent_id') == cols.index('sentence') + 1
          and cols.index('factor_sentence') == cols.index('sentence') + 2 and cols[:9] == ['report_id', 'stock_code', 'cause', 'effect',
                                                                                         'layer', 'sent_id', 'logic_words', 'raw_factor', 'sentence'],
          'edges.parquet：原有九列不动，factor_sent_id、factor_sentence 紧跟在 sentence 后面')
    check(got == want, f'edges：因素出自上一句、下一句、目标句的边证据和 factor_sent_id 都对（实际：{got}）')
    check(all(fs == shows[(r, int(f))] and s == shows[(r, int(i))] and ((f == i) == (fs == s) or s == fs)
              for r, i, f, s, fs in zip(e.report_id, e.sent_id, e.factor_sent_id, e.sentence, e.factor_sentence))
          and all(fs == s for i, f, s, fs in zip(e.sent_id, e.factor_sent_id, e.sentence, e.factor_sentence) if i == f)
          and e.factor_sent_id.dtype == e.sent_id.dtype
          and e[e.cause == '前文结尾'].factor_sentence.iloc[0] == long_prev,
          'edges：factor_sentence 是因素所在句的全文显示写法（截短过的上一句也写全文）；因素在目标句里时 factor_sent_id = sent_id、'
          'factor_sentence = sentence')
    arch = json.loads((lib / 'cache' / 'reports' / 'RX0001.json').read_text(encoding='utf-8'))['result']
    check(all({'factor_sent_id', 'factor_sentence'} <= set(x) for x in arch['edges'])
          and sorted((x['effect'], x['cause'], x['sent_id'], x['factor_sent_id']) for x in arch['edges'])
          == sorted(w[1:] for w in want if w[0] == 'RX0001')
          and arch['rejected_by_reason'] == {} ,
          '存档的边证据里也记 factor_sent_id、factor_sentence')
    arch2 = json.loads((lib / 'cache' / 'reports' / 'RX0002.json').read_text(encoding='utf-8'))['result']
    check(arch2['rejected_by_reason'] == {m.R_NOT_IN_SENT: 1}, '存档的被拒统计：只出现在被截掉部分的因素记“不是目标句或前后句的连续片段”')
    c2 = FakeClient(default=no_request)
    run(lib, c2, reports=synth_reports((('RX0001', CTX_SENTS), ('RX0002', [(1, 1, long_prev), (1, 2, long_tgt), (1, 3, long_next)]))),
        rules=rules, depth=1)
    check(c2.n == 0 and same_outputs(o1, read_outputs(lib)), '存档往返：重跑读回存档、0 次请求，四张表（含新列）不变')
    for p in (lib / 'cache' / 'reports').glob('*.json'):
        p.unlink()
    c3 = FakeClient(default=no_request)
    run(lib, c3, reports=synth_reports((('RX0001', CTX_SENTS), ('RX0002', [(1, 1, long_prev), (1, 2, long_tgt), (1, 3, long_next)]))),
        rules=rules, depth=1)
    check(c3.n == 0 and same_outputs(o1, read_outputs(lib)), '删掉存档后全部走调用缓存重建：0 次请求，四张表不变')
    # 模型名或思考强度不同（2026-11-30 起不同模型的结果混用）：存档照样有效、0 次请求，结果不变
    c4 = FakeClient(default=no_request)
    run(lib, c4, reports=synth_reports((('RX0001', CTX_SENTS), ('RX0002', [(1, 1, long_prev), (1, 2, long_tgt), (1, 3, long_next)]))),
        rules=rules, depth=1, model='another-model')
    c5 = FakeClient(default=no_request)
    run(lib, c5, reports=synth_reports((('RX0001', CTX_SENTS), ('RX0002', [(1, 1, long_prev), (1, 2, long_tgt), (1, 3, long_next)]))),
        rules=rules, depth=1, effort='high')
    check(c4.n == 0 and c5.n == 0 and same_outputs(o1, read_outputs(lib)),
          '换模型名、换思考强度：已有存档仍有效（混用），0 次请求，四张表不变')
    rc = list(o1['reports'].columns)
    rp5 = read_outputs(lib)['reports']
    check(rc == X.REPORT_COLS and rc.index('model') == rc.index('reasoning_tokens') + 1 and rc[-2:] == ['model', 'reasoning_effort']
          and (o1['reports'].model == TEST_MODEL).all() and (o1['reports'].reasoning_effort == TEST_EFFORT).all()
          and arch['stats']['model'] == TEST_MODEL and arch['stats']['reasoning_effort'] == TEST_EFFORT
          and (rp5.model == TEST_MODEL).all() and (rp5.reasoning_effort == TEST_EFFORT).all(),
          'reports.parquet 的 model、reasoning_effort 紧跟在 reasoning_tokens 后面，取这篇实际用的值（存档的 stats 里也记）；'
          '换思考强度后读回的存档仍记原来的')
    c6 = FakeClient(script=script)
    run(tmp / 'ctx_lib_noeffort', c6, reports=synth_reports((('RX0001', CTX_SENTS),)), rules=rules, depth=1, effort=None)
    rp6 = read_outputs(tmp / 'ctx_lib_noeffort')['reports']
    check(c6.n > 0 and len(rp6) == 1 and rp6.reasoning_effort.tolist() == [''] and rp6.model.tolist() == [TEST_MODEL],
          '思考强度为空（None）时 reports 的 reasoning_effort 填空字符串')


# ---------------------------------------------------------------- 4. 真实研报（假回复）
REAL_IDS = ('75B0C69E-8963-53B1-952E-0EDC058081B2', '20335533-3710-5A33-83ED-911489212BB2')  # 国泰君安 20240830、上海证券 20240321（比亚迪）


def test_real(tmp):
    rules = m.Rules()
    df = load_sentences('v4', list(REAL_IDS))
    for rid in REAL_IDS:
        d = df[df.report_id == rid]
        rows = list(zip(d.sent_id, d.para_id, d.sent_in_para, d.text))
        doc = m.Doc(rid, rows, rules)
        out = Path(tmp) / f'real_{rid[:8]}'
        client = FakeClient(default=generic_default)
        ctx = new_ctx(out, rules, client)
        try:
            res = m.expand(doc, CAP, ctx.call_many)
        finally:
            ctx.close()
        users = [parse_user(u) for u in client.users]
        check(all(lws and all(w in doc.logic_words for w in lws.split('、')) for _, lws, _ in users), f'{rid[:8]}：每次提问带的逻辑词都来自清单')
        expect = {(c['task']['target'], c['task']['sentence']): m.LW_SEP.join(doc.sent(c['task']['sid'])['lw']) for c in res['calls']}
        keys = {(c['task']['target'], c['task']['sid']) for c in res['calls']}
        check(len(keys) == len(res['calls']) and len(users) <= len(res['calls']) and all(expect.get((t, s)) == lws for t, lws, s in users),
              f'{rid[:8]}：每个（目标词, 句子）只问一次，User 里的逻辑词就是这句的逻辑词列表')
        l0 = m.layer0(doc)[0]
        got0 = [(c['task']['target'], c['task']['sid']) for c in res['calls'] if c['task']['layer'] == 0]
        check(got0 == [(t['target'], t['sid']) for t in l0], f'{rid[:8]}：第 0 层的调用与 layer0 一致（{len(l0)} 次），全流程共 {len(res["calls"])} 次')
        for k in (1, 2, 3):
            rk = m.expand(doc, CAP, generic_many, depth=k)
            problems = truncation_problems(rk, res, k)
            check(not problems, f'{rid[:8]}：深度 {k} 的结果是不限深度的结果截到前 {k} 层（调用 {len(rk["calls"])} 次、'
                                f'加深一层要问 {rk["pending_calls"]} 次）' + (f'；问题：{problems[:3]}' if problems else ''))
        r1 = m.expand(doc, CAP, generic_many, depth=1)
        check(len(r1['calls']) == len(l0), f'{rid[:8]}：深度 1 的调用数就是第 0 层的调用数（{len(l0)}）')


# ---------------------------------------------------------------- 11. 不同模型的结果混用
DOC_M = DOC_A[:6] + [(6, 1, '海外订单放量推动收入高增，进而带动利润改善。'), (6, 2, '费用率下降使得净利润提升。')]  # 前 5 句的调用和 RA0001 完全相同


def empty_default(target, lws, sentence):
    return []


def test_mixing(tmp, rules):
    """2026-11-30：不同模型的结果混用。模型 A 先做 RA0001，再换模型 B 做 RA0001 + RM0001（前 5 句的调用和 RA0001 相同）+ RB0002。"""
    lib = Path(tmp) / 'mix'
    L = X.DagOut(lib)
    ra, rm, rb = synth_reports((('RA0001', DOC_A), ('RM0001', DOC_M), ('RB0002', DOC_B)))
    ca = FakeClient(default=generic_default)
    run(lib, ca, reports=[ra], rules=rules, depth=1, model='model-A', effort='low')
    oa = read_outputs(lib, False)
    check(ca.n > 0 and (oa['calls'].model == 'model-A').all() and (oa['calls'].reasoning_effort == 'low').all()
          and oa['reports'].model.tolist() == ['model-A'] and X.CALL_COLS[-3:] == ['model', 'reasoning_effort', 'cache_hit'],
          '纯模型 A：calls 的 model、reasoning_effort（在 cache_hit 前面）和 reports 的 model 都是 A')
    arch_a = json.loads((L.reports / 'RA0001.json').read_text(encoding='utf-8'))
    check(arch_a['archive_version'] == 5 == PKG.ARCHIVE_VERSION and all(c['model'] == 'model-A' and c['reasoning_effort'] == 'low'
                                                                          for c in arch_a['result']['calls']),
          '新写的存档是版本 5，每次调用记 model、reasoning_effort')

    reps = synth_reports((('RA0001', DOC_A), ('RM0001', DOC_M), ('RB0002', DOC_B)))
    cb = FakeClient(default=empty_default)
    res = run(lib, cb, reports=reps, rules=rules, depth=1, model='model-B', effort='high')
    ob = read_outputs(lib, False)
    ob_n = read_outputs(lib)  # 不含 cache_hit，后面比对用
    cl, rp = ob['calls'], ob['reports'].set_index('report_id')
    cm, crb = cl[cl.report_id == 'RM0001'], cl[cl.report_id == 'RB0002']
    marc = json.loads((L.reports / 'RM0001.json').read_text(encoding='utf-8'))['result']
    n_a, n_b = int((cm.model == 'model-A').sum()), int((cm.model == 'model-B').sum())
    want_label = '、'.join(x for _, x in sorted([(-n_a, 'model-A'), (-n_b, 'model-B')]))
    check(cl[cl.report_id == 'RA0001'].cache_hit.isna().all() and (cl[cl.report_id == 'RA0001'].model == 'model-A').all()
          and n_a > 0 and n_b > 0 and cb.n == n_b + len(crb) and res['counts']['hits_other'] == n_a
          and (cm.cache_hit == (cm.model == 'model-A')).all()
          and set(cm[cm.model == 'model-A'].reasoning_effort) == {'low'} and set(cm[cm.model == 'model-B'].reasoning_effort) == {'high'},
          f'换模型 B：RA0001 的模型 A 存档仍有效（读存档）；RM0001 里模型 A 已缓存的 {n_a} 次调用直接命中（记模型 A、思考强度 low），'
          f'只有没问过的 {n_b} 次用模型 B 发请求（记模型 B、high）；请求数 = {cb.n}')
    ra_res = {(c['target'], c['sent_id']): c['result'] for c in arch_a['result']['calls']}
    a_calls = [c for c in marc['calls'] if c['model'] == 'model-A']
    check(all(c['result'] == [] for c in marc['calls'] if c['model'] == 'model-B')
          and all(c['result'] == ra_res[(c['target'], c['sent_id'])] for c in a_calls) and len(set(map(str, ra_res.values()))) > 1,
          '命中别的模型的缓存时，回复取那条记录的（和模型 A 在 RA0001 里的回复逐条相同），新请求的回复来自模型 B（假客户端 B 全回空）')
    check(rp.loc['RA0001', 'model'] == 'model-A' and rp.loc['RB0002', 'model'] == 'model-B' and rp.loc['RB0002', 'reasoning_effort'] == 'high'
          and rp.loc['RM0001', 'model'] == want_label and marc['stats']['model'] == want_label and (crb.model == 'model-B').all()
          and rp.loc['RM0001', 'reasoning_effort'] in ('low、high', 'high、low'),
          f'reports 的 model：纯 A、纯 B，混用的按调用次数从多到少用顿号连接（{want_label}）；stats 里同样')
    logt = L.log.read_text(encoding='utf-8')
    check('库里各模型：' in logt and f'{want_label}（混用） 1 篇' in logt,
          '运行结束的总结里写库里各模型各多少篇（混用的标“混用”）')
    check('只用于这次新发的请求，已有存档和调用缓存里别的模型的结果照常使用' in logt and f'其中别的模型或思考强度的 {n_a}' in logt,
          '日志开头说明 .env 的模型只用于新请求；结束时写命中缓存里别的模型的次数')

    # 再换模型 C：全部存档仍有效，0 次请求
    cc = FakeClient(default=no_request)
    run(lib, cc, reports=synth_reports((('RA0001', DOC_A), ('RM0001', DOC_M), ('RB0002', DOC_B))), rules=rules, depth=1,
        model='model-C', effort='')
    check(cc.n == 0 and same_outputs(ob_n, read_outputs(lib)),
          '换模型 C：模型 A、B 写的存档（版本 5）全部仍有效，0 次请求，四张表不变')

    # 删掉存档后用模型 C 重建：全部从 A、B 的缓存来
    for p in L.reports.glob('*.json'):
        p.unlink()
    cd = FakeClient(default=no_request)
    run(lib, cd, reports=synth_reports((('RA0001', DOC_A), ('RM0001', DOC_M), ('RB0002', DOC_B))), rules=rules, depth=1,
        model='model-C', effort='')
    od = read_outputs(lib, False)
    check(cd.n == 0 and od['calls'].cache_hit.all() and set(od['calls'].model) == {'model-A', 'model-B'}
          and same_outputs(ob_n, read_outputs(lib)),
          '删掉存档后用模型 C 重建：全部调用从模型 A、B 的缓存命中、0 次请求，calls 记原来的模型，四张表不变')

    # 同一输入两个模型都有记录：优先当前模型；第三个模型取文件里最先出现的
    rec_a = next(r for r in map(json.loads, (L.cache / X.CACHE_NAME).read_text(encoding='utf-8').splitlines()) if r['model'] == 'model-A')
    task = {k: rec_a[k] for k in ('target', 'sentence', 'logic_words', 'prev', 'next')}
    cx = new_ctx(lib, rules, FakeClient(default=no_request), model='model-B', effort='high')
    first = cx.call(task)
    cx.cache.put({**rec_a, 'key': X.call_key(cx.sig, task), 'model': 'model-B', 'reasoning_effort': 'high', 'result': ['模型B的回复']})
    cx.close()
    got = {}
    for mo, ef in (('model-B', 'high'), ('model-A', 'low'), ('model-Z', 'low')):
        cy = new_ctx(lib, rules, FakeClient(default=no_request), model=mo, effort=ef)
        got[mo] = cy.call(task)
        cy.close()
    check(first['model'] == 'model-A' and all(got[mo]['model'] == 'model-A' and got[mo]['result'] == rec_a['result']
                                                for mo in ('model-B', 'model-A', 'model-Z')),
          '同一输入两个模型都有记录（文件里先 A 后 B）：不管当前模型是 A、B 还是第三个，都取文件里最先出现的那条（A 的）')
    for p in L.reports.glob('*.json'):
        p.unlink()
    ce = FakeClient(default=no_request)
    run(lib, ce, reports=synth_reports((('RA0001', DOC_A), ('RM0001', DOC_M), ('RB0002', DOC_B))), rules=rules, depth=1,
        model='model-B', effort='high')
    oe = read_outputs(lib, False)['calls']
    row_e = oe[(oe.report_id == 'RA0001') & (oe.target == task['target'])
               & (oe.sent_id.isin([c['sent_id'] for c in arch_a['result']['calls'] if c['target'] == task['target']]))]
    check(ce.n == 0 and same_outputs(ob_n, read_outputs(lib)) and (oe[oe.report_id == 'RA0001'].model == 'model-A').all() and len(row_e) > 0,
          '先 A 后 B 的同一输入：当前模型是 B 时删掉存档重建，仍取 A 的回复、0 次请求，四张表和原来相同')
    cz = new_ctx(lib, rules, FakeClient(default=no_request), model='model-Z')
    bad_key = {**rec_a, 'key': 'deadbeefdeadbeef'}
    no_prev = {k: v for k, v in rec_a.items() if k != 'prev'}
    other_temp = {**rec_a, 'key': X.call_key(src.llm.text_hash(rules.prompt['System'], rules.prompt['User'], 'model-A', 'low',
                                                               'temperature=0.7'), task)}
    idx = (cz.rec_any_key(rec_a), cz.rec_any_key(bad_key), cz.rec_any_key(no_prev), cz.rec_any_key(other_temp))
    cz.close()
    check(idx[0] == cz.any_key(task) and idx[1:] == (None, None, None),
          '不含模型的索引只收键能按自己记的模型和当前提示词、温度重算对上的记录（更早的提示词、别的温度、缺 prev 的不收）')

    # 旧格式（版本 4）的存档：用它自己记的模型验指纹
    lib4 = Path(tmp) / 'mix_v4'
    L4 = X.DagOut(lib4)
    run(lib4, FakeClient(default=generic_default), reports=synth_reports((('RA0001', DOC_A), ('RB0002', DOC_B))), rules=rules, depth=1,
        model='glm-old', effort='low')
    o4 = read_outputs(lib4)
    for rid, rep in zip(('RA0001', 'RB0002'), synth_reports((('RA0001', DOC_A), ('RB0002', DOC_B)))):
        p = L4.reports / f'{rid}.json'
        obj = json.loads(p.read_text(encoding='utf-8'))
        for c in obj['result']['calls']:
            del c['model'], c['reasoning_effort']
        obj['archive_version'] = 4
        obj['sig'] = X.LegacySigs(rules, 1)(rep, 'glm-old', 'low')
        p.write_text(json.dumps(obj, ensure_ascii=False), encoding='utf-8')
    before = file_hashes(sorted(L4.reports.glob('*.json')))
    c4 = FakeClient(default=no_request)
    run(lib4, c4, reports=synth_reports((('RA0001', DOC_A), ('RB0002', DOC_B))), rules=rules, depth=1, model='deepseek-new', effort='low')
    o4b = read_outputs(lib4)
    check(c4.n == 0 and same_outputs(o4, o4b) and (o4b['calls'].model == 'glm-old').all() and file_hashes(sorted(L4.reports.glob('*.json'))) == before,
          '旧格式（版本 4）存档：换了当前模型仍按它自己记的模型验指纹通过，0 次请求，四张表不变（calls 的模型用 stats 里的补上），存档文件没被改写')
    ra4, ra4_mod = synth_reports((('RA0001', DOC_A),))[0], synth_reports((('RA0001', DOC_A[:-1] + [(5, 2, DOC_A[-1][2] + '改')]),))[0]
    obj = json.loads((L4.reports / 'RA0001.json').read_text(encoding='utf-8'))
    leg = X.LegacySigs(rules, 1)
    base5 = X.archive_base(rules, 1)
    ok = X.read_archive(L4, ra4, X.archive_sig(ra4, base5), leg)
    bad_sent = X.read_archive(L4, ra4_mod, X.archive_sig(ra4_mod, base5), leg)
    bad_depth = X.read_archive(L4, ra4, X.archive_sig(ra4, X.archive_base(rules, 2)), X.LegacySigs(rules, 2))
    no_legacy = X.read_archive(L4, ra4, X.archive_sig(ra4, base5), None)
    obj['result']['stats']['model'] = 'someone-else'
    (L4.reports / 'RA0001.json').write_text(json.dumps(obj, ensure_ascii=False), encoding='utf-8')
    bad_model = X.read_archive(L4, ra4, X.archive_sig(ra4, base5), leg)
    check(ok and not bad_sent and not bad_depth and not no_legacy and not bad_model,
          '旧格式存档：其余成分变了（句子文字、深度）照样判无效；stats 里记的模型对不上指纹时无效；新指纹不认旧格式')

    # --retry-failed 用当前模型
    libr = Path(tmp) / 'mix_retry'
    ra_r = synth_reports((('RA0001', DOC_A),))
    doc = m.Doc('RA0001', ra_r[0].rows, rules)
    bad = ('收入', doc.sent(1)['show'])
    run(libr, FakeClient(script={bad: [RuntimeError('接口连续 6 次没有成功（假）')]}, default=generic_default), reports=ra_r,
        rules=rules, depth=1, model='model-A', effort='low')
    o_r1 = read_outputs(libr)['calls']
    crr = FakeClient(default=generic_default)
    run(libr, crr, reports=synth_reports((('RA0001', DOC_A),)), rules=rules, depth=1, model='model-B', effort='high', retry_failed=True)
    o_r2 = read_outputs(libr)
    fr = o_r1[o_r1.failed]
    row = o_r2['calls'][(o_r2['calls'].target == '收入') & (o_r2['calls'].sent_id == 1)]
    others = o_r2['calls'].drop(row.index)
    check(len(fr) == 1 and fr.model.tolist() == ['model-A'] and crr.n == 1 and row.model.tolist() == ['model-B']
          and not row.failed.any() and (others.model == 'model-A').all()
          and o_r2['reports'].model.tolist() == ['model-A、model-B'] and o_r2['reports'].n_failed_calls.tolist() == [0],
          '未完成的调用记当时的模型（A）；--retry-failed 用当前模型（B）重问那 1 次，其余从 A 的缓存来，reports 记“model-A、model-B”')

    # 没有调用的研报：model、reasoning_effort 为空（结果不出自任何模型）
    libz = Path(tmp) / 'mix_zero'
    run(libz, FakeClient(default=no_request), reports=synth_reports((('RZ0001', [(1, 1, '公司举办了年度客户答谢会。')]),)), rules=rules,
        depth=1, model='model-A', effort='low')
    rz = read_outputs(libz)['reports']
    check(rz.n_calls.tolist() == [0] and rz.model.tolist() == [''] and rz.reasoning_effort.tolist() == ['']
          and '库里各模型：（没有调用） 1 篇' in X.DagOut(libz).log.read_text(encoding='utf-8'),
          '没有调用的研报：reports 的 model、reasoning_effort 为空字符串，总结里记“（没有调用）”')


# ---------------------------------------------------------------- 10. 动态并发
@contextlib.contextmanager
def patched(mod, **kw):
    """临时改模块常量（X 的判定参数等），退出时改回。"""
    old = {k: getattr(mod, k) for k in kw}
    for k, v in kw.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(mod, k, v)


def wait_until(cond, timeout=3.0):
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(0.005)
    return cond()


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def test_adaptive_params(rules):
    check((PKG.ADAPTIVE, PKG.WORKERS_START, PKG.WORKERS_STEP, PKG.WORKERS_CUT, PKG.WORKERS_MIN, PKG.ADAPT_EVERY, PKG.SLOW_SECONDS,
           PKG.SLOW_SHARE, PKG.SLOW_MEAN_RATIO, PKG.ADAPT_MIN_SAMPLES) == (True, 20, 10, 0.5, 5, 60, 45, 0.15, 2.0, 10)
          and (X.BASE_SMOOTH, X.BUSY_SHARE, X.MEAN_FLOOR, X.KEEP_MARGIN) == (0.3, 0.8, 20, 1)
          and not hasattr(X, 'RETRY_SHARE') and not hasattr(X, 'RETRY_MIN'),
          '动态并发的参数：默认打开，从 20 起、加 10、乘 0.5、下限 5、每 60 秒评估、慢请求 45 秒、占比 15%、平均用时 2 倍、样本至少 10；'
          '基准平滑系数 0.3、用满 = 80%、平均用时另要求 ≥ 20 秒；接口重发不再是判定条件（RETRY_SHARE、RETRY_MIN 已删）')
    check(inspect.signature(X.main).parameters['adaptive'].default is None
          and inspect.signature(X.run_reports).parameters['adaptive'].default is None
          and inspect.signature(X.Ctx).parameters['adaptive'].default is False,
          'main、run_reports 的 adaptive 默认 None（取 ADAPTIVE）；直接建 Ctx 时默认固定并发')
    b0, s0 = X.archive_base(rules, 1), X.call_sig(rules, TEST_MODEL, TEST_EFFORT)
    with patched(X, ADAPTIVE=False, WORKERS_START=3, WORKERS_STEP=1, WORKERS_CUT=0.9, WORKERS_MIN=1, ADAPT_EVERY=1, SLOW_SECONDS=1,
                 SLOW_SHARE=0.5, SLOW_MEAN_RATIO=5, ADAPT_MIN_SAMPLES=1):
        same = X.archive_base(rules, 1) == b0 and X.call_sig(rules, TEST_MODEL, TEST_EFFORT) == s0
    check(same, '动态并发的参数不进存档指纹、不进调用缓存键')
    check(X.start_limit(100) == 20 and X.start_limit(8) == 8 and X.start_limit(20) == 20 and X.floor_limit(100) == 5
          and X.floor_limit(3) == 3,
          '初始并发 = min(20, 上限)（上限 8 时从 8 开始）；下限 = min(5, 上限)')
    check(X.conc_text(100, True).startswith('并发从 20 起动态调整，上限 100，每 60 秒评估一次')
          and X.conc_text(100, False) == '固定并发 100（--no-adaptive）',
          f'日志开头的并发说明：{X.conc_text(100, True)}；固定并发：{X.conc_text(100, False)}')


def test_judge():
    J = X.judge
    fast = [8.0] * 30
    d = J(20, 100, [8.0] * 5, [50.0] * 4, 0, 20, None)
    check(d['verdict'] == '数据不足' and d['limit'] == 20 and not d['new_window'] and d['base'] is None and d['n'] == 9,
          '判定：样本 9 个（已返回 5 + 仍在途 4）< 10 → 数据不足，并发不变、基准不变、不记调整')
    d = J(20, 100, fast, [], 0, 18.0, None)
    check(d['verdict'] == '正常' and d['limit'] == 30 and d['new_window'] and d['base'] == 8.0,
          '判定：正常且在途平均 18 ≥ 20 的 80% → 并发 20 → 30，记一次调整；第一次判正常时基准直接取当次平均（8 秒）')
    d = J(20, 100, fast, [], 0, 15.9, 8.0)
    check(d['verdict'] == '正常' and d['limit'] == 20 and not d['new_window'] and '不到限额的 80%' in d['why'],
          '判定：正常但在途平均 15.9 < 16（没用满，比如快跑完了）→ 并发不变、不记调整')
    d1, d2 = J(100, 100, fast, [], 0, 100, 8.0), J(95, 100, fast, [], 0, 95, 8.0)
    check(d1['limit'] == 100 and not d1['new_window'] and '已到上限' in d1['why'] and d2['limit'] == 100 and d2['new_window'],
          '判定：已在上限 100 时不再加；95 时加到 100 为止（不超过上限）')
    slow = [8.0] * 85 + [50.0] * 10  # 已返回 95 个，其中 10 个 ≥ 45 秒；另有 5 个仍在途（已等 46 秒）→ 慢 15 / 100
    d = J(100, 100, slow, [46.0] * 5, 0, 100, 8.0)
    d_not = J(100, 100, [8.0] * 86 + [50.0] * 10, [46.0] * 4, 0, 100, 8.0)
    check(d['verdict'] == '明显降速' and d['n_slow'] == 15 and abs(d['share'] - 0.15) < 1e-12 and d['limit'] == 50 and d['new_window']
          and d['base'] == 8.0 and d['why'] == '慢请求占比 ≥ 15%' and d_not['verdict'] == '正常' and d_not['n_slow'] == 14,
          '判定：慢请求（已返回且用时 ≥ 45 秒 + 仍在途的）占比 15% → 明显降速，并发 100 → 50，基准不更新；14% 不触发')
    dr = J(30, 100, fast, [], 10000, 30, 8.0)
    check(dr['verdict'] == '正常' and dr['retries'] == 10000 and dr['limit'] == 40,
          '判定：接口重发次数再多（1 万次）也不触发减半，只记在结果里写进日志')
    dm = J(40, 100, [10.0] * 10, [50.0] * 2, 0, 40, None)
    check(abs(dm['mean'] - 200 / 12) < 1e-9, '平均用时 = 样本全体的平均：已返回的用实际用时，仍在途的用已等的秒数（(10×10 + 50×2) / 12）')
    d = J(40, 100, [21.0] * 20, [], 0, 40, 10.5)
    dl = J(40, 100, [19.0] * 20, [], 0, 40, 9.0)
    dn = J(40, 100, [20.9] * 20, [], 0, 40, 10.5)
    d0 = J(40, 100, [21.0] * 20, [], 0, 40, None)
    di = J(40, 100, [15.0] * 18, [70.0] * 2, 0, 40, 10.0)  # 慢请求只占 10%，但在途的两个把平均拉到 20.5 秒
    check(d['verdict'] == '明显降速' and d['why'] == '平均用时 ≥ 基准的 2 倍' and d['limit'] == 20 and dl['verdict'] == '正常'
          and dn['verdict'] == '正常' and d0['verdict'] == '正常' and di['verdict'] == '明显降速' and di['why'] == '平均用时 ≥ 基准的 2 倍',
          '判定：平均 21 秒 ≥ 基准 10.5 的 2 倍且 ≥ 20 秒 → 明显降速；平均 19 秒是基准 9 的 2 倍多但不到 20 秒 → 不触发；'
          '不到 2 倍不触发；还没有基准时不看这一条；仍在途的按已等秒数计入平均、也能触发')
    allslow = [50.0] * 20
    cuts = [J(k, 100, allslow, [], 0, k, 8.0)['limit'] for k in (25, 11, 9, 6, 5)]
    d5 = J(5, 100, allslow, [], 0, 5, 8.0)
    dc = J(3, 3, allslow, [], 0, 3, 8.0)
    check(cuts == [12, 5, 5, 5, 5] and d5['verdict'] == '明显降速' and d5['new_window'] and dc['limit'] == 3,
          f'判定：减半向下取整（25 → 12），不低于下限 5（11、9、6 → 5，已在 5 保持 5、仍记为调整）；上限 3 小于下限时保持 3（{cuts}）')
    b1 = J(20, 100, [10.0] * 20, [], 0, 0, None)['base']
    b2 = J(20, 100, [18.0] * 20, [], 0, 0, b1)['base']
    b3 = J(20, 100, [5.0] * 10, [99.0] * 5, 0, 0, b2)  # 慢请求 5/15 → 明显降速，基准不变
    b4 = J(20, 100, [6.0] * 10, [46.0], 0, 0, b2)  # 慢 1/11 → 正常，平均 (60 + 46) / 11
    check(b1 == 10.0 and abs(b2 - 12.4) < 1e-9 and b3['verdict'] == '明显降速' and b3['base'] == b2
          and b4['verdict'] == '正常' and abs(b4['base'] - (0.3 * 106 / 11 + 0.7 * b2)) < 1e-9,
          '基准的指数平滑：第一次正常取 10 秒，第二次 0.3×18 + 0.7×10 = 12.4 秒；明显降速时基准不变；正常时按样本全体的平均更新')
    with patched(X, WORKERS_START=20):
        check(X.start_limit(12) == 12, '上限 12 小于初始并发 20 时从 12 开始')
    lines = [X.adapt_line(J(20, 100, fast, [], 0, 19.6, None), 60, 412, False),
             X.adapt_line(J(100, 100, slow, [46.0] * 5, 7, 99.0, 8.0), 60, 120, True),
             X.adapt_line(J(30, 100, [8.0] * 4, [], 0, 3.0, 8.0), 60, 4, True),
             X.adapt_line(J(5, 100, allslow, [], 0, 5, 8.0), 60, 20, False)]
    check(all(x.startswith('并发调整：最近 60 秒完成 ') for x in lines)
          and lines[0].startswith('并发调整：最近 60 秒完成 412 次（6.9 次/秒），接口重发 0 次；45–105 秒前发出的请求 30 个')
          and lines[0].endswith('→ 正常，并发 20 → 30')
          and lines[1].endswith('→ 明显降速（慢请求占比 ≥ 15%），并发 100 → 50') and '慢请求 15 个（15.0%）' in lines[1]
          and '接口重发 7 次；45–105 秒前（且在上次调整之后）发出的请求 100 个（已返回 95、仍在途 5）' in lines[1]
          and lines[2].endswith('样本只有 4 个（不到 10 个） → 数据不足，并发保持 30') and lines[3].endswith('并发已在下限 5，保持'),
          '“并发调整：”一行的写法：' + ' ／ '.join(lines[:3]))


def test_gate_window():
    """样本口径（假时钟、不开线程、真实的 45 / 60 秒参数）：只看 45–105 秒前、且在上次调整之后发出的请求。"""
    # 1. 刚发出的请求不稀释占比
    clk = FakeClock()
    g = X.Gate(300, clock=clk)
    lines = []
    with patched(X, log=lines.append):
        a = X.Adapter(g, object(), 300, every=60, thread=False)
        old = [g.acquire() for _ in range(20)]  # t=0 发出 20 个
        clk.t = 1
        for tok in old[:16]:  # 16 个 1 秒返回，4 个一直卡着
            g.release(tok)
        clk.t = 50
        new = [g.acquire() for _ in range(200)]  # 不到 45 秒前发出的 200 个快请求
        clk.t = 51
        for tok in new:
            g.release(tok)
        clk.t = 60
        d = a.evaluate()
    diluted = X.judge(300, 300, [1.0] * 216, [60.0] * 4, 0, 0.0, None)
    check(d['n'] == 20 and d['n_slow'] == 4 and abs(d['share'] - 0.2) < 1e-12 and d['verdict'] == '明显降速' and d['limit'] == 150
          and diluted['verdict'] == '正常' and '45–105 秒前发出的请求 20 个（已返回 16、仍在途 4）' in lines[0],
          '样本只含 45–105 秒前发出的：成熟的 20 个里 4 个卡住、另有 200 个刚发出的快请求 → 占比按 20% 算、判明显降速'
          '（全算进来是 4/220、会判正常）')

    # 2. 在上限长时间不调整时样本不累积：先正常 20 轮，再出现两成卡住，一两轮内判明显降速；旧记录被清掉
    clk = FakeClock()
    g = X.Gate(100, clock=clk)
    with patched(X, log=lambda s: None):
        a = X.Adapter(g, object(), 100, every=60, thread=False)
        due, issued, bad_from, k_bad, max_rec, evals = [], 0, 1201, 0, 0, []
        for t in range(1, 1500):
            clk.t = t
            keep = []
            for end, tok in due:
                if end <= t:
                    g.release(tok)
                else:
                    keep.append((end, tok))
            due = keep
            if t % 60 == 0:
                max_rec = max(max_rec, len(g.records))
                e = a.evaluate()
                evals.append((t, e['verdict'], e['n'], e['share']))
                if e['verdict'] == '明显降速':
                    break
            while g.n < g.limit:
                tok = g.acquire()
                issued += 1
                dur = 2
                if t >= bad_from:
                    k_bad += 1
                    dur = 100 if k_bad % 5 == 0 else 2  # 两成卡住 100 秒
                due.append((t + dur, tok))
    before = [x for x in evals if x[0] < bad_from]
    first_cut = next((x for x in evals if x[1] == '明显降速'), None)
    check(len(before) == 20 and all(v == '正常' for _, v, _, _ in before) and max(n for _, _, n, _ in before) <= 3100
          and first_cut is not None and first_cut[0] <= bad_from - 1 + 120,
          f'在上限 100 跑 20 分钟（每轮都正常、样本每轮约 3000 个、不累积）后出现两成卡住：'
          f'第 {first_cut and (first_cut[0] - bad_from + 1) // 60} 轮就判明显降速（慢请求 {first_cut and first_cut[3]:.1%}）')
    check(issued > 50000 and max_rec <= 6000,
          f'闸门的请求记录定期清掉：发出 {issued} 个请求后记录最多 {max_rec} 个（约 106 秒内发出的数）')

    # 3. 调整之前发出、之后才返回或仍在途的慢请求不进样本，不会连续减半
    clk = FakeClock()
    g = X.Gate(20, clock=clk)
    lines = []
    with patched(X, log=lines.append):
        a = X.Adapter(g, object(), 100, every=60, thread=False)
        stuck = [g.acquire() for _ in range(20)]  # t=0：20 个全卡住
        clk.t = 60
        e1 = a.evaluate()  # 20 个都在途、已等 60 秒 → 明显降速 20 → 10
        clk.t = 70
        for tok in stuck[:15]:  # 15 个在调整之后才返回（各用了 70 秒）
            g.release(tok)
        b1 = [g.acquire() for _ in range(5)]  # 在途降到 5，放进 5 个新的（限额 10）
        clk.t = 72
        for tok in b1:
            g.release(tok)
        b2 = [g.acquire() for _ in range(5)]
        clk.t = 74
        for tok in b2:
            g.release(tok)
        clk.t = 100
        for tok in stuck[15:18]:  # 又有 3 个在调整之后才返回（各 100 秒）；还剩 2 个仍在途
            g.release(tok)
        clk.t = 120
        e2 = a.evaluate()
    check(e1['verdict'] == '明显降速' and e1['limit'] == 10 and e2['n'] == 10 and e2['n_slow'] == 0 and e2['verdict'] == '正常'
          and a.downs == 1 and g.limit == 10 and '（且在上次调整之后）' in lines[1] and g.max_over <= 0,
          '调整之前发出、调整之后才返回（18 个）或仍在途（2 个）的慢请求不进样本：下一轮样本只有调整之后发出的 10 个、慢请求 0 个 → '
          '正常，不会连续减半；日志写明“且在上次调整之后”')

    # 4. 接口重发次数只写进日志
    clk = FakeClock()
    g = X.Gate(20, clock=clk)
    cl = type('C', (), {'http_retries': 50})()
    lines = []
    with patched(X, log=lines.append):
        a = X.Adapter(g, cl, 100, every=60, thread=False)
        toks = [g.acquire() for _ in range(20)]
        clk.t = 1
        for tok in toks:
            g.release(tok)
        cl.http_retries = 1550
        clk.t = 60
        e = a.evaluate()
    check(e['verdict'] == '正常' and e['retries'] == 1500 and '接口重发 1500 次；' in lines[0],
          '接口重发次数（这个周期的增量 1500 次）不触发减半，只写进日志')


def test_gate_threads():
    g = X.Gate(4)
    lock, admitted, evs, toks = threading.Lock(), [], [threading.Event() for _ in range(6)], {}

    def worker(i):
        tok = g.acquire()
        with lock:
            admitted.append(i)
        evs[i].wait(5)
        g.release(tok)
    ths = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(6)]
    for t in ths:
        t.start()
    ok0 = wait_until(lambda: len(admitted) == 4) and g.n == 4
    time.sleep(0.05)
    first = list(admitted)
    waiting = [i for i in range(6) if i not in first]
    g.set_limit(2)
    steps = []
    for k in range(2):  # 4 → 3 → 2：都 ≥ 新限额 2，不放新的
        evs[first[k]].set()
        wait_until(lambda: g.n == 3 - k)
        time.sleep(0.05)
        steps.append((g.n, len(admitted)))
    evs[first[2]].set()  # 2 → 1 < 2：放一个进来，又是 2
    ok3 = wait_until(lambda: len(admitted) == 5) and wait_until(lambda: g.n == 2)
    time.sleep(0.05)
    n_after = (g.n, len(admitted))
    g.set_limit(10)  # 调高：剩下的等待者立刻放行
    ok4 = wait_until(lambda: len(admitted) == 6, timeout=0.3)
    for e in evs:
        e.set()
    for t in ths:
        t.join(5)
    check(ok0 and steps == [(3, 4), (2, 4)] and ok3 and n_after == (2, 5) and ok4 and g.n == 0 and g.max_over <= 0
          and set(admitted[4:]) == set(waiting),
          f'闸门：限额 4 → 2 后在途 4 → 3 → 2 期间不放新请求，降到 1 才放一个（又是 2）；调到 10 后等待者立刻放行（{steps}）')

    g2 = X.Gate(3)
    stop = threading.Event()

    def churn():
        for _ in range(60):
            tok = g2.acquire()
            time.sleep(0.0005)
            g2.release(tok)

    def changer(j):
        k = j
        while not stop.is_set():
            k += 1
            g2.set_limit(1 + (k * 7) % 8)
            time.sleep(0.001)
    ths = [threading.Thread(target=churn, daemon=True) for _ in range(24)]
    ch = [threading.Thread(target=changer, args=(j,), daemon=True) for j in range(2)]
    t0 = time.time()
    for t in ths + ch:
        t.start()
    for t in ths:
        t.join(15)
    stop.set()
    for t in ch:
        t.join(5)
    alive = [t for t in ths + ch if t.is_alive()]
    check(not alive and g2.n == 0 and not g2.inflight and g2.n_finished == 24 * 60 and g2.max_over <= 0,
          f'并发地改限额（两个线程每毫秒改一次，24 个线程各进出 60 次）：不死锁（{time.time() - t0:.1f} 秒做完），'
          '结束时在途 0；任何一次放行时在途数都不超过当时的限额（max_over ≤ 0）')


class PhasedClient(FakeClient):
    """先快后慢再快：第 slow_from 次到第 slow_to - 1 次评估之后发出的请求每次停 slow 秒，其余停 fast 秒（回复同 generic_default）。"""

    def __init__(self, phase, fast, slow, slow_from, slow_to):
        super().__init__(default=generic_default)
        self.phase, self.fast, self.slow, self.slow_from, self.slow_to = phase, fast, slow, slow_from, slow_to

    def chat(self, system, user):
        self.delay = self.slow if self.slow_from <= self.phase['evals'] < self.slow_to else self.fast
        return super().chat(system, user)


N_PIPE = 96  # 端到端测试的研报篇数（要够多，运行才长到能看到“上升、减半、再上升”）


def test_adaptive_pipeline(tmp, rules):
    """端到端：假客户端先快后慢再快，很短的评估周期；并发上升、减半、再上升，运行正常结束，结果和固定并发的完全相同。"""
    docs = []
    base = (DOC_A, DOC_B, DOC_C, DOC_D)
    for k in range(N_PIPE):
        docs.append((f'RP{k:04d}', [(p, i, f'{k}号{t}') for p, i, t in base[k % 4]]))
    reps = lambda: synth_reports(tuple(docs))
    fixed_out, ad_out = Path(tmp) / 'adapt_fixed', Path(tmp) / 'adapt_dyn'
    cf = FakeClient(default=generic_default)
    rf = run(fixed_out, cf, reports=reps(), rules=rules, workers=10, adaptive=False)
    phase = {'evals': 0}
    orig = X.Adapter.evaluate

    def counted(self):
        d = orig(self)
        phase['evals'] += 1
        return d
    c = PhasedClient(phase, fast=0.02, slow=0.3, slow_from=3, slow_to=6)
    X.Adapter.evaluate = counted
    try:
        with patched(X, ADAPT_EVERY=0.15, SLOW_SECONDS=0.06, ADAPT_MIN_SAMPLES=4, WORKERS_START=2, WORKERS_STEP=2, WORKERS_MIN=1,
                     PROGRESS_EVERY=0.2):
            ra = run(ad_out, c, reports=reps(), rules=rules, workers=10)
    finally:
        X.Adapter.evaluate = orig
    cs = ra['concurrency']
    hist = cs['history']
    first_down = next((i for i, (v, o, n) in enumerate(hist) if n < o), None)
    ups_before = [h for h in hist[:first_down or 0] if h[2] > h[1]]
    ups_after = [h for h in hist[(first_down or 0) + 1:] if h[2] > h[1]] if first_down is not None else []
    logt = X.DagOut(ad_out).log.read_text(encoding='utf-8')
    adj = [x for x in logt.splitlines() if '并发调整：' in x]
    seq = ' '.join(f'{o}→{n}' for v, o, n in hist if n != o)
    check(first_down is not None and ups_before and ups_after and ups_before[0][1:] == (2, 4) and len(adj) == len(hist)
          and '并发 2 → 4' in logt and '明显降速' in logt and cs['ups'] >= 2 and cs['downs'] >= 1 and cs['lo'] < cs['hi'] <= 10,
          f'端到端（先快后慢再快）：并发上升、减半、再上升，日志里每次评估一行“并发调整：”（{len(adj)} 行；变化 {seq}）')
    of, oa = read_outputs(fixed_out), read_outputs(ad_out)
    secs_differ = not of['calls']['seconds'].equals(oa['calls']['seconds'])
    of['calls'], oa['calls'] = of['calls'].drop(columns=['seconds']), oa['calls'].drop(columns=['seconds'])
    check(ra['finished'] == N_PIPE and not ra['failed'] and same_outputs(of, oa)
          and ra['counts']['new'] == rf['counts']['new'] == cf.n == c.n,
          f'动态并发的运行正常结束，四张结果表和固定并发 10 跑出来的完全相同（新请求都是 {c.n} 次；calls 表只有记墙钟用时的 seconds 列'
          f'不比，它本来每次运行都不同{"，这里确实不同" if secs_differ else ""}）')
    check(cs['max_over'] <= 0 and c.peak <= cs['hi'] and ra['peak'] <= 10,
          f'动态并发：每次放行时在途数都不超过当时的限额（max_over = {cs["max_over"]}），同时在途最多 {c.peak} 个，'
          f'不超过到过的最高限额 {cs["hi"]}（调低之前已经在途的请求可以暂时多于新限额，所以按放行那一刻的限额核对）')
    flog = X.DagOut(fixed_out).log.read_text(encoding='utf-8')
    check('并发从 2 起动态调整，上限 10，每 0.15 秒评估一次' in logt and '当前并发 ' in logt
          and f'最低 {cs["lo"]}、最高 {cs["hi"]}、结束时 {cs["end"]}，加了 {cs["ups"]} 次、减了 {cs["downs"]} 次' in logt
          and '固定并发 10（--no-adaptive）' in flog and '；固定并发 10；' in flog and '并发调整：' not in flog,
          '日志：开头写“并发从 2 起动态调整，上限 10，…”，“进度：”行末尾写当前并发，结束时写并发的最低、最高、结束时和加减次数；'
          '固定并发的运行写“固定并发 10”、没有“并发调整：”行')


def test_cli():
    """命令行 --no-adaptive：v3 传 adaptive=False，不给时不传（取 ADAPTIVE）；v1、v2 报错。不真的运行抽取（换掉 extract.main）。"""
    import src.graph as G
    ap = argparse.ArgumentParser()
    G.add_args(ap)
    helps = {a.dest: a.help for a in ap._actions}
    seen, errs = {}, {}
    for ver in ('v1', 'v2', 'v3'):
        ext = G.version_module(ver, 'extract', '抽取')
        old = ext.main

        def fake_main(*a, _v=ver, **kw):
            seen.setdefault(_v, []).append(kw)
        fake_main.__signature__ = inspect.signature(old)  # run 按 extract.main 的参数判断支不支持开关
        ext.main = fake_main
        try:
            for argv in (['--no-adaptive'], []):
                try:
                    G.run(ap.parse_args(['--version', ver, '--workers', '7', *argv]))
                except SystemExit as e:
                    errs.setdefault(ver, []).append(str(e))
        finally:
            ext.main = old
    v3 = seen.get('v3', [])
    check(len(v3) == 2 and v3[0].get('adaptive') is False and v3[0]['workers'] == 7 and 'adaptive' not in v3[1]
          and not errs.get('v3'),
          '命令行：v3 加 --no-adaptive 时传 adaptive=False（固定并发 --workers），不加时不传（取 ADAPTIVE）')
    check(all(len(errs.get(v, [])) == 1 and '不支持 --no-adaptive' in errs[v][0] and len(seen.get(v, [])) == 1 for v in ('v1', 'v2')),
          f'命令行：v1、v2 给 --no-adaptive 时报错说明（{errs.get("v1", ["?"])[0][:40]}…），不给时照常')
    check(helps['workers'].startswith('并发上限（动态并发时）或固定并发（--no-adaptive 时）') and 'no_adaptive' in helps,
          '命令行：--workers 的帮助写“并发上限（动态并发时）或固定并发（--no-adaptive 时）”，有 --no-adaptive')


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, 'reconfigure'):
            s.reconfigure(encoding='utf-8', errors='replace')
    ap = argparse.ArgumentParser()
    ap.add_argument('--keep', help='产出写到这个目录、不删（默认写系统临时目录、跑完删除）')
    args = ap.parse_args()
    tmp = Path(args.keep) if args.keep else Path(tempfile.mkdtemp(prefix='v3_selftest_'))
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        rules = fixed_rules(tmp)
        FIXED['logic'] = rules.files['logic']
        test_real_list_format()
        test_match()
        test_params()
        test_seed_categories(tmp)
        test_synthetic(tmp, rules)
        test_pipeline(tmp, rules)
        test_failure_and_resume(tmp, rules)
        test_failed_calls(tmp, rules)
        test_concurrency_and_fatal(tmp, rules)
        test_depth(tmp, rules)
        test_context(tmp, rules)
        test_real(tmp)
        test_adaptive_params(rules)
        test_judge()
        test_gate_window()
        test_gate_threads()
        test_adaptive_pipeline(tmp, rules)
        test_cli()
        test_mixing(tmp, rules)
    finally:
        src.llm.set_log_path(None)
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f'\n全部通过：{len(CHECKS)} 项检查')
    for c in CHECKS:
        print('  ✓', c)
    print('产出目录：' + (str(tmp) if args.keep else f'{tmp}（已删除）'))


if __name__ == '__main__':
    main()
