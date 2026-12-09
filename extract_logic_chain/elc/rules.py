"""抽取的规则（纯函数，不调用大模型、不读 .env）：从仓库的抽取版本 v3（src/graph/v3/rules.py）原样复制，代码一字未改。
v3 的规则从反向查找实验第八轮的 backward_chain_r8.py 移植；之后只改了一处（2026-11-30）：提问时带上目标句的前后各一句（CONTEXT = 1，超过 CONTEXT_MAX_CHARS 字的截短），因素也可以出自前后句。
  squash                    比较前的规范化（NFKC、去空白、去引号；common.py）
  Rules                     读本目录的提示词和三份清单（种子词、逻辑词 + 屏蔽写法、削词尾的变化词），检查 User 模板的占位符；
                            记下上下文参数 context、context_max_chars（取 __init__.py 的 CONTEXT、CONTEXT_MAX_CHARS）
  read_seed_categories      读种子词清单：[大类名] 行分大类，返回 {大类: [词, …]}（抽取只用词，大类只在展示时用）
  match_logic               一句话里的逻辑词：屏蔽写法盖住的不算，被更长逻辑词盖住的不算，去重、按首次出现排序
  Doc.match_seeds           一句话里的种子词：字符串匹配，被更长种子词盖住的不算，英文词不分大小写、两侧不能紧挨英文字母
  Doc.trim_ex               削词尾（带保护）
  context_part              上一句 / 下一句发给模型的那段：没有这一句时为“（无）”；超长时上一句留尾、下一句留头，加“……”
  make_task、fill_user      一次调用 =（目标词, 句子），User 填目标词、逻辑词（目标句里的，顿号连接）、上一句、目标句、下一句
  parse_factor_array        回复 → 因素数组（容忍 <think>、代码块和前后说明；对象 {"factors": [...]} 取数组并标出）
  validate                  核对一次调用的因素：是目标句、或发给模型的上一句或下一句（截短后的那段）之一的连续片段，不能跨句；
                            几处都有时依次认目标句、上一句、下一句，记下因素所在句的 sent_id（factor_sid）
  check_depth、check_context  检查深度参数（≥1 的整数或 None）、上下文句数（只能是 1）
  expand                    单篇广度优先展开，只展开第 0 … depth-1 层；“调用函数”由调用方注入（call_many(tasks) -> 每个任务的
                            调用记录），离线自测用假回复驱动

和 r8 的不同只在外壳：只跑一遍（没有遍次 run、没有两遍比较）；文件路径从本目录读（提示词 prompts/extract.md 和三份清单与 v3
逐字节相同）；Doc 由调用方给句子行（不在这里读句子表）；展开时同一层的全部调用一次交给 call_many（r8 是用线程池 map 同一个
调用函数，结果相同）；多了深度参数 depth（r8 相当于 depth=None，不限；本子项目固定 DEPTH = 1）。规则上和 r8 的不同只有带前后句
这一处（见上）。
"""
import json
import re
from collections import defaultdict
from pathlib import Path

from . import CONTEXT, CONTEXT_MAX_CHARS
from .common import fill, squash

PKG_DIR = Path(__file__).resolve().parent
PROMPT_FILE = PKG_DIR / 'prompts' / 'extract.md'
SEEDS_FILE = PKG_DIR / 'seed_terms.txt'
LOGIC_FILE = PKG_DIR / 'logic_words.txt'
CHANGE_FILE = PKG_DIR / 'change_words.txt'

PARSE_TRIES = 3  # 回复不合法时用同样的输入一共最多问几次（第一次 + 再问 2 次；接口错误由 LLMClient 自己退避重发）
NO_TRACE_MAX = 2  # 不是种子词、名字不超过这么多字的要素不往回追
LW_SEP = '、'  # 逻辑词列表用顿号连接（填进提示词、显示、缓存键）
PROMPT_NEED = ('{target}', '{logic_words}', '{prev}', '{sentence}', '{next}')  # User 模板必须有的占位符（也只能有这五个）
NO_SENT = '（无）'  # 目标句是第一句（没有上一句）或最后一句（没有下一句）时填进 User 的文字
ELLIPSIS = '……'  # 上一句、下一句被截短时加在截掉的那一侧
PROMPT_FORBID = ('{logic_word}',)  # 旧版（逐逻辑词提问）的单数占位符；按整个 {…} 比较，不会和 {logic_words} 混淆

ST_DONE, ST_SHORT, ST_NOSENT, ST_CAP = '已展开', '未追溯（非种子词、不超过 2 字）', '种子词，最长匹配后没有出现、无句可问', '上限未展开'
ST_NOLW = '没有含逻辑词的句子、无句可问'
ST_DEPTH = '超出深度、未追溯'  # 本来会展开（不是短词、有含逻辑词的句子），因为深度限制没有展开；加深后会展开

# 被拒的原因
R_FACTOR_NOT_STR, R_NOT_IN_SENT = 'factor 不是字符串', 'factor 不是目标句或前后句（发给模型的那段）之一的连续片段'
R_EMPTY, R_SHORT, R_SELF = '规范化后为空', '规范化后少于 2 字', '自环：规范化后等于目标词'
R_DUP = '重复：同一次调用里规范化后相同'


# ---------------------------------------------------------------- 输入
def read_list(path):
    out = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line and not line.startswith('#'):
            out.append(line)
    return out


def read_logic_words(path):
    """logic_words.txt：普通行是逻辑词，- 开头的是屏蔽写法，# 开头是注释。都 squash 后去重（保持顺序）。"""
    words, blocks = [], []
    for line in read_list(path):
        if line.startswith('-'):
            b = squash(line[1:])
            if b:
                blocks.append(b)
        else:
            w = squash(line)
            if w:
                words.append(w)
    return list(dict.fromkeys(words)), list(dict.fromkeys(blocks))


def load_prompt(path):
    out, cur = {}, None
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.startswith('## '):
            cur = line[3:].strip()
            out[cur] = []
        elif cur:
            out[cur].append(line)
    return {k: '\n'.join(v).strip() for k, v in out.items()}


def check_prompt(prompt, path=PROMPT_FILE):
    """提示词要有 ## System、## User 两部分；User 模板要有 {target}、{logic_words}、{prev}、{sentence}、{next}，不能有旧版的 {logic_word}，
    也不能有别的占位符（程序不会填，会原样发给模型）。占位符按整个 {名字} 取出比较。不满足就报错退出。"""
    if not prompt.get('System') or not prompt.get('User'):
        raise SystemExit(f'{path} 应有非空的 ## System、## User 两部分')
    ph = set(re.findall(r'\{\w+\}', prompt['User']))
    missing = [p for p in PROMPT_NEED if p not in ph]
    forbid = [p for p in PROMPT_FORBID if p in ph]
    other = sorted(ph - set(PROMPT_NEED) - set(PROMPT_FORBID))
    if missing or forbid or other:
        raise SystemExit(f'{path} 的 User 模板应含 {"、".join(PROMPT_NEED)}，且不含其他占位符：'
                         f'缺 {missing or "无"}；含旧版占位符 {forbid or "无"}；含未知占位符 {other or "无"}')
    return prompt


def read_prompt(path=PROMPT_FILE):
    return check_prompt(load_prompt(path), path)


CATEGORY_RE = re.compile(r'\[(.*)\]')  # 种子词清单里的大类行：[大类名]


def read_seed_categories(path=SEEDS_FILE):
    """读种子词清单（seed_terms.txt），按文件里的顺序返回 {大类名: [词, …]}；词是 squash 之后、和节点名相同的写法。
    格式：[大类名] 一行开始一个大类，下面的词属于它，直到下一个大类；一行一个词，# 开头是注释。不合格式就报错退出：
    第一个词之前没有大类、大类名为空或重复、大类下面没有词、同一个词（squash 后忽略英文大小写）出现两次。
    抽取时只用词（Rules.seeds，顺序同文件），大类只在展示时用（Rules.seed_category、查看页面）。"""
    cats, cur, seen = {}, None, {}
    for line in read_list(path):
        mt = CATEGORY_RE.fullmatch(line)
        if mt:
            name = mt.group(1).strip()
            if not name:
                raise SystemExit(f'{path}：有一行大类名是空的（[]）')
            if name in cats:
                raise SystemExit(f'{path}：大类 [{name}] 出现了两次')
            cats[name], cur = [], name
            continue
        if cur is None:
            raise SystemExit(f'{path}：词“{line}”前面没有大类（第一个词之前要有一行 [大类名]）')
        w = squash(line)
        if not w:
            raise SystemExit(f'{path}：“{line}”规范化后是空的')
        k = w.casefold()
        if k in seen:
            raise SystemExit(f'{path}：词“{w}”出现了两次（在 [{seen[k]}] 和 [{cur}] 里）')
        seen[k] = cur
        cats[cur].append(w)
    empty = [c for c, ws in cats.items() if not ws]
    if empty:
        raise SystemExit(f'{path}：这些大类下面没有词：{"、".join(empty)}')
    if not cats:
        raise SystemExit(f'{path}：没有种子词')
    return cats


class Rules:
    """一套规则的输入：提示词和三份清单（默认读本目录的文件；离线自测可以换成自造的文件）。texts 是四个文件的全文（进存档指纹）。
    种子词清单分大类（read_seed_categories）：seeds 是全部词（顺序同文件），seed_category 是 词 → 大类（只在展示时用）。
    context、context_max_chars：前后各带几句（检查只能是 1）、上一句和下一句最多发几个字（取 __init__.py 的 CONTEXT、
    CONTEXT_MAX_CHARS；进存档指纹。离线自测可以在建好之后改 context_max_chars 来测截短）。"""

    def __init__(self, prompt_file=PROMPT_FILE, seeds_file=SEEDS_FILE, logic_file=LOGIC_FILE, change_file=CHANGE_FILE):
        self.context = check_context(CONTEXT)
        self.context_max_chars = check_context_max_chars(CONTEXT_MAX_CHARS)
        self.files = {'prompt': Path(prompt_file), 'seeds': Path(seeds_file), 'logic': Path(logic_file), 'change': Path(change_file)}
        self.texts = {k: p.read_text(encoding='utf-8') for k, p in self.files.items()}
        self.prompt = read_prompt(prompt_file)
        self.logic_words, self.blocks = read_logic_words(logic_file)
        self.seed_categories = read_seed_categories(seeds_file)
        self.seeds = [w for ws in self.seed_categories.values() for w in ws]
        self.seed_category = {w: c for c, ws in self.seed_categories.items() for w in ws}
        self.seed_by_key = {s.casefold(): s for s in self.seeds}
        self.seed_names = set(self.seed_by_key.values())
        self.change = sorted(set(squash(w) for w in read_list(change_file)), key=len, reverse=True)


# ---------------------------------------------------------------- 匹配
def is_ascii_word(s):
    return bool(re.fullmatch(r'[A-Za-z]+', s))


def key_of(name):
    """节点名比较用：规范化后忽略英文大小写。"""
    return squash(name).casefold()


def find_all(term, sq):
    """term 在 sq 里的全部出现（允许重叠），[(起, 止), ...]。"""
    out, i = [], sq.find(term)
    while i >= 0:
        out.append((i, i + len(term)))
        i = sq.find(term, i + 1)
    return out


def covers(p, o):
    return p[0] <= o[0] and o[1] <= p[1]


def match_logic(sq, words, blocks):
    """一句话（squash 后）里的逻辑词。返回 dict：
    words   逻辑词列表（去重，按第一次出现的位置排序）；occ 算数的出现 [(起, 止, 词)]；
    blocked 被屏蔽写法盖住的出现 [(出现, 屏蔽写法的出现)]；covered 被更长逻辑词盖住的出现 [(出现, 盖住它的最长那次出现)]。
    先看屏蔽：被屏蔽写法盖住的只记“屏蔽”，不再记“被盖住”。“更长逻辑词的某次出现”按字面取任一次出现（不管那次出现自己
    是否被屏蔽）；covered_by_blocked 记下盖住它的那次出现本身被屏蔽的个数，以便核查。
    （和 r8 相同；只多了一步“先用 in 筛掉句中没有的词”，不出现的词 find_all 本来就返回空，结果不变，只是快。）"""
    occ = sorted((s, e, w) for w in words if w in sq for s, e in find_all(w, sq))
    bocc = sorted((s, e, b) for b in blocks if b in sq for s, e in find_all(b, sq))
    keep, blocked, covered = [], [], []
    for o in occ:
        blk = [b for b in bocc if covers(b, o)]
        if blk:
            blocked.append((o, max(blk, key=lambda b: b[1] - b[0])))
            continue
        cov = [p for p in occ if covers(p, o) and p[1] - p[0] > o[1] - o[0]]
        if cov:
            covered.append((o, max(cov, key=lambda p: p[1] - p[0])))
            continue
        keep.append(o)
    blocked_occ = {b[0] for b in blocked}
    partial = [(a, b) for i, a in enumerate(keep) for b in keep[i + 1:] if a[0] < b[1] and b[0] < a[1]]
    return {'words': list(dict.fromkeys(o[2] for o in keep)), 'occ': keep, 'blocked': blocked, 'covered': covered,
            'covered_by_blocked': sum(1 for _, p in covered if p in blocked_occ), 'partial_overlaps': partial}


class Doc:
    """一篇研报的句子、种子词出现、逻辑词、名字规范化。sents[i] 是 sent_id = i + 1 的句子。
    rows：句子行，每行 (sent_id, para_id, sent_in_para, text)（或含这几个键的 dict），按 sent_id 排序；可以为空（0 句）。"""

    def __init__(self, rid, rows, rules):
        self.rid, self.rules = rid, rules
        rows = [(r['sent_id'], r['para_id'], r['sent_in_para'], r['text']) if isinstance(r, dict) else tuple(r) for r in rows]
        ids = [int(r[0]) for r in rows]
        if ids != list(range(1, len(ids) + 1)):
            raise ValueError(f'{rid} 的 sent_id 不是从 1 起连续的')
        self.logic_words, self.blocks = rules.logic_words, rules.blocks
        self.sents = []
        for sid, pid, idx, text in rows:
            text = text or ''
            sq = squash(text)
            m = match_logic(sq, self.logic_words, self.blocks)
            self.sents.append({'sid': int(sid), 'pid': int(pid), 'idx': int(idx), 'text': text,
                               'show': re.sub(r'\s+', ' ', text).strip(), 'sq': sq, 'lw': m['words']})
        self.seeds, self.seed_by_key, self.change = rules.seeds, rules.seed_by_key, rules.change
        self.seed_occ = {s['sid']: self.match_seeds(s['sq']) for s in self.sents}
        self.seed_sents = defaultdict(list)  # 种子词 -> 含它（最长匹配后）的句子 sent_id，每句一次
        for sid, occ in self.seed_occ.items():
            for term in dict.fromkeys(o[2] for o in occ):
                self.seed_sents[term].append(sid)

    def sent(self, sid):
        return self.sents[sid - 1]

    def match_seeds(self, sq):
        """同 r6：全部出现位置，被更长种子词的某次出现完全覆盖的去掉。"""
        occ = []
        for term in self.seeds:
            if is_ascii_word(term):
                for m in re.finditer(r'(?<![A-Za-z])' + re.escape(term) + r'(?![A-Za-z])', sq, flags=re.I):
                    occ.append((m.start(), m.end(), term))
            else:
                occ += [(s, e, term) for s, e in find_all(term, sq)]
        keep = [o for o in occ if not any(p[0] <= o[0] and o[1] <= p[1] and p[1] - p[0] > o[1] - o[0] for p in occ)]
        return sorted(keep)

    def concept_sents(self, name):
        """非种子概念：规范化后的严格子串匹配，不用最长匹配。"""
        return [s['sid'] for s in self.sents if name in s['sq']]

    def target_sents(self, name, is_seed):
        """含目标词的句子（种子词按最长匹配，非种子按子串）。"""
        return list(self.seed_sents.get(name, [])) if is_seed else self.concept_sents(name)

    def trim_ex(self, name):
        """削词尾（同 r6，TRIM_GUARD=True）。返回（结果，是否触发削词尾保护）。
        削完不足 2 字时保留原样；削完只剩 ≤2 字且不是种子词时也保留原样（保护）。"""
        cur = name
        while True:
            for w in self.change:
                if cur.endswith(w):
                    cur = cur[:-len(w)]
                    break
            else:
                break
        if len(cur) < 2:
            return name, False
        if cur != name and len(cur) <= 2 and cur.casefold() not in self.seed_by_key:
            return name, True
        return cur, False


# ---------------------------------------------------------------- 提问、回复
def context_part(doc, sid, side):
    """目标句 sid 的上一句（side = 'prev'）或下一句（'next'）发给模型的样子。返回（sent_id 或 None，填进 User 的文字，
    核对用的那段）：没有这一句时为（None，“（无）”，''）；显示写法（Doc 的 show）超过 context_max_chars 字时，上一句只留最后
    这么多字、前面加“……”，下一句只留最前面这么多字、后面加“……”；核对用的那段就是留下的文字（不含“……”）。"""
    nb = sid - 1 if side == 'prev' else sid + 1
    if not 1 <= nb <= len(doc.sents):
        return None, NO_SENT, ''
    show, mx = doc.sent(nb)['show'], doc.rules.context_max_chars
    if len(show) <= mx:
        return nb, show, show
    part = show[-mx:] if side == 'prev' else show[:mx]
    return nb, (ELLIPSIS + part if side == 'prev' else part + ELLIPSIS), part


def make_task(doc, layer, target, is_seed, sid):
    """一次调用 =（目标词, 句子）。logic_words 是目标句的逻辑词列表（已去重、按第一次出现排序），一起发给模型；
    prev、next 是填进 User 的上一句、下一句（context_part），prev_part、next_part 是其中核对因素用的那段（不含“……”），
    prev_sid、next_sid 是它们的 sent_id（没有时为 None）。"""
    s = doc.sent(sid)
    psid, prev, ppart = context_part(doc, sid, 'prev')
    nsid, nxt, npart = context_part(doc, sid, 'next')
    return {'layer': layer, 'target': target, 'is_seed': is_seed, 'sid': sid, 'pid': s['pid'], 'idx': s['idx'],
            'sentence': s['show'], 'logic_words': list(s['lw']), 'prev': prev, 'next': nxt,
            'prev_sid': psid, 'next_sid': nsid, 'prev_part': ppart, 'next_part': npart}


def fill_user(prompt, task):
    return fill(prompt['User'], target=task['target'], logic_words=LW_SEP.join(task['logic_words']), prev=task['prev'],
                sentence=task['sentence'], next=task['next'])


def parse_factor_array(content):
    """从回复中取因素数组，返回（数组，是否回复成了对象）。容忍 <think>、代码块标记和前后说明文字。
    看第一个 [ 和第一个 { 哪个在前：数组在前时取第一个 [ 到最后一个 ]，要能解析成数组；对象在前时取第一个 { 到最后一个 }，
    要是有 factors 数组的对象（取 factors，记“回复是对象”），不再退回去找对象里面的数组。不满足就抛 ValueError（会再问）。"""
    text = re.sub(r'<think>.*?</think>', '', content or '', flags=re.S).strip()
    text = re.sub(r'^```(?:json)?|```$', '', text.strip()).strip()

    def load(left, right):
        i, j = text.find(left), text.rfind(right)
        if i < 0 or j <= i:
            return None
        try:
            return json.loads(text[i:j + 1])
        except json.JSONDecodeError:
            return None
    ia, io = text.find('['), text.find('{')
    if io >= 0 and (ia < 0 or io < ia):
        v = load('{', '}')
        if isinstance(v, dict) and isinstance(v.get('factors'), list):
            return v['factors'], True
        raise ValueError('回复是对象，但不是有 factors 数组的对象')
    v = load('[', ']')
    if isinstance(v, list):
        return v, False
    raise ValueError('回复中没有合法的 JSON 数组')


def factor_sources(doc, task):
    """核对因素用的几段文字（squash 后），按优先顺序：[(sent_id, 'target' / 'prev' / 'next', 文字)]。目标句用全文；上一句、下一句
    用发给模型的那段（截短后、不含“……”），没有这一句的不列。旧的任务记录没有 prev_part、next_part 时只有目标句。"""
    out = [(task['sid'], 'target', doc.sent(task['sid'])['sq'])]
    for side in ('prev', 'next'):
        if task.get(f'{side}_sid') is not None:
            out.append((task[f'{side}_sid'], side, squash(task[f'{side}_part'])))
    return out


def validate(doc, rec, task):
    """核对一次调用的回复数组，返回（通过的 factor，被拒或异常的记录）。比较都在 squash 之后。
    因素要是目标句、或发给模型的上一句或下一句（截短后的那段）之一的连续片段，不能跨句；几处都有时依次认目标句、上一句、下一句，
    通过的记 factor_sid（因素所在句的 sent_id）和 factor_from（target / prev / next）。
    同一次调用里规范化后（忽略英文大小写）重复的 factor 只记第一次，其余记“重复”。"""
    factors = rec['result']
    base = {'raw_item': factors}
    good, bad, seen = [], [], set()
    sources = factor_sources(doc, task)
    for f in factors:
        fb = {**base, 'raw_factor_value': f}
        if not isinstance(f, str):
            bad.append({**fb, 'factor': json.dumps(f, ensure_ascii=False), 'reason': R_FACTOR_NOT_STR})
            continue
        factor = f.strip()
        fq = squash(factor)
        trimmed, guard = doc.trim_ex(fq)
        fb.update(factor=factor, factor_sq=fq, name_trimmed=trimmed, guard=guard, trimmed=trimmed != fq)
        src = next((x for x in sources if fq in x[2]), None)
        if src is None:
            bad.append({**fb, 'reason': R_NOT_IN_SENT})
            continue
        fb.update(factor_sid=src[0], factor_from=src[1])
        name = trimmed
        if not name:
            bad.append({**fb, 'reason': R_EMPTY})
            continue
        if len(name) < 2:
            bad.append({**fb, 'reason': R_SHORT})
            continue
        if key_of(name) == key_of(task['target']):
            bad.append({**fb, 'reason': R_SELF, 'name': name})
            continue
        name = doc.seed_by_key.get(name.casefold(), name)
        if key_of(name) in seen:
            bad.append({**fb, 'reason': R_DUP, 'name': name})
            continue
        seen.add(key_of(name))
        good.append({**fb, 'name': name})
    return good, bad


# ---------------------------------------------------------------- 展开
def layer0(doc):
    """第 0 层：最长匹配后有出现的种子词。返回（第 0 层的任务列表，没有含逻辑词句子的种子词）。只用于统计（试跑的调用数、排序），
    和 expand 第 0 层生成的任务相同。"""
    tasks, nolw = [], []
    for s in doc.seeds:
        sents = doc.seed_sents.get(s)
        if not sents:
            continue
        ask = [x for x in sents if doc.sent(x)['lw']]
        if not ask:
            nolw.append(s)
        tasks += [make_task(doc, 0, s, True, sid) for sid in ask]
    return tasks, nolw


def check_depth(depth):
    """深度参数只能是 ≥1 的整数或 None（不限），别的值（含 True/False、0、负数、小数、字符串）报错退出。"""
    if depth is None or (isinstance(depth, int) and not isinstance(depth, bool) and depth >= 1):
        return depth
    raise SystemExit(f'深度 DEPTH 只能是 ≥1 的整数或 None（不限），现在是 {depth!r}')


def check_context(context):
    """上下文句数 CONTEXT 只支持 1（前后各一句），别的值报错退出。"""
    if isinstance(context, int) and not isinstance(context, bool) and context == 1:
        return context
    raise SystemExit(f'上下文句数 CONTEXT 只支持 1（目标句的前后各一句），现在是 {context!r}')


def check_context_max_chars(n):
    """上一句、下一句的最多字数 CONTEXT_MAX_CHARS 要是正整数，别的值报错退出。"""
    if isinstance(n, int) and not isinstance(n, bool) and n >= 1:
        return n
    raise SystemExit(f'CONTEXT_MAX_CHARS 要是正整数，现在是 {n!r}')


def expand(doc, cap, call_many, depth=None):
    """一篇研报（一遍）：第 0 层是最长匹配后有出现的种子词，之后广度优先往回追。每层只问“含目标词且含逻辑词”的句子，
    每个（目标词, 句子）问一次。call_many(tasks) 返回每个任务的调用记录（dict：result、reply_is_object、failed 等），顺序同 tasks；
    同一层的全部任务一次交出（调用方可以并行），全部返回后再展开下一层。失败的调用（failed 为真）不核对、不产生边，同 r8。
    depth：往回找几层，只展开（问）第 0 … depth-1 层的目标词；第 depth 层的节点照记（有边指过来），本来会展开的记 ST_DEPTH、
    不问，本来就不展开的（ST_SHORT、ST_NOLW、ST_NOSENT）照旧。None 不限（同 r8）。没碰到上限时，depth=k 的结果就是
    depth=None 的结果截到前 k 层（调用和边证据是 layer<k 的那些，节点是 layer≤k 的那些），不同的只有第 k 层那些节点的状态和
    调用数、以及统计。返回值里 pending_calls 是这些 ST_DEPTH 节点的 ask_sents 数之和，即加深一层时第 depth 层要问的调用数
    （准确数；不限深度、追到头或碰到上限时为 0）。"""
    check_depth(depth)
    nodes = {}

    def new_node(name, layer, is_seed):
        sents = doc.target_sents(name, is_seed)
        nodes[name] = {'name': name, 'layer': layer, 'is_seed': is_seed, 'sents': sents,
                       'ask_sents': [x for x in sents if doc.sent(x)['lw']], 'status': '', 'calls': [],
                       'unexpanded': []}  # unexpanded：碰到上限没问的 sent_id
        return nodes[name]

    for s in doc.seeds:
        if doc.seed_sents.get(s):
            n = new_node(s, 0, True)
            if not n['ask_sents']:
                n['status'] = ST_NOLW
    frontier = [k for k, n in nodes.items() if n['ask_sents']]
    nolw_by_layer = defaultdict(list, {0: [k for k, n in nodes.items() if not n['ask_sents']]})
    layer, used, calls, edges, rejected = 0, 0, [], [], []
    cap_hit, unfinished, layer_stats, pending = False, [], [], []
    while frontier:
        if depth is not None and layer >= depth:  # 深度限制：这一层的目标词不再问，记下加深时要问的调用数
            pending = list(frontier)
            for name in pending:
                nodes[name]['status'] = ST_DEPTH
            layer_stats.append({'layer': layer, 'concepts_expanded': 0, 'concepts_no_logic_sentence': len(nolw_by_layer[layer]),
                                'pairs_with_target': sum(len(nodes[k]['sents']) for k in pending + nolw_by_layer[layer]),
                                'pairs_with_logic_word': sum(len(nodes[k]['ask_sents']) for k in pending), 'calls': 0,
                                'concepts_pending': len(pending)})
            break
        tasks = []
        for name in frontier:
            n = nodes[name]
            n['status'] = ST_DONE
            tasks += [make_task(doc, layer, name, n['is_seed'], sid) for sid in n['ask_sents']]
        pairs_target = sum(len(nodes[k]['sents']) for k in frontier + nolw_by_layer[layer])
        st = {'layer': layer, 'concepts_expanded': len(frontier), 'concepts_no_logic_sentence': len(nolw_by_layer[layer]),
              'pairs_with_target': pairs_target, 'pairs_with_logic_word': len(tasks), 'concepts_pending': 0}
        if used + len(tasks) > cap:  # 上限按调用次数计
            cap_hit = True
            room = cap - used
            for t in tasks[room:]:
                nodes[t['target']]['unexpanded'].append(t['sid'])
                nodes[t['target']]['status'] = ST_CAP
            unfinished = sorted({t['target'] for t in tasks[room:]}, key=lambda x: frontier.index(x))
            tasks = tasks[:room]
        st['calls'] = len(tasks)
        layer_stats.append(st)
        results = list(call_many(tasks)) if tasks else []
        used += len(tasks)
        new = []
        for task, rec in zip(tasks, results):
            ci = len(calls)
            good, bad = ([], []) if rec['failed'] else validate(doc, rec, task)
            calls.append({'task': task, 'rec': rec, 'good': good, 'bad': bad})
            nodes[task['target']]['calls'].append(ci)
            for b in bad:
                rejected.append({'layer': layer, 'target': task['target'], 'sid': task['sid'], 'pid': task['pid'],
                                 'idx': task['idx'], 'call': ci, 'logic_words': task['logic_words'], **b})
            for g in good:
                name = g['name']
                is_seed = name in doc.rules.seed_names
                if name not in nodes:
                    n = new_node(name, layer + 1, is_seed)
                    if is_seed and not n['sents']:
                        n['status'] = ST_NOSENT  # 种子词的句子按最长匹配取，没有就无句可问
                    elif not is_seed and len(name) <= NO_TRACE_MAX:
                        n['status'] = ST_SHORT
                    elif not n['ask_sents']:
                        n['status'] = ST_NOLW
                        nolw_by_layer[layer + 1].append(name)
                    else:
                        new.append(name)
                edges.append({'layer': layer, 'cause': name, 'effect': task['target'], 'call': ci,
                              'sid': task['sid'], 'pid': task['pid'], 'idx': task['idx'], 'logic_words': task['logic_words'],
                              **{k: g.get(k) for k in ('factor', 'factor_sq', 'name_trimmed', 'trimmed', 'guard',
                                                       'factor_sid', 'factor_from')}})
        if cap_hit:
            for name in new:
                nodes[name]['status'] = ST_CAP
            unfinished += new
            break
        frontier, layer = new, layer + 1
    done_layers = {s['layer'] for s in layer_stats}
    for L in sorted(nolw_by_layer):  # 只有“没有含逻辑词的句子”的概念、没有展开的层（如第 0 层一句可问的都没有）也记下对数
        if L not in done_layers and nolw_by_layer[L]:
            layer_stats.append({'layer': L, 'concepts_expanded': 0, 'concepts_no_logic_sentence': len(nolw_by_layer[L]),
                                'pairs_with_target': sum(len(nodes[k]['sents']) for k in nolw_by_layer[L]),
                                'pairs_with_logic_word': 0, 'calls': 0, 'concepts_pending': 0})
    layer_stats.sort(key=lambda s: s['layer'])
    return {'nodes': nodes, 'calls': calls, 'edges': edges, 'rejected': rejected, 'used': used,
            'cap_hit': cap_hit, 'unfinished': unfinished, 'layers_run': layer + 1, 'layer_stats': layer_stats,
            'depth': depth, 'pending': pending, 'pending_calls': sum(len(nodes[k]['ask_sents']) for k in pending)}
