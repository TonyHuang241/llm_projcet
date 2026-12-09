"""不属于大模型调用的小函数：比对用的规范化、提示词填空（从仓库抽取版本 v3 的 common.py 复制）。"""
import re
import unicodedata


def squash(s):
    """比对用：全角转半角（NFKC），去掉空白和引号。"""
    return re.sub(r'[\s“”"\'‘’「」『』]', '', unicodedata.normalize('NFKC', str(s or '')))


def fill(template, **kw):
    """把模板里的 {占位符} 换成给定的值。一次替换完（填进去的研报文字里碰巧有“{target}”这样的字样时不会被再替换一次）；
    没给值的占位符原样保留。"""
    return re.sub(r'\{(\w+)\}', lambda m: str(kw[m.group(1)]) if m.group(1) in kw else m.group(0), template)
