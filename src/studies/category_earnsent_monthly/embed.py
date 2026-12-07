"""原句文本的语义向量：BAAI/bge-base-zh-v1.5 的 [CLS] 向量，单位化，max_length = 512（超长截断）。

与 category_earnsem_event.embed 的做法相同（同一模型、[CLS]、L2 单位化），只是 max_length 从 64 改为 512、按长度排序后分批
（减少填充）、缓存存 float32。缓存写在本研究自己的输出目录（文本清单逐条相同就直接读，不重算）。GPU 不可用或出错时退回 CPU。"""
import os
import time

import numpy as np
import pandas as pd

MODEL = 'BAAI/bge-base-zh-v1.5'
MAX_LEN = 512
BATCH = 32


def tokenizer():
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def n_tokens(texts, tok=None):
    """每段文字不截断时的词元数（含 [CLS]、[SEP]）。"""
    tok = tok or tokenizer()
    return np.array([len(ids) for ids in tok(list(texts), add_special_tokens=True, truncation=False)['input_ids']], dtype='int64')


def _run(texts, dev, tok, model):
    import torch
    order = np.argsort([len(t) for t in texts], kind='mergesort')
    out = np.zeros((len(texts), model.config.hidden_size), dtype='float32')
    t0 = time.perf_counter()
    with torch.no_grad():
        for n, i in enumerate(range(0, len(texts), BATCH)):
            idx = order[i:i + BATCH]
            b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=MAX_LEN, return_tensors='pt').to(dev)
            h = torch.nn.functional.normalize(model(**b).last_hidden_state[:, 0], dim=1)
            out[idx] = h.float().cpu().numpy()
            del b, h
            if dev == 'cuda' and n % 20 == 19:
                # Windows 显卡驱动在显存不够时会悄悄借用内存（极慢）：定期把缓存还给驱动
                torch.cuda.empty_cache()
            if n % 100 == 99:
                print(f'    向量 {i + len(idx)}/{len(texts)}（{time.perf_counter() - t0:.0f} 秒）', flush=True)
    return out


def embed(texts):
    """返回 (n × 768 float32 单位向量, 设备名)。先试 GPU，失败退回 CPU。"""
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    import torch
    from transformers import AutoModel
    tok = tokenizer()
    model = AutoModel.from_pretrained(MODEL).eval()
    texts = list(texts)
    if torch.cuda.is_available():
        try:
            torch.cuda.set_per_process_memory_fraction(0.6)  # 超出时在显存内报错并回收缓存，而不是溢出到内存
            model.to('cuda')
            return _run(texts, 'cuda', tok, model), 'cuda'
        except Exception as e:  # GPU 被占用、显存不足等
            print(f'GPU 出错，退回 CPU：{type(e).__name__}: {e}')
            model.to('cpu')
            torch.cuda.empty_cache()
    return _run(texts, 'cpu', tok, model), 'cpu'


def cached_vectors(texts, out, stem):
    """texts：文本清单（顺序有意义）。缓存 <stem>_texts.parquet、<stem>_vectors.npy 在 out 下；清单逐条相同就读缓存。
    返回 (向量, 说明 dict)。"""
    ft, fv = out / f'{stem}_texts.parquet', out / f'{stem}_vectors.npy'
    texts = list(texts)
    if ft.exists() and fv.exists() and pd.read_parquet(ft).text.tolist() == texts:
        v = np.load(fv).astype('float32')
        return v, dict(model=MODEL, max_length=MAX_LEN, cached=True, n=len(texts))
    v, dev = embed(texts)
    pd.DataFrame({'text': texts}).to_parquet(ft, index=False)
    np.save(fv, v.astype('float32'))
    return v, dict(model=MODEL, max_length=MAX_LEN, cached=False, device=dev, n=len(texts))
