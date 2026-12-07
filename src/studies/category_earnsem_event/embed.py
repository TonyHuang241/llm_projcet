"""因素短语的语义向量：BAAI/bge-base-zh-v1.5 的 [CLS] 向量，单位化。结果缓存在研究输出目录（文本清单相同就直接读）。"""
import numpy as np
import pandas as pd

MODEL = 'BAAI/bge-base-zh-v1.5'
MAX_LEN = 64
BATCH = 256


def embed(texts):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(dev)
    out, n_trunc = [], 0
    with torch.no_grad():
        for i in range(0, len(texts), BATCH):
            chunk = texts[i:i + BATCH]
            n_trunc += sum(len(tok(t).input_ids) > MAX_LEN for t in chunk)
            b = tok(chunk, padding=True, truncation=True, max_length=MAX_LEN, return_tensors='pt').to(dev)
            h = torch.nn.functional.normalize(model(**b).last_hidden_state[:, 0], dim=1)
            out.append(h.float().cpu().numpy())
    return np.vstack(out), dev, n_trunc


def factor_vectors(texts, out):
    """texts：排好序的不同因素短语。返回 (n × 768 的 float32 单位向量, 说明 dict)。"""
    ft, fv = out / 'factor_texts.parquet', out / 'factor_vectors.npy'
    if ft.exists() and fv.exists():
        old = pd.read_parquet(ft).text.tolist()
        if old == list(texts):
            v = np.load(fv).astype('float32')
            return v / np.linalg.norm(v, axis=1, keepdims=True), dict(model=MODEL, cached=True)
    v, dev, n_trunc = embed(list(texts))
    pd.DataFrame({'text': list(texts)}).to_parquet(ft, index=False)
    np.save(fv, v.astype('float16'))
    v = np.load(fv).astype('float32')  # 与读缓存时完全相同的数值
    return v / np.linalg.norm(v, axis=1, keepdims=True), dict(model=MODEL, cached=False, device=dev, n_truncated=int(n_trunc))
