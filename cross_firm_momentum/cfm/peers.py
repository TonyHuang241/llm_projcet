"""第一步 peers：因素向量 → 公司向量 → 同伴，写 cache/peers.csv（五类各自单独，缺该类的公司不参与该类）。

因素向量  因素短语的 bge-base-zh-v1.5 [CLS] 向量（批大小、最长 token 数见 config.json 的 embedding），单位化后转 float16 再转回 float32、
          再单位化。文本清单 = 全部研报因素表中不同 cause 排序后的列表。只在内存里算，不缓存。
公司向量  类别 c：因素向量 a_x 减该类全样本均值 mu_c（每次“研报 × c 类因素”出现各计一次），不再单位化；研报 j 的 c 类向量 =
          其 c 类因素去中心向量的均值；公司 i 的 c 类向量 = 公司全部含 c 类因素的研报的研报向量均值（都不单位化）。
同伴      每类只在有该类向量的公司之间：公司向量余弦相似度最高的 K 家其他公司（argsort 稳定排序，并列时代码小的在前）。2024 年研报构建一次，
          2025 年不变。"""
import os

import numpy as np
import pandas as pd

from . import CSV_KW, data


def factor_vectors(texts, emb):
    """texts 的 n × 768 float32 单位向量。只用本机 HF 缓存里的模型，不联网。"""
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(emb['model'])
    model = AutoModel.from_pretrained(emb['model']).eval()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(dev)
    batch, max_len = int(emb['batch']), int(emb['max_len'])
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            b = tok(texts[i:i + batch], padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(dev)
            out.append(torch.nn.functional.normalize(model(**b).last_hidden_state[:, 0], dim=1).float().cpu().numpy())
    print(f'  {len(texts)} 个因素短语的向量（{emb["model"]}，{dev}）')
    v = np.vstack(out).astype('float16').astype('float32')
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def firm_vectors(cfg, fac, V0, code_of):
    """{类: (公司代码 Index, 公司向量矩阵)}。fac 含因素下标 ix；code_of：report_id -> 公司代码。"""
    out = {}
    for c in cfg.cls:
        f = fac[fac.category == cfg.cls_cat[c]]
        mu = V0[f.ix.to_numpy()].mean(axis=0)
        rids = pd.Index(sorted(f.report_id.unique()))
        r = rids.get_indexer(f.report_id)
        Z = np.zeros((len(rids), V0.shape[1]))
        np.add.at(Z, r, V0[f.ix.to_numpy()] - mu)
        Z /= np.bincount(r, minlength=len(rids))[:, None]  # 研报向量
        firm = code_of.reindex(rids).to_numpy()
        codes = pd.Index(sorted(set(firm)))
        fi = codes.get_indexer(firm)
        G = np.zeros((len(codes), V0.shape[1]))
        np.add.at(G, fi, Z)
        G /= np.bincount(fi, minlength=len(codes))[:, None]  # 公司向量
        out[c] = (codes, G)
    return out


def peer_table(cfg, fv):
    """每类、每个 K：每家公司的 K 家同伴（rank 1..K）及余弦相似度。列：cls、K、code、rank、peer、sim。"""
    rows = []
    for c in cfg.cls:
        codes, G = fv[c]
        n = np.linalg.norm(G, axis=1, keepdims=True)
        U = G / np.where(n > 0, n, 1)
        S = U @ U.T
        np.fill_diagonal(S, -np.inf)
        order = np.argsort(-S, axis=1, kind='stable')
        for i in range(len(codes)):
            for k in cfg.ks:
                for rank, j in enumerate(order[i, :k], 1):
                    rows.append((c, k, codes[i], rank, codes[j], float(S[i, j])))
    return pd.DataFrame(rows, columns=['cls', 'K', 'code', 'rank', 'peer', 'sim'])


def run(cfg):
    """读逻辑链 → 因素表 → 因素向量 → 公司向量 → 同伴，写 peers.csv。"""
    xr = data.load_reports(cfg)
    fac = data.load_factors(cfg)
    texts = sorted(fac.cause.unique())
    V0 = factor_vectors(texts, cfg.emb)
    fac = fac[fac.report_id.isin(set(xr.report_id))].drop_duplicates(['report_id', 'category', 'cause'])
    fac = fac.assign(ix=fac.cause.map({t: i for i, t in enumerate(texts)}))
    pe = peer_table(cfg, firm_vectors(cfg, fac, V0, xr.set_index('report_id').code))
    cfg.cache.mkdir(parents=True, exist_ok=True)
    pe.to_csv(cfg.peers_csv, **CSV_KW)
    print(f'  {len(xr)} 篇研报，{xr.code.nunique()} 家公司；peers.csv {len(pe)} 行')
