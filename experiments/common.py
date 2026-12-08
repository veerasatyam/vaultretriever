"""Shared helpers for the experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from vault.crypto import rows
from vault.embed import LSAEmbedder, get_embedder

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CACHE = ROOT / "data" / "cache"


def base_args(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--dataset", default="scifact")
    p.add_argument("--embedder", default="auto", help="auto | st:<model> | lsa | hash")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--insecure", action="store_true", help="small insecure ring for quick runs")
    return p


def embed_corpus(texts: list[str], queries: list[str], spec: str, tag: str):
    """Embeddings for chunks and queries, cached on disk. Returns (D, Q, embedder_name)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    emb = LSAEmbedder().fit(texts) if spec == "lsa" else get_embedder(spec)
    h = hashlib.sha1((emb.name + tag + str(len(texts)) + str(len(queries))).encode()).hexdigest()[:12]
    f = CACHE / f"emb_{h}.npz"
    if f.exists():
        z = np.load(f)
        return z["D"], z["Q"], emb.name
    t0 = time.time()
    D = emb.embed(texts)
    Q = np.stack([emb.embed_query(q) for q in queries]) if queries else np.zeros((0, D.shape[1]), np.float32)
    print(f"embedded {len(texts)} chunks + {len(queries)} queries with {emb.name} in {time.time() - t0:.0f}s")
    np.savez(f, D=D, Q=Q)
    return D, Q, emb.name


def encrypt_corpus(texts: list[str], doc_of: list[str], seed: int = 0):
    """One AES key per document; returns (X rows matrix, keys by int doc id, int doc id per chunk)."""
    ids = {d: i + 1 for i, d in enumerate(dict.fromkeys(doc_of))}
    keys = {i: rows.new_doc_key() for i in ids.values()}
    counters: dict[str, int] = {}
    R = []
    for t, d in zip(texts, doc_of):
        k = counters.get(d, 0)
        counters[d] = k + 1
        R.append(rows.encrypt_chunk(keys[ids[d]], rows.Chunk(ids[d], k, t)))
    return rows.rows_to_matrix(R), keys, np.array([ids[d] for d in doc_of])


def recall(selected_docs: set, relevant: set) -> float:
    return len(selected_docs & relevant) / len(relevant) if relevant else 0.0


def ndcg_at_k(ranked_docs: list, relevant: set, k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked_docs[:k]) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def rank_docs(chunk_idx, scores, doc_of) -> list:
    """Doc ranking by max chunk score."""
    best: dict = {}
    for i, s in zip(chunk_idx, scores):
        d = doc_of[i]
        if d not in best or s > best[d]:
            best[d] = s
    return sorted(best, key=lambda d: -best[d])


def save(name: str, obj) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    f = RESULTS / f"{name}.json"
    f.write_text(json.dumps(obj, indent=1, default=float))
    print(f"wrote {f}")
    return f
