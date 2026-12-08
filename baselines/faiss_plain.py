"""Plaintext baseline: FAISS exact inner-product top-k over the same embeddings."""
from __future__ import annotations

import numpy as np


class FaissTopK:
    def __init__(self, D: np.ndarray):
        import faiss

        self.index = faiss.IndexFlatIP(D.shape[1])
        self.index.add(np.ascontiguousarray(D, dtype=np.float32))

    def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        s, i = self.index.search(np.ascontiguousarray(q.reshape(1, -1), dtype=np.float32), k)
        return i[0], s[0]
