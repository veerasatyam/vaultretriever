"""Encrypted similarity s = gamma * D q (Mode A: ciphertext query x plaintext embeddings).

The device sends one ciphertext holding the unit-norm query embedding
replicated with period d_pad. The server multiplies by the generalised
diagonals of D and gets all B scores in one ciphertext (slot i = score of row i).
The public calibration factor gamma is folded into D for free so that later
steps see scores on a [-1, 1] scale.
"""
from __future__ import annotations

import numpy as np

from .packing import matvec, next_pow2


def query_period(dim: int) -> int:
    return next_pow2(dim)


def encode_query(q: np.ndarray, slots: int) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).ravel()
    p = query_period(q.size)
    if slots % p:
        raise ValueError("embedding period must divide slot count")
    block = np.zeros(p)
    block[: q.size] = q
    return np.tile(block, slots // p)


def encrypted_scores(ev, ct_q, D: np.ndarray, gamma: float = 1.0, cache=None, cache_key=None):
    """Returns one ciphertext whose slot i holds gamma * <D_i, q> for i < B, zero after."""
    B, d = D.shape
    if B > ev.slots:
        raise ValueError(f"B={B} rows exceed {ev.slots} slots; shard the corpus")
    p = query_period(d)
    (ct_s,) = matvec(ev, ct_q, gamma * D.astype(np.float64), p, cache=cache, cache_key=cache_key)
    return ct_s
