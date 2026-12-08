"""Bucketed oblivious return (contribution C3).

Each row r is hashed, from its public GCM nonce, to ``r_hash`` (default 3)
distinct buckets among ``n_buckets``. The server computes

    Y = A diag(m) X       (A: public 0/1 bucket matrix, X: B x 544 bytes)

as one encrypted matrix-vector product: Y[b, c] = sum_r (A[b, r] X[r, c]) m_r.
The output is always n_buckets x 544 values, whatever matched. The device
decrypts, and the GCM tag tells pure buckets (exactly one row) from
collisions, which are then peeled as in an invertible Bloom lookup table.
"""
from __future__ import annotations

import hashlib

import numpy as np

from ..crypto.rows import DOC_ID_BYTES, NONCE_BYTES, ROW_BYTES
from .packing import matvec, next_pow2


def positions(nonce: bytes, n_buckets: int, r_hash: int = 3, seed: bytes = b"") -> list[int]:
    """r_hash distinct bucket indices derived from a row's nonce (public)."""
    if r_hash > n_buckets:
        raise ValueError("need at least r_hash buckets")
    out: list[int] = []
    ctr = 0
    while len(out) < r_hash:
        h = hashlib.sha256(b"VR-bucket" + seed + nonce + ctr.to_bytes(4, "big")).digest()
        for i in range(0, 32, 4):
            v = int.from_bytes(h[i : i + 4], "big") % n_buckets
            if v not in out:
                out.append(v)
            if len(out) == r_hash:
                break
        ctr += 1
    return out


def bucket_matrix(X: np.ndarray, n_buckets: int, r_hash: int = 3, seed: bytes = b"") -> np.ndarray:
    """0/1 matrix A (n_buckets x B)."""
    B = X.shape[0]
    A = np.zeros((n_buckets, B), dtype=np.float64)
    for r in range(B):
        nonce = bytes(X[r, DOC_ID_BYTES : DOC_ID_BYTES + NONCE_BYTES])
        A[positions(nonce, n_buckets, r_hash, seed), r] = 1.0
    return A


def output_matrix(X: np.ndarray, A: np.ndarray) -> np.ndarray:
    """M with M[b*544 + c, r] = A[b, r] * X[r, c]  (n_buckets*544 x B)."""
    nb, B = A.shape
    M = A[:, None, :] * X.T.astype(np.float64)[None, :, :]  # nb x 544 x B
    return M.reshape(nb * ROW_BYTES, B)


def plain_buckets(X: np.ndarray, m: np.ndarray, A: np.ndarray) -> np.ndarray:
    return (A * m[None, :]) @ X.astype(np.float64)


def max_buckets_per_ciphertext(slots: int) -> int:
    return slots // ROW_BYTES


def encrypted_buckets(ev, ct_mask_rep, X: np.ndarray, A: np.ndarray, cache=None, cache_key=None):
    """ct_mask_rep: polarized mask replicated with period next_pow2(B). Returns list of cts."""
    B = X.shape[0]
    p = next_pow2(B)
    M = output_matrix(X, A)
    return matvec(ev, ct_mask_rep, M, p, cache=cache, cache_key=cache_key)


# -- full (un-bucketed) return, used by the ablation and the GoldenRetriever baseline ----
def full_return_layout(X: np.ndarray, slots: int) -> tuple[list[np.ndarray], int, int]:
    """Pack columns of X (B x T) so that one ciphertext carries slots/p columns."""
    B, T = X.shape
    p = next_pow2(B)
    per = slots // p
    pts = []
    for c0 in range(0, T, per):
        v = np.zeros(slots)
        for j, c in enumerate(range(c0, min(c0 + per, T))):
            v[j * p : j * p + B] = X[:, c]
        pts.append(v)
    return pts, p, per


def encrypted_full_return(ev, ct_mask_rep, X: np.ndarray):
    pts, _, _ = full_return_layout(X, ev.slots)
    return [ev.mult_plain(ct_mask_rep, v) for v in pts]


def unpack_full_return(values: list[np.ndarray], B: int, T: int, slots: int) -> np.ndarray:
    p = next_pow2(B)
    per = slots // p
    out = np.zeros((B, T))
    for i, v in enumerate(values):
        for j in range(per):
            c = i * per + j
            if c >= T:
                break
            out[:, c] = v[j * p : j * p + B]
    return out
