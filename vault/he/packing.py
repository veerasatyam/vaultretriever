"""Halevi-Shoup diagonal packing with baby-step giant-step (BSGS) rotations.

Computes y = M x for a plaintext matrix M (n_out x p) and an encrypted vector x
that is *replicated* with period p (p a power of two dividing the slot count).
Generalised diagonals: P_k[j] = M[j, (j + k) mod p], and

    y = sum_k P_k * rot(x, k) = sum_g rot( sum_i rot(P_{g b + i}, -g b) * rot(x, i), g b ).

Only rotation keys for 1 and b (both powers of two) are needed. Up to
``slots`` outputs come out in one ciphertext, so B scores, or N_b x 544 bucket
bytes, cost one ciphertext regardless of how many rows matched.
"""
from __future__ import annotations

import math

import numpy as np


def next_pow2(n: int) -> int:
    return 1 << max(0, math.ceil(math.log2(max(1, n))))


def bsgs_split(p: int) -> tuple[int, int]:
    """Baby step b1 and giant count g so that b1 * g = p, b1 ~ sqrt(p), both powers of two."""
    b1 = 1 << (int(math.log2(p)) + 1) // 2
    return b1, p // b1


def diagonals(M: np.ndarray, p: int, slots: int) -> np.ndarray:
    """Return the p generalised diagonals (p x slots) of M (n_out x <=p), zero padded."""
    n_out, n_in = M.shape
    if n_in > p or n_out > slots:
        raise ValueError("matrix does not fit")
    Mp = np.zeros((n_out, p), dtype=np.float64)
    Mp[:, :n_in] = M
    j = np.arange(n_out)
    D = np.zeros((p, slots), dtype=np.float64)
    for k in range(p):
        D[k, :n_out] = Mp[j, (j + k) % p]
    return D


def prerotated_diagonals(M: np.ndarray, p: int, slots: int) -> tuple[np.ndarray, int, int]:
    """Diagonals with the giant-step rotation already applied (free, in plaintext)."""
    D = diagonals(M, p, slots)
    b1, g = bsgs_split(p)
    for gi in range(g):
        shift = gi * b1
        if shift:
            D[gi * b1 : (gi + 1) * b1] = np.roll(D[gi * b1 : (gi + 1) * b1], shift, axis=1)
    return D, b1, g


def matvec(ev, ct_x, M: np.ndarray, p: int, *, cache: dict | None = None, cache_key=None):
    """Encrypted y = M x. ``ct_x`` must hold x replicated with period p.

    Returns a list of ciphertexts, one per block of ``slots`` output rows.
    """
    slots = ev.slots
    n_out = M.shape[0]
    blocks = [(s, min(s + slots, n_out)) for s in range(0, n_out, slots)]
    b1, g = bsgs_split(p)

    # baby steps: rot(x, i) for i < b1, reusing the key for 1
    baby = [ct_x]
    for _ in range(1, b1):
        baby.append(ev.cc.EvalRotate(baby[-1], 1))
    level = ct_x.GetLevel()

    outs = []
    for bi, (s, e) in enumerate(blocks):
        D, _, _ = prerotated_diagonals(M[s:e], p, slots)
        acc = None
        for gi in reversed(range(g)):
            inner = None
            for i in range(b1):
                k = gi * b1 + i
                row = D[k]
                if not row.any():
                    continue
                ck = (cache_key, bi, k) if cache is not None else None
                if ck is not None and ck in cache:
                    pt = cache[ck]
                else:
                    pt = ev.cc.MakeCKKSPackedPlaintext(row, 1, level)
                    if ck is not None:
                        cache[ck] = pt
                term = ev.cc.EvalMult(baby[i], pt)
                inner = term if inner is None else ev.cc.EvalAdd(inner, term)
            if acc is None:
                acc = inner
            else:
                acc = ev.cc.EvalRotate(acc, b1)
                if inner is not None:
                    acc = ev.cc.EvalAdd(acc, inner)
        if acc is None:  # all-zero matrix
            acc = ev.cc.EvalMult(ct_x, ev.encode(np.zeros(slots), level))
        outs.append(acc)
    return outs


def plain_matvec(M: np.ndarray, x: np.ndarray) -> np.ndarray:
    return M @ x
