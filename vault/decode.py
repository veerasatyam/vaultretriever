"""Device-side decoder: encrypted buckets -> verified chunks (peeling decoder).

1. Decrypt the bucket ciphertexts and reshape to n_buckets x 544 reals.
2. A bucket is *pure* if rounding gives bytes in 0..255 that parse as a row
   whose AES-GCM tag verifies under a key the device holds.
3. A pure bucket's row is subtracted from the other buckets it hashes to
   (positions come from its nonce), which may make them pure. Repeat.

Scale-aware peeling: a row whose score sits inside the indicator's transition
band gets a mask c strictly between 0 and 1, so a bucket may hold c * row.
Because a row is a vector of integers 0..255, the decoder tries the at most
255 scales c = max(v) / k that make the largest entry an integer, and accepts
one only if the rescaled vector rounds cleanly *and* its GCM tag verifies
(false acceptance 2^-128). Such rows are reported with their scale, which is
the encrypted pipeline's own confidence that the row passed the threshold.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .crypto.rows import ROW_BYTES, Chunk, row_nonce, try_decrypt_row
from .he.buckets import positions


@dataclass
class DecodeResult:
    chunks: list[Chunk]
    scales: list[float]
    rows: list[bytes]
    empty_buckets: int
    unresolved_buckets: int
    peel_rounds: int
    stats: dict = field(default_factory=dict)

    hard_unresolved: int = 0

    @property
    def complete(self) -> bool:
        """True if no bucket still holds more than half a row (residual byte > 127.5).

        Rows whose score falls in the indicator's narrow transition band get a
        mask strictly between 0 and 1. The bucket step adds CKKS noise of about
        0.03 (median) to 0.2 (max) per value, so the decoder can recover a scaled
        row c * row reliably only for c above roughly 0.5; smaller ones leave a
        "soft" residue. A mask below 0.5 means the row is below the selection
        cut (t < 0), so soft residue is reported but is not a failure.
        """
        return self.hard_unresolved == 0


def _as_row(vec: np.ndarray, tol: float) -> bytes | None:
    r = np.rint(vec)
    if np.abs(vec - r).max() > tol or r.min() < 0 or r.max() > 255:
        return None
    return r.astype(np.uint8).tobytes()


def _try_bucket(v: np.ndarray, keys, tol: float, scaled: bool, min_scale: float):
    """Return (row, chunk, scale) if v is (a multiple of) one authentic row."""
    row = _as_row(v, tol)
    if row is not None:
        ch = try_decrypt_row(keys, row)
        if ch is not None:
            return row, ch, 1.0
    if not scaled:
        return None
    m = float(v.max())
    if m <= 0:
        return None
    k_lo = max(1, int(np.floor(m / 1.05)))
    k_hi = int(min(255, np.ceil(m / min_scale)))
    tried: set[bytes] = set()
    for k in range(k_lo, k_hi + 1):
        c = m / k
        if c > 1.05 or c < min_scale:
            continue
        r = np.rint(v / c)
        if r.min() < 0 or r.max() > 255:
            continue
        # refine the scale by least squares against the rounded row, then re-round
        rr = float(r @ r)
        if rr == 0:
            continue
        c = float(v @ r) / rr
        w = v / c
        r = np.rint(w)
        if np.abs(w - r).max() > 0.4 or r.min() < 0 or r.max() > 255:
            continue
        row = r.astype(np.uint8).tobytes()
        if row in tried:
            continue
        tried.add(row)
        ch = try_decrypt_row(keys, row)  # the GCM tag rules out false matches
        if ch is not None:
            return row, ch, c
    return None


def peel(Y: np.ndarray, keys: dict[int, bytes], n_buckets: int, r_hash: int = 3, seed: bytes = b"",
         tol: float = 0.45, empty_tol: float = 0.5, scaled: bool = True, min_scale: float = 1e-3,
         hard_tol: float = 127.5) -> DecodeResult:
    Y = np.array(Y, dtype=np.float64).reshape(n_buckets, ROW_BYTES)
    found: dict[bytes, tuple[Chunk, float]] = {}
    rounds = 0
    progress = True
    while progress:
        progress = False
        rounds += 1
        for b in range(n_buckets):
            if np.abs(Y[b]).max() < empty_tol:
                continue
            hit = _try_bucket(Y[b], keys, tol, scaled, min_scale)
            if hit is None:
                continue
            row, ch, c = hit
            vec = np.frombuffer(row, dtype=np.uint8).astype(np.float64)
            for pb in positions(row_nonce(row), n_buckets, r_hash, seed):
                Y[pb] -= c * vec
            prev = found.get(row)
            found[row] = (ch, c + (prev[1] if prev else 0.0))
            progress = True
    resid = np.abs(Y).max(axis=1)
    empty = int((resid < empty_tol).sum())
    return DecodeResult(
        chunks=[v[0] for v in found.values()], scales=[v[1] for v in found.values()],
        rows=list(found.keys()), empty_buckets=empty, unresolved_buckets=n_buckets - empty, peel_rounds=rounds,
        stats={"residual_max": resid.round(3).tolist()}, hard_unresolved=int((resid > hard_tol).sum()),
    )


def decode_full(Yfull: np.ndarray, keys: dict[int, bytes], tol: float = 0.45, hard_tol: float = 127.5) -> DecodeResult:
    """Decoder for the un-bucketed ablation: every row is returned (masked)."""
    found: dict[bytes, tuple[Chunk, float]] = {}
    bad = 0
    for vec in Yfull:
        if np.abs(vec).max() < 0.5:
            continue
        hit = _try_bucket(vec, keys, tol, True, 1e-3)
        if hit is None:
            bad += int(np.abs(vec).max() > hard_tol)
        else:
            found[hit[0]] = (hit[1], hit[2])
    return DecodeResult([v[0] for v in found.values()], [v[1] for v in found.values()],
                        list(found.keys()), 0, bad, 1, hard_unresolved=bad)
