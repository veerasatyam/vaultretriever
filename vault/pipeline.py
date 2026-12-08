"""The server-side homomorphic query pipeline, shared by the FastAPI server,
the baselines and the experiments. It only ever uses an evaluator (no secret key).

    Enc(q) --similarity--> Enc(gamma s) --threshold--> Enc(t) --indicator--> Enc(m~)
           --polarize(+valid mask)--> Enc(m) --replicate--> --buckets--> Enc(Y)
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .he import buckets as bk
from .he import polarize as pol
from .he.packing import next_pow2
from .he.similarity import encrypted_scores
from .he.threshold import ThresholdConfig, encrypted_indicator, encrypted_t


@dataclass
class RetrievalConfig:
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    polarizer: str = "f5"
    n_buckets: int = 30  # 30 x 544 = 16,320 values: the most that fit one ciphertext at ring 2^15
    r_hash: int = 3
    bucketed: bool = True  # False = full return of every masked row (ablation)
    seed: bytes = b""

    def to_dict(self):
        d = asdict(self)
        d["seed"] = self.seed.hex()
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["threshold"] = ThresholdConfig(**d["threshold"])
        d["seed"] = bytes.fromhex(d.get("seed", ""))
        return cls(**d)


@dataclass
class PipelineResult:
    cts: list
    timings: dict
    levels: dict
    B: int
    n_out: int


def run(ev, ct_q, D: np.ndarray, X: np.ndarray, cfg: RetrievalConfig, cache: dict | None = None,
        cache_key=None, allowed: np.ndarray | None = None) -> PipelineResult:
    """``allowed`` (bool per row): rows this user may receive. Threshold statistics use
    every row, so they stay stable when a user can read only a few chunks, but rows
    outside ``allowed`` are zeroed in the mask and never enter a bucket."""
    B = X.shape[0]
    if D.shape[0] != B:
        raise ValueError("embeddings and rows disagree")
    T: dict[str, float] = {}
    L: dict[str, int] = {}

    t0 = time.perf_counter()
    ct_s = encrypted_scores(ev, ct_q, D, cfg.threshold.gamma, cache=cache, cache_key=(cache_key, "sim"))
    T["similarity"] = time.perf_counter() - t0
    L["similarity"] = ct_s.GetLevel()

    t0 = time.perf_counter()
    ct_t = encrypted_t(ev, ct_s, B, cfg.threshold)
    L["threshold_input"] = ct_t.GetLevel()
    ct_m = encrypted_indicator(ev, ct_t, cfg.threshold)
    T["threshold"] = time.perf_counter() - t0
    L["indicator"] = ct_m.GetLevel()

    t0 = time.perf_counter()
    p = next_pow2(B)
    valid = np.zeros(ev.slots)
    valid[:B] = 1.0 if allowed is None else np.asarray(allowed, dtype=float)
    ct_m = pol.encrypted(ev, ct_m, cfg.polarizer, valid)
    T["polarize"] = time.perf_counter() - t0
    L["polarize"] = ct_m.GetLevel()

    t0 = time.perf_counter()
    ct_rep = ev.replicate(ct_m, p)
    if cfg.bucketed:
        A = bk.bucket_matrix(X, cfg.n_buckets, cfg.r_hash, cfg.seed)
        if allowed is not None:
            A[:, ~np.asarray(allowed, dtype=bool)] = 0.0
        outs = bk.encrypted_buckets(ev, ct_rep, X, A, cache=cache, cache_key=(cache_key, "bk", cfg.n_buckets, cfg.r_hash))
        n_out = cfg.n_buckets
    else:
        Xr = X if allowed is None else X * np.asarray(allowed, dtype=bool)[:, None]
        outs = bk.encrypted_full_return(ev, ct_rep, Xr)
        n_out = B
    T["return"] = time.perf_counter() - t0
    L["return"] = outs[0].GetLevel()
    outs = [ev.compress(c, 1) for c in outs]
    T["total"] = sum(T.values())
    return PipelineResult(outs, T, L, B, n_out)
