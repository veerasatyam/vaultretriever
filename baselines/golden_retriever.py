"""Re-implementation of GoldenRetriever's retrieval (Gao et al., arXiv:2607.29019) for comparison.

Differences from VaultRetriever, matching the original design:
  * the corpus is plaintext token IDs (vocabulary up to 60,000) on the server
  * one fixed threshold tau
  * Chebyshev step indicator followed by the degree-7 polarization
    f7(x) = 35x^4 - 84x^5 + 70x^6 - 20x^7
  * full-structure return: every one of the B x T masked token entries comes back
We run it as a two-party deployment (the client holds the key) so the latency
is comparable; the original's third party only changes who decrypts.

Token IDs up to 60,000 need a mask accurate to ~8e-6, which the 33-bit scale
used by VaultRetriever cannot give after f7's large coefficients. The baseline
therefore gets its own, more precise context (PARAMS: 40-bit scale, depth 14,
still ring 2^15 at 128-bit security), which is favourable to it.
"""
from __future__ import annotations

import re
import time

import numpy as np

from vault.crypto.ckks import HEParams
from vault.he import buckets as bk
from vault.he import polarize as pol
from vault.he.packing import next_pow2
from vault.he.similarity import encrypted_scores
from vault.he.threshold import ThresholdConfig, encrypted_indicator

PARAMS = HEParams(depth=14, scale_bits=40)
WORD = re.compile(r"\w+|[^\w\s]")


class Vocab:
    def __init__(self, texts: list[str], size: int = 60000):
        from collections import Counter

        c = Counter(t for x in texts for t in WORD.findall(x.lower()))
        self.itos = ["<pad>", "<unk>"] + [w for w, _ in c.most_common(size - 2)]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, text: str, T: int) -> np.ndarray:
        ids = [self.stoi.get(t, 1) for t in WORD.findall(text.lower())][:T]
        return np.array(ids + [0] * (T - len(ids)), dtype=np.float64)


def golden_config(tau: float, cheb_degree: int = 119, steepness: float = 40.0) -> ThresholdConfig:
    # scores are cosines in [-1, 1]; gamma keeps gamma * (s - tau) inside [-1, 1]
    return ThresholdConfig(mode="fixed", tau=tau, gamma=1.0 / (1.0 + abs(tau)), squash=False,
                           cheb_degree=cheb_degree, steepness=steepness)


def run(ev, ct_q, D: np.ndarray, tokens: np.ndarray, tau: float, polarizer: str = "f7"):
    """Server side. tokens: B x T token-ID matrix (plaintext). Returns (cts, timings)."""
    B = D.shape[0]
    cfg = golden_config(tau)
    T = {}
    t0 = time.perf_counter()
    ct_s = encrypted_scores(ev, ct_q, D, cfg.gamma)
    T["similarity"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    ct_m = encrypted_indicator(ev, ev.cc.EvalSub(ct_s, cfg.gamma * tau), cfg)
    T["threshold"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    # padded slots have score 0 < tau, so they polarize to ~0 like any unselected row
    ct_m = pol.encrypted(ev, ct_m, polarizer)
    if next_pow2(B) > B:  # but the copies made by replicate() must not overlap real rows
        valid = np.zeros(ev.slots)
        valid[:B] = 1
        ct_m = ev.mult_plain(ct_m, valid)
    T["polarize"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    rep = ev.replicate(ct_m, next_pow2(B))
    cts = bk.encrypted_full_return(ev, rep, tokens)
    T["return"] = time.perf_counter() - t0
    T["total"] = sum(T.values())
    return [ev.compress(c, 1) for c in cts], T


def decode(values: list[np.ndarray], B: int, T: int, slots: int) -> np.ndarray:
    return np.rint(bk.unpack_full_return(values, B, T, slots))
