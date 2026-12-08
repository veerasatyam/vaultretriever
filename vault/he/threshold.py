"""Threshold selection on encrypted scores (contribution C5).

Adaptive threshold tau_q = mu_q + alpha * sigma_q, computed per query entirely
under encryption:

* mu and E[s^2] come from rotate-and-sum over the slots.
* sigma = sqrt(var) would need a deep square-root polynomial. We use the
  tangent of sqrt at a public corpus-level sigma0:
      sigma ~= var / (2 sigma0) + sigma0 / 2,
  which by AM-GM is always >= the true sigma (the threshold is never looser
  than intended) and is within 5% for sigma in [0.73, 1.37] * sigma0.
  It costs no extra level because the constants fold into existing products.
* A cheap squash p(x) = 1.5 x - 0.5 x^3 (depth 2) maps [-2, 2] into [-1, 1]
  monotonically. Chebyshev approximations blow up outside their interval, so
  this doubles the safe input range (headroom for near-duplicate queries)
  while making the slope at 0 steeper.
* The indicator 1[t > 0] is a Chebyshev approximation of the smooth step
  h(t) = (1 + tanh(k t)) / 2 on [-1, 1]; the polarization step then removes
  the residual error.

Depth: scores 1 -> t 3 -> squash 5 -> indicator 12 (degree 119) -> f5 15 -> buckets 16.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class ThresholdConfig:
    mode: str = "adaptive"  # "adaptive" (mu + alpha sigma) or "fixed" (tau)
    alpha: float = 2.0
    tau: float = 0.5  # fixed mode, in raw cosine units
    gamma: float = 1.0  # public score scale so that gamma * (s - tau) lies in [-1, 1]
    sigma0: float = 0.1  # public corpus-level std of scores (raw units)
    steepness: float = 40.0  # k in tanh(k t)
    cheb_degree: int = 119  # depth 7 in OpenFHE; error ~5e-3 at steepness 40, removed by f5
    squash: bool = True

    def to_dict(self):
        return asdict(self)


def cheb_depth(degree: int) -> int:
    """OpenFHE's Paterson-Stockmeyer depth for EvalChebyshevFunction."""
    for d, lim in ((3, 5), (4, 13), (5, 27), (6, 59), (7, 119), (8, 247), (9, 495), (10, 1007)):
        if degree <= lim:
            return d
    return 11


def smooth_step(k: float):
    return lambda x: 0.5 * (1.0 + math.tanh(k * x))


def calibrate(D: np.ndarray, sample_queries: np.ndarray | None = None, alpha: float = 2.0, margin: float = 1.1,
              n_sample: int = 64, seed: int = 0, **kw) -> ThresholdConfig:
    """Pick the public gamma and sigma0 for a corpus.

    In Mode A the server holds D and could compute these itself, so publishing
    them leaks nothing new. Without real sample queries, corpus rows are used
    as pseudo-queries with their own self-match removed (a self-match is a
    near-duplicate query; the squash step gives 2x headroom for those).
    gamma is set so that the sampled |gamma t| stays within 1 / margin.
    """
    D = np.asarray(D, dtype=np.float64)
    self_rows = None
    if sample_queries is None:
        rng = np.random.default_rng(seed)
        self_rows = rng.choice(D.shape[0], size=min(n_sample, D.shape[0]), replace=False)
        sample_queries = D[self_rows]
    S = np.asarray(sample_queries, dtype=np.float64) @ D.T
    if self_rows is not None:
        S[np.arange(len(self_rows)), self_rows] = np.nan
    mu = np.nanmean(S, axis=1, keepdims=True)
    sd = np.nanstd(S, axis=1, keepdims=True)
    sigma0 = float(np.median(sd))
    sig_lin = sd**2 / (2 * sigma0) + sigma0 / 2
    t = S - mu - alpha * sig_lin
    span = float(np.nanmax(np.abs(t))) * margin
    return ThresholdConfig(alpha=alpha, gamma=1.0 / max(span, 1e-6), sigma0=sigma0, **kw)


def calibrate_scores(score_vectors: list[np.ndarray], alpha: float = 2.0, margin: float = 1.1, **kw) -> ThresholdConfig:
    """Calibrate gamma / sigma0 from score vectors of representative (e.g. held-out) queries."""
    sds = [float(np.std(s)) for s in score_vectors]
    sigma0 = float(np.median(sds))
    span = 0.0
    for s in score_vectors:
        mu, sd = float(np.mean(s)), float(np.std(s))
        t = s - mu - alpha * (sd**2 / (2 * sigma0) + sigma0 / 2)
        span = max(span, float(np.abs(t).max()))
    return ThresholdConfig(alpha=alpha, gamma=1.0 / max(span * margin, 1e-6), sigma0=sigma0, **kw)


def plain_threshold(s: np.ndarray, cfg: ThresholdConfig) -> np.ndarray:
    """Plaintext reference of the exact selection rule (what HE approximates)."""
    if cfg.mode == "fixed":
        return (s > cfg.tau).astype(float)
    mu = s.mean()
    var = s.var()
    sigma_lin = var / (2 * cfg.sigma0) + cfg.sigma0 / 2
    return (s - mu - cfg.alpha * sigma_lin > 0).astype(float)


def plain_t(s: np.ndarray, cfg: ThresholdConfig) -> np.ndarray:
    if cfg.mode == "fixed":
        return cfg.gamma * (s - cfg.tau)
    mu = s.mean()
    var = s.var()
    return cfg.gamma * (s - mu - cfg.alpha * (var / (2 * cfg.sigma0) + cfg.sigma0 / 2))


def encrypted_t(ev, ct_s, B: int, cfg: ThresholdConfig):
    """ct_s holds gamma*s_i in slots i < B and zeros elsewhere. Returns Enc(gamma * (s - tau_q))."""
    cc = ev.cc
    if cfg.mode == "fixed":
        return cc.EvalSub(ct_s, cfg.gamma * cfg.tau)
    g = cfg.gamma
    # work in scaled units: s' = g s, sigma0' = g sigma0
    sig0 = g * cfg.sigma0
    c0 = cfg.alpha / (2 * sig0)
    S1 = ev.sum_all(ct_s)  # level 1
    S2 = ev.sum_all(cc.EvalMult(ct_s, ct_s))  # level 2
    mu = cc.EvalMult(S1, 1.0 / B)  # level 2
    mu_c = cc.EvalMult(S1, math.sqrt(c0) / B)  # level 2
    a_var = cc.EvalSub(cc.EvalMult(S2, c0 / B), cc.EvalMult(mu_c, mu_c))  # alpha*var/(2 sig0), level 3
    a_sigma = cc.EvalAdd(a_var, cfg.alpha * sig0 / 2)
    return cc.EvalSub(cc.EvalSub(ct_s, mu), a_sigma)


def squash(x):
    return 1.5 * x - 0.5 * x**3


def plain_mask(s: np.ndarray, cfg: ThresholdConfig) -> np.ndarray:
    """What the encrypted indicator computes (before polarization), in plaintext."""
    t = plain_t(s, cfg)
    if cfg.squash:
        t = squash(t)
    return 0.5 * (1.0 + np.tanh(cfg.steepness * t))


def encrypted_squash(ev, ct):
    cc = ev.cc
    x2 = cc.EvalMult(ct, ct)
    return cc.EvalAdd(cc.EvalMult(x2, cc.EvalMult(ct, -0.5)), cc.EvalMult(ct, 1.5))


_COEFF_CACHE: dict[tuple[float, int], list[float]] = {}


def cheb_coefficients(steepness: float, degree: int) -> list[float]:
    """Chebyshev interpolant of the smooth step on [-1, 1], in OpenFHE's convention
    (f ~ c0/2 + sum_k c_k T_k). Computed in numpy so no Python callback runs inside OpenFHE."""
    key = (float(steepness), int(degree))
    if key not in _COEFF_CACHE:
        from numpy.polynomial import chebyshev as C

        c = C.chebinterpolate(lambda x: 0.5 * (1.0 + np.tanh(steepness * x)), degree)
        c[0] *= 2.0
        _COEFF_CACHE[key] = [float(v) for v in c]
    return _COEFF_CACHE[key]


def encrypted_indicator(ev, ct_t, cfg: ThresholdConfig):
    if cfg.squash:
        ct_t = encrypted_squash(ev, ct_t)
    return ev.cc.EvalChebyshevSeries(ct_t, cheb_coefficients(cfg.steepness, cfg.cheb_degree), -1.0, 1.0)
