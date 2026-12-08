"""Mask polarization and the byte-domain error budget (contribution C2).

After bucketing, bucket b holds sum_r m_r * X_r over the n_b rows hashed to
it. A wrongly kept row (mask error delta' after polarization) adds up to
255 * delta' to each byte, and n_b of them add up. Bytes round correctly if

    255 * n_b * delta' < 1/2   =>   delta' < 1 / (510 n_b).

Polynomials (all map 0 -> 0, 1 -> 1 with flat derivatives there):

* f3(x)   = 3x^2 - 2x^3                    worst case 3 delta^2 + 2 delta^3     depth 2
* f5(x)   = 10x^3 - 15x^4 + 6x^5           worst case ~10 delta^3              depth 3
* f3 o f3                                   worst case ~27 delta^4              depth 4
* f7(x)   = 35x^4 - 84x^5 + 70x^6 - 20x^7  (GoldenRetriever) ~35 delta^4       depth 3

The validity mask (zero for slots >= B) is folded into f3 and f5 at no
extra depth.
"""
from __future__ import annotations

import numpy as np

POLYS = {
    "f3": dict(depth=2, bound=lambda d: 3 * d**2 + 2 * d**3),
    "f5": dict(depth=3, bound=lambda d: 10 * d**3 + 15 * d**4 + 6 * d**5),
    "f3f3": dict(depth=4, bound=lambda d: (lambda e: 3 * e**2 + 2 * e**3)(3 * d**2 + 2 * d**3)),
    "f7": dict(depth=3, bound=lambda d: 35 * d**4 + 84 * d**5 + 70 * d**6 + 20 * d**7),
    "none": dict(depth=0, bound=lambda d: d),
}

COEFFS = {
    "f3": [0, 0, 3, -2],
    "f5": [0, 0, 0, 10, -15, 6],
    "f7": [0, 0, 0, 0, 35, -84, 70, -20],
}


def budget(n_b: float) -> float:
    """Largest tolerated per-row mask error when n_b rows share a bucket."""
    return 1.0 / (510.0 * max(n_b, 1.0))


def rows_per_bucket(B: int, n_buckets: int, r: int = 3) -> float:
    return r * B / n_buckets


def choose(delta: float, n_b: float, max_depth: int = 4) -> str | None:
    """Lowest-depth polynomial whose worst-case error fits the budget."""
    b = budget(n_b)
    for name in sorted(POLYS, key=lambda k: POLYS[k]["depth"]):
        if name == "none" and delta >= b:
            continue
        if POLYS[name]["depth"] <= max_depth and POLYS[name]["bound"](delta) < b:
            return name
    return None


def plain(name: str, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if name == "none":
        return x
    if name == "f3f3":
        return plain("f3", plain("f3", x))
    return np.polynomial.polynomial.polyval(x, COEFFS[name])


def _f3_masked(ev, ct, valid):
    """x * (3 v x) - x^2 * (2 v x): equals f3(x) where valid == 1 and 0 elsewhere, depth 2."""
    cc = ev.cc
    x2 = cc.EvalMult(ct, ct)
    if valid is None:
        a, b = cc.EvalMult(ct, 3.0), cc.EvalMult(ct, 2.0)
    else:
        a, b = ev.mult_plain(ct, 3.0 * valid), ev.mult_plain(ct, 2.0 * valid)
    return cc.EvalSub(cc.EvalMult(ct, a), cc.EvalMult(x2, b))


def encrypted(ev, ct, name: str, valid: np.ndarray | None = None):
    """Apply polynomial ``name``; if ``valid`` is given also zero the slots where valid == 0."""
    cc = ev.cc
    if name == "f3":
        return _f3_masked(ev, ct, valid)
    if name == "f3f3":
        return _f3_masked(ev, _f3_masked(ev, ct, valid), None)
    if name == "none":
        return ct if valid is None else ev.mult_plain(ct, valid)
    # explicit low-depth factorisations: OpenFHE's generic EvalPoly loses ~1e-4 of
    # precision on these large-coefficient polynomials at a 33-40 bit scale
    x2 = cc.EvalMult(ct, ct)
    if name == "f5":  # x^3 (6x^2 - 15x + 10) = (x^2 (x v)) (x (6x - 15) + 10), depth 3 with the mask folded in
        xv = ct if valid is None else ev.mult_plain(ct, valid)
        x3 = cc.EvalMult(x2, xv)
        inner = cc.EvalAdd(cc.EvalMult(ct, cc.EvalSub(cc.EvalMult(ct, 6.0), 15.0)), 10.0)
        return cc.EvalMult(x3, inner)
    elif name == "f7":  # x^4 (x^2 (70 - 20x) + (35 - 84x)), depth 3
        x4 = cc.EvalMult(x2, x2)
        inner = cc.EvalAdd(cc.EvalMult(x2, cc.EvalAdd(cc.EvalMult(ct, -20.0), 70.0)),
                           cc.EvalAdd(cc.EvalMult(ct, -84.0), 35.0))
        out = cc.EvalMult(x4, inner)
    else:
        raise ValueError(name)
    return out if valid is None else ev.mult_plain(out, valid)
