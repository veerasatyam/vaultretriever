"""RQ3: is the error budget right?

For each polarizer (f3, f5, f3 o f3, GoldenRetriever's f7) and bucket load n_b,
inject a per-row indicator error delta before polarization (every unselected
row gets delta, every selected row 1 - delta) and measure, over real AES-GCM
rows, the fraction of buckets whose bytes round correctly and whose GCM tag
verifies. The analytic bound predicts failure once poly_error(delta) * 510 * n_b > 1.
Also reports the measured indicator error of the actual CKKS pipeline.
"""
from __future__ import annotations

import numpy as np

from experiments.common import base_args, save
from vault.crypto import rows
from vault.decode import peel
from vault.he import buckets as bk
from vault.he import polarize as pol
from vault.he.threshold import ThresholdConfig, cheb_coefficients


def trial(poly, delta, B, nb, K, rng, keys):
    R = [rows.encrypt_chunk(keys[1], rows.Chunk(1, i, "x" * 40)) for i in range(B)]
    X = rows.rows_to_matrix(R)
    sel = rng.choice(B, K, replace=False)
    raw = np.full(B, delta)
    raw[sel] = 1 - delta
    m = pol.plain(poly, raw)
    A = bk.bucket_matrix(X, nb)
    Y = bk.plain_buckets(X, m, A)
    d = peel(Y.ravel(), keys, nb, scaled=False)
    return len(d.chunks) / K


def main():
    ap = base_args(__doc__)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--K", type=int, default=4)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    keys = {1: rows.new_doc_key()}
    nb = 24
    res = []
    for B in (100, 300, 1000):
        n_b = pol.rows_per_bucket(B, nb)
        for poly in ("none", "f3", "f5", "f3f3", "f7"):
            for delta in (1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2):
                rec = float(np.mean([trial(poly, delta, B, nb, a.K, rng, keys) for _ in range(a.trials)]))
                bound = pol.POLYS[poly]["bound"](delta)
                res.append(dict(B=B, n_b=n_b, poly=poly, delta=delta, recovered=rec, poly_error=bound,
                                budget=pol.budget(n_b), predicted_ok=bool(bound < pol.budget(n_b)),
                                depth=pol.POLYS[poly]["depth"]))
                print(res[-1])
    # Chebyshev approximation error of the indicator actually used (plaintext evaluation of the same series)
    from numpy.polynomial import chebyshev as C

    x = np.linspace(-1, 1, 20001)
    cheb = []
    for deg in (59, 119, 247):
        for k in (20, 30, 40, 60):
            c = np.array(cheb_coefficients(k, deg))
            c[0] /= 2
            err = float(np.abs(C.chebval(x, c) - 0.5 * (1 + np.tanh(k * x))).max())
            cheb.append(dict(degree=deg, steepness=k, max_error=err, band=float(np.arctanh(0.96) / k)))
    default = ThresholdConfig()
    save("rq3_error_budget", dict(K=a.K, n_buckets=nb, results=res, chebyshev=cheb,
                                  default=dict(degree=default.cheb_degree, steepness=default.steepness)))


if __name__ == "__main__":
    main()
