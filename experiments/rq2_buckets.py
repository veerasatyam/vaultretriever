"""RQ2: how much do buckets save, and how often does decoding succeed?

Part 1 (plaintext simulation of the exact bucket algebra, many trials): decode
success rate of the peeling decoder as a function of the number of selected
rows K, the bucket count N_b and the number of hashes r.
Part 2 (analytic + measured ciphertext size): response size for bucketed
return vs. full return of every masked row (VaultRetriever without buckets)
vs. GoldenRetriever's B x T token return.
"""
from __future__ import annotations

import math

import numpy as np

from experiments.common import base_args, save
from vault.crypto import rows
from vault.decode import peel
from vault.he import buckets as bk
from vault.he.packing import next_pow2


def success_curve(Ks, n_buckets, r_hash, trials, rng):
    keys = {1: rows.new_doc_key()}
    pool = [rows.encrypt_chunk(keys[1], rows.Chunk(1, i, f"row {i}")) for i in range(max(Ks) * 4)]
    out = {}
    for K in Ks:
        ok = 0
        rec = 0
        for _ in range(trials):
            pick = rng.choice(len(pool), size=K, replace=False)
            fresh = [rows.encrypt_chunk(keys[1], rows.Chunk(1, int(i), f"row {i}")) for i in pick]  # fresh nonces
            X = rows.rows_to_matrix(fresh)
            A = bk.bucket_matrix(X, n_buckets, r_hash)
            Y = bk.plain_buckets(X, np.ones(K), A)
            d = peel(Y.ravel(), keys, n_buckets, r_hash, scaled=False)
            ok += len(d.chunks) == K
            rec += len(d.chunks) / K
        out[K] = dict(success=ok / trials, recovered=rec / trials)
    return out


def main():
    ap = base_args(__doc__)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--ct-bytes", type=float, default=526123, help="measured size of one compressed result ciphertext")
    ap.add_argument("--slots", type=int, default=1 << 14)
    ap.add_argument("--tokens", type=int, default=128, help="GoldenRetriever tokens per document")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    curves = {}
    for nb in (12, 24, 30, 60):
        for r in (2, 3, 4):
            Ks = [k for k in (1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 30, 40) if k <= nb]
            curves[f"Nb{nb}_r{r}"] = success_curve(Ks, nb, r, a.trials, rng)
            print(nb, r, {k: v["success"] for k, v in curves[f"Nb{nb}_r{r}"].items()})

    sizes = []
    for B in (100, 500, 1000, 2000, 5000, 10000):
        p = next_pow2(B)
        per = a.slots // p
        n_full = math.ceil(rows.ROW_BYTES / per)
        n_golden = math.ceil(a.tokens / per)
        for nb in (24, 30, 60):
            n_b = math.ceil(nb * rows.ROW_BYTES / a.slots)
            sizes.append(dict(B=B, n_buckets=nb, bucket_cts=n_b, full_cts=n_full, golden_cts=n_golden,
                              bucket_MB=n_b * a.ct_bytes / 1e6, full_MB=n_full * a.ct_bytes / 1e6,
                              golden_MB=n_golden * a.ct_bytes / 1e6,
                              plaintext_rows_MB=B * rows.ROW_BYTES / 1e6))
    for s in sizes:
        print(s)
    save("rq2_buckets", dict(trials=a.trials, curves=curves, sizes=sizes))


if __name__ == "__main__":
    main()
