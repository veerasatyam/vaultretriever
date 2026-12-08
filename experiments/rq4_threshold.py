"""RQ4: does the adaptive threshold help?

Fixed tau (GoldenRetriever) vs. adaptive tau_q = mu_q + alpha * sigma_q (with
the tangent approximation of sigma used under encryption), swept over tau and
alpha on SciFact candidate sets. Reports recall, documents selected, the rate
of empty selections and of over-selection (more rows than a bucket budget K_max).
"""
from __future__ import annotations

import numpy as np

from experiments.common import base_args, embed_corpus, recall, save
from experiments.datasets import BM25Index, candidate_set, chunk_corpus, load_beir
from vault.he.threshold import calibrate_scores, plain_threshold


def stats(select, S, cand, qids, ds, cc, kmax):
    rec, nsel, empty, over = [], [], 0, 0
    for s, q in zip(S, qids):
        sel_idx = cand[q][select(s) > 0.5]
        docs = {cc.doc_of[i] for i in sel_idx}
        rec.append(recall(docs, ds.qrels[q]))
        nsel.append(len(sel_idx))
        empty += len(sel_idx) == 0
        over += len(sel_idx) > kmax
    n = len(S)
    return dict(recall=float(np.mean(rec)), rows_selected=float(np.mean(nsel)), empty_rate=empty / n, over_rate=over / n)


def main():
    ap = base_args(__doc__)
    ap.add_argument("--B", type=int, default=100)
    ap.add_argument("--negatives", default="hard")
    ap.add_argument("--kmax", type=int, default=12)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    ds = load_beir(a.dataset)
    cc = chunk_corpus(ds)
    qids = list(ds.queries)
    D, Q, emb_name = embed_corpus(cc.texts, [ds.queries[q] for q in qids], a.embedder, a.dataset)
    bm25 = BM25Index(cc.texts) if a.negatives == "hard" else None
    cand = {q: candidate_set(cc, ds.qrels[q], a.B, ds.queries[q], rng, a.negatives, bm25) for q in qids}
    S = [D[cand[q]] @ Q[i] for i, q in enumerate(qids)]
    tune = S[:50]
    fixed = [dict(tau=float(t), **stats(lambda s, t=t: (s > t).astype(float), S[50:], cand, qids[50:], ds, cc, a.kmax))
             for t in np.arange(0.05, 0.95, 0.05)]
    adaptive = []
    for al in np.arange(0.5, 4.01, 0.25):
        cal = calibrate_scores(tune, al)
        exact = stats(lambda s: (s > s.mean() + al * s.std()).astype(float), S[50:], cand, qids[50:], ds, cc, a.kmax)
        adaptive.append(dict(alpha=float(al), **stats(lambda s, c=cal: plain_threshold(s, c), S[50:], cand, qids[50:],
                                                      ds, cc, a.kmax), exact_sigma_recall=exact["recall"]))
    for r in fixed:
        print("fixed", {k: round(v, 3) for k, v in r.items()})
    for r in adaptive:
        print("adaptive", {k: round(v, 3) for k, v in r.items()})
    save(f"rq4_threshold_{a.dataset}_B{a.B}", dict(embedder=emb_name, B=a.B, kmax=a.kmax, fixed=fixed, adaptive=adaptive))


if __name__ == "__main__":
    main()
