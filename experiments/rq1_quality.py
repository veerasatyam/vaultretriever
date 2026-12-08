"""RQ1: does encrypting the corpus cost retrieval quality?

For each query, a candidate set of B chunks (positives + BM25 hard or random
negatives). Compares
  faiss        plaintext FAISS top-10
  rule         VaultRetriever's selection rule computed in plaintext (adaptive tau)
  golden       GoldenRetriever's fixed-tau rule (plaintext emulation)
  vault_he     the full encrypted pipeline (CKKS + buckets + device decoding)
Selected sets are re-ranked on the device by plaintext cosine (it holds the
query and can re-embed the decrypted chunks) for nDCG@10.
"""
from __future__ import annotations

import time

import numpy as np

from baselines.faiss_plain import FaissTopK
from experiments.common import base_args, embed_corpus, encrypt_corpus, ndcg_at_k, rank_docs, recall, save
from experiments.datasets import BM25Index, candidate_set, chunk_corpus, load_beir
from vault.crypto.ckks import CKKSClient, CKKSEvaluator, HEParams
from vault.decode import peel
from vault.he.similarity import encode_query
from vault.he.threshold import ThresholdConfig, calibrate_scores, plain_threshold
from vault.pipeline import RetrievalConfig, run


def main():
    ap = base_args(__doc__)
    ap.add_argument("--B", type=int, default=100)
    ap.add_argument("--negatives", default="hard", choices=["hard", "random"])
    ap.add_argument("--n-queries", type=int, default=300)
    ap.add_argument("--n-he", type=int, default=20, help="queries also run under encryption")
    ap.add_argument("--alpha", type=float, default=None, help="default: tuned on the tuning split")
    ap.add_argument("--n-tune", type=int, default=50, help="first queries used to tune alpha/tau and calibrate")
    ap.add_argument("--tau", type=float, default=None, help="GoldenRetriever tau (default: tuned on 50 queries)")
    ap.add_argument("--n-buckets", type=int, default=30)
    ap.add_argument("--kmax", type=int, default=12, help="selection budget used when tuning tau / alpha")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    ds = load_beir(a.dataset)
    cc = chunk_corpus(ds)
    qids = list(ds.queries)[: a.n_queries]
    D, Q, emb_name = embed_corpus(cc.texts, [ds.queries[q] for q in qids], a.embedder, a.dataset)
    bm25 = BM25Index(cc.texts) if a.negatives == "hard" else None
    cand = {q: candidate_set(cc, ds.qrels[q], a.B, ds.queries[q], rng, a.negatives, bm25) for q in qids}
    tune = list(range(min(a.n_tune, len(qids) // 2)))

    kmax = a.kmax

    def tune_score(select) -> float:
        """Recall on the tuning split, only if the selection fits the bucket budget (<=5% over K_max)."""
        rec, over = [], 0
        for qi in tune:
            q = qids[qi]
            s = D[cand[q]] @ Q[qi]
            sel_idx = cand[q][select(s) > 0.5]
            rec.append(recall({cc.doc_of[i] for i in sel_idx}, ds.qrels[q]))
            over += sel_idx.size > kmax
        return float(np.mean(rec)) if over <= 0.05 * len(tune) else -1.0

    # both thresholds get the same tuning budget on the tuning split
    if a.tau is None:
        a.tau = max((tune_score(lambda s, t=t: (s > t).astype(float)), float(t)) for t in np.arange(0.05, 0.95, 0.025))[1]
    tune_scores = [D[cand[qids[qi]]] @ Q[qi] for qi in tune]
    if a.alpha is None:
        a.alpha = max((tune_score(lambda s, c=calibrate_scores(tune_scores, al): plain_threshold(s, c)), float(al))
                      for al in np.arange(0.5, 4.01, 0.25))[1]
    cal = calibrate_scores(tune_scores, a.alpha)

    rows_out = {"faiss": [], "rule": [], "golden": [], "vault_he": []}
    he = None
    if a.n_he > 0:
        X_all, keys, _ = encrypt_corpus(cc.texts, cc.doc_of)
        params = HEParams.test() if a.insecure else HEParams()
        client = CKKSClient.create(params)
        he = (client, CKKSEvaluator.from_client(client), X_all, keys)
    th = ThresholdConfig(alpha=a.alpha, gamma=cal.gamma, sigma0=cal.sigma0)

    eval_q = [qi for qi in range(len(qids)) if qi not in set(tune)]
    for n_done, qi in enumerate(eval_q):
        q = qids[qi]
        idx = cand[q]
        rel = ds.qrels[q]
        s = D[idx] @ Q[qi]
        # FAISS top-10 over the candidate set
        top, sc = FaissTopK(D[idx]).search(Q[qi], 10)
        ranked = rank_docs(idx[top], sc, cc.doc_of)
        rows_out["faiss"].append(dict(recall10=recall(set(ranked[:10]), rel), ndcg10=ndcg_at_k(ranked, rel), selected=10))
        for name, mask in (("rule", plain_threshold(s, th)), ("golden", (s > a.tau).astype(float))):
            sel = np.nonzero(mask > 0.5)[0]
            ranked = rank_docs(idx[sel], s[sel], cc.doc_of)
            rows_out[name].append(dict(recall=recall(set(ranked), rel), ndcg10=ndcg_at_k(ranked, rel),
                                       selected=int(sel.size)))
        if he and n_done < a.n_he:
            client, ev, X_all, keys = he
            cfg = RetrievalConfig(threshold=th, n_buckets=a.n_buckets)
            t0 = time.perf_counter()
            ct = client.encrypt(encode_query(Q[qi], ev.slots))
            res = run(ev, ct, D[idx], X_all[idx], cfg)
            vals = np.concatenate([client.decrypt(c) for c in res.cts])[: a.n_buckets * 544]
            dec = peel(vals, keys, a.n_buckets)
            wall = time.perf_counter() - t0
            # map decoded rows back to candidate positions, re-rank by plaintext cosine on the device
            row_pos = {X_all[i].tobytes(): j for j, i in enumerate(idx)}
            got = [row_pos[r] for r in dec.rows if r in row_pos]
            ranked = rank_docs(idx[got], s[got], cc.doc_of)
            exact = set(np.nonzero(plain_threshold(s, th) > 0.5)[0].tolist())
            rows_out["vault_he"].append(dict(
                recall=recall(set(ranked), rel), ndcg10=ndcg_at_k(ranked, rel), selected=len(got),
                complete=dec.complete, matches_rule=set(got) >= exact, soft_buckets=dec.unresolved_buckets - dec.hard_unresolved,
                seconds=wall, server=res.timings))
            print(f"[{qi}] HE recall {rows_out['vault_he'][-1]['recall']:.2f} sel {len(got)} "
                  f"(rule {len(exact)}) complete {dec.complete} {wall:.1f}s")

    summary = {}
    for k, v in rows_out.items():
        if v:
            summary[k] = {m: float(np.mean([r[m] for r in v])) for m in v[0] if isinstance(v[0][m], (int, float, bool))}
            summary[k]["n"] = len(v)
    out = dict(dataset=a.dataset, embedder=emb_name, B=a.B, n_tune=len(tune), n_eval=len(eval_q), negatives=a.negatives, alpha=a.alpha, golden_tau=a.tau,
               n_buckets=a.n_buckets, calibration=dict(gamma=cal.gamma, sigma0=cal.sigma0), summary=summary,
               per_query=rows_out)
    for k, v in summary.items():
        print(k, {m: round(x, 3) for m, x in v.items()})
    save(f"rq1_{a.dataset}_{a.negatives}_B{a.B}_nb{a.n_buckets}", out)


if __name__ == "__main__":
    main()
