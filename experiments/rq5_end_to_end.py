"""RQ5: is it usable end to end?

Per-stage latency and message sizes of the full pipeline at several corpus
sizes B, for VaultRetriever (bucketed), VaultRetriever without buckets
(full return of every masked row) and the GoldenRetriever re-implementation
(plaintext tokens, fixed tau, f7, full B x T return). Also storage overhead.
"""
from __future__ import annotations

import time

import numpy as np

from baselines import golden_retriever as gr
from experiments.common import base_args, embed_corpus, encrypt_corpus, save
from experiments.datasets import chunk_corpus, load_beir
from vault.crypto.ckks import CKKSClient, CKKSEvaluator, HEParams
from vault.crypto.rows import ROW_BYTES
from vault.decode import decode_full, peel
from vault.he.buckets import unpack_full_return
from vault.he.similarity import encode_query
from vault.he.threshold import calibrate_scores, plain_threshold
from vault.pipeline import RetrievalConfig, run


def main():
    ap = base_args(__doc__)
    ap.add_argument("--Bs", default="100,500,1000,2000")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--methods", default="vault,vault_full,golden")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    ds = load_beir(a.dataset)
    cc = chunk_corpus(ds)
    qids = list(ds.queries)
    D_all, Q, emb_name = embed_corpus(cc.texts, [ds.queries[q] for q in qids], a.embedder, a.dataset)
    params = HEParams.test() if a.insecure else HEParams()
    t0 = time.perf_counter()
    client = CKKSClient.create(params)
    keygen = time.perf_counter() - t0
    ev = CKKSEvaluator.from_client(client)
    bundle = client.public_bundle()
    g_params = HEParams.test() if a.insecure else gr.PARAMS  # GoldenRetriever needs a more precise context
    g_client = CKKSClient.create(g_params)
    g_ev = CKKSEvaluator.from_client(g_client)
    vocab = gr.Vocab(cc.texts)
    out = dict(embedder=emb_name, params=params.to_json(), keygen_seconds=keygen,
               eval_key_MB=sum(len(v) for v in bundle.values()) / 1e6, runs=[])

    for B in [int(x) for x in a.Bs.split(",")]:
        idx = rng.choice(len(cc.texts), B, replace=False)
        texts = [cc.texts[i] for i in idx]
        X, keys, _ = encrypt_corpus(texts, [cc.doc_of[i] for i in idx])
        D = D_all[idx]
        # pick alpha on 10 other queries so the selection fits the bucket budget (mean <= 8 chunks)
        held = [D @ Q[int(i)] for i in rng.integers(len(qids), size=10)]
        for al in np.arange(1.5, 6.01, 0.25):
            cal = calibrate_scores(held, al)
            if np.mean([plain_threshold(s_, cal).sum() for s_ in held]) <= 8:
                break
        tokens = np.stack([vocab.encode(t, a.tokens) for t in texts])
        for rep in range(a.reps):
            qi = int(rng.integers(len(qids)))
            q = Q[qi]
            s_plain = np.sort(D @ q)[::-1]
            tau = float((s_plain[2] + s_plain[3]) / 2)  # GoldenRetriever's tau set so that 3 rows match
            for method in a.methods.split(","):
                rec = dict(B=B, rep=rep, method=method, alpha=float(cal.alpha))
                cl_, ev_ = (g_client, g_ev) if method == "golden" else (client, ev)
                t0 = time.perf_counter()
                ct = cl_.encrypt(encode_query(q, ev_.slots))
                req = cl_.serialize_ct(ct)
                rec["encrypt_s"] = time.perf_counter() - t0
                rec["request_MB"] = len(req) / 1e6
                ct = ev_.deserialize_ct(req)
                if method == "golden":
                    cts, T = gr.run(ev_, ct, D, tokens, tau=tau)
                else:
                    res = run(ev, ct, D, X, RetrievalConfig(threshold=cal, bucketed=(method == "vault")))
                    cts, T = res.cts, res.timings
                rec["server"] = T
                blobs = [ev_.serialize_ct(c) for c in cts]
                rec["response_MB"] = sum(map(len, blobs)) / 1e6
                rec["response_cts"] = len(blobs)
                t0 = time.perf_counter()
                vals = [cl_.decrypt(cl_.deserialize_ct(b)) for b in blobs]
                rec["decrypt_s"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                if method == "vault":
                    nb = RetrievalConfig().n_buckets
                    d = peel(np.concatenate(vals)[: nb * ROW_BYTES], keys, nb)
                    rec.update(selected=len(d.chunks), complete=d.complete)
                elif method == "vault_full":
                    d = decode_full(unpack_full_return(vals, B, ROW_BYTES, ev.slots), keys)
                    rec.update(selected=len(d.chunks), complete=d.complete)
                else:
                    tok = gr.decode(vals, B, a.tokens, ev_.slots)
                    sel = (D @ q) > tau
                    exp = tokens * sel[:, None]
                    rec.update(selected=int(sel.sum()), token_accuracy=float((tok == exp).mean()))
                rec["decode_s"] = time.perf_counter() - t0
                rec["total_s"] = rec["encrypt_s"] + T["total"] + rec["decrypt_s"] + rec["decode_s"]
                out["runs"].append(rec)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items() if k != "server"},
                      {k: round(v, 2) for k, v in T.items()})
    plain_chunk = float(np.mean([len(t.encode()) for t in cc.texts]))
    out["storage"] = dict(row_bytes=ROW_BYTES, mean_plain_chunk_bytes=plain_chunk,
                          embedding_bytes=int(D_all.shape[1] * 4), expansion=(ROW_BYTES + D_all.shape[1] * 4) / plain_chunk)
    save("rq5_end_to_end", out)


if __name__ == "__main__":
    main()
