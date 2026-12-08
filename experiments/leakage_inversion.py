"""Leakage analysis: how much chunk text can a Mode A server recover from the
plaintext embeddings it stores?

Attacks (the server is assumed to know the public embedding model and to own
an auxiliary corpus from a similar domain, here the other half of the dataset):
  bow_ridge   ridge regression from embedding to a bag of words, keep the top-m words
  nn          copy the words of the nearest auxiliary chunk
  prior       always guess the m most frequent auxiliary words (floor)
  vec2text    optional (--vec2text): Vec2Text inversion of GTR-base embeddings
              (needs `pip install vec2text` and a GPU-class machine)
Metric: token precision / recall / F1 between recovered and true content words.
Mode B (CKKS-encrypted embeddings) removes this leak; Mode A's leak is what is measured.
"""
from __future__ import annotations

import re

import numpy as np

from experiments.common import base_args, embed_corpus, save
from experiments.datasets import chunk_corpus, load_beir
from vault.embed import STOP

TOK = re.compile(r"[a-z][a-z0-9]+")


def words(t: str) -> set[str]:
    return {w for w in TOK.findall(t.lower()) if w not in STOP and len(w) > 2}


def prf(pred: set, true: set):
    if not pred or not true:
        return 0.0, 0.0, 0.0
    tp = len(pred & true)
    p, r = tp / len(pred), tp / len(true)
    return p, r, (2 * p * r / (p + r) if tp else 0.0)


def main():
    ap = base_args(__doc__)
    ap.add_argument("--n-victim", type=int, default=1000)
    ap.add_argument("--vocab", type=int, default=5000)
    ap.add_argument("--m", type=int, default=10, help="words guessed per chunk")
    ap.add_argument("--vec2text", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    ds = load_beir(a.dataset)
    cc = chunk_corpus(ds)
    D, _, emb_name = embed_corpus(cc.texts, [], a.embedder, a.dataset + "_leak")
    docs = list(dict.fromkeys(cc.doc_of))
    rng.shuffle(docs)
    aux_docs = set(docs[: len(docs) // 2])
    aux = [i for i, d in enumerate(cc.doc_of) if d in aux_docs]
    vic = [i for i, d in enumerate(cc.doc_of) if d not in aux_docs]
    vic = list(rng.choice(vic, min(a.n_victim, len(vic)), replace=False))

    from collections import Counter

    cnt = Counter(w for i in aux for w in words(cc.texts[i]))
    vocab = [w for w, _ in cnt.most_common(a.vocab)]
    widx = {w: j for j, w in enumerate(vocab)}
    Y = np.zeros((len(aux), len(vocab)), dtype=np.float32)
    for r, i in enumerate(aux):
        for w in words(cc.texts[i]):
            if w in widx:
                Y[r, widx[w]] = 1.0
    Xa = D[aux].astype(np.float64)
    lam = 1.0
    W = np.linalg.solve(Xa.T @ Xa + lam * np.eye(Xa.shape[1]), Xa.T @ Y)  # ridge, d x V
    prior = set(vocab[: a.m])

    res = {"bow_ridge": [], "nn": [], "prior": []}
    for i in vic:
        true = words(cc.texts[i])
        pred = set(np.array(vocab)[np.argsort(-(D[i] @ W))[: a.m]])
        res["bow_ridge"].append(prf(pred, true))
        j = aux[int(np.argmax(D[aux] @ D[i]))]
        nn = sorted(words(cc.texts[j]), key=lambda w: -cnt.get(w, 0))
        res["nn"].append(prf(set(nn[: a.m]), true))
        res["prior"].append(prf(prior, true))
    summary = {k: dict(precision=float(np.mean([x[0] for x in v])), recall=float(np.mean([x[1] for x in v])),
                       f1=float(np.mean([x[2] for x in v]))) for k, v in res.items()}
    examples = []
    for i in vic[:5]:
        pred = list(np.array(vocab)[np.argsort(-(D[i] @ W))[: a.m]])
        examples.append(dict(true_text=cc.texts[i][:200], recovered_words=pred))

    if a.vec2text:  # optional heavy attack
        try:
            import vec2text  # noqa: F401
            import torch  # noqa: F401
            from sentence_transformers import SentenceTransformer

            corrector = vec2text.load_pretrained_corrector("gtr-base")
            gtr = SentenceTransformer("sentence-transformers/gtr-t5-base")
            texts = [cc.texts[i] for i in vic[:100]]
            E = torch.tensor(gtr.encode(texts, normalize_embeddings=True))
            rec = vec2text.invert_embeddings(embeddings=E, corrector=corrector, num_steps=20)
            v = [prf(words(r), words(t)) for r, t in zip(rec, texts)]
            summary["vec2text_gtr"] = dict(precision=float(np.mean([x[0] for x in v])),
                                           recall=float(np.mean([x[1] for x in v])), f1=float(np.mean([x[2] for x in v])))
        except Exception as e:  # noqa: BLE001
            summary["vec2text_gtr"] = {"error": f"{type(e).__name__}: {e}"}
    for k, v in summary.items():
        print(k, v)
    save(f"leakage_{a.dataset}_{emb_name.replace('/', '_').replace(':', '_')}", dict(embedder=emb_name, m=a.m, n_victim=len(vic), summary=summary, examples=examples))


if __name__ == "__main__":
    main()
