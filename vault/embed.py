"""Pluggable text embedders (run on the device only).

* ``st:<model>``  sentence-transformers model, default ``st:BAAI/bge-small-en-v1.5``
  (384 dims). Needs the model download from Hugging Face on first use.
* ``hash``        feature-hashed word uni/bi-grams with a fixed random projection to
  384 dims. No download, no fitting, deterministic: the offline fallback.
* ``lsa``         TF-IDF + truncated SVD fitted on a corpus (experiments only, needs fit()).

``auto`` uses sentence-transformers if the model loads, otherwise ``hash``.
All embedders return float32 unit-norm rows.
"""
from __future__ import annotations

import hashlib
import logging
import re

import numpy as np

log = logging.getLogger(__name__)
TOKEN = re.compile(r"[a-z0-9]+")
STOP = set(
    "a an the of and or to in on for with by is are was were be been it its this that these those as at from "
    "we our can not no than into which who whom what when where how".split()
)


def _normalize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


class Embedder:
    name = "base"
    dim = 384

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class HashEmbedder(Embedder):
    name = "hash"

    def __init__(self, dim: int = 384, buckets: int = 1 << 18, seed: int = 7):
        self.dim = dim
        self.buckets = buckets
        self.seed = seed

    def _features(self, text: str) -> dict[int, float]:
        toks = [t for t in TOKEN.findall(text.lower()) if t not in STOP]
        feats: dict[int, float] = {}
        grams = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
        for g in grams:
            h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little")
            feats[h % self.buckets] = feats.get(h % self.buckets, 0.0) + 1.0
        return {k: 1.0 + np.log(v) for k, v in feats.items()}

    def _proj(self, idx: int) -> np.ndarray:
        rng = np.random.default_rng((self.seed << 32) ^ idx)
        return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=self.dim)

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        cache: dict[int, np.ndarray] = {}
        for i, t in enumerate(texts):
            for k, w in self._features(t).items():
                v = cache.get(k)
                if v is None:
                    v = cache[k] = self._proj(k)
                out[i] += w * v
        return _normalize(out)


class LSAEmbedder(Embedder):
    name = "lsa"

    def __init__(self, dim: int = 384):
        self.dim = dim
        self._vec = None
        self._svd = None

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2), min_df=2)
        Xt = self._vec.fit_transform(texts)
        self.dim = min(self.dim, Xt.shape[1] - 1, Xt.shape[0] - 1)
        self._svd = TruncatedSVD(self.dim, random_state=0).fit(Xt)
        return self

    def embed(self, texts):
        if self._vec is None:
            raise RuntimeError("LSAEmbedder.fit() first")
        return _normalize(self._svd.transform(self._vec.transform(texts)))


class STEmbedder(Embedder):
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", query_prefix: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model
        self.name = "st:" + model
        self.m = SentenceTransformer(model, device="cpu")
        self.dim = self.m.get_sentence_embedding_dimension()
        if query_prefix is None and "bge" in model and "en" in model:
            query_prefix = "Represent this sentence for searching relevant passages: "
        self.query_prefix = query_prefix or ""

    def embed(self, texts):
        return _normalize(self.m.encode(list(texts), batch_size=32, normalize_embeddings=True))

    def embed_query(self, text):
        return self.embed([self.query_prefix + text])[0]


def get_embedder(spec: str = "auto") -> Embedder:
    if spec == "hash":
        return HashEmbedder()
    if spec == "lsa":
        return LSAEmbedder()
    if spec.startswith("st:"):
        return STEmbedder(spec[3:])
    if spec == "auto":
        try:
            return STEmbedder()
        except Exception as e:  # offline, or sentence-transformers missing
            log.warning("sentence-transformers model unavailable (%s); using hash embedder", type(e).__name__)
            return HashEmbedder()
    raise ValueError(f"unknown embedder {spec!r}")
