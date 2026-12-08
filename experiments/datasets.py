"""Dataset loading and candidate-set construction.

* SciFact (BEIR test split = the 300 SciFact dev claims, relevant = cited documents),
  downloaded from the AllenAI release.
* Any BEIR dataset (nfcorpus, fiqa, ...) from the BEIR mirror, if reachable.
* Candidate sets of size B per query: the positives' chunks plus BM25 hard
  negatives (default) or random negatives (GoldenRetriever's setting).
"""
from __future__ import annotations

import io
import json
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vault.crypto.rows import split_text

DATA = Path(__file__).resolve().parents[1] / "data" / "datasets"
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


@dataclass
class Dataset:
    name: str
    docs: dict[str, str]  # doc_id -> title + text
    queries: dict[str, str]
    qrels: dict[str, set[str]]


def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def load_scifact(root: Path = DATA) -> Dataset:
    d = root / "scifact"
    if not (d / "corpus.jsonl").exists():
        d.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(_fetch(SCIFACT_URL)), mode="r:gz") as tf:
            for m in tf.getmembers():
                name = Path(m.name).name
                if name in ("corpus.jsonl", "claims_dev.jsonl"):
                    (d / name).write_bytes(tf.extractfile(m).read())
    docs = {}
    for line in (d / "corpus.jsonl").read_text().splitlines():
        r = json.loads(line)
        docs[str(r["doc_id"])] = r["title"] + ". " + " ".join(r["abstract"])
    queries, qrels = {}, {}
    for line in (d / "claims_dev.jsonl").read_text().splitlines():
        r = json.loads(line)
        rel = {str(x) for x in r.get("cited_doc_ids", [])} & docs.keys()
        if rel:
            queries[str(r["id"])] = r["claim"]
            qrels[str(r["id"])] = rel
    return Dataset("scifact", docs, queries, qrels)


def load_beir(name: str, split: str = "test", root: Path = DATA) -> Dataset:
    if name == "scifact":
        return load_scifact(root)
    d = root / name
    if not (d / "corpus.jsonl").exists():
        with zipfile.ZipFile(io.BytesIO(_fetch(BEIR_URL.format(name=name)))) as z:
            z.extractall(root)
    docs = {}
    for line in (d / "corpus.jsonl").read_text().splitlines():
        r = json.loads(line)
        docs[r["_id"]] = (r.get("title", "") + ". " + r["text"]).strip(". ")
    queries = {}
    for line in (d / "queries.jsonl").read_text().splitlines():
        r = json.loads(line)
        queries[r["_id"]] = r["text"]
    qrels: dict[str, set[str]] = {}
    for line in (d / "qrels" / f"{split}.tsv").read_text().splitlines()[1:]:
        q, doc, score = line.split("\t")
        if int(score) > 0:
            qrels.setdefault(q, set()).add(doc)
    queries = {q: t for q, t in queries.items() if q in qrels}
    return Dataset(name, docs, queries, qrels)


@dataclass
class ChunkedCorpus:
    texts: list[str]  # one per chunk
    doc_of: list[str]  # doc id per chunk
    chunks_of: dict[str, list[int]]


def chunk_corpus(ds: Dataset, max_chunks_per_doc: int = 4) -> ChunkedCorpus:
    texts, doc_of, chunks_of = [], [], {}
    for doc_id, text in ds.docs.items():
        parts = split_text(text)[:max_chunks_per_doc]
        chunks_of[doc_id] = list(range(len(texts), len(texts) + len(parts)))
        texts += parts
        doc_of += [doc_id] * len(parts)
    return ChunkedCorpus(texts, doc_of, chunks_of)


class BM25Index:
    def __init__(self, texts: list[str]):
        from rank_bm25 import BM25Okapi

        self.bm = BM25Okapi([t.lower().split() for t in texts])

    def top(self, query: str, n: int) -> np.ndarray:
        s = self.bm.get_scores(query.lower().split())
        return np.argsort(-s)[:n]


def candidate_set(cc: ChunkedCorpus, positives: set[str], B: int, query: str, rng: np.random.Generator,
                  negatives: str = "hard", bm25: BM25Index | None = None) -> np.ndarray:
    """Chunk indices: all chunks of the positive docs plus B - |pos| negatives, shuffled."""
    pos = [i for d in positives for i in cc.chunks_of.get(d, [])]
    need = B - len(pos)
    pos_set = set(pos)
    if negatives == "hard":
        assert bm25 is not None
        cand = [i for i in bm25.top(query, B * 3) if i not in pos_set and cc.doc_of[i] not in positives]
        neg = cand[:need]
        if len(neg) < need:
            rest = [i for i in rng.permutation(len(cc.texts)) if i not in pos_set and i not in set(neg)]
            neg += rest[: need - len(neg)]
    else:
        neg = []
        for i in rng.permutation(len(cc.texts)):
            if len(neg) == need:
                break
            if cc.doc_of[i] not in positives:
                neg.append(int(i))
    idx = np.array(pos + list(neg), dtype=np.int64)
    return idx[rng.permutation(idx.size)]
