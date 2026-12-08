"""The user's device: everything that touches plaintext or a secret key.

Used by the Streamlit pages, the CLI demo and the end-to-end tests.
"""
from __future__ import annotations

import os
import secrets
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from vault.crypto import keywrap, rows
from vault.crypto.ckks import CKKSClient, HEParams
from vault.crypto.he_thread import run_he
from vault.decode import decode_full, peel
from vault.embed import Embedder, get_embedder
from vault.he.buckets import unpack_full_return
from vault.he.similarity import encode_query

from .client import ServerClient
from .generator import Generator, Source, get_generator
from .keyvault import KeyVault


def _title_aad(doc_id: int) -> bytes:
    return b"VaultRetriever/title/" + struct.pack(">I", doc_id)


def encrypt_title(key: bytes, doc_id: int, title: str) -> bytes:
    n = os.urandom(12)
    return n + AESGCM(key).encrypt(n, title.encode(), _title_aad(doc_id))


def decrypt_title(key: bytes, doc_id: int, blob: bytes) -> str:
    return AESGCM(key).decrypt(blob[:12], blob[12:], _title_aad(doc_id)).decode()


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Source]
    stats: dict = field(default_factory=dict)


class Device:
    def __init__(self, home: str | Path, server: ServerClient, embedder: Embedder | None = None,
                 generator: Generator | None = None):
        self.home = Path(home)
        self.server = server
        self.vault = KeyVault(self.home)
        self._embedder = embedder
        self.generator = generator or get_generator("extractive")
        self.ckks: CKKSClient | None = None

    # -- account -----------------------------------------------------------------------------
    def create_account(self, user_id: str, passphrase: str, he_params: HEParams | None = None,
                       embedder_spec: str | None = None) -> dict:
        t0 = time.perf_counter()
        self.ckks = run_he(CKKSClient.create, he_params or HEParams())
        t_keygen = time.perf_counter() - t0
        spec = embedder_spec or (self._embedder.name if self._embedder else "auto")
        self.vault.create(user_id, passphrase, run_he(self.ckks.export_secret), spec)
        bundle = run_he(self.ckks.public_bundle)
        self.server.register(user_id, self.vault.x25519_pub, bundle)
        return {"keygen_seconds": t_keygen, "bundle_bytes": sum(len(v) for v in bundle.values())}

    def unlock(self, passphrase: str) -> None:
        self.vault.unlock(passphrase)
        self.ckks = run_he(CKKSClient.import_secret, self.vault.ckks_secret())

    @property
    def user_id(self) -> str:
        return self.vault.user_id

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = get_embedder(self.vault.data.get("embedder", "auto"))
        return self._embedder

    # -- documents ---------------------------------------------------------------------------
    def add_document(self, title: str, text: str, share_with: list[str] | None = None) -> dict:
        doc_id = secrets.randbelow(2**31 - 1) + 1
        key = rows.new_doc_key()
        parts = rows.split_text(text)
        if not parts:
            raise ValueError("document is empty")
        if len(parts) > 65535:
            raise ValueError("document too long")
        R = [rows.encrypt_chunk(key, rows.Chunk(doc_id, i, p)) for i, p in enumerate(parts)]
        X = rows.rows_to_matrix(R)
        E = self.embedder.embed(parts)
        wrapped = {self.user_id: keywrap.wrap_x25519(key, self.vault.x25519_pub, doc_id)}
        for u in share_with or []:
            wrapped[u] = keywrap.wrap_x25519(key, self.server.pubkey(u), doc_id)
        self.server.upload(doc_id, self.user_id, encrypt_title(key, doc_id, title), X, E, wrapped)
        self.vault.put_doc_key(doc_id, key, title)
        self.vault.save()
        return {"doc_id": doc_id, "chunks": len(parts)}

    def share(self, doc_id: int, to_user: str) -> None:
        key = self.vault.doc_keys()[doc_id]
        self.server.share(doc_id, to_user, keywrap.wrap_x25519(key, self.server.pubkey(to_user), doc_id))

    def refresh_keys(self) -> int:
        """Fetch wrapped keys from the server and unwrap any new ones (e.g. shared with me)."""
        have = self.vault.doc_keys()
        new = 0
        for d, info in self.server.keys(self.user_id).items():
            doc_id = int(d)
            if doc_id in have:
                continue
            import base64

            key = keywrap.unwrap_x25519(base64.b64decode(info["wrapped"]), self.vault.x25519_sk, doc_id)
            title = decrypt_title(key, doc_id, base64.b64decode(info["enc_title"]))
            self.vault.put_doc_key(doc_id, key, title)
            new += 1
        if new:
            self.vault.save()
        return new

    def documents(self) -> dict[int, str]:
        return self.vault.titles()

    # -- query ---------------------------------------------------------------------------------
    def retrieve(self, question: str, overrides: dict | None = None) -> tuple[list[Source], dict]:
        assert self.ckks is not None, "unlock first"
        st: dict = {}
        if not self.vault.doc_keys():
            return [], {"note": "no documents yet", "complete": True}
        t0 = time.perf_counter()
        q = self.embedder.embed_query(question)
        ct_bytes = run_he(lambda: self.ckks.serialize_ct(self.ckks.encrypt(encode_query(q, self.ckks.slots))))
        st["encrypt_seconds"] = time.perf_counter() - t0
        st["request_bytes"] = len(ct_bytes)

        t0 = time.perf_counter()
        meta, blobs = self.server.query(self.user_id, ct_bytes, overrides)
        st["round_trip_seconds"] = time.perf_counter() - t0
        st["response_bytes"] = sum(len(b) for b in blobs)
        st["server"] = {k: meta[k] for k in ("B", "n_out", "bucketed", "n_buckets", "timings", "levels")}

        t0 = time.perf_counter()
        parts = run_he(lambda: [self.ckks.decrypt(self.ckks.deserialize_ct(b)) for b in blobs])
        keys = self.vault.doc_keys()
        if meta["bucketed"]:
            nb = meta["n_buckets"]
            vals = np.concatenate(parts)
            res = peel(vals[: nb * rows.ROW_BYTES], keys, nb, meta["r_hash"], bytes.fromhex(meta["seed"]))
        else:
            res = decode_full(unpack_full_return(parts, meta["B"], rows.ROW_BYTES, self.ckks.slots), keys)
        st["decode_seconds"] = time.perf_counter() - t0
        st["decoded_chunks"] = len(res.chunks)
        st["unresolved_buckets"] = res.unresolved_buckets
        st["hard_unresolved_buckets"] = res.hard_unresolved
        st["complete"] = res.complete

        titles = self.vault.titles()
        order = sorted(range(len(res.chunks)), key=lambda i: -res.scales[i])
        sources = [
            Source(n + 1, titles.get(res.chunks[i].doc_id, f"doc {res.chunks[i].doc_id}"), res.chunks[i].text,
                   res.chunks[i].doc_id, res.chunks[i].chunk_index, round(res.scales[i], 4))
            for n, i in enumerate(order)
        ]
        return sources, st

    def ask(self, question: str, overrides: dict | None = None, min_mask: float = 0.5) -> Answer:
        """Retrieve, then answer from the chunks that passed the threshold (mask >= min_mask).
        Chunks recovered from the transition band with a smaller mask are reported in stats only."""
        recovered, st = self.retrieve(question, overrides)
        sources = [s for s in recovered if s.scale >= min_mask]
        st["near_threshold"] = [(s.title, s.chunk_index, s.scale) for s in recovered if s.scale < min_mask]
        for n, s in enumerate(sources, 1):
            s.n = n
        t0 = time.perf_counter()
        ans = self.generator.answer(question, sources)
        st["generate_seconds"] = time.perf_counter() - t0
        st.setdefault("response_bytes", 0)
        st["generator"] = self.generator.name
        return Answer(question, ans, sources, st)
