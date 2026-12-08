"""Server-side storage. Everything stored here is ciphertext or public metadata:

* rows.npy        B x 544 uint8 AES-GCM rows (doc_id | nonce | ct | tag)
* emb.npy         B x d float32 chunk embeddings (Mode A; see leakage analysis)
* docs.json       doc_id -> owner, encrypted title, chunk count
* wrapped.json    doc_id -> {user_id: wrapped document key}
* users/<uid>/    X25519 public key and the CKKS public bundle (context + eval keys)
"""
from __future__ import annotations

import base64
import json
import threading
from pathlib import Path

import numpy as np

from vault.crypto.rows import ROW_BYTES
from vault.protocol import pack_bundle, unpack_bundle


class Store:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "users").mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.version = 0
        self._load()

    # -- persistence ---------------------------------------------------------------------
    def _load(self):
        r = self.root
        self.rows = np.load(r / "rows.npy") if (r / "rows.npy").exists() else np.zeros((0, ROW_BYTES), np.uint8)
        self.emb = np.load(r / "emb.npy") if (r / "emb.npy").exists() else None
        self.docs = json.loads((r / "docs.json").read_text()) if (r / "docs.json").exists() else {}
        self.wrapped = json.loads((r / "wrapped.json").read_text()) if (r / "wrapped.json").exists() else {}

    def _save(self):
        r = self.root
        np.save(r / "rows.npy", self.rows)
        if self.emb is not None:
            np.save(r / "emb.npy", self.emb)
        (r / "docs.json").write_text(json.dumps(self.docs, indent=1))
        (r / "wrapped.json").write_text(json.dumps(self.wrapped, indent=1))
        self.version += 1

    # -- users ---------------------------------------------------------------------------
    def user_dir(self, uid: str) -> Path:
        if not uid.replace("-", "").replace("_", "").isalnum():
            raise ValueError("bad user id")
        return self.root / "users" / uid

    def add_user(self, uid: str, x25519_pub: bytes, bundle: dict[str, bytes]):
        d = self.user_dir(uid)
        d.mkdir(parents=True, exist_ok=True)
        (d / "x25519.pub").write_bytes(x25519_pub)
        (d / "bundle.bin").write_bytes(pack_bundle(bundle))

    def has_user(self, uid: str) -> bool:
        return (self.user_dir(uid) / "bundle.bin").exists()

    def user_pub(self, uid: str) -> bytes:
        return (self.user_dir(uid) / "x25519.pub").read_bytes()

    def user_bundle(self, uid: str) -> dict[str, bytes]:
        return unpack_bundle((self.user_dir(uid) / "bundle.bin").read_bytes())

    def users(self) -> list[str]:
        return sorted(p.name for p in (self.root / "users").iterdir() if (p / "bundle.bin").exists())

    # -- documents -------------------------------------------------------------------------
    def add_document(self, doc_id: int, owner: str, enc_title: bytes, rows: np.ndarray, emb: np.ndarray,
                     wrapped: dict[str, bytes]):
        with self._lock:
            key = str(doc_id)
            if key in self.docs:
                raise ValueError("doc_id already exists")
            if rows.ndim != 2 or rows.shape[1] != ROW_BYTES or rows.dtype != np.uint8:
                raise ValueError("rows must be B x 544 uint8")
            if emb.shape[0] != rows.shape[0]:
                raise ValueError("one embedding per row")
            if self.emb is not None and emb.shape[1] != self.emb.shape[1]:
                raise ValueError(f"embedding dim {emb.shape[1]} != corpus dim {self.emb.shape[1]}")
            ids = np.frombuffer(rows[:, :4].tobytes(), dtype=">u4")
            if not np.all(ids == doc_id):
                raise ValueError("row doc_id mismatch")
            self.rows = np.concatenate([self.rows, rows])
            self.emb = emb.astype(np.float32) if self.emb is None else np.concatenate([self.emb, emb.astype(np.float32)])
            self.docs[key] = {"owner": owner, "enc_title": base64.b64encode(enc_title).decode(), "chunks": int(rows.shape[0])}
            self.wrapped[key] = {u: base64.b64encode(w).decode() for u, w in wrapped.items()}
            self._save()

    def delete_document(self, doc_id: int):
        with self._lock:
            key = str(doc_id)
            ids = self.row_doc_ids()
            keep = ids != doc_id
            self.rows = self.rows[keep]
            self.emb = self.emb[keep] if self.emb is not None else None
            self.docs.pop(key, None)
            self.wrapped.pop(key, None)
            self._save()

    def share(self, doc_id: int, to_uid: str, wrapped: bytes):
        with self._lock:
            self.wrapped[str(doc_id)][to_uid] = base64.b64encode(wrapped).decode()
            self._save()

    def keys_for(self, uid: str) -> dict[str, dict]:
        return {
            d: {"wrapped": w[uid], "enc_title": self.docs[d]["enc_title"], "owner": self.docs[d]["owner"],
                "chunks": self.docs[d]["chunks"]}
            for d, w in self.wrapped.items() if uid in w
        }

    def row_doc_ids(self) -> np.ndarray:
        return np.frombuffer(self.rows[:, :4].tobytes(), dtype=">u4").astype(np.int64)

    def candidate_rows(self, uid: str) -> np.ndarray:
        """Indices of rows whose document this user holds a wrapped key for."""
        allowed = {int(d) for d, w in self.wrapped.items() if uid in w}
        ids = self.row_doc_ids()
        return np.nonzero(np.isin(ids, list(allowed)))[0]
