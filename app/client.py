"""HTTP client for the server routes. Works with a real URL or an in-process
FastAPI TestClient (used by the tests and the single-process demo)."""
from __future__ import annotations

import base64

import numpy as np

from vault.protocol import array_to_bytes, pack, pack_bundle, unpack


class ServerClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000", http=None, timeout: float = 600):
        if http is None:
            import httpx

            http = httpx.Client(base_url=base_url, timeout=timeout)
        self.http = http

    def _ok(self, r):
        if r.status_code >= 400:
            raise RuntimeError(f"server error {r.status_code}: {r.text[:300]}")
        return r

    def register(self, uid: str, x25519_pub: bytes, bundle: dict[str, bytes]):
        body = pack({"x25519_pub": x25519_pub.hex()}, [pack_bundle(bundle)])
        return self._ok(self.http.post(f"/users/{uid}", content=body)).json()

    def users(self) -> list[str]:
        return self._ok(self.http.get("/users")).json()["users"]

    def pubkey(self, uid: str) -> bytes:
        return bytes.fromhex(self._ok(self.http.get(f"/users/{uid}/pubkey")).json()["x25519_pub"])

    def upload(self, doc_id: int, owner: str, enc_title: bytes, rows: np.ndarray, emb: np.ndarray,
               wrapped: dict[str, bytes]):
        meta = {"doc_id": doc_id, "owner": owner, "enc_title": base64.b64encode(enc_title).decode(),
                "wrapped": {u: base64.b64encode(w).decode() for u, w in wrapped.items()}}
        body = pack(meta, [array_to_bytes(rows), array_to_bytes(emb.astype(np.float32))])
        return self._ok(self.http.post("/docs", content=body)).json()

    def delete(self, doc_id: int):
        return self._ok(self.http.delete(f"/docs/{doc_id}")).json()

    def keys(self, uid: str) -> dict:
        return self._ok(self.http.get(f"/keys/{uid}")).json()

    def share(self, doc_id: int, to_uid: str, wrapped: bytes):
        return self._ok(self.http.post("/share", json={"doc_id": doc_id, "to": to_uid,
                                                       "wrapped": base64.b64encode(wrapped).decode()})).json()

    def query(self, uid: str, ct: bytes, overrides: dict | None = None) -> tuple[dict, list[bytes]]:
        r = self._ok(self.http.post(f"/query/{uid}", content=pack({"overrides": overrides or {}}, [ct])))
        return unpack(r.content)

    def server_view(self) -> dict:
        return self._ok(self.http.get("/server_view")).json()
