"""VaultRetriever cloud server (FastAPI).

Routes
  POST   /users/{uid}          register: X25519 public key + CKKS public bundle
  GET    /users/{uid}/pubkey   X25519 public key (for sharing)
  GET    /users                list users
  POST   /docs                 upload one encrypted document (rows, embeddings, wrapped keys)
  DELETE /docs/{doc_id}
  GET    /keys/{uid}           wrapped document keys for a user
  POST   /share                add a wrapped key for another user
  POST   /query/{uid}          one CKKS ciphertext in, fixed-size encrypted buckets out
  GET    /server_view          what the server holds and has seen (audit panel)

Authentication is out of scope for the research prototype (honest-but-curious
server, single trusted network); see README.
"""
from __future__ import annotations

import base64
import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response

from vault.protocol import bytes_to_array, pack, unpack, unpack_bundle

from .audit_log import AuditLog, fingerprint
from .engine import Engine
from .store import Store

OCTET = "application/octet-stream"


def create_app(data_dir: str | Path | None = None, engine_kwargs: dict | None = None) -> FastAPI:
    data_dir = Path(data_dir or os.environ.get("VR_SERVER_DATA", "data/server"))
    store = Store(data_dir)
    engine = Engine(store, **(engine_kwargs or {}))
    audit = AuditLog(data_dir / "audit.jsonl")
    app = FastAPI(title="VaultRetriever server")
    app.state.store, app.state.engine, app.state.audit = store, engine, audit

    @app.post("/users/{uid}")
    async def register(uid: str, request: Request):
        body = await request.body()
        meta, blobs = unpack(body)
        try:
            store.add_user(uid, bytes.fromhex(meta["x25519_pub"]), unpack_bundle(blobs[0]))
        except ValueError as e:
            raise HTTPException(400, str(e))
        engine._evaluators.pop(uid, None)
        audit.record("register", user=uid, received=fingerprint(body))
        return {"ok": True}

    @app.get("/users")
    def users():
        return {"users": store.users()}

    @app.get("/users/{uid}/pubkey")
    def pubkey(uid: str):
        try:
            return {"x25519_pub": store.user_pub(uid).hex()}
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "unknown user")

    @app.post("/docs")
    async def upload(request: Request):
        body = await request.body()
        meta, blobs = unpack(body)
        rows, emb = bytes_to_array(blobs[0]), bytes_to_array(blobs[1])
        try:
            store.add_document(
                int(meta["doc_id"]), meta["owner"], base64.b64decode(meta["enc_title"]), rows, emb,
                {u: base64.b64decode(w) for u, w in meta["wrapped"].items()},
            )
        except ValueError as e:
            raise HTTPException(400, str(e))
        audit.record("upload", user=meta["owner"], doc_id=meta["doc_id"], rows=int(rows.shape[0]),
                     received=fingerprint(body), first_row_hex=rows[0, :48].tobytes().hex())
        return {"ok": True, "rows": int(rows.shape[0])}

    @app.delete("/docs/{doc_id}")
    def delete(doc_id: int):
        store.delete_document(doc_id)
        audit.record("delete", doc_id=doc_id)
        return {"ok": True}

    @app.get("/keys/{uid}")
    def keys(uid: str):
        return store.keys_for(uid)

    @app.post("/share")
    async def share(request: Request):
        m = await request.json()
        if str(m["doc_id"]) not in store.docs:
            raise HTTPException(404, "unknown document")
        store.share(int(m["doc_id"]), m["to"], base64.b64decode(m["wrapped"]))
        audit.record("share", doc_id=m["doc_id"], to=m["to"])
        return {"ok": True}

    @app.post("/query/{uid}")
    async def query(uid: str, request: Request):
        body = await request.body()
        meta_in, blobs = unpack(body)
        if not store.has_user(uid):
            raise HTTPException(404, "unknown user")
        try:
            meta, cts = engine.query(uid, blobs[0], meta_in.get("overrides"))
        except ValueError as e:
            raise HTTPException(400, str(e))
        out = pack(meta, cts)
        audit.record("query", user=uid, received=fingerprint(blobs[0]), sent=fingerprint(out),
                     candidate_rows=meta["B"], returned_ciphertexts=len(cts), seconds=round(meta["server_seconds"], 2))
        return Response(out, media_type=OCTET)

    @app.get("/server_view")
    def server_view(n: int = 30):
        rows = store.rows
        return {
            "rows": int(rows.shape[0]),
            "row_bytes": int(rows.shape[1]),
            "embedding_dim": None if store.emb is None else int(store.emb.shape[1]),
            "documents": {d: {"owner": v["owner"], "chunks": v["chunks"], "enc_title_b64": v["enc_title"][:40] + "...",
                              "users_with_key": sorted(store.wrapped.get(d, {}))} for d, v in store.docs.items()},
            "sample_rows_hex": [rows[i, :64].tobytes().hex() for i in range(min(5, rows.shape[0]))],
            "sample_embedding": None if store.emb is None else np.round(store.emb[0, :8], 4).tolist(),
            "users": store.users(),
            "audit": audit.tail(n),
        }

    return app

# run with:  uvicorn server.main:create_app --factory --port 8000
