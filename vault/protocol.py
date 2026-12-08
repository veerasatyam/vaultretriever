"""Wire formats shared by the device app and the server.

Large binary objects (ciphertexts, evaluation keys, row matrices) travel as a
simple length-prefixed frame:  u32 len(meta_json) | meta_json | (u64 len | blob)*
Everything here is ciphertext or public metadata.
"""
from __future__ import annotations

import io
import json
import struct

import numpy as np


def pack(meta: dict, blobs: list[bytes] | None = None) -> bytes:
    m = json.dumps(meta).encode()
    out = [struct.pack(">I", len(m)), m]
    for b in blobs or []:
        out += [struct.pack(">Q", len(b)), b]
    return b"".join(out)


def unpack(data: bytes) -> tuple[dict, list[bytes]]:
    (n,) = struct.unpack(">I", data[:4])
    meta = json.loads(data[4 : 4 + n])
    pos = 4 + n
    blobs = []
    while pos < len(data):
        (k,) = struct.unpack(">Q", data[pos : pos + 8])
        blobs.append(data[pos + 8 : pos + 8 + k])
        pos += 8 + k
    return meta, blobs


def array_to_bytes(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return buf.getvalue()


def bytes_to_array(b: bytes) -> np.ndarray:
    return np.load(io.BytesIO(b), allow_pickle=False)


BUNDLE_KEYS = ("params", "context", "public_key", "mult_key", "rot_keys")


def pack_bundle(bundle: dict[str, bytes]) -> bytes:
    return pack({"keys": list(BUNDLE_KEYS)}, [bundle[k] for k in BUNDLE_KEYS])


def unpack_bundle(data: bytes) -> dict[str, bytes]:
    meta, blobs = unpack(data)
    return dict(zip(meta["keys"], blobs))
