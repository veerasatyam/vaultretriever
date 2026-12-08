"""AES-256-GCM chunk encryption into fixed 544-byte rows (contribution C1).

Row layout (every value is a byte 0..255, so the server stores the corpus as a
B x 544 uint8 matrix it can compute on but not read)::

    doc_id (4 B, big endian) | nonce (12 B) | ciphertext (512 B) | tag (16 B)

The 512-byte plaintext is ``length (2 B) | chunk_index (2 B) | utf-8 text | zero padding``,
so every chunk has the same size and length leaks nothing. The doc_id is bound
as associated data, so a row moved to another document fails authentication.
The random nonce doubles as the public seed for the row's bucket positions.
"""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

PLAINTEXT_BYTES = 512
HEADER_BYTES = 4
MAX_TEXT_BYTES = PLAINTEXT_BYTES - HEADER_BYTES  # 508
DOC_ID_BYTES = 4
NONCE_BYTES = 12
TAG_BYTES = 16
ROW_BYTES = DOC_ID_BYTES + NONCE_BYTES + PLAINTEXT_BYTES + TAG_BYTES  # 544
AAD_PREFIX = b"VaultRetriever/row/v1"


@dataclass(frozen=True)
class Chunk:
    doc_id: int
    chunk_index: int
    text: str


def new_doc_key() -> bytes:
    return AESGCM.generate_key(bit_length=256)


def _aad(doc_id: int) -> bytes:
    return AAD_PREFIX + struct.pack(">I", doc_id)


def encrypt_chunk(key: bytes, chunk: Chunk, nonce: bytes | None = None) -> bytes:
    data = chunk.text.encode("utf-8")
    if len(data) > MAX_TEXT_BYTES:
        raise ValueError(f"chunk text is {len(data)} bytes; max is {MAX_TEXT_BYTES}")
    pt = struct.pack(">HH", len(data), chunk.chunk_index) + data
    pt = pt + b"\x00" * (PLAINTEXT_BYTES - len(pt))
    nonce = nonce or os.urandom(NONCE_BYTES)
    ct_and_tag = AESGCM(key).encrypt(nonce, pt, _aad(chunk.doc_id))
    row = struct.pack(">I", chunk.doc_id) + nonce + ct_and_tag
    assert len(row) == ROW_BYTES
    return row


def row_doc_id(row: bytes) -> int:
    return struct.unpack(">I", row[:DOC_ID_BYTES])[0]


def row_nonce(row: bytes) -> bytes:
    return bytes(row[DOC_ID_BYTES : DOC_ID_BYTES + NONCE_BYTES])


def decrypt_row(key: bytes, row: bytes) -> Chunk:
    """Raises InvalidTag if the row is not a genuine, untouched chunk under this key."""
    doc_id = row_doc_id(row)
    nonce = row_nonce(row)
    pt = AESGCM(key).decrypt(nonce, bytes(row[DOC_ID_BYTES + NONCE_BYTES :]), _aad(doc_id))
    length, idx = struct.unpack(">HH", pt[:HEADER_BYTES])
    return Chunk(doc_id, idx, pt[HEADER_BYTES : HEADER_BYTES + length].decode("utf-8"))


def try_decrypt_row(keys: dict[int, bytes], row: bytes) -> Chunk | None:
    key = keys.get(row_doc_id(row))
    if key is None:
        return None
    try:
        return decrypt_row(key, row)
    except (InvalidTag, ValueError, UnicodeDecodeError):
        return None


def rows_to_matrix(rows: list[bytes]) -> np.ndarray:
    if not rows:
        return np.zeros((0, ROW_BYTES), dtype=np.uint8)
    return np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(len(rows), ROW_BYTES).copy()


def split_text(text: str, max_bytes: int = MAX_TEXT_BYTES, overlap_words: int = 8) -> list[str]:
    """Greedy word-boundary chunking so each chunk fits one row."""
    words = text.split()
    chunks: list[str] = []
    cur: list[str] = []
    for w in words:
        while len(w.encode("utf-8")) > max_bytes:  # pathological long token
            w = w[: max_bytes // 4]
        cand = " ".join(cur + [w])
        if len(cand.encode("utf-8")) <= max_bytes:
            cur.append(w)
            continue
        chunks.append(" ".join(cur))
        cur = cur[-overlap_words:] + [w] if overlap_words else [w]
        while len(" ".join(cur).encode("utf-8")) > max_bytes:
            cur = cur[1:]
    if cur:
        chunks.append(" ".join(cur))
    return [c for c in chunks if c]
