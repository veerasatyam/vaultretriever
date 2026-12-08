import numpy as np
import pytest
from cryptography.exceptions import InvalidTag

from vault.crypto import rows


def test_roundtrip_and_fixed_size():
    k = rows.new_doc_key()
    r = rows.encrypt_chunk(k, rows.Chunk(7, 3, "héllo wörld"))
    assert len(r) == rows.ROW_BYTES == 544
    c = rows.decrypt_row(k, r)
    assert (c.doc_id, c.chunk_index, c.text) == (7, 3, "héllo wörld")


def test_same_size_for_any_length():
    k = rows.new_doc_key()
    assert len(rows.encrypt_chunk(k, rows.Chunk(1, 0, ""))) == len(rows.encrypt_chunk(k, rows.Chunk(1, 0, "x" * 508)))


def test_too_long_rejected():
    with pytest.raises(ValueError):
        rows.encrypt_chunk(rows.new_doc_key(), rows.Chunk(1, 0, "x" * 509))


def test_tamper_and_wrong_doc_detected():
    k = rows.new_doc_key()
    r = bytearray(rows.encrypt_chunk(k, rows.Chunk(5, 0, "secret")))
    r[100] ^= 1
    with pytest.raises(InvalidTag):
        rows.decrypt_row(k, bytes(r))
    r2 = bytearray(rows.encrypt_chunk(k, rows.Chunk(5, 0, "secret")))
    r2[3] = 6  # move to another doc id: AAD mismatch
    with pytest.raises(InvalidTag):
        rows.decrypt_row(k, bytes(r2))


def test_split_text_fits_rows():
    text = " ".join(f"word{i}" for i in range(2000))
    parts = rows.split_text(text)
    assert len(parts) > 1
    assert all(len(p.encode()) <= rows.MAX_TEXT_BYTES for p in parts)


def test_matrix():
    k = rows.new_doc_key()
    X = rows.rows_to_matrix([rows.encrypt_chunk(k, rows.Chunk(1, i, "a")) for i in range(3)])
    assert X.shape == (3, 544) and X.dtype == np.uint8
