import numpy as np

from vault.crypto import rows
from vault.decode import peel
from vault.he import buckets as bk


def _rows(n, keys, doc=1):
    return rows.rows_to_matrix([rows.encrypt_chunk(keys[doc], rows.Chunk(doc, i, f"chunk {i}")) for i in range(n)])


def test_bucket_positions_distinct_and_deterministic():
    p = bk.positions(b"n" * 12, 24, 3)
    assert len(set(p)) == 3 and p == bk.positions(b"n" * 12, 24, 3)


def test_peel_recovers_selected_rows():
    keys = {1: rows.new_doc_key()}
    X = _rows(200, keys)
    m = np.zeros(200)
    sel = [3, 50, 77, 120, 199]
    m[sel] = 1
    A = bk.bucket_matrix(X, 24)
    d = peel(bk.plain_buckets(X, m, A).ravel(), keys, 24)
    assert sorted(c.chunk_index for c in d.chunks) == sel and d.complete


def test_empty_selection_is_clean():
    keys = {1: rows.new_doc_key()}
    X = _rows(50, keys)
    A = bk.bucket_matrix(X, 12)
    d = peel(bk.plain_buckets(X, np.zeros(50), A).ravel(), keys, 12)
    assert d.chunks == [] and d.complete and d.empty_buckets == 12


def test_scaled_row_recovered():
    keys = {1: rows.new_doc_key()}
    X = _rows(30, keys)
    m = np.zeros(30)
    m[4], m[9] = 1.0, 0.37  # row 9 sits in the indicator's transition band
    A = bk.bucket_matrix(X, 12)
    d = peel(bk.plain_buckets(X, m, A).ravel(), keys, 12)
    got = {c.chunk_index: s for c, s in zip(d.chunks, d.scales)}
    assert set(got) == {4, 9} and abs(got[9] - 0.37) < 1e-6


def test_rows_without_key_are_not_decoded():
    keys = {1: rows.new_doc_key(), 2: rows.new_doc_key()}
    X = np.concatenate([_rows(5, keys, 1), _rows(5, keys, 2)])
    m = np.zeros(10)
    m[[0, 7]] = 1
    A = bk.bucket_matrix(X, 12)
    d = peel(bk.plain_buckets(X, m, A).ravel(), {1: keys[1]}, 12)
    assert [c.doc_id for c in d.chunks] == [1]
