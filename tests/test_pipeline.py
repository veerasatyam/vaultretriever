"""Full encrypted query pipeline against its plaintext model."""
import numpy as np

from vault.crypto import rows
from vault.crypto.he_thread import run_he
from vault.decode import decode_full, peel
from vault.he.buckets import unpack_full_return
from vault.he.similarity import encode_query
from vault.he.threshold import ThresholdConfig, calibrate, plain_threshold
from vault.pipeline import RetrievalConfig, run


def _corpus(B=60, d=32, seed=0):
    rng = np.random.default_rng(seed)
    keys = {i: rows.new_doc_key() for i in range(B)}
    X = rows.rows_to_matrix([rows.encrypt_chunk(keys[i], rows.Chunk(i, 0, f"text of chunk {i}")) for i in range(B)])
    D = rng.normal(size=(B, d))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    q = D[3] + 0.9 * D[11] + 0.1 * rng.normal(size=d)
    return X, D, q / np.linalg.norm(q), keys


def test_adaptive_bucketed_end_to_end(he):
    client, ev = he
    X, D, q, keys = _corpus()
    cfg = RetrievalConfig(threshold=calibrate(D, alpha=3.0), n_buckets=12)

    def go():
        res = run(ev, client.encrypt(encode_query(q, ev.slots)), D, X, cfg)
        return res, np.concatenate([client.decrypt(c) for c in res.cts])

    res, vals = run_he(go)
    assert res.n_out == 12 and len(res.cts) == -(-12 * 544 // ev.slots)
    d = peel(vals[: 12 * 544], keys, 12)
    got = sorted(c.doc_id for c in d.chunks)
    rule = set(np.nonzero(plain_threshold(D @ q, cfg.threshold))[0].tolist())
    # everything the exact rule selects comes back; rows in the transition band may come back with mask < 1
    assert rule <= set(got) <= {3, 11}
    assert d.complete


def test_no_match_returns_same_size(he):
    client, ev = he
    X, D, _, keys = _corpus()
    cfg = RetrievalConfig(threshold=ThresholdConfig(mode="fixed", tau=0.99, gamma=0.5), n_buckets=12)
    q = -D[0]

    def go():
        res = run(ev, client.encrypt(encode_query(q, ev.slots)), D, X, cfg)
        return res, np.concatenate([client.decrypt(c) for c in res.cts])

    res, vals = run_he(go)
    assert len(res.cts) == -(-12 * 544 // ev.slots)
    d = peel(vals[: 12 * 544], keys, 12)
    assert d.chunks == [] and d.complete


def test_full_return_ablation(he):
    client, ev = he
    X, D, q, keys = _corpus()
    cfg = RetrievalConfig(threshold=calibrate(D, alpha=3.0), bucketed=False)

    def go():
        res = run(ev, client.encrypt(encode_query(q, ev.slots)), D, X, cfg)
        return [client.decrypt(c) for c in res.cts]

    vals = run_he(go)
    d = decode_full(unpack_full_return(vals, X.shape[0], 544, ev.slots), keys)
    assert sorted(c.doc_id for c in d.chunks) == [3, 11]
