import numpy as np

from vault.crypto.he_thread import run_he
from vault.he.packing import matvec, next_pow2
from vault.he.similarity import encode_query, encrypted_scores


def test_matvec_matches_numpy(he):
    client, ev = he
    rng = np.random.default_rng(1)
    p = 64
    M = rng.normal(size=(300, 50))
    x = rng.normal(size=50)
    xr = np.zeros(p)
    xr[:50] = x

    def go():
        ct = client.encrypt(np.tile(xr, ev.slots // p))
        (out,) = matvec(ev, ct, M, p)
        return client.decrypt(out)[:300]

    np.testing.assert_allclose(run_he(go), M @ x, atol=1e-3)


def test_multi_block_output(he):
    client, ev = he
    rng = np.random.default_rng(2)
    M = rng.normal(size=(ev.slots + 100, 16))
    x = rng.normal(size=16)

    def go():
        ct = client.encrypt(np.tile(x, ev.slots // 16))
        outs = matvec(ev, ct, M, 16)
        return np.concatenate([client.decrypt(o) for o in outs])[: M.shape[0]]

    np.testing.assert_allclose(run_he(go), M @ x, atol=1e-3)


def test_scores(he):
    client, ev = he
    rng = np.random.default_rng(3)
    D = rng.normal(size=(40, 48))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    q = D[5]

    def go():
        return client.decrypt(encrypted_scores(ev, client.encrypt(encode_query(q, ev.slots)), D, 0.5))

    v = run_he(go)
    np.testing.assert_allclose(v[:40], 0.5 * D @ q, atol=1e-3)
    assert np.abs(v[40:]).max() < 1e-3
    assert next_pow2(48) == 64
