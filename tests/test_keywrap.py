import pytest

from vault.crypto import keywrap, rows


def test_x25519_wrap_unwrap():
    sk, pk = keywrap.x25519_keypair()
    key = rows.new_doc_key()
    w = keywrap.wrap_x25519(key, pk, 42)
    assert keywrap.unwrap_x25519(w, sk, 42) == key


def test_x25519_bound_to_doc_and_recipient():
    sk, pk = keywrap.x25519_keypair()
    sk2, _ = keywrap.x25519_keypair()
    w = keywrap.wrap_x25519(rows.new_doc_key(), pk, 42)
    with pytest.raises(Exception):
        keywrap.unwrap_x25519(w, sk, 43)
    with pytest.raises(Exception):
        keywrap.unwrap_x25519(w, sk2, 42)


def test_rsa_oaep():
    sk, pk = keywrap.rsa_keypair(2048)
    key = rows.new_doc_key()
    assert keywrap.unwrap_rsa(keywrap.wrap_rsa(key, pk, 9), sk, 9) == key
