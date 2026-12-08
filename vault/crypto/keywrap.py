"""Wrapping per-document AES keys for one or more users.

Default: X25519 ECIES (ephemeral X25519 + HKDF-SHA256 + AES-256-GCM).
Alternative: RSA-OAEP-SHA256, for comparison in the paper.
Sharing a document = wrapping its key for another user's public key.
"""
from __future__ import annotations

import os
import struct

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

INFO = b"VaultRetriever/keywrap/x25519/v1"


def x25519_keypair() -> tuple[bytes, bytes]:
    sk = X25519PrivateKey.generate()
    return (
        sk.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()),
        sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw),
    )


def _kek(shared: bytes, eph_pub: bytes, recipient_pub: bytes, doc_id: int) -> bytes:
    return HKDF(hashes.SHA256(), 32, salt=eph_pub + recipient_pub, info=INFO + struct.pack(">I", doc_id)).derive(shared)


def wrap_x25519(doc_key: bytes, recipient_pub: bytes, doc_id: int) -> bytes:
    """Returns eph_pub (32) | nonce (12) | AES-GCM(kek, doc_key) (48)."""
    eph = X25519PrivateKey.generate()
    eph_pub = eph.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    shared = eph.exchange(X25519PublicKey.from_public_bytes(recipient_pub))
    nonce = os.urandom(12)
    ct = AESGCM(_kek(shared, eph_pub, recipient_pub, doc_id)).encrypt(nonce, doc_key, struct.pack(">I", doc_id))
    return eph_pub + nonce + ct


def unwrap_x25519(wrapped: bytes, recipient_sk: bytes, doc_id: int) -> bytes:
    eph_pub, nonce, ct = wrapped[:32], wrapped[32:44], wrapped[44:]
    sk = X25519PrivateKey.from_private_bytes(recipient_sk)
    recipient_pub = sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    shared = sk.exchange(X25519PublicKey.from_public_bytes(eph_pub))
    return AESGCM(_kek(shared, eph_pub, recipient_pub, doc_id)).decrypt(nonce, ct, struct.pack(">I", doc_id))


# -- RSA-OAEP alternative -------------------------------------------------------------
def rsa_keypair(bits: int = 3072) -> tuple[bytes, bytes]:
    sk = rsa.generate_private_key(public_exponent=65537, key_size=bits)
    return (
        sk.private_bytes(serialization.Encoding.DER, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()),
        sk.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo),
    )


def _oaep(doc_id: int):
    return padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=struct.pack(">I", doc_id))


def wrap_rsa(doc_key: bytes, recipient_pub_der: bytes, doc_id: int) -> bytes:
    pub = serialization.load_der_public_key(recipient_pub_der)
    return pub.encrypt(doc_key, _oaep(doc_id))


def unwrap_rsa(wrapped: bytes, recipient_sk_der: bytes, doc_id: int) -> bytes:
    sk = serialization.load_der_private_key(recipient_sk_der, password=None)
    return sk.decrypt(wrapped, _oaep(doc_id))
