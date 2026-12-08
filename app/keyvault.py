"""Local key vault on the device, encrypted at rest under a passphrase.

Holds the user's X25519 private key, every unwrapped document key and the CKKS
secret key. Key derivation: scrypt (n=2^15, r=8, p=1) -> AES-256-GCM.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from vault.crypto.keywrap import x25519_keypair

MAGIC = b"VRVAULT1"


class WrongPassphrase(Exception):
    pass


def _kdf(passphrase: str, salt: bytes) -> bytes:
    return Scrypt(salt=salt, length=32, n=2**15, r=8, p=1).derive(passphrase.encode())


def _seal(key: bytes, data: bytes, aad: bytes) -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, data, aad)


def _open(key: bytes, blob: bytes, aad: bytes) -> bytes:
    try:
        return AESGCM(key).decrypt(blob[:12], blob[12:], aad)
    except InvalidTag as e:
        raise WrongPassphrase("wrong passphrase or corrupted vault") from e


class KeyVault:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._key: bytes | None = None
        self.data: dict = {}

    @property
    def exists(self) -> bool:
        return (self.path / "vault.bin").exists()

    @property
    def unlocked(self) -> bool:
        return self._key is not None

    def create(self, user_id: str, passphrase: str, ckks_secret: dict[str, bytes], embedder: str) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        salt = os.urandom(16)
        (self.path / "salt").write_bytes(salt)
        self._key = _kdf(passphrase, salt)
        sk, pk = x25519_keypair()
        self.data = {"user_id": user_id, "x25519_sk": sk.hex(), "x25519_pub": pk.hex(), "doc_keys": {},
                     "titles": {}, "embedder": embedder}
        self._write_ckks(ckks_secret)
        self.save()

    def unlock(self, passphrase: str) -> None:
        salt = (self.path / "salt").read_bytes()
        key = _kdf(passphrase, salt)
        blob = (self.path / "vault.bin").read_bytes()
        if not blob.startswith(MAGIC):
            raise WrongPassphrase("not a vault file")
        self.data = json.loads(_open(key, blob[len(MAGIC):], MAGIC))
        self._key = key

    def lock(self) -> None:
        self._key = None
        self.data = {}

    def save(self) -> None:
        assert self._key is not None
        (self.path / "vault.bin").write_bytes(MAGIC + _seal(self._key, json.dumps(self.data).encode(), MAGIC))

    # -- CKKS secret, stored separately because it is large ----------------------------
    def _write_ckks(self, secret: dict[str, bytes]) -> None:
        enc = {k: base64.b64encode(v).decode() for k, v in secret.items()}
        (self.path / "ckks.bin").write_bytes(_seal(self._key, json.dumps(enc).encode(), b"ckks"))

    def ckks_secret(self) -> dict[str, bytes]:
        raw = json.loads(_open(self._key, (self.path / "ckks.bin").read_bytes(), b"ckks"))
        return {k: base64.b64decode(v) for k, v in raw.items()}

    # -- convenience ------------------------------------------------------------------------
    @property
    def user_id(self) -> str:
        return self.data["user_id"]

    @property
    def x25519_sk(self) -> bytes:
        return bytes.fromhex(self.data["x25519_sk"])

    @property
    def x25519_pub(self) -> bytes:
        return bytes.fromhex(self.data["x25519_pub"])

    def doc_keys(self) -> dict[int, bytes]:
        return {int(k): bytes.fromhex(v) for k, v in self.data["doc_keys"].items()}

    def put_doc_key(self, doc_id: int, key: bytes, title: str) -> None:
        self.data["doc_keys"][str(doc_id)] = key.hex()
        self.data["titles"][str(doc_id)] = title

    def titles(self) -> dict[int, str]:
        return {int(k): v for k, v in self.data["titles"].items()}
