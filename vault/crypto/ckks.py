"""OpenFHE CKKS context, key generation and (de)serialisation.

The device (client) calls :func:`CKKSClient.create` and keeps the secret key.
It exports a *public bundle* (crypto context, relinearisation key and rotation
keys) that the server loads with :func:`CKKSEvaluator.from_bundle`. Nothing in
the bundle can decrypt.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import openfhe as fhe

BIN = fhe.BINARY


@dataclass(frozen=True)
class HEParams:
    """CKKS parameters.

    The defaults give 128-bit security (HE standard) at ring dimension 2^15
    with 17 multiplicative levels, enough for the whole VaultRetriever query
    pipeline without bootstrapping. ``secure=False`` lets tests use a small,
    insecure ring for speed.
    """

    ring_dim: int = 1 << 15
    depth: int = 17
    scale_bits: int = 33
    first_mod_bits: int = 60
    secure: bool = True

    @property
    def slots(self) -> int:
        return self.ring_dim // 2

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> "HEParams":
        return cls(**json.loads(s))

    @classmethod
    def test(cls, ring_dim: int = 1 << 13) -> "HEParams":
        """Small insecure parameters for unit tests only."""
        return cls(ring_dim=ring_dim, secure=False)


def rotation_indices(slots: int) -> list[int]:
    """All power-of-two rotations; every rotation the engine needs is a product of these."""
    out, k = [], 1
    while k < slots:
        out.append(k)
        k <<= 1
    return out


def _make_context(p: HEParams):
    cp = fhe.CCParamsCKKSRNS()
    cp.SetMultiplicativeDepth(p.depth)
    cp.SetScalingModSize(p.scale_bits)
    cp.SetFirstModSize(p.first_mod_bits)
    cp.SetScalingTechnique(fhe.FLEXIBLEAUTO)
    cp.SetBatchSize(p.slots)
    cp.SetRingDim(p.ring_dim)
    cp.SetSecurityLevel(fhe.HEStd_128_classic if p.secure else fhe.HEStd_NotSet)
    cc = fhe.GenCryptoContext(cp)
    for feat in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE, fhe.ADVANCEDSHE):
        cc.Enable(feat)
    if cc.GetRingDimension() != p.ring_dim:
        raise ValueError(
            f"OpenFHE chose ring dimension {cc.GetRingDimension()} for these parameters, "
            f"expected {p.ring_dim}; lower depth or scale_bits"
        )
    return cc


def _load_eval_keys(bundle: dict[str, bytes]) -> None:
    """Insert eval keys into OpenFHE's key cache; already-present keys (same process) are fine."""
    for fn, k in ((fhe.DeserializeEvalMultKeyString, "mult_key"), (fhe.DeserializeEvalAutomorphismKeyString, "rot_keys")):
        try:
            fn(bundle[k], BIN)
        except RuntimeError as e:
            if "there is a key" not in str(e) and "already" not in str(e):
                raise


class _Base:
    def __init__(self, cc, params: HEParams):
        self.cc = cc
        self.params = params
        self.slots = params.slots

    # -- helpers shared by client and server -------------------------------------------
    def encode(self, values, level: int = 0):
        v = np.zeros(self.slots, dtype=np.float64)
        arr = np.asarray(values, dtype=np.float64).ravel()
        v[: arr.size] = arr
        return self.cc.MakeCKKSPackedPlaintext(v, 1, level)

    def serialize_ct(self, ct) -> bytes:
        return fhe.Serialize(ct, BIN)

    def deserialize_ct(self, data: bytes):
        return fhe.DeserializeCiphertextString(data, BIN)


class CKKSClient(_Base):
    """Device side: owns the secret key."""

    def __init__(self, cc, params, public_key, secret_key):
        super().__init__(cc, params)
        self.pk = public_key
        self.sk = secret_key

    @classmethod
    def create(cls, params: HEParams | None = None) -> "CKKSClient":
        params = params or HEParams()
        cc = _make_context(params)
        kp = cc.KeyGen()
        cc.EvalMultKeyGen(kp.secretKey)
        cc.EvalRotateKeyGen(kp.secretKey, rotation_indices(params.slots))
        return cls(cc, params, kp.publicKey, kp.secretKey)

    # -- key export / import (the vault stores the secret part encrypted) -------------
    def export_secret(self) -> dict[str, bytes]:
        return {
            "params": self.params.to_json().encode(),
            "context": fhe.Serialize(self.cc, BIN),
            "public_key": fhe.Serialize(self.pk, BIN),
            "secret_key": fhe.Serialize(self.sk, BIN),
        }

    @classmethod
    def import_secret(cls, blob: dict[str, bytes], public_bundle: dict[str, bytes] | None = None):
        params = HEParams.from_json(blob["params"].decode())
        cc = fhe.DeserializeCryptoContextString(blob["context"], BIN)
        pk = fhe.DeserializePublicKeyString(blob["public_key"], BIN)
        sk = fhe.DeserializePrivateKeyString(blob["secret_key"], BIN)
        if public_bundle is not None:  # eval keys are only needed if this process also evaluates
            _load_eval_keys(public_bundle)
        return cls(cc, params, pk, sk)

    def public_bundle(self) -> dict[str, bytes]:
        """Everything the server needs to compute on this user's ciphertexts, and nothing more."""
        tag = self.sk.GetKeyTag()
        return {
            "params": self.params.to_json().encode(),
            "context": fhe.Serialize(self.cc, BIN),
            "public_key": fhe.Serialize(self.pk, BIN),
            "mult_key": fhe.SerializeEvalMultKeyString(BIN, tag),
            "rot_keys": fhe.SerializeEvalAutomorphismKeyString(BIN, tag),
        }

    # -- encryption ---------------------------------------------------------------------
    def encrypt(self, values):
        return self.cc.Encrypt(self.pk, self.encode(values))

    def decrypt(self, ct, length: int | None = None) -> np.ndarray:
        pt = self.cc.Decrypt(self.sk, ct)
        pt.SetLength(length or self.slots)
        return np.asarray(pt.GetRealPackedValue(), dtype=np.float64)


class CKKSEvaluator(_Base):
    """Server side: context, public key and evaluation keys, no secret key."""

    def __init__(self, cc, params, public_key=None):
        super().__init__(cc, params)
        self.pk = public_key
        self._template = None

    @classmethod
    def from_bundle(cls, bundle: dict[str, bytes]) -> "CKKSEvaluator":
        params = HEParams.from_json(bundle["params"].decode())
        cc = fhe.DeserializeCryptoContextString(bundle["context"], BIN)
        _load_eval_keys(bundle)
        pk = fhe.DeserializePublicKeyString(bundle["public_key"], BIN) if "public_key" in bundle else None
        return cls(cc, params, pk)

    @classmethod
    def from_client(cls, client: CKKSClient) -> "CKKSEvaluator":
        """Same-process evaluator (tests and benchmarks); it never touches client.sk."""
        return cls(client.cc, client.params, client.pk)

    def deserialize_ct(self, data: bytes):
        """Deserialize, then re-home the ciphertext on this context.

        A freshly deserialized OpenFHE ciphertext carries its own copy of the
        RNS parameters, which makes every later add or multiply 3-6x slower.
        Adding it to a local encryption of zero gives a result that shares the
        context's parameters (and adds negligible noise).
        """
        ct = fhe.DeserializeCiphertextString(data, BIN)
        if self.pk is None:
            return ct
        if self._template is None:
            self._template = self.cc.Encrypt(self.pk, self.encode(np.zeros(1)))
        return self.cc.EvalAdd(self._template, ct)

    # -- rotations built from power-of-two keys -----------------------------------------
    def rotate(self, ct, k: int):
        k %= self.slots
        if k == 0:
            return ct
        bit = 1
        while k:
            if k & 1:
                ct = self.cc.EvalRotate(ct, bit)
            k >>= 1
            bit <<= 1
        return ct

    def sum_all(self, ct):
        """Every slot ends up holding the sum of all slots."""
        k = 1
        while k < self.slots:
            ct = self.cc.EvalAdd(ct, self.cc.EvalRotate(ct, k))
            k <<= 1
        return ct

    def replicate(self, ct, period: int):
        """ct holds data in slots [0, period) and zeros elsewhere; copy it into every block."""
        k = period
        while k < self.slots:
            ct = self.cc.EvalAdd(ct, self.cc.EvalRotate(ct, k))
            k <<= 1
        return ct

    def mult_plain(self, ct, values):
        return self.cc.EvalMult(ct, self.encode(values, level=ct.GetLevel()))

    def compress(self, ct, towers: int = 1):
        """Drop unused RNS towers before sending a result back (smaller response)."""
        try:
            return self.cc.Compress(ct, towers)
        except Exception:  # older OpenFHE builds
            return ct
