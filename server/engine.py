"""Runs similarity -> threshold -> polarize -> buckets for one user's query.

The engine holds evaluation keys only. It never imports the device key vault
or the decoder (tests/test_import_graph.py enforces this).
"""
from __future__ import annotations

import threading
import time

import numpy as np

from vault import pipeline
from vault.crypto.ckks import CKKSEvaluator
from vault.crypto.he_thread import run_he
from vault.he.threshold import calibrate
from vault.pipeline import RetrievalConfig

from .store import Store


class Engine:
    def __init__(self, store: Store, default_cfg: RetrievalConfig | None = None, cache_plaintexts: bool = False):
        self.store = store
        self.default_cfg = default_cfg or RetrievalConfig()
        self._evaluators: dict[str, CKKSEvaluator] = {}
        self._calib: tuple[int, object] | None = None
        self._cache: dict = {}
        self._cache_version = -1
        self.cache_plaintexts = cache_plaintexts
        self._lock = threading.Lock()  # OpenFHE contexts are not re-entrant

    def evaluator(self, uid: str) -> CKKSEvaluator:
        ev = self._evaluators.get(uid)
        if ev is None:
            ev = self._evaluators[uid] = CKKSEvaluator.from_bundle(self.store.user_bundle(uid))
        return ev

    def calibration(self):
        """Public gamma / sigma0 for the corpus (Mode A: the server holds the embeddings)."""
        if self._calib is None or self._calib[0] != self.store.version:
            th = self.default_cfg.threshold
            cfg = calibrate(self.store.emb, alpha=th.alpha, steepness=th.steepness, cheb_degree=th.cheb_degree,
                            squash=th.squash)
            self._calib = (self.store.version, cfg)
        return self._calib[1]

    def config_for(self, overrides: dict | None) -> RetrievalConfig:
        base = self.default_cfg.to_dict()
        cal = self.calibration()
        base["threshold"].update(gamma=cal.gamma, sigma0=cal.sigma0)
        for k, v in (overrides or {}).items():
            if k in ("alpha", "tau", "mode", "steepness", "cheb_degree"):
                base["threshold"][k] = v
            elif k in ("n_buckets", "r_hash", "bucketed", "polarizer"):
                base[k] = v
        return RetrievalConfig.from_dict(base)

    def query(self, uid: str, ct_bytes: bytes, overrides: dict | None = None):
        return run_he(self._query, uid, ct_bytes, overrides)

    def _query(self, uid: str, ct_bytes: bytes, overrides: dict | None = None):
        with self._lock:
            ev = self.evaluator(uid)
            idx = self.store.candidate_rows(uid)
            if idx.size == 0:
                raise ValueError("no documents accessible to this user")
            n = self.store.rows.shape[0]
            if n > ev.slots:
                raise ValueError(f"{n} rows exceed one ciphertext ({ev.slots} slots); shard the corpus")
            X = self.store.rows
            D = self.store.emb
            allowed = np.zeros(n, dtype=bool)
            allowed[idx] = True
            cfg = self.config_for(overrides)
            if self._cache_version != self.store.version:
                self._cache.clear()
                self._cache_version = self.store.version
            ct_q = ev.deserialize_ct(ct_bytes)
            t0 = time.perf_counter()
            res = pipeline.run(ev, ct_q, D, X, cfg, cache=self._cache if self.cache_plaintexts else None,
                               cache_key=(uid,), allowed=allowed)
            out = [ev.serialize_ct(c) for c in res.cts]
            meta = {
                "B": int(res.B), "accessible_rows": int(idx.size), "n_out": int(res.n_out), "bucketed": cfg.bucketed, "n_buckets": cfg.n_buckets,
                "r_hash": cfg.r_hash, "seed": cfg.seed.hex(), "timings": res.timings, "levels": res.levels,
                "server_seconds": time.perf_counter() - t0, "config": cfg.to_dict(),
            }
            return meta, out
