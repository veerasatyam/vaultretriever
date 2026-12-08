"""Run every OpenFHE call on one long-lived thread.

OpenFHE keeps per-thread (OpenMP) state; calling it from short-lived threads,
as web servers and Streamlit do, crashes the process. All HE work in the app
and the server goes through :func:`run_he`, which executes on a single
persistent worker thread (or inline when already on it).
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

_executor: ThreadPoolExecutor | None = None
_lock = threading.Lock()
_he_thread_ident: int | None = None


def _mark():
    global _he_thread_ident
    _he_thread_ident = threading.get_ident()


def run_he(fn, *args, **kwargs):
    global _executor
    if threading.get_ident() == _he_thread_ident:
        return fn(*args, **kwargs)
    with _lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="openfhe")
            _executor.submit(_mark).result()
    return _executor.submit(fn, *args, **kwargs).result()
