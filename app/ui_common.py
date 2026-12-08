"""Shared Streamlit helpers: session state and the device object."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.client import ServerClient  # noqa: E402
from app.device import Device  # noqa: E402
from app.generator import get_generator  # noqa: E402

DEFAULT_HOME = Path(os.environ.get("VR_DEVICE_HOME", Path.home() / ".vaultretriever"))


def settings() -> dict:
    s = st.session_state.setdefault("settings", {
        "server": os.environ.get("VR_SERVER", "http://127.0.0.1:8000"),
        "generator": os.environ.get("VR_GENERATOR", "extractive"),
    })
    return s


def device() -> Device | None:
    return st.session_state.get("device")


def require_device() -> Device:
    d = device()
    if d is None or not d.vault.unlocked:
        st.warning("Unlock your key vault on the Home page first.")
        st.stop()
    return d


def make_device(user_id: str) -> Device:
    s = settings()
    return Device(DEFAULT_HOME / user_id, ServerClient(s["server"]), generator=get_generator(s["generator"]))
