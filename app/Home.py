"""VaultRetriever device app: login and key vault unlock.

Run:  streamlit run app/Home.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app.ui_common import DEFAULT_HOME, device, make_device, settings  # noqa: E402
from app.generator import get_generator  # noqa: E402
from app.keyvault import WrongPassphrase  # noqa: E402
from vault.crypto.ckks import HEParams  # noqa: E402

st.set_page_config(page_title="VaultRetriever", page_icon=":lock:", layout="wide")
st.title("VaultRetriever")
st.caption("Private document chat. Your documents, questions and answers are encrypted on this device; "
           "the server only ever stores and computes on ciphertext.")

s = settings()
with st.sidebar:
    st.subheader("Settings")
    s["server"] = st.text_input("Server URL", s["server"])
    s["generator"] = st.text_input("Answer generator", s["generator"],
                                   help="extractive (no model), ollama:llama3.2:3b, or hf:Qwen/Qwen2.5-0.5B-Instruct")
    if device() is not None:
        try:
            device().generator = get_generator(s["generator"])
        except Exception as e:  # noqa: BLE001
            st.error(f"Generator unavailable: {e}")

d = device()
if d is not None and d.vault.unlocked:
    st.success(f"Vault unlocked for **{d.user_id}**. {len(d.documents())} documents available.")
    c1, c2 = st.columns(2)
    if c1.button("Fetch keys shared with me"):
        n = d.refresh_keys()
        st.info(f"{n} new document keys unwrapped.")
    if c2.button("Lock vault"):
        d.vault.lock()
        st.session_state.pop("device")
        st.rerun()
    st.markdown("Use the pages on the left: **Upload**, **Ask**, **Share** and **Server View**.")
    st.stop()

existing = sorted(p.name for p in DEFAULT_HOME.glob("*") if (p / "vault.bin").exists()) if DEFAULT_HOME.exists() else []
tab_login, tab_new = st.tabs(["Unlock", "Create account"])

with tab_login:
    if not existing:
        st.info("No accounts on this device yet. Create one in the next tab.")
    else:
        uid = st.selectbox("Account", existing)
        pw = st.text_input("Passphrase", type="password", key="pw_login")
        if st.button("Unlock", type="primary"):
            dev = make_device(uid)
            try:
                with st.spinner("Deriving key and loading CKKS secret key..."):
                    dev.unlock(pw)
                    dev.refresh_keys()
                st.session_state["device"] = dev
                st.rerun()
            except WrongPassphrase:
                st.error("Wrong passphrase.")

with tab_new:
    uid = st.text_input("User name (letters, digits, - and _)")
    pw1 = st.text_input("Passphrase", type="password", key="pw1")
    pw2 = st.text_input("Repeat passphrase", type="password", key="pw2")
    emb = st.selectbox("Embedding model", ["auto", "st:BAAI/bge-small-en-v1.5", "hash"],
                       help="auto = bge-small if it can be downloaded, else the offline hash embedder. "
                            "Everyone who shares documents must use the same model.")
    fast = st.checkbox("Fast insecure demo parameters (ring 2^13, NOT secure)", value=False)
    if st.button("Create account", type="primary"):
        if not uid or pw1 != pw2 or len(pw1) < 8:
            st.error("Pick a user name and a passphrase of at least 8 characters, typed twice.")
        else:
            dev = make_device(uid)
            params = HEParams.test() if fast else HEParams()
            with st.spinner("Generating CKKS keys and uploading the public evaluation keys..."):
                info = dev.create_account(uid, pw1, params, embedder_spec=emb)
            st.session_state["device"] = dev
            st.success(f"Account created. Key generation {info['keygen_seconds']:.1f} s, "
                       f"public evaluation keys {info['bundle_bytes'] / 1e6:.0f} MB uploaded.")
            st.rerun()
