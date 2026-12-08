from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from app.ui_common import require_device  # noqa: E402

st.title("Share a document")
d = require_device()
st.caption("Sharing wraps the document's AES key for the other user's X25519 public key. "
           "The server stores the wrapped key and cannot unwrap it.")

docs = d.documents()
users = [u for u in d.server.users() if u != d.user_id]
if not docs:
    st.info("Upload a document first.")
elif not users:
    st.info("No other users are registered on this server.")
else:
    doc = st.selectbox("Document", list(docs), format_func=lambda k: f"{docs[k]} ({k})")
    to = st.selectbox("Share with", users)
    if st.button("Share", type="primary"):
        d.share(doc, to)
        st.success(f"Shared {docs[doc]} with {to}. They will see it after 'Fetch keys shared with me'.")
