from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from app.ui_common import require_device  # noqa: E402

st.title("What the server sees")
d = require_device()
v = d.server.server_view()

c1, c2, c3 = st.columns(3)
c1.metric("Encrypted rows stored", v["rows"])
c2.metric("Bytes per row", v["row_bytes"])
c3.metric("Registered users", len(v["users"]))

st.subheader("Stored rows (first 64 bytes of each, hex)")
st.caption("doc_id (4 B) | nonce (12 B) | AES-GCM ciphertext ... | tag. No readable text.")
st.code("\n".join(v["sample_rows_hex"]) or "(empty)")

st.subheader("Documents (titles are encrypted)")
st.json(v["documents"], expanded=False)

st.subheader("Embedding sample (Mode A leak, see the inversion experiment)")
st.write(v["sample_embedding"])

st.subheader("Server audit log: every request received and response sent")
st.caption("Each query arrives as one CKKS ciphertext and leaves as a fixed number of ciphertexts, "
           "whether the question matched ten chunks or none.")
st.dataframe([
    {"time": a["time"], "event": a["event"], "user": a.get("user", ""),
     "received_bytes": a.get("received", {}).get("bytes"), "sent_bytes": a.get("sent", {}).get("bytes"),
     "candidate_rows": a.get("candidate_rows"), "seconds": a.get("seconds")}
    for a in reversed(v["audit"])
])
