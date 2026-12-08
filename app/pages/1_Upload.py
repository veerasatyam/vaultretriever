from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from app.ui_common import require_device  # noqa: E402

st.title("Upload documents")
d = require_device()
st.caption("Files are split into 508-byte chunks, embedded, and encrypted with AES-256-GCM on this device "
           "before upload. The server receives 544-byte ciphertext rows.")


def read_file(f) -> str:
    name = f.name.lower()
    data = f.getvalue()
    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError:
            st.error("Install pypdf to upload PDFs: pip install pypdf")
            return ""
        import io

        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="replace")


files = st.file_uploader("Text, Markdown or PDF files", type=["txt", "md", "pdf"], accept_multiple_files=True)
share = st.text_input("Also share with users (comma separated, optional)")
if files and st.button("Encrypt and upload", type="primary"):
    others = [u.strip() for u in share.split(",") if u.strip()]
    for f in files:
        text = read_file(f)
        if not text.strip():
            continue
        with st.spinner(f"Encrypting {f.name}..."):
            info = d.add_document(Path(f.name).stem, text, share_with=others)
        st.success(f"{f.name}: {info['chunks']} encrypted chunks uploaded (doc {info['doc_id']}).")

st.subheader("Your documents")
docs = d.documents()
if docs:
    st.table([{"doc_id": k, "title": v} for k, v in docs.items()])
else:
    st.info("No documents yet.")
