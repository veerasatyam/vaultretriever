from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from app.ui_common import require_device  # noqa: E402

st.title("Ask your documents")
d = require_device()

with st.sidebar:
    st.subheader("Retrieval")
    alpha = st.slider("Adaptive threshold alpha (tau = mu + alpha sigma)", 0.5, 5.0, 2.0, 0.25)
    nb = st.select_slider("Buckets returned", options=[12, 24, 30, 60], value=30)
    bucketed = st.checkbox("Bucketed return (C3)", value=True, help="Off = return every masked row (ablation)")

hist = st.session_state.setdefault("history", [])
for h in hist:
    with st.chat_message("user"):
        st.write(h.question)
    with st.chat_message("assistant"):
        st.write(h.answer)

q = st.chat_input("Ask a question")
if q:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        with st.spinner("Encrypting query, running encrypted retrieval on the server, decoding locally..."):
            ans = d.ask(q, overrides={"alpha": alpha, "n_buckets": nb, "bucketed": bucketed})
        st.write(ans.answer)
        hist.append(ans)
        with st.expander(f"Sources ({len(ans.sources)})"):
            for s in ans.sources:
                st.markdown(f"**[{s.n}] {s.title}**, chunk {s.chunk_index}, mask {s.scale}")
                st.caption(s.text)
        st_ = ans.stats
        with st.expander("What happened"):
            srv = st_["server"]
            st.markdown(
                f"- Query ciphertext sent: **{st_['request_bytes'] / 1e6:.2f} MB**\n"
                f"- Server compared against **{srv['B']}** encrypted chunks and returned "
                f"**{srv['n_out']} {'buckets' if srv['bucketed'] else 'rows'}**: **{st_['response_bytes'] / 1e6:.2f} MB** "
                f"(the same size for every question)\n"
                f"- Server time: {', '.join(f'{k} {v:.2f}s' for k, v in srv['timings'].items())}\n"
                f"- Device: encrypt {st_['encrypt_seconds']:.2f}s, decode {st_['decode_seconds']:.2f}s, "
                f"generate {st_['generate_seconds']:.2f}s ({st_['generator']})\n"
                f"- Decoded chunks: {st_['decoded_chunks']}, unresolved buckets: {st_['unresolved_buckets']}"
            )
