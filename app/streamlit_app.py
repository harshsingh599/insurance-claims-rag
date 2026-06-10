"""Interactive Streamlit chatbot frontend for the claims RAG API.

Run the API first:
    uvicorn src.api:app --port 8000
Then launch the UI:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.environ.get("CLAIMS_API_URL", "http://localhost:8000")

st.set_page_config(page_title="Claims Query Assistant", page_icon="🛡️", layout="wide")

st.title("🛡️ Insurance Claims Query Assistant")
st.caption("RAG-powered semantic search over claims data — MiniLM + FAISS + FastAPI")

# ---------------------------------------------------------------------- #
# Sidebar controls
# ---------------------------------------------------------------------- #
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Documents to retrieve (top-k)", 1, 10, 4)
    use_llm = st.toggle("Use LLM for answer generation", value=False,
                        help="Requires ANTHROPIC_API_KEY on the API server; otherwise falls back to extractive answers.")
    st.divider()

    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        st.success(f"API: {health['status']} · {health['documents_indexed']} claims indexed")
    except requests.RequestException:
        st.error(f"API unreachable at {API_URL}. Start it with:\n`uvicorn src.api:app --port 8000`")

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------------- #
# Chat state
# ---------------------------------------------------------------------- #
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("results"):
            with st.expander(f"📄 {len(msg['results'])} retrieved claim(s)"):
                for r in msg["results"]:
                    st.markdown(
                        f"**{r['doc_id']}** · similarity `{r['score']:.3f}` · "
                        f"{r['metadata']['claim_type']} / {r['metadata']['claim_status']}"
                    )
                    st.write(r["text"])
                    st.divider()

# ---------------------------------------------------------------------- #
# Chat input
# ---------------------------------------------------------------------- #
if prompt := st.chat_input("Ask about the claims data, e.g. 'Which home claims are still open?'"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching claims..."):
            try:
                resp = requests.post(
                    f"{API_URL}/query",
                    json={"query": prompt, "top_k": top_k, "use_llm": use_llm},
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()

                answer = data["answer"]
                st.markdown(answer)
                st.caption(
                    f"⏱️ {data['latency_ms']:.0f} ms · "
                    f"{'LLM-generated' if data['llm_used'] else 'extractive'} answer"
                )

                if data["results"]:
                    with st.expander(f"📄 {len(data['results'])} retrieved claim(s)"):
                        for r in data["results"]:
                            st.markdown(
                                f"**{r['doc_id']}** · similarity `{r['score']:.3f}` · "
                                f"{r['metadata']['claim_type']} / {r['metadata']['claim_status']}"
                            )
                            st.write(r["text"])
                            st.divider()

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "results": data["results"]}
                )
            except requests.RequestException as exc:
                error_msg = f"❌ Could not reach the API: {exc}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
