import os
from pathlib import Path

import streamlit as st

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    DEFAULT_PDF_PATH,
    HYBRID_WEIGHTS,
    get_google_api_key,
)
from src.ingestion import download_reference_pdf, run_ingestion_pipeline
from src.retriever import create_hybrid_retriever, query_rag_pipeline

st.set_page_config(
    page_title="Invest Telangana 2026 RAG Assistant",
    page_icon="🏛️",
    layout="wide",
)

# Custom subtle header styling
st.markdown(
    """
    <h1 style="margin-bottom:0;">🏛️ Invest Telangana Global Summit 2026</h1>
    <p style="color:gray; margin-top:4px;">Hybrid RAG Assistant (Fixed-Size Chunking • FAISS + BM25 Ensemble Retrieval)</p>
    """,
    unsafe_allow_html=True,
)


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "chunk_count" not in st.session_state:
        st.session_state.chunk_count = 0
    if "active_doc" not in st.session_state:
        st.session_state.active_doc = None


init_session_state()

# Sidebar: Configuration & Ingestion Controls
with st.sidebar:
    st.header("⚙️ Configuration")

    env_key_present = bool(os.getenv("GOOGLE_API_KEY", "").strip())
    api_key_input = st.text_input(
        "Google Gemini API Key",
        type="password",
        value="" if not env_key_present else "",
        placeholder="Loaded from .env" if env_key_present else "Enter AIza...",
        help="Set GOOGLE_API_KEY in .env or enter it here securely.",
    )

    def resolve_api_key() -> str:
        if api_key_input.strip():
            return api_key_input.strip()
        return get_google_api_key()

    st.divider()
    st.subheader("1. Data Ingestion (Fixed Chunking)")
    chunk_size = st.slider("Chunk Size (characters)", 400, 2000, CHUNK_SIZE, step=100)
    chunk_overlap = st.slider("Chunk Overlap (characters)", 50, 400, CHUNK_OVERLAP, step=25)

    uploaded_file = st.file_uploader(
        "Upload Summit PDF (optional)",
        type=["pdf"],
        help="Leave empty to fetch directly from GitHub repository.",
    )

    st.subheader("2. Hybrid Retrieval Weights")
    dense_weight = st.slider("Dense (FAISS Semantic)", 0.0, 1.0, HYBRID_WEIGHTS[0], step=0.1)
    sparse_weight = round(1.0 - dense_weight, 2)
    st.caption(f"Sparse (BM25 Keyword) Weight: **{sparse_weight}**")

    if st.button("🚀 Build / Rebuild Index", use_container_width=True, type="primary"):
        try:
            api_key = resolve_api_key()
            with st.spinner("Running ingestion pipeline..."):
                if uploaded_file is not None:
                    safe_filename = Path(uploaded_file.name).name
                    target_path = DATA_DIR / safe_filename
                    with open(target_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                else:
                    if not DEFAULT_PDF_PATH.exists():
                        st.info("Downloading reference PDF from GitHub...")
                        download_reference_pdf()
                    target_path = DEFAULT_PDF_PATH

                vector_store, chunks = run_ingestion_pipeline(
                    pdf_path=target_path,
                    api_key=api_key,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )

                st.session_state.retriever = create_hybrid_retriever(
                    vector_store=vector_store,
                    chunks=chunks,
                    dense_weight=dense_weight,
                    sparse_weight=sparse_weight,
                )
                st.session_state.chunk_count = len(chunks)
                st.session_state.active_doc = target_path.name

            st.success(f"Indexed **{st.session_state.chunk_count}** chunks from `{target_path.name}`!")
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")

    if st.session_state.active_doc:
        st.divider()
        st.metric("Indexed Chunks", st.session_state.chunk_count)
        st.caption(f"Active Document: `{st.session_state.active_doc}`")

# Main Chat Interface
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📄 View Retrieved Source Chunks"):
                for i, doc in enumerate(msg["sources"], start=1):
                    page = doc.metadata.get("page", "N/A")
                    page_display = page + 1 if isinstance(page, int) else page
                    st.markdown(f"**Source {i} — Page {page_display}**")
                    st.caption(doc.page_content[:500] + ("..." if len(doc.page_content) > 500 else ""))

if prompt := st.chat_input("Ask about investments, sectors, or MoUs from the 2026 Summit..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if st.session_state.retriever is None:
            warning_msg = "Please click **Build / Rebuild Index** in the sidebar first to ingest the PDF."
            st.warning(warning_msg)
            st.session_state.messages.append({"role": "assistant", "content": warning_msg})
        else:
            try:
                api_key = resolve_api_key()
                with st.spinner("Searching with Hybrid Retrieval (FAISS + BM25)..."):
                    result = query_rag_pipeline(
                        question=prompt,
                        retriever=st.session_state.retriever,
                        api_key=api_key,
                    )

                st.markdown(result["answer"])
                with st.expander("📄 View Retrieved Source Chunks"):
                    for i, doc in enumerate(result["sources"], start=1):
                        page = doc.metadata.get("page", "N/A")
                        page_display = page + 1 if isinstance(page, int) else page
                        st.markdown(f"**Source {i} — Page {page_display}**")
                        st.caption(
                            doc.page_content[:500]
                            + ("..." if len(doc.page_content) > 500 else "")
                        )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    }
                )
            except Exception as exc:
                err_msg = f"An error occurred while generating the answer: {exc}"
                st.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg})