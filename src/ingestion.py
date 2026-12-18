import logging
from pathlib import Path
from typing import List, Tuple

import requests
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_PDF_PATH,
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    PDF_RAW_URL,
)

logger = logging.getLogger(__name__)


def download_reference_pdf(
    url: str = PDF_RAW_URL, save_path: Path = DEFAULT_PDF_PATH
) -> Path:
    """Download the reference PDF from GitHub securely with timeout and validation."""
    if not url.startswith("https://"):
        raise ValueError("Only HTTPS URLs are permitted for downloading documents.")

    try:
        response = requests.get(url, timeout=30, stream=True)
        response.raise_for_status()

        content_type = response.headers.get("Content-Type", "")
        if "pdf" not in content_type.lower() and not url.lower().endswith(".pdf"):
            logger.warning("Unexpected Content-Type: %s", content_type)

        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

        if save_path.stat().st_size == 0:
            save_path.unlink(missing_ok=True)
            raise ValueError("Downloaded PDF file is empty.")

        return save_path
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to download PDF from GitHub: {exc}") from exc


def load_and_chunk_pdf(
    pdf_path: Path,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """Load a PDF and split it using fixed-size chunking."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found at: {pdf_path}")

    try:
        loader = PyPDFLoader(str(pdf_path))
        documents = loader.load()

        if not documents:
            raise ValueError("No readable text found in the PDF.")

        # Fixed-size chunking using CharacterTextSplitter
        text_splitter = CharacterTextSplitter(
            separator="\n",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
        chunks = text_splitter.split_documents(documents)

        # Fallback if single blocks exceed chunk_size without newlines
        if not chunks:
            raise ValueError("Text splitting produced 0 chunks.")

        for idx, doc in enumerate(chunks):
            doc.metadata["chunk_id"] = idx
            doc.metadata["source"] = pdf_path.name

        return chunks
    except Exception as exc:
        raise RuntimeError(f"Error loading or chunking PDF: {exc}") from exc


def build_vector_store(
    chunks: List[Document], api_key: str, persist_path: Path = FAISS_INDEX_PATH
) -> FAISS:
    """Create and persist a FAISS vector store from document chunks."""
    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=api_key,
        )
        vector_store = FAISS.from_documents(chunks, embeddings)
        persist_path.mkdir(parents=True, exist_ok=True)
        vector_store.save_local(str(persist_path))
        return vector_store
    except Exception as exc:
        raise RuntimeError(f"Failed to build FAISS vector store: {exc}") from exc


def run_ingestion_pipeline(
    pdf_path: Path,
    api_key: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> Tuple[FAISS, List[Document]]:
    """Orchestrate the full ingestion pipeline."""
    chunks = load_and_chunk_pdf(pdf_path, chunk_size, chunk_overlap)
    vector_store = build_vector_store(chunks, api_key)
    return vector_store, chunks