# Hybrid RAG Assistant — Invest Telangana Global Summit 2026

A modular Retrieval-Augmented Generation (RAG) web application built with **Streamlit** and **LangChain** to query the *Invest Telangana Global Summit 2026 Report*. It combines **fixed-size chunking** during ingestion with **hybrid retrieval** (dense semantic search via FAISS + sparse keyword search via BM25 fused with Reciprocal Rank Fusion).

## Architecture & Key Features

* **Data Ingestion Pipeline (`src/ingestion.py`)**
  * Downloads the reference PDF over HTTPS from GitHub (with content/size validation) or accepts a user-uploaded PDF in the sidebar.
  * Splits documents using **fixed-size chunking** (`CharacterTextSplitter`) with configurable `CHUNK_SIZE` and `CHUNK_OVERLAP`, attaching `chunk_id` and `source` metadata.
  * Builds and persists a **FAISS** vector index locally.
* **Hybrid Retrieval & LCEL Chain (`src/retriever.py`)**
  * Combines a dense FAISS retriever and a sparse `BM25Retriever` inside a custom `HybridEnsembleRetriever` (`BaseRetriever`) using Reciprocal Rank Fusion (RRF) and tunable weights.
  * Generates grounded answers with page/chunk citations via an LCEL chain and refuses out-of-context questions when evidence is missing.
* **Interactive Streamlit UI (`app.py`)**
  * Sidebar controls for API key entry, chunking parameters, PDF upload/download, index building, and dense/sparse retrieval weights.
  * Chat interface with expandable source-chunk previews.
* **Configuration & Security (`src/config.py`)**
  * Loads credentials from `.env` via `python-dotenv`, validates non-empty API keys, sanitizes uploaded filenames, and excludes secrets/artifacts via `.gitignore`.

## Setup & Running Locally (Windows PowerShell)

```powershell
cd C:\Users\sarde\invest_telangana_rag
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py