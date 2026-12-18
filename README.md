# Hybrid RAG Assistant — Invest Telangana Global Summit 2026

A modular Retrieval-Augmented Generation (RAG) web application built with **Streamlit** and **LangChain** to query the **Invest Telangana Global Summit 2026 Report**. It pairs **fixed-size chunking** during ingestion with **hybrid retrieval** (dense semantic search via FAISS + sparse keyword search via BM25 fused with Reciprocal Rank Fusion) and grounded page/chunk citations.

## Reference Dataset

* **Report:** `Invest Telangana Global Summit 2026 Report.pdf`
* **Repository:** `https://github.com/list-tuple/Dec2026_Internship`
* **Support:** Automatic HTTPS download from the configured raw URL, plus manual PDF upload in the Streamlit sidebar for local testing.

## Architecture & Pipeline

1. **Configuration (`src/config.py`)**
   * Loads `GOOGLE_API_KEY` and `PDF_URL` via `python-dotenv`.
   * Centralizes chunking defaults (`CHUNK_SIZE=1000`, `CHUNK_OVERLAP=150`), retrieval counts (`TOP_K_DENSE=4`, `TOP_K_SPARSE=4`), hybrid weights (`[0.6, 0.4]`), and model identifiers.
2. **Data Ingestion & Fixed Chunking (`src/ingestion.py`)**
   * Validates HTTPS URLs, downloads with timeout/stream checks, and verifies non-empty PDF files.
   * Loads pages with `PyPDFLoader` and applies **fixed-size chunking** using `CharacterTextSplitter`, attaching `chunk_id` and `source` metadata.
   * Builds and persists a local **FAISS** index.
3. **Hybrid Retrieval & LCEL Chain (`src/retriever.py`)**
   * Combines dense FAISS similarity search with sparse `BM25Retriever` inside `HybridEnsembleRetriever` (`BaseRetriever`) using Reciprocal Rank Fusion (`rrf_k=60`).
   * Executes an LCEL prompt + LLM + `StrOutputParser` chain that cites page/chunk metadata and refuses unsupported questions with a fixed fallback response.
4. **Web Application (`app.py`)**
   * Sidebar controls for API key input, chunk size/overlap, PDF upload, dense/sparse weighting, and index rebuilding.
   * Chat interface with session history and expandable source-chunk previews.

## Project Structure

```text
invest_telangana_rag/
├── data/                        # Downloaded/uploaded PDFs & FAISS index (gitignored)
├── src/
│   ├── __init__.py
│   ├── config.py                # Env loading, constants, API key validation
│   ├── ingestion.py             # HTTPS PDF fetch, fixed chunking, FAISS builder
│   └── retriever.py             # HybridEnsembleRetriever (RRF) & LCEL RAG chain
├── app.py                       # Streamlit UI & session state
├── requirements.txt             # Python dependencies
├── .env.example                 # Template for local secrets & PDF_URL
├── .gitignore                   # Excludes .env, venv, __pycache__, and local artifacts
└── README.md
```

## Step-by-Step Execution Guide

### 1. Clone the Repository
```powershell
git clone [https://github.com/sardenaanjali/invest-telangana-rag-assistant.git](https://github.com/sardenaanjali/invest-telangana-rag-assistant.git)
cd invest-telangana-rag-assistant
```
*(If you already have the folder locally, run `cd C:\Users\sarde\invest_telangana_rag`.)*

### 2. Create & Activate a Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once and repeat the activate command.)*

### 3. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 4. Configure Your API Key
```powershell
Copy-Item .env.example .env
notepad .env
```
Replace `your_gemini_api_key_here` with your real Google Gemini API key and save the file:
```env
GOOGLE_API_KEY=your_actual_gemini_api_key
PDF_URL=[https://raw.githubusercontent.com/list-tuple/Dec2026_Internship/main/Invest%20Telangana%20Global%20Summit%202026%20Report.pdf](https://raw.githubusercontent.com/list-tuple/Dec2026_Internship/main/Invest%20Telangana%20Global%20Summit%202026%20Report.pdf)
```

### 5. Launch the Streamlit Application
```powershell
streamlit run app.py
```
The app will automatically open in your browser at `http://localhost:8501`.

### 6. Build the Index & Query the Report
1. In the left **Sidebar**, confirm your API key is loaded (or paste it into the password field).
2. *(Optional)* Adjust **Chunk Size**, **Chunk Overlap**, and **Dense/Sparse Retrieval Weights**.
3. *(Optional)* Upload a local PDF under **Upload Summit PDF** — or leave it empty to auto-download the reference report from GitHub.
4. Click **🚀 Build / Rebuild Index** and wait for the green confirmation banner showing the number of indexed chunks.
5. Type your question in the chat box at the bottom and press **Enter**.
6. Click **📄 View Retrieved Source Chunks** below any answer to inspect the exact retrieved excerpts and page numbers.

## Models & Compatibility Notes

* **Embeddings:** `models/gemini-embedding-001`
* **Chat LLM:** `gemini-3.8-flash`
* **LangChain Retriever Compatibility:** Uses a custom `BaseRetriever` (`HybridEnsembleRetriever`) instead of legacy `langchain.retrievers.EnsembleRetriever` to avoid import errors across newer LangChain releases.

## Sample Verification Queries

* **Keyword / BM25:** *"What incentives are offered for Electronics & Semiconductor manufacturing?"*
* **Semantic / FAISS:** *"Summarize the executive brief and investment priorities."*
* **Hybrid + Citations:** *"Compare support for Data Centers vs. Electronics manufacturing with page numbers."*
* **Out-of-Scope Grounding:** *"What was the total GDP of Japan in 2024?"* (Expected: report-not-found refusal.)

## Evaluation Criteria Checklist

* **Task Completeness:** Fixed-chunk ingestion, hybrid dense+BM25 retrieval, Streamlit UI, citations, and refusal guardrail.
* **Secure Coding:** `.env` secrets, sidebar password input, HTTPS-only download guard, filename sanitization, and `.gitignore`.
* **Code Modularity:** Clean separation across `config.py`, `ingestion.py`, `retriever.py`, and `app.py`.
* **Error Handling:** Explicit validation and `try/except` wrappers around downloads, PDF parsing, embeddings, retrieval, and generation.
* **LangChain API Usage:** `langchain_community`, `langchain_text_splitters`, `langchain_core` (`BaseRetriever`, LCEL, `ChatPromptTemplate`), and `langchain_google_genai`.