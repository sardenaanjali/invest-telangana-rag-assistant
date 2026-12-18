import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_PDF_NAME = "Invest Telangana Global Summit 2026 Report.pdf"
DEFAULT_PDF_PATH = DATA_DIR / DEFAULT_PDF_NAME
FAISS_INDEX_PATH = DATA_DIR / "faiss_index"

PDF_RAW_URL = os.getenv(
    "PDF_URL",
    "https://raw.githubusercontent.com/list-tuple/Dec2026_Internship/main/Invest%20Telangana%20Global%20Summit%202026%20Report.pdf",
)

# Chunking & Retrieval Hyperparameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K_DENSE = 4
TOP_K_SPARSE = 4
HYBRID_WEIGHTS = [0.6, 0.4]  # [Dense Semantic, Sparse BM25]

# Models
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-3.8-flash"


def get_google_api_key() -> str:
    """Safely retrieve the Google API key from the environment."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Please set it in your .env file or sidebar."
        )
    return api_key
