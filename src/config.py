from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATA_DIR = ROOT / "data" / "policies"
STORAGE_DIR = ROOT / "storage"
INDEX_PATH = STORAGE_DIR / "index.json"
API_KEY = os.getenv("API_KEY", "change-this-key")
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.08"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
