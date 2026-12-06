from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
EMB_PATH = DATA_DIR / "embeddings.npy"
IDS_PATH = DATA_DIR / "chunk_ids.json"
CHROMA_DIR = ROOT / "chroma_db"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION = "american_novelists"
EMBED_BATCH = 256
ADD_BATCH = 4000

DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"

from src.lab4_search.generator import DEFAULT_OLLAMA_MODEL
