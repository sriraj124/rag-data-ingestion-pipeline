"""Central configuration for the RAG Data Ingestion Pipeline."""

from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "sample_docs"
EVAL_QUERIES_PATH = BASE_DIR / "data" / "eval_queries.json"
CHROMA_PERSIST_DIR = BASE_DIR / "chroma_db"

# Embedding model (shared across all chunking strategies for fair comparison)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Chunking parameters
CHUNK_SIZE = 500       # Target chunk size in characters
CHUNK_OVERLAP = 100    # Overlap in characters (for overlap & recursive chunkers)

# Retrieval & evaluation parameters
TOP_K = 3

# Database safety: set to True (or pass --reset) to wipe and recreate collections
RESET_COLLECTIONS = False

# Collection names per chunking strategy
STRATEGY_COLLECTIONS = {
    "fixed": "rag_fixed",
    "overlap": "rag_overlap",
    "sentence": "rag_sentence",
    "recursive": "rag_recursive",
}
