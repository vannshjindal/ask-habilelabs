"""All settings in one place.

Every value can be overridden with an environment variable, so nothing is
hard-coded and the same code runs on any laptop. Example:

    LLM_MODEL=llama3.1:8b make demo
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Paths -------------------------------------------------------------------
CORPUS_DIR = Path(os.getenv("CORPUS_DIR", PROJECT_ROOT / "data" / "corpus"))
PROJECTS_FILE = Path(os.getenv("PROJECTS_FILE", PROJECT_ROOT / "data" / "projects.json"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", PROJECT_ROOT / ".chroma"))
MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", PROJECT_ROOT / ".cache" / "models"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "ask_habilelabs")

# --- Models ------------------------------------------------------------------
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")  # switch to llama3.1:8b on a faster laptop
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")

# --- Chunking ----------------------------------------------------------------
CHUNK_SIZE_TOKENS = int(os.getenv("CHUNK_SIZE_TOKENS", "500"))  # bge-small reads max 512 tokens
CHUNK_OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP_TOKENS", "50"))  # ~10% overlap

# --- Retrieval ---------------------------------------------------------------
RETRIEVE_TOP_K = int(os.getenv("RETRIEVE_TOP_K", "20"))  # candidates from Chroma
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))  # what the LLM actually sees
# Reranker scores are logits, not percentages. On the eval set, in-scope questions scored
# -0.2 or higher and out-of-scope ones -4.5 or lower, so -2.0 sits in the gap.
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "-2.0"))

# --- Memory ------------------------------------------------------------------
MEMORY_TURNS = int(os.getenv("MEMORY_TURNS", "3"))  # last 3 user+assistant pairs
