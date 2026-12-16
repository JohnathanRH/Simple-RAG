import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().parents[1] / ".env")

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "lm-studio"
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5-2b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5")

# Knowledge base the assistant is grounded in. A directory is loaded file by
# file, a single file is loaded as one document.
CORPUS_PATH = os.getenv("CORPUS_PATH", "data/unexplained")

# Where the FAISS index is cached between runs (set to "" to always rebuild).
INDEX_PATH = os.getenv("INDEX_PATH", "data/.cache/faiss")
