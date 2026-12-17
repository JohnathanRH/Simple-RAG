import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().parents[1] / ".env")

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:1234/v1")
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL") or OPENAI_BASE_URL
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or "lm-studio"
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5-2b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5")

CORPUS_PATH = os.getenv("CORPUS_PATH", "data/unexplained")
INDEX_PATH = os.getenv("INDEX_PATH", "data/.cache/faiss")
