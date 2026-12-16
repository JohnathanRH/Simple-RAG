from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from app.config import EMBEDDING_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL


def create_embeddings():
    """The embedding client used both for building and for loading the index."""
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OPENAI_BASE_URL,
        api_key=OPENAI_API_KEY,
        # Local embedding servers expect text rather than OpenAI token IDs.
        check_embedding_ctx_length=False,
    )


def create_vector_store(chunks):
    return FAISS.from_documents(chunks, create_embeddings())
