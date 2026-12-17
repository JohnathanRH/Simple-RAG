from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from app.config import (
    EMBEDDING_BASE_URL,
    EMBEDDING_MODEL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
)


def create_embeddings():
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=EMBEDDING_BASE_URL,
        api_key=OPENAI_API_KEY,
        check_embedding_ctx_length=False,
    )


def create_vector_store(chunks):
    return FAISS.from_documents(chunks, create_embeddings())
