from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from app.config import CHAT_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL

SYSTEM_PROMPT = """
You are a research assistant for a collection of reference articles.
Answer the question ONLY using the provided context.
Every document in the context starts with its title, marked "# Title".
If the context does not contain the answer, say "I don't know." and suggest
what kind of source would.
Be factual and neutral: describe what was reported, not what you believe.
Keep the answer to a short paragraph and name the article the information
came from when the context names one.
"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ]
)


def create_rag_chain(vector_db, k: int = 3):
    """Build the question -> answer callable.

    The returned function takes the question and an optional `on_token`
    callback, so the caller can stream the answer as it is generated.
    """
    llm = ChatOpenAI(
        model=CHAT_MODEL,
        base_url=OPENAI_BASE_URL,
        api_key=OPENAI_API_KEY,
        temperature=0,
        max_tokens=512,
        timeout=900,
        # Qwen3.5 is a reasoning model: without this it spends every token on
        # hidden "thinking" and returns an empty answer.
        extra_body={"reasoning_effort": "none"},
    )

    def retrieve(question: str) -> tuple[str, list[str]]:
        docs = vector_db.similarity_search(question, k=k)
        context = "\n\n".join(doc.page_content for doc in docs)

        sources = []
        for doc in docs:
            title = doc.metadata.get("title") or doc.metadata.get("source", "")
            if title and title not in sources:
                sources.append(title)

        return context, sources

    def rag_answer(question: str, on_token=None, on_retrieved=None) -> tuple[str, list[str]]:
        context, sources = retrieve(question)
        if on_retrieved is not None:
            on_retrieved()

        messages = PROMPT.format_messages(context=context, question=question)

        parts = []
        for chunk in llm.stream(messages):
            text = chunk.content or ""
            if not text:
                continue
            parts.append(text)
            if on_token is not None:
                on_token(text)

        return "".join(parts), sources

    return rag_answer
