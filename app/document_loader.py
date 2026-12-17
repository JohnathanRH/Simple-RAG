from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

MIN_CHUNK_WORDS = 25


def load_and_split_docs(
    path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    min_words: int = MIN_CHUNK_WORDS,
):
    source = Path(path)

    if source.is_dir():
        files = sorted(p for p in source.glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"No .txt files found in {source}")
    else:
        files = [source]

    documents: list[Document] = []
    for file in files:
        for document in TextLoader(str(file), encoding="utf-8").load():
            document.metadata["source"] = file.name
            document.metadata["title"] = _title_of(document.page_content, file.stem)
            documents.append(document)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    return _drop_stubs(splitter.split_documents(documents), min_words)


def _drop_stubs(chunks: list[Document], min_words: int) -> list[Document]:
    return [chunk for chunk in chunks if len(chunk.page_content.split()) >= min_words]


def _title_of(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("# "):
            return line[2:].strip()
        break
    return fallback.replace("-", " ").title()
