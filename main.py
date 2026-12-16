import argparse
import sys
from itertools import cycle
from pathlib import Path
from threading import Event, Thread

from app.config import CORPUS_PATH, INDEX_PATH
from app.document_loader import load_and_split_docs
from app.vector_store import create_vector_store
from app.rag_chain import create_rag_chain


def use_utf8_console():
    """Windows consoles still default to cp1252, which cannot print the
    emoji or the accented characters found in the scraped articles."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def show_loading(stop):
    for frame in cycle("|/-\\"):
        print(f"\r{frame} Searching the corpus...", end="", flush=True)
        if stop.wait(0.1):
            break


def build_vector_store(corpus_path: str):
    """Create the vector store, reusing the cached FAISS index when possible."""
    index_path = ""
    if INDEX_PATH:
        # One cache folder per corpus, so switching corpora cannot mix indexes.
        index_path = str(Path(INDEX_PATH) / Path(corpus_path).name)

    if index_path:
        from langchain_community.vectorstores import FAISS
        from app.vector_store import create_embeddings

        if (Path(index_path) / "index.faiss").exists():
            print("Loading cached index...")
            return FAISS.load_local(
                index_path,
                create_embeddings(),
                allow_dangerous_deserialization=True,
            )

    print("Loading corpus...")
    chunks = load_and_split_docs(corpus_path)
    print(f"  {len(chunks)} chunks")

    print("Creating vector store...")
    vector_db = create_vector_store(chunks)

    if index_path:
        vector_db.save_local(index_path)
        print(f"  index cached in {index_path}")

    return vector_db


def main():
    parser = argparse.ArgumentParser(
        description="Talk to a local model grounded on its own corpus."
    )
    parser.add_argument(
        "--corpus",
        default=CORPUS_PATH,
        help="file or directory to ground the model on",
    )
    args = parser.parse_args()

    use_utf8_console()

    vector_db = build_vector_store(args.corpus)

    print("Initializing RAG...")
    rag = create_rag_chain(vector_db)

    print("\nRAG is ready! Type 'exit' to quit.\n")

    while True:
        question = input("❓ Question: ")
        if question.lower() == "exit":
            break

        stop = Event()
        loading = Thread(target=show_loading, args=(stop,), daemon=True)
        loading.start()

        def retrieved():
            stop.set()
            loading.join()
            print("\r" + " " * 30 + "\r", end="", flush=True)
            print("🤖 Answer: ", end="", flush=True)

        try:
            answer, sources = rag(
                question,
                on_token=lambda text: print(text, end="", flush=True),
                on_retrieved=retrieved,
            )
        finally:
            stop.set()
            loading.join()

        print(f"\n\n📚 Sources: {', '.join(sources)}\n" if sources else "\n")


if __name__ == "__main__":
    main()
