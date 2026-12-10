from itertools import cycle
from threading import Event, Thread

from app.document_loader import load_and_split_docs
from app.vector_store import create_vector_store
from app.rag_chain import create_rag_chain


def show_loading(stop):
    for frame in cycle("|/-\\"):
        print(f"\r{frame} Processing question...", end="", flush=True)
        if stop.wait(0.1):
            break


def main():
    print("Loading ")
    chunks = load_and_split_docs("data/shinchan.txt")

    print("Creating vector store...")
    vector_db = create_vector_store(chunks)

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
        try:
            answer = rag(question)
        finally:
            stop.set()
            loading.join()
            print("\r" + " " * 30 + "\r", end="", flush=True)

        print(f"\n🤖 Answer: {answer}\n")


if __name__ == "__main__":
    main()
