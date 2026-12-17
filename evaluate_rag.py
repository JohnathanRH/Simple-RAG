from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

CHAT_BASE_URL = os.getenv("CHAT_BASE_URL", "http://127.0.0.1:1234/v1")
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL") or CHAT_BASE_URL
os.environ["OPENAI_BASE_URL"] = CHAT_BASE_URL
os.environ["EMBEDDING_BASE_URL"] = EMBED_BASE_URL

from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.config import CHAT_MODEL, EMBEDDING_MODEL, INDEX_PATH, OPENAI_API_KEY
from app.rag_chain import create_rag_chain
from app.vector_store import create_embeddings

CORPUS_DIR = Path("data/unexplained")
QUESTIONS_FILE = Path("data/eval_questions.json")
REFERENCES_FILE = Path("data/eval_references.json")
REPORT_FILE = Path("data/ragas_report.json")

TOP_K = 3


def load_references() -> dict:
    if REFERENCES_FILE.exists():
        return json.loads(REFERENCES_FILE.read_text(encoding="utf-8"))
    return {}


def load_vector_store():
    index_path = Path(INDEX_PATH) / "unexplained"
    if not (index_path / "index.faiss").exists():
        raise SystemExit(
            f"No index at {index_path}. Run the app once to build it, or run:\n"
            f"  .venv\\Scripts\\python.exe main.py"
        )
    print(f"Loading index from {index_path}...")
    return FAISS.load_local(
        str(index_path), create_embeddings(), allow_dangerous_deserialization=True
    )


def reference_answer(article: str, references: dict) -> str:
    if article in references:
        return references[article]

    text = (CORPUS_DIR / f"{article}.txt").read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines()]
    paragraphs = []
    current: list[str] = []
    for line in lines[1:]:
        if not line:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        current.append(line)
    if current:
        paragraphs.append(" ".join(current))
    return paragraphs[0] if paragraphs else text


def run_pipeline(vector_db, rag, questions, references):
    rows = []
    for number, item in enumerate(questions, start=1):
        question = item["question"]
        print(f"[{number}/{len(questions)}] {question}")

        started = time.time()
        docs = vector_db.similarity_search(question, k=TOP_K)
        contexts = [doc.page_content for doc in docs]
        sources = []
        for doc in docs:
            title = doc.metadata.get("title") or doc.metadata.get("source", "")
            if title and title not in sources:
                sources.append(title)

        answer, _ = rag(question)
        elapsed = time.time() - started

        rows.append(
            {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": contexts,
                "reference": reference_answer(item["article"], references),
                "sources": sources,
                "seconds": round(elapsed, 1),
            }
        )
        print(f"    answered in {elapsed:.1f}s | sources: {', '.join(sources)}")
        print(f"    {answer[:120]}...")

    return rows


def score(rows):
    from ragas import evaluate, RunConfig
    from ragas.evaluation import EvaluationDataset, SingleTurnSample
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    answer_relevancy.strictness = 1

    judge = ChatOpenAI(
        model=CHAT_MODEL,
        base_url=CHAT_BASE_URL,
        api_key=OPENAI_API_KEY,
        temperature=0,
        max_tokens=2048,
        timeout=900,
        extra_body={"reasoning_effort": "none"},
    )
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=EMBED_BASE_URL,
        api_key=OPENAI_API_KEY,
        check_embedding_ctx_length=False,
    )

    dataset = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=row["user_input"],
                response=row["response"],
                retrieved_contexts=row["retrieved_contexts"],
                reference=row["reference"],
            )
            for row in rows
        ]
    )

    print("\nScoring with RAGAS (this calls the judge model for every metric)...")
    logging.getLogger("ragas").setLevel(logging.INFO)
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge,
        embeddings=embeddings,
        raise_exceptions=False,
        show_progress=True,
        run_config=RunConfig(timeout=900, max_workers=1, max_retries=2),
    )
    return result


def lexical_scores(rows):
    stop = {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is",
        "are", "was", "were", "be", "been", "it", "its", "that", "this",
        "these", "those", "as", "at", "by", "with", "from", "has", "have",
        "had", "they", "their", "there", "which", "who", "what", "when",
        "not", "but", "also", "than", "then", "so", "such", "into", "over",
        "can", "could", "would", "should", "may", "might", "will", "more",
        "most", "other", "some", "any", "no", "if", "about", "after",
        "before", "during", "between", "while", "because", "as", "been",
    }

    def content_words(text: str) -> set[str]:
        words = re.findall(r"[a-z0-9']+", text.lower())
        return {word for word in words if len(word) > 3 and word not in stop}

    scores = []
    for row in rows:
        answer = content_words(row["response"])
        context = content_words(" ".join(row["retrieved_contexts"]))
        reference = content_words(row["reference"])

        grounding = len(answer & context) / len(answer) if answer else 0.0
        coverage = len(answer & reference) / len(reference) if reference else 0.0
        scores.append({"grounding": round(grounding, 4), "coverage": round(coverage, 4)})

    return scores


def use_utf8_console():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="only evaluate the first N questions")
    parser.add_argument("--only", default="", help="only evaluate questions containing this text")
    parser.add_argument(
        "--reuse",
        default="",
        help="score the answers and contexts of an earlier report instead of generating them again",
    )
    parser.add_argument("--output", default=str(REPORT_FILE))
    args = parser.parse_args()

    use_utf8_console()

    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    if args.only:
        questions = [q for q in questions if args.only.lower() in q["question"].lower()]
    if args.limit:
        questions = questions[: args.limit]

    references = load_references()

    if args.reuse:
        previous = json.loads(Path(args.reuse).read_text(encoding="utf-8"))
        rows = []
        for item in questions:
            match = next(
                (
                    row
                    for row in previous["questions"]
                    if row["user_input"] == item["question"]
                ),
                None,
            )
            if match is None:
                continue
            match = dict(match)
            match["reference"] = reference_answer(item["article"], references)
            rows.append(match)
        print(f"Reusing {len(rows)} answers from {args.reuse}")
    else:
        vector_db = load_vector_store()
        rag = create_rag_chain(vector_db, k=TOP_K)
        rows = run_pipeline(vector_db, rag, questions, references)

    result = score(rows)

    table = result.to_pandas()
    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]
    scores = {
        name: round(float(table[name].mean()), 4)
        for name in metric_names
        if name in table.columns
    }

    lexical = lexical_scores(rows)
    scores["grounding (lexical)"] = round(
        sum(item["grounding"] for item in lexical) / len(lexical), 4
    )
    scores["coverage (lexical)"] = round(
        sum(item["coverage"] for item in lexical) / len(lexical), 4
    )

    report = {
        "chat_base_url": CHAT_BASE_URL,
        "embed_base_url": EMBED_BASE_URL,
        "model": CHAT_MODEL,
        "top_k": TOP_K,
        "questions": rows,
        "scores": scores,
        "lexical": lexical,
        "per_question": table.to_dict(orient="records"),
    }

    Path(args.output).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    print("\n=== RAGAS scores (mean over questions) ===")
    for name, value in scores.items():
        print(f"  {name:20s} {value:.3f}")

    print("\n=== per question ===")
    print(table.to_string(index=False))

    print(f"\nFull report written to {args.output}")


if __name__ == "__main__":
    main()
