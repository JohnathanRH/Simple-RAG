"""Turn the scraped corpus into a chat-format fine-tuning dataset.

The RAG pipeline is the main answer of this assignment, but if the brief also
asks for a model that is actually *trained* on the corpus, this script writes
the dataset such a run needs: one JSON object per line, each with a `messages`
list in the chat format LM Studio's training tab expects.

Nothing here calls a model: the questions are derived from the article titles
and sections, and the answers are the matching passages of the article.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a research assistant for strange and unexplained phenomena. "
    "Answer using Wikipedia-style factual descriptions, neutrally, and keep "
    "answers to a short paragraph."
)

QUESTION_TEMPLATES = [
    "What is {title}?",
    "Tell me about {title}.",
    "Explain {title}.",
    "What is known about {title}?",
    "Summarise {title}.",
    "Describe {title} and why it is considered unexplained.",
]

# The article text starts with a "# Title" line followed by the body.
TITLE_RE = re.compile(r"^#\s*(.+?)\s*$", re.MULTILINE)


def split_sections(text: str) -> tuple[str, str, list[tuple[str, str]]]:
    """Return the title, the lead paragraph and the (heading, body) sections.

    In the scraped text a heading is a short line on its own, followed by a
    blank line and then the paragraph it introduces.
    """
    title_match = TITLE_RE.search(text)
    title = title_match.group(1) if title_match else "the phenomenon"
    body = text[title_match.end() :] if title_match else text

    lines = body.splitlines()
    sections: list[tuple[str, str]] = []
    lead: list[str] = []
    heading: str | None = None
    collected: list[str] = []

    for index, line in enumerate(lines):
        is_heading = (
            line.strip()
            and len(line.strip()) < 80
            and not line.strip().endswith(".")
            and index + 1 < len(lines)
            and not lines[index + 1].strip()
        )

        if is_heading:
            if heading is not None:
                sections.append((heading, "\n".join(collected).strip()))
            heading = line.strip()
            collected = []
        elif heading is None:
            lead.append(line)
        else:
            collected.append(line)

    if heading is not None:
        sections.append((heading, "\n".join(collected).strip()))

    return title, "\n".join(lead).strip(), sections


def build_examples(text: str, rng: random.Random, per_article: int) -> list[dict]:
    title, lead, sections = split_sections(text)
    examples: list[dict] = []

    def add(question: str, answer: str) -> None:
        answer = answer.strip()
        if len(answer.split()) < 25:
            return
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            }
        )

    # One example straight from the introduction of the article.
    intro = lead or (sections[0][1] if sections else text)
    add(rng.choice(QUESTION_TEMPLATES).format(title=title), intro[:1200])

    # One example per section, asking about that section.
    for heading, chunk in sections:
        question = rng.choice(
            [
                "What does the '{heading}' section of the {title} article describe?",
                "Tell me about '{heading}' in relation to {title}.",
            ]
        ).format(heading=heading, title=title)
        add(question, chunk[:1200])

    # Keep at most per_article examples, but never fewer than the intro one.
    if len(examples) > per_article:
        examples = examples[:per_article]

    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", default="data/unexplained")
    parser.add_argument("--output", default="data/unexplained_sft.jsonl")
    parser.add_argument("--per-article", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    corpus = Path(args.corpus_dir)
    files = sorted(corpus.glob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files found in {corpus}")

    examples: list[dict] = []
    for file in files:
        text = file.read_text(encoding="utf-8")
        examples.extend(build_examples(text, rng, args.per_article))

    rng.shuffle(examples)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"Wrote {len(examples)} training examples to {output}")


if __name__ == "__main__":
    main()
