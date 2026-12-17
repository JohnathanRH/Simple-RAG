# Unexplained Phenomena RAG (local, LM Studio)

A retrieval-augmented chatbot that answers questions about **unexplained
phenomena**, running entirely on your own machine:

```
Wikipedia category ──► app/scraper.py ──► data/unexplained/*.txt
                                                │
                                                ▼
                                     chunking (LangChain)
                                                │
                                                ▼
                                  embeddings (LM Studio server)
                                                │
                                                ▼
                                     FAISS index (local disk)
                                                │
question ──► similarity search ──► top chunks ──► Qwen3.5-2B ──► answer + sources
```

The model is **not** retrained: its weights stay exactly as downloaded. What
changes is the *knowledge base* it is grounded on — the scraped Wikipedia
articles are chunked, embedded and stored in a vector index, and only the
chunks relevant to your question are handed to the model at answer time. That
is what "trained on the new data" means in this project (RAG), and it is why
the model can talk about things like the Wow! signal without being fine-tuned.

## 1. Requirements

- [LM Studio](https://lmstudio.ai/) with the local server running
  (Developer tab → Start Server, default `http://127.0.0.1:1234`)
- Two models loaded in LM Studio:
  - a chat model, e.g. `qwen3.5-2b`
  - an embedding model, e.g. `text-embedding-nomic-embed-text-v1.5`
    (a chat model cannot produce embeddings)

## 2. Install

You need a **standard Windows CPython** (python.org build). The MSYS2/MinGW
Python that ships with Git Bash is not usable here: `faiss-cpu` has no wheel
for the `mingw` platform, and it also has no CA certificates for the
scraper.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

If `python` is not found, install CPython from
<https://www.python.org/downloads/windows/> and tick *"Add python.exe to
PATH"*. Install it on the D: drive if C: is nearly full.

Check that the right interpreter is in use:

```bash
.venv\Scripts\python.exe -c "import faiss, dotenv; print('ok')"
```

In PyCharm: *Settings → Project → Python Interpreter* → point it at
`D:\Github Repos\Simple-RAG\.venv\Scripts\python.exe`.

Copy `.env.example` to `.env` and set `CHAT_MODEL` / `EMBEDDING_MODEL` to the
exact model IDs shown in LM Studio.

## 3. Scrape Wikipedia (once)

```bash
.venv\Scripts\python.exe -m app.scraper
```

This reads the MediaWiki API, walks
`Category:Unexplained phenomena` (top-level articles only, 38 of them) and
writes:

| Path | What it is |
| --- | --- |
| `data/unexplained/*.txt` | one file per article, used by the indexer |
| `data/unexplained_phenomena.jsonl` | `{title, url, text}` per article — a ready-made dataset if you later want to fine-tune instead of retrieving |

Useful flags: `--category`, `--output-dir`, `--min-words`.

### If the brief really means "retrain the model"

The corpus can also be turned into a fine-tuning dataset:

```bash
.venv\Scripts\python.exe -m app.build_dataset   # -> data/unexplained_sft.jsonl
```

That file holds chat-format examples (`messages` with system/user/assistant
roles) that LM Studio's training tab can consume directly. RAG and fine-tuning
are not mutually exclusive — the RAG path is the one that runs today, the
dataset is there in case the professor wants weights changed as well.

## 4. Talk to it

```bash
.venv\Scripts\python.exe main.py
```

or, equivalently, double-click / run:

```bash
run.bat
```

```
❓ Question: What is the Wow! signal?
🤖 Answer: The Wow! signal was a strong narrowband radio signal detected on
August 15, 1977, by Ohio State University's Big Ear radio telescope ...
📚 Sources: Wow! signal
```

Other options:

```bash
.venv\Scripts\python.exe main.py --corpus data/unexplained   # explicit corpus (default)
.venv\Scripts\python.exe main.py --corpus data/shinchan.txt  # the original demo corpus
```

The FAISS index is cached in `data/.cache/<corpus>/`, so only the first run
pays for embedding the whole corpus. Delete that folder to rebuild it.

## 5. Evaluate it with RAGAS

`evaluate_rag.py` runs the real pipeline over the questions in
`data/eval_questions.json` and scores the answers with
[RAGAS](https://docs.ragas.io/):

| Metric | Question it answers |
| --- | --- |
| `faithfulness` | is every claim in the answer supported by the retrieved context? |
| `answer_relevancy` | does the answer actually address the question? |
| `context_precision` | are the retrieved chunks relevant, and ranked well? |
| `context_recall` | does the retrieved context cover the reference answer? |

```bash
.venv\Scripts\python.exe -m pip install ragas
.venv\Scripts\python.exe evaluate_rag.py            # all questions
.venv\Scripts\python.exe evaluate_rag.py --limit 3  # quick pass
```

The script writes `data/ragas_report.json` with the mean scores, the
per-question scores, every answer and every retrieved chunk.

The gold answer for a question is the hand-written reference in
`data/eval_references.json` (one per article). Earlier versions derived the
reference from the article's first paragraph, which is wrong for articles
whose opening section is not the one being asked about - the *Bell Island
boom* article opens with the geography of the island, so the reference was
about the island while the answer was about the boom.

**The judge is the same 2B model** that answers the questions - that is the
constraint of the assignment (no API key, everything local). A 2B judge is
noisy: it often rates an answer as perfectly faithful, so treat the absolute
numbers as indicative and use the per-question table to spot retrieval
problems. The two lexical scores in the report need no judge at all and show
how much of the verdict is real signal.

### Making the evaluation fast enough

The judge makes dozens of calls, and on a CPU-only laptop that is slow.
LM Studio loads the model with `--threads 1`, which wastes most of the CPU.
`serve_fast.bat` starts the same GGUF with all four threads on port 1235:

```bat
serve_fast.bat
```

then, in a second terminal:

```bat
set CHAT_BASE_URL=http://127.0.0.1:1235/v1
set EMBED_BASE_URL=http://127.0.0.1:1234/v1
.venv\Scripts\python.exe evaluate_rag.py
```

That is roughly a 4x speed-up (prefill ~22 tokens/s instead of ~5, decoding
~7.5 tokens/s instead of ~2.8).

Answers can also be re-scored without answering the questions again, e.g.
after editing a reference:

```bat
.venv\Scripts\python.exe evaluate_rag.py --reuse data/ragas_report_v4_chunkfix.json
```

## How the pieces fit together

| File | Role |
| --- | --- |
| `app/scraper.py` | Wikipedia → local corpus (`.txt` + `.jsonl`) |
| `app/build_dataset.py` | corpus → chat-format fine-tuning dataset (optional path) |
| `app/document_loader.py` | loads a file or a folder, splits into chunks, keeps the article title as metadata |
| `app/vector_store.py` | embedding client + FAISS store (built on top of LM Studio's OpenAI-compatible endpoint) |
| `app/rag_chain.py` | retrieves the top-k chunks and streams the answer from Qwen3.5-2B |
| `main.py` | the chat loop |

## Troubleshooting

- **Slow answers?** The speed of LM Studio matters more than anything in this
  code. Open the model in LM Studio → *Model Settings* → *Load model*:
  - **Threads**: set it to the number of CPU threads your machine has
    (e.g. 4). LM Studio sometimes starts the server with `--threads 1`,
    which makes generation roughly four times slower than it needs to be.
  - **GPU offload**: if your machine has a supported GPU, move layers onto it
    (`--n-gpu-layers` above 0). On an AMD laptop with an integrated Radeon
    GPU, enabling the Vulkan backend is the single biggest speed-up.
  With CPU-only inference a 2B model produces roughly 3 tokens/second, so a
  short answer takes a minute or two. Answers are streamed, so you can read
  them as they arrive, and the FAISS index is cached so the slow part
  (embedding the corpus) only happens once.
- **Empty answers?** Qwen3.5 is a reasoning model. `app/rag_chain.py` sends
  `reasoning_effort: "none"` so the tokens go into the answer instead of
  hidden "thinking". Keep that parameter — without it every token is spent on
  reasoning and the answer comes back empty.
- **"I don't know." for everything?** The question is probably outside the
  corpus. The articles cover phenomena, not general knowledge — that is the
  point of grounding the model.
- **Connection errors?** Check that the LM Studio server is running and that
  the port in `.env` matches it. If LM Studio has server authentication
  enabled, put its token in `OPENAI_API_KEY`.

## Evaluation results

`evaluate_rag.py` writes `data/ragas_report.json`, which contains the mean
scores, the per-question scores, every answer and every retrieved chunk.
The table below is filled in from that file after a run.

The two lexical numbers are included on purpose: they need no judge model, so
they show how much of the LLM judge's verdict is real signal and how much is
a 2B model being agreeable.

### What the first run uncovered

The first evaluation failed one question badly (*"What was the Skyquake in
New York in 1993?"*: faithfulness 0.00, answer relevancy 0.00). The cause
was in the chunker, not in the model:

```
context 0: A skyquake is a phenomenon where a loud sound is reported ...   <- no title
context 1: # Skyquake                                                    <- title only, no text
context 2: Bell Island Boom | On Sunday, April 2, 1978, a huge bang ...  <- wrong article
```

`RecursiveCharacterTextSplitter` cuts on blank lines, so the `# Title` line
of an article ended up alone in a chunk of its own. That chunk carries no
information but matches every query that mentions the topic, and it pushed
the real text out of the top-3.

`app/document_loader.py` now puts the title back on top of every chunk and
drops the title-only chunks (646 chunks instead of 657).
