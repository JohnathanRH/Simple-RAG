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
