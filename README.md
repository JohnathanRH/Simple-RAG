# Local RAG demo

Start the LM Studio server at `http://127.0.0.1:1234` and load both a chat model
and an embedding model. The chat model cannot be used to generate embeddings.

Copy `.env.example` to `.env` if you do not already have one. Set `CHAT_MODEL`
and `EMBEDDING_MODEL` to the exact model IDs available in LM Studio, and set
`OPENAI_API_KEY` to your server token if authentication is enabled. Both clients
use these settings; an OpenAI cloud key is not required for the local server.

Install `requirements.txt` in your virtual environment, then run `main.py` from
the project root.
