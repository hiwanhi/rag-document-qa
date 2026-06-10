# RAG Document Q&A — Production-Ready Retrieval-Augmented Generation

Ask questions about your own documents and get **grounded, source-cited answers** —
not hallucinations. Built to run reliably in production: cost controls, embedding
cache, retry/backoff, a clean HTTP API, and a CLI.

> Drop in your PDFs / Markdown / text files, ingest once, then query via CLI or REST.

---

## Why this exists (the problem)

Plugging an LLM straight into a chatbot gives you two production headaches:

1. **Hallucinations** — the model confidently invents answers not in your data.
2. **Runaway API cost** — re-embedding the same docs and stuffing huge prompts.

This project solves both:

- **Grounding**: answers are generated *only* from retrieved document chunks, with
  source citations; if the answer isn't in the docs, it says so.
- **Cost control**: persistent embedding cache (no repeat charges), a hard token
  budget gate, and context-length capping per request.

## Tech

- **Python 3.11+**
- **OpenAI** embeddings (`text-embedding-3-small`) + chat (`gpt-4o-mini`)
- **NumPy** cosine-similarity vector store (zero-infra; swappable for pgvector/Qdrant)
- **FastAPI + Uvicorn** for the HTTP API
- Works with any **OpenAI-compatible gateway** via `OPENAI_BASE_URL`

## Architecture

```
documents ──► ingest (chunk + embed) ──► local vector store (.npz + meta.json)
                                              │
question ──► embed ──► similarity search ──► top-k chunks
                                              │
                         prompt (context + question) ──► LLM ──► grounded answer + sources
```

Clean separation of concerns:

| File | Responsibility |
|------|----------------|
| `src/config.py` | Env-driven settings (no hard-coded values) |
| `src/llm.py` | OpenAI wrapper: retry, cost tracking, embedding cache |
| `src/vector_store.py` | Local vector store: add / search / save / load |
| `src/ingest.py` | Read files, chunk, embed, persist index |
| `src/query.py` | Retrieve + build grounded prompt + answer |
| `app.py` | CLI (`ingest` / `ask` / `chat`) |
| `api.py` | FastAPI service (`/ask`, `/health`) |

## Quick start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Configure
cp .env.example .env        # then put your OPENAI_API_KEY in .env

# 3. Build the index from the sample docs
python app.py ingest sample_docs

# 4. Ask a question
python app.py ask "What is the refund policy after 14 days?"

# 5. Or chat interactively
python app.py chat
```

### Run as an API

```bash
uvicorn api:app --reload
```

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which plans include SSO?"}'
```

Example response:

```json
{
  "question": "Which plans include SSO?",
  "answer": "The Business plan includes SSO. [Source: company_faq.md]",
  "sources": [{"source": "sample_docs/company_faq.md", "chunk_index": 0, "score": 0.62}],
  "tokens_used": {"total_tokens": 1234}
}
```

## Configuration

All behavior is controlled via `.env` (see `.env.example`):

| Variable | Default | Purpose |
|----------|---------|---------|
| `CHAT_MODEL` | `gpt-4o-mini` | Answer generation model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Document chunking |
| `TOP_K` | `4` | Chunks retrieved per query |
| `MAX_CONTEXT_CHARS` | `6000` | Caps context size (cost control) |
| `TOKEN_BUDGET` | `200000` | Hard stop to prevent surprise bills |

## Production notes

- **Swap the vector store**: the `VectorStore` interface is isolated, so moving to
  pgvector / Qdrant for large corpora is a localized change.
- **Caching**: embeddings are cached by content hash, so re-ingesting unchanged
  docs costs nothing.
- **Resilience**: transient rate-limit / timeout errors are retried with
  exponential backoff; non-retryable errors surface clear messages.

## License

MIT — free to use and adapt.
