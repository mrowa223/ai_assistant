# Support Assistant: Tool-Calling Agent + RAG Backend

A customer-support assistant built with Python and FastAPI. It answers questions from a knowledge base (RAG over pgvector), calls tools (subscription, payment history, support tickets), routes requests with LangGraph, streams answers over SSE and traces every request in Langfuse.

Personal project, 2026.

## Features

- **RAG** over markdown documents: chunks of 1000 characters with 100 overlap, 768-dimension embeddings with separate document and query task types, cosine search in pgvector (HNSW index), top-3 results.
- **Structured answers** validated with Pydantic; the assistant refuses explicitly when retrieval finds no relevant source.
- **Tool-calling agent** (LangChain) with knowledge search, subscription and payment-history lookups and support-ticket creation; conversation memory keyed by thread ID.
- **LangGraph workflow** that classifies each request and routes it to knowledge search or billing before answer generation.
- **Streaming** endpoint over Server-Sent Events.
- **Observability** with Langfuse: one trace per request, retriever and embedding spans, thread-to-session mapping, LLM-as-a-judge evaluators on live traces.

## Stack

Python, FastAPI, LangChain, LangGraph, PostgreSQL + pgvector, SQLAlchemy 2.0, Alembic, Gemini (chat and embeddings), Langfuse.

## API

| Method | Path | Description |
|---|---|---|
| POST | `/ask` | Answer a question from the knowledge base (structured response) |
| POST | `/ask/stream` | Same, streamed over SSE |
| POST | `/agent` | Tool-calling agent with conversation memory |
| POST | `/workflow` | LangGraph workflow (classify, then knowledge search or billing) |

Interactive docs are available at `/docs` once the app is running.

## Project structure

```
app/
  ai/          LLM, embeddings, agent, LangGraph workflow, prompts
  api/         FastAPI routers
  db/          SQLAlchemy models and sessions
  repositories/  chunks and support tickets
  services/    chat, knowledge search, billing
  schemas/     request and response models
  observability.py   Langfuse setup and tracing helpers
alembic/       database migrations
data/docs/     knowledge-base documents (markdown)
scripts/index_documents.py   chunking, embedding and indexing
```

## Getting started

1. Start PostgreSQL with pgvector:

   ```bash
   docker compose up -d
   ```

2. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root:

   ```env
   CHAT_MODEL_API_KEY=your-gemini-api-key
   DATABASE_URL=postgresql+psycopg://course:course@127.0.0.1:55432/ai_course

   # optional: Langfuse tracing
   LANGFUSE_PUBLIC_KEY=
   LANGFUSE_SECRET_KEY=
   LANGFUSE_HOST=https://cloud.langfuse.com
   ```

   Other settings (`CHAT_MODEL`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS`, `MAX_DISTANCE`) have defaults in `app/config.py`.

4. Apply migrations and index the documents:

   ```bash
   alembic upgrade head
   python -m scripts.index_documents
   ```

5. Run the app:

   ```bash
   uvicorn app.main:app --reload
   ```

6. Try it:

   ```bash
   curl -X POST http://127.0.0.1:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "Как отменить подписку?"}'
   ```

## Notes

- The demo knowledge base in `data/docs/` is synthetic and written in Russian; the billing service returns demo data.
- Secrets are read from `.env`, which is git-ignored.
