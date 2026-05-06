# AI Agents Platform

A modular, production-style **AI Agents Platform** that unifies two distinct
agents behind one FastAPI backend:

1. **Web Search Agent** — answers natural-language questions using live web
   search (Tavily) plus an LLM synthesiser that grounds every answer in the
   retrieved sources.
2. **PDF RAG Agent** — ingests PDFs, chunks and embeds them, persists vectors
   in FAISS, and answers questions or summarises documents using a strict
   retrieval-augmented prompt that prevents hallucinations.

The codebase is structured for clarity, testability, and easy extension —
not as tutorial code.

---

## Table of Contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Agent Workflows](#agent-workflows)
4. [Tech Stack](#tech-stack)
5. [Folder Structure](#folder-structure)
6. [Setup](#setup)
7. [Environment Variables](#environment-variables)
8. [Running Locally](#running-locally)
9. [Running with Docker](#running-with-docker)
10. [API Reference](#api-reference)
11. [Real curl Examples](#real-curl-examples)
12. [Example Outputs](#example-outputs)
13. [How I Tested It](#how-i-tested-it)
14. [Testing](#testing)
15. [Design Decisions](#design-decisions)
16. [Tradeoffs](#tradeoffs)
17. [Known Limitations](#known-limitations)
18. [Future Improvements](#future-improvements)

---

## Features

**Web Search Agent**
- Natural-language → live web search via Tavily (advanced depth)
- Structured `answer` / `summary` / `sources[]` response
- Inline `[n]` citations to retrieved sources
- Strict grounding prompt to suppress hallucinations
- Resilient: timeouts, exponential-backoff retries, graceful empty-result handling
- Per-IP rate limiting to protect quota

**PDF RAG Agent**
- PDF upload with content-length pre-check, magic-header validation, and size limits
- Two-stage extractor: `pdfplumber` → `PyPDF2` fallback
- **Sentence-aware chunking with overlap** (sentence-boundary respecting; not embedding-similarity-based "semantic" chunking)
- `sentence-transformers` embeddings, L2-normalised
- **Persistent** FAISS index with JSON metadata sidecar
- **Content-hash deduplication** — re-uploading the same PDF returns the existing `document_id`
- Retrieval with optional `document_id` filter
- Grounded RAG QA with refusal when context is insufficient
- **Post-hoc citation verification** — flags invalid or low-similarity citations
- Document summarisation via even-sample chunk selection
- Document listing & deletion endpoints

**Platform**
- Provider-agnostic LLM client (OpenAI **and** Anthropic Claude)
- Centralised typed config (`pydantic-settings`)
- **Lifespan startup hook** with runtime validation of API keys + disk dirs
- **Request-ID middleware** with propagation to logs and response headers
- **Structured JSON logging** (`LOG_FORMAT=json`) or human-readable text
- **Expanded `/health`** with dependency checks and live stats
- Centralised exception handling with stable `error_code` strings
- **Lightweight per-IP rate limiting** on `/search`, `/ask`, `/upload-pdf`
- Comprehensive unit + API tests (no real network calls required)
- **Docker + docker-compose** for one-command local bring-up

---

## Architecture

```
                      ┌──────────────────────────┐
                      │        FastAPI App        │
                      │  RequestID │ Routes │ DI  │
                      └────────────┬─────────────┘
                                   │
                ┌──────────────────┴──────────────────┐
                │                                     │
        ┌───────▼────────┐                  ┌─────────▼────────┐
        │ SearchService  │                  │   RAGService     │
        └───────┬────────┘                  └─────────┬────────┘
                │                                     │
        ┌───────▼────────┐         ┌──────────────────┴──────────────────┐
        │ WebSearchAgent │         │ Ingestor → Chunker → Embedder → VS  │
        │  Tavily client │         │ Retriever → RAGAgent → CitationVer. │
        │  Synthesizer   │         │                       Summarizer    │
        └───────┬────────┘         └──────────────────┬──────────────────┘
                │                                     │
                └─────────────────┬───────────────────┘
                                  │
                         ┌────────▼─────────┐
                         │    LLM Client    │
                         │ OpenAI/Anthropic │
                         └──────────────────┘
```

Layers:
- **API** — FastAPI routes, Pydantic schemas, exception handlers, DI providers, RequestID middleware, rate-limit dependencies.
- **Services** — orchestrate one user-facing operation each.
- **Agents** — domain logic for web search and PDF RAG.
- **Infrastructure** — embeddings, vector store, LLM clients, citation verifier, runtime checks, utilities.

The dependency direction is one-way: API → services → agents → infrastructure.

---

## Agent Workflows

### Web Search Agent

```
User query
   │
   ▼ rate-limit check (per IP)
   ▼ SearchService.search()
   ▼ TavilySearchClient (advanced depth, retries, timeout)
   │  → list[SearchResult]
   ▼ AnswerSynthesizer.synthesize()
   │  builds [n]-numbered prompt → LLM
   ▼ WebSearchAnswer { answer, summary, sources[] }
```

### PDF RAG Agent

Ingestion pipeline:

```
upload (multipart/form-data)
   │
   ▼ rate-limit + content-length pre-check
   ▼ validate_pdf_bytes  (size + magic header)
   ▼ SHA-256 dedup       (return existing document if seen before)
   ▼ persist_pdf         (uuid filename, sandboxed dir)
   ▼ PDFIngestor         (pdfplumber → PyPDF2 fallback)
   ▼ clean_pdf_text      (NFKC, hyphen joins, whitespace)
   ▼ Chunker             (sentence-aware with overlap)
   ▼ Embedder            (L2-normalised vectors)
   ▼ FAISSVectorStore    (IndexFlatIP + JSON sidecar, persisted)
```

Question answering:

```
query → Retriever.retrieve(query, document_id?) → top_k SearchHit[]
      → RAG_QA prompt (numbered context + strict refusal rule)
      → LLM → grounded answer
      → CitationVerifier (parse [n], verify range + cosine similarity)
      → response { answer, sources[], citation_check }
```

---

## Tech Stack

| Layer            | Tech                                    |
|------------------|-----------------------------------------|
| API              | FastAPI (lifespan), Uvicorn, Pydantic v2 |
| LLM              | OpenAI SDK, Anthropic SDK (provider-agnostic) |
| Web search       | Tavily Python SDK                       |
| PDF extraction   | pdfplumber (primary), PyPDF2 (fallback) |
| Embeddings       | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector store     | FAISS (IndexFlatIP) + JSON metadata     |
| Resilience       | tenacity (exponential backoff), in-process rate limiter |
| Config           | pydantic-settings + python-dotenv       |
| Container        | Multi-stage Dockerfile, docker-compose  |
| Tests            | pytest, FastAPI TestClient              |

---

## Folder Structure

```
.
├── agent/
│   ├── embeddings/        # Sentence-transformer wrapper (singleton)
│   ├── llm/               # Provider-agnostic LLM client + prompt templates
│   ├── pdf_rag/           # PDF ingestion, chunking, RAG agent, summariser
│   ├── retrieval/         # Embedder + vector-store retriever
│   └── web_search/        # Tavily client, synthesiser, web search agent
├── api/
│   ├── routes/            # /search, /upload-pdf, /ask, /summarize, /health
│   ├── middleware.py      # Request-ID middleware
│   ├── schemas.py         # Pydantic request/response models
│   ├── exceptions.py      # Centralised error handlers
│   └── dependencies.py    # FastAPI DI providers + rate limiters
├── services/              # SearchService, RAGService (orchestration)
├── vectorstore/           # VectorStore interface + FAISS implementation
├── utils/                 # logger, text_cleaner, pdf_utils, runtime,
│                          # rate_limit, citation
├── tests/                 # Unit + API tests (no network required)
├── uploads/               # Persisted PDF uploads (gitignored, mounted in Docker)
├── data/                  # FAISS index + metadata sidecar (gitignored, mounted in Docker)
├── main.py                # FastAPI app factory + lifespan
├── config.py              # Centralised typed settings
├── Dockerfile             # Multi-stage production image
├── docker-compose.yml     # One-command local bring-up
├── .dockerignore
├── requirements.txt
├── README.md
├── .env.example
└── .gitignore
```

---

## Setup

```bash
# 1. Clone and enter the repo
git clone <repo-url> ai-agents-platform
cd ai-agents-platform

# 2. Create a virtual environment (Python 3.10+)
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
.venv\Scripts\activate             # Windows PowerShell

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and add OPENAI_API_KEY (or ANTHROPIC_API_KEY) and TAVILY_API_KEY
```

---

## Environment Variables

See `.env.example` for the full list. The most important:

| Variable                          | Purpose                                                       |
|-----------------------------------|---------------------------------------------------------------|
| `LLM_PROVIDER`                    | `openai` or `anthropic`                                       |
| `LLM_MODEL`                       | Model name (e.g. `gpt-4o-mini`, `claude-sonnet-4-6`)          |
| `OPENAI_API_KEY`                  | Required if provider is OpenAI                                |
| `ANTHROPIC_API_KEY`               | Required if provider is Anthropic                             |
| `TAVILY_API_KEY`                  | Required for web search                                       |
| `EMBEDDING_MODEL`                 | Sentence-transformer model name                               |
| `EMBEDDING_DIM`                   | Must match the model's dimension (384 for `all-MiniLM-L6-v2`) |
| `VECTOR_STORE_DIR`                | Disk path for FAISS index + metadata                          |
| `CHUNK_SIZE` / `CHUNK_OVERLAP`    | Chunking parameters (chars)                                   |
| `MAX_PDF_SIZE_MB`                 | Reject uploads exceeding this size                            |
| `LOG_FORMAT`                      | `text` (dev) or `json` (production)                           |
| `CITATION_THRESHOLD`              | Cosine threshold below which citations are flagged            |
| `RATE_LIMIT_*_PER_MINUTE`         | Per-IP rate limits for search / ask / upload                  |
| `RATE_LIMIT_ENABLED`              | Master toggle for rate limiting                               |
| `STRICT_STARTUP_CHECKS`           | Abort startup if disk dirs are not writable                   |

---

## Running Locally

```bash
# Development server with auto-reload
python main.py

# Or directly:
uvicorn main:app --reload --port 8000
```

Open the auto-generated API docs at `http://localhost:8000/docs`.

---

## Running with Docker

A multi-stage Dockerfile and a docker-compose file are provided. Volumes
mount `./uploads` and `./data` so persisted PDFs and the FAISS index
survive container restarts.

```bash
# 1. Configure .env (Docker compose loads it via env_file)
cp .env.example .env

# 2. Build & start
docker compose up --build

# 3. The API is available at:
#    http://localhost:8000/docs
#    http://localhost:8000/health

# 4. Tear down
docker compose down
```

The image runs as a non-root user, ships JSON logs by default
(`LOG_FORMAT=json`), and includes a Docker `HEALTHCHECK` that hits `/health`.

---

## API Reference

### `GET /health`
Expanded health probe — returns app metadata, dependency checks, and live
counts of indexed documents/chunks.

```json
{
  "status": "ok",
  "app_name": "AI Agents Platform",
  "environment": "development",
  "version": "1.1.0",
  "llm_provider": "openai",
  "vector_store": "faiss",
  "checks": [
    { "name": "llm",          "ok": true,  "detail": "" },
    { "name": "search",       "ok": true,  "detail": "" },
    { "name": "vector_store", "ok": true,  "detail": "/app/data/vector_store" },
    { "name": "uploads",      "ok": true,  "detail": "/app/uploads" }
  ],
  "stats": { "documents": 2, "chunks": 47 }
}
```
- Returns `503` when any critical check (vector_store / uploads) fails.
- Returns `status="degraded"` when soft checks (LLM/search keys) fail but disk is fine.

### `POST /search`
**Request**
```json
{ "query": "latest macbook specs", "max_results": 5 }
```
**Response** — `answer`, `summary`, `sources[]` with inline `[n]` citations.

### `POST /upload-pdf`
Multipart form upload. Returns `document_id`, `chunk_count`, and a
`deduplicated` flag set to `true` when an identical PDF (by SHA-256) was
already indexed.

### `POST /ask`
**Request**
```json
{ "query": "What is the main conclusion?", "document_id": "9f6c…", "top_k": 5 }
```
**Response** — `answer`, `sources[]`, plus a `citation_check` block:
```json
"citation_check": {
  "cited_indices": [1, 2, 4],
  "invalid_indices": [],
  "low_confidence_indices": [4],
  "similarities": { "1": 0.81, "2": 0.74, "4": 0.21 }
}
```

### `POST /summarize`
```json
{ "document_id": "9f6c…" }
```

### `GET /documents` / `DELETE /documents/{document_id}`
List and remove indexed documents.

All response bodies include an `X-Request-ID` header (echoed if you sent
one, otherwise generated as a UUID4 hex).

---

## Real curl Examples

```bash
# Health
curl -s http://localhost:8000/health | jq

# Web search
curl -s -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "what was announced at the latest Apple event"}' | jq

# Upload a PDF
curl -s -X POST http://localhost:8000/upload-pdf \
  -F "file=@./samples/whitepaper.pdf" | jq

# Ask, scoped to a single document
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What does section 3.2 conclude?", "document_id": "9f6c…", "top_k": 5}' | jq

# Summarise
curl -s -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"document_id": "9f6c…"}' | jq

# Custom request ID for tracing across logs
curl -s -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: my-trace-id-123" \
  -d '{"query": "testing tracing"}' | jq
```

---

## Example Outputs

> _Illustrative shapes — exact text depends on the live LLM/search response._

**Search**
```
Q: Who founded OpenAI and when?
A: OpenAI was founded in December 2015 by Sam Altman, Elon Musk, Greg Brockman,
   Ilya Sutskever, John Schulman, and Wojciech Zaremba [1][2].

Sources:
  [1] https://en.wikipedia.org/wiki/OpenAI
  [2] https://openai.com/our-structure
```

**RAG**
```
Q: What does section 3.2 propose?
A: Section 3.2 proposes a two-stage retrieval pipeline that first prunes
   candidates by BM25 then re-ranks with a cross-encoder [2][4].

Sources:
  [1] doc:8 (score=0.81) "...two-stage retrieval pipeline..."
  [2] doc:9 (score=0.78) "...cross-encoder re-ranker..."

Citation check:
  cited=[2,4], invalid=[], low_confidence=[]
```

---

## How I Tested It

For an interview review, here is exactly what I exercise locally before
submitting:

1. **Static checks** — `pytest -v` (33 tests, no network required).
2. **Boot the app** — `python main.py`, verify the startup banner shows
   `check_ok` lines for `llm`, `search`, `vector_store`, `uploads`.
3. **Health probe** — `curl :8000/health` and confirm `status: "ok"` plus
   non-zero `stats` after a few uploads.
4. **Web search** — three queries: a recent news topic, a factual
   recall question, and a deliberately obscure query (verify graceful
   "no relevant results" path).
5. **PDF ingestion** —
   - Upload a normal whitepaper (~10 pages); confirm `chunk_count > 0`.
   - Upload it again; confirm `deduplicated: true` and same `document_id`.
   - Upload a renamed-text-file-as-`.pdf`; confirm 400 + `invalid_pdf` error code.
   - Upload an oversized file via `Content-Length` header; confirm 413 before the body is buffered.
6. **RAG QA** —
   - Ask a question whose answer is in the doc; confirm citations land in valid range and `low_confidence_indices` is empty.
   - Ask an off-topic question; confirm the refusal response.
   - Ask while filtering by `document_id`; confirm sources only come from that doc.
7. **Summarise** — confirm sections (`Overview` / `Key points` / `Conclusion`).
8. **Tracing** — send `X-Request-ID: trace-foo` and grep server logs for
   `rid=trace-foo`.
9. **Rate limit** — drop `RATE_LIMIT_SEARCH_PER_MINUTE=3` and confirm the
   4th call returns `429` with a `Retry-After` header.
10. **Persistence** — restart the server; confirm previously uploaded
    documents are still listed at `/documents` and answerable via `/ask`.

---

## Testing

```bash
pytest -v
```

Tests do not hit any real external service:
- `FakeEmbedder` produces deterministic vectors without downloading a model.
- `FakeLLMClient` returns a parseable response.
- `FakeSearchClient` injects synthetic search results.
- A temporary directory is used for the FAISS index and uploads.

Coverage areas:
- `tests/test_text_cleaner.py` — normalisation, hyphen joining, snippet truncation
- `tests/test_chunker.py` — chunking, overlap, hard splits, indices
- `tests/test_pdf_utils.py` — magic header, size limits, persistence
- `tests/test_vector_store.py` — add, search, document filter, delete, persistence round-trip
- `tests/test_retriever.py` — empty query, top-k, document filter
- `tests/test_web_search_agent.py` — empty query, no-results, prompt parsing, fallback
- `tests/test_rag_agent.py` — empty query, grounded answer, refusal, summarisation
- `tests/test_citation.py` — invalid indices, low-confidence flagging, dedup
- `tests/test_rate_limit.py` — limit enforcement, X-Forwarded-For, per-IP isolation
- `tests/test_runtime.py` — startup checks, strict-disk abort, soft warnings on missing keys
- `tests/test_dedup.py` — duplicate uploads return existing document_id
- `tests/test_health.py` — expanded `/health` shape, request-ID propagation
- `tests/test_api.py` — `/search`, `/upload-pdf` validation, `/ask`, `/documents`, request-ID header

---

## Design Decisions

- **Provider-agnostic LLM layer.** A small `LLMClient` interface lets us swap
  OpenAI ↔ Anthropic without touching agents. The factory honours
  `LLM_PROVIDER`, raising a clear error if the matching API key is missing.
- **Singletons via `lru_cache`.** Embedders, vector stores, and LLM clients
  are expensive to construct, so they are cached per-process. Tests use
  `app.dependency_overrides` to inject fakes without touching the cache.
- **Lifespan over `on_event`.** Startup runtime checks are run inside an
  `@asynccontextmanager` `lifespan` so we follow the modern FastAPI pattern
  and stash check results on `app.state` for the `/health` endpoint.
- **Request-ID propagation.** A `ContextVar` carries the active request ID
  to every logger inside the request scope. The middleware echoes it on the
  response header so clients can correlate logs without server-side changes.
- **Sentence-aware chunking.** The chunker walks sentences and packs them
  into character windows with sentence-boundary overlap. This is *not*
  embedding-similarity-based "semantic" chunking — but it preserves
  meaning without the cost of a tokeniser or boundary-detection model.
- **L2-normalised embeddings + IndexFlatIP.** With normalised vectors, inner
  product equals cosine similarity, so we avoid a separate normalisation
  pass at search time.
- **Strict grounding prompts + citation verification.** Both prompts force
  the LLM to cite numbered context and refuse when evidence is insufficient.
  Post-hoc, the citation verifier parses `[n]` markers, validates ranges,
  and computes cosine similarity between the answer and each cited chunk —
  flagging invalid or low-confidence citations in the response.
- **Content-hash dedup.** A SHA-256 of the upload bytes is stored on every
  chunk. Re-uploads short-circuit before parsing/embedding and return the
  existing `document_id`, saving compute and avoiding duplicate retrieval hits.
- **Centralised exception handlers.** Domain errors (`InvalidPDFError`,
  `LLMError`, `SearchClientError`) map deterministically to HTTP status
  codes with stable `error_code` strings.
- **In-process rate limiter.** A simple sliding-window per-IP limiter
  protects the Tavily and LLM quotas. Disabled by default in tests.

---

## Tradeoffs

- **Flat FAISS index.** Great recall, zero tuning, but `O(N)` per query.
  Fine up to ~10⁵ vectors. For larger corpora switch to `IndexIVFFlat` or
  `IndexHNSWFlat`; the `VectorStore` interface accommodates this.
- **JSON sidecar instead of a real DB.** Easy to inspect, not safe under
  concurrent writes. Production would use SQLite or Postgres for chunk
  metadata behind the same `VectorStore` interface.
- **Process-local singletons + in-process rate limiter.** Sufficient for a
  single replica. Horizontal scaling would require externalising both
  (Redis, shared vector store).
- **No reranker.** The retriever returns raw cosine top-k. A cross-encoder
  reranker would improve answer quality at modest latency cost.
- **Synchronous embedding.** Embedding runs on the request thread. For
  large PDFs it should move to a background worker (Celery / RQ / Dramatiq).
- **Citation verification is best-effort.** It uses the same embedding
  space as retrieval; a learned NLI model would catch more subtle
  ungrounded claims.

---

## Known Limitations

- **No authentication.** Anyone with network access to the API can use it.
  Suitable only for local / private-network deployments. Add API keys or
  OAuth before exposing publicly.
- **CORS is `*` by default** — fine for local dev, dangerous in production.
- **Scanned PDFs (image-only) are rejected** with a generic error. No OCR
  fallback.
- **Encrypted PDFs** are not supported; we surface a parse error rather
  than prompting for a password.
- **Sentence splitter is English-biased** — non-Latin languages will
  chunk less cleanly.
- **In-process rate limit** is per-replica and uses client IP only;
  spoofable behind a reverse proxy that doesn't rewrite headers.
- **No virus scanning** of uploaded PDFs.

---

## Future Improvements

- Cross-encoder reranking (`bge-reranker`) before LLM synthesis.
- Background ingestion via task queue + status polling.
- Streaming LLM responses (`/search/stream`, `/ask/stream`).
- Per-document namespaces in FAISS for true isolation.
- Optional Chroma backend behind the same `VectorStore` interface.
- Query rewriting / multi-query retrieval for ambiguous questions.
- Authentication, stronger rate limiting (Redis-backed), and request
  tracing via OpenTelemetry.
- Hierarchical (map-reduce) summarisation for long documents.
- NLI-based citation verification in addition to embedding similarity.
- Prometheus metrics endpoint.
