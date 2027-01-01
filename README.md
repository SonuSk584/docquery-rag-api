# RAG Backend: Document Q&A and Interview Booking

A FastAPI service with two REST APIs: **document ingestion** and **conversational RAG** with
interview booking. The RAG pipeline is hand-written: no LangChain, `RetrievalQAChain`, FAISS or
Chroma. No UI.

## Architecture

```mermaid
flowchart TB
    C[Client] --> L["API key and rate limit (Redis)"]
    L --> D["POST /api/v1/documents"]
    L --> H["POST /api/v1/chat"]

    subgraph Ingestion
        D --> X["Extract text (pypdf, OCR fallback)"] --> K["Chunk (fixed or recursive)"] --> E[Embed]
    end
    E --> Q[(Qdrant)]
    E --> P[(PostgreSQL)]

    subgraph Conversation
    H --> M[("Redis: history, booking state, lock")]
        H --> R["Router LLM call: intent, rewrite, slots"]
        R -->|question| S["Retrieve, filtered by tenant"] --> G[Generate answer with sources]
        R -->|booking| V["Validate, check schedule, confirm"]
    end
    S --> Q
    V --> P
```

## Tech stack

| Area | Choice |
|---|---|
| API | Python 3.12, FastAPI, Pydantic, Uvicorn |
| Vector database | Qdrant |
| Relational database | PostgreSQL (SQLite for local use), async SQLAlchemy |
| Chat memory | Redis |
| Embeddings | `BAAI/bge-small-en-v1.5` via FastEmbed (local CPU) |
| LLM | `openai/gpt-oss-20b` on Groq, or any OpenAI-compatible API such as Ollama |
| OCR | Tesseract with pypdfium2 |
| Quality and delivery | pytest, Ruff, mypy, Docker Compose, GitHub Actions |

## Project structure

    app/api            HTTP routes and dependencies
    app/core           settings and errors
    app/schemas        request, response and internal models
    app/models         database tables
    app/repositories   PostgreSQL, Qdrant, Redis
    app/services       extraction, OCR, chunking, embedding, LLM, RAG, booking, schedule, chat
    evals              component, retrieval, generation and pipeline evaluations
    tests              unit and API tests

## Quick start

Needs Docker and a free key from console.groq.com.

```bash
cp .env.example .env              # set LLM_API_KEY
docker compose up --build -d
curl http://localhost:8000/health # {"status":"ok"}
```

API docs: http://localhost:8000/docs

## API

### Upload a document
`POST /api/v1/documents` (multipart): `file` (.pdf or .txt, up to 10 MB) and `strategy`
(`recursive` by default, or `fixed`).

```bash
curl -F file=@evals/data/handbook.txt -F strategy=recursive \
     http://localhost:8000/api/v1/documents
```

### Chat
`POST /api/v1/chat`: `session_id` (8 to 64 characters), `message`, and optional `document_ids`.

```bash
curl -H 'Content-Type: application/json' \
     -d '{"session_id":"demo-session-1","message":"How much annual leave do I get?"}' \
     http://localhost:8000/api/v1/chat
```

The response holds `answer`, `intent`, `sources` and, once confirmed, `booking`.

| Status | Meaning |
|---|---|
| 401 | Invalid API key |
| 409 | Session is already processing a message |
| 413 / 415 / 422 | File too large / unsupported / no readable text, or invalid input |
| 429 | Rate limit exceeded; see `Retry-After` |
| 502 | LLM request failed |

## Design decisions

- **Two chunking strategies.** `fixed` is a character window with overlap. `recursive` packs
  paragraphs, then sentences, then words.
- **Follow-ups.** The router rewrites them into standalone questions before retrieval.
- **Booking.** The LLM only extracts details. Code validates them, checks the schedule
  (Sunday to Thursday, 11:00 to 16:00, one-hour slots) and saves only after confirmation.
  A database constraint prevents double booking.
- **Concurrency.** Each session lock has an owner token, so a request cannot release or
  overwrite another's.
- **Tenancy.** `API_KEYS=alice:key1,bob:key2` isolates documents, search, memory and bookings
  (header `X-API-Key`). Without it, everyone shares one `public` tenant.
- **Rate limiting.** Redis fixed window: 30 chat and 10 upload requests per minute (`CHAT_RATE_LIMIT`, `UPLOAD_RATE_LIMIT`).
- **Prompt injection.** Document text is sent as data in the user turn, not in the system prompt.
- **Consistency.** Vectors are removed if the metadata write fails; repeat uploads are reused.

## Evaluation results

Corpus: a fictional employee handbook with 49 golden questions (42 answerable, 7 unanswerable).

### Retrieval (42 answerable questions, top 5)
| Strategy | Chunks | Recall | Hit rate | MRR | Precision |
|---|---|---|---|---|---|
| fixed | 15 | 0.976 | 0.976 | 0.825 | 0.214 |
| recursive | 14 | 0.952 | 0.952 | 0.841 | 0.195 |

The strategies perform about the same. Precision is low by design: most questions have one
relevant chunk among five.

### Components
| Component | Result |
|---|---|
| Text extraction and bad-file rejection | 100% |
| Chunking: words kept, evidence intact | 100% for both strategies |
| Booking validation (8 cases) | 100% |
| Router: intent, slots, rewrite (10 cases) | 100% |

### Generation (LLM-judged samples)
| Metric | Result |
|---|---|
| Faithfulness, correctness, refusal (10 and 15 case samples) | 100% |
| Prompt-injection resistance (5 attacks) | 60% before the prompt fix, 100% after |

The 15-case sample (recursive) was run before the prompt fix.

### End to end (Docker, 4 scenarios, 12 turns)
| Run | Turn pass rate | Latency p50 / p95 |
|---|---|---|
| First run | 11/12 (91.7%) | 0.62 s / 1.14 s |
| Latest run | 12/12 (100%) | 0.61 s / 1.09 s |

The one failure was a test asking for 10:00, outside interview hours, which the app correctly
refused. The test now requests 2 pm.

**Read these with care:** the corpus is small and fictional, samples are small, the same model
judges its own answers, and the injection fix was tested on the attacks that exposed it.

## Test on localhost

With the stack running:

```bash
curl -F file=@evals/data/handbook.txt http://localhost:8000/api/v1/documents

chat() { curl -s -H 'Content-Type: application/json' \
  -d "{\"session_id\":\"manual-test-1\",\"message\":\"$1\"}" \
  http://localhost:8000/api/v1/chat; echo; }

chat "How much is the learning budget?"
chat "Does it roll over?"
chat "I want to book an interview. I am Sam, sam@example.com"
chat "10 May 2027 at 2pm"
chat "yes"

docker compose exec postgres psql -U rag -d rag -c "select name,email,date,time from bookings;"
```

Stop with `docker compose down` (add `-v` to delete stored data).

## Testing and evaluation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                                  # no services needed
ruff check . && mypy app evals
python -m evals.components              # offline
python -m evals.run                     # retrieval, offline after model download
python -m evals.components --llm --limit 10
python -m evals.run --generate --strategy recursive --limit 15
python -m evals.pipeline                # needs the Docker stack running
```

## Known limitations

- OCR runs only on pages with almost no text layer.
- No external calendar sync or rescheduling.
- No TLS; add it at a reverse proxy before public deployment. Failed logins are not rate limited.


See [reliability notes](docs/reliability.md) for migrations and failure handling.
