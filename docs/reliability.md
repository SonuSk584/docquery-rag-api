# Reliability notes

- **Migrations:** Alembic. The Docker image runs `alembic upgrade head` on start; run it yourself
  for local runs. Databases from earlier versions are upgraded in place.
- **Consistency:** uploads move through `processing`, `ready` or `failed`. Only `ready`
  documents are used in answers. Failed uploads can be re-sent; abandoned ones are cleaned up
  at startup after 10 minutes. This is compensation, not a distributed transaction.
- **Bookings:** a unique database constraint on date and time settles concurrent requests.
- **Errors:** unavailable Redis, database, Qdrant or embedding model returns 503; LLM failure 502.
- **Prompt injection:** document text stays out of the system prompt and obvious instruction
  sentences are removed. This is heuristic and does not make injection impossible.
- **Integration tests:** `INTEGRATION=1 pytest tests/integration` with the services running.
