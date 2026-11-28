# Agentic Customer Support Platform

An AI-assisted engineering portfolio project for a synthetic electronics retailer. Harbor joins a conversational support interface to an order database and a cited policy corpus. A customer can check stock, track an order, open a support ticket or confirm a return request. Every price, customer, shipment and balance-related operation is synthetic.

## System and features

Streamlit calls a FastAPI service. A LangGraph StateGraph routes each turn. SQLAlchemy reads the catalog and enforces customer scope. PostgreSQL stores business records and graph checkpoints. Sentence Transformers builds the pgvector policy index. Ollama runs Qwen locally. OpenAI is an optional provider.

```mermaid
flowchart TD
    A["Authenticated request"] --> B["Classify intent"]
    B --> C["Product or order lookup"]
    B --> D["Policy retrieval"]
    B --> E["Support ticket"]
    B --> F["Check eligibility"]
    C --> G["Database tool"]
    D --> H["Select cited passages"]
    F --> I{"Customer approval"}
    I -->|Approve| J["Recheck and submit"]
    I -->|Reject| K["Record rejection"]
```

The catalog supports product name, price and quantity lookup. Order responses include status, carrier reference and estimated delivery. Complaint tickets contain a category, sentiment, priority and summary. Human escalation and critical writes pause for confirmation. Account changes open a human review request. The conversation and ticket views are customer-specific.

## Database schema

| Tables | Role |
| --- | --- |
| customers, products | Synthetic identities and prices in USD cents |
| orders, order_items, shipments | Customer ownership, line items, delivery dates and tracking |
| support_tickets, order_requests | Classified complaints, escalation and unique refund or cancellation requests |
| conversations, completed_turns | Thread ownership and idempotent HTTP responses |
| policy_chunks | Version-controlled source IDs, text and 384-dimensional embeddings |
| Checkpointer-managed tables | Conversation snapshots, pending execution and resume state |

## Installation and Docker setup

Install Docker with Compose, Python for generating local configuration, and Ollama. From this directory, run these commands in Windows PowerShell or a Linux shell. The first build downloads Python packages and the embedding model. CPU execution is supported.

```sh
python scripts/init_env.py
ollama pull qwen3:4b
docker compose up --build -d
docker compose ps
```

On Linux use `python3` if that is the installed interpreter name. The initializer exclusively creates .env and generates two customer tokens and a database password. On subsequent starts use `docker compose up -d`. Open [Harbor Support](http://localhost:8501) and enter DEMO_TOKEN_1 from the local .env file. Open [Swagger](http://localhost:8000/docs) and use Authorize for REST calls. Customer 1 owns orders 1001–1004. Customer 2 owns 2001–2004.

The host Ollama service must accept connections from the backend container. Compose maps host.docker.internal to the host gateway. Configure Ollama's listening address and restrict inbound connections to the Docker network when needed. The database health check precedes the initialization job. The API starts after migration, seed and indexing succeed. Named volumes preserve Postgres data and the Hugging Face cache. Inspect `docker compose logs init backend` for startup failures.

```sh
docker compose run --rm init alembic upgrade head
docker compose run --rm init python -m app.manage seed
docker compose run --rm init python -m app.manage ingest
```

## Local preview without Docker

With the Python requirements installed, pull both local models and launch the API and UI together. This mode uses temporary SQLite records and a process-local checkpointer. Closing the launcher clears the preview history. Its database is separate from the persistent Compose volume.

```sh
ollama pull qwen3:4b
ollama pull nomic-embed-text
python scripts/preview.py
```

Open [the preview](http://127.0.0.1:8766) and enter DEMO_TOKEN_1 from .env. The launcher generates a new .env only when one is missing.

## Environment variables

| Variable | Purpose |
| --- | --- |
| POSTGRES_PASSWORD | Generated hex password used by Compose |
| DEMO_TOKEN_1, DEMO_TOKEN_2 | Generated bearer tokens for the two demo customers |
| DATABASE_URL | SQLAlchemy psycopg URL supplied by Compose |
| MODEL_PROVIDER | ollama (default) or openai |
| OLLAMA_BASE_URL, OLLAMA_MODEL | Model endpoint and name, default qwen3:4b |
| OPENAI_API_KEY, OPENAI_MODEL | Optional remote inference |
| EMBEDDING_PROVIDER | sentence-transformers (default) or ollama; rebuild the index after switching |
| LANGSMITH_TRACING, LANGSMITH_API_KEY | Optional external tracing, disabled by default |
| API_URL | FastAPI address used by Streamlit |

The optional Ollama embedding path uses `ollama pull nomic-embed-text`. Both embedding providers produce normalized 384-dimensional vectors in this application. Reindex the corpus before using a different provider.

## API and sample conversation

The following Python example works on Windows and Linux after installing httpx. Read the token from the generated .env when prompted. For safe client retries, retain the same request_id and thread_id.

```python
from getpass import getpass
from uuid import uuid4
import httpx

client = httpx.Client(
    base_url="http://localhost:8000/api/v1/",
    headers={"Authorization": "Bearer " + getpass("Demo token: ")},
    timeout=240,
)
thread = str(uuid4())


def chat(message):
    response = client.post(
        "chat",
        json={
            "message": message,
            "thread_id": thread,
            "request_id": str(uuid4()),
        },
    )
    response.raise_for_status()
    return response.json()


print(chat("Price and stock for product 145?")["answer"])
pending = chat("Cancel my order 1001.")["pending"][0]
print(pending)
if input("Submit this cancellation request? [y/N] ").lower() == "y":
    response = client.post(
        f"conversations/{thread}/approve",
        json={
            "interrupt_id": pending["id"],
            "request_id": str(uuid4()),
        },
    )
    response.raise_for_status()
    print(response.json()["answer"])
```

For the seeded catalog, product 145 is the Harbor Mouse at USD 24.90 with 28 units. Order 1001 is processing. A cancellation creates a submission for review. An order-specific return checks the delivery date against the fixed demo clock, 28 November 2026. For policy retrieval, ask “What does the warranty cover?” and inspect the returned source IDs.

| Method and endpoint | Result |
| --- | --- |
| POST /api/v1/chat | Answer, sources, thread and pending decisions |
| POST /api/v1/chat/stream | NDJSON progress, verified answer text and terminal result |
| GET /api/v1/conversations | Customer-owned threads |
| GET /api/v1/conversations/{thread_id} | Messages, latest sources and pending actions |
| POST /api/v1/conversations/{thread_id}/approve or /reject | Resume the exact pending interrupt |
| GET /api/v1/tickets | Customer-owned tickets |
| GET /health, GET /ready | Process liveness and initialized database readiness |

## Testing and evaluation

```sh
docker compose run --rm backend python -m pytest -m "not postgres and not live" -q
docker compose run --rm backend python -m evaluation.run --mode live --output /tmp/live.json
```

To retain a new report on the host, run `docker compose exec backend python -m evaluation.run --mode live --output /tmp/live.json`, then `docker compose cp backend:/tmp/live.json evaluation/local-live.json`. Use `--mode fake` for deterministic routing with the same retrieval engine. Each evaluation uses a fresh disposable SQLite fixture with exact vector scoring and the same graph and repository code. The opt-in postgres test runs against a migrated disposable pgvector database using TEST_DATABASE_URL. The CI workflow provisions that database. Set RUN_LIVE=1 to enable the Ollama integration test.

The recorded Qwen run completed **48 of 55** scenarios, with **6/6** approval checks and **4/10** expected citations. The deterministic planner completed **53 of 55**. See [validation results and failed cases](docs/validation.md) for metric definitions and deployment checks.

The checked-in scenarios cover catalog, stock, scoped orders, eligibility, approvals, tickets, escalation and policy questions. Result JSON includes every answer or error. Tool selection measures the executed tool. Native-call metrics separately count model requests and accepted calls. Citation and groundedness use the annotated section, a reference substring and verbatim supporting evidence. Recall@3 measures the annotated section in the top three. These narrow checks do not establish general model quality.

## Security and limitations

The backend constructs identity from a bearer token, binds SQL parameters, checks conversation ownership, and revalidates each critical action after approval. Database constraints and replay keys protect repeated writes. The policy node can select trusted excerpts only. Logs omit conversation text and credentials. The checked-in example configuration has empty credential fields. Deployment ports bind to loopback.

The app supports English single-task turns and a small fixed catalog of six products. Contextual follow-ups reuse the last selected order or product. The demo opens human-review tickets without contacting a live representative. Transactions submit simulated requests. Operators do not directly change accounts or execute payments. There is no supplier integration, SSO, multilingual evaluation, rate limiting or SLA guarantee.

## Further reading

Read [Architecture](docs/architecture.md) for data flow and failure recovery, [Learning guide](docs/learning-guide.md) for a source walkthrough, and [Validation](docs/validation.md) for measured results and environment-specific limitations. Useful next improvements are broader multi-turn evaluations, operator role separation, and monitoring latency under load.


