# Architecture

Harbor is a synthetic electronics retailer. Each HTTP turn runs a single state graph. Order eligibility, customer ownership, request deduplication and money formatting live in Python or SQL. Model output selects a route and proposes lookup arguments.

## State and identity

FastAPI maps a high-entropy demo bearer token to a customer ID. The API constructs a Context containing that ID, the repository, the provider and per-run telemetry. The model sees the customer's current question and the definitions of permitted lookup tools. It never receives a token, database connection or a writable SQL interface.

MessagesState merges message updates using LangGraph's message reducer. Graph nodes replace the compact plan, current evidence and response on each turn. The last selected product and order support short follow-ups. Only user messages and final assistant responses appear in the UI. Graph history includes the internal tool-call message and its matching ToolMessage.

## Concurrency and failure recovery

The conversations table assigns a thread to one customer. Every history read, turn and approval checks that owner. PostgreSQL serializes turns with a row lock on the conversation. A replay ledger keys responses by thread and request UUID. A fingerprint rejects a reused UUID with a changed body. Reusing the original IDs after a network failure allows the client to recover a committed response. A latest-turn fingerprint handles the gap between a checkpoint and the response ledger. A decision includes the exact pending interrupt ID.

Before submission, a separate repository transaction locks the target order and rechecks ownership and eligibility. A unique constraint on order and request kind permits one submitted return or cancellation per order. Ticket creation is keyed by the operation. Interrupting and resuming a node can run its initial code twice, so the write follows the interrupt. PostgreSQL holds both the relational schema and LangGraph-managed checkpoint tables. Back up both together.

## Retrieval

Ingestion reads the version-controlled English Markdown corpus. Each short headed section is one semantic chunk. Its document slug and section slug form a stable citation ID. Rebuilding swaps the complete index in one transaction. The production search uses pgvector cosine distance and an optional topic filter. The local preview uses exact cosine scoring in SQLite. The small corpus permits exact search without an approximate index.

Only passages matching the checked-in source text may reach the model. The model selects passage indices from untrusted evidence and cannot call tools in this node. The renderer quotes the selected passages and appends their source IDs. The model can still select an irrelevant passage. Recall, citation selection and reference-answer checks therefore have separate scores.

## Runtime boundaries

The API streams graph progress followed by verified answer paragraphs and a final record. The model's intermediate reasoning stays internal. Timeouts bound each model request. Transient graph node failures receive one retry. JSON log records contain identifiers, counts, model tokens and durations. Optional LangSmith tracing sends model inputs to an external service, so it is disabled by default.

The preview uses a process-wide lock, temporary SQLite records and an in-memory checkpointer. The PostgreSQL deployment uses database locking across workers and a durable saver. For a public deployment, replace demo authentication, restrict database privileges, configure TLS, add quotas, and specify retention and deletion policies.
