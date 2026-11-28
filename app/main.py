import json
import logging
import os
import secrets
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import create_engine, select

from app import db
from app.provider import ModelCapabilityError, Provider
from app.service import Service, http_request_id
from app.workflow import graph

logging.basicConfig(level=logging.INFO, format="%(message)s")
bearer = HTTPBearer(auto_error=False)


class Chat(BaseModel):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2400)]
    thread_id: UUID = Field(default_factory=uuid4)
    request_id: UUID = Field(default_factory=uuid4)


class Decision(BaseModel):
    interrupt_id: str = Field(min_length=1, max_length=100)
    request_id: UUID = Field(default_factory=uuid4)


class Source(BaseModel):
    source: str
    body: str


class PendingAction(BaseModel):
    id: str
    action: str
    order_id: int | None
    operation: str


class Reply(BaseModel):
    thread_id: UUID
    answer: str
    sources: list[Source]
    pending: list[PendingAction]


class ConversationRef(BaseModel):
    id: UUID


class Message(BaseModel):
    role: str
    content: str


class History(BaseModel):
    thread_id: UUID
    messages: list[Message]
    pending: list[PendingAction]
    sources: list[Source]


class Ticket(BaseModel):
    id: int
    status: str
    summary: str
    priority: str


def identity(auth: HTTPAuthorizationCredentials | None = Depends(bearer)):
    for cid in (1, 2):
        token = os.getenv(f"DEMO_TOKEN_{cid}", "")
        if token and auth and secrets.compare_digest(token.encode(), auth.credentials.encode()):
            return cid
    raise HTTPException(401, "Valid demo token required")


def create_app(service=None):
    @asynccontextmanager
    async def lifespan(app):
        if service is not None:
            app.state.service = service
            yield
            return
        from langgraph.checkpoint.postgres import PostgresSaver
        from sqlalchemy.engine import make_url

        engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
        url = (
            make_url(os.environ["DATABASE_URL"])
            .set(drivername="postgresql")
            .render_as_string(hide_password=False)
        )
        try:
            with PostgresSaver.from_conn_string(url) as saver:
                saver.setup()
                app.state.service = Service(engine, graph(saver), Provider())
                yield
        finally:
            engine.dispose()

    api = FastAPI(title="Harbor Support", version="1.0", lifespan=lifespan)

    @api.middleware("http")
    async def request_id(request: Request, call_next):
        rid = str(uuid4())
        token = http_request_id.set(rid)
        try:
            response = await call_next(request)
        except ModelCapabilityError as exc:
            response = JSONResponse({"detail": str(exc)}, status_code=502)
        except Exception as exc:
            logging.error(json.dumps({"request_id": rid, "error": type(exc).__name__}))
            response = JSONResponse(
                {"detail": "Support service unavailable. Check model and database readiness."},
                status_code=503,
            )
        finally:
            http_request_id.reset(token)
        response.headers["X-Request-ID"] = rid
        return response

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.get("/ready")
    def ready():
        svc = api.state.service
        with svc.store.engine.connect() as conn:
            if (
                conn.scalar(select(db.products.c.id).limit(1)) is None
                or conn.scalar(select(db.chunks.c.id).limit(1)) is None
            ):
                raise HTTPException(503, "Catalog or knowledge base not ready")
        return {"status": "ready"}

    @api.post("/api/v1/chat", response_model=Reply)
    def chat(body: Chat, cid: int = Depends(identity)):
        return list(
            api.state.service.run(cid, str(body.thread_id), str(body.request_id), question=body.message)
        )[-1]

    @api.post("/api/v1/chat/stream")
    def stream(body: Chat, cid: int = Depends(identity)):
        events = api.state.service.run(
            cid, str(body.thread_id), str(body.request_id), question=body.message
        )
        first = next(events)

        def lines():
            try:
                yield json.dumps(first) + "\n"
                for event in events:
                    if event["event"] == "result":
                        for paragraph in event.get("answer", "").splitlines(keepends=True):
                            yield json.dumps({"event": "text", "content": paragraph}) + "\n"
                    yield json.dumps(event) + "\n"
            except Exception as exc:
                logging.error(
                    json.dumps({"error": type(exc).__name__, "thread_id": str(body.thread_id)})
                )
                yield (
                    json.dumps(
                        {"event": "error", "detail": "Workflow interrupted. Retry this request."}
                    )
                    + "\n"
                )
            finally:
                events.close()

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @api.get("/api/v1/conversations", response_model=list[ConversationRef])
    def conversations(cid: int = Depends(identity)):
        return api.state.service.store.read(
            select(db.threads.c.id).where(db.threads.c.customer_id == cid)
        )

    @api.get("/api/v1/conversations/{thread_id}", response_model=History)
    def history(thread_id: UUID, cid: int = Depends(identity)):
        return api.state.service.history(cid, str(thread_id))

    @api.get("/api/v1/tickets", response_model=list[Ticket])
    def tickets(cid: int = Depends(identity)):
        return api.state.service.store.ticket_list(cid)

    def decide(cid, thread_id, body, yes):
        return list(
            api.state.service.run(
                cid, str(thread_id), str(body.request_id), decision=yes, interrupt_id=body.interrupt_id
            )
        )[-1]

    @api.post("/api/v1/conversations/{thread_id}/approve", response_model=Reply)
    def approve(thread_id: UUID, body: Decision, cid: int = Depends(identity)):
        return decide(cid, thread_id, body, True)

    @api.post("/api/v1/conversations/{thread_id}/reject", response_model=Reply)
    def reject(thread_id: UUID, body: Decision, cid: int = Depends(identity)):
        return decide(cid, thread_id, body, False)

    return api


app = create_app()
