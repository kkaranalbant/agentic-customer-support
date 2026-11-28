import hashlib
import json
import logging
import time
from contextvars import ContextVar

from fastapi import HTTPException
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app import db
from app.provider import Usage
from app.store import Store
from app.workflow import Context

log = logging.getLogger("support")
http_request_id = ContextVar("http_request_id", default=None)


def config(tid):
    return {"configurable": {"thread_id": str(tid)}}


def pending(snapshot):
    return [{"id": item.id, **item.value} for task in snapshot.tasks for item in task.interrupts]


class Service:
    def __init__(self, engine, agent, provider):
        self.store = Store(engine)
        self.agent = agent
        self.provider = provider

    def owned(self, conn, cid, tid, create=False):
        t = db.threads
        if create:
            try:
                with conn.begin_nested():
                    conn.execute(t.insert().values(id=tid, customer_id=cid))
            except IntegrityError:
                pass
        row = conn.scalar(select(t.c.id).where(t.c.id == tid, t.c.customer_id == cid).with_for_update())
        if row is None:
            raise HTTPException(404, "Conversation unavailable")

    def history(self, cid, tid):
        with self.store.engine.begin() as conn:
            self.owned(conn, cid, tid)
            snap = self.agent.get_state(config(tid))
            messages = [
                {"role": m.type, "content": m.content}
                for m in snap.values.get("messages", [])
                if m.type in {"ai", "human"} and m.content
            ]
            return {
                "thread_id": tid,
                "messages": messages,
                "pending": pending(snap),
                "sources": snap.values.get("sources", []),
            }

    def run(self, cid, tid, rid, *, question=None, decision=None, interrupt_id=None):
        started = time.monotonic()
        usage = Usage()
        ctx = Context(cid, self.store, self.provider, usage)
        fingerprint = hashlib.sha256(
            json.dumps([question, decision, interrupt_id]).encode()
        ).hexdigest()
        # Establish the owner before locking the thread for the entire graph turn.
        if question is not None:
            with self.store.engine.begin() as conn:
                self.owned(conn, cid, tid, create=True)
        try:
            with self.store.engine.begin() as conn:
                self.owned(conn, cid, tid)
                t = db.turns
                previous = (
                    conn.execute(select(t).where(t.c.thread_id == tid, t.c.request_id == rid))
                    .mappings()
                    .first()
                )
                if previous:
                    if previous["fingerprint"] != fingerprint:
                        raise HTTPException(409, "Request ID already used")
                    yield {"event": "result", **previous["response"]}
                    return
                cfg = config(tid)
                snap = self.agent.get_state(cfg)
                awaiting = pending(snap)
                same_turn = question is not None and snap.values.get("operation") == f"{tid}/{rid}"
                last_decision = snap.values.get("last_decision", {})
                same_decision = decision is not None and last_decision.get("request_id") == rid
                if same_turn and snap.values.get("input_fingerprint") != fingerprint:
                    raise HTTPException(409, "Request ID already used")
                if same_decision and last_decision.get("fingerprint") != fingerprint:
                    raise HTTPException(409, "Request ID already used")
                recovered = (same_turn and (awaiting or not snap.next)) or same_decision
                if question is not None:
                    if awaiting and not same_turn:
                        raise HTTPException(409, "Decide the pending action first")
                    payload = (
                        None
                        if same_turn
                        else {
                            "question": question,
                            "operation": f"{tid}/{rid}",
                            "input_fingerprint": fingerprint,
                            "last_decision": {},
                            "messages": [HumanMessage(content=question, id=rid)],
                        }
                    )
                else:
                    if not same_decision and (not awaiting or awaiting[0]["id"] != interrupt_id):
                        raise HTTPException(409, "Approval expired or unavailable")
                    receipt = {"approved": decision, "request_id": rid, "fingerprint": fingerprint}
                    payload = Command(resume={interrupt_id: receipt})
                if not recovered:
                    for update in self.agent.stream(payload, cfg, context=ctx, stream_mode="updates"):
                        for node in update:
                            if not node.startswith("__"):
                                yield {"event": "progress", "node": node}
                snap = self.agent.get_state(cfg)
                data = {
                    "thread_id": tid,
                    "answer": snap.values.get("response", ""),
                    "sources": snap.values.get("sources", []),
                    "pending": pending(snap),
                }
                conn.execute(
                    t.insert().values(
                        thread_id=tid, request_id=rid, fingerprint=fingerprint, response=data
                    )
                )
            yield {"event": "result", **data}
        finally:
            log.info(
                json.dumps(
                    {
                        "thread_id": tid,
                        "request_id": http_request_id.get() or rid,
                        "operation_id": rid,
                        "duration_ms": round((time.monotonic() - started) * 1000),
                        "model_calls": usage.calls,
                        "tool_calls": usage.tool_calls,
                        "tool_ms": round(usage.tool_ms),
                        "retries": usage.retries,
                        "tokens": usage.tokens,
                    }
                )
            )
