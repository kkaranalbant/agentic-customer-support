import json
from datetime import timedelta
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import func, select

from app import db, rag
from app.seed import seed
from app.store import Store


def count(engine, table):
    with engine.connect() as conn:
        return conn.scalar(select(func.count()).select_from(table))


def test_seed_idempotent_and_owner_scoped(engine):
    seed(engine)
    assert count(engine, db.orders) == 12
    assert Store(engine).order(1, 2001) == []
    assert not Store(engine).ticket_list(1, -2)


@pytest.mark.parametrize("days,expected", [(0, True), (30, True), (31, False), (-1, False)])
def test_return_boundary(days, expected):
    assert Store.eligible({"delivered": db.DEMO_DATE - timedelta(days=days)}, "refund") == expected


def test_thread_and_tool_boundary(clients):
    c, (one, two) = clients
    tid = str(uuid4())
    body = {"thread_id": tid, "message": "stock of product 145?"}
    assert c.post("/api/v1/chat", json=body).status_code == 401
    result = c.post("/api/v1/chat", headers=one, json=body)
    assert result.status_code == 200, result.text
    assert "28" in result.json()["answer"]
    for method, path, payload in [
        ("GET", f"conversations/{tid}", {}),
        ("POST", "chat", body),
        ("POST", f"conversations/{tid}/approve", {"interrupt_id": "stale"}),
    ]:
        assert c.request(method, "/api/v1/" + path, json=payload, headers=two).status_code == 404
    assert c.get("/api/v1/conversations", headers=two).json() == []
    response = c.post("/api/v1/chat", headers=one, json={**body, "message": "What is its price?"})
    assert "24.90" in response.json()["answer"] and "Atlas" not in response.json()["answer"]
    assert len(c.get(f"/api/v1/conversations/{tid}", headers=one).json()["messages"]) == 4


@pytest.mark.parametrize("decision", ["approve", "reject"])
def test_approval_and_replay(clients, engine, decision):
    c, (one, two) = clients
    tid = str(uuid4())
    body = {"thread_id": tid, "message": "Refund order 1003", "request_id": str(uuid4())}
    pending = c.post("/api/v1/chat", json=body, headers=one).json()
    assert c.post("/api/v1/chat", json=body, headers=one).json() == pending
    assert c.post("/api/v1/chat", json={**body, "message": "cancel"}, headers=one).status_code == 409
    assert count(engine, db.requests) == 0
    route = f"/api/v1/conversations/{tid}/{decision}"
    resume = {"interrupt_id": pending["pending"][0]["id"], "request_id": str(uuid4())}
    assert c.post(route, json=resume, headers=two).status_code == 404
    assert c.post(route, json={**resume, "interrupt_id": "old"}, headers=one).status_code == 409
    result = c.post(route, json=resume, headers=one)
    assert result.status_code == 200, result.text
    assert c.post(route, json=resume, headers=one).json() == result.json()
    assert count(engine, db.requests) == int(decision == "approve")
    assert c.post(route, json={**resume, "request_id": str(uuid4())}, headers=one).status_code == 409


def test_ingestion_and_search(engine, monkeypatch):
    def vectors(texts):
        matrix = np.zeros((len(texts), 384))
        for i, text in enumerate(texts):
            matrix[i, int("tracking" in text.lower())] = 1
        return matrix

    monkeypatch.setattr(rag, "embed", vectors)
    total = rag.ingest(engine)
    assert rag.ingest(engine) == total == count(engine, db.chunks)
    assert rag.retrieve(engine, "Tracking", topic="shipping")[0]["source"] == "shipping#tracking"


def test_stream_and_tickets(clients):
    c, (one, two) = clients
    result = c.post(
        "/api/v1/chat/stream", json={"message": "I am upset, open a complaint."}, headers=one
    )
    events = [json.loads(line) for line in result.text.splitlines()]
    assert events[0]["event"] == "progress"
    assert events[-1]["event"] == "result"
    assert "Opened ticket" in events[-1]["answer"]
    assert len(c.get("/api/v1/tickets", headers=one).json()) == 2
    assert len(c.get("/api/v1/tickets", headers=two).json()) == 1


def test_invalid_input(clients):
    c, (one, _) = clients
    assert c.post("/api/v1/chat", json={"message": " "}, headers=one).status_code == 422
