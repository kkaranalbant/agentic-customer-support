import os
from uuid import uuid4

import pytest
from sqlalchemy import create_engine

from app import rag
from app.provider import Provider, Usage
from app.seed import seed
from app.service import Service
from app.workflow import graph
from evaluation.fake import Fake


@pytest.mark.live
@pytest.mark.skipif(not os.getenv("RUN_LIVE"), reason="Opt-in Ollama test")
def test_live_plan():
    plan = Provider().classify("Price of product 145?", Usage())
    assert plan.intent == "product_inquiry" and plan.entity_id == 145


@pytest.mark.postgres
@pytest.mark.skipif(
    not os.getenv("TEST_DATABASE_URL"), reason="Requires disposable migrated PostgreSQL"
)
def test_postgres_resume_after_reconnect(monkeypatch):
    import numpy as np
    from langgraph.checkpoint.postgres import PostgresSaver
    from sqlalchemy.engine import make_url

    engine = create_engine(os.environ["TEST_DATABASE_URL"])
    uri = (
        make_url(os.environ["TEST_DATABASE_URL"])
        .set(drivername="postgresql")
        .render_as_string(hide_password=False)
    )
    seed(engine)
    monkeypatch.setattr(rag, "embed", lambda xs: np.tile(np.ones(384) / np.sqrt(384), (len(xs), 1)))
    rag.ingest(engine)
    assert rag.retrieve(engine, "Which payments?", "payment")
    tid = str(uuid4())
    with PostgresSaver.from_conn_string(uri) as saver:
        saver.setup()
        svc = Service(engine, graph(saver), Fake())
        initial = list(svc.run(1, tid, str(uuid4()), question="Cancel order 1001"))[-1]
    with PostgresSaver.from_conn_string(uri) as saver:
        svc = Service(engine, graph(saver), Fake())
        result = list(
            svc.run(1, tid, str(uuid4()), decision=True, interrupt_id=initial["pending"][0]["id"])
        )[-1]
        assert "submitted" in result["answer"]
    engine.dispose()
