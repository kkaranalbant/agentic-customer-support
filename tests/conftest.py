from secrets import token_hex

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import create_engine

from app import db
from app.main import create_app
from app.seed import seed
from app.service import Service
from app.workflow import graph
from evaluation.fake import Fake


@pytest.fixture
def engine(tmp_path):
    engine = create_engine("sqlite:///" + str(tmp_path / "test.db"))
    db.schema.create_all(engine)
    seed(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def service(engine):
    return Service(engine, graph(InMemorySaver()), Fake())


@pytest.fixture
def clients(service, monkeypatch):
    tokens = [token_hex(24), token_hex(24)]
    for cid, token in enumerate(tokens, 1):
        monkeypatch.setenv(f"DEMO_TOKEN_{cid}", token)
    with TestClient(create_app(service)) as client:
        headers = [{"Authorization": "Bearer " + token} for token in tokens]
        yield client, headers
