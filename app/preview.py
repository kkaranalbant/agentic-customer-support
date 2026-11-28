"""Single-process local preview with synthetic data and ephemeral conversations."""

import os
import tempfile
from pathlib import Path
from threading import Lock

from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import create_engine

from app import db, rag
from app.main import create_app
from app.provider import Provider
from app.seed import seed
from app.service import Service
from app.workflow import graph


class PreviewService(Service):
    # SQLite has no SELECT FOR UPDATE. Serialize demo turns within this process.
    lock = Lock()

    def run(self, *args, **kwargs):
        with self.lock:
            yield from super().run(*args, **kwargs)


def build():
    os.environ.setdefault("EMBEDDING_PROVIDER", "ollama")
    os.environ.setdefault("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    temp = tempfile.TemporaryDirectory()
    engine = create_engine("sqlite:///" + str(Path(temp.name) / "preview.db"))
    db.schema.create_all(engine)
    seed(engine)
    rag.ingest(engine)
    api = create_app(PreviewService(engine, graph(InMemorySaver()), Provider()))
    api.state.temp = temp
    return api
