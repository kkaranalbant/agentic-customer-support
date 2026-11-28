import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from sqlalchemy import delete, select

from app.db import chunks

ROOT = Path(__file__).resolve().parents[1] / "knowledge_base"
MIN_SCORE = 0.34


@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


def sections(root=ROOT):
    for path in sorted(root.glob("*.md")):
        for paragraph in path.read_text(encoding="utf8").split("\n\n"):
            title, _, body = paragraph.strip().partition("\n")
            if title.startswith("## ") and body:
                slug = title[3:].lower().replace(" ", "-")
                yield {"id": f"{path.stem}#{slug}", "topic": path.stem, "body": body.strip()}


def embed(texts):
    if os.getenv("EMBEDDING_PROVIDER") == "ollama":
        import ollama

        client = ollama.Client(host=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"), timeout=120)
        result = client.embed(model="nomic-embed-text", input=texts)
        vectors = np.asarray(result.embeddings)[:, :384]
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return encoder().encode(texts, normalize_embeddings=True)


def ingest(engine):
    docs = list(sections())
    if not docs:
        raise ValueError("Knowledge base is empty")
    vectors = embed([d["topic"] + ": " + d["body"] for d in docs])
    with engine.begin() as conn:
        if conn.dialect.name == "postgresql":
            conn.exec_driver_sql("LOCK TABLE policy_chunks IN EXCLUSIVE MODE")
        conn.execute(delete(chunks))
        conn.execute(
            chunks.insert(), [dict(d, embedding=v.tolist()) for d, v in zip(docs, vectors, strict=True)]
        )
    return len(docs)


def trusted(passages):
    catalog = {d["id"]: d["body"] for d in sections()}
    return [p for p in passages if catalog.get(p["source"]) == p["body"]]


def retrieve(engine, question, topic=None, k=3):
    vector = embed([question])[0].tolist()
    if engine.dialect.name == "sqlite":
        query = select(chunks)
        if topic:
            query = query.where(chunks.c.topic == topic)
        with engine.connect() as conn:
            scored = [(float(np.dot(vector, r.embedding)), r.id, r.body) for r in conn.execute(query)]
        return trusted(
            [
                {"source": src, "body": body}
                for score, src, body in sorted(scored, reverse=True)[:k]
                if score >= MIN_SCORE
            ]
        )
    distance = chunks.c.embedding.cosine_distance(vector)
    stmt = select(chunks.c.id, chunks.c.body, distance.label("distance")).where(
        distance <= 1 - MIN_SCORE
    )
    if topic:
        stmt = stmt.where(chunks.c.topic == topic)
    with engine.connect() as conn:
        rows = conn.execute(stmt.order_by(distance, chunks.c.id).limit(k)).mappings()
        return trusted([{"source": r["id"], "body": r["body"]} for r in rows])
