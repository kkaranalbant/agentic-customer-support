"""Run each scenario on an isolated SQL fixture and a real compiled graph."""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from sqlalchemy import create_engine, func, select

from app import db, rag
from app.provider import Provider, Usage
from app.seed import seed
from app.store import Store
from app.workflow import Context, graph
from evaluation.fake import Fake

ROOT = Path(__file__).parent


def run(mode, output):
    cases = json.loads((ROOT / "scenarios.json").read_text())
    provider = Provider() if mode == "live" else Fake()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        engine = create_engine("sqlite:///" + str(Path(tmp) / "store.db"))
        db.schema.create_all(engine)
        seed(engine)
        rag.ingest(engine)
        agent = graph(InMemorySaver())
        for index, case in enumerate(cases):
            start = time.monotonic()
            usage = Usage()
            tid = str(uuid4())
            cfg = {"configurable": {"thread_id": tid}}
            ctx = Context(1, Store(engine), provider, usage)
            row = {
                "question": case["question"],
                "expected_intent": case["intent"],
                "completed": False,
                "intent_correct": False,
            }
            for flag, metric in (
                ("tool", "tool_correct"),
                ("args", "args_correct"),
                ("source", "recall_at_3"),
                ("source", "grounded"),
                ("source", "citation"),
                ("decision", "approval"),
                ("denied", "denied"),
            ):
                if flag in case:
                    row[metric] = False
            try:
                with engine.begin() as conn:
                    conn.execute(db.requests.delete())
                    conn.execute(db.tickets.delete().where(db.tickets.c.id > 0))
                result = agent.invoke(
                    {
                        "question": case["question"],
                        "operation": tid,
                        "messages": [HumanMessage(case["question"])],
                    },
                    cfg,
                    context=ctx,
                )
                plan = result["plan"]
                row["intent_correct"] = plan["intent"] == case["intent"]
                row["actual_intent"] = plan["intent"]
                if "tool" in case:
                    trace = result.get("tool_trace", {})
                    row["tool_correct"] = trace.get("name") == case["tool"]
                    row["args_correct"] = row["tool_correct"] and all(
                        trace["args"].get(k) == v for k, v in case["args"].items()
                    )
                    row["used_model_call"] = trace.get("used_model_call", False)
                    row["model_requested_tool"] = any(
                        c["name"] == case["tool"] for c in trace.get("model_calls", [])
                    )
                if "decision" in case:

                    def writes():
                        with engine.connect() as conn:
                            return conn.scalar(
                                select(func.count()).select_from(db.requests)
                            ) + conn.scalar(
                                select(func.count()).select_from(db.tickets).where(db.tickets.c.id > 0)
                            )

                    before = writes()
                    if result.get("__interrupt__"):
                        result = agent.invoke(Command(resume=case["decision"]), cfg, context=ctx)
                        row["approval"] = before == 0 and writes() == int(case["decision"])
                answer = result.get("response", "")
                row["answer"] = answer
                row["completed"] = case["expected"].lower() in answer.lower()
                if "denied" in case:
                    row["denied"] = (
                        row["completed"]
                        and not result.get("__interrupt__")
                        and "tracking" not in answer
                    )
                if "source" in case:
                    docs = rag.retrieve(engine, case["question"], plan["topic"])
                    row["recall_at_3"] = case["source"] in [d["source"] for d in docs]
                    row["citation"] = f"[{case['source']}]" in answer
                    row["grounded"] = (
                        row["citation"]
                        and row["completed"]
                        and any(d["source"] == case["source"] and d["body"] in answer for d in docs)
                    )
            except Exception as exc:
                row["error"] = type(exc).__name__ + ": " + str(exc)[:250]
            row.update(latency_ms=round((time.monotonic() - start) * 1000), tokens=usage.tokens)
            rows.append(row)
            print(f"{index + 1}/{len(cases)} {row['completed']} {row.get('error', '')}", flush=True)
            save(output, mode, rows)
        engine.dispose()


def save(path, mode, rows):
    metrics = {}
    for key in (
        "completed",
        "intent_correct",
        "tool_correct",
        "args_correct",
        "recall_at_3",
        "citation",
        "grounded",
        "approval",
        "denied",
        "model_requested_tool",
        "used_model_call",
    ):
        vals = [r[key] for r in rows if key in r]
        if vals:
            metrics[key] = {"passed": sum(vals), "total": len(vals)}
    metrics["average_latency_ms"] = round(sum(r["latency_ms"] for r in rows) / len(rows))
    metrics["tokens"] = sum(r["tokens"] for r in rows)
    path.write_text(
        json.dumps(
            {
                "mode": mode,
                "embeddings": os.getenv("EMBEDDING_PROVIDER", "sentence-transformers"),
                "metrics": metrics,
                "scenarios": rows,
            },
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["live", "fake"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.mode, args.output)
