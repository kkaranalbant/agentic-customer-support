from uuid import uuid4

from langchain_core.messages import HumanMessage
from sqlalchemy import select

from app import db, rag
from app.provider import Plan, Usage
from app.service import config
from app.workflow import Context
from evaluation.fake import Fake


def test_damaged_index_passage_is_excluded():
    assert rag.trusted([{"source": "shipping#tracking", "body": "Unreviewed replacement text"}]) == []


def test_recheck_eligibility_after_customer_confirms(service):
    tid = str(uuid4())
    result = list(service.run(1, tid, str(uuid4()), question="Cancel order 1001"))[-1]
    with service.store.engine.begin() as conn:
        conn.execute(db.orders.update().where(db.orders.c.id == 1001).values(status="shipped"))
    result = list(
        service.run(1, tid, str(uuid4()), decision=True, interrupt_id=result["pending"][0]["id"])
    )[-1]
    assert "ineligible" in result["answer"]
    with service.store.engine.connect() as conn:
        assert not conn.execute(select(db.requests)).all()


def test_completed_checkpoint_recovers_missing_receipt(service):
    tid, rid = str(uuid4()), str(uuid4())
    pending = list(service.run(1, tid, str(uuid4()), question="Cancel order 1001"))[-1]
    kwargs = {"decision": True, "interrupt_id": pending["pending"][0]["id"]}
    result = list(service.run(1, tid, rid, **kwargs))[-1]
    with service.store.engine.begin() as conn:
        conn.execute(db.turns.delete().where(db.turns.c.request_id == rid))
    assert list(service.run(1, tid, rid, **kwargs))[-1] == result
    with service.store.engine.connect() as conn:
        assert len(conn.execute(select(db.requests)).all()) == 1


def test_urgent_complaint_waits_for_approval(service):
    class Urgent(Fake):
        def classify(self, question, usage):
            return Plan(intent="complaint", priority="urgent")

    service.provider = Urgent()
    tid = str(uuid4())
    result = list(service.run(1, tid, str(uuid4()), question="I need urgent help"))[-1]
    assert result["pending"]
    assert len(service.store.ticket_list(1)) == 1
    list(service.run(1, tid, str(uuid4()), decision=True, interrupt_id=result["pending"][0]["id"]))
    assert any(row["status"] == "escalated" for row in service.store.ticket_list(1))


def test_retry_recovers_read_timeout(service):
    class Flaky(Fake):
        count = 0

        def classify(self, question, usage):
            self.count += 1
            if self.count == 1:
                raise TimeoutError("Transient test fault")
            return super().classify(question, usage)

    provider = Flaky()
    usage = Usage()
    ctx = Context(1, service.store, provider, usage)
    result = service.agent.invoke(
        {"messages": [HumanMessage("Hi")], "question": "Hi", "operation": str(uuid4())},
        config(str(uuid4())),
        context=ctx,
    )
    assert result["response"] and provider.count == 2 and usage.retries == 1
