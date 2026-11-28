import json
import logging
import time
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from langchain.tools import ToolRuntime, tool
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy, interrupt

from app.provider import Plan, Usage
from app.rag import retrieve
from app.store import Store

log = logging.getLogger(__name__)


@dataclass
class Context:
    customer_id: int
    store: Store
    provider: Any
    usage: Usage


class State(MessagesState):
    plan: dict
    question: str
    operation: str
    selected_product_id: int | None
    selected_order_id: int | None
    sources: list
    response: str
    tool_trace: dict
    input_fingerprint: str
    last_decision: dict


def finish(answer, **updates):
    return {"response": answer, "messages": [AIMessage(answer)], **updates}


@tool
def product_lookup(
    runtime: ToolRuntime[Context], product_id: int | None = None, query: str = ""
) -> str:
    """Search the catalog by product ID or part of its name, including price and stock."""
    return runtime.context.store.product(product_id, query)


@tool
def order_lookup(runtime: ToolRuntime[Context], order_id: int | None = None) -> str:
    """Read the current customer's orders, tracking and delivery estimates."""
    rows = runtime.context.store.order(runtime.context.customer_id, order_id)
    return (
        " | ".join(
            f"Order #{r['id']}: {r['status']}; tracking {r['tracking'] or 'pending'}; ETA {r['eta'] or 'pending'}"
            for r in rows
        )
        or "Order unavailable."
    )


def classify(state: State, runtime: Runtime[Context]):
    ctx = runtime.context
    plan = ctx.provider.classify(state["question"], ctx.usage)
    return {"plan": plan.model_dump(), "sources": [], "tool_trace": {}, "response": ""}


def route(state):
    intent = state["plan"]["intent"]
    if intent in ("product_inquiry", "order_inquiry", "shipping_inquiry"):
        return "lookup"
    if intent == "knowledge_base_question":
        return "policy"
    if intent == "complaint" and state["plan"]["priority"] == "urgent":
        return "prepare"
    if intent in ("refund_request", "cancel_request", "human_escalation"):
        return "prepare"
    return "support"


def lookup(state: State, runtime: Runtime[Context]):
    ctx = runtime.context
    plan = Plan(**state["plan"])
    product = plan.intent == "product_inquiry"
    selected = product_lookup if product else order_lookup
    cached = state.get("selected_product_id" if product else "selected_order_id")
    # A plural listing starts a fresh search. Pronouns can reuse a previous selection.
    import re

    followup = re.search(r"\b(it|its|that|this|same)\b", state["question"], re.I)
    entity = (
        plan.entity_id
        if plan.entity_id is not None
        else (cached if followup and not plan.search else None)
    )
    args = {"product_id": entity, "query": plan.search} if product else {"order_id": entity}
    try:
        calls = ctx.provider.choose(selected, state["question"], ctx.usage)
    except (ValueError, NotImplementedError):
        calls = []
    except Exception as exc:
        if getattr(exc, "status_code", None) not in (400, 422) or "tool" not in str(exc).lower():
            raise
        calls = []
    # The validated plan determines allowable arguments, including remembered IDs.
    call = {"name": selected.name, "args": args, "id": str(uuid4()), "type": "tool_call"}
    used_model_call = False
    if len(calls) == 1 and calls[0]["name"] == selected.name:
        proposed = calls[0]["args"]
        if all(k in args and args[k] == v for k, v in proposed.items()) and all(
            k in proposed or v in (None, "") for k, v in args.items()
        ):
            call = {**calls[0], "args": proposed}
            used_model_call = True
    return {
        "messages": [AIMessage(content="", tool_calls=[call])],
        "selected_product_id" if product else "selected_order_id": entity,
        "tool_trace": {
            "name": selected.name,
            "args": args,
            "model_calls": calls,
            "used_model_call": used_model_call,
        },
    }


def tool_result(state: State):
    result = state["messages"][-1]
    if not isinstance(result, ToolMessage):
        raise ValueError("Missing tool result")
    return finish(str(result.content))


def policy(state: State, runtime: Runtime[Context]):
    ctx = runtime.context
    docs = retrieve(ctx.store.engine, state["question"], state["plan"]["topic"])
    chosen = ctx.provider.evidence(state["question"], docs, ctx.usage) if docs else []
    evidence = [docs[i] for i in dict.fromkeys(chosen) if 0 <= i < len(docs)]
    answer = "\n".join(f"{d['body']} [{d['source']}]" for d in evidence)
    return finish(answer or "The knowledge base has insufficient information.", sources=evidence)


def prepare(state: State, runtime: Runtime[Context]):
    ctx = runtime.context
    plan = Plan(**state["plan"])
    if plan.intent in ("human_escalation", "complaint"):
        return {"response": ""}
    oid = plan.entity_id or state.get("selected_order_id")
    if not oid:
        return finish("Which order number should I check?")
    rows = ctx.store.order(ctx.customer_id, oid)
    kind = "refund" if plan.intent == "refund_request" else "cancel"
    if not rows or not ctx.store.eligible(rows[0], kind):
        return finish("Order unavailable or ineligible.")
    if plan.eligibility_only:
        return finish(f"Order #{oid} is eligible for a {kind} request.", selected_order_id=oid)
    return {"selected_order_id": oid, "response": ""}


def approval(state: State, runtime: Runtime[Context]):
    ctx = runtime.context
    plan = Plan(**state["plan"])
    escalation = plan.intent in ("human_escalation", "complaint")
    oid = None if escalation else state["selected_order_id"]
    receipt = interrupt({"action": plan.intent, "order_id": oid, "operation": state["operation"]})
    approved = receipt["approved"] if isinstance(receipt, dict) else receipt
    updates = {"last_decision": receipt if isinstance(receipt, dict) else {}}
    if approved is not True:
        return finish("Request rejected. No action taken.", **updates)
    if escalation:
        tid = ctx.store.ticket(
            ctx.customer_id,
            state["operation"],
            plan.model_copy(update={"intent": "human_escalation"}),
            state["question"],
        )
        return finish(f"Escalated to human support. Ticket #{tid}.", **updates)
    return finish(
        ctx.store.submit(
            ctx.customer_id, oid, "refund" if plan.intent == "refund_request" else "cancel"
        ),
        **updates,
    )


def support(state: State, runtime: Runtime[Context]):
    ctx = runtime.context
    plan = Plan(**state["plan"])
    if plan.intent == "ticket_status":
        return finish(json.dumps(ctx.store.ticket_list(ctx.customer_id, plan.entity_id)))
    if plan.intent == "complaint":
        tid = ctx.store.ticket(ctx.customer_id, state["operation"], plan, state["question"])
        return finish(f"Opened ticket #{tid} with {plan.priority} priority.")
    return finish("I can help with products, orders, returns, policies and support tickets.")


def graph(saver):
    builder = StateGraph(State, context_schema=Context)

    def retry(error):
        return isinstance(error, (TimeoutError, ConnectionError)) or type(error).__name__ in {
            "ReadTimeout",
            "ConnectError",
        }

    def with_retry(fn):
        def wrapped(state: State, runtime: Runtime[Context]):
            try:
                return fn(state, runtime)
            except Exception as exc:
                if retry(exc):
                    runtime.context.usage.retries += 1
                raise

        return wrapped

    for name, fn in (("classify", classify), ("lookup", lookup), ("policy", policy)):
        builder.add_node(name, with_retry(fn), retry_policy=RetryPolicy(max_attempts=2, retry_on=retry))
    tool_node = ToolNode([product_lookup, order_lookup], handle_tool_errors=False)
    from langchain_core.runnables import RunnableConfig

    def execute(state: State, config: RunnableConfig, runtime: Runtime[Context]):
        start = time.monotonic()
        try:
            return tool_node.invoke(state, config)
        finally:
            runtime.context.usage.tool_calls += 1
            runtime.context.usage.tool_ms += (time.monotonic() - start) * 1000

    builder.add_node("tools", execute)
    for name, fn in (
        ("answer", tool_result),
        ("prepare", prepare),
        ("approval", approval),
        ("support", support),
    ):
        builder.add_node(name, fn)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route, ["lookup", "policy", "prepare", "support"])
    builder.add_edge("lookup", "tools")
    builder.add_edge("tools", "answer")
    builder.add_conditional_edges(
        "prepare", lambda s: END if s.get("response") else "approval", [END, "approval"]
    )
    for node in ("answer", "policy", "approval", "support"):
        builder.add_edge(node, END)
    return builder.compile(checkpointer=saver)
