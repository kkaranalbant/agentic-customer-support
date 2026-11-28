"""Deterministic test double for exercising workflows without a model server."""

import re

from app.provider import Plan


class Fake:
    def classify(self, question, usage):
        q = question.lower()
        number = re.search(r"\b\d+\b", q)
        entity_id = int(number.group()) if number else None
        search = ""
        if "ticket" in q and "complaint" not in q:
            intent = "ticket_status"
        elif "complaint" in q or "upset" in q:
            intent = "complaint"
        elif "human" in q:
            intent = "human_escalation"
        elif entity_id and ("return" in q or "refund" in q):
            intent = "refund_request"
        elif entity_id and "cancel" in q:
            intent = "cancel_request"
        elif entity_id and "shipment" in q:
            intent = "shipping_inquiry"
        elif "order" in q:
            intent = "order_inquiry"
        elif any(x in q for x in ("product", "catalog", "stock", "price", "its")):
            intent = "product_inquiry"
            if "catalog for " in q:
                search = question.partition("catalog for ")[2].strip(".")
        elif q.endswith("?"):
            intent = "knowledge_base_question"
        else:
            intent = "general_inquiry"
        return Plan(intent=intent, entity_id=entity_id, search=search, eligibility_only="eligible" in q)

    def choose(self, tool, question, usage):
        return []

    def evidence(self, question, docs, usage):
        return [0] if docs else []
