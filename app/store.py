from sqlalchemy import select

from app import db


class Store:
    def __init__(self, engine):
        self.engine = engine

    def read(self, query):
        with self.engine.connect() as conn:
            return [dict(row) for row in conn.execute(query).mappings()]

    def product(self, product_id=None, query=""):
        p = db.products
        stmt = select(p).order_by(p.c.id).limit(10)
        if product_id is not None:
            stmt = stmt.where(p.c.id == product_id)
        elif query:
            stmt = stmt.where(p.c.name.icontains(query, autoescape=True))
        rows = self.read(stmt)
        return (
            " | ".join(
                f"#{r['id']} {r['name']} — {r['description']}, USD {r['price_cents'] / 100:.2f}, stock {r['stock']}"
                for r in rows
            )
            or "No matching product."
        )

    def order(self, cid, oid=None):
        o, s = db.orders, db.shipments
        stmt = (
            select(o, s.c.tracking, s.c.eta).outerjoin(s).where(o.c.customer_id == cid).order_by(o.c.id)
        )
        if oid is not None:
            stmt = stmt.where(o.c.id == oid)
        return self.read(stmt)

    def ticket_list(self, cid, tid=None):
        t = db.tickets
        stmt = select(t.c.id, t.c.summary, t.c.status, t.c.priority).where(t.c.customer_id == cid)
        if tid is not None:
            stmt = stmt.where(t.c.id == tid)
        return self.read(stmt.order_by(t.c.id))

    def ticket(self, cid, op, plan, summary):
        t = db.tickets
        with self.engine.begin() as conn:
            existing = conn.scalar(select(t.c.id).where(t.c.operation == op, t.c.customer_id == cid))
            if existing is not None:
                return existing
            result = conn.execute(
                t.insert().values(
                    customer_id=cid,
                    operation=op,
                    category=plan.category,
                    sentiment=plan.sentiment,
                    priority=plan.priority,
                    summary=summary[:500],
                    status="escalated" if plan.intent == "human_escalation" else "open",
                )
            )
            return result.inserted_primary_key[0]

    @staticmethod
    def eligible(order, kind):
        if kind == "cancel":
            return order["status"] == "processing"
        delivered = order["delivered"]
        return delivered is not None and 0 <= (db.DEMO_DATE - delivered).days <= 30

    def submit(self, cid, oid, kind):
        o, r = db.orders, db.requests
        with self.engine.begin() as conn:
            row = (
                conn.execute(select(o).where(o.c.id == oid, o.c.customer_id == cid).with_for_update())
                .mappings()
                .first()
            )
            if not row or not self.eligible(row, kind):
                return "Order unavailable or ineligible."
            existing = conn.scalar(select(r.c.id).where(r.c.order_id == oid, r.c.kind == kind))
            if existing is None:
                existing = conn.execute(
                    r.insert().values(customer_id=cid, order_id=oid, kind=kind, status="submitted")
                ).inserted_primary_key[0]
            return f"{kind.title()} request #{existing} submitted for order #{oid}."
