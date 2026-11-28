from datetime import date

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    CheckConstraint,
    Column,
    Date,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
)

schema = MetaData()


def key():
    return Column("id", Integer, primary_key=True)


def owner():
    return Column("customer_id", ForeignKey("customers.id"), nullable=False, index=True)


customers = Table("customers", schema, key(), Column("name", String, nullable=False))
products = Table(
    "products",
    schema,
    key(),
    Column("name", String, nullable=False),
    Column("description", Text, nullable=False),
    Column("price_cents", Integer, nullable=False),
    Column("stock", Integer, nullable=False),
    CheckConstraint("price_cents >= 0 AND stock >= 0"),
)
orders = Table(
    "orders",
    schema,
    key(),
    owner(),
    Column("status", String, nullable=False),
    Column("delivered", Date),
)
items = Table(
    "order_items",
    schema,
    key(),
    Column("order_id", ForeignKey("orders.id"), index=True, nullable=False),
    Column("product_id", ForeignKey("products.id"), nullable=False),
    Column("quantity", Integer, nullable=False),
    CheckConstraint("quantity > 0"),
)
shipments = Table(
    "shipments",
    schema,
    key(),
    Column("order_id", ForeignKey("orders.id"), unique=True, nullable=False),
    Column("tracking", String, unique=True, nullable=False),
    Column("eta", Date, nullable=False),
)
tickets = Table(
    "support_tickets",
    schema,
    key(),
    owner(),
    Column("category", String, nullable=False),
    Column("sentiment", String, nullable=False),
    Column("priority", String, nullable=False),
    Column("status", String, nullable=False),
    Column("summary", String, nullable=False),
    Column("operation", String, unique=True),
    sqlite_autoincrement=True,
)
requests = Table(
    "order_requests",
    schema,
    key(),
    owner(),
    Column("order_id", ForeignKey("orders.id"), nullable=False),
    Column("kind", String, nullable=False),
    Column("status", String, nullable=False),
    UniqueConstraint("order_id", "kind"),
    CheckConstraint("kind IN ('refund','cancel')"),
)
threads = Table("conversations", schema, Column("id", String, primary_key=True), owner())
turns = Table(
    "completed_turns",
    schema,
    Column("thread_id", ForeignKey("conversations.id"), primary_key=True),
    Column("request_id", String, primary_key=True),
    Column("fingerprint", String, nullable=False),
    Column("response", JSON, nullable=False),
)
chunks = Table(
    "policy_chunks",
    schema,
    Column("id", String, primary_key=True),
    Column("topic", String, index=True, nullable=False),
    Column("body", Text, nullable=False),
    Column("embedding", Vector(384).with_variant(JSON, "sqlite"), nullable=False),
)

# A fixed business clock keeps the synthetic order histories reproducible.
DEMO_DATE = date(2026, 11, 28)
