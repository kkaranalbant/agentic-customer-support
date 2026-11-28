from datetime import timedelta

from sqlalchemy import select

from app import db


def seed(engine):
    catalog = [
        ("Harbor Mouse", "Wireless travel mouse", 2490, 28),
        ("Atlas Keyboard", "Compact mechanical keyboard", 7900, 12),
        ("Dune Stand", "Adjustable aluminum laptop stand", 3900, 9),
        ("Cedar Hub", "Four-port USB hub", 2990, 0),
        ("Tide Webcam", "1080p USB camera", 6490, 6),
        ("Reed Headset", "Wired stereo headset", 4500, 15),
    ]
    with engine.begin() as conn:

        def insert(table, **row):
            if conn.scalar(select(table.c.id).where(table.c.id == row["id"])) is None:
                conn.execute(table.insert().values(**row))

        for idx, (name, description, price, stock) in enumerate(catalog, 145):
            insert(
                db.products, id=idx, name=name, description=description, price_cents=price, stock=stock
            )
        for cid, name in enumerate(("Alex Demo", "Morgan Demo", "Sam Demo"), 1):
            insert(db.customers, id=cid, name=name)
            for offset, status in enumerate(("processing", "shipped", "delivered", "delivered")):
                oid = cid * 1000 + offset + 1
                delivered = db.DEMO_DATE - timedelta(days=10 if offset == 2 else 45)
                insert(
                    db.orders,
                    id=oid,
                    customer_id=cid,
                    status=status,
                    delivered=delivered if status == "delivered" else None,
                )
                insert(db.items, id=oid, order_id=oid, product_id=145 + offset, quantity=1)
                if status != "processing":
                    insert(
                        db.shipments,
                        id=oid,
                        order_id=oid,
                        tracking=f"DEMO-{oid}",
                        eta=delivered if status == "delivered" else db.DEMO_DATE + timedelta(days=2),
                    )
            # Negative IDs reserve a separate namespace from database-generated ticket IDs.
            insert(
                db.tickets,
                id=-cid,
                customer_id=cid,
                category="shipping",
                sentiment="neutral",
                priority="normal",
                status="open",
                summary="Delivery instructions requested",
            )
