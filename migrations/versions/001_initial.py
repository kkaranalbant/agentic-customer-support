"""Initial synthetic storefront schema."""

from alembic import op

from app.schema_v1 import schema

revision = "001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    conn = op.get_bind()
    if conn.dialect.name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    schema.create_all(conn)


def downgrade():
    schema.drop_all(op.get_bind())
