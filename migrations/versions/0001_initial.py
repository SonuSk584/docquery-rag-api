"""Initial schema. Skips tables already made by earlier versions of the app."""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def _timestamp() -> sa.Column:
    return sa.Column("created_at", sa.DateTime(timezone=True), nullable=False)


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("documents"):
        op.create_table(
            "documents",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column("owner_id", sa.String(64), nullable=False),
            sa.Column("filename", sa.String(255), nullable=False),
            sa.Column("content_hash", sa.String(64), nullable=False),
            sa.Column("strategy", sa.String(20), nullable=False),
            sa.Column("size_bytes", sa.Integer, nullable=False),
            sa.Column("chunk_count", sa.Integer, nullable=False),
            sa.Column("embedding_model", sa.String(100), nullable=False),
            _timestamp(),
            sa.UniqueConstraint("owner_id", "content_hash", "strategy"),
        )
        op.create_index("ix_documents_owner_id", "documents", ["owner_id"])
    if not inspector.has_table("bookings"):
        op.create_table(
            "bookings",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column("owner_id", sa.String(64), nullable=False),
            sa.Column("session_id", sa.String(64), nullable=False),
            sa.Column("name", sa.String(100), nullable=False),
            sa.Column("email", sa.String(254), nullable=False),
            sa.Column("date", sa.Date, nullable=False),
            sa.Column("time", sa.Time, nullable=False),
            _timestamp(),
            sa.UniqueConstraint("date", "time"),
        )
        op.create_index("ix_bookings_owner_id", "bookings", ["owner_id"])
        op.create_index("ix_bookings_session_id", "bookings", ["session_id"])


def downgrade() -> None:
    op.drop_table("bookings")
    op.drop_table("documents")
