"""F1: technical column clip.analysis_meta (R8 traceability; ERD deviation logged)

Revision ID: a3c9e1f20b7d
Revises: f71ceb28d40e
Create Date: 2026-12-02
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "a3c9e1f20b7d"
down_revision = "f71ceb28d40e"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("clip", sa.Column("analysis_meta", postgresql.JSONB(astext_type=sa.Text()),
                                    server_default="{}", nullable=False))


def downgrade() -> None:
    op.drop_column("clip", "analysis_meta")
