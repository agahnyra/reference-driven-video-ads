"""F3: technical column plan.plan_meta (template, candidates, rule issues, change log, timing; R6, R8, R10)

Revision ID: d5a1b3c7e202
Revises: c4e8f2a6d913
Create Date: 2026-12-02
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "d5a1b3c7e202"
down_revision = "c4e8f2a6d913"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("plan", sa.Column("plan_meta", postgresql.JSONB(astext_type=sa.Text()),
                                    server_default="{}", nullable=False))


def downgrade() -> None:
    op.drop_column("plan", "plan_meta")
