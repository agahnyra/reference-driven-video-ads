"""F3x-3: slot.edit (edit decisions per slot from the edit tool catalog: treatments, transition_out; ERD deviation)

Revision ID: a8d3f5c2b914
Revises: e6b2f4a8c311
Create Date: 2026-12-03
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "a8d3f5c2b914"
down_revision = "e6b2f4a8c311"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("slot", sa.Column("edit", postgresql.JSONB(astext_type=sa.Text()), nullable=True))


def downgrade() -> None:
    op.drop_column("slot", "edit")
