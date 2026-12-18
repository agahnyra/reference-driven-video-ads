"""profile.profile_meta (technical: validity check result and status history; ERD deviation)

Revision ID: b7e4d2a9c613
Revises: a8d3e6c2f914
Create Date: 2026-12-18
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "b7e4d2a9c613"
down_revision = "a8d3e6c2f914"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("profile", sa.Column("profile_meta", postgresql.JSONB(astext_type=sa.Text()), nullable=True))


def downgrade() -> None:
    op.drop_column("profile", "profile_meta")
