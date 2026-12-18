"""F3x-5: media.processing_progress (technical: stage, per-request status, LLM cost of the run; ERD deviation)

Revision ID: f2a9c4d7e815
Revises: c3a7e5f1d208
Create Date: 2026-12-10
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "f2a9c4d7e815"
down_revision = "c3a7e5f1d208"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("media", sa.Column("processing_progress", postgresql.JSONB(astext_type=sa.Text()), nullable=True))


def downgrade() -> None:
    op.drop_column("media", "processing_progress")
