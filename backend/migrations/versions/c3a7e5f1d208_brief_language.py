"""brief.language: the language of all copy, 'en' | 'tr' (Ç-35)

Existing briefs get 'en' (the behaviour before this field existed).

Revision ID: c3a7e5f1d208
Revises: b2f6d9e4c1a7
Create Date: 2026-12-04
"""
import sqlalchemy as sa
from alembic import op

revision = "c3a7e5f1d208"
down_revision = "b2f6d9e4c1a7"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("brief", sa.Column("language", sa.Text(), nullable=False, server_default="en"))


def downgrade() -> None:
    op.drop_column("brief", "language")
