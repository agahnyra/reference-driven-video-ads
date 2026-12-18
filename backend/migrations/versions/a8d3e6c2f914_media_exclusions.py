"""F3x-5: media.exclusions (time spans of a media that never reach the library or a plan: third-party content
or personal data seen on a screen or printed surface, set by the screen-content check or by a user; ERD deviation)

Revision ID: a8d3e6c2f914
Revises: f2a9c4d7e815
Create Date: 2026-12-10
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "a8d3e6c2f914"
down_revision = "f2a9c4d7e815"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("media", sa.Column("exclusions", postgresql.JSONB(astext_type=sa.Text()), nullable=True))


def downgrade() -> None:
    op.drop_column("media", "exclusions")
