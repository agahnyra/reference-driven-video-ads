"""F1b: project.description / project.facts and brief.purpose / brief.target_audience / brief.avoid (Ç-34)

Revision ID: b2f6d9e4c1a7
Revises: a8d3f5c2b914
Create Date: 2026-12-04
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "b2f6d9e4c1a7"
down_revision = "a8d3f5c2b914"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("project", sa.Column("description", sa.Text(), nullable=True))
    op.add_column("project", sa.Column("facts", postgresql.JSONB(astext_type=sa.Text()), nullable=True))
    op.add_column("brief", sa.Column("purpose", sa.Text(), nullable=True))
    op.add_column("brief", sa.Column("target_audience", sa.Text(), nullable=True))
    op.add_column("brief", sa.Column("avoid", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("brief", "avoid")
    op.drop_column("brief", "target_audience")
    op.drop_column("brief", "purpose")
    op.drop_column("project", "facts")
    op.drop_column("project", "description")
