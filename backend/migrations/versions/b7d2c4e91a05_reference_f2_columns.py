"""F2: reference columns for T3.5 grouping and traceability (Ç-12; ERD deviations logged)

Revision ID: b7d2c4e91a05
Revises: a3c9e1f20b7d
Create Date: 2026-12-02
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "b7d2c4e91a05"
down_revision = "a3c9e1f20b7d"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("reference", sa.Column("project_id", sa.BigInteger(), nullable=False))
    op.create_foreign_key("fk_reference_project_id_project", "reference", "project", ["project_id"],
                          ["project_id"], ondelete="CASCADE")
    op.create_index(op.f("ix_reference_project_id"), "reference", ["project_id"], unique=False)
    op.add_column("reference", sa.Column("content_type", sa.Text(), nullable=True))
    op.add_column("reference", sa.Column("posted_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("reference", sa.Column("external_id", sa.Text(), nullable=True))
    op.add_column("reference", sa.Column("source_url", sa.Text(), nullable=True))
    op.add_column("reference", sa.Column("analysis_meta", postgresql.JSONB(astext_type=sa.Text()),
                                         server_default="{}", nullable=False))


def downgrade() -> None:
    for col in ("analysis_meta", "source_url", "external_id", "posted_at", "content_type"):
        op.drop_column("reference", col)
    op.drop_index(op.f("ix_reference_project_id"), table_name="reference")
    op.drop_constraint("fk_reference_project_id_project", "reference", type_="foreignkey")
    op.drop_column("reference", "project_id")
