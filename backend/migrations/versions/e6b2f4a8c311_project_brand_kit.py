"""F3x: project.brand_kit (style preset, brand colours, logo, manual intro/outro clips, end card; Ç-20)

Revision ID: e6b2f4a8c311
Revises: d5a1b3c7e202
Create Date: 2026-12-03
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "e6b2f4a8c311"
down_revision = "d5a1b3c7e202"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("project", sa.Column("brand_kit", postgresql.JSONB(astext_type=sa.Text()),
                                       server_default="{}", nullable=False))


def downgrade() -> None:
    op.drop_column("project", "brand_kit")
