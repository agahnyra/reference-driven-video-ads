"""F4: separate `evaluation` schema for RQ1 coding and RQ2 blind ratings (Ç-6; not ERD entities)

Revision ID: c4e8f2a6d913
Revises: b7d2c4e91a05
Create Date: 2026-12-02
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "c4e8f2a6d913"
down_revision = "b7d2c4e91a05"
branch_labels = None
depends_on = None

S = "evaluation"


def _ts() -> list[sa.Column]:
    return [sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False)]


def _jsonb(name: str, default: str = "{}") -> sa.Column:
    return sa.Column(name, postgresql.JSONB(astext_type=sa.Text()), server_default=default, nullable=False)


def _index(table: str, col: str) -> None:
    op.create_index(f"ix_{S}_{table}_{col}", table, [col], unique=False, schema=S)


def upgrade() -> None:
    op.execute(f"CREATE SCHEMA IF NOT EXISTS {S}")

    op.create_table(
        "sample",
        sa.Column("sample_id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), server_default="open", nullable=False),
        sa.Column("seed", sa.BigInteger(), nullable=False),
        sa.Column("settings_version", sa.Text(), nullable=False),
        _jsonb("config"),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("created_by_id", sa.BigInteger(), nullable=True),
        *_ts(),
        sa.CheckConstraint("kind IN ('rq1', 'rq2')", name="ck_sample_kind"),
        sa.CheckConstraint("status IN ('draft', 'open', 'closed')", name="ck_sample_status"),
        sa.ForeignKeyConstraint(["created_by_id"], ["app_user.user_id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("sample_id"),
        schema=S,
    )
    _index("sample", "created_by_id")

    op.create_table(
        "sample_item",
        sa.Column("item_id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("sample_id", sa.BigInteger(), nullable=False),
        sa.Column("uid", sa.Text(), nullable=False),
        sa.Column("item_type", sa.Text(), nullable=False),
        sa.Column("clip_id", sa.BigInteger(), nullable=True),
        sa.Column("reference_id", sa.BigInteger(), nullable=True),
        sa.Column("category_id", sa.BigInteger(), nullable=True),
        sa.Column("category_name", sa.Text(), nullable=False),
        sa.Column("draw_index", sa.Integer(), nullable=False),
        _jsonb("model_answers"),
        sa.Column("model_version", sa.Text(), nullable=True),
        sa.Column("instruction_version", sa.Text(), nullable=True),
        _jsonb("media_ref"),
        _jsonb("context"),
        *_ts(),
        sa.CheckConstraint("item_type IN ('clip', 'reference')", name="ck_sample_item_item_type"),
        sa.ForeignKeyConstraint(["sample_id"], [f"{S}.sample.sample_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["clip_id"], ["clip.clip_id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["reference_id"], ["reference.reference_id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["category_id"], ["category.category_id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("item_id"),
        sa.UniqueConstraint("uid"),
        sa.UniqueConstraint("sample_id", "clip_id", name="uq_sample_item_clip"),
        sa.UniqueConstraint("sample_id", "reference_id", name="uq_sample_item_reference"),
        schema=S,
    )
    for col in ("sample_id", "clip_id", "reference_id", "category_id"):
        _index("sample_item", col)

    op.create_table(
        "participant",
        sa.Column("participant_id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("sample_id", sa.BigInteger(), nullable=False),
        sa.Column("code", sa.Text(), nullable=False),
        sa.Column("role", sa.Text(), nullable=False),
        sa.Column("token_nonce", sa.Text(), nullable=False),
        sa.Column("active", sa.Boolean(), server_default="true", nullable=False),
        _jsonb("consent"),
        sa.Column("consented_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("order_seed", sa.Text(), nullable=True),
        _jsonb("presentation_order", "[]"),
        *_ts(),
        sa.CheckConstraint("role IN ('coder', 'rater')", name="ck_participant_role"),
        sa.ForeignKeyConstraint(["sample_id"], [f"{S}.sample.sample_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("participant_id"),
        sa.UniqueConstraint("sample_id", "code", name="uq_participant_code"),
        schema=S,
    )
    _index("participant", "sample_id")

    op.create_table(
        "coding",
        sa.Column("coding_id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("participant_id", sa.BigInteger(), nullable=False),
        sa.Column("indicator", sa.Text(), nullable=False),
        sa.Column("unit", sa.Integer(), server_default="0", nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        *_ts(),
        sa.ForeignKeyConstraint(["item_id"], [f"{S}.sample_item.item_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["participant_id"], [f"{S}.participant.participant_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("coding_id"),
        sa.UniqueConstraint("item_id", "participant_id", "indicator", "unit", name="uq_coding"),
        schema=S,
    )
    _index("coding", "item_id")
    _index("coding", "participant_id")

    op.create_table(
        "consensus",
        sa.Column("consensus_id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("item_id", sa.BigInteger(), nullable=False),
        sa.Column("indicator", sa.Text(), nullable=False),
        sa.Column("unit", sa.Integer(), server_default="0", nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("method", sa.Text(), server_default="discussion", nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("entered_by_id", sa.BigInteger(), nullable=True),
        *_ts(),
        sa.ForeignKeyConstraint(["item_id"], [f"{S}.sample_item.item_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["entered_by_id"], ["app_user.user_id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("consensus_id"),
        sa.UniqueConstraint("item_id", "indicator", "unit", name="uq_consensus"),
        schema=S,
    )
    _index("consensus", "item_id")
    _index("consensus", "entered_by_id")

    op.create_table(
        "edit",
        sa.Column("edit_id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("sample_id", sa.BigInteger(), nullable=False),
        sa.Column("uid", sa.Text(), nullable=False),
        sa.Column("brief_id", sa.BigInteger(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("creative_id", sa.BigInteger(), nullable=True),
        sa.Column("file_path", sa.Text(), nullable=True),
        sa.Column("blind_path", sa.Text(), nullable=True),
        sa.Column("blind_status", sa.Text(), server_default="pending", nullable=False),
        sa.Column("blind_error", sa.Text(), nullable=True),
        sa.Column("production_seconds", sa.Float(), nullable=False),
        _jsonb("timing_meta"),
        sa.Column("editor_code", sa.Text(), nullable=True),
        sa.Column("category_id", sa.BigInteger(), nullable=True),
        sa.Column("category_name", sa.Text(), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        *_ts(),
        sa.CheckConstraint("kind IN ('auto', 'manual')", name="ck_edit_kind"),
        sa.CheckConstraint("blind_status IN ('pending', 'processing', 'ready', 'failed')",
                           name="ck_edit_blind_status"),
        sa.ForeignKeyConstraint(["sample_id"], [f"{S}.sample.sample_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["brief_id"], ["brief.brief_id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["creative_id"], ["creative.creative_id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["category_id"], ["category.category_id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("edit_id"),
        sa.UniqueConstraint("uid"),
        sa.UniqueConstraint("sample_id", "brief_id", "kind", name="uq_edit_brief_kind"),
        schema=S,
    )
    for col in ("sample_id", "brief_id", "creative_id", "category_id"):
        _index("edit", col)

    op.create_table(
        "rating",
        sa.Column("rating_id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("edit_id", sa.BigInteger(), nullable=False),
        sa.Column("participant_id", sa.BigInteger(), nullable=False),
        sa.Column("score", sa.Integer(), nullable=True),
        sa.Column("order_shown", sa.Integer(), nullable=False),
        sa.Column("shown_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("rated_at", sa.DateTime(timezone=True), nullable=True),
        *_ts(),
        sa.ForeignKeyConstraint(["edit_id"], [f"{S}.edit.edit_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["participant_id"], [f"{S}.participant.participant_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("rating_id"),
        sa.UniqueConstraint("edit_id", "participant_id", name="uq_rating"),
        schema=S,
    )
    _index("rating", "edit_id")
    _index("rating", "participant_id")


def downgrade() -> None:
    for table in ("rating", "edit", "consensus", "coding", "participant", "sample_item", "sample"):
        op.drop_table(table, schema=S)
    op.execute(f"DROP SCHEMA IF EXISTS {S}")
