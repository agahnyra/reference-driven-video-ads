"""Evaluation data (report §3.4 data set d: annotations and ratings) in the separate schema ``evaluation``
(Ç-6). These are research records, not ERD entities

Participants are pseudonymous (code such as C01 or R07): no names or e-mail addresses are stored (§3.7, KVKK).
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.models.entities import Timestamps

SCHEMA = "evaluation"


def _check(col: str, values: list[str], table: str) -> CheckConstraint:
    allowed = ", ".join(f"'{v}'" for v in values)
    return CheckConstraint(f"{col} IN ({allowed})", name=f"ck_{table}_{col}")


def _pk(name: str) -> Mapped[int]:
    return mapped_column(name, BigInteger, primary_key=True, autoincrement=True)


def _fk(target: str, nullable: bool = False, ondelete: str = "CASCADE"):
    return mapped_column(BigInteger, ForeignKey(target, ondelete=ondelete), nullable=nullable, index=True)


class EvalSample(Timestamps, Base):
    """One RQ1 coding sample (60 clips + 20 references) or one RQ2 rating study (15 briefs)."""

    __tablename__ = "sample"
    __table_args__ = (
        _check("kind", ["rq1", "rq2"], "sample"),
        _check("status", ["draft", "open", "closed"], "sample"),
        {"schema": SCHEMA},
    )

    sample_id: Mapped[int] = _pk("sample_id")
    kind: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, default="open", server_default="open")
    seed: Mapped[int] = mapped_column(BigInteger)
    settings_version: Mapped[str] = mapped_column(Text)
    # frozen at creation: sample sizes, allocation per category, model versions, question catalogue
    config: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    notes: Mapped[str | None] = mapped_column(Text)
    created_by_id: Mapped[int | None] = _fk("app_user.user_id", nullable=True, ondelete="SET NULL")


class EvalSampleItem(Timestamps, Base):
    """RQ1 unit of coding: a clip or a reference, with the model answers frozen at sampling time."""

    __tablename__ = "sample_item"
    __table_args__ = (
        _check("item_type", ["clip", "reference"], "sample_item"),
        UniqueConstraint("sample_id", "clip_id", name="uq_sample_item_clip"),
        UniqueConstraint("sample_id", "reference_id", name="uq_sample_item_reference"),
        {"schema": SCHEMA},
    )

    item_id: Mapped[int] = _pk("item_id")
    sample_id: Mapped[int] = _fk(f"{SCHEMA}.sample.sample_id")
    uid: Mapped[str] = mapped_column(Text, unique=True)  # opaque id shown to coders
    item_type: Mapped[str] = mapped_column(Text)
    clip_id: Mapped[int | None] = _fk("clip.clip_id", nullable=True, ondelete="SET NULL")
    reference_id: Mapped[int | None] = _fk("reference.reference_id", nullable=True, ondelete="SET NULL")
    category_id: Mapped[int | None] = _fk("category.category_id", nullable=True, ondelete="SET NULL")
    category_name: Mapped[str] = mapped_column(Text)
    draw_index: Mapped[int] = mapped_column(Integer)
    model_answers: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    model_version: Mapped[str | None] = mapped_column(Text)
    instruction_version: Mapped[str | None] = mapped_column(Text)
    media_ref: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")  # never sent to coders
    context: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")  # same context as the model


class EvalParticipant(Timestamps, Base):
    """Pseudonymous coder (RQ1) or rater (RQ2). Access by a signed link, not an app account."""

    __tablename__ = "participant"
    __table_args__ = (
        _check("role", ["coder", "rater"], "participant"),
        UniqueConstraint("sample_id", "code", name="uq_participant_code"),
        {"schema": SCHEMA},
    )

    participant_id: Mapped[int] = _pk("participant_id")
    sample_id: Mapped[int] = _fk(f"{SCHEMA}.sample.sample_id")
    code: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(Text)
    token_nonce: Mapped[str] = mapped_column(Text)
    active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    consent: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    consented_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    order_seed: Mapped[str | None] = mapped_column(Text)
    presentation_order: Mapped[list] = mapped_column(JSONB, default=list, server_default="[]")


class EvalCoding(Timestamps, Base):
    """One coder answer to one indicator question of one item (unit = shot number for per-shot roles)."""

    __tablename__ = "coding"
    __table_args__ = (
        UniqueConstraint("item_id", "participant_id", "indicator", "unit", name="uq_coding"),
        {"schema": SCHEMA},
    )

    coding_id: Mapped[int] = _pk("coding_id")
    item_id: Mapped[int] = _fk(f"{SCHEMA}.sample_item.item_id")
    participant_id: Mapped[int] = _fk(f"{SCHEMA}.participant.participant_id")
    indicator: Mapped[str] = mapped_column(Text)
    unit: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    answer: Mapped[str] = mapped_column(Text)


class EvalConsensus(Timestamps, Base):
    """Consensus label of the two coders where they disagreed (agreements are the consensus by definition)."""

    __tablename__ = "consensus"
    __table_args__ = (
        UniqueConstraint("item_id", "indicator", "unit", name="uq_consensus"),
        {"schema": SCHEMA},
    )

    consensus_id: Mapped[int] = _pk("consensus_id")
    item_id: Mapped[int] = _fk(f"{SCHEMA}.sample_item.item_id")
    indicator: Mapped[str] = mapped_column(Text)
    unit: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    answer: Mapped[str] = mapped_column(Text)
    method: Mapped[str] = mapped_column(Text, default="discussion", server_default="discussion")
    note: Mapped[str | None] = mapped_column(Text)
    entered_by_id: Mapped[int | None] = _fk("app_user.user_id", nullable=True, ondelete="SET NULL")


class EvalEdit(Timestamps, Base):
    """RQ2: the automatic or the manual edit of one brief, with its production time."""

    __tablename__ = "edit"
    __table_args__ = (
        _check("kind", ["auto", "manual"], "edit"),
        _check("blind_status", ["pending", "processing", "ready", "failed"], "edit"),
        UniqueConstraint("sample_id", "brief_id", "kind", name="uq_edit_brief_kind"),
        {"schema": SCHEMA},
    )

    edit_id: Mapped[int] = _pk("edit_id")
    sample_id: Mapped[int] = _fk(f"{SCHEMA}.sample.sample_id")
    uid: Mapped[str] = mapped_column(Text, unique=True)  # opaque id shown to raters
    brief_id: Mapped[int] = _fk("brief.brief_id", ondelete="RESTRICT")
    kind: Mapped[str] = mapped_column(Text)
    creative_id: Mapped[int | None] = _fk("creative.creative_id", nullable=True, ondelete="SET NULL")
    file_path: Mapped[str | None] = mapped_column(Text)  # manual upload (storage-relative)
    blind_path: Mapped[str | None] = mapped_column(Text)  # normalised copy served to raters
    blind_status: Mapped[str] = mapped_column(Text, default="pending", server_default="pending")
    blind_error: Mapped[str | None] = mapped_column(Text)
    production_seconds: Mapped[float] = mapped_column(Float)
    timing_meta: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    editor_code: Mapped[str | None] = mapped_column(Text)  # pseudonymous code of the manual editor
    category_id: Mapped[int | None] = _fk("category.category_id", nullable=True, ondelete="SET NULL")
    category_name: Mapped[str] = mapped_column(Text)
    notes: Mapped[str | None] = mapped_column(Text)


class EvalRating(Timestamps, Base):
    """RQ2: one blind rating (score on the configured scale) of one edit by one rater."""

    __tablename__ = "rating"
    __table_args__ = (
        UniqueConstraint("edit_id", "participant_id", name="uq_rating"),
        {"schema": SCHEMA},
    )

    rating_id: Mapped[int] = _pk("rating_id")
    edit_id: Mapped[int] = _fk(f"{SCHEMA}.edit.edit_id")
    participant_id: Mapped[int] = _fk(f"{SCHEMA}.participant.participant_id")
    score: Mapped[int | None] = mapped_column(Integer)
    order_shown: Mapped[int] = mapped_column(Integer)
    shown_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    rated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


EVALUATION_TABLES = [m.__table__.fullname for m in (EvalSample, EvalSampleItem, EvalParticipant, EvalCoding,
                                                   EvalConsensus, EvalEdit, EvalRating)]
