"""ERD entities mapped 1:1 to PostgreSQL.

Naming follows the ERD exactly; the only rename is USER -> app_user (reserved word).
Columns that are not in the ERD (created_at/updated_at, password_hash, ...) are technical additions.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.db import Base


def _check(col: str, values: list[str]) -> CheckConstraint:
    allowed = ", ".join(f"'{v}'" for v in values)
    return CheckConstraint(f"{col} IN ({allowed})", name=f"ck_{col}")


class Timestamps:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


def pk(name: str) -> Mapped[int]:
    return mapped_column(name, BigInteger, primary_key=True, autoincrement=True)


def fk(target: str, nullable: bool = False, ondelete: str = "CASCADE") -> Mapped[Any]:
    return mapped_column(BigInteger, ForeignKey(target, ondelete=ondelete), nullable=nullable, index=True)


JSON = JSONB


# --------------------------------------------------------------------------- users, categories, projects
class User(Timestamps, Base):
    __tablename__ = "app_user"
    __table_args__ = (_check("role", ["admin", "creative", "media_buyer"]),)

    user_id: Mapped[int] = pk("user_id")
    full_name: Mapped[str] = mapped_column(Text)
    email: Mapped[str] = mapped_column(Text, unique=True)
    role: Mapped[str] = mapped_column(Text)
    # technical
    password_hash: Mapped[str] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")


class Category(Timestamps, Base):
    __tablename__ = "category"
    __table_args__ = (_check("conversion_type", ["install", "purchase", "visit"]),)

    category_id: Mapped[int] = pk("category_id")
    name: Mapped[str] = mapped_column(Text, unique=True)
    term_mapping: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    conversion_type: Mapped[str] = mapped_column(Text)


class Project(Timestamps, Base):
    __tablename__ = "project"

    project_id: Mapped[int] = pk("project_id")
    user_id: Mapped[int] = fk("app_user.user_id", ondelete="RESTRICT")
    category_id: Mapped[int] = fk("category.category_id", ondelete="RESTRICT")
    name: Mapped[str] = mapped_column(Text)
    # not in the ERD: style preset, brand colours, logo, manual intro/outro clips, end card switch
    brand_kit: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    # not in the ERD: plain-language project information and the user-verified facts an ad may state
    description: Mapped[str | None] = mapped_column(Text)
    facts: Mapped[list | None] = mapped_column(JSON)

    category: Mapped[Category] = relationship(lazy="joined")


# --------------------------------------------------------------------------- media (D2), clips (D3)
class Media(Timestamps, Base):
    __tablename__ = "media"
    __table_args__ = (
        _check("type", ["video", "photo", "logo", "audio"]),
        _check("processing_status", ["uploaded", "processing", "ready", "failed"]),
    )

    media_id: Mapped[int] = pk("media_id")
    project_id: Mapped[int] = fk("project.project_id")
    type: Mapped[str] = mapped_column(Text)
    file_path: Mapped[str] = mapped_column(Text)
    proxy_path: Mapped[str | None] = mapped_column(Text)
    duration_sec: Mapped[float | None] = mapped_column(Float)
    frame_rate: Mapped[float | None] = mapped_column(Float)
    resolution: Mapped[str | None] = mapped_column(Text)
    rights_cleared: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    beats: Mapped[list | None] = mapped_column(JSON)
    # technical
    original_filename: Mapped[str | None] = mapped_column(Text)
    processing_status: Mapped[str] = mapped_column(Text, default="uploaded", server_default="uploaded")
    processing_error: Mapped[str | None] = mapped_column(Text)
    # technical: stage progress of the processing run, per analysis request, LLM cost (resume)
    processing_progress: Mapped[dict | None] = mapped_column(JSON)
    # ERD deviation: spans that never reach the library or a plan (third-party content or personal data on a
    # screen, set by the screen-content check or a user) [{start, end, reason, source, ...}], media seconds
    exclusions: Mapped[list | None] = mapped_column(JSON)


class Shot(Timestamps, Base):
    __tablename__ = "shot"

    shot_id: Mapped[int] = pk("shot_id")
    media_id: Mapped[int] = fk("media.media_id")
    order_index: Mapped[int] = mapped_column(Integer)
    start_time: Mapped[float] = mapped_column(Float)
    end_time: Mapped[float] = mapped_column(Float)


class Clip(Timestamps, Base):
    __tablename__ = "clip"
    __table_args__ = (_check("library_status", ["included", "excluded"]),)

    clip_id: Mapped[int] = pk("clip_id")
    shot_id: Mapped[int] = fk("shot.shot_id")
    start_time: Mapped[float] = mapped_column(Float)
    end_time: Mapped[float] = mapped_column(Float)
    description: Mapped[str | None] = mapped_column(Text)
    tags: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    indicator_responses: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    rationales: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    hook_types: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    feature_scores: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    library_status: Mapped[str] = mapped_column(Text, default="included", server_default="included")
    model_version: Mapped[str | None] = mapped_column(Text)
    # technical (R8): instruction/rule versions, provider, input mode, correction rounds, LLM logs,
    # exclusion reason, goal used for ROLE_SCORE
    analysis_meta: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")


class RoleScore(Timestamps, Base):
    __tablename__ = "role_score"
    __table_args__ = (_check("role", ["hook", "establishing", "feature", "usage", "climax", "closing"]),)

    clip_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("clip.clip_id", ondelete="CASCADE"), primary_key=True
    )
    role: Mapped[str] = mapped_column(Text, primary_key=True)
    score: Mapped[float] = mapped_column(Float)


# --------------------------------------------------------------------------- references and profiles (D6)
class Competitor(Timestamps, Base):
    __tablename__ = "competitor"

    competitor_id: Mapped[int] = pk("competitor_id")
    project_id: Mapped[int] = fk("project.project_id")
    brand_name: Mapped[str] = mapped_column(Text)
    product_name: Mapped[str | None] = mapped_column(Text)
    meta_page_ids: Mapped[list] = mapped_column(JSON, default=list, server_default="[]")
    subreddits: Mapped[list] = mapped_column(JSON, default=list, server_default="[]")
    x_accounts: Mapped[list] = mapped_column(JSON, default=list, server_default="[]")


class Profile(Timestamps, Base):
    __tablename__ = "profile"
    __table_args__ = (_check("approval_status", ["candidate", "approved", "rejected"]),)

    profile_id: Mapped[int] = pk("profile_id")
    category_id: Mapped[int] = fk("category.category_id", ondelete="RESTRICT")
    name: Mapped[str] = mapped_column(Text)
    role_sequence: Mapped[list] = mapped_column(JSON, default=list, server_default="[]")
    slot_durations: Mapped[list] = mapped_column(JSON, default=list, server_default="[]")
    cut_frequency: Mapped[float | None] = mapped_column(Float)
    dominant_hook_type: Mapped[str | None] = mapped_column(Text)
    dominant_emotion: Mapped[str | None] = mapped_column(Text)
    music_tempo: Mapped[float | None] = mapped_column(Float)
    audio_profile: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    summary_sentence: Mapped[str | None] = mapped_column(Text)
    approval_status: Mapped[str] = mapped_column(Text, default="candidate", server_default="candidate")
    # technical
    model_version: Mapped[str | None] = mapped_column(Text)
    # technical (ERD deviation): validity check result (valid, reasons, warnings, rules version) and the
    # status history; a profile that fails the check cannot be approved
    profile_meta: Mapped[dict | None] = mapped_column(JSON)


class Brief(Timestamps, Base):
    __tablename__ = "brief"
    __table_args__ = (
        _check("goal", ["sharing", "skippable", "awareness", "conversion"]),
        _check("audio_mode", ["original", "user", "ai"]),
    )

    brief_id: Mapped[int] = pk("brief_id")
    project_id: Mapped[int] = fk("project.project_id")
    profile_id: Mapped[int | None] = fk("profile.profile_id", nullable=True, ondelete="SET NULL")
    product_name: Mapped[str] = mapped_column(Text)
    brand_name: Mapped[str] = mapped_column(Text)
    channels: Mapped[list] = mapped_column(JSON, default=list, server_default="[]")
    content_types: Mapped[list] = mapped_column(JSON, default=list, server_default="[]")
    goal: Mapped[str] = mapped_column(Text)
    new_or_expensive: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    cta_text: Mapped[str | None] = mapped_column(Text)
    logo_path: Mapped[str | None] = mapped_column(Text)
    publish_preference: Mapped[str | None] = mapped_column(Text)
    audio_mode: Mapped[str] = mapped_column(Text, default="original", server_default="original")
    voiceover: Mapped[dict | None] = mapped_column(JSON)
    # not in the ERD: target length (R1)
    target_sec: Mapped[int] = mapped_column(Integer)
    # not in the ERD: key message, audience and things the ad must not say or show
    purpose: Mapped[str | None] = mapped_column(Text)
    target_audience: Mapped[str | None] = mapped_column(Text)
    avoid: Mapped[str | None] = mapped_column(Text)
    # not in the ERD: language of all copy (voiceover, on-screen text, headline, CTA, subtitles); allowed codes and
    # the default in brief_context.json -> language ('en' is also the backfill value for existing rows)
    language: Mapped[str] = mapped_column(Text, default="en", server_default="en")


class Reference(Timestamps, Base):
    __tablename__ = "reference"
    __table_args__ = (_check("source_type", ["competitor", "winner"]),)

    reference_id: Mapped[int] = pk("reference_id")
    competitor_id: Mapped[int | None] = fk("competitor.competitor_id", nullable=True, ondelete="SET NULL")
    creative_id: Mapped[int | None] = fk("creative.creative_id", nullable=True, ondelete="SET NULL")
    profile_id: Mapped[int | None] = fk("profile.profile_id", nullable=True, ondelete="SET NULL")
    platform: Mapped[str] = mapped_column(Text)
    source_type: Mapped[str] = mapped_column(Text)
    media_path: Mapped[str | None] = mapped_column(Text)
    perceptual_summary: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    success_score: Mapped[float | None] = mapped_column(Float)
    role_sequence: Mapped[list] = mapped_column(JSON, default=list, server_default="[]")
    hook_types: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    dominant_emotion: Mapped[str | None] = mapped_column(Text)
    cuts_per_10s: Mapped[float | None] = mapped_column(Float)
    music_bpm: Mapped[float | None] = mapped_column(Float)
    # technical
    model_version: Mapped[str | None] = mapped_column(Text)
    # not in the ERD: T3.5 percentile groups (content type, age group) and the category link of winners
    project_id: Mapped[int] = fk("project.project_id")
    content_type: Mapped[str | None] = mapped_column(Text)
    posted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # technical: collected post id (never a user name), Meta snapshot link, analysis versions (R8)
    external_id: Mapped[str | None] = mapped_column(Text)
    source_url: Mapped[str | None] = mapped_column(Text)
    analysis_meta: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")


class ReferenceMetric(Timestamps, Base):
    __tablename__ = "reference_metric"

    metric_id: Mapped[int] = pk("metric_id")
    reference_id: Mapped[int] = fk("reference.reference_id")
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    signal: Mapped[str] = mapped_column(Text)
    value: Mapped[float] = mapped_column(Float)


# --------------------------------------------------------------------------- plans (D4), creatives (D5)
class Creative(Timestamps, Base):
    __tablename__ = "creative"
    __table_args__ = (
        _check("type", ["video", "visual"]),
        _check("approval_status", ["pending", "approved", "rejected"]),
    )

    creative_id: Mapped[int] = pk("creative_id")
    brief_id: Mapped[int] = fk("brief.brief_id")
    plan_id: Mapped[int | None] = fk("plan.plan_id", nullable=True, ondelete="SET NULL")
    type: Mapped[str] = mapped_column(Text)
    channel: Mapped[str | None] = mapped_column(Text)
    aspect_ratio: Mapped[str | None] = mapped_column(Text)
    file_path: Mapped[str | None] = mapped_column(Text)
    edit_report_path: Mapped[str | None] = mapped_column(Text)
    approval_status: Mapped[str] = mapped_column(Text, default="pending", server_default="pending")


class Plan(Timestamps, Base):
    __tablename__ = "plan"
    __table_args__ = (_check("status", ["draft", "approved"]),)

    plan_id: Mapped[int] = pk("plan_id")
    brief_id: Mapped[int] = fk("brief.brief_id")
    parent_plan_id: Mapped[int | None] = fk("plan.plan_id", nullable=True, ondelete="SET NULL")
    channel: Mapped[str] = mapped_column(Text)
    content_type: Mapped[str | None] = mapped_column(Text)
    total_sec: Mapped[float | None] = mapped_column(Float)
    variation_axis: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, default="draft", server_default="draft")
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # technical (R6, R8, R10): template, candidates, rule issues, LLM logs, change log, timing
    plan_meta: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")


class Sequence(Timestamps, Base):
    __tablename__ = "sequence"

    sequence_id: Mapped[int] = pk("sequence_id")
    plan_id: Mapped[int] = fk("plan.plan_id")
    role: Mapped[str] = mapped_column(Text)
    order_index: Mapped[int] = mapped_column(Integer)
    purpose: Mapped[str | None] = mapped_column(Text)


class Slot(Timestamps, Base):
    __tablename__ = "slot"

    slot_id: Mapped[int] = pk("slot_id")
    sequence_id: Mapped[int] = fk("sequence.sequence_id")
    clip_id: Mapped[int] = fk("clip.clip_id", ondelete="RESTRICT")
    order_index: Mapped[int] = mapped_column(Integer)
    in_point: Mapped[float] = mapped_column(Float)
    out_point: Mapped[float] = mapped_column(Float)
    rationale: Mapped[str | None] = mapped_column(Text)
    on_screen_text: Mapped[str | None] = mapped_column(Text)
    # technical
    model_version: Mapped[str | None] = mapped_column(Text)
    # edit decisions from the edit tool catalog (treatments, transition_out, source, rationale); null = recipe
    edit: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class Feedback(Timestamps, Base):
    __tablename__ = "feedback"

    feedback_id: Mapped[int] = pk("feedback_id")
    slot_id: Mapped[int] = fk("slot.slot_id")
    suggested_clip_id: Mapped[int | None] = fk("clip.clip_id", nullable=True, ondelete="SET NULL")
    selected_clip_id: Mapped[int | None] = fk("clip.clip_id", nullable=True, ondelete="SET NULL")
    type: Mapped[str] = mapped_column(Text)


# --------------------------------------------------------------------------- publications (D7)
class PlatformAccount(Timestamps, Base):
    __tablename__ = "platform_account"

    account_id: Mapped[int] = pk("account_id")
    platform: Mapped[str] = mapped_column(Text)
    account_identifier: Mapped[str] = mapped_column(Text)
    access_token: Mapped[str | None] = mapped_column(Text)  # Fernet-encrypted (R9)
    daily_budget_cap: Mapped[float | None] = mapped_column(Float)


class Publication(Timestamps, Base):
    __tablename__ = "publication"
    __table_args__ = (_check("type", ["organic", "ad"]), _check("status", ["PAUSED", "ACTIVE"]))

    publication_id: Mapped[int] = pk("publication_id")
    creative_id: Mapped[int] = fk("creative.creative_id")
    account_id: Mapped[int] = fk("platform_account.account_id", ondelete="RESTRICT")
    activated_by_id: Mapped[int | None] = fk("app_user.user_id", nullable=True, ondelete="SET NULL")
    type: Mapped[str] = mapped_column(Text)
    platform_post_id: Mapped[str | None] = mapped_column(Text)
    campaign_id: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, default="PAUSED", server_default="PAUSED")
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    is_winner: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")


class PublicationMetric(Timestamps, Base):
    __tablename__ = "publication_metric"

    metric_id: Mapped[int] = pk("metric_id")
    publication_id: Mapped[int] = fk("publication.publication_id")
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    impressions: Mapped[int | None] = mapped_column(BigInteger)
    plays_3s: Mapped[int | None] = mapped_column(BigInteger)
    thruplay: Mapped[int | None] = mapped_column(BigInteger)
    clicks: Mapped[int | None] = mapped_column(BigInteger)
    conversions: Mapped[int | None] = mapped_column(BigInteger)
    spend: Mapped[float | None] = mapped_column(Float)


# --------------------------------------------------------------------------- audio (D9)
class AudioPlan(Timestamps, Base):
    __tablename__ = "audio_plan"
    __table_args__ = (_check("mode", ["ai", "manual"]),)

    audio_plan_id: Mapped[int] = pk("audio_plan_id")
    plan_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("plan.plan_id", ondelete="CASCADE"), unique=True, index=True
    )
    mode: Mapped[str] = mapped_column(Text, default="manual", server_default="manual")
    source_audio: Mapped[str | None] = mapped_column(Text)
    voiceover_script: Mapped[str | None] = mapped_column(Text)
    subtitle_path: Mapped[str | None] = mapped_column(Text)
    lufs_target: Mapped[float | None] = mapped_column(Float)


class AudioFile(Timestamps, Base):
    __tablename__ = "audio_file"
    __table_args__ = (_check("type", ["music", "sfx", "voiceover"]),)

    audio_file_id: Mapped[int] = pk("audio_file_id")
    type: Mapped[str] = mapped_column(Text)
    source: Mapped[str | None] = mapped_column(Text)
    license: Mapped[str] = mapped_column(Text)
    attribution_text: Mapped[str | None] = mapped_column(Text)
    bpm: Mapped[float | None] = mapped_column(Float)
    file_path: Mapped[str] = mapped_column(Text)


class AudioItem(Timestamps, Base):
    __tablename__ = "audio_item"

    audio_item_id: Mapped[int] = pk("audio_item_id")
    audio_plan_id: Mapped[int] = fk("audio_plan.audio_plan_id")
    audio_file_id: Mapped[int] = fk("audio_file.audio_file_id", ondelete="RESTRICT")
    start_time: Mapped[float] = mapped_column(Float)
    end_time: Mapped[float] = mapped_column(Float)
    level_db: Mapped[float | None] = mapped_column(Float)


ERD_TABLES = {
    "USER": "app_user", "CATEGORY": "category", "PROJECT": "project", "MEDIA": "media", "SHOT": "shot",
    "COMPETITOR": "competitor", "PROFILE": "profile", "BRIEF": "brief", "CLIP": "clip",
    "ROLE_SCORE": "role_score", "REFERENCE": "reference", "REFERENCE_METRIC": "reference_metric",
    "CREATIVE": "creative", "PLAN": "plan", "SEQUENCE": "sequence", "SLOT": "slot", "FEEDBACK": "feedback",
    "PUBLICATION": "publication", "PUBLICATION_METRIC": "publication_metric",
    "PLATFORM_ACCOUNT": "platform_account", "AUDIO_PLAN": "audio_plan", "AUDIO_ITEM": "audio_item",
    "AUDIO_FILE": "audio_file",
}
