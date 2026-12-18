"""DFD 1.0 Create Brief — request/response schemas (R1)."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.core.rules import load_settings

Role = Literal["admin", "creative", "media_buyer"]
Goal = Literal["sharing", "skippable", "awareness", "conversion"]
AudioMode = Literal["original", "user", "ai"]
ConversionType = Literal["install", "purchase", "visit"]


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class UserOut(ORM):
    user_id: int
    full_name: str
    email: str
    role: Role
    is_active: bool
    created_at: datetime


class UserCreate(BaseModel):
    full_name: str = Field(min_length=1)
    email: EmailStr
    role: Role
    password: str = Field(min_length=8)


class UserPatch(BaseModel):
    full_name: str | None = None
    role: Role | None = None
    password: str | None = Field(default=None, min_length=8)
    is_active: bool | None = None


class LoginIn(BaseModel):
    email: str
    password: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class CategoryIn(BaseModel):
    name: str = Field(min_length=1)
    term_mapping: dict[str, str] = Field(default_factory=dict)
    conversion_type: ConversionType


class CategoryPatch(BaseModel):
    name: str | None = None
    term_mapping: dict[str, str] | None = None
    conversion_type: ConversionType | None = None


class CategoryOut(ORM):
    category_id: int
    name: str
    term_mapping: dict
    conversion_type: ConversionType


# ----------------------------------------------------------------- brief/project context (Ç-34)
def _limit(key: str) -> int:
    return int(load_settings("brief_context").get("limits")[key])


def clean_text(value: str | None, limit_key: str) -> str | None:
    """Strip whitespace; an empty string becomes NULL; longer than the settings limit is a validation error."""
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    n = _limit(limit_key)
    if len(value) > n:
        raise ValueError(f"at most {n} characters")
    return value


def clean_facts(value: list[str] | None) -> list[str] | None:
    """Strip every fact and drop empty ones; no facts left becomes NULL; count and length limits from settings."""
    if value is None:
        return None
    facts = [f.strip() for f in value if f and f.strip()]
    if not facts:
        return None
    most, n = _limit("project_facts_max"), _limit("project_fact_max_chars")
    if len(facts) > most:
        raise ValueError(f"at most {most} facts")
    long = [i for i, f in enumerate(facts) if len(f) > n]
    if long:
        raise ValueError(f"a fact has at most {n} characters (fact {long[0] + 1})")
    return facts


class ProjectInfo(BaseModel):
    """PROJECT.description and PROJECT.facts: what the product is, and the statements the user confirms are true
    (the only product claims generated copy may make, R9)."""
    description: str | None = None
    facts: list[str] | None = None

    @field_validator("description")
    @classmethod
    def _description(cls, v: str | None) -> str | None:
        return clean_text(v, "project_description_max_chars")

    @field_validator("facts")
    @classmethod
    def _facts(cls, v: list[str] | None) -> list[str] | None:
        return clean_facts(v)


def language_options() -> dict:
    """Allowed brief languages {code: {label, prompt_name}} (brief_context.json -> language, Ç-35)."""
    return load_settings("brief_context").get("language")["options"]


def default_language() -> str:
    return load_settings("brief_context").get("language")["default"]


def check_language(value: str | None) -> str:
    """A known language code (422 otherwise); never NULL (BRIEF.language is NOT NULL)."""
    allowed = language_options()
    if value not in allowed:
        raise ValueError(f"unknown language {value!r}; allowed: {sorted(allowed)}")
    return value


class BriefContextFields(BaseModel):
    """BRIEF.purpose, BRIEF.target_audience, BRIEF.avoid (all optional free text)."""
    purpose: str | None = None
    target_audience: str | None = None
    avoid: str | None = None

    @field_validator("purpose", "target_audience", "avoid")
    @classmethod
    def _text(cls, v: str | None, info) -> str | None:
        return clean_text(v, f"{info.field_name}_max_chars")


class ProjectIn(ProjectInfo):
    name: str = Field(min_length=1)
    category_id: int


class ProjectPatch(ProjectInfo):
    name: str | None = Field(default=None, min_length=1)


HEX = r"^#[0-9A-Fa-f]{6}$"


class EndCardKit(BaseModel):
    """PROJECT.brand_kit.end_card (deviation Ç-23): a ready variant, optional replacements of its
    layout / background / animation / single components, the CTA style, the card length and the copy."""
    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    variant: str | None = None
    layout: str | None = None
    background: str | None = None
    animation: str | None = None
    cta_style: str | None = None
    components: dict[str, bool] | None = None
    sec: float | None = None
    tagline: str | None = None
    cta_text: str | None = None
    platforms: list[str] | None = None
    background_media_id: int | None = None


class BrandKit(BaseModel):
    """PROJECT.brand_kit (deviations Ç-20, Ç-23): look preset, text style, brand colours,
    logo, manual intro/outro clips (Ç-21) and the end card (on/off, or a modular end-card kit). Every key is optional;
    missing keys fall back to style.json / text_styles.json / end_cards.json."""
    model_config = ConfigDict(extra="forbid")

    style_preset: str | None = None
    text_style: str | None = None
    primary_color: str | None = Field(default=None, pattern=HEX)
    on_primary_color: str | None = Field(default=None, pattern=HEX)
    secondary_color: str | None = Field(default=None, pattern=HEX)
    logo_media_id: int | None = None
    intro_clip_id: int | None = None
    outro_clip_id: int | None = None
    end_card: bool | EndCardKit | None = None
    edit_profile: str | None = None  # edit_tools.json -> profiles (below plan decisions and render override)
    look: str | None = None  # edit_tools.json -> looks
    # read by render QA N-13 (category_by) and planning (selection n13_comprehension): the category noun a cold
    # viewer must read within 3 s when the product name does not end in it (e.g. 'deckbuilder')
    category_noun: str | None = Field(default=None, min_length=1, max_length=40)


class BrandKitOut(BaseModel):
    brand_kit: BrandKit
    presets: list[str]
    defaults: dict
    options: dict = Field(default_factory=dict)  # text styles, end-card parts, copy suggestions, limits (panel)


class BrandKitPreview(BaseModel):
    """Still preview of a text style or an end card with an unsaved brand kit."""
    brand_kit: BrandKit = Field(default_factory=BrandKit)
    kind: Literal["text", "end_card"] = "text"
    aspect_ratio: str = "9:16"
    channel: str = "instagram_reels"
    text: str | None = None
    text_style: str | None = None
    end_card_variant: str | None = None


class ProjectOut(ORM):
    project_id: int
    user_id: int
    category_id: int
    name: str
    description: str | None = None
    facts: list[str] | None = None
    created_at: datetime
    updated_at: datetime  # version stamp (Ç-5 technical column)
    category: CategoryOut


class Voiceover(BaseModel):
    lang: str
    voice: str


class BriefIn(BriefContextFields):
    language: str = Field(default_factory=default_language)  # Ç-35: language of all copy
    product_name: str = Field(min_length=1)
    brand_name: str = Field(min_length=1)
    channels: list[str] = Field(min_length=1)
    content_types: list[str] = Field(default_factory=list)
    goal: Goal
    new_or_expensive: bool = False
    cta_text: str | None = None
    logo_path: str | None = None
    publish_preference: str | None = None
    audio_mode: AudioMode = "original"
    voiceover: Voiceover | None = None
    target_sec: int = Field(gt=0, le=180)
    profile_id: int | None = None

    @field_validator("language")
    @classmethod
    def _language(cls, v: str | None) -> str:
        return check_language(v)


class BriefPatch(BriefContextFields):
    language: str | None = None  # Ç-35; an explicit null is a 422 (the field is NOT NULL)
    product_name: str | None = None
    brand_name: str | None = None
    channels: list[str] | None = None
    content_types: list[str] | None = None
    goal: Goal | None = None
    new_or_expensive: bool | None = None
    cta_text: str | None = None
    logo_path: str | None = None
    publish_preference: str | None = None
    audio_mode: AudioMode | None = None
    voiceover: Voiceover | None = None
    target_sec: int | None = Field(default=None, gt=0, le=180)
    profile_id: int | None = None

    @field_validator("language")
    @classmethod
    def _language(cls, v: str | None) -> str:
        return check_language(v)


class BriefOut(ORM):
    brief_id: int
    project_id: int
    profile_id: int | None
    product_name: str
    brand_name: str
    channels: list[str]
    content_types: list[str]
    goal: Goal
    new_or_expensive: bool
    cta_text: str | None
    logo_path: str | None
    publish_preference: str | None
    audio_mode: AudioMode
    voiceover: dict | None
    target_sec: int
    purpose: str | None = None
    target_audience: str | None = None
    avoid: str | None = None
    language: str  # Ç-35
    created_at: datetime
    updated_at: datetime  # version stamp of the brief, e.g. on the printed editor brief (Ç-5)
