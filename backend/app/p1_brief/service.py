"""DFD 1.0 Create Brief: Brief details (User) -> D1; approved profiles from D6."""
from __future__ import annotations

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.core.rules import load_settings
from app.models import Brief, Clip, Media, Profile, Project, Shot
from app.p1_brief.schemas import BrandKit, BrandKitOut, BriefIn, BriefPatch, EndCardKit


def _validate(db: Session, project: Project, channels: list[str] | None, profile_id: int | None) -> None:
    if channels is not None:
        allowed = set(load_settings("templates").get("channels"))
        bad = [c for c in channels if c not in allowed]
        if bad:
            raise HTTPException(422, f"unknown channel(s): {bad}; allowed: {sorted(allowed)}")
    if profile_id is not None:
        prof = db.get(Profile, profile_id)
        if prof is None or prof.approval_status != "approved":
            raise HTTPException(422, "profile must exist and be approved (DFD 1.0: approved profiles)")
        if prof.category_id != project.category_id:
            raise HTTPException(422, "profile category must match the project category")


def create_brief(db: Session, project: Project, data: BriefIn) -> Brief:
    _validate(db, project, data.channels, data.profile_id)
    payload = data.model_dump()
    if payload.get("voiceover") is not None:
        payload["voiceover"] = dict(payload["voiceover"])
    brief = Brief(project_id=project.project_id, **payload)
    db.add(brief)
    db.commit()
    db.refresh(brief)
    return brief


def update_brief(db: Session, brief: Brief, data: BriefPatch) -> Brief:
    project = db.get(Project, brief.project_id)
    changes = data.model_dump(exclude_unset=True)
    _validate(db, project, changes.get("channels"), changes.get("profile_id"))
    for k, v in changes.items():
        setattr(brief, k, v)
    db.commit()
    db.refresh(brief)
    return brief


# ----------------------------------------------------------------- brand kit (deviation Ç-20, Ç-21)
def brand_kit_options(project: Project | None = None) -> dict:
    """Choices for the panel (labels from the settings files) and the copy suggestions of the project category."""
    tcfg, ecfg = load_settings("text_styles"), load_settings("end_cards")

    def labelled(d: dict) -> list[dict]:
        return [{"name": k, "label": v.get("label") or k} for k, v in d.items()]

    conv = project.category.conversion_type if project is not None and project.category is not None else None
    copy = ecfg.get("copy")
    return {
        "text_styles": labelled(tcfg.get("styles")),
        "end_card": {"variants": labelled(ecfg.get("variants")), "layouts": labelled(ecfg.get("layouts")),
                     "backgrounds": labelled(ecfg.get("backgrounds")), "animations": labelled(ecfg.get("animations")),
                     "cta_styles": sorted(ecfg.get("cta_styles")),
                     "components": [c for c in ecfg.get("components")["order"]],
                     "variant_components": {k: v["components"] for k, v in ecfg.get("variants").items()}},
        "copy": {"cta_suggestions": copy["cta_suggestions"].get(conv) or sorted(
            {x for v in copy["cta_suggestions"].values() for x in v}),
                 "platform_suggestions": copy["platform_suggestions"]},
        "limits": ecfg.get("limits"),
        "defaults": {"text_style": tcfg.get("default_text_style"), "end_card_variant": ecfg.get("default_variant")},
        **_edit_options(),
    }


def _edit_options() -> dict:
    """Edit profiles and colour looks (edit_tools.json); empty when the catalog is absent."""
    try:
        cfg = load_settings("edit_tools")
    except FileNotFoundError:
        return {}
    return {"edit_profiles": [{"name": k, "label": v.get("label") or k, "hint": v.get("hint")}
                              for k, v in cfg.get("profiles").items()],
            "looks": [{"name": k, "label": v.get("label") or k.replace("_", " ").capitalize()}
                      for k, v in cfg.get("looks").items()],
            "goal_profiles": cfg.get("goal_profiles")}


def brand_kit_out(project: Project) -> BrandKitOut:
    scfg = load_settings("style")
    return BrandKitOut(brand_kit=BrandKit(**(project.brand_kit or {})), presets=sorted(scfg.get("presets")),
                       defaults={**scfg.get("brand_defaults"), "default_preset": scfg.get("default_preset")},
                       options=brand_kit_options(project))


def _claims(text: str) -> list[str]:
    import re

    low = text.lower()
    return [w for w in load_settings("selection").get("claim_terms")
            if re.search(rf"(?<![a-z0-9]){re.escape(w.lower())}(?![a-z0-9])", low)]


def validate_end_card(db: Session, project: Project, ec: EndCardKit) -> None:
    """Ç-23: names must exist in end_cards.json, copy within the limits and free of unverified claims (R9)."""
    cfg = load_settings("end_cards")
    lim = cfg.get("limits")
    for part, key in (("variant", "variants"), ("layout", "layouts"), ("background", "backgrounds"),
                      ("animation", "animations"), ("cta_style", "cta_styles")):
        v = getattr(ec, part)
        if v is not None and v not in cfg.get(key):
            raise HTTPException(422, f"end_card.{part}: unknown {v!r}; use {sorted(cfg.get(key))}")
    if ec.components:
        bad = set(ec.components) - set(cfg.get("components")["order"])
        if bad:
            raise HTTPException(422, f"end_card.components: unknown {sorted(bad)}")
    if ec.sec is not None and not lim["sec_min"] <= ec.sec <= lim["sec_max"]:
        raise HTTPException(422, f"end_card.sec must be between {lim['sec_min']} and {lim['sec_max']} s")
    for name, text, n in (("tagline", ec.tagline, lim["tagline_max_chars"]), ("cta_text", ec.cta_text,
                                                                                lim["cta_max_chars"])):
        if text is None:
            continue
        if len(text) > n:
            raise HTTPException(422, f"end_card.{name}: at most {n} characters")
        hit = _claims(text)
        if hit:
            raise HTTPException(422, f"end_card.{name}: unverified claim term(s) {hit} (R9)")
    if ec.platforms is not None:
        if len(ec.platforms) > lim["platforms_max"] or any(
                not p.strip() or len(p) > lim["platform_max_chars"] for p in ec.platforms):
            raise HTTPException(422, f"end_card.platforms: at most {lim['platforms_max']} labels of "
                                     f"{lim['platform_max_chars']} characters")
    if ec.background_media_id is not None:
        m = db.get(Media, ec.background_media_id)
        if m is None or m.project_id != project.project_id or m.type != "photo":
            raise HTTPException(422, "end_card.background_media_id must be a photo of this project")


def _clip_of_project(db: Session, project: Project, clip_id: int, name: str) -> None:
    clip = db.get(Clip, clip_id)
    media = db.get(Media, db.get(Shot, clip.shot_id).media_id) if clip is not None else None
    if media is None or media.project_id != project.project_id:
        raise HTTPException(422, f"{name}: clip {clip_id} is not a clip of this project")
    if clip.library_status != "included":
        raise HTTPException(422, f"{name}: clip {clip_id} is excluded from the library (UC10)")


def set_brand_kit(db: Session, project: Project, kit: BrandKit) -> BrandKitOut:
    """UC01 extension: the project's fixed look and manual intro/outro. Only own media/clips are accepted."""
    if kit.style_preset is not None and kit.style_preset not in load_settings("style").get("presets"):
        raise HTTPException(422, f"unknown style preset: {kit.style_preset}")
    if kit.text_style is not None and kit.text_style not in load_settings("text_styles").get("styles"):
        raise HTTPException(422, f"unknown text style: {kit.text_style}")
    if isinstance(kit.end_card, EndCardKit):
        validate_end_card(db, project, kit.end_card)
    for key, item in (("edit_profile", "profiles"), ("look", "looks")):
        if getattr(kit, key) is not None and getattr(kit, key) not in load_settings("edit_tools").get(item):
            raise HTTPException(422, f"unknown {key.replace('_', ' ')}: {getattr(kit, key)}")
    for name in ("intro_clip_id", "outro_clip_id"):
        if getattr(kit, name) is not None:
            _clip_of_project(db, project, getattr(kit, name), name)
    if kit.logo_media_id is not None:
        m = db.get(Media, kit.logo_media_id)
        if m is None or m.project_id != project.project_id or m.type not in ("logo", "photo"):
            raise HTTPException(422, "logo_media_id must be a logo or photo of this project")
    project.brand_kit = kit.model_dump(exclude_none=True)
    db.commit()
    db.refresh(project)
    return brand_kit_out(project)
