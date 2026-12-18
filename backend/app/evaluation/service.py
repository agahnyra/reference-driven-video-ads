"""Evaluation services (report §3.6, Table 3.7, §3.6.2, §3.7).

RQ1  sample of clips and references (random, balanced per category, seeded) with the model answers frozen;
     blind coding by two pseudonymous coders; consensus of disagreements; kappa per indicator.
RQ2  automatic and manual edit of each brief; blind, randomly ordered ratings; ICC, paired non-inferiority
     t-test and median production time.

All numbers come from config/settings/evaluation.json; the statistics are the pure functions of stats.py.
"""
from __future__ import annotations

import csv
import io
import logging
import random
import re
import secrets
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.core import storage
from app.core.rules import Settings, load_instruction, load_settings
from app.evaluation import access, stats
from app.evaluation.models import (
    EvalCoding,
    EvalConsensus,
    EvalEdit,
    EvalParticipant,
    EvalRating,
    EvalSample,
    EvalSampleItem,
)
from app.models import Brief, Category, Clip, Creative, Media, Project, Reference, Sequence, Shot, Slot
from app.p3_analysis.pipeline import is_superseded

log = logging.getLogger(__name__)
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}


class EvalError(Exception):
    """Domain error with the HTTP status the API should return."""

    def __init__(self, status: int, detail: Any):
        super().__init__(str(detail))
        self.status = status
        self.detail = detail


def cfg() -> Settings:
    return load_settings("evaluation")


def _now() -> datetime:
    return datetime.now(UTC)


def _uid() -> str:
    return secrets.token_urlsafe(9)


# =========================================================================== question catalogue (RQ1)
def _scale(options: list[str]) -> str:
    if sorted(options) == ["no", "yes"]:
        return "binary"
    return "ordinal3" if len(options) == 3 else "nominal"


def _bullet_texts(text: str) -> dict[str, str]:
    """`- \\`key\\`: question` lines of an instruction file (with indented continuation lines)."""
    lines = text.splitlines()
    out: dict[str, str] = {}
    for i, line in enumerate(lines):
        m = re.match(r"^- `(\w+)`: (.+)$", line)
        if not m:
            continue
        t = m.group(2)
        j = i + 1
        while j < len(lines) and lines[j].startswith("  ") and not lines[j].lstrip().startswith("- "):
            t += " " + lines[j].strip()
            j += 1
        out[m.group(1)] = t
    return out


def _section(text: str, start: str, end: str) -> str:
    part = text.split(start, 1)[1] if start in text else ""
    return (start + part.split(end, 1)[0]).strip() if part else ""


def _humanize(key: str) -> str:
    return key.replace("_", " ")


def question_catalogue() -> dict[str, Any]:
    """The coders' questions, generated from the same settings and instruction files as the model's JSON schema,
    so that coders answer exactly the model's questions with exactly the model's answer options."""
    sets = cfg().get("rq1_item_sets")
    ind = load_settings("feature_scoring").get("indicators")
    tags = load_settings("clip_tags")
    hooks = tags.get("hook_types")
    window = tags.get("hook_window_sec")
    roles = load_settings("role_weights").get("roles")
    clip_instr = load_instruction("clip_analysis")
    ref_instr = load_instruction("reference_analysis")
    texts = _bullet_texts(clip_instr.text)

    clip_q: list[dict] = []
    if "indicators" in sets["clip"]:
        for key, spec in ind.items():
            text = texts.get(key) or f"{_humanize(key)} ({', '.join(spec['options'])})"
            clip_q.append({"key": key, "group": spec["feature"].split(",")[0].strip(), "text": text,
                           "options": spec["options"], "scale": _scale(spec["options"]), "per_shot": False})
    if "hook_types" in sets["clip"]:
        for h in hooks:
            clip_q.append({"key": f"hook.{h}", "group": "hook_types",
                           "text": f"Hook type in the first {window:g} s of the clip: {_humanize(h)}",
                           "options": ["yes", "no"], "scale": "binary", "per_shot": False})
    ref_q: list[dict] = []
    if "shot_roles" in sets["reference"]:
        ref_q.append({"key": "shot_role", "group": "roles", "text": "Role of each shot (one role per shot, in order)",
                      "options": roles, "scale": _scale(roles), "per_shot": True})
    if "hook_types" in sets["reference"]:
        for h in hooks:
            ref_q.append({"key": f"hook.{h}", "group": "hook_types",
                          "text": f"Hook type in the first {window:g} s of the ad: {_humanize(h)}",
                          "options": ["yes", "no"], "scale": "binary", "per_shot": False})
    if "dominant_hook_type" in sets["reference"]:
        opts = [*hooks, "none"]
        ref_q.append({"key": "dominant_hook_type", "group": "hook_types",
                      "text": "Dominant hook type: the 'yes' type the opening relies on most, or none",
                      "options": opts, "scale": _scale(opts), "per_shot": False})
    if "dominant_emotion" in sets["reference"]:
        opts = ind["dominant_emotion"]["options"]
        ref_q.append({"key": "dominant_emotion", "group": "emotion", "text": "Dominant emotion of the whole ad",
                      "options": opts, "scale": _scale(opts), "per_shot": False})
    return {
        "questions": {"clip": clip_q, "reference": ref_q},
        "protocol": {"clip": _section(clip_instr.text, "## Indicator questions", "## Justifications"),
                     "reference": _section(ref_instr.text, "## Roles", "## Summary and justifications")},
        "instructions": {"clip": clip_instr.tag, "reference": ref_instr.tag},
        "rules": {"feature_scoring": load_settings("feature_scoring").version, "clip_tags": tags.version,
                  "role_weights": load_settings("role_weights").version},
    }


def flat_model_answers(item_type: str, answers: dict) -> dict[tuple[str, int], str]:
    """Model answers as {(indicator, unit): answer}; unit = shot number for per-shot roles, else 0."""
    out: dict[tuple[str, int], str] = {}
    if item_type == "clip":
        for k, v in (answers.get("indicators") or {}).items():
            out[(k, 0)] = v
    for h, v in (answers.get("hook_types") or {}).items():
        out[(f"hook.{h}", 0)] = v
    if item_type == "reference":
        for k in ("dominant_hook_type", "dominant_emotion"):
            if answers.get(k):
                out[(k, 0)] = answers[k]
        for s in answers.get("shot_roles") or []:
            out[("shot_role", int(s["shot"]))] = s["role"]
    return out


# =========================================================================== eligibility and sampling (RQ1)
def _latest_brief(db: Session, project_id: int) -> Brief | None:
    return db.scalars(select(Brief).where(Brief.project_id == project_id).order_by(Brief.brief_id.desc())).first()


def eligible_clips(db: Session) -> list[dict]:
    """Analysed clips that carry model answers, a model version, rights clearance and a proxy (§3.4, §3.7).
    Clips superseded by a re-analysis (kept only because a plan or feedback refers to them) never count."""
    include_excluded = cfg().get("rq1_allocation")["include_quality_gate_excluded_clips"]
    rows = db.execute(
        select(Clip, Shot, Media, Category)
        .join(Shot, Clip.shot_id == Shot.shot_id).join(Media, Shot.media_id == Media.media_id)
        .join(Project, Media.project_id == Project.project_id)
        .join(Category, Project.category_id == Category.category_id)
        .where(Clip.model_version.is_not(None), Media.rights_cleared.is_(True), Media.proxy_path.is_not(None))
        .order_by(Clip.clip_id)).all()
    out = []
    for c, s, m, cat in rows:
        if not c.indicator_responses or is_superseded(c) or (not include_excluded and c.library_status != "included"):
            continue
        out.append({"clip": c, "shot": s, "media": m, "category": cat, "model_version": c.model_version,
                    "instruction_version": (c.analysis_meta or {}).get("instruction")})
    return out


def eligible_references(db: Session) -> list[dict]:
    rows = db.execute(
        select(Reference, Category).join(Project, Reference.project_id == Project.project_id)
        .join(Category, Project.category_id == Category.category_id)
        .where(Reference.model_version.is_not(None), Reference.media_path.is_not(None))
        .order_by(Reference.reference_id)).all()
    out = []
    for r, cat in rows:
        if not r.hook_types or not (r.perceptual_summary or {}).get("shots"):
            continue
        out.append({"reference": r, "category": cat, "model_version": r.model_version,
                    "instruction_version": (r.analysis_meta or {}).get("instruction")})
    return out


def _count(rows: list[dict], key: str = "model_version") -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        out[r["category"].name][r[key] or "unknown"] += 1
    return {k: dict(v) for k, v in out.items()}


def protocol_instructions() -> dict[str, str]:
    """Instruction versions the coders' protocol is generated from now (question_catalogue)."""
    return {"clip": load_instruction("clip_analysis").tag, "reference": load_instruction("reference_analysis").tag}


def eligibility_summary(db: Session) -> dict:
    s = cfg()
    clips, refs = eligible_clips(db), eligible_references(db)
    return {"clips": _count(clips), "references": _count(refs),
            "instructions": {"clips": _count(clips, "instruction_version"),
                             "references": _count(refs, "instruction_version")},
            "protocol_instructions": protocol_instructions(),
            "required": s.get("rq1_sample_size"), "settings_version": s.version}


def _pick_version(rows: list[dict], wanted: str | None, what: str) -> tuple[list[dict], str | None]:
    versions: dict[str, int] = defaultdict(int)
    for r in rows:
        versions[r["model_version"]] += 1
    if wanted:
        return [r for r in rows if r["model_version"] == wanted], wanted
    if len(versions) > 1 and cfg().get("eligibility")["single_model_version"]:
        raise EvalError(409, {"message": f"{what} were analysed with more than one model version; the model version "
                                         f"is fixed per evaluation (§3.7) - choose one", "versions": dict(versions)})
    return rows, next(iter(versions), None)


def _pick_instruction(rows: list[dict], protocol: str, what: str) -> tuple[list[dict], str | None]:
    """The model answers must come from the instruction version the coders' protocol is generated from
    (§3.7): otherwise coders and model answer differently worded questions. Items analysed with another version
    are left out; if none is left the sample is refused with the versions found (re-analyse first)."""
    el = cfg().get("eligibility")
    versions: dict[str, int] = defaultdict(int)
    for r in rows:
        versions[r["instruction_version"] or "unknown"] += 1
    if el.get("instruction_must_match_protocol"):
        kept = [r for r in rows if r["instruction_version"] == protocol]
        if rows and not kept:
            raise EvalError(409, {"message": f"no eligible {what} were analysed with the instruction version of the "
                                             f"coding protocol ({protocol}); re-analyse them first (§3.7)",
                                  "protocol": protocol, "instruction_versions": dict(versions)})
        return kept, protocol if kept else None
    if len(versions) > 1 and el.get("single_instruction_version"):
        raise EvalError(409, {"message": f"{what} were analysed with more than one instruction version; the "
                                         f"instruction version is fixed per evaluation (§3.7)",
                              "instruction_versions": dict(versions)})
    return rows, next(iter(versions), None)


def allocate(n: int, categories: list[str], rng: random.Random) -> dict[str, int]:
    """Equal quota per category; the remainder goes to randomly drawn categories (seeded)."""
    if not categories:
        return {}
    base, rest = divmod(n, len(categories))
    extra = set(rng.sample(sorted(categories), rest))
    return {c: base + (1 if c in extra else 0) for c in sorted(categories)}


def _draw(rows: list[dict], key_id, quotas: dict[str, int], rng: random.Random, what: str) -> list[dict]:
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"].name].append(r)
    short = {c: {"needed": q, "available": len(by_cat.get(c, []))} for c, q in quotas.items()
             if len(by_cat.get(c, [])) < q}
    if short:
        raise EvalError(409, {"message": f"not enough eligible {what} for a balanced sample", "shortfall": short})
    picked: list[dict] = []
    for c in sorted(quotas):
        pool = sorted(by_cat.get(c, []), key=key_id)
        picked += rng.sample(pool, quotas[c])
    return picked


def draw_rq1_sample(db: Session, *, name: str, user_id: int | None, seed: int | None = None,
                    category_ids: list[int] | None = None, clip_model_version: str | None = None,
                    reference_model_version: str | None = None, n_clips: int | None = None,
                    n_references: int | None = None, notes: str | None = None) -> EvalSample:
    s = cfg()
    size = s.get("rq1_sample_size")
    n_c = size["clips"] if n_clips is None else n_clips
    n_r = size["references"] if n_references is None else n_references
    if n_c < 0 or n_r < 0 or n_c + n_r == 0:
        raise EvalError(422, "sample sizes must be non-negative and not both zero")
    if seed is None:
        seed = secrets.randbits(s.get("seed_policy")["bits"])

    clips = eligible_clips(db) if n_c else []
    refs = eligible_references(db) if n_r else []
    if category_ids:
        clips = [r for r in clips if r["category"].category_id in category_ids]
        refs = [r for r in refs if r["category"].category_id in category_ids]
    protocol = protocol_instructions()
    n_before = {"clips": len(clips), "references": len(refs)}
    clips, clip_iv = _pick_instruction(clips, protocol["clip"], "clips")
    refs, ref_iv = _pick_instruction(refs, protocol["reference"], "references")
    left_out = {"clips": n_before["clips"] - len(clips), "references": n_before["references"] - len(refs)}
    clips, clip_mv = _pick_version(clips, clip_model_version, "clips")
    refs, ref_mv = _pick_version(refs, reference_model_version, "references")

    # at most N clips per source shot (overlapping clips of one shot are not independent units)
    per_shot = s.get("rq1_allocation")["max_clips_per_shot"]
    rng_shot = random.Random(f"{seed}:shots")
    by_shot: dict[int, list[dict]] = defaultdict(list)
    for r in clips:
        by_shot[r["shot"].shot_id].append(r)
    clips = [x for sid in sorted(by_shot) for x in rng_shot.sample(
        sorted(by_shot[sid], key=lambda r: r["clip"].clip_id), min(per_shot, len(by_shot[sid])))]

    if category_ids:
        cats = sorted({c.name for c in db.scalars(select(Category).where(Category.category_id.in_(category_ids)))})
    else:
        sets = [{r["category"].name for r in rows} for rows, n in ((clips, n_c), (refs, n_r)) if n]
        cats = sorted(set.intersection(*sets)) if sets else []
    if not cats:
        raise EvalError(409, "no category has eligible items (analysed clips with rights cleared and proxies, "
                             "analysed references with media)")
    q_clips = allocate(n_c, cats, random.Random(f"{seed}:alloc:clips")) if n_c else {}
    q_refs = allocate(n_r, cats, random.Random(f"{seed}:alloc:references")) if n_r else {}
    picked_c = _draw(clips, lambda r: r["clip"].clip_id, q_clips, random.Random(f"{seed}:clips"), "clips")
    picked_r = _draw(refs, lambda r: r["reference"].reference_id, q_refs, random.Random(f"{seed}:references"),
                     "references")

    cat_q = question_catalogue()
    sample = EvalSample(
        kind="rq1", name=name, status="open", seed=seed, settings_version=s.version, notes=notes,
        created_by_id=user_id,
        config={
            "sizes": {"clips": n_c, "references": n_r},
            "deviates_from_settings": (n_c, n_r) != (size["clips"], size["references"]),
            "categories": cats, "allocation": {"clips": q_clips, "references": q_refs},
            "model_versions": {"clip": clip_mv, "reference": ref_mv},
            "instruction_versions": {"clip": clip_iv, "reference": ref_iv},
            "left_out_other_instruction_versions": left_out,
            "eligible": {"clips": len(clips), "references": len(refs)},
            "coders": s.get("rq1_coders"), "kappa_target": s.get("kappa_target"),
            "kappa_weights": s.get("kappa_weights"), **cat_q})
    db.add(sample)
    db.flush()
    idx = 0
    for r in picked_c:
        c, m, cat = r["clip"], r["media"], r["category"]
        brief = _latest_brief(db, m.project_id)
        idx += 1
        db.add(EvalSampleItem(
            sample_id=sample.sample_id, uid=_uid(), item_type="clip", clip_id=c.clip_id, category_id=cat.category_id,
            category_name=cat.name, draw_index=idx, model_version=c.model_version,
            instruction_version=(c.analysis_meta or {}).get("instruction"),
            model_answers={"indicators": c.indicator_responses, "hook_types": c.hook_types or {}},
            media_ref={"kind": "clip", "path": m.proxy_path, "start": c.start_time, "end": c.end_time,
                       "duration": m.duration_sec},
            context={"category": cat.name, "term_mapping": cat.term_mapping,
                     "product_name": brief.product_name if brief else None,
                     "brand_name": brief.brand_name if brief else None}))
    for r in picked_r:
        ref, cat = r["reference"], r["category"]
        ps = ref.perceptual_summary or {}
        idx += 1
        db.add(EvalSampleItem(
            sample_id=sample.sample_id, uid=_uid(), item_type="reference", reference_id=ref.reference_id,
            category_id=cat.category_id, category_name=cat.name, draw_index=idx, model_version=ref.model_version,
            instruction_version=(ref.analysis_meta or {}).get("instruction"),
            model_answers={"hook_types": ref.hook_types, "dominant_hook_type": ps.get("dominant_hook_type"),
                           "dominant_emotion": ref.dominant_emotion,
                           "shot_roles": [{"shot": x["shot"], "role": x["role"]} for x in ps["shots"]]},
            media_ref={"kind": "reference", "path": f"references/{ref.project_id}/{ref.reference_id}/proxy.mp4",
                       "shots": [{"shot": x["shot"], "start": x["start"], "end": x["end"]} for x in ps["shots"]],
                       "duration": ps.get("duration_sec")},
            context={"category": cat.name, "term_mapping": cat.term_mapping}))
    db.commit()
    db.refresh(sample)
    return sample


# =========================================================================== RQ2 study and edits
def create_rq2_sample(db: Session, *, name: str, user_id: int | None, seed: int | None = None,
                      notes: str | None = None) -> EvalSample:
    s = cfg()
    if seed is None:
        seed = secrets.randbits(s.get("seed_policy")["bits"])
    sample = EvalSample(kind="rq2", name=name, status="draft", seed=seed, settings_version=s.version, notes=notes,
                        created_by_id=user_id,
                        config={"briefs": s.get("rq2_briefs"), "raters": s.get("rq2_raters"),
                                "rating_scale": s.get("rating_scale"), "margin": s.get("noninferiority_margin"),
                                "test": s.get("noninferiority_test"), "icc": s.get("icc"),
                                "production_time": s.get("production_time")})
    db.add(sample)
    db.commit()
    db.refresh(sample)
    return sample


def _brief_category(db: Session, brief: Brief) -> Category:
    return db.get(Category, db.get(Project, brief.project_id).category_id)


def _require(sample: EvalSample, kind: str, statuses: tuple[str, ...] | None = None) -> None:
    if sample.kind != kind:
        raise EvalError(409, f"this action is for {kind.upper()} samples")
    if statuses and sample.status not in statuses:
        raise EvalError(409, f"sample is {sample.status}; this action needs status {' or '.join(statuses)}")


def auto_production_time(db: Session, creative: Creative) -> tuple[float, dict]:
    """§3.6.2: system time = upload of the footage -> approved video, including the user's review.
    Start: earliest MEDIA.created_at of the footage used by the plan's slots (fallback: the project's video
    media). End: CREATIVE approval time (``approved_at`` if the column exists, else ``updated_at`` of the
    approved creative)."""
    if creative.approval_status != "approved":
        raise EvalError(409, "the automatic edit must be an approved video (upload -> approved video, §3.6.2)")
    media: list[tuple[int, datetime]] = []
    method = "plan_footage"
    if creative.plan_id:
        media = list(db.execute(
            select(Media.media_id, Media.created_at).join(Shot, Shot.media_id == Media.media_id)
            .join(Clip, Clip.shot_id == Shot.shot_id).join(Slot, Slot.clip_id == Clip.clip_id)
            .join(Sequence, Sequence.sequence_id == Slot.sequence_id)
            .where(Sequence.plan_id == creative.plan_id).distinct()).all())
    if not media:
        method = "project_media"
        brief = db.get(Brief, creative.brief_id)
        media = list(db.execute(select(Media.media_id, Media.created_at)
                                .where(Media.project_id == brief.project_id, Media.type == "video")).all())
    if not media:
        raise EvalError(409, "no uploaded footage found for this creative; enter production_seconds manually")
    start = min(t for _, t in media)
    end = getattr(creative, "approved_at", None)
    end_field = "creative.approved_at"
    if end is None:
        end, end_field = creative.updated_at, "creative.updated_at (approved)"
    seconds = (end - start).total_seconds()
    if seconds <= 0:
        raise EvalError(409, "approval time precedes the upload; enter production_seconds manually")
    return seconds, {"method": method, "start": start.isoformat(), "end": end.isoformat(), "end_field": end_field,
                     "media_ids": sorted(i for i, _ in media)}


def _check_brief(db: Session, sample: EvalSample, brief_id: int, kind: str) -> tuple[Brief, Category]:
    brief = db.get(Brief, brief_id)
    if brief is None:
        raise EvalError(404, "brief not found")
    exists = db.scalar(select(EvalEdit.edit_id).where(EvalEdit.sample_id == sample.sample_id,
                                                      EvalEdit.brief_id == brief_id, EvalEdit.kind == kind))
    if exists:
        raise EvalError(409, f"this brief already has a {kind} edit in the sample")
    briefs = set(db.scalars(select(EvalEdit.brief_id).where(EvalEdit.sample_id == sample.sample_id)))
    if brief_id not in briefs and len(briefs) >= cfg().get("rq2_briefs"):
        raise EvalError(409, f"the study already has {len(briefs)} briefs (T3.7: {cfg().get('rq2_briefs')})")
    return brief, _brief_category(db, brief)


def add_auto_edit(db: Session, sample: EvalSample, *, brief_id: int, creative_id: int,
                  production_seconds: float | None = None, timing_note: str | None = None,
                  notes: str | None = None) -> EvalEdit:
    _require(sample, "rq2", ("draft",))
    brief, cat = _check_brief(db, sample, brief_id, "auto")
    creative = db.get(Creative, creative_id)
    if creative is None or creative.brief_id != brief.brief_id:
        raise EvalError(422, "creative not found for this brief")
    if creative.type != "video" or not creative.file_path or not storage.abspath(creative.file_path).is_file():
        raise EvalError(409, "the creative has no rendered video file")
    if production_seconds is None:
        production_seconds, timing = auto_production_time(db, creative)
    else:
        if production_seconds <= 0:
            raise EvalError(422, "production_seconds must be positive")
        if creative.approval_status != "approved":
            raise EvalError(409, "the automatic edit must be an approved video (§3.6.2)")
        timing = {"method": "entered", "note": timing_note}
    edit = EvalEdit(sample_id=sample.sample_id, uid=_uid(), brief_id=brief_id, kind="auto", creative_id=creative_id,
                    production_seconds=production_seconds, timing_meta=timing, category_id=cat.category_id,
                    category_name=cat.name, notes=notes)
    db.add(edit)
    db.commit()
    _schedule_blind(db, edit)
    return edit


def add_manual_edit(db: Session, sample: EvalSample, *, brief_id: int, filename: str, stream: BinaryIO,
                    production_seconds: float, editor_code: str | None = None, timing_note: str | None = None,
                    notes: str | None = None) -> EvalEdit:
    _require(sample, "rq2", ("draft",))
    ext = Path(filename or "").suffix.lower()
    if ext not in VIDEO_EXT:
        raise EvalError(422, f"file type {ext or '(none)'} not allowed; use {sorted(VIDEO_EXT)}")
    if production_seconds is None or production_seconds <= 0:
        raise EvalError(422, "production_seconds (raw footage -> final file) must be positive")
    if editor_code and not re.fullmatch(r"[A-Za-z]{1,3}\d{1,3}", editor_code):
        raise EvalError(422, "editor_code must be a pseudonymous code such as E01 (no names, §3.7)")
    _, cat = _check_brief(db, sample, brief_id, "manual")
    edit = EvalEdit(sample_id=sample.sample_id, uid=_uid(), brief_id=brief_id, kind="manual",
                    production_seconds=production_seconds, timing_meta={"method": "entered", "note": timing_note},
                    editor_code=editor_code, category_id=cat.category_id, category_name=cat.name, notes=notes)
    db.add(edit)
    db.flush()
    rel = f"evaluation/{sample.sample_id}/edits/{edit.edit_id}/source{ext}"   # opaque name, no original filename
    storage.save_stream(rel, stream)
    edit.file_path = rel
    db.commit()
    _schedule_blind(db, edit)
    return edit


def delete_edit(db: Session, edit: EvalEdit) -> None:
    sample = db.get(EvalSample, edit.sample_id)
    _require(sample, "rq2", ("draft",))
    db.delete(edit)
    db.commit()


def edit_source_path(db: Session, edit: EvalEdit) -> str | None:
    if edit.kind == "manual":
        return edit.file_path
    c = db.get(Creative, edit.creative_id) if edit.creative_id else None
    return c.file_path if c else None


def _schedule_blind(db: Session, edit: EvalEdit) -> None:
    if not cfg().get("blind_media")["normalize"]:
        edit.blind_path, edit.blind_status = edit_source_path(db, edit), "ready"
        db.commit()
        return
    enqueue("app.evaluation.service.prepare_blind_file_job", edit.edit_id, job_timeout=3600)


def enqueue(func_path: str, *args, **kwargs):  # indirection so tests can capture jobs
    from app.core.queue import enqueue as _enqueue

    return _enqueue(func_path, *args, **kwargs)


def normalize_command(src: Path, dst: Path, bm: dict, has_audio: bool) -> list[str]:
    """Both edits get the same container, resolution, frame rate and codec, and no metadata (blinding)."""
    w, h = bm["width"], bm["height"]
    vf = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={bm['fps']}"
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", vf, "-c:v", bm["codec"], "-preset", bm["preset"],
           "-crf", str(bm["crf"]), "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    if bm["strip_metadata"]:
        cmd += ["-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact"]
    cmd += ["-c:a", "aac", "-b:a", bm["audio_bitrate"]] if has_audio else ["-an"]
    return [*cmd, str(dst)]


def prepare_blind_file(db: Session, edit: EvalEdit) -> None:
    from app.p2_preprocess import media_io

    src_rel = edit_source_path(db, edit)
    if not src_rel or not storage.abspath(src_rel).is_file():
        raise EvalError(409, "source video file is missing")
    src = storage.abspath(src_rel)
    dst_rel = f"evaluation/{edit.sample_id}/blind/{edit.uid}.mp4"
    dst = storage.abspath(dst_rel)
    dst.parent.mkdir(parents=True, exist_ok=True)
    info = media_io.probe(src)
    p = subprocess.run(normalize_command(src, dst, cfg().get("blind_media"), info["has_audio"]), capture_output=True,
                       text=True)
    if p.returncode != 0:
        raise EvalError(500, f"ffmpeg failed: {p.stderr[-500:]}")
    edit.blind_path, edit.blind_status, edit.blind_error = dst_rel, "ready", None
    db.commit()


def prepare_blind_file_job(edit_id: int) -> None:
    from app.core.db import SessionLocal

    db = SessionLocal()
    try:
        edit = db.get(EvalEdit, edit_id)
        if edit is None:
            return
        edit.blind_status = "processing"
        db.commit()
        prepare_blind_file(db, edit)
    except Exception as e:
        db.rollback()
        edit = db.get(EvalEdit, edit_id)
        if edit is not None:
            edit.blind_status, edit.blind_error = "failed", f"{type(e).__name__}: {e}"[:1000]
            db.commit()
        raise
    finally:
        db.close()


def retry_blind(db: Session, edit: EvalEdit) -> None:
    edit.blind_status, edit.blind_error = "pending", None
    db.commit()
    _schedule_blind(db, edit)


def rq2_pairs(db: Session, sample: EvalSample) -> dict[int, dict[str, EvalEdit]]:
    out: dict[int, dict[str, EvalEdit]] = defaultdict(dict)
    for e in db.scalars(select(EvalEdit).where(EvalEdit.sample_id == sample.sample_id).order_by(EvalEdit.edit_id)):
        out[e.brief_id][e.kind] = e
    return dict(out)


def lock_rq2(db: Session, sample: EvalSample, accept_size_deviation: bool = False) -> EvalSample:
    """Freeze the edits and open the rating: both edits of every brief, blind files ready."""
    _require(sample, "rq2", ("draft",))
    pairs = rq2_pairs(db, sample)
    incomplete = [b for b, p in pairs.items() if set(p) != {"auto", "manual"}]
    if incomplete or not pairs:
        raise EvalError(409, {"message": "every brief needs an automatic and a manual edit",
                              "incomplete_briefs": incomplete})
    not_ready = [e.uid for p in pairs.values() for e in p.values() if e.blind_status != "ready"]
    if not_ready:
        raise EvalError(409, {"message": "blind video files are not ready yet", "edits": not_ready})
    want = cfg().get("rq2_briefs")
    if len(pairs) != want and not accept_size_deviation:
        raise EvalError(409, f"{len(pairs)} briefs registered; T3.7 plans {want}. Lock with accept_size_deviation "
                             "to record the deviation.")
    sample.config = {**sample.config, "n_briefs": len(pairs), "deviates_from_settings": len(pairs) != want,
                     "locked_at": _now().isoformat()}
    sample.status = "open"
    db.flush()
    for p in db.scalars(select(EvalParticipant).where(EvalParticipant.sample_id == sample.sample_id)):
        _assign_order(db, sample, p)
    db.commit()
    return sample


# =========================================================================== participants and order
def seeded_order(uids: list[str], seed: str, group: dict[str, Any] | None = None) -> list[str]:
    """Seeded random order; with ``group`` (e.g. brief per edit), two items of the same group are not shown
    one after the other if a permutation without such neighbours is found within the attempt limit."""
    ro = cfg().get("order_randomization")
    rng = random.Random(seed)
    order = sorted(uids)
    attempts = ro["max_attempts"] if group and ro["avoid_same_brief_adjacent"] else 1
    for _ in range(attempts):
        rng.shuffle(order)
        if not group or not ro["avoid_same_brief_adjacent"] or all(
                group[a] != group[b] for a, b in zip(order, order[1:], strict=False)):
            break
    return list(order)


def _assign_order(db: Session, sample: EvalSample, p: EvalParticipant) -> None:
    p.order_seed = f"{sample.seed}:{p.code}"
    if sample.kind == "rq1":
        uids = list(db.scalars(select(EvalSampleItem.uid).where(EvalSampleItem.sample_id == sample.sample_id)))
        p.presentation_order = seeded_order(uids, p.order_seed)
    else:
        edits = list(db.scalars(select(EvalEdit).where(EvalEdit.sample_id == sample.sample_id)))
        p.presentation_order = seeded_order([e.uid for e in edits], p.order_seed, {e.uid: e.brief_id for e in edits})


def add_participants(db: Session, sample: EvalSample, count: int) -> list[EvalParticipant]:
    if sample.status == "closed":
        raise EvalError(409, "sample is closed")
    if count < 1:
        raise EvalError(422, "count must be at least 1")
    s = cfg()
    role = "coder" if sample.kind == "rq1" else "rater"
    limit = s.get("rq1_coders") if role == "coder" else s.get("rq2_raters")
    existing = list(db.scalars(select(EvalParticipant).where(EvalParticipant.sample_id == sample.sample_id)))
    active = sum(p.active for p in existing)
    if active + count > limit:
        raise EvalError(409, f"T3.7 plans {limit} {role}s; {active} active already")
    codes = s.get("participant_codes")
    prefix, digits = codes[role], codes["digits"]
    nums = [int(p.code[len(prefix):]) for p in existing if p.code[len(prefix):].isdigit()]
    nxt = max(nums, default=0)
    out = []
    for _ in range(count):
        nxt += 1
        p = EvalParticipant(sample_id=sample.sample_id, code=f"{prefix}{nxt:0{digits}d}", role=role,
                            token_nonce=access.new_nonce())
        if sample.kind == "rq1" or sample.status == "open":
            _assign_order(db, sample, p)
        db.add(p)
        out.append(p)
    db.commit()
    return out


def participant_link(p: EvalParticipant) -> dict:
    token = access.participant_token(p.participant_id, p.token_nonce)
    return {"participant_id": p.participant_id, "code": p.code, "token": token, "path": f"/eval/{token}"}


def set_participant_active(db: Session, p: EvalParticipant, active: bool) -> EvalParticipant:
    """Deactivate (revoke every link) or reactivate with a fresh link (the nonce always rotates)."""
    if active and not p.active:
        sample = db.get(EvalSample, p.sample_id)
        limit = cfg().get("rq1_coders") if p.role == "coder" else cfg().get("rq2_raters")
        active_n = db.scalar(select(func.count()).select_from(EvalParticipant).where(
            EvalParticipant.sample_id == sample.sample_id, EvalParticipant.active.is_(True))) or 0
        if active_n >= limit:
            raise EvalError(409, f"T3.7 plans {limit} {p.role}s; deactivate another one first")
    p.active = active
    p.token_nonce = access.new_nonce()
    db.commit()
    return p


def resolve_participant(db: Session, token: str) -> EvalParticipant:
    try:
        payload = access.decode(token)
    except access.AccessError as e:
        raise EvalError(e.status, e.detail) from e
    if payload["scope"] != access.PARTICIPANT_SCOPE:
        raise EvalError(401, "invalid evaluation link")
    p = db.get(EvalParticipant, payload.get("ppid"))
    if p is None or p.token_nonce != payload.get("n") or not p.active:
        raise EvalError(401, "this link is no longer valid; ask the researcher for a new one")
    return p


# =========================================================================== participant screens
def done_items(db: Session, p: EvalParticipant) -> set[int]:
    return set(db.scalars(select(EvalCoding.item_id).where(EvalCoding.participant_id == p.participant_id).distinct()))


def _rated(db: Session, p: EvalParticipant) -> dict[int, EvalRating]:
    return {r.edit_id: r for r in db.scalars(select(EvalRating).where(EvalRating.participant_id == p.participant_id))}


def session_info(db: Session, p: EvalParticipant) -> dict:
    sample = db.get(EvalSample, p.sample_id)
    consent = cfg().get("consent")
    total = len(p.presentation_order or [])
    if p.role == "coder":
        done = len(done_items(db, p))
    else:
        done = sum(r.score is not None for r in _rated(db, p).values())
    out = {"code": p.code, "role": p.role, "status": sample.status, "consented": p.consented_at is not None,
           "consent": {"version": consent["version"], "text": consent["text"],
                       "declaration": consent["coder_declaration" if p.role == "coder" else "rater_declaration"]},
           "progress": {"done": done, "total": total}}
    if p.role == "rater":
        out["scale"] = sample.config.get("rating_scale") or cfg().get("rating_scale")
    return out


def give_consent(db: Session, p: EvalParticipant, accept: bool, declaration: bool) -> EvalParticipant:
    if not accept or not declaration:
        raise EvalError(422, "participation needs informed consent and the declaration (§3.7)")
    consent = cfg().get("consent")
    p.consented_at = _now()
    p.consent = {"version": consent["version"], "accepted": True, "declaration": True,
                 "declaration_text": consent["coder_declaration" if p.role == "coder" else "rater_declaration"]}
    db.commit()
    return p


def _require_active_session(db: Session, p: EvalParticipant) -> EvalSample:
    sample = db.get(EvalSample, p.sample_id)
    if p.consented_at is None:
        raise EvalError(403, "informed consent is required first")
    if sample.status != "open":
        raise EvalError(409, "this evaluation is not open")
    return sample


def _item_by_uid(db: Session, p: EvalParticipant, uid: str) -> EvalSampleItem:
    if uid not in (p.presentation_order or []):
        raise EvalError(404, "item not found")
    item = db.scalar(select(EvalSampleItem).where(EvalSampleItem.uid == uid,
                                                  EvalSampleItem.sample_id == p.sample_id))
    if item is None:
        raise EvalError(404, "item not found")
    return item


def coder_item(db: Session, p: EvalParticipant, uid: str) -> dict:
    """Blind coding payload: media window, context and questions - never the model's or the other coder's
    answers (§3.6.2)."""
    sample = _require_active_session(db, p)
    item = _item_by_uid(db, p, uid)
    mr = item.media_ref
    media = {"path": f"/api/eval/media/{item.uid}", "start": mr.get("start"), "end": mr.get("end"),
             "shots": mr.get("shots")}
    own: dict[str, str] = {}
    roles: dict[str, str] = {}
    for c in db.scalars(select(EvalCoding).where(EvalCoding.item_id == item.item_id,
                                                 EvalCoding.participant_id == p.participant_id)):
        if c.unit:
            roles[str(c.unit)] = c.answer
        else:
            own[c.indicator] = c.answer
    order = p.presentation_order
    return {"uid": item.uid, "position": order.index(uid) + 1, "total": len(order), "item_type": item.item_type,
            "context": item.context, "media": media, "questions": sample.config["questions"][item.item_type],
            "protocol": sample.config["protocol"][item.item_type], "answers": own, "shot_roles": roles,
            "done": bool(own or roles)}


def coder_next(db: Session, p: EvalParticipant) -> dict | None:
    _require_active_session(db, p)
    items = {i.uid: i.item_id for i in db.scalars(select(EvalSampleItem).where(
        EvalSampleItem.sample_id == p.sample_id))}
    done = done_items(db, p)
    for uid in p.presentation_order or []:
        if items.get(uid) not in done:
            return coder_item(db, p, uid)
    return None


def save_coding(db: Session, p: EvalParticipant, uid: str, answers: dict[str, str],
                shot_roles: dict[str, str] | None = None) -> dict:
    sample = _require_active_session(db, p)
    if p.role != "coder":
        raise EvalError(403, "only coders code items")
    item = _item_by_uid(db, p, uid)
    questions = sample.config["questions"][item.item_type]
    shot_roles = shot_roles or {}
    errors: list[str] = []
    rows: list[tuple[str, int, str]] = []
    known = {q["key"] for q in questions if not q["per_shot"]}
    extra = set(answers) - known
    if extra:
        errors.append(f"unknown questions: {sorted(extra)}")
    for q in questions:
        if q["per_shot"]:
            shots = [int(s["shot"]) for s in item.media_ref.get("shots") or []]
            for n in shots:
                a = shot_roles.get(str(n))
                if a not in q["options"]:
                    errors.append(f"shot {n}: choose one of {q['options']}")
                else:
                    rows.append((q["key"], n, a))
            bad = set(shot_roles) - {str(n) for n in shots}
            if bad:
                errors.append(f"unknown shots: {sorted(bad)}")
        else:
            a = answers.get(q["key"])
            if a not in q["options"]:
                errors.append(f"{q['key']}: choose one of {q['options']}")
            else:
                rows.append((q["key"], 0, a))
    if errors:
        raise EvalError(422, {"message": "every question needs one of its fixed answers", "errors": errors})
    db.execute(delete(EvalCoding).where(EvalCoding.item_id == item.item_id,
                                        EvalCoding.participant_id == p.participant_id))
    for ind, unit, a in rows:
        db.add(EvalCoding(item_id=item.item_id, participant_id=p.participant_id, indicator=ind, unit=unit, answer=a))
    db.commit()
    return {"saved": len(rows), **session_info(db, p)["progress"]}


def rater_next(db: Session, p: EvalParticipant) -> dict | None:
    _require_active_session(db, p)
    edits = {e.uid: e for e in db.scalars(select(EvalEdit).where(EvalEdit.sample_id == p.sample_id))}
    rated = _rated(db, p)
    order = p.presentation_order or []
    for pos, uid in enumerate(order, start=1):
        e = edits.get(uid)
        if e is None:
            continue
        r = rated.get(e.edit_id)
        if r is not None and r.score is not None:
            continue
        if r is None:
            db.add(EvalRating(edit_id=e.edit_id, participant_id=p.participant_id, order_shown=pos, shown_at=_now()))
            db.commit()
        return {"uid": uid, "position": pos, "total": len(order), "media": {"path": f"/api/eval/media/{uid}"}}
    return None


def save_rating(db: Session, p: EvalParticipant, uid: str, score: int) -> dict:
    sample = _require_active_session(db, p)
    if p.role != "rater":
        raise EvalError(403, "only raters rate edits")
    scale = sample.config.get("rating_scale") or cfg().get("rating_scale")
    if not isinstance(score, int) or not scale["min"] <= score <= scale["max"]:
        raise EvalError(422, f"score must be an integer from {scale['min']} to {scale['max']}")
    current = rater_next(db, p)
    if current is None or current["uid"] != uid:
        raise EvalError(409, "rate the videos in the order shown")
    e = db.scalar(select(EvalEdit).where(EvalEdit.uid == uid))
    r = db.scalar(select(EvalRating).where(EvalRating.edit_id == e.edit_id,
                                           EvalRating.participant_id == p.participant_id))
    r.score, r.rated_at = score, _now()
    db.commit()
    return session_info(db, p)["progress"]


def resolve_media(db: Session, uid: str, token: str) -> Path:
    """Blind media by opaque id: no file names, labels or ids of the source records reach the browser."""
    try:
        payload = access.decode(token)
    except access.AccessError as e:
        raise EvalError(e.status, e.detail) from e
    item = db.scalar(select(EvalSampleItem).where(EvalSampleItem.uid == uid))
    edit = None if item else db.scalar(select(EvalEdit).where(EvalEdit.uid == uid))
    if item is None and edit is None:
        raise EvalError(404, "not found")
    sample_id = item.sample_id if item else edit.sample_id
    if payload["scope"] == access.ADMIN_SCOPE:
        if payload.get("sid") != sample_id:
            raise EvalError(403, "token is for another sample")
    else:
        p = resolve_participant(db, token)
        if p.sample_id != sample_id or uid not in (p.presentation_order or []) or p.consented_at is None:
            raise EvalError(403, "not available")
    if item:
        rel = item.media_ref.get("path")
    else:
        rel = edit.blind_path if edit.blind_status == "ready" else None
    if not rel or not storage.abspath(rel).is_file():
        raise EvalError(404, "video not available")
    return storage.abspath(rel)


# =========================================================================== consensus (RQ1)
def coders(db: Session, sample: EvalSample) -> list[EvalParticipant]:
    return list(db.scalars(select(EvalParticipant).where(
        EvalParticipant.sample_id == sample.sample_id, EvalParticipant.role == "coder",
        EvalParticipant.active.is_(True)).order_by(EvalParticipant.code)))


def _codings(db: Session, sample: EvalSample) -> dict[tuple[int, int], dict[tuple[str, int], str]]:
    out: dict[tuple[int, int], dict[tuple[str, int], str]] = defaultdict(dict)
    rows = db.scalars(select(EvalCoding).join(EvalSampleItem, EvalCoding.item_id == EvalSampleItem.item_id)
                      .where(EvalSampleItem.sample_id == sample.sample_id))
    for c in rows:
        out[(c.item_id, c.participant_id)][(c.indicator, c.unit)] = c.answer
    return out


def _stored_consensus(db: Session, sample: EvalSample) -> dict[tuple[int, str, int], EvalConsensus]:
    rows = db.scalars(select(EvalConsensus).join(EvalSampleItem, EvalConsensus.item_id == EvalSampleItem.item_id)
                      .where(EvalSampleItem.sample_id == sample.sample_id))
    return {(c.item_id, c.indicator, c.unit): c for c in rows}


def _items(db: Session, sample: EvalSample) -> list[EvalSampleItem]:
    return list(db.scalars(select(EvalSampleItem).where(EvalSampleItem.sample_id == sample.sample_id)
                           .order_by(EvalSampleItem.draw_index)))


def consensus_view(db: Session, sample: EvalSample) -> dict:
    """Items where the two coders disagree, with both answers (the model's answers are not shown)."""
    _require(sample, "rq1")
    cs = coders(db, sample)
    if len(cs) != cfg().get("rq1_coders"):
        raise EvalError(409, f"consensus needs {cfg().get('rq1_coders')} active coders")
    a, b = cs
    cmap = _codings(db, sample)
    stored = _stored_consensus(db, sample)
    qs = {t: {q["key"]: q for q in sample.config["questions"][t]} for t in ("clip", "reference")}
    items_out = []
    n_dis = n_res = n_both = 0
    for it in _items(db, sample):
        ca, cb = cmap.get((it.item_id, a.participant_id)), cmap.get((it.item_id, b.participant_id))
        if not ca or not cb:
            continue
        n_both += 1
        dis = []
        for key in sorted(set(ca) & set(cb)):
            if ca[key] == cb[key]:
                continue
            ind, unit = key
            q = qs[it.item_type].get(ind, {})
            st = stored.get((it.item_id, ind, unit))
            n_dis += 1
            n_res += st is not None
            dis.append({"indicator": ind, "unit": unit, "text": q.get("text"), "options": q.get("options", []),
                        "answers": {a.code: ca[key], b.code: cb[key]},
                        "consensus": st.answer if st else None, "note": st.note if st else None})
        if dis:
            mr = it.media_ref
            items_out.append({"uid": it.uid, "item_type": it.item_type, "category": it.category_name,
                              "context": it.context, "media": {"path": f"/api/eval/media/{it.uid}",
                                                               "start": mr.get("start"), "end": mr.get("end"),
                                                               "shots": mr.get("shots")},
                              "disagreements": dis})
    return {"coders": [a.code, b.code], "items": items_out,
            "summary": {"items_coded_by_both": n_both, "disagreements": n_dis, "resolved": n_res}}


def set_consensus(db: Session, sample: EvalSample, *, uid: str, indicator: str, unit: int, answer: str,
                  note: str | None, user_id: int | None) -> EvalConsensus:
    _require(sample, "rq1", ("open", "closed"))
    item = db.scalar(select(EvalSampleItem).where(EvalSampleItem.uid == uid,
                                                  EvalSampleItem.sample_id == sample.sample_id))
    if item is None:
        raise EvalError(404, "item not found")
    q = next((q for q in sample.config["questions"][item.item_type] if q["key"] == indicator), None)
    if q is None or answer not in q["options"]:
        raise EvalError(422, f"answer must be one of {q['options'] if q else '(unknown question)'}")
    cs = coders(db, sample)
    cmap = _codings(db, sample)
    answers = [cmap.get((item.item_id, c.participant_id), {}).get((indicator, unit)) for c in cs]
    if len(answers) != 2 or None in answers:
        raise EvalError(409, "both coders must answer this question first")
    st = db.scalar(select(EvalConsensus).where(EvalConsensus.item_id == item.item_id,
                                               EvalConsensus.indicator == indicator, EvalConsensus.unit == unit))
    if st is None:
        st = EvalConsensus(item_id=item.item_id, indicator=indicator, unit=unit, answer=answer)
        db.add(st)
    st.answer, st.note, st.entered_by_id = answer, note, user_id
    st.method = "discussion" if answers[0] != answers[1] else "agreement_override"
    db.commit()
    return st


# =========================================================================== RQ1 analysis
def consensus_labels(db: Session, sample: EvalSample) -> dict[tuple[int, str, int], tuple[str, str]]:
    """(item, indicator, unit) -> (label, method): stored consensus, else the identical answer of both coders."""
    cs = coders(db, sample)
    out: dict[tuple[int, str, int], tuple[str, str]] = {}
    if len(cs) == 2:
        cmap = _codings(db, sample)
        for it in _items(db, sample):
            ca = cmap.get((it.item_id, cs[0].participant_id), {})
            cb = cmap.get((it.item_id, cs[1].participant_id), {})
            for key in set(ca) & set(cb):
                if ca[key] == cb[key]:
                    out[(it.item_id, *key)] = (ca[key], "agreement")
    for (iid, ind, unit), st in _stored_consensus(db, sample).items():
        out[(iid, ind, unit)] = (st.answer, st.method)
    return out


def _measure(scale: str, s: Settings) -> tuple[str, str | None]:
    m = s.get("rq1_agreement_measures")[scale]
    weights = s.get("kappa_weights") if m == "weighted_kappa" else None
    return (f"weighted_kappa_{weights}" if weights else "cohen_kappa"), weights


def _paradox_columns(paradox: dict, options: list[str], ia: list, ib: list, cl: list, ml: list) -> dict:
    """Descriptive columns against the kappa paradox (evaluation.json rq1_paradox_measures): prevalence of the
    most frequent consensus / model answer and PABAK. Decisions still use kappa (T3.7)."""
    out: dict = {}
    if paradox.get("prevalence") == "majority_share":
        opt, share = stats.majority_share(cl, options)
        out |= {"majority_option": opt, "prevalence_consensus": share,
                "prevalence_model": stats.majority_share(ml, options)[1]}
    if paradox.get("pabak"):
        k = len(options)
        out |= {"pabak_intercoder": stats.pabak(ia, ib, k) if ia else None,
                "pabak_model": stats.pabak(cl, ml, k) if cl else None}
    return out


def rq1_analysis(db: Session, sample: EvalSample, with_ci: bool = True) -> dict:
    """Per indicator and category: inter-coder agreement and model vs consensus agreement (T3.7)."""
    _require(sample, "rq1")
    s = cfg()
    target, bands, ci = s.get("kappa_target"), s.get("kappa_bands"), s.get("kappa_ci")
    paradox = s.get("rq1_paradox_measures")
    cs = coders(db, sample)
    items = _items(db, sample)
    cmap = _codings(db, sample)
    cons = consensus_labels(db, sample)
    model = {it.item_id: flat_model_answers(it.item_type, it.model_answers) for it in items}
    cats = sorted({it.category_name for it in items})
    scopes = [*cats, "all"] if s.get("report_by") == "category" else ["all"]
    rows: list[dict] = []
    pending = 0
    for t in ("clip", "reference"):
        t_items = [it for it in items if it.item_type == t]
        for q in sample.config["questions"][t]:
            measure, weights = _measure(q["scale"], s)
            for scope in scopes:
                sc_items = [it for it in t_items if scope == "all" or it.category_name == scope]
                if not sc_items:
                    continue
                ia, ib, cl, ml = [], [], [], []
                for it in sc_items:
                    units = {k[1] for k in model[it.item_id] if k[0] == q["key"]}
                    if len(cs) == 2:
                        for c in cs[:2]:
                            units |= {k[1] for k in cmap.get((it.item_id, c.participant_id), {}) if k[0] == q["key"]}
                    for u in sorted(units):
                        if len(cs) == 2:
                            xa = cmap.get((it.item_id, cs[0].participant_id), {}).get((q["key"], u))
                            xb = cmap.get((it.item_id, cs[1].participant_id), {}).get((q["key"], u))
                            if xa is not None and xb is not None:
                                ia.append(xa)
                                ib.append(xb)
                                if (it.item_id, q["key"], u) not in cons and scope == "all":
                                    pending += 1
                        lab = cons.get((it.item_id, q["key"], u))
                        mv = model[it.item_id].get((q["key"], u))
                        if lab is not None and mv is not None and mv in q["options"]:
                            cl.append(lab[0])
                            ml.append(mv)
                k_ic = stats.cohen_kappa(ia, ib, q["options"], weights) if ia else None
                k_m = stats.cohen_kappa(cl, ml, q["options"], weights) if cl else None
                lo = hi = None
                if with_ci and cl and k_m is not None:
                    lo, hi = stats.kappa_bootstrap_ci(cl, ml, q["options"], weights, ci["resamples"], ci["level"],
                                                      seed=f"{sample.seed}:{t}:{q['key']}:{scope}")
                rows.append({
                    "category": scope, "item_type": t, "indicator": q["key"], "group": q["group"],
                    "scale": q["scale"], "measure": measure,
                    "n_intercoder": len(ia), "agreement_intercoder": stats.percent_agreement(ia, ib),
                    "kappa_intercoder": k_ic,
                    "n_model": len(cl), "agreement_model": stats.percent_agreement(cl, ml), "kappa_model": k_m,
                    "kappa_model_ci_low": lo, "kappa_model_ci_high": hi,
                    **_paradox_columns(paradox, q["options"], ia, ib, cl, ml),
                    "meets_target": None if k_m is None else k_m >= target,
                    "band": stats.band_label(k_m, bands)})
    summary = []
    for scope in scopes:
        rs = [r for r in rows if r["category"] == scope]
        ks = [r["kappa_model"] for r in rs if r["kappa_model"] is not None]
        summary.append({"category": scope, "indicators": len(rs), "evaluable": len(ks),
                        "meeting_target": sum(r["meets_target"] is True for r in rs),
                        "median_kappa_model": stats.median(ks),
                        "median_kappa_intercoder": stats.median(
                            [r["kappa_intercoder"] for r in rs if r["kappa_intercoder"] is not None])})
    progress = {c.code: len({iid for (iid, pid) in cmap if pid == c.participant_id}) for c in cs}
    return {
        "sample_id": sample.sample_id, "kind": "rq1", "target": target,
        "coders": [c.code for c in cs], "items": len(items), "coding_progress": progress,
        "pending_consensus_units": pending, "rows": rows, "summary": summary,
        "meta": _meta(sample, items),
        "notes": ["kappa is None where it is undefined (both raters used a single category); see percent agreement",
                  "'all' pools the categories descriptively; results are reported per category (§3.7)",
                  "prevalence = share of the most frequent answer; with a high prevalence kappa can be low "
                  "despite high agreement (Feinstein and Cicchetti, 1990), so PABAK (Byrt et al., 1993, "
                  "unweighted) is shown descriptively; the target is judged on kappa (T3.7)"]}


def _meta(sample: EvalSample, items: list[EvalSampleItem] | None = None) -> dict:
    meta = {"sample": sample.name, "seed": sample.seed, "settings_version": sample.settings_version,
            "created_at": sample.created_at.isoformat() if sample.created_at else None,
            "deviates_from_settings": sample.config.get("deviates_from_settings", False)}
    if items is not None:
        mv: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        iv: dict[str, int] = defaultdict(int)
        for it in items:
            mv[it.item_type][it.model_version or "(none)"] += 1
            iv[it.instruction_version or "(none)"] += 1
        meta.update(model_versions={k: dict(v) for k, v in mv.items()}, instruction_versions=dict(iv),
                    rules=sample.config.get("rules"), allocation=sample.config.get("allocation"))
    return meta


# =========================================================================== RQ2 analysis
def rq2_analysis(db: Session, sample: EvalSample) -> dict:
    _require(sample, "rq2")
    s = cfg()
    test = s.get("noninferiority_test")
    margin = s.get("noninferiority_margin")
    icc_cfg = s.get("icc")
    pairs = rq2_pairs(db, sample)
    edits = {e.edit_id: e for p in pairs.values() for e in p.values()}
    raters = list(db.scalars(select(EvalParticipant).where(
        EvalParticipant.sample_id == sample.sample_id, EvalParticipant.role == "rater",
        EvalParticipant.active.is_(True)).order_by(EvalParticipant.code)))
    rater_ids = {r.participant_id for r in raters}
    ratings = [r for r in db.scalars(select(EvalRating).where(EvalRating.edit_id.in_(list(edits) or [0])))
               if r.score is not None and r.participant_id in rater_ids]
    by_edit: dict[int, list[int]] = defaultdict(list)
    by_cell: dict[tuple[int, int], int] = {}
    for r in ratings:
        by_edit[r.edit_id].append(r.score)
        by_cell[(r.edit_id, r.participant_id)] = r.score
    edit_mean = {eid: stats.mean(v) for eid, v in by_edit.items()}

    pair_rows = []
    for bid in sorted(pairs):
        p = pairs[bid]
        a, m = p.get("auto"), p.get("manual")
        row = {"brief_id": bid, "category": (a or m).category_name,
               "auto_mean": edit_mean.get(a.edit_id) if a else None,
               "manual_mean": edit_mean.get(m.edit_id) if m else None,
               "auto_n": len(by_edit.get(a.edit_id, [])) if a else 0,
               "manual_n": len(by_edit.get(m.edit_id, [])) if m else 0,
               "auto_seconds": a.production_seconds if a else None,
               "manual_seconds": m.production_seconds if m else None}
        row["diff"] = (row["auto_mean"] - row["manual_mean"]
                       if row["auto_mean"] is not None and row["manual_mean"] is not None else None)
        pair_rows.append(row)

    def ni(rows: list[dict]) -> dict | None:
        ok = [r for r in rows if r["diff"] is not None]
        if len(ok) < 2:
            return None
        return stats.noninferiority_paired_t([r["auto_mean"] for r in ok], [r["manual_mean"] for r in ok],
                                             margin, test["alpha"]).as_dict()

    def times(rows: list[dict]) -> dict:
        ma = stats.median([r["auto_seconds"] for r in rows])
        mm = stats.median([r["manual_seconds"] for r in rows])
        return {"median_auto_seconds": ma, "median_manual_seconds": mm,
                "ratio_auto_to_manual": (ma / mm) if ma is not None and mm else None}

    cats = sorted({r["category"] for r in pair_rows})
    scopes = [*cats, "all"] if s.get("report_by") == "category" else ["all"]
    results = []
    for scope in scopes:
        rs = [r for r in pair_rows if scope == "all" or r["category"] == scope]
        results.append({"category": scope, "briefs": len(rs), "primary": scope == "all",
                        "mean_auto": stats.mean([r["auto_mean"] for r in rs]),
                        "mean_manual": stats.mean([r["manual_mean"] for r in rs]),
                        "noninferiority": ni(rs), **times(rs)})

    complete = [r for r in raters if all((eid, r.participant_id) in by_cell for eid in edits)]
    icc_out: dict[str, Any] = {"form": icc_cfg["form"], "raters_complete": len(complete), "raters": len(raters),
                               "edits": len(edits), "values": None}
    if len(complete) >= 2 and len(edits) >= 2:
        eids = sorted(edits)
        matrix = [[by_cell[(eid, r.participant_id)] for r in complete] for eid in eids]
        allv = stats.icc_all(matrix)
        icc_out["values"] = {f: allv[f] for f in [icc_cfg["form"], *icc_cfg["also_report"]]}
    progress = {r.code: sum((eid, r.participant_id) in by_cell for eid in edits) for r in raters}
    return {"sample_id": sample.sample_id, "kind": "rq2", "margin": margin, "alpha": test["alpha"],
            "pairs": pair_rows, "results": results, "icc": icc_out, "rating_progress": progress,
            "meta": {**_meta(sample), "n_briefs": len(pairs)},
            "notes": ["difference = automatic - manual mean rating per brief; H0: difference <= -margin",
                      "a non-significant result is reported as inconclusive (§3.6.2)",
                      "the pooled test over all briefs is the pre-registered T3.7 analysis; per-category tests "
                      "are exploratory"]}


# =========================================================================== overview and exports
def sample_progress(db: Session, sample: EvalSample) -> dict:
    parts = list(db.scalars(select(EvalParticipant).where(EvalParticipant.sample_id == sample.sample_id)
                            .order_by(EvalParticipant.code)))
    out_p = []
    for p in parts:
        info = session_info(db, p)
        out_p.append({"participant_id": p.participant_id, "code": p.code, "role": p.role, "active": p.active,
                      "consented_at": p.consented_at, **info["progress"]})
    base = {"sample_id": sample.sample_id, "kind": sample.kind, "name": sample.name, "status": sample.status,
            "seed": sample.seed, "settings_version": sample.settings_version, "created_at": sample.created_at,
            "notes": sample.notes, "participants": out_p}
    if sample.kind == "rq1":
        items = _items(db, sample)
        base["items"] = [{"uid": i.uid, "item_type": i.item_type, "category": i.category_name,
                          "clip_id": i.clip_id, "reference_id": i.reference_id, "model_version": i.model_version,
                          "instruction_version": i.instruction_version} for i in items]
        base["config"] = {k: v for k, v in sample.config.items() if k not in ("questions", "protocol")}
    else:
        pairs = rq2_pairs(db, sample)
        base["edits"] = [{"edit_id": e.edit_id, "uid": e.uid, "brief_id": e.brief_id, "kind": e.kind,
                          "creative_id": e.creative_id, "category": e.category_name,
                          "production_seconds": e.production_seconds, "timing_meta": e.timing_meta,
                          "editor_code": e.editor_code, "blind_status": e.blind_status, "blind_error": e.blind_error,
                          "notes": e.notes} for p in pairs.values() for e in p.values()]
        base["config"] = sample.config
    return base


def to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    if not rows:
        return ""
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    return buf.getvalue()


EXPORTS = {"rq1": ("items", "codings", "consensus", "model_answers", "results", "summary"),
           "rq2": ("edits", "ratings", "pairs", "results")}


def export_rows(db: Session, sample: EvalSample, table: str) -> list[dict]:
    if table not in EXPORTS[sample.kind]:
        raise EvalError(404, f"unknown export; choose one of {EXPORTS[sample.kind]}")
    codes = {p.participant_id: p.code for p in db.scalars(select(EvalParticipant).where(
        EvalParticipant.sample_id == sample.sample_id))}
    if sample.kind == "rq1":
        items = _items(db, sample)
        by_id = {i.item_id: i for i in items}
        if table == "items":
            return [{"uid": i.uid, "item_type": i.item_type, "category": i.category_name, "clip_id": i.clip_id,
                     "reference_id": i.reference_id, "draw_index": i.draw_index, "model_version": i.model_version,
                     "instruction_version": i.instruction_version} for i in items]
        if table == "codings":
            rows = db.scalars(select(EvalCoding).where(EvalCoding.item_id.in_(list(by_id) or [0]))
                              .order_by(EvalCoding.item_id, EvalCoding.participant_id, EvalCoding.indicator,
                                        EvalCoding.unit))
            return [{"uid": by_id[c.item_id].uid, "coder": codes.get(c.participant_id), "indicator": c.indicator,
                     "unit": c.unit, "answer": c.answer, "updated_at": c.updated_at} for c in rows]
        if table == "consensus":
            return [{"uid": by_id[iid].uid, "indicator": ind, "unit": unit, "answer": lab, "method": method}
                    for (iid, ind, unit), (lab, method) in sorted(consensus_labels(db, sample).items())]
        if table == "model_answers":
            return [{"uid": i.uid, "indicator": k[0], "unit": k[1], "answer": v, "model_version": i.model_version}
                    for i in items for k, v in sorted(flat_model_answers(i.item_type, i.model_answers).items())]
        res = rq1_analysis(db, sample)
        return res["rows"] if table == "results" else res["summary"]
    pairs = rq2_pairs(db, sample)
    edits = {e.edit_id: e for p in pairs.values() for e in p.values()}
    if table == "edits":
        return [{"uid": e.uid, "brief_id": e.brief_id, "kind": e.kind, "category": e.category_name,
                 "creative_id": e.creative_id, "production_seconds": e.production_seconds,
                 "timing_method": (e.timing_meta or {}).get("method"), "editor_code": e.editor_code}
                for e in edits.values()]
    if table == "ratings":
        rows = db.scalars(select(EvalRating).where(EvalRating.edit_id.in_(list(edits) or [0]))
                          .order_by(EvalRating.participant_id, EvalRating.order_shown))
        return [{"rater": codes.get(r.participant_id), "uid": edits[r.edit_id].uid,
                 "brief_id": edits[r.edit_id].brief_id, "kind": edits[r.edit_id].kind,
                 "category": edits[r.edit_id].category_name, "score": r.score, "order_shown": r.order_shown,
                 "shown_at": r.shown_at, "rated_at": r.rated_at} for r in rows]
    res = rq2_analysis(db, sample)
    if table == "pairs":
        return res["pairs"]
    out = []
    for r in res["results"]:
        ni = r["noninferiority"] or {}
        out.append({"category": r["category"], "primary": r["primary"], "briefs": r["briefs"],
                    "mean_auto": r["mean_auto"], "mean_manual": r["mean_manual"],
                    **{f"ni_{k}": ni.get(k) for k in ("mean_diff", "sd_diff", "t", "df", "p", "ci_level", "ci_low",
                                                       "ci_high", "verdict")},
                    "median_auto_seconds": r["median_auto_seconds"],
                    "median_manual_seconds": r["median_manual_seconds"],
                    "ratio_auto_to_manual": r["ratio_auto_to_manual"]})
    return out
