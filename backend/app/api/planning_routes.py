"""Planning and render routes: create editing plan (UC06), audio plan core (UC07), storyboard approval and
changes (UC10–UC12), final video and edit report (UC13). DFD 4.0 / 5.0, stores D4 / D5."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user, editor
from app.api.media_routes import _check_token
from app.core import storage
from app.core.db import get_db
from app.core.queue import enqueue
from app.core.rules import load_settings
from app.models import AudioPlan, Brief, Clip, Creative, Feedback, Media, Plan, RoleScore, Shot, Slot, User
from app.p4_planning import service as svc
from app.p4_planning.audio.auto_music import after_approval
from app.p4_planning.rules import advises, blocks

router = APIRouter(prefix="/api")
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}


def _plan(db: Session, plan_id: int) -> Plan:
    p = db.get(Plan, plan_id)
    if p is None:
        raise HTTPException(404, "plan not found")
    return p


def _brief(db: Session, brief_id: int) -> Brief:
    b = db.get(Brief, brief_id)
    if b is None:
        raise HTTPException(404, "brief not found")
    return b


def _plan_summary(p: Plan) -> dict:
    meta = p.plan_meta or {}
    return {"plan_id": p.plan_id, "brief_id": p.brief_id, "parent_plan_id": p.parent_plan_id, "channel": p.channel,
            "content_type": p.content_type, "total_sec": p.total_sec, "status": p.status,
            "approved_at": p.approved_at, "created_at": p.created_at, "planning_status": meta.get("status"),
            "error": meta.get("error"), "template_source": (meta.get("template") or {}).get("source"),
            "errors": sum(1 for i in meta.get("issues", []) if blocks(i["level"])),
            "warnings": sum(1 for i in meta.get("issues", []) if advises(i["level"])),  # advisory_retry included
            "render": meta.get("render"), "variation_axis": p.variation_axis, "cutdown": meta.get("cutdown"),
            "concept_name": (meta.get("concept") or {}).get("concept"),
            "hook_angle": (meta.get("concept") or {}).get("hook_angle")}


class PlanCreate(BaseModel):
    channel: str | None = None
    pacing: str | None = None  # fixes the pacing variant (else the model chooses in the concept stage)
    edit_profile: str | None = None  # fixes the edit profile (else the model chooses)
    concept: str | None = None  # fixes the concept (templates.json concepts; "none" = the plain goal
    # structure; left out = the model chooses among the concepts the library supports)
    hook_angle: str | None = None  # fixes the hook angle (one of the concept's angles)
    hook_set: str | None = None  # selection.json hook_variety: plans built together as one set share this label;
    # no two of them open on the same clip
    lead_fact: str | None = None  # selection.json set_variety: the ad's lead fact (a verified PROJECT fact)
    music_lane_hint: str | dict | None = None  # audio.json set_voice: preferred music lane, if unused/allowed
    voice_hint: str | None = None  # audio.json set_voice: preferred pool voice, if unused/allowed
    delivered_refs: list[int] | None = None  # set_variety: delivered plans counted for openings and copy only
    reserved_openings: list[int] | None = None  # set_variety: clips other ads of the set will open on


class HookVariantCreate(BaseModel):
    hook_angle: str | None = None  # the other angle of the concept when left out


@router.get("/briefs/{brief_id}/plan-options")
def plan_options(brief_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    """Goal structure, pacing variants (with the slots code would build) and edit profiles to choose from
    when creating a plan."""
    return svc.plan_options(db, _brief(db, brief_id))


@router.get("/briefs/{brief_id}/concept-feasibility")
def concept_feasibility(brief_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    """Try every concept of the brief's goal without the model and return the blocking rules of each.

    Code picks from the candidate lists and runs check_plan without the text rules (selection.json
    concept_feasibility). Read-only."""
    from app.p4_planning.feasibility import scan

    return scan(db, _brief(db, brief_id))


class SetPreplanAd(BaseModel):
    brief_id: int
    concept: str | None = None
    lead_fact: str | None = None
    voice_hint: str | None = None


class SetPreplan(BaseModel):
    ads: list[SetPreplanAd]


@router.post("/projects/{project_id}/set-preplan")
def set_preplan(project_id: int, body: SetPreplan, db: Session = Depends(get_db), _: User = Depends(current_user)):
    """Lay out a set of ads before its plans are built (selection.json set_preplan).

    Returns the openings (one scene per ad, reserved_openings per ad), voices, lead facts and hot near-duplicate
    groups. Read-only."""
    from app.p4_planning.set_preplan import preplan

    try:
        return preplan(db, project_id, [a.model_dump() for a in body.ads])
    except svc.PlanningError as e:
        raise HTTPException(422, str(e)) from e


@router.post("/briefs/{brief_id}/plans", status_code=202)
def create_plan(brief_id: int, body: PlanCreate | None = None, db: Session = Depends(get_db),
                _: User = Depends(editor)):
    """UC06: the plan is built in the background (code template + candidates, model selection, rule checks)."""
    brief = _brief(db, brief_id)
    if body and body.channel and brief.channels and body.channel not in brief.channels:
        raise HTTPException(422, f"channel must be one of the brief's channels {brief.channels}")
    try:
        requested = svc.check_plan_request(db, brief, body.pacing if body else None,
                                           body.edit_profile if body else None,
                                           body.concept if body else None, body.hook_angle if body else None,
                                           body.hook_set if body else None,
                                           {k: getattr(body, k) for k in ("lead_fact", "music_lane_hint",
                                                                         "voice_hint", "delivered_refs",
                                                                         "reserved_openings")}
                                           if body else None)
    except svc.PlanningError as e:
        raise HTTPException(422, str(e)) from e
    plan = svc.start_plan(db, brief, body.channel if body else None, requested)
    enqueue("app.p4_planning.service.build_plan_job", plan.plan_id, job_timeout=1800)
    return _plan_summary(plan)


@router.post("/plans/{plan_id}/hook-variant", status_code=202)
def create_hook_variant(plan_id: int, body: HookVariantCreate | None = None, db: Session = Depends(get_db),
                        _: User = Depends(editor)):
    """Create a variant plan with the same body and another hook angle (PLAN.parent_plan_id, variation_axis =
    hook), built in the background."""
    from app.p4_planning import variants

    parent = db.get(Plan, plan_id)
    if parent is None:
        raise HTTPException(404, "plan not found")
    try:
        plan = variants.start_hook_variant(db, parent, body.hook_angle if body else None)
    except svc.PlanningError as e:
        raise HTTPException(422, str(e)) from e
    enqueue("app.p4_planning.variants.hook_variant_job", plan.plan_id, job_timeout=900)
    return _plan_summary(plan)


class CutdownCreate(BaseModel):
    targets: list[float]


@router.post("/plans/{plan_id}/cutdowns", status_code=202)
def create_cutdowns(plan_id: int, body: CutdownCreate, db: Session = Depends(get_db), _: User = Depends(editor)):
    """Create duration cutdowns of a ready plan, one plan per target, built by code in the background.

    Each cutdown is a PLAN with parent_plan_id and variation_axis = duration (templates.json cutdowns) and is
    approved on its own (UC10)."""
    from app.p4_planning import cutdowns

    parent = db.get(Plan, plan_id)
    if parent is None:
        raise HTTPException(404, "plan not found")
    if not body.targets:
        raise HTTPException(422, "give at least one target length")
    out = []
    for t in dict.fromkeys(body.targets):
        try:
            plan = cutdowns.start_cutdown(db, parent, t)
        except svc.PlanningError as e:
            raise HTTPException(422, str(e)) from e
        enqueue("app.p4_planning.cutdowns.cutdown_job", plan.plan_id, job_timeout=900)
        out.append(_plan_summary(plan))
    return out


@router.get("/briefs/{brief_id}/plans")
def list_plans(brief_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    _brief(db, brief_id)
    ps = db.scalars(select(Plan).where(Plan.brief_id == brief_id).order_by(Plan.plan_id.desc())).all()
    return [_plan_summary(p) for p in ps]


@router.get("/projects/{project_id}/plans")
def project_plans(project_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    ps = db.scalars(select(Plan).join(Brief).where(Brief.project_id == project_id).order_by(Plan.plan_id.desc())).all()
    return [_plan_summary(p) for p in ps]


@router.get("/projects/{project_id}/concept-inventory")
def concept_inventory(project_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    """Which concepts the project's library supports (every concept, whatever the goal), with the
    counts and the reason a concept falls short (templates.json concepts needs; R8)."""
    try:
        return svc.concept_inventory(db, project_id)
    except svc.PlanningError as e:
        raise HTTPException(404, str(e)) from e


def _clip_card(db: Session, clip_id: int, role: str) -> dict | None:
    c = db.get(Clip, clip_id)
    if c is None:
        return None
    sh = db.get(Shot, c.shot_id)
    rs = db.get(RoleScore, (clip_id, role))
    media = db.get(Media, sh.media_id)
    return {"clip_id": c.clip_id, "media_id": sh.media_id, "source_file": media.original_filename,
            "shot_id": c.shot_id, "start_time": c.start_time, "end_time": c.end_time, "description": c.description,
            "tags": c.tags, "feature_scores": c.feature_scores, "role_score": rs.score if rs else None,
            "library_status": c.library_status}


@router.get("/plans/{plan_id}")
def get_plan(plan_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    """Storyboard: sequences, slots with clip, rationale, score, alternatives, issues, change log (UC10)."""
    p = _plan(db, plan_id)
    svc.mark_opened(db, p)
    meta = p.plan_meta or {}
    brief = db.get(Brief, p.brief_id)
    cands = meta.get("alternatives") or meta.get("candidates", {})  # older plans store them under "candidates"
    suggested = meta.get("suggested", {})
    issues = meta.get("issues", [])
    seqs: dict[int, dict] = {}
    for i, (seq, s) in enumerate(svc.plan_slots(db, p)):
        d = seqs.setdefault(seq.sequence_id, {"sequence_id": seq.sequence_id, "role": seq.role,
                                              "order_index": seq.order_index, "purpose": seq.purpose, "slots": []})
        d["slots"].append({
            "slot_id": s.slot_id, "index": i, "order_index": s.order_index, "in_point": s.in_point,
            "out_point": s.out_point, "length": round(s.out_point - s.in_point, 3), "rationale": s.rationale,
            "on_screen_text": s.on_screen_text, "model_version": s.model_version, "edit": s.edit,
            "suggested_clip_id": suggested.get(str(s.slot_id)), "clip": _clip_card(db, s.clip_id, seq.role),
            "alternatives": [_clip_card(db, c["clip_id"], seq.role) for c in cands.get(str(s.slot_id), [])],
            "issues": [x for x in issues if i in x["slots"]],
        })
    audio = db.scalar(select(AudioPlan).where(AudioPlan.plan_id == p.plan_id))
    creatives = db.scalars(select(Creative).where(Creative.plan_id == p.plan_id).order_by(Creative.creative_id)).all()
    return {**_plan_summary(p), "project_id": brief.project_id, "target_sec": svc.target_sec_of(p, brief),
            "goal": brief.goal,
            "cta_text": brief.cta_text, "story": meta.get("story"), "template": meta.get("template"),
            "selection": meta.get("selection"), "settings_versions": meta.get("settings_versions"),
            "validation_errors": meta.get("validation_errors", []), "issues": issues,
            "candidate_notes": meta.get("candidate_notes", []),
            "concept": meta.get("concept"), "beat_grid": meta.get("beat_grid"),
            "closing_fit": meta.get("closing_fit"), "pacing": meta.get("pacing"), "edit": meta.get("edit"),
            "requested": meta.get("requested"),
            "dropped_edits": meta.get("dropped_edits", []),
            "change_log": meta.get("change_log", []), "timing": meta.get("timing", {}),
            "sequences": sorted(seqs.values(), key=lambda x: x["order_index"]),
            "audio_plan": None if audio is None else {
                "audio_plan_id": audio.audio_plan_id, "mode": audio.mode, "source_audio": audio.source_audio,
                "lufs_target": audio.lufs_target, "subtitle_path": audio.subtitle_path,
                "voiceover_script": audio.voiceover_script},
            "creatives": [_creative_out(c) for c in creatives]}


class SlotPatch(BaseModel):
    clip_id: int | None = None
    on_screen_text: str | None = None
    in_point: float | None = None
    # {"treatments": [{"tool", "params"}], "transition_out": {"tool", "params"} | null}; null = back to recipe
    edit: dict | None = None
    reason: str | None = None  # optional editor note: change log of every edit (R6/R8), rewritten rationale of a swap
    allow_shorter: bool = False  # accept a replacement clip shorter than the slot (needs a reason)


@router.patch("/slots/{slot_id}")
def patch_slot(slot_id: int, body: SlotPatch, db: Session = Depends(get_db), user: User = Depends(editor)):
    """UC11 replace clip, UC12 edit on-screen text, trim; recorded as FEEDBACK + change log (R6)."""
    s = db.get(Slot, slot_id)
    if s is None:
        raise HTTPException(404, "slot not found")
    from app.models import Sequence

    plan = db.get(Plan, db.get(Sequence, s.sequence_id).plan_id)
    try:
        extra = {"edit": body.edit} if "edit" in body.model_fields_set else {}
        svc.update_slot(db, plan, s, user.user_id, body.clip_id, body.on_screen_text, body.in_point,
                        reason=body.reason, allow_shorter=body.allow_shorter, **extra)
    except svc.PlanningError as e:
        raise HTTPException(409, str(e)) from e
    return get_plan(plan.plan_id, db, user)


@router.post("/slots/{slot_id}/suggest-edit")
def suggest_slot_edit(slot_id: int, db: Session = Depends(get_db), user: User = Depends(editor)):
    """The model writes this slot's edit decisions again for its current clip (catalog-checked, ≤ 2 rounds);
    logged as edit_suggested (R6, R8). The plan comes back with ``suggest`` (stored / failed and why)."""
    s = db.get(Slot, slot_id)
    if s is None:
        raise HTTPException(404, "slot not found")
    from app.models import Sequence

    plan = db.get(Plan, db.get(Sequence, s.sequence_id).plan_id)
    try:
        note = svc.suggest_slot_edit(db, plan, s, user.user_id)
    except svc.PlanningError as e:
        raise HTTPException(409, str(e)) from e
    return {**get_plan(plan.plan_id, db, user), "suggest": note}


class NarrationEdit(BaseModel):
    # UC12: the whole script; each sentence {"text", "slot" (number) or "slot_id", "tags"}; no slot = flows on
    sentences: list[dict]
    reason: str | None = None  # R6/R8: optional editor note on the change-log entry
    # records with take evidence (narration.WINDOW_OVERRIDE_FIELDS), each correcting the fixed-cut window estimate
    # of one sentence
    window_overrides: list[dict] | None = None


@router.post("/plans/{plan_id}/narration")
def write_narration(plan_id: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    """The model writes the plan's narration again (one read for the whole ad, plan_meta.voiceover)."""
    from app.p4_planning import narration

    p = _plan(db, plan_id)
    try:
        v = narration.ensure_narration(db, p, force=True)
    except narration.NarrationUnusable as e:  # stored for the editor to fix (UC12), never voiced
        raise HTTPException(409, str(e)) from e
    if v is None:
        raise HTTPException(409, "no narration: the voiceover is off or the model call failed (see the change log)")
    return v


@router.put("/plans/{plan_id}/narration")
def edit_narration(plan_id: int, body: NarrationEdit, db: Session = Depends(get_db), user: User = Depends(editor)):
    """UC12: the editor rewrites the script; the same checks as for the model; FEEDBACK + change log (R6)."""
    from app.p4_planning import narration

    p = _plan(db, plan_id)
    try:
        return narration.edit_narration(db, p, body.sentences, user.user_id, body.reason, body.window_overrides)
    except svc.PlanningError as e:
        raise HTTPException(409, str(e)) from e


class WindowOverrideDrop(BaseModel):
    reason: str  # R6/R8: required
    sentences: list[int] | None = None  # None: every record


@router.post("/plans/{plan_id}/window-overrides/drop")
def drop_window_overrides(plan_id: int, body: WindowOverrideDrop, db: Session = Depends(get_db),
                          user: User = Depends(editor)):
    """Remove window overrides whose take evidence is out of date (logged window_override_removed)."""
    from app.p4_planning import narration

    p = _plan(db, plan_id)
    try:
        return {"removed": narration.drop_window_overrides(db, p, user.user_id, body.reason, body.sentences)}
    except svc.PlanningError as e:
        raise HTTPException(409, str(e)) from e


@router.get("/plans/{plan_id}/edit-options")
def get_edit_options(plan_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    """Catalog tools the storyboard may pick per slot (code-filtered by role and goal), with parameter ranges."""
    return svc.edit_options(db, _plan(db, plan_id))


@router.post("/plans/{plan_id}/approve")
def approve_plan(plan_id: int, db: Session = Depends(get_db), user: User = Depends(editor)):
    p = _plan(db, plan_id)
    try:
        svc.approve(db, p, user.user_id)
    except svc.PlanningError as e:
        raise HTTPException(409, str(e)) from e
    try:  # music after approval (off / library / ai per brief); the approval is committed and never fails here
        after_approval(db, p, user.user_id)
    except Exception:
        db.rollback()
        logging.getLogger(__name__).warning("music after approval failed for plan %s", p.plan_id, exc_info=True)
    return _plan_summary(p)


@router.post("/plans/{plan_id}/reopen")
def reopen_plan(plan_id: int, db: Session = Depends(get_db), user: User = Depends(editor)):
    p = _plan(db, plan_id)
    try:
        svc.reopen(db, p, user.user_id)
    except svc.PlanningError as e:
        raise HTTPException(409, str(e)) from e
    return _plan_summary(p)


@router.get("/plans/{plan_id}/feedback")
def plan_feedback(plan_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    p = _plan(db, plan_id)
    ids = [s.slot_id for _, s in svc.plan_slots(db, p)]
    fb = db.scalars(select(Feedback).where(Feedback.slot_id.in_(ids)).order_by(Feedback.feedback_id)).all() if ids \
        else []
    return [{"feedback_id": f.feedback_id, "slot_id": f.slot_id, "type": f.type, "suggested_clip_id":
             f.suggested_clip_id, "selected_clip_id": f.selected_clip_id, "created_at": f.created_at} for f in fb]


@router.post("/plans/{plan_id}/audio")
def set_audio(plan_id: int, source: Literal["original", "user"] = Form(...), rights_confirmed: bool = Form(False),
              lufs_target: float | None = Form(None), file: UploadFile | None = File(None),
              db: Session = Depends(get_db), user: User = Depends(editor)):
    """UC07 (core): original sound or a user-supplied licensed track (R9: rights confirmed)."""
    p = _plan(db, plan_id)
    if p.status != "draft":
        raise HTTPException(409, "the plan is approved; reopen it before changing the audio plan")
    a = db.scalar(select(AudioPlan).where(AudioPlan.plan_id == p.plan_id))
    if a is None:
        a = AudioPlan(plan_id=p.plan_id, mode="manual")
        db.add(a)
    before = a.source_audio
    if source == "user":
        if file is None or not rights_confirmed:
            raise HTTPException(422, "a user track needs the file and the confirmation that its rights are cleared")
        ext = Path(file.filename or "").suffix.lower()
        if ext not in AUDIO_EXT:
            raise HTTPException(422, f"audio type {ext or '(none)'} not allowed; use {sorted(AUDIO_EXT)}")
        rel = f"plans/{p.plan_id}/audio/user{ext}"
        storage.save_stream(rel, file.file)
        a.source_audio = rel
    else:
        a.source_audio = "original"
    if lufs_target is not None:
        a.lufs_target = lufs_target
    svc._log(p, user.user_id, "audio", before=before, after=a.source_audio)
    db.commit()
    return {"audio_plan_id": a.audio_plan_id, "mode": a.mode, "source_audio": a.source_audio,
            "lufs_target": a.lufs_target}


# ----------------------------------------------------------------------------- render / creatives (UC13)
def _creative_out(c: Creative) -> dict:
    return {"creative_id": c.creative_id, "brief_id": c.brief_id, "plan_id": c.plan_id, "type": c.type,
            "channel": c.channel, "aspect_ratio": c.aspect_ratio, "has_file": bool(c.file_path),
            "has_report": bool(c.edit_report_path), "approval_status": c.approval_status, "created_at": c.created_at}


class RenderRequest(BaseModel):
    aspect_ratio: str | None = None  # 9:16 (default), 4:5, 16:9 (render.json -> formats)
    text_style: str | None = None  # this render only (text_styles.json -> styles)
    end_card_variant: str | None = None  # this render only (end_cards.json -> variants)
    edit_profile: str | None = None  # this render only (edit_tools.json -> profiles)
    look: str | None = None  # this render only (edit_tools.json -> looks)


@router.post("/plans/{plan_id}/render", status_code=202)
def render(plan_id: int, body: RenderRequest | None = None, db: Session = Depends(get_db),
           user: User = Depends(editor)):
    """UC13: produce the video in one request. The job builds a missing voiceover, approves a draft storyboard
    (UC10), adds the music and renders. Only blocking rule errors refuse it."""
    p = _plan(db, plan_id)
    if (p.plan_meta or {}).get("status") != "ready":
        raise HTTPException(409, "the storyboard is not ready")
    if p.status == "draft":
        blocking = [i["message"] for i in svc.recheck(db, p) if blocks(i["level"])]
        db.commit()
        if blocking:
            raise HTTPException(409, f"{len(blocking)} error(s) must be fixed before rendering: "
                                     + "; ".join(blocking[:3]))
    rcfg = load_settings("render")
    ratio = (body.aspect_ratio if body else None) or rcfg.get("output")["aspect_ratio"]
    if ratio not in rcfg.get("formats"):
        raise HTTPException(422, f"unknown aspect ratio {ratio}; use {sorted(rcfg.get('formats'))}")
    overrides = {}
    if body and body.text_style:
        if body.text_style not in load_settings("text_styles").get("styles"):
            raise HTTPException(422, f"unknown text style {body.text_style}")
        overrides["text_style"] = body.text_style
    if body and body.end_card_variant:
        if body.end_card_variant not in load_settings("end_cards").get("variants"):
            raise HTTPException(422, f"unknown end-card variant {body.end_card_variant}")
        overrides["end_card_variant"] = body.end_card_variant
    for field, key in (("edit_profile", "profiles"), ("look", "looks")):
        value = getattr(body, field) if body else None
        if value:
            try:
                allowed = load_settings("edit_tools").get(key)
            except (FileNotFoundError, KeyError):
                allowed = {}
            if value not in allowed:
                raise HTTPException(422, f"unknown {field} {value}; use {sorted(allowed)}")
            overrides[field] = value
    p.plan_meta = {**(p.plan_meta or {}), "render": {"status": "queued", "aspect_ratio": ratio,
                                                     "overrides": overrides, "at": svc.now_iso()}}
    db.commit()
    enqueue("app.p5_render.service.produce_job", p.plan_id, ratio, overrides, user.user_id, job_timeout=5400)
    return _plan_summary(p)


def _creative(db: Session, creative_id: int) -> Creative:
    c = db.get(Creative, creative_id)
    if c is None:
        raise HTTPException(404, "creative not found")
    return c


@router.get("/creatives/{creative_id}")
def get_creative(creative_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    c = _creative(db, creative_id)
    brief = db.get(Brief, c.brief_id)
    rep = None
    if c.edit_report_path and storage.abspath(c.edit_report_path).is_file():
        rep = json.loads(storage.abspath(c.edit_report_path).read_text(encoding="utf-8"))
    plan = db.get(Plan, c.plan_id) if c.plan_id else None
    return {**_creative_out(c), "project_id": brief.project_id, "edit_report": rep,
            "timing": (plan.plan_meta or {}).get("timing", {}) if plan else {}}


@router.get("/briefs/{brief_id}/creatives")
def list_creatives(brief_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    return [_creative_out(c) for c in db.scalars(select(Creative).where(Creative.brief_id == brief_id)
                                                 .order_by(Creative.creative_id.desc()))]


@router.get("/creatives/{creative_id}/file")
def creative_file(creative_id: int, t: str = Query(...), db: Session = Depends(get_db)):
    c = _creative(db, creative_id)
    _check_token(t, db.get(Brief, c.brief_id).project_id)
    if not c.file_path or not storage.abspath(c.file_path).is_file():
        raise HTTPException(404, "creative file not available")
    return FileResponse(storage.abspath(c.file_path), media_type="image/png" if c.type == "visual" else "video/mp4")


@router.get("/creatives/{creative_id}/report.html", response_class=HTMLResponse)
def creative_report_html(creative_id: int, t: str = Query(...), db: Session = Depends(get_db)):
    c = _creative(db, creative_id)
    _check_token(t, db.get(Brief, c.brief_id).project_id)
    p = storage.abspath(Path(c.edit_report_path or "x").with_suffix(".html").as_posix())
    if not c.edit_report_path or not p.is_file():
        raise HTTPException(404, "edit report not available")
    return HTMLResponse(p.read_text(encoding="utf-8"))


class CreativePatch(BaseModel):
    approval_status: Literal["approved", "rejected", "pending"]


@router.patch("/creatives/{creative_id}")
def patch_creative(creative_id: int, body: CreativePatch, db: Session = Depends(get_db), _: User = Depends(editor)):
    """UC13 / UC14: approve or reject the final video or visual (a video approval closes the R10 measurement)."""
    from app.p5_render.service import set_creative_approval

    c = _creative(db, creative_id)
    if not c.file_path:
        raise HTTPException(409, "creative not rendered yet")
    prod = set_creative_approval(db, c, body.approval_status)
    return {**_creative_out(c), "production": prod}

