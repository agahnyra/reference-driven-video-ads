"""Reference routes: competitors and reference media (UC15), metrics (UC20), success score, own winners (UC19),
reference analysis and profile suggestion (UC17), profile approval (UC18). DFD 7.0, 9.0; store D6."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import jwt
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import admin_only, current_user, editor, get_project_or_404
from app.core import storage
from app.core.db import get_db
from app.core.queue import enqueue
from app.core.rules import load_settings
from app.core.security import decode_media_token
from app.models import Competitor, Profile, Reference, ReferenceMetric, User
from app.p7_references import service

router = APIRouter(prefix="/api")
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}


# ----------------------------------------------------------------- schemas
class CompetitorIn(BaseModel):
    brand_name: str = Field(min_length=1)
    product_name: str | None = None
    meta_page_ids: list[str] = []
    subreddits: list[str] = []
    x_accounts: list[str] = []


class CompetitorPatch(BaseModel):
    brand_name: str | None = None
    product_name: str | None = None
    meta_page_ids: list[str] | None = None
    subreddits: list[str] | None = None
    x_accounts: list[str] | None = None


class CompetitorOut(CompetitorIn):
    model_config = ConfigDict(from_attributes=True)
    competitor_id: int
    project_id: int


class MetricIn(BaseModel):
    signal: str = Field(min_length=1)
    value: float
    timestamp: datetime | None = None


class ProfilePatch(BaseModel):
    approval_status: Literal["candidate", "approved", "rejected"]
    reason: str | None = Field(default=None, max_length=500)


def _competitor_platforms() -> list[str]:
    return list(load_settings("references").get("success_signals"))


def ref_out(db: Session, r: Reference, metrics: bool = False) -> dict:
    meta = r.analysis_meta or {}
    out = {
        "reference_id": r.reference_id, "project_id": r.project_id, "competitor_id": r.competitor_id,
        "creative_id": r.creative_id, "profile_id": r.profile_id, "platform": r.platform,
        "source_type": r.source_type, "has_media": bool(r.media_path), "content_type": r.content_type,
        "posted_at": r.posted_at, "external_id": r.external_id, "source_url": r.source_url,
        "success_score": r.success_score, "is_successful": service.is_successful(r),
        "role_sequence": r.role_sequence, "hook_types": r.hook_types, "dominant_emotion": r.dominant_emotion,
        "cuts_per_10s": r.cuts_per_10s, "music_bpm": r.music_bpm, "perceptual_summary": r.perceptual_summary,
        "model_version": r.model_version, "analysis_status": meta.get("status"), "analysis_error": meta.get("error"),
        "success": meta.get("success"), "winner": meta.get("winner"), "created_at": r.created_at,
        "competitor_brand": db.get(Competitor, r.competitor_id).brand_name if r.competitor_id else None,
    }
    if metrics:
        ms = db.scalars(select(ReferenceMetric).where(ReferenceMetric.reference_id == r.reference_id)
                        .order_by(ReferenceMetric.timestamp, ReferenceMetric.signal)).all()
        out["metrics"] = [{"metric_id": m.metric_id, "timestamp": m.timestamp, "signal": m.signal, "value": m.value}
                          for m in ms]
        out["analysis_meta"] = meta
    return out


def _get_ref(db: Session, rid: int) -> Reference:
    r = db.get(Reference, rid)
    if r is None:
        raise HTTPException(404, "reference not found")
    return r


def _save_video(rel_base: str, upload: UploadFile) -> str:
    ext = Path(upload.filename or "").suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(422, f"file type {ext or '(none)'} not allowed; use {sorted(VIDEO_EXT)}")
    rel = f"{rel_base}/original{ext}"
    storage.save_stream(rel, upload.file)
    return rel


# ----------------------------------------------------------------- UC15 competitors
@router.get("/projects/{pid}/competitors", response_model=list[CompetitorOut])
def list_competitors(pid: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    get_project_or_404(db, pid)
    return db.scalars(select(Competitor).where(Competitor.project_id == pid).order_by(Competitor.competitor_id)).all()


@router.post("/projects/{pid}/competitors", response_model=CompetitorOut, status_code=201)
def create_competitor(pid: int, body: CompetitorIn, db: Session = Depends(get_db), _: User = Depends(editor)):
    get_project_or_404(db, pid)
    c = Competitor(project_id=pid, **body.model_dump())
    db.add(c)
    db.commit()
    db.refresh(c)
    return c


@router.patch("/competitors/{cid}", response_model=CompetitorOut)
def patch_competitor(cid: int, body: CompetitorPatch, db: Session = Depends(get_db), _: User = Depends(editor)):
    c = db.get(Competitor, cid)
    if c is None:
        raise HTTPException(404, "competitor not found")
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(c, k, v)
    db.commit()
    db.refresh(c)
    return c


@router.delete("/competitors/{cid}", status_code=204)
def delete_competitor(cid: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    c = db.get(Competitor, cid)
    if c is None:
        raise HTTPException(404, "competitor not found")
    db.delete(c)
    db.commit()


# ----------------------------------------------------------------- UC15 reference media (manual)
@router.post("/projects/{pid}/references", status_code=201)
def create_reference(pid: int, competitor_id: int = Form(...), platform: str = Form(...),
                     content_type: str | None = Form(None), posted_at: str | None = Form(None),
                     source_url: str | None = Form(None), internal_use_ack: bool = Form(False),
                     file: UploadFile | None = File(None), db: Session = Depends(get_db), _: User = Depends(editor)):
    """Competitor reference added by the user (e.g. media downloaded from a Meta Ad Library snapshot
    link; the system does not scrape). Competitor media is for internal analysis only (R9)."""
    get_project_or_404(db, pid)
    if not internal_use_ack:
        raise HTTPException(422, "confirm that competitor media is used only for internal analysis (R9)")
    comp = db.get(Competitor, competitor_id)
    if comp is None or comp.project_id != pid:
        raise HTTPException(422, "competitor not found in this project")
    if platform not in _competitor_platforms():
        raise HTTPException(422, f"platform must be one of {_competitor_platforms()}")
    try:
        posted = service.parse_dt(posted_at)
    except ValueError as e:
        raise HTTPException(422, f"posted_at: {e}") from e
    r = Reference(project_id=pid, competitor_id=competitor_id, platform=platform, source_type="competitor",
                  content_type=content_type or None, posted_at=posted, source_url=source_url or None,
                  analysis_meta={"internal_use_ack": True})
    db.add(r)
    db.flush()
    if file is not None and file.filename:
        r.media_path = _save_video(f"references/{pid}/{r.reference_id}", file)
    db.commit()
    return ref_out(db, r)


@router.post("/references/{rid}/media")
def add_reference_media(rid: int, file: UploadFile = File(...), db: Session = Depends(get_db),
                        _: User = Depends(editor)):
    r = _get_ref(db, rid)
    r.media_path = _save_video(f"references/{r.project_id}/{r.reference_id}", file)
    db.commit()
    return ref_out(db, r)


@router.get("/projects/{pid}/references")
def list_references(pid: int, source_type: Literal["all", "competitor", "winner"] = "all",
                    db: Session = Depends(get_db), _: User = Depends(current_user)):
    get_project_or_404(db, pid)
    q = select(Reference).where(Reference.project_id == pid)
    if source_type != "all":
        q = q.where(Reference.source_type == source_type)
    return [ref_out(db, r) for r in db.scalars(q.order_by(Reference.reference_id)).all()]


@router.get("/references/{rid}")
def get_reference(rid: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    return ref_out(db, _get_ref(db, rid), metrics=True)


@router.delete("/references/{rid}", status_code=204)
def delete_reference(rid: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    r = _get_ref(db, rid)
    db.delete(r)
    db.commit()


@router.get("/references/{rid}/file")
def reference_file(rid: int, t: str = Query(...), db: Session = Depends(get_db)):
    """Internal preview only (competitor media is never exported, R9)."""
    r = _get_ref(db, rid)
    try:
        payload = decode_media_token(t)
    except jwt.PyJWTError as e:
        raise HTTPException(401, "invalid media token") from e
    if payload.get("pid") != r.project_id:
        raise HTTPException(403, "token is for another project")
    proxy = storage.abspath(f"references/{r.project_id}/{r.reference_id}/proxy.mp4")
    path = proxy if proxy.is_file() else (storage.abspath(r.media_path) if r.media_path else None)
    if path is None or not path.is_file():
        raise HTTPException(404, "no media")
    return FileResponse(path, headers={"Content-Disposition": "inline", "X-Internal-Use-Only": "true"})


# ----------------------------------------------------------------- UC20 metrics
@router.post("/references/{rid}/metrics")
def add_metrics(rid: int, body: list[MetricIn], db: Session = Depends(get_db), _: User = Depends(editor)):
    r = _get_ref(db, rid)
    now = datetime.now(UTC)
    for m in body:
        db.add(ReferenceMetric(reference_id=r.reference_id, timestamp=m.timestamp or now, signal=m.signal,
                               value=m.value))
    db.commit()
    return ref_out(db, r, metrics=True)


@router.post("/projects/{pid}/references/metrics-csv")
async def import_reference_metrics(pid: int, file: UploadFile = File(...), db: Session = Depends(get_db),
                                   _: User = Depends(editor)):
    """CSV columns: reference_id, signal, value, timestamp (ISO 8601; empty = now)."""
    import csv
    import io

    get_project_or_404(db, pid)
    reader = csv.DictReader(io.StringIO((await file.read()).decode("utf-8-sig")))
    need = {"reference_id", "signal", "value"}
    if not need <= set(reader.fieldnames or []):
        raise HTTPException(422, f"CSV needs columns {sorted(need)} (+ optional timestamp)")
    n, now = 0, datetime.now(UTC)
    for i, row in enumerate(reader, start=2):
        try:
            r = db.get(Reference, int(row["reference_id"]))
            if r is None or r.project_id != pid:
                raise ValueError(f"reference {row['reference_id']} not in this project")
            db.add(ReferenceMetric(reference_id=r.reference_id, signal=row["signal"].strip(),
                                   value=float(row["value"]),
                                   timestamp=service.parse_dt(row.get("timestamp")) or now))
            n += 1
        except (ValueError, KeyError) as e:
            db.rollback()
            raise HTTPException(422, f"line {i}: {e}") from e
    db.commit()
    return {"imported": n}


@router.post("/references/score")
def score_references(db: Session = Depends(get_db), _: User = Depends(editor)):
    """Recompute T3.5 success scores of all competitor references from their latest metrics."""
    res = service.recompute_success_scores(db)
    return {"scored": len(res), "successful": sum(1 for v in res.values() if v.get("is_successful")),
            "threshold": load_settings("references").get("success_threshold")}


# ----------------------------------------------------------------- UC19 own winners
@router.post("/projects/{pid}/own-metrics")
async def import_own_metrics(pid: int, file: UploadFile = File(...), db: Session = Depends(get_db),
                             _: User = Depends(editor)):
    project = get_project_or_404(db, pid)
    inbox = Path("/app/inbox").resolve()

    def media_lookup(name: str, ref: Reference) -> str | None:
        src = (inbox / name).resolve()
        if inbox not in src.parents or not src.is_file() or src.suffix.lower() not in VIDEO_EXT:
            return None
        rel = f"references/{pid}/{ref.reference_id}/original{src.suffix.lower()}"
        with src.open("rb") as f:
            storage.save_stream(rel, f)
        return rel

    try:
        return service.import_own_metrics(db, project, await file.read(), media_lookup)
    except service.ImportError_ as e:
        raise HTTPException(422, str(e)) from e


# ----------------------------------------------------------------- UC17 analysis + profiles
@router.post("/references/{rid}/analyze", status_code=202)
def analyze(rid: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    r = _get_ref(db, rid)
    if not r.media_path:
        raise HTTPException(409, "add the reference video first")
    if (r.analysis_meta or {}).get("status") == "processing":
        raise HTTPException(409, "already processing")
    r.analysis_meta = {**(r.analysis_meta or {}), "status": "queued", "error": None}
    db.commit()
    enqueue("app.p7_references.analysis.analyze_reference_job", r.reference_id, job_timeout=3600)
    return ref_out(db, r)


def profile_out(db: Session, p: Profile, refs: bool = False) -> dict:
    out = {"profile_id": p.profile_id, "category_id": p.category_id, "name": p.name,
           "role_sequence": p.role_sequence, "slot_durations": p.slot_durations, "cut_frequency": p.cut_frequency,
           "dominant_hook_type": p.dominant_hook_type, "dominant_emotion": p.dominant_emotion,
           "music_tempo": p.music_tempo, "audio_profile": p.audio_profile, "summary_sentence": p.summary_sentence,
           "approval_status": p.approval_status, "model_version": p.model_version, "updated_at": p.updated_at,
           "validity": (p.profile_meta or {}).get("validity"), "history": (p.profile_meta or {}).get("history", []),
           "grouping": (p.profile_meta or {}).get("grouping")}
    if refs:
        out["references"] = [ref_out(db, r) for r in
                             db.scalars(select(Reference).where(Reference.profile_id == p.profile_id)).all()]
    return out


@router.post("/projects/{pid}/profiles/suggest")
def suggest(pid: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    project = get_project_or_404(db, pid)
    res = service.suggest_category_profiles(db, project.category_id)
    cfg = load_settings("references")
    return {"category_id": project.category_id, "candidates": [profile_out(db, p) for p in res["profiles"]],
            "considered": res["considered"], "excluded_references": res["excluded"],
            "min_references": cfg.get("profile")["min_references"], "rules": f"references@{cfg.version}"}


@router.get("/profiles")
def list_profiles(category_id: int | None = None, status: str | None = None, db: Session = Depends(get_db),
                  _: User = Depends(current_user)):
    q = select(Profile)
    if category_id is not None:
        q = q.where(Profile.category_id == category_id)
    if status:
        q = q.where(Profile.approval_status == status)
    return [profile_out(db, p) for p in db.scalars(q.order_by(Profile.profile_id)).all()]


@router.get("/profiles/{prof_id}")
def get_profile(prof_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    p = db.get(Profile, prof_id)
    if p is None:
        raise HTTPException(404, "profile not found")
    return profile_out(db, p, refs=True)


@router.post("/profiles/{prof_id}/validate")
def validate_profile(prof_id: int, db: Session = Depends(get_db), user: User = Depends(editor)):
    """Re-run the validity check (references.json profile_validity) on a stored profile; an approved profile that
    fails loses its approval (logged in the history)."""
    p = db.get(Profile, prof_id)
    if p is None:
        raise HTTPException(404, "profile not found")
    service.validate_profile(db, p, actor=f"user:{user.user_id}")
    return profile_out(db, p, refs=True)


@router.patch("/profiles/{prof_id}")
def approve_profile(prof_id: int, body: ProfilePatch, db: Session = Depends(get_db), user: User = Depends(editor)):
    """UC18: a profile is used only after user approval (T3.5), and only when it passes the validity check.
    Briefs that use it get (or lose) the +0.5 hook bonus."""
    p = db.get(Profile, prof_id)
    if p is None:
        raise HTTPException(404, "profile not found")
    actor = f"user:{user.user_id}"
    if body.approval_status == "approved":
        validity = service.validate_profile(db, p, actor=actor)
        if not validity["valid"]:
            raise HTTPException(422, {"message": "this profile cannot be approved: it fails the validity check",
                                      "reasons": validity["reasons"], "rules": validity["rules"]})
    service.set_profile_status(db, p, body.approval_status, body.reason or "user decision", actor)
    return profile_out(db, p, refs=True)


# ----------------------------------------------------------------- UC16 collection
@router.post("/competitors/{cid}/collect")
def collect(cid: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    c = db.get(Competitor, cid)
    if c is None:
        raise HTTPException(404, "competitor not found")
    return {"platforms": service.sync_competitor(db, c)}


# ----------------------------------------------------------------- periodic sampling (admin only)
class ScheduleIn(BaseModel):
    enabled: bool


def _scheduler_call(fn):
    from redis.exceptions import RedisError

    try:
        return fn()
    except RedisError as e:
        raise HTTPException(503, "job queue unavailable") from e


@router.post("/collection/schedule")
def collection_schedule(body: ScheduleIn, _: User = Depends(admin_only)):
    """Switch periodic competitor sampling on/off (collection.json intervals; disabled collectors cost nothing)."""
    from app.p7_references import scheduler

    return _scheduler_call(scheduler.start if body.enabled else scheduler.stop)


@router.get("/collection/status")
def collection_status(_: User = Depends(admin_only)):
    from app.p7_references import scheduler

    return _scheduler_call(scheduler.status)
