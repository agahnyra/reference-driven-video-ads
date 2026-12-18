"""F1 routes: upload media (UC02), approve usage rights (UC03), analyze and score clips (UC04),
review library report (UC05). DFD 2.0 / 3.0, stores D2 / D3."""
from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Literal

import jwt
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import current_user, editor, get_project_or_404
from app.core import storage
from app.core.db import get_db
from app.core.queue import enqueue
from app.core.rules import load_settings
from app.core.security import create_media_token, decode_media_token
from app.models import Clip, Media, RoleScore, Shot, User
from app.p3_analysis.pipeline import SUPERSEDED, is_superseded
from app.p3_analysis.roles import project_context, recompute_project_roles
from app.p3_analysis.scoring import all_role_scores, feature_scores, quality_gate

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api")
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
MediaType = Literal["video", "photo", "logo"]


class MediaOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    media_id: int
    project_id: int
    type: str
    original_filename: str | None
    duration_sec: float | None
    frame_rate: float | None
    resolution: str | None
    rights_cleared: bool
    processing_status: str
    processing_error: str | None
    processing_progress: dict | None = None  # stage, per-request status, LLM cost of the run
    exclusions: list | None = None  # spans that never reach the library or a plan (R9)
    has_proxy: bool = False
    shot_count: int = 0
    clip_count: int = 0
    created_at: datetime
    cost: dict | None = None  # analysis cost {spent_usd, estimate_usd, cap_usd, calls, basis}


class RightsIn(BaseModel):
    rights_cleared: bool


class ImportIn(BaseModel):
    inbox_path: str
    type: MediaType = "video"
    rights_cleared: bool = False


def _media_out(db: Session, m: Media) -> MediaOut:
    shots = db.scalar(select(func.count()).select_from(Shot).where(Shot.media_id == m.media_id)) or 0
    clips = db.scalar(select(func.count()).select_from(Clip).join(Shot).where(Shot.media_id == m.media_id)) or 0
    out = MediaOut.model_validate(m)
    out.has_proxy, out.shot_count, out.clip_count = bool(m.proxy_path), shots, clips
    out.cost = _cost(m)
    return out


def _cost(m: Media) -> dict | None:
    """Model cost of analysing a video.

    Secondary information: a ledger that cannot be read (Redis down) leaves the field empty instead of failing the
    media list."""
    if m.type != "video":
        return None
    from app.core.llm.budget import media_cost

    try:
        prog = m.processing_progress or {}
        return media_cost(m.media_id, m.duration_sec, m.project_id,
                          stored=prog.get("llm_cost"),  # the run's last snapshot
                          requests=prog.get("total"))  # the run's planned requests
    except Exception as e:  # noqa: BLE001
        log.warning("cost of media %s unavailable: %s", m.media_id, e)
        return None


def _check_ext(name: str, mtype: str) -> str:
    ext = Path(name).suffix.lower()
    allowed = VIDEO_EXT if mtype == "video" else IMAGE_EXT
    if ext not in allowed:
        raise HTTPException(422, f"file type {ext or '(none)'} not allowed for {mtype}; use {sorted(allowed)}")
    return ext


def upload_limits() -> dict:
    """UC02 limits from config/settings/upload.json."""
    cfg = load_settings("upload")
    keys = ("video_max_size_mb", "video_max_duration_sec", "video_long_warning_sec", "image_max_size_mb")
    return {"version": cfg.version, **{k: cfg.get(k) for k in keys},
            "sources": {k: cfg.source(k) for k in keys}}


def _mb(n: int | float) -> str:
    return f"{n / (1 << 20):,.0f} MB"


def _check_size(size: int | None, mtype: str, lim: dict) -> None:
    """Browser uploads only: the inbox import exists for files above the upload limit."""
    cap_mb = lim["video_max_size_mb"] if mtype == "video" else lim["image_max_size_mb"]
    if size is not None and size > cap_mb * (1 << 20):
        hint = "; copy it into data/inbox and import it instead" if mtype == "video" else ""
        raise HTTPException(413, f"file is {_mb(size)}; the {mtype} upload limit is {cap_mb:,} MB "
                                 f"(upload@{lim['version']}){hint}")


def _check_video_duration(path: Path, lim: dict) -> None:
    """Probe before anything is queued; an unreadable file or one over the duration limit is refused here."""
    from app.p2_preprocess.media_io import MediaError, probe

    try:
        dur = probe(path)["duration_sec"]
    except (MediaError, ValueError, KeyError) as e:
        raise HTTPException(422, f"cannot read the video: {str(e)[:200]}") from e
    cap = lim["video_max_duration_sec"]
    if dur > cap:
        raise HTTPException(422, f"video is {dur / 60:.1f} min; the limit is {cap / 60:g} min "
                                 f"(upload@{lim['version']}); trim it or split it into parts")


def _discard(rel_dir: str) -> None:
    shutil.rmtree(storage.abspath(rel_dir), ignore_errors=True)


def _enqueue_if_ready(m: Media) -> None:
    if m.rights_cleared:  # UC03 gate: nothing is analyzed before rights are approved (R9)
        # chained run: one job per analysis request (preprocess.json jobs)
        jobs = load_settings("preprocess").get("jobs")
        enqueue("app.p2_preprocess.jobs.process_media", m.media_id, True, job_timeout=jobs["preprocess_timeout_sec"])


def _get_media(db: Session, media_id: int) -> Media:
    m = db.get(Media, media_id)
    if m is None:
        raise HTTPException(404, "media not found")
    return m


# ----------------------------------------------------------------- UC02 / UC03
@router.get("/media-limits")
def media_limits(_: User = Depends(current_user)):
    """Upload limits for the panel, so it warns before a long upload starts."""
    return upload_limits()


@router.post("/projects/{project_id}/media", response_model=MediaOut, status_code=201)
def upload_media(project_id: int, file: UploadFile = File(...), type: MediaType = Form("video"),
                 rights_cleared: bool = Form(False), db: Session = Depends(get_db), _: User = Depends(editor)):
    get_project_or_404(db, project_id)
    ext = _check_ext(file.filename or "", type)
    lim = upload_limits()
    size = file.size
    if size is None:
        file.file.seek(0, 2)
        size = file.file.tell()
        file.file.seek(0)
    _check_size(size, type, lim)
    m = Media(project_id=project_id, type=type, file_path="", original_filename=file.filename,
              rights_cleared=rights_cleared, processing_status="uploaded")
    db.add(m)
    db.flush()
    rel = f"media/{project_id}/{m.media_id}/original{ext}"
    storage.save_stream(rel, file.file)
    if type == "video":
        try:
            _check_video_duration(storage.abspath(rel), lim)
        except HTTPException:
            db.rollback()
            _discard(f"media/{project_id}/{m.media_id}")
            raise
    m.file_path = rel
    db.commit()
    _enqueue_if_ready(m)
    return _media_out(db, m)


@router.post("/projects/{project_id}/media/import", response_model=MediaOut, status_code=201)
def import_media(project_id: int, body: ImportIn, db: Session = Depends(get_db), _: User = Depends(editor)):
    """Large files: copy from the read-only data/inbox mount instead of a browser upload."""
    get_project_or_404(db, project_id)
    inbox = Path("/app/inbox").resolve()
    src = (inbox / body.inbox_path).resolve()
    if inbox not in src.parents or not src.is_file():
        raise HTTPException(422, "file not found in data/inbox")
    ext = _check_ext(src.name, body.type)
    lim = upload_limits()
    if body.type == "video":
        _check_video_duration(src, lim)
    else:
        _check_size(src.stat().st_size, body.type, lim)
    m = Media(project_id=project_id, type=body.type, file_path="", original_filename=src.name,
              rights_cleared=body.rights_cleared, processing_status="uploaded")
    db.add(m)
    db.flush()
    rel = f"media/{project_id}/{m.media_id}/original{ext}"
    with src.open("rb") as f:
        storage.save_stream(rel, f)
    m.file_path = rel
    db.commit()
    _enqueue_if_ready(m)
    return _media_out(db, m)


@router.get("/projects/{project_id}/media", response_model=list[MediaOut])
def list_media(project_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    get_project_or_404(db, project_id)
    ms = db.scalars(select(Media).where(Media.project_id == project_id).order_by(Media.media_id)).all()
    return [_media_out(db, m) for m in ms]


@router.get("/media/{media_id}")
def get_media(media_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    m = _get_media(db, media_id)
    out = _media_out(db, m).model_dump()
    shots = db.scalars(select(Shot).where(Shot.media_id == media_id).order_by(Shot.order_index)).all()
    out["shots"] = [{"shot_id": s.shot_id, "order_index": s.order_index, "start_time": s.start_time,
                     "end_time": s.end_time} for s in shots]
    out["beats"] = m.beats or []
    summary = None
    if m.proxy_path:
        p = storage.abspath(Path(m.proxy_path).parent / "analysis_summary.json")
        if p.is_file():
            summary = json.loads(p.read_text(encoding="utf-8"))
    out["analysis_summary"] = summary
    return out


@router.patch("/media/{media_id}/rights", response_model=MediaOut)
def approve_rights(media_id: int, body: RightsIn, db: Session = Depends(get_db), _: User = Depends(editor)):
    """UC03 Approve usage rights (people and audio in the upload; KVKK 6698)."""
    m = _get_media(db, media_id)
    was = m.rights_cleared
    m.rights_cleared = body.rights_cleared
    db.commit()
    if body.rights_cleared and not was and m.processing_status in ("uploaded", "failed"):
        _enqueue_if_ready(m)
    return _media_out(db, m)


@router.post("/media/{media_id}/resume", response_model=MediaOut, status_code=202)
def resume(media_id: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    """Continue a stopped run (failed request, timeout, cost cap) from its first unfinished analysis request.

    Finished requests and their clips are kept."""
    from app.p2_preprocess import progress
    from app.p2_preprocess.jobs import resume_media

    m = _get_media(db, media_id)
    if not m.rights_cleared:
        raise HTTPException(409, "approve usage rights first (UC03)")
    if progress.is_held(m):
        raise HTTPException(409, f"{m.processing_error or 'held'} (released by the manager)")
    if m.processing_status == "processing":
        raise HTTPException(409, "already processing")
    if m.type != "video":
        raise HTTPException(409, "only video media have analysis requests")
    resume_media(db, m, enqueue_fn=enqueue)
    return _media_out(db, m)


@router.get("/media/{media_id}/quality-report")
def quality_report(media_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    """Reject report of the pre-model footage filter (R8).

    Lists every stretch that was not sent to the model with its reason, timestamps, measurement, threshold and
    source, plus the usable spans and the short leftovers. Per-bin measurements are left out (see quality.json)."""
    m = _get_media(db, media_id)
    if not m.proxy_path:
        raise HTTPException(404, "media is not preprocessed")
    p = storage.abspath(Path(m.proxy_path).parent / "quality.json")
    if not p.is_file():
        raise HTTPException(404, "no quality report (media preprocessed before F3x-5)")
    rep = json.loads(p.read_text(encoding="utf-8"))
    meas = rep.get("measurements", {})
    return {"media_id": media_id, "summary": rep.get("summary"), "rejected": rep.get("rejected", []),
            "exclusions": m.exclusions or [],
            "leftovers": rep.get("leftovers", []), "usable_spans": rep.get("usable_spans", []),
            "detectors": {k: meas.get(k) for k in ("black", "frozen", "silence")},
            "settings": meas.get("settings"), "sharp_media_median": meas.get("sharp_media_median")}


class ExclusionIn(BaseModel):
    start: float
    end: float
    reason: str
    note: str | None = None


@router.put("/media/{media_id}/exclusions", response_model=MediaOut)
def set_exclusions(media_id: int, body: list[ExclusionIn], db: Session = Depends(get_db),
                   user: User = Depends(editor)):
    """Manual exclusion spans of a media (R9, KVKK): footage that must never reach the library or a plan, for
    what the screen-content check may miss. Replaces the user's spans; the check's own spans stay. Clips are
    re-gated at once (p3_analysis.gates)."""
    from app.p3_analysis import gates

    m = _get_media(db, media_id)
    cfg = load_settings("screen_content")
    reasons = cfg.get("exclusion_reasons")
    for e in body:
        if e.reason not in reasons:
            raise HTTPException(422, f"reason must be one of {reasons}")
        if not 0 <= e.start < e.end or (m.duration_sec and e.start >= m.duration_sec):
            raise HTTPException(422, f"span {e.start}-{e.end} s is not inside the media")
    now = round(datetime.now().timestamp())
    keep = [sp for sp in (m.exclusions or []) if sp.get("source") == "model"]
    m.exclusions = keep + [{"start": e.start, "end": min(e.end, m.duration_sec or e.end), "reason": e.reason,
                            "source": "user",
                            "note": (e.note or "")[:300] or None, "user_id": user.user_id, "at": now,
                            "rules": f"screen_content@{cfg.version}"} for e in body]
    db.commit()
    gates.refresh_media(db, media_id)
    return _media_out(db, m)


@router.post("/media/{media_id}/analyze", response_model=MediaOut, status_code=202)
def reanalyze(media_id: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    from app.p2_preprocess import progress

    m = _get_media(db, media_id)
    if not m.rights_cleared:
        raise HTTPException(409, "approve usage rights first (UC03)")
    if progress.is_held(m):
        raise HTTPException(409, f"{m.processing_error or 'held'} (released by the manager)")
    if m.processing_status == "processing":
        raise HTTPException(409, "already processing")
    m.processing_status, m.processing_error = "uploaded", None
    db.commit()
    _enqueue_if_ready(m)
    return _media_out(db, m)


@router.delete("/media/{media_id}", status_code=204)
def delete_media(media_id: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    m = _get_media(db, media_id)
    db.delete(m)
    db.commit()


# ----------------------------------------------------------------- files (signed URLs)
@router.get("/projects/{project_id}/media-token")
def media_token(project_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    get_project_or_404(db, project_id)
    return {"token": create_media_token(project_id)}


def _check_token(t: str, project_id: int) -> None:
    try:
        payload = decode_media_token(t)
    except jwt.PyJWTError as e:
        raise HTTPException(401, "invalid media token") from e
    if payload.get("pid") != project_id:
        raise HTTPException(403, "token is for another project")


@router.get("/media/{media_id}/file")
def media_file(media_id: int, t: str = Query(...), kind: Literal["proxy", "original"] = "proxy",
               db: Session = Depends(get_db)):
    m = _get_media(db, media_id)
    _check_token(t, m.project_id)
    rel = m.proxy_path if kind == "proxy" else m.file_path
    if not rel or not storage.abspath(rel).is_file():
        raise HTTPException(404, f"{kind} not available")
    return FileResponse(storage.abspath(rel))


@router.get("/clips/{clip_id}/thumb")
def clip_thumb(clip_id: int, t: str = Query(...), db: Session = Depends(get_db)):
    c = db.get(Clip, clip_id)
    if c is None:
        raise HTTPException(404, "clip not found")
    m = db.get(Media, db.get(Shot, c.shot_id).media_id)
    _check_token(t, m.project_id)
    p = storage.abspath(f"{Path(m.proxy_path).parent.as_posix()}/thumbs/clip_{clip_id}.jpg")
    if not p.is_file():
        raise HTTPException(404, "thumbnail not available")
    return FileResponse(p, media_type="image/jpeg")


# ----------------------------------------------------------------- UC05 library report
def _clip_summary(c: Clip, media_id: int, roles: dict[str, float]) -> dict:
    best = max(roles, key=roles.get) if roles else None
    return {"clip_id": c.clip_id, "media_id": media_id, "shot_id": c.shot_id, "start_time": c.start_time,
            "end_time": c.end_time, "duration": round(c.end_time - c.start_time, 3), "description": c.description,
            "tags": c.tags, "hook_types": c.hook_types, "feature_scores": c.feature_scores, "role_scores": roles,
            "best_role": best, "library_status": c.library_status,
            "exclusion_reason": (c.analysis_meta or {}).get("exclusion_reason"), "model_version": c.model_version}


@router.get("/projects/{project_id}/library")
def library_report(project_id: int, status: Literal["all", "included", "excluded"] = "all",
                   role: str | None = None, min_role_score: float | None = None,
                   db: Session = Depends(get_db), _: User = Depends(current_user)):
    get_project_or_404(db, project_id)
    rows = db.execute(select(Clip, Shot.media_id).join(Shot).join(Media).where(Media.project_id == project_id)
                      .order_by(Shot.media_id, Clip.start_time)).all()
    ids = [c.clip_id for c, _ in rows]
    roles: dict[int, dict[str, float]] = {}
    if ids:
        for rs in db.scalars(select(RoleScore).where(RoleScore.clip_id.in_(ids))):
            roles.setdefault(rs.clip_id, {})[rs.role] = rs.score
    clips = [_clip_summary(c, mid, roles.get(c.clip_id, {})) for c, mid in rows]
    reasons: dict[str, int] = {}
    for c in clips:
        if c["library_status"] == "excluded":
            key = (c["exclusion_reason"] or "excluded").split(" (")[0]
            reasons[key] = reasons.get(key, 0) + 1
    summary = {"clips": len(clips), "included": sum(c["library_status"] == "included" for c in clips),
               "excluded": sum(c["library_status"] == "excluded" for c in clips), "excluded_by_reason": reasons,
               "media": db.scalar(select(func.count()).select_from(Media).where(Media.project_id == project_id))}
    if status != "all":
        clips = [c for c in clips if c["library_status"] == status]
    if role:
        clips = [c for c in clips if role in c["role_scores"]]
        if min_role_score is not None:
            clips = [c for c in clips if c["role_scores"][role] >= min_role_score]
        clips.sort(key=lambda c: -c["role_scores"][role])
    ctx = project_context(db, project_id)
    return {"summary": summary, "goal": ctx["goal"], "brief_id": ctx["brief_id"],
            "dominant_hook_type": ctx["dominant_hook_type"], "clips": clips}


@router.get("/clips/{clip_id}")
def clip_detail(clip_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    """Every score with its indicator answers, calculation steps and source (R8)."""
    c = db.get(Clip, clip_id)
    if c is None:
        raise HTTPException(404, "clip not found")
    shot = db.get(Shot, c.shot_id)
    media = db.get(Media, shot.media_id)
    fcfg = load_settings("feature_scoring")
    ftrace = {f: r.as_dict() for f, r in feature_scores(c.indicator_responses, fcfg).items()}
    included, reason = quality_gate({f: v["score"] for f, v in ftrace.items()}, fcfg)
    meta = c.analysis_meta or {}
    roles_meta = meta.get("roles", {})
    ctx = project_context(db, media.project_id)
    rtrace = {r: v.as_dict() for r, v in all_role_scores(c.feature_scores, c.tags["scale"], roles_meta.get(
        "goal", ctx["goal"]), hook_types=c.hook_types, dominant_hook_type=roles_meta.get("dominant_hook_type")).items()}
    stored_roles = {rs.role: rs.score for rs in db.scalars(select(RoleScore).where(RoleScore.clip_id == clip_id))}
    rules_now = {"feature_scoring": fcfg.version, "role_weights": load_settings("role_weights").version}
    rules_used = {"feature_scoring": meta.get("rules", {}).get("feature_scoring"),
                  "role_weights": roles_meta.get("rules", "@").split("@")[-1]}
    stale = (rules_now != rules_used or {f: v["score"] for f, v in ftrace.items()} != c.feature_scores
             or roles_meta.get("goal") != ctx["goal"])
    return {**_clip_summary(c, media.media_id, stored_roles), "project_id": media.project_id,
            "shot_order_index": shot.order_index,
            "indicator_responses": c.indicator_responses, "rationales": c.rationales, "feature_trace": ftrace,
            "quality_gate": {"included": included, "reason": reason, "source": fcfg.source("quality_gate")},
            "role_trace": rtrace, "analysis_meta": meta, "rules_now": rules_now, "rules_used": rules_used,
            "needs_rescore": stale}


@router.post("/projects/{project_id}/library/rescore")
def rescore_library(project_id: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    """Recompute feature and role scores from the stored model answers with the current settings
    (no model call): scores are deterministic code (report §3.3.1)."""
    from app.p3_analysis import gates

    get_project_or_404(db, project_id)
    fcfg = load_settings("feature_scoring")
    clips = db.scalars(select(Clip).join(Shot).join(Media).where(Media.project_id == project_id)).all()
    spans = {m.media_id: m.exclusions for m in db.scalars(select(Media).where(Media.project_id == project_id))}
    media_of = dict(db.execute(select(Shot.shot_id, Shot.media_id).join(Media).where(Media.project_id == project_id))
                    .all())
    for c in clips:
        scores = {f: r.score for f, r in feature_scores(c.indicator_responses, fcfg).items()}
        _, model_reason = quality_gate(scores, fcfg)
        c.feature_scores = scores
        # every gate again (model, footage, third-party check, excluded spans; p3_analysis.gates)
        included, reason, meta = gates.decide(c.analysis_meta or {}, model_reason, c.start_time, c.end_time,
                                              spans.get(media_of[c.shot_id]))
        if is_superseded(c):  # replaced by a re-analysis; kept only for the trace of older plans
            included, reason = False, SUPERSEDED
        c.library_status = "included" if included else "excluded"
        meta["exclusion_reason"] = reason
        meta.setdefault("rules", {})["feature_scoring"] = fcfg.version
        c.analysis_meta = meta
    db.commit()
    return {"rescored": recompute_project_roles(db, project_id)}

