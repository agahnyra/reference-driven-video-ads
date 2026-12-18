"""Evaluation routes (report §3.6, Table 3.7, §3.6.2, §3.7).

/api/evaluation/*  researcher screens (app users: admin/creative manage, every user reads)
/api/eval/*        participant screens behind a signed link (pseudonymous coders and raters, no app account)
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import admin_only, current_user, editor
from app.core import storage
from app.core.db import get_db
from app.evaluation import access, service
from app.evaluation.models import EvalEdit, EvalParticipant, EvalSample, EvalSampleItem
from app.evaluation.service import EvalError
from app.models import Brief, Category, Creative, Project, User

router = APIRouter(prefix="/api")


def _raise(e: EvalError):
    raise HTTPException(e.status, e.detail) from e


def _sample(db: Session, sample_id: int) -> EvalSample:
    s = db.get(EvalSample, sample_id)
    if s is None:
        raise HTTPException(404, "sample not found")
    return s


# ----------------------------------------------------------------- schemas
class Rq1In(BaseModel):
    name: str = Field(min_length=1)
    seed: int | None = Field(default=None, ge=0)
    category_ids: list[int] | None = None
    clip_model_version: str | None = None
    reference_model_version: str | None = None
    n_clips: int | None = Field(default=None, ge=0)
    n_references: int | None = Field(default=None, ge=0)
    notes: str | None = None


class Rq2In(BaseModel):
    name: str = Field(min_length=1)
    seed: int | None = Field(default=None, ge=0)
    notes: str | None = None


class SamplePatch(BaseModel):
    status: str | None = Field(default=None, pattern="^(open|closed)$")
    notes: str | None = None


class LockIn(BaseModel):
    accept_size_deviation: bool = False


class ParticipantsIn(BaseModel):
    count: int = Field(default=1, ge=1)


class ActiveIn(BaseModel):
    active: bool


class AutoEditIn(BaseModel):
    brief_id: int
    creative_id: int
    production_seconds: float | None = None
    timing_note: str | None = None
    notes: str | None = None


class ConsensusIn(BaseModel):
    uid: str
    indicator: str
    unit: int = 0
    answer: str
    note: str | None = None


class ConsentIn(BaseModel):
    accept: bool
    declaration: bool


class CodingIn(BaseModel):
    answers: dict[str, str] = {}
    shot_roles: dict[str, str] = {}


class RatingIn(BaseModel):
    uid: str
    score: int


# ----------------------------------------------------------------- researcher: setup
@router.get("/evaluation/settings")
def evaluation_settings(_: User = Depends(current_user)):
    s = service.cfg()
    return {"version": s.version, "items": {k: {"value": v["value"], "source": v["source"], "ref": v["ref"]}
                                            for k, v in s.items.items()}}


@router.get("/evaluation/eligibility")
def eligibility(db: Session = Depends(get_db), _: User = Depends(current_user)):
    return service.eligibility_summary(db)


@router.get("/evaluation/samples")
def list_samples(db: Session = Depends(get_db), _: User = Depends(current_user)):
    out = []
    for s in db.scalars(select(EvalSample).order_by(EvalSample.sample_id.desc())):
        p = service.sample_progress(db, s)
        n = len(p.get("items", p.get("edits", [])))
        out.append({"sample_id": s.sample_id, "kind": s.kind, "name": s.name, "status": s.status, "seed": s.seed,
                    "created_at": s.created_at, "units": n, "participants": len(p["participants"])})
    return out


@router.post("/evaluation/samples/rq1", status_code=201)
def create_rq1(body: Rq1In, db: Session = Depends(get_db), user: User = Depends(editor)):
    try:
        s = service.draw_rq1_sample(db, user_id=user.user_id, **body.model_dump())
    except EvalError as e:
        _raise(e)
    return service.sample_progress(db, s)


@router.post("/evaluation/samples/rq2", status_code=201)
def create_rq2(body: Rq2In, db: Session = Depends(get_db), user: User = Depends(editor)):
    s = service.create_rq2_sample(db, user_id=user.user_id, **body.model_dump())
    return service.sample_progress(db, s)


@router.get("/evaluation/samples/{sample_id}")
def get_sample(sample_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    return service.sample_progress(db, _sample(db, sample_id))


@router.patch("/evaluation/samples/{sample_id}")
def patch_sample(sample_id: int, body: SamplePatch, db: Session = Depends(get_db), _: User = Depends(editor)):
    s = _sample(db, sample_id)
    if body.status:
        if s.kind == "rq2" and s.status == "draft" and body.status == "open":
            raise HTTPException(409, "open an RQ2 study with POST /lock (checks the edits first)")
        s.status = body.status
    if body.notes is not None:
        s.notes = body.notes
    db.commit()
    return service.sample_progress(db, s)


@router.delete("/evaluation/samples/{sample_id}", status_code=204)
def delete_sample(sample_id: int, db: Session = Depends(get_db), _: User = Depends(admin_only)):
    db.delete(_sample(db, sample_id))
    db.commit()


@router.post("/evaluation/samples/{sample_id}/lock")
def lock_sample(sample_id: int, body: LockIn, db: Session = Depends(get_db), _: User = Depends(editor)):
    try:
        s = service.lock_rq2(db, _sample(db, sample_id), body.accept_size_deviation)
    except EvalError as e:
        _raise(e)
    return service.sample_progress(db, s)


@router.get("/evaluation/samples/{sample_id}/media-token")
def sample_media_token(sample_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    _sample(db, sample_id)
    return {"token": access.admin_media_token(sample_id)}


# ----------------------------------------------------------------- researcher: participants
@router.post("/evaluation/samples/{sample_id}/participants", status_code=201)
def add_participants(sample_id: int, body: ParticipantsIn, db: Session = Depends(get_db),
                     _: User = Depends(editor)):
    try:
        ps = service.add_participants(db, _sample(db, sample_id), body.count)
    except EvalError as e:
        _raise(e)
    return [service.participant_link(p) for p in ps]


def _participant(db: Session, pid: int) -> EvalParticipant:
    p = db.get(EvalParticipant, pid)
    if p is None:
        raise HTTPException(404, "participant not found")
    return p


@router.get("/evaluation/participants/{participant_id}/link")
def participant_link(participant_id: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    p = _participant(db, participant_id)
    if not p.active:
        raise HTTPException(409, "participant is inactive")
    return service.participant_link(p)


@router.post("/evaluation/participants/{participant_id}/active")
def participant_active(participant_id: int, body: ActiveIn, db: Session = Depends(get_db),
                       _: User = Depends(editor)):
    """Deactivate (revokes every link) or reactivate (issues a new link)."""
    try:
        p = service.set_participant_active(db, _participant(db, participant_id), body.active)
    except EvalError as e:
        _raise(e)
    return service.participant_link(p) if p.active else {"participant_id": p.participant_id, "active": False}


# ----------------------------------------------------------------- researcher: RQ2 edits
@router.get("/evaluation/briefs")
def briefs_for_rq2(db: Session = Depends(get_db), _: User = Depends(current_user)):
    """Briefs with their video creatives, to register the automatic edit of each brief."""
    rows = db.execute(select(Brief, Project, Category).join(Project, Brief.project_id == Project.project_id)
                      .join(Category, Project.category_id == Category.category_id)
                      .order_by(Brief.brief_id.desc())).all()
    out = []
    for b, p, c in rows:
        creatives = db.scalars(select(Creative).where(Creative.brief_id == b.brief_id, Creative.type == "video")
                               .order_by(Creative.creative_id.desc())).all()
        out.append({"brief_id": b.brief_id, "project_id": p.project_id, "project_name": p.name, "category": c.name,
                    "product_name": b.product_name, "brand_name": b.brand_name,
                    "creatives": [{"creative_id": x.creative_id, "approval_status": x.approval_status,
                                   "has_file": bool(x.file_path and storage.abspath(x.file_path).is_file()),
                                   "created_at": x.created_at} for x in creatives]})
    return out


@router.post("/evaluation/samples/{sample_id}/edits/auto", status_code=201)
def add_auto_edit(sample_id: int, body: AutoEditIn, db: Session = Depends(get_db), _: User = Depends(editor)):
    try:
        e = service.add_auto_edit(db, _sample(db, sample_id), **body.model_dump())
    except EvalError as e:
        _raise(e)
    return {"edit_id": e.edit_id, "uid": e.uid, "production_seconds": e.production_seconds,
            "timing_meta": e.timing_meta, "blind_status": e.blind_status}


@router.post("/evaluation/samples/{sample_id}/edits/manual", status_code=201)
def add_manual_edit(sample_id: int, brief_id: int = Form(...), production_seconds: float = Form(...),
                    editor_code: str | None = Form(None), timing_note: str | None = Form(None),
                    notes: str | None = Form(None), file: UploadFile = File(...), db: Session = Depends(get_db),
                    _: User = Depends(editor)):
    try:
        e = service.add_manual_edit(db, _sample(db, sample_id), brief_id=brief_id, filename=file.filename or "",
                                    stream=file.file, production_seconds=production_seconds,
                                    editor_code=editor_code or None, timing_note=timing_note, notes=notes)
    except EvalError as e:
        _raise(e)
    return {"edit_id": e.edit_id, "uid": e.uid, "production_seconds": e.production_seconds,
            "blind_status": e.blind_status}


def _edit(db: Session, edit_id: int) -> EvalEdit:
    e = db.get(EvalEdit, edit_id)
    if e is None:
        raise HTTPException(404, "edit not found")
    return e


@router.delete("/evaluation/edits/{edit_id}", status_code=204)
def delete_edit(edit_id: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    try:
        service.delete_edit(db, _edit(db, edit_id))
    except EvalError as e:
        _raise(e)


@router.post("/evaluation/edits/{edit_id}/blind")
def retry_blind(edit_id: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    e = _edit(db, edit_id)
    service.retry_blind(db, e)
    return {"edit_id": e.edit_id, "blind_status": e.blind_status}


# ----------------------------------------------------------------- researcher: consensus, analysis, exports
@router.get("/evaluation/samples/{sample_id}/consensus")
def consensus(sample_id: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    try:
        return service.consensus_view(db, _sample(db, sample_id))
    except EvalError as e:
        _raise(e)


@router.put("/evaluation/samples/{sample_id}/consensus")
def put_consensus(sample_id: int, body: ConsensusIn, db: Session = Depends(get_db), user: User = Depends(editor)):
    try:
        c = service.set_consensus(db, _sample(db, sample_id), user_id=user.user_id, **body.model_dump())
    except EvalError as e:
        _raise(e)
    return {"indicator": c.indicator, "unit": c.unit, "answer": c.answer, "method": c.method}


@router.get("/evaluation/samples/{sample_id}/analysis")
def analysis(sample_id: int, ci: bool = True, db: Session = Depends(get_db), _: User = Depends(current_user)):
    s = _sample(db, sample_id)
    try:
        return service.rq1_analysis(db, s, with_ci=ci) if s.kind == "rq1" else service.rq2_analysis(db, s)
    except EvalError as e:
        _raise(e)


@router.get("/evaluation/samples/{sample_id}/export/{table}.csv", response_class=PlainTextResponse)
def export_csv(sample_id: int, table: str, db: Session = Depends(get_db), _: User = Depends(current_user)):
    s = _sample(db, sample_id)
    try:
        rows = service.export_rows(db, s, table)
    except EvalError as e:
        _raise(e)
    return PlainTextResponse(service.to_csv(rows), media_type="text/csv; charset=utf-8", headers={
        "Content-Disposition": f'attachment; filename="{s.kind}_sample{s.sample_id}_{table}.csv"'})


# ----------------------------------------------------------------- participant screens (signed link)
def _p(db: Session, token: str) -> EvalParticipant:
    try:
        return service.resolve_participant(db, token)
    except EvalError as e:
        _raise(e)


@router.get("/eval/p/{token}")
def p_session(token: str, db: Session = Depends(get_db)):
    return service.session_info(db, _p(db, token))


@router.post("/eval/p/{token}/consent")
def p_consent(token: str, body: ConsentIn, db: Session = Depends(get_db)):
    p = _p(db, token)
    try:
        service.give_consent(db, p, body.accept, body.declaration)
    except EvalError as e:
        _raise(e)
    return service.session_info(db, p)


@router.get("/eval/p/{token}/next")
def p_next(token: str, db: Session = Depends(get_db)):
    p = _p(db, token)
    try:
        nxt = service.coder_next(db, p) if p.role == "coder" else service.rater_next(db, p)
    except EvalError as e:
        _raise(e)
    return {"done": nxt is None, "item": nxt}


@router.get("/eval/p/{token}/items/{uid}")
def p_item(token: str, uid: str, db: Session = Depends(get_db)):
    p = _p(db, token)
    if p.role != "coder":
        raise HTTPException(403, "raters see the videos one by one in the order shown")
    try:
        return service.coder_item(db, p, uid)
    except EvalError as e:
        _raise(e)


@router.get("/eval/p/{token}/items")
def p_items(token: str, db: Session = Depends(get_db)):
    """Coder's own list (opaque ids and done flags) for revisiting earlier items."""
    p = _p(db, token)
    if p.role != "coder":
        raise HTTPException(403, "only for coders")
    done = service.done_items(db, p)
    ids = {i.uid: i.item_id for i in db.scalars(select(EvalSampleItem).where(EvalSampleItem.sample_id == p.sample_id))}
    return [{"uid": u, "position": n, "done": ids.get(u) in done} for n, u in enumerate(p.presentation_order, 1)]


@router.put("/eval/p/{token}/codings/{uid}")
def p_coding(token: str, uid: str, body: CodingIn, db: Session = Depends(get_db)):
    p = _p(db, token)
    try:
        return service.save_coding(db, p, uid, body.answers, body.shot_roles)
    except EvalError as e:
        _raise(e)


@router.post("/eval/p/{token}/ratings")
def p_rating(token: str, body: RatingIn, db: Session = Depends(get_db)):
    p = _p(db, token)
    try:
        return service.save_rating(db, p, body.uid, body.score)
    except EvalError as e:
        _raise(e)


@router.get("/eval/media/{uid}")
def eval_media(uid: str, t: str = Query(...), db: Session = Depends(get_db)):
    """Blind video by opaque id; accepts a participant link token or a researcher media token."""
    try:
        path = service.resolve_media(db, uid, t)
    except EvalError as e:
        _raise(e)
    return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "private, no-store"})
