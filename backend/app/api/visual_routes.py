"""F6 routes: UC14 visual creatives (DFD 8.0). Approval reuses PATCH /api/creatives/{id}; files and reports are
served by the creative routes (image/png for visuals)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.deps import current_user, editor
from app.api.planning_routes import _creative_out
from app.core.db import get_db
from app.core.queue import enqueue
from app.core.rules import load_settings
from app.models import Brief, User
from app.p8_visual import service as vsvc

router = APIRouter(prefix="/api")


class VisualRequest(BaseModel):
    aspect_ratios: list[str] | None = None


def _brief(db: Session, brief_id: int) -> Brief:
    b = db.get(Brief, brief_id)
    if b is None:
        raise HTTPException(404, "brief not found")
    return b


@router.post("/briefs/{brief_id}/visuals", status_code=202)
def request_visuals(brief_id: int, body: VisualRequest | None = None, db: Session = Depends(get_db),
                    _: User = Depends(editor)):
    """UC14: candidate frames (code) → observations, headline, CTA (model) → frame chosen by code → layout."""
    b = _brief(db, brief_id)
    ratios = (body.aspect_ratios if body else None) or load_settings("visual").get("aspect_ratios")
    known = load_settings("render").get("formats")
    bad = [r for r in ratios if r not in known]
    if bad:
        raise HTTPException(422, f"unknown aspect ratio(s) {bad}; use {sorted(known)}")
    if vsvc.job_status(b.brief_id).get("status") in ("queued", "running"):
        raise HTTPException(409, "visuals are already being generated for this brief")
    vsvc.set_job(b.brief_id, status="queued", aspect_ratios=ratios)
    enqueue("app.p8_visual.service.build_visuals_job", b.brief_id, ratios, job_timeout=1800)
    return {"status": "queued", "aspect_ratios": ratios}


@router.get("/briefs/{brief_id}/visuals")
def list_visuals(brief_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    b = _brief(db, brief_id)
    return {"job": vsvc.job_status(b.brief_id), "formats": load_settings("visual").get("aspect_ratios"),
            "creatives": [_creative_out(c) for c in vsvc.visual_creatives(db, b.brief_id)]}
