"""F1x routes: final-video quality review (UC13 extension, F1x design §3.2). Advisory; never blocks approval."""
from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.deps import current_user, editor
from app.core.db import get_db
from app.core.queue import enqueue
from app.core.rules import load_settings
from app.models import Creative, User
from app.p3_analysis import creative_review as cr

router = APIRouter(prefix="/api")


@router.post("/creatives/{creative_id}/review", status_code=202)
def start_review(creative_id: int, db: Session = Depends(get_db), _: User = Depends(editor)):
    c = db.get(Creative, creative_id)
    why = cr.reviewable(c)
    if why == "creative not found":
        raise HTTPException(404, why)
    if why:
        raise HTTPException(409, why)
    timeout = load_settings(cr.SETTINGS).get("job_timeout_sec")
    cur = cr.read_review(c)
    if cur.get("status") in ("queued", "running") and time.time() - cur.get("updated_at", 0) < timeout:
        return {"status": cur["status"]}  # a status older than the job timeout is stale (job lost)
    cr.write_status(c, "queued")
    enqueue("app.p3_analysis.creative_review.review_creative_job", c.creative_id, job_timeout=timeout)
    return {"status": "queued"}


@router.get("/creatives/{creative_id}/review")
def get_review(creative_id: int, db: Session = Depends(get_db), _: User = Depends(current_user)):
    c = db.get(Creative, creative_id)
    if c is None:
        raise HTTPException(404, "creative not found")
    return cr.read_review(c)
