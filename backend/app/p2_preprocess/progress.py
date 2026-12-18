"""Stage progress of a media's processing run, stored in MEDIA.processing_progress (technical
JSONB, ERD deviation) so the panel can show it and an interrupted run can resume.

{"run_id", "stage": "preprocess" | "analysis" | "finish" | "done" | "failed" | "paused" | "held",
 "segments": [{"index", "start", "end", "status": "pending" | "running" | "done" | "failed", "clips", "cost_usd",
               "attempts", "error"}],
 "done": n, "total": n, "cost_usd", "cost_base_usd", "cost_cap_usd", "llm_cost", "message", "updated_at"}
cost_usd is the spend of the media's cost scope (app.core.llm.budget ledger) over every model call of the run (the
reportable figure); cost_by_pass splits it into analysis, overlay, screen_content and clip_state; cost_base_usd what
it held when the run or its last resume started; llm_cost the budget snapshot of the last analysis request (R8).
"clip_state": the ingest's product-state pass (jobs.observe_states_safely): {"status": "done" | "current" |
"over_cap" | "cap_reached" | "incomplete" | "failed" | "skipped" | "disabled", "requests", "clips", "seconds",
"estimate_usd", "cap_usd", "rules", "spent_usd", ...}; any status but done/current also sets "message".
"held": an operator hold (e.g. while an evaluation step waits for a check). Nothing starts a held media (resume,
analyze, the processing job); ``release`` lifts it.
"""
from __future__ import annotations

import json
import time
import uuid


def new_run() -> dict:
    return {"run_id": uuid.uuid4().hex[:12], "stage": "preprocess", "segments": [], "done": 0, "total": 0,
            "cost_usd": 0.0, "cost_base_usd": 0.0, "message": None,
            "started_at": time.time(), "updated_at": time.time()}


def save(db, media, prog: dict, **updates) -> dict:
    prog = {**prog, **updates, "updated_at": time.time()}
    prog["done"] = sum(1 for s in prog.get("segments", []) if s["status"] == "done")
    prog["total"] = len(prog.get("segments", []))
    media.processing_progress = json.loads(json.dumps(prog))  # a new object so SQLAlchemy sees the change
    db.commit()
    return prog


def segment(prog: dict, index: int) -> dict:
    return next(s for s in prog["segments"] if s["index"] == index)


def next_pending(prog: dict) -> int | None:
    """First request that still has to run: pending, or running when a job died (a request that ended with a
    model error is not retried automatically; resume sets it back to pending)."""
    for s in prog.get("segments", []):
        if s["status"] in ("pending", "running"):
            return s["index"]
    return None


# ----------------------------------------------------------------------------- LLM cost of a run
def scope(media_id: int) -> str:
    from app.core.llm import budget

    return budget.media_scope(media_id)


def cap_for(media, prog: dict) -> float:
    """Cap of the run's current allowance: what was already spent when the run (or its resume) started, plus
    the per-media cap of llm.json media_cost_cap."""
    from app.core.llm import budget

    return round(prog.get("cost_base_usd", 0.0) + budget.media_cap_usd(media.duration_sec), 4)


def spent(media_id: int) -> float:
    from app.core.llm import budget

    return budget.default_ledger().spent(scope(media_id))


# ----------------------------------------------------------------------------- operator hold
HELD = "held"


def is_held(media) -> bool:
    return (media.processing_progress or {}).get("stage") == HELD


def hold(db, media, reason: str) -> dict:
    media.processing_status, media.processing_error = "uploaded", f"held: {reason}"
    return save(db, media, media.processing_progress or new_run(), stage=HELD, message=f"held: {reason}")


def release(db, media) -> dict:
    media.processing_error = None
    return save(db, media, media.processing_progress or new_run(), stage="released", message=None)
