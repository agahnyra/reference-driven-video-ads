"""Periodic competitor-content sampling (DFD 7.0 -> D6 REFERENCE_METRIC; UC16, UC20).

A self-rescheduling RQ job (the worker runs ``with_scheduler=True``) wakes up every ``tick`` minutes (the
smallest per-platform interval of ``config/settings/collection.json``). On each tick, for every platform that is
*due* (its last run is at least its sampling interval ago):

- a collector without API keys is reported as ``disabled`` without any network call or DB query (live access is
  opt-in, so this is the normal state until the keys are set in ``.env``);
- otherwise :func:`app.p7_references.service.sync_competitor` runs for every competitor with only that
  collector and the platform's lookback window, appending new ``REFERENCE_METRIC`` samples. Repeated hourly Reddit
  samples are what ``score_growth_24h`` (Table 3.5) needs.

State (on/off flag, current job id, last run per platform, last tick summary) lives in Redis, not in the database
(no ERD change). Only one tick chain runs: a tick whose job id is not the stored one exits without rescheduling.
Admin endpoints: ``POST /api/collection/schedule`` and ``GET /api/collection/status``.
"""
from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.rules import load_settings

JOB_FUNC = "app.p7_references.scheduler.collection_tick"
KEY_PREFIX = "mis492:collection:"
# Own queue, listened to before "default" by the worker, so an hourly tick does not wait behind long media jobs.
QUEUE_NAME = "collection"


# --------------------------------------------------------------------------- configuration (collection.json)
@dataclass(frozen=True)
class CollectionConfig:
    intervals: dict[str, int]  # platform -> minutes between samples
    lookback_days: dict[str, int | None]  # platform -> collection window (None = no window)
    max_pages: dict[str, int]  # platform -> page cap per run
    version: str

    @property
    def tick_minutes(self) -> int:
        return min(self.intervals.values())


def load_config() -> CollectionConfig:
    s = load_settings("collection")
    intervals = {p: int(v) for p, v in s.get("sampling_interval_minutes").items()}
    if not intervals or min(intervals.values()) <= 0:
        raise ValueError("collection.json: sampling_interval_minutes must be positive")
    return CollectionConfig(
        intervals=intervals,
        lookback_days={p: (None if v is None else int(v)) for p, v in s.get("lookback_days").items()},
        max_pages={p: int(v) for p, v in s.get("max_pages").items()},
        version=s.version,
    )


# --------------------------------------------------------------------------- pure helpers
def due_platforms(platforms: Iterable[str], last_runs: dict[str, datetime | None], intervals: dict[str, int],
                  now: datetime) -> list[str]:
    """Platforms never run before, or whose last run is at least their interval ago. Platforms without an
    interval in the configuration are never due."""
    out = []
    for p in platforms:
        if p not in intervals:
            continue
        last = last_runs.get(p)
        if last is None or now - last >= timedelta(minutes=intervals[p]):
            out.append(p)
    return out


def since_for(platform: str, lookback_days: dict[str, int | None], now: datetime) -> datetime | None:
    days = lookback_days.get(platform)
    return None if days is None else now - timedelta(days=days)


# --------------------------------------------------------------------------- state
class State(Protocol):
    def is_enabled(self) -> bool: ...
    def set_enabled(self, value: bool) -> None: ...
    def job_id(self) -> str | None: ...
    def set_job_id(self, value: str | None) -> None: ...
    def last_run(self, platform: str) -> datetime | None: ...
    def set_last_run(self, platform: str, value: datetime) -> None: ...
    def save_status(self, status: dict) -> None: ...
    def load_status(self) -> dict | None: ...


class _KVState:
    """State over a minimal key-value store (``get``/``set``/``delete`` of strings)."""

    def _get(self, key: str) -> str | None:
        raise NotImplementedError

    def _set(self, key: str, value: str) -> None:
        raise NotImplementedError

    def _del(self, key: str) -> None:
        raise NotImplementedError

    def is_enabled(self) -> bool:
        return self._get("enabled") == "1"

    def set_enabled(self, value: bool) -> None:
        self._set("enabled", "1" if value else "0")

    def job_id(self) -> str | None:
        return self._get("job_id") or None

    def set_job_id(self, value: str | None) -> None:
        if value:
            self._set("job_id", value)
        else:
            self._del("job_id")

    def last_run(self, platform: str) -> datetime | None:
        raw = self._get(f"last_run:{platform}")
        return datetime.fromisoformat(raw) if raw else None

    def set_last_run(self, platform: str, value: datetime) -> None:
        self._set(f"last_run:{platform}", value.isoformat())

    def save_status(self, status: dict) -> None:
        self._set("last_tick", json.dumps(status, default=str))

    def load_status(self) -> dict | None:
        raw = self._get("last_tick")
        return json.loads(raw) if raw else None


class MemoryState(_KVState):
    """In-process state (tests)."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def _get(self, key: str) -> str | None:
        return self.data.get(key)

    def _set(self, key: str, value: str) -> None:
        self.data[key] = value

    def _del(self, key: str) -> None:
        self.data.pop(key, None)


class RedisState(_KVState):
    def __init__(self, conn=None) -> None:
        if conn is None:
            from app.core.queue import redis_conn

            conn = redis_conn()
        self._r = conn

    def _get(self, key: str) -> str | None:
        raw = self._r.get(KEY_PREFIX + key)
        return raw.decode() if isinstance(raw, bytes) else raw

    def _set(self, key: str, value: str) -> None:
        self._r.set(KEY_PREFIX + key, value)

    def _del(self, key: str) -> None:
        self._r.delete(KEY_PREFIX + key)


# --------------------------------------------------------------------------- job backend (RQ)
class JobBackend(Protocol):
    def enqueue_now(self, job_id: str) -> None: ...
    def enqueue_in(self, minutes: int, job_id: str) -> None: ...
    def pending(self, job_id: str) -> bool: ...
    def scheduled_at(self, job_id: str) -> datetime | None: ...
    def delete(self, job_id: str) -> None: ...


class RqBackend:
    def __init__(self) -> None:
        from app.core.queue import queue

        self._q = queue(QUEUE_NAME)

    def enqueue_now(self, job_id: str) -> None:
        self._q.enqueue(JOB_FUNC, job_id=job_id)

    def enqueue_in(self, minutes: int, job_id: str) -> None:
        self._q.enqueue_in(timedelta(minutes=minutes), JOB_FUNC, job_id=job_id)

    def _job(self, job_id: str):
        from rq.exceptions import NoSuchJobError
        from rq.job import Job

        try:
            return Job.fetch(job_id, connection=self._q.connection)
        except NoSuchJobError:
            return None

    def pending(self, job_id: str) -> bool:
        job = self._job(job_id)
        return job is not None and job.get_status(refresh=True) in {"queued", "scheduled", "started", "deferred"}

    def scheduled_at(self, job_id: str) -> datetime | None:
        from rq.registry import ScheduledJobRegistry

        try:
            at = ScheduledJobRegistry(queue=self._q).get_scheduled_time(job_id)
        except Exception:  # not scheduled (queued, running or gone)
            return None
        return at if at.tzinfo else at.replace(tzinfo=UTC)

    def delete(self, job_id: str) -> None:
        job = self._job(job_id)
        # A running tick is left alone: it sees the "off" flag when it finishes and does not reschedule.
        if job is not None and job.get_status(refresh=True) != "started":
            job.delete()


def _new_job_id() -> str:
    return f"collection-tick-{uuid.uuid4().hex[:12]}"


# Factories (monkeypatched in tests).
def _state() -> State:
    return RedisState()


def _backend() -> JobBackend:
    return RqBackend()


# --------------------------------------------------------------------------- one tick
def run_tick(db: Session, state: State, now: datetime | None = None, collectors: list | None = None,
             sync: Callable[..., dict] | None = None) -> dict:
    """Sample every due platform once for every competitor. Returns (and stores) a summary per platform:
    ``not_due`` | ``disabled`` (no keys, no network) | ``ok`` (with counts) | ``error`` (with messages)."""
    from app.models import Competitor
    from app.p7_references import service
    from app.p7_references.collectors import get_collectors

    cfg = load_config()
    now = now or datetime.now(UTC)
    sync = sync or service.sync_competitor
    cols = collectors if collectors is not None else get_collectors(cfg.max_pages)
    by_platform = {c.platform: c for c in cols}
    due = set(due_platforms(by_platform, {p: state.last_run(p) for p in by_platform}, cfg.intervals, now))

    summary: dict[str, Any] = {"started_at": now.isoformat(), "settings_version": cfg.version, "platforms": {}}
    runnable = []
    for p, col in by_platform.items():
        if p not in due:
            summary["platforms"][p] = {"status": "not_due"}
        elif not col.enabled():
            summary["platforms"][p] = {"status": "disabled",
                                       "message": "API keys not configured (live collection deferred)"}
        else:
            runnable.append(p)

    competitors = db.scalars(select(Competitor).order_by(Competitor.competitor_id)).all() if runnable else []
    for p in runnable:
        since = since_for(p, cfg.lookback_days, now)
        res: dict[str, Any] = {"status": "ok", "competitors": 0, "created": 0, "updated": 0, "errors": [],
                               "since": since.isoformat() if since else None}
        for comp in competitors:
            try:
                out = sync(db, comp, collectors=[by_platform[p]], since=since).get(p, {})
            except Exception as exc:  # one competitor must not stop the others
                db.rollback()
                out = {"status": "error", "message": type(exc).__name__}
            res["competitors"] += 1
            if out.get("status") == "ok":
                res["created"] += int(out.get("created", 0))
                res["updated"] += int(out.get("updated", 0))
            elif out.get("status") == "error":
                res["errors"].append({"competitor_id": comp.competitor_id, "message": str(out.get("message"))[:300]})
        if res["errors"] and len(res["errors"]) == res["competitors"]:
            res["status"] = "error"
        state.set_last_run(p, now)
        summary["platforms"][p] = res
    summary["finished_at"] = datetime.now(UTC).isoformat()
    state.save_status(summary)
    return summary


def collection_tick() -> dict:
    """RQ job: run one tick and schedule the next one while sampling is switched on."""
    from rq import get_current_job

    from app.core.db import SessionLocal

    state, backend = _state(), _backend()
    if not state.is_enabled():
        return {"skipped": "sampling is switched off"}
    job = get_current_job()
    if job is not None and state.job_id() not in (None, job.id):
        return {"skipped": "stale tick chain"}
    try:
        with SessionLocal() as db:
            return run_tick(db, state)
    finally:
        if state.is_enabled():
            nxt = _new_job_id()
            state.set_job_id(nxt)
            backend.enqueue_in(load_config().tick_minutes, nxt)


# --------------------------------------------------------------------------- start / stop / status
def start(state: State | None = None, backend: JobBackend | None = None) -> dict:
    """Switch sampling on. A first tick is queued immediately unless a tick is already pending."""
    state, backend = state or _state(), backend or _backend()
    state.set_enabled(True)
    current = state.job_id()
    if not (current and backend.pending(current)):
        current = _new_job_id()
        state.set_job_id(current)
        backend.enqueue_now(current)
    return status(state, backend)


def stop(state: State | None = None, backend: JobBackend | None = None) -> dict:
    """Switch sampling off and remove the pending tick (a running tick finishes but does not reschedule)."""
    state, backend = state or _state(), backend or _backend()
    state.set_enabled(False)
    current = state.job_id()
    if current:
        backend.delete(current)
        state.set_job_id(None)
    return status(state, backend)


def status(state: State | None = None, backend: JobBackend | None = None) -> dict:
    from app.p7_references.collectors import get_collectors

    state, backend = state or _state(), backend or _backend()
    cfg = load_config()
    current = state.job_id()
    nxt = backend.scheduled_at(current) if current else None
    platforms = {}
    for col in get_collectors():
        last = state.last_run(col.platform)
        platforms[col.platform] = {
            "keys_configured": col.enabled(),
            "interval_minutes": cfg.intervals.get(col.platform),
            "lookback_days": cfg.lookback_days.get(col.platform),
            "max_pages": cfg.max_pages.get(col.platform),
            "last_run_at": last.isoformat() if last else None,
        }
    return {
        "enabled": state.is_enabled(),
        "job_id": current,
        "job_pending": bool(current and backend.pending(current)),
        "next_run_at": nxt.isoformat() if nxt else None,
        "tick_minutes": cfg.tick_minutes,
        "settings_version": cfg.version,
        "platforms": platforms,
        "last_tick": state.load_status(),
    }
