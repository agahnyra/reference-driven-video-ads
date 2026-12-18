"""Music after plan approval: Off / Library / AI, chosen by the user (F5b design §11).

Choice: a plan override (``plan_meta.audio.music_choice``) > the brief's choice > the project default > the settings
default (``audio.json`` ``auto_music.default_choice``, currently ai; spend capped per
plan). Brief and project choices are a runtime layer of D8 kept as one JSON document in the storage volume
(same pattern as the model selection):

    storage/settings/music_choice.json
    {"revision": 3, "projects": {"2": "library"}, "briefs": {"7": "ai"},
     "history": [{"ts": ..., "user_id": 1, "scope": "brief:7", "old": null, "new": "ai"}]}

No ERD table or field is added. After approval ``after_approval`` enqueues ``auto_music_job`` unless nothing has to
change. The job is idempotent:
  - same timing (roles and slot lengths) and same choice as the last finished run: nothing is done;
  - music the user removed is never added back (until the user runs it or sets a choice again);
  - a track the user placed themselves is kept;
  - a changed timeline re-fits the track this job placed before (no new spend);
  - AI generation stops at the per-plan spend cap;
  - a generated track the cut grid cannot reach is generated again inside the cap (``tempo_retries``);
  - a hook variant with its parent's length and cut grid plays the parent's track (no second payment).
Every decision goes to the plan change log and ``plan_meta.audio.auto_music``; the render waits for a queued or
running job and writes the state into the edit report (R8).

Failure handling (``auto_music.timeouts``): the job runs under an RQ ``job_timeout``; a job that RQ
marks failed/stopped/canceled (a crash, a timeout, a host that slept) or that is still "running" after the job
timeout counts as failed at once (``live_state``), so the render goes ahead without music and warns in the edit
report, and the next approval or "run now" queues it again. A paid track is kept before its analysis and reused."""
from __future__ import annotations

import calendar
import hashlib
import json
import logging
import os
import threading
import time
import traceback
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core import storage
from app.core.db import SessionLocal
from app.core.rules import load_settings
from app.models import AudioFile, Brief, Plan, Profile
from app.p4_planning.audio import libraries, music_analysis

log = logging.getLogger(__name__)
REL_PATH = "settings/music_choice.json"
ACTIVE = ("queued", "running")
_lock = threading.Lock()


class MusicChoiceError(ValueError):
    pass


def cfg() -> dict:
    return load_settings("audio").get("auto_music")


# ----------------------------------------------------------------------------- choice store (D8 runtime layer)
def load_doc() -> dict:
    p = storage.abspath(REL_PATH)
    doc = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    doc.setdefault("revision", 0)
    doc.setdefault("projects", {})
    doc.setdefault("briefs", {})
    doc.setdefault("history", [])
    return doc


def _save(doc: dict) -> None:
    p = storage.abspath(REL_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def _check(choice: str | None) -> None:
    if choice is not None and choice not in cfg()["choices"]:
        raise MusicChoiceError(f"unknown music choice '{choice}'; use one of {cfg()['choices']} or null")


def set_choice(scope: str, key: int, choice: str | None, user_id: int | None, reason: str | None = None) -> dict:
    """scope ``project`` or ``brief``; ``None`` clears it (the next level applies). ``reason`` goes into the
    history entry (e.g. a restore after an operator mistake)."""
    if scope not in ("project", "brief"):
        raise MusicChoiceError(f"unknown scope {scope}")
    _check(choice)
    with _lock:
        doc = load_doc()
        bucket = doc["projects" if scope == "project" else "briefs"]
        old = bucket.get(str(key))
        if choice is None:
            bucket.pop(str(key), None)
        else:
            bucket[str(key)] = choice
        doc["revision"] += 1
        doc["history"].append({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "user_id": user_id,
                               "scope": f"{scope}:{key}", "old": old, "new": choice,
                               **({"reason": reason} if reason else {})})
        _save(doc)
    return {"scope": scope, "id": key, "choice": choice, "revision": doc["revision"]}


def choice_of(scope: str, key: int) -> str | None:
    doc = load_doc()
    return doc["projects" if scope == "project" else "briefs"].get(str(key))


def resolve_brief(brief: Brief) -> tuple[str, str]:
    doc = load_doc()
    if str(brief.brief_id) in doc["briefs"]:
        return doc["briefs"][str(brief.brief_id)], "brief"
    if str(brief.project_id) in doc["projects"]:
        return doc["projects"][str(brief.project_id)], "project"
    return cfg()["default_choice"], "default"


def resolve(db: Session, plan: Plan) -> tuple[str, str]:
    """(choice, source): plan > brief > project > default."""
    ov = ((plan.plan_meta or {}).get("audio") or {}).get("music_choice")
    if ov:
        return ov, "plan"
    return resolve_brief(db.get(Brief, plan.brief_id))


# ----------------------------------------------------------------------------- state helpers
def _svc():
    from app.p4_planning.audio import service

    return service


def state(plan: Plan) -> dict:
    return dict(((plan.plan_meta or {}).get("audio") or {}).get("auto_music") or {})


def _rq_status(job_id: str | None) -> str | None:
    """The RQ status of the music job: 'missing' when Redis has no such job, None when it cannot be checked."""
    if not job_id:
        return None
    try:
        from rq.exceptions import NoSuchJobError
        from rq.job import Job

        from app.core.queue import redis_conn

        try:
            st = Job.fetch(job_id, connection=redis_conn()).get_status()
        except NoSuchJobError:
            return "missing"
        return getattr(st, "value", st)
    except Exception:  # noqa: BLE001  (Redis down: no decision)
        return None


def _age_sec(st: dict, now: float | None = None) -> float | None:
    try:
        t = calendar.timegm(time.strptime(st["at"], "%Y-%m-%dT%H:%M:%SZ"))
    except (KeyError, TypeError, ValueError):
        return None
    return (now if now is not None else time.time()) - t


def lost_reason(st: dict, rq_status: str | None, age_sec: float | None, c: dict) -> str | None:
    """Why a queued/running music job will never finish, or None while it still can (pure)."""
    if st.get("status") not in ACTIVE:
        return None
    if rq_status in ("failed", "stopped", "canceled"):
        return f"the music job ended as {rq_status} in the queue (crash, timeout or the host slept)"
    t = c["timeouts"]
    if st.get("status") == "running" and age_sec is not None and age_sec > t["job_sec"] + t["stale_grace_sec"]:
        return f"the music job has been running for {age_sec:.0f} s, longer than its {t['job_sec']} s timeout"
    if rq_status == "missing" and age_sec is not None and age_sec > t["stale_grace_sec"]:
        return "the music job is no longer in the queue"
    return None


def live_state(db: Session, plan: Plan, user_id: int | None = None) -> dict:
    """The state, with a lost job marked failed (and logged) so nothing waits for it or skips a new run."""
    st = state(plan)
    why = lost_reason(st, _rq_status(st.get("job_id")) if st.get("status") in ACTIVE else None, _age_sec(st), cfg())
    if why is None:
        return st
    return _commit_state(db, plan, user_id, status="failed", reason=why, error=None)


def report_warnings(plan_meta: dict | None) -> list[dict]:
    """Edit-report warnings (R8) when the chosen music did not make it into the render."""
    st = ((plan_meta or {}).get("audio") or {}).get("auto_music") or {}
    if st.get("status") not in ("failed", *ACTIVE):
        return []
    why = st.get("reason") or st.get("error") or st.get("status")
    return [{"ref": "F5b §11 music after approval", "rule": "auto_music", "level": "warning",
             "source": "design decision", "message": f"rendered without the {st.get('choice') or 'chosen'} music: "
                                                    f"{why}"}]


def with_deadline(fn, sec: float, what: str):
    """Run fn with a wall-clock deadline (the providers' own timeouts are per request and retry). The worker
    thread cannot be killed; it ends with the RQ work horse."""
    from concurrent.futures import ThreadPoolExecutor
    from concurrent.futures import TimeoutError as FutureTimeout

    ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"deadline-{what}")
    fut = ex.submit(fn)
    try:
        return fut.result(timeout=sec)
    except FutureTimeout:
        raise TimeoutError(f"{what} did not finish within {sec:.0f} s") from None
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def _set_state(plan: Plan, **kv) -> dict:
    st = {**state(plan), **kv, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    _svc()._set_meta(plan, auto_music=st)
    return st


def fingerprint(timeline: list[dict]) -> str:
    """Timing the music depends on: slot order, roles and lengths (clip swaps with the same timing do not count)."""
    key = json.dumps([[r["role"], round(r["length"], 3)] for r in timeline])
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def set_plan_choice(db: Session, plan: Plan, choice: str | None, user_id: int | None) -> dict:
    """The plan's own override (None clears it). Setting a choice is the user's own decision, so it also lifts the
    'removed by the user' hold."""
    _check(choice)
    svc = _svc()
    svc._set_meta(plan, music_choice=choice, music_removed_by_user=False if choice else
                  svc._meta(plan).get("music_removed_by_user", False))
    svc._log(plan, user_id, "music_choice", choice=choice, scope="plan")
    st = state(plan)
    if st.get("route") and choice and st["route"] != choice:
        # the user's own choice: the placed track's route no longer holds back the job
        _set_state(plan, route=None)
    db.commit()
    c, src = resolve(db, plan)
    return {"choice": c, "source": src}


def place_track(db: Session, plan: Plan, audio_file_id: int, route: str, reason: str, by: str,
                user_id: int | None = None) -> dict:
    """Place a chosen music track on a draft plan: a licence-clean library/owned track (route ``library``) or one
    of this plan's own earlier generations (route ``ai``). The plan's choice is set to the route, so the job after
    approval re-fits this track and never generates (a hand-written state with a mismatched choice could otherwise
    start a new paid generation). The spend counter is not touched."""
    svc = _svc()
    if route not in ("library", "ai"):
        raise svc.AudioError(f"route '{route}' is not library or ai")
    reason = (reason or "").strip()
    if not reason or not (by or "").strip():
        raise svc.AudioError("placing a track needs a reason and who decided it (R8)")
    if plan.status != "draft":
        raise svc.AudioError("a track is placed only on a draft plan; reopen it first")
    af = db.get(AudioFile, audio_file_id)
    if af is None or af.type != "music":
        raise svc.AudioError(f"audio file {audio_file_id} is not a music track")
    svc.require_license(af)
    own_gen = {a.audio_file_id for a in earlier_tracks(db, plan)}
    if route == "ai" and af.audio_file_id not in own_gen:
        raise svc.AudioError(f"audio file {audio_file_id} is not an earlier generation of plan {plan.plan_id}")
    if route == "library" and af.license == "generated":
        raise svc.AudioError(f"audio file {audio_file_id} is a generated track; use route 'ai'")
    res = svc.use_track(db, plan, af, user_id, align=False)
    svc._set_meta(plan, music_choice=route, music_removed_by_user=False)
    svc._log(plan, user_id, "music_choice", choice=route, scope="plan", reason=reason, by=by)
    svc._log(plan, user_id, "music_placed", audio_file_id=af.audio_file_id, route=route, reason=reason, by=by)
    return _commit_state(db, plan, user_id, choice=route, choice_source="plan", status="done", route=route,
                         audio_file_id=af.audio_file_id, placed_by=by, reason=reason, error=None, estimate_usd=0.0,
                         n6=_n6_of(db, plan, af.audio_file_id), tempo=tempo_check(db, plan, af.audio_file_id),
                         beat_align=res["beat_align"], fingerprint=fingerprint(svc._timeline(db, plan)))


# ----------------------------------------------------------------------------- trigger
def after_approval(db: Session, plan: Plan, user_id: int | None, force: bool = False) -> dict:
    """Called once the plan is approved (UC10). Decides synchronously whether a job is needed; enqueues it."""
    svc = _svc()
    try:   # the stored plan errors follow the approval's live recheck (never blocks the music)
        svc.refresh_plan_errors_at_approval(db, plan, user_id)
    except Exception:  # noqa: BLE001
        db.rollback()
        log.warning("plan_errors refresh at approval failed for plan %s", plan.plan_id, exc_info=True)
    choice, src = resolve(db, plan)
    st = live_state(db, plan, user_id)
    fp = fingerprint(svc._timeline(db, plan))
    if choice == "off":
        return _commit_state(db, plan, user_id, choice=choice, choice_source=src, status="off", reason="music off")
    if st.get("status") in ACTIVE and not force:
        return st
    if svc._meta(plan).get("music_removed_by_user") and not force:
        return _commit_state(db, plan, user_id, choice=choice, choice_source=src, status="skipped",
                             reason="the user removed the music; not added again")
    if (not force and st.get("status") == "done" and st.get("fingerprint") == fp and st.get("choice") == choice
            and _auto_item_present(db, plan, st)):
        return st
    if not force and st.get("placed_by") and _auto_item_present(db, plan, st):
        # a track placed by place_track that is on the grid and passes N-6 at the
        # current timing is re-fitted here and kept; no job is queued, so no generation can follow
        af = db.get(AudioFile, st["audio_file_id"])
        if tempo_check(db, plan, af.audio_file_id)["on_grid"]:
            n6 = _n6_of(db, plan, af.audio_file_id)
            if not n6_fails(n6):
                res = svc.use_track(db, plan, af, user_id, align=False)
                return _commit_state(db, plan, user_id, choice=choice, choice_source=src, status="done",
                                     route=st.get("route"), audio_file_id=af.audio_file_id, n6=n6, fingerprint=fp,
                                     spent_usd=spent_ledger(db, plan), beat_align=res["beat_align"],
                                     reason=f"kept the placed track at approval ({st.get('placed_by')}; on the "
                                            f"grid, N-6 {n6['spread_db'] if n6 else '?'} dB)")
    # the job id is ours and written before the enqueue, so a fast job never has its state overwritten
    job_id = f"auto_music_{plan.plan_id}_{uuid.uuid4().hex[:8]}"
    st = _set_state(plan, choice=choice, choice_source=src, status="queued", reason=None, error=None, job_id=job_id)
    svc._log(plan, user_id, "auto_music_queued", choice=choice, choice_source=src)
    db.commit()
    from app.core.queue import enqueue

    enqueue("app.p4_planning.audio.auto_music.auto_music_job", plan.plan_id, user_id, job_id=job_id,
            job_timeout=cfg()["timeouts"]["job_sec"])
    db.refresh(plan)
    return state(plan)


def spent_ledger(db: Session, plan: Plan) -> float:
    """What this plan has paid for music: the sum of its ``music_generated`` change-log entries (one per paid
    track). The cap is checked against this, never against ``auto_music.spent_usd``, which is a display copy
    (a state write with spent_usd 0 would otherwise disable the cap). An entry from before the cost was logged
    counts at the model's price for this plan."""
    total = 0.0
    for e in (plan.plan_meta or {}).get("change_log", []):
        if e.get("action") != "music_generated":
            continue
        cost = e.get("cost_usd")
        if cost is None:
            cost = estimate_ai_cost(db, plan, e.get("model")) or 0.0
        total += float(cost)
    return round(total, 4)


def _commit_state(db: Session, plan: Plan, user_id: int | None, **kv) -> dict:
    prev = state(plan)
    st = _set_state(plan, **kv)
    if (prev.get("status"), prev.get("reason")) != (st.get("status"), st.get("reason")):
        _svc()._log(plan, user_id, "auto_music", status=st["status"], choice=st.get("choice"), reason=st.get("reason"))
    db.commit()
    return st


def _music_items(db: Session, plan: Plan):
    svc = _svc()
    return [(it, af) for it, af in svc.items_of(db, svc._audio_plan(db, plan)) if af.type == "music"]


def _auto_item_present(db: Session, plan: Plan, st: dict) -> bool:
    return any(af.audio_file_id == st.get("audio_file_id") for _, af in _music_items(db, plan))


# ----------------------------------------------------------------------------- cross-plan reuse
def reuse_paid_track(db: Session, plan: Plan, af: AudioFile, from_plan_id: int, reason: str) -> dict:
    """Place a generated track another plan of the same project already paid for on this draft plan, at no new
    spend (e.g. when a set of plans is rebuilt). R8: recorded as a system reuse, never as a user
    choice: no user on the log entries, ``music_reused`` with the source plan and the reason, and the auto-music
    state done with route ``ai``, spend 0 and the timing fingerprint, so ``after_approval`` starts no job while the
    timing and the choice stay the same. The plan's own music choice is set to ``ai`` (logged without a user), so
    the approval keeps the track; a later timing change re-fits it (``run``), still without spend.
    ``music_generation`` of this plan is not touched; the source plan keeps its own record."""
    svc = _svc()
    if plan.status != "draft":
        raise svc.AudioError("a paid track is reused only on a draft plan")
    if af.type != "music" or af.license != "generated":
        raise svc.AudioError(f"audio file {af.audio_file_id} is not a generated music track")
    src = db.get(Plan, from_plan_id)
    if src is None or src.plan_id == plan.plan_id:
        raise svc.AudioError(f"plan {from_plan_id} is not another plan")
    if db.get(Brief, src.brief_id).project_id != db.get(Brief, plan.brief_id).project_id:
        raise svc.AudioError("a paid track is reused only inside the same project")
    smeta = svc._meta(src)
    sg, sst = smeta.get("music_generation") or {}, smeta.get("auto_music") or {}
    if af.audio_file_id not in (sg.get("audio_file_id"), sst.get("audio_file_id")):
        raise svc.AudioError(f"audio file {af.audio_file_id} was not generated for plan {from_plan_id}")
    reason = (reason or "").strip()
    if not reason:
        raise svc.AudioError("a reuse needs a reason (R8)")
    res = svc.use_track(db, plan, af, None, align=False)
    svc._set_meta(plan, music_choice="ai", music_removed_by_user=False)
    svc._log(plan, None, "music_choice", choice="ai", scope="plan", reason=reason)
    source = {"plan_id": from_plan_id, "audio_file_id": af.audio_file_id, "model": sg.get("model"),
              "request_id": (sg.get("fal") or {}).get("request_id"),
              "paid_usd": ((sg.get("fal") or {}).get("usage") or {}).get("est_cost_usd")}
    svc._log(plan, None, "music_reused", audio_file_id=af.audio_file_id, from_plan=from_plan_id, reason=reason)
    return _commit_state(db, plan, None, choice="ai", choice_source="reuse", status="done", route="ai",
                         audio_file_id=af.audio_file_id, model=sg.get("model"), spent_usd=spent_ledger(db, plan),
                         estimate_usd=0.0,
                         reason=reason, reused_from=source, beat_align=res["beat_align"], job_id=None, error=None,
                         fingerprint=fingerprint(svc._timeline(db, plan)))


# ----------------------------------------------------------------------------- job
def auto_music_job(plan_id: int, user_id: int | None = None) -> None:
    db = SessionLocal()
    try:
        plan = db.get(Plan, plan_id)
        if plan is None:
            return
        _set_state(plan, status="running")
        db.commit()
        run(db, plan, user_id)
    except Exception as e:  # noqa: BLE001  (RQ's JobTimeoutException included)
        db.rollback()
        log.error("auto music %s failed: %s", plan_id, traceback.format_exc())
        db.close()
        db = SessionLocal()  # a timed-out phase thread may still hold the old session
        plan = db.get(Plan, plan_id)
        if plan is not None:
            _commit_state(db, plan, user_id, status="failed", reason=None, error=f"{type(e).__name__}: {str(e)[:500]}")
    finally:
        db.close()


def run(db: Session, plan: Plan, user_id: int | None) -> dict:
    """The decision itself (synchronous; the job wraps it), then the tempo rule on the track it leaves placed. The
    session writes the plan by merge-on-write, so a write made during the job survives."""
    from app.p4_planning.audio.meta_merge import guard

    guard(db)
    return enforce_tempo(db, plan, user_id, _run(db, plan, user_id))


def tempo_check(db: Session, plan: Plan, audio_file_id: int) -> dict:
    """Hard rule: with a cut grid a track is used only when its measured tempo, or its half or double time, is
    within ``cut_grid.max_stretch`` of the grid (``grid.tempo_ratio``; the edit then stretches it onto the grid).
    Off the grid (e.g. a 109 BPM track on an 81.8 BPM grid) no downbeat can meet the plan's bar cuts and PQ-7
    payoff_on_accent fails. A track whose tempo cannot be measured is not on the grid. Without a grid there is
    no rule. Returns {"on_grid", "track_bpm", "grid_bpm", "why"}."""
    from app.p4_planning.audio import grid as gridmod

    grid = gridmod.grid_of(plan)
    if not grid:
        return {"on_grid": True, "track_bpm": None, "grid_bpm": None, "why": "no cut grid"}
    cg = load_settings("audio").get("cut_grid")
    af = db.get(AudioFile, audio_file_id)
    an = music_analysis.load_analysis(af.file_path) if af else None
    beats = ((an or {}).get("measurements") or {}).get("beats") or []
    bpm = gridmod.track_bpm(beats, cg["tempo_run_tol"]) if beats else None
    _, why = gridmod.tempo_ratio(bpm, grid["bpm"], cg["max_stretch"])
    return {"on_grid": bool(bpm) and why.startswith("stretched"), "track_bpm": bpm, "grid_bpm": grid["bpm"],
            "why": why}


def enforce_tempo(db: Session, plan: Plan, user_id: int | None, st: dict) -> dict:
    """The track this job left in the plan must be on the plan's tempo (``tempo_check``). One that is not is taken
    out of the plan and the job fails with the reason, so the plan is not rendered with it; a track the user placed
    is never touched."""
    af_id = st.get("audio_file_id")
    if st.get("status") not in ("done", "skipped") or not af_id or not _auto_item_present(db, plan, st):
        return st
    tc = tempo_check(db, plan, af_id)
    if tc["on_grid"]:
        return st
    for it, af in _music_items(db, plan):
        if af.audio_file_id == af_id:
            db.delete(it)
    _svc()._log(plan, user_id, "music_off_tempo_removed", audio_file_id=af_id, **tc)
    before = f"{st.get('reason')}; " if st.get("reason") else ""
    return _commit_state(db, plan, user_id, status="failed", tempo=tc, error=None,
                         reason=f"{before}{tc['why']} (cut_grid.max_stretch, half or double time allowed): the track "
                                f"is taken out and the plan has no music until a track on its tempo is placed")


def _run(db: Session, plan: Plan, user_id: int | None) -> dict:
    svc = _svc()
    choice, src = resolve(db, plan)
    st = state(plan)
    tl = svc._timeline(db, plan)
    fp = fingerprint(tl)
    base = {"choice": choice, "choice_source": src, "fingerprint": fp}
    if choice == "off":
        return _commit_state(db, plan, user_id, **base, status="off", reason="music off")
    items = _music_items(db, plan)
    mine = st.get("audio_file_id")
    if items and all(af.audio_file_id != mine for _, af in items):
        return _commit_state(db, plan, user_id, **base, status="skipped",
                             reason="a track placed by the user is kept")
    prev = db.get(AudioFile, mine) if mine else None
    n6_prev = None
    if (prev is not None and (st.get("route") == choice or st.get("placed_by"))
            and tempo_check(db, plan, prev.audio_file_id)["on_grid"]):
        n6_prev = _n6_of(db, plan, prev.audio_file_id)
        if not n6_fails(n6_prev):
            # same route as before, or a track placed by place_track: re-fit it (new timing → new edit), no spend
            res = svc.use_track(db, plan, prev, user_id, align=False)
            return _commit_state(db, plan, user_id, **base, status="done", route=st.get("route") or choice,
                                 audio_file_id=prev.audio_file_id, n6=n6_prev,
                                 reason="re-fitted the earlier track to the current timing",
                                 beat_align=res["beat_align"])
        # N-6: a track that is not steady under this plan's voice is not kept
        svc._log(plan, user_id, "music_n6_rejected", audio_file_id=prev.audio_file_id, n6=n6_prev)
    parent = cutdown_parent_track(db, plan)
    if parent is not None:  # a cutdown plays its parent's track, cut to its length (no new spend)
        af, parent_id, note = parent
        res = svc.use_track(db, plan, af, user_id, align=False)
        svc._log(plan, None, "music_reused", audio_file_id=af.audio_file_id, from_plan=parent_id, reason=note)
        return _commit_state(db, plan, user_id, **base, status="done", route=choice, audio_file_id=af.audio_file_id,
                             spent_usd=spent_ledger(db, plan), estimate_usd=0.0,
                             reused_from={"plan_id": parent_id, "audio_file_id": af.audio_file_id},
                             reason=note, beat_align=res.get("beat_align"))
    if choice == "library":
        pick = pick_library_track(db, plan)
        if pick is None:
            return _commit_state(db, plan, user_id, **base, status="skipped", route="library",
                                 reason="no licence-clean library track found")
        af = pick["audio_file"]
        svc.analyze_file(db, af, True, db.get(Brief, plan.brief_id).project_id)
        res = svc.use_track(db, plan, af, user_id, align=False)
        return _commit_state(db, plan, user_id, **base, status="done", route="library",
                             audio_file_id=af.audio_file_id, ranking=pick["ranking"], query=pick["query"],
                             reason=f"best library track (score {pick['score']:.3f})", beat_align=res["beat_align"])
    # ai
    c = cfg()
    shared = variant_parent_track(db, plan)
    if shared is not None:  # a hook variant with its parent's body and grid plays the parent's paid track
        af, parent_id = shared
        res = svc.use_track(db, plan, af, user_id, align=False)
        svc._log(plan, None, "music_reused", audio_file_id=af.audio_file_id, from_plan=parent_id,
                 reason="hook variant: same length and cut grid as its parent")
        return _commit_state(db, plan, user_id, **base, status="done", route="ai", audio_file_id=af.audio_file_id,
                             spent_usd=spent_ledger(db, plan), estimate_usd=0.0,
                             reused_from={"plan_id": parent_id, "audio_file_id": af.audio_file_id},
                             reason=f"reused the track of parent plan {parent_id} (hook variant, same length and "
                                    f"cut grid)", beat_align=res.get("beat_align"))
    model = c.get("ai_model") or None
    spent = spent_ledger(db, plan)
    cap, allowance = cap_of(plan, c)
    # before any new spend, this plan's earlier generations are ranked again on the
    # current timing and measures; one on the grid tempo that is steady under the voice is placed at no cost
    old = [_try(db, plan, af.audio_file_id) for af in earlier_tracks(db, plan)] if c.get("rerank_earlier") else []
    good = [t for t in old if t["on_grid"] and t.get("n6") is not None and not n6_fails(t["n6"])
            and not _beat_miss(t)]
    if good:
        best = max(good, key=pick_key)
        res = svc.use_track(db, plan, db.get(AudioFile, best["audio_file_id"]), user_id, align=False)
        svc._log(plan, user_id, "music_reranked", audio_file_id=best["audio_file_id"],
                 ranked=[{k: t.get(k) for k in ("audio_file_id", "on_grid", "share", "track_bpm", "n6")} for t in old])
        return _commit_state(db, plan, user_id, **base, status="done", route="ai", audio_file_id=best["audio_file_id"],
                             spent_usd=spent, estimate_usd=0.0, tempo_tries=old, cap_allowance=allowance,
                             n6=best["n6"], rejected_n6=n6_prev,
                             reason="an earlier generation of this plan, ranked again on the current timing "
                                    "(on the grid, steady under the voice; no new spend)",
                             beat_align=res.get("beat_align"))
    # a placed track whose route disagrees with the choice never falls through to a
    # new generation; the choice is changed by the user (set_plan_choice) or a track is placed (place_track)
    if st.get("route") and st.get("route") != choice and _auto_item_present(db, plan, st):
        return _commit_state(db, plan, user_id, **base, status="skipped", route=st.get("route"), estimate_usd=0.0,
                             spent_usd=spent, cap_allowance=allowance, n6=n6_prev,
                             reason=f"choice '{choice}' disagrees with the placed track's route '{st.get('route')}' "
                                    f"(audio file {st.get('audio_file_id')}): no generation")
    # a track paid for by a run that did not finish is reused at no new cost (its payment is counted now)
    est = 0.0 if svc.paid_unfinished(db, plan) else estimate_ai_cost(db, plan, model)
    if est is None or spent + est > cap + 1e-9:
        return _commit_state(db, plan, user_id, **base, status="skipped", route="ai", estimate_usd=est,
                             spent_usd=spent, cap_allowance=allowance, n6=n6_prev,
                             reason=f"over the per-plan cap ${cap:.2f} "
                                    f"(spent ${spent:.2f}, next ≈ ${est if est is not None else '?'})")
    res = svc.generate_music(db, plan, model, user_id)
    g = svc._meta(plan).get("music_generation") or {}
    spent = spent_ledger(db, plan)
    why = ("reused the track already paid for by an unfinished run" if res.get("reused")
           else "generated for this plan")
    tries = [*old, _try(db, plan, res["audio_file_id"])]
    # F3x-4 PQ-7: a generated track whose beats miss the plan's cuts (a tempo far from the request, or its own
    # tempo drift) or whose tempo is off the grid is generated again, within the cap; of the tracks on the grid
    # tempo the one with more cuts on its beats stays.
    # N-6: a track that is not steady under the voice is generated again too.
    # With a landed voiceover the cuts follow the voice, off the grid, so no track can meet the beat share; the
    # payoff cut on a downbeat or accent stands in for it.
    while ((not tries[-1]["on_grid"] or _beat_miss(tries[-1]) or n6_fails(tries[-1]["n6"]))
           and len(tries) - len(old) <= c["tempo_retries"]):
        est2 = estimate_ai_cost(db, plan, model)
        if est2 is None or spent + est2 > cap + 1e-9:
            break
        svc._log(plan, user_id, "music_tempo_retry", audio_file_id=tries[-1]["audio_file_id"],
                 share=tries[-1]["share"], track_bpm=tries[-1]["track_bpm"], on_grid=tries[-1]["on_grid"],
                 n6=tries[-1]["n6"])
        res = svc.generate_music(db, plan, model, user_id, attempt=len(tries) - len(old))
        g = svc._meta(plan).get("music_generation") or {}
        spent = spent_ledger(db, plan)
        tries.append(_try(db, plan, res["audio_file_id"]))
    if len(tries) > 1:
        best = max([t for t in tries if t["on_grid"]] or tries, key=pick_key)
        if best["audio_file_id"] != res["audio_file_id"]:
            res = {**res, **svc.use_track(db, plan, db.get(AudioFile, best["audio_file_id"]), user_id),
                   "audio_file_id": best["audio_file_id"]}
        why += (f"; tempo retries: {len(tries) - len(old) - 1}, earlier tracks ranked: {len(old)} (cuts on the beat "
                f"{[t['share'] for t in tries]})")
        if voice_led(plan):
            why += f" (voice-led, payoff off by {[t.get('payoff_off_sec') for t in tries]} s)"
    chosen = next(t for t in tries if t["audio_file_id"] == res["audio_file_id"])
    if n6_fails(chosen["n6"]):
        why += (f"; N-6: no track steady under the voice within the cap (best {chosen['n6']['spread_db']} dB > "
                f"{chosen['n6']['max_db']} dB)")
    return _commit_state(db, plan, user_id, **base, status="done", route="ai", audio_file_id=res["audio_file_id"],
                         model=g.get("model"), spent_usd=spent, estimate_usd=est, tempo_tries=tries,
                         cap_allowance=allowance, n6=chosen["n6"], rejected_n6=n6_prev,
                         reason=why, beat_align=res.get("beat_align"))


def cutdown_parent_track(db: Session, plan: Plan) -> tuple[AudioFile, int, str] | None:
    """A cutdown (PLAN.parent_plan_id with variation_axis "duration", PLAN.total_sec
    its length) is derived from an approved parent and plays the parent's music track, whatever its route (AI,
    library or the user's own choice): the music edit cuts and loops it to the cutdown's length and lands its
    peak on the cutdown's climax, so no new track is generated or searched. The parent's track is the music item
    of its audio plan (licence-checked again where it is placed, use_track). Planning builds the cutdown's grid
    at the parent's tempo; a different grid only changes the stretch, noted in the reason. (track, parent plan id,
    reason) or None."""
    if not plan.parent_plan_id or plan.variation_axis != "duration":
        return None
    parent = db.get(Plan, plan.parent_plan_id)
    if parent is None:
        return None
    tracks = [af for _, af in _music_items(db, parent) if storage.abspath(af.file_path).is_file()]
    if not tracks:
        return None
    from app.p4_planning.audio import grid as gridmod

    g, pg = gridmod.grid_of(plan), gridmod.grid_of(parent)
    same = bool(g and pg and abs(float(g["bpm"]) - float(pg["bpm"])) < 1e-6)
    note = (f"cutdown of plan {parent.plan_id}: its music track, cut to this length"
            + ("" if same else f" (grid {(g or {}).get('bpm')} BPM vs the parent's {(pg or {}).get('bpm')} BPM:"
                               f" stretched again)"))
    return tracks[0], parent.plan_id, note


def variant_parent_track(db: Session, plan: Plan, wait: bool = True) -> tuple[AudioFile, int] | None:
    """(track, parent plan id) when the plan is a hook variant (``plan_meta.variant.of``, axis hook) whose parent
    has an AI track placed by auto-music, with the same total length (within one frame) and the same cut grid
    tempo: the bodies are the same, so the parent's paid track fits and is not paid for twice.
    A parent job that is running is waited for up to ``variant_wait_sec`` (never marked failed here); a parent job
    that is only queued is not: with two workers, the waiting job would hold the worker the parent may need, so
    the variant goes on and makes its own track."""
    from app.p4_planning.audio import grid as gridmod

    var = (plan.plan_meta or {}).get("variant") or {}
    pid = var.get("of")
    if not pid or var.get("axis") != "hook":
        return None
    svc, c = _svc(), cfg()
    t0 = time.time()
    while True:
        parent = db.get(Plan, pid)
        if parent is None:
            return None
        db.refresh(parent)
        pst = state(parent)
        if pst.get("status") != "running" or not wait or time.time() - t0 > c["variant_wait_sec"]:
            break
        time.sleep(c["render_poll_sec"])
    if pst.get("status") != "done" or pst.get("route") != "ai" or not pst.get("audio_file_id"):
        return None
    af = db.get(AudioFile, pst["audio_file_id"])
    if af is None or af.license != "generated" or not storage.abspath(af.file_path).is_file():
        return None
    tol = gridmod.tolerance_sec()
    total = sum(r["length"] for r in svc._timeline(db, plan))
    ptotal = sum(r["length"] for r in svc._timeline(db, parent))
    g, pg = gridmod.grid_of(plan), gridmod.grid_of(parent)
    if abs(total - ptotal) > tol or (g or {}).get("bpm") != (pg or {}).get("bpm"):
        return None
    return af, pid


def earlier_tracks(db: Session, plan: Plan) -> list[AudioFile]:
    """This plan's own earlier AI generations (``audio_library/generated/plan_<id>/``), oldest first."""
    pre = f"audio_library/generated/plan_{plan.plan_id}/"
    return list(db.scalars(select(AudioFile).where(AudioFile.type == "music", AudioFile.license == "generated",
                                                   AudioFile.file_path.startswith(pre))
                           .order_by(AudioFile.audio_file_id)))


def _min_beat_share() -> float:
    """The PQ-7 target the render QA checks (qa.json pq7_rhythm.min_beat_share): one number for both."""
    return load_settings("qa").get("pq7_rhythm")["min_beat_share"]


def _try(db: Session, plan: Plan, audio_file_id: int) -> dict:
    tc = tempo_check(db, plan, audio_file_id)
    t = {"audio_file_id": audio_file_id, **grid_fit(db, plan, audio_file_id), "on_grid": tc["on_grid"],
         "track_bpm": tc["track_bpm"], "n6": _n6_of(db, plan, audio_file_id)}
    if voice_led(plan):
        t.update(payoff_fit(db, plan, audio_file_id))
    return t


def voice_led(plan: Plan) -> bool:
    """A landed voiceover take leads the cuts (the same test as service.use_track's beat alignment)."""
    return bool((_svc()._meta(plan).get("voiceover") or {}).get("take"))


def payoff_fit(db: Session, plan: Plan, audio_file_id: int) -> dict:
    """{"voice_led": True, "payoff_off_sec", "payoff_hit"}: after the planned edit (stretch, phase lock, payoff
    phase) the distance from the cut into the payoff (service.payoff_slot, the cut QA's payoff_on_accent judges) to
    the nearest downbeat or accent of the bed, and whether it is within one output frame. Both None
    without a payoff cut or a bed grid."""
    svc = _svc()
    out = {"voice_led": True, "payoff_off_sec": None, "payoff_hit": None}
    af = db.get(AudioFile, audio_file_id)
    an = music_analysis.load_analysis(af.file_path) if af else None
    tl = svc._timeline(db, plan)
    n = svc.payoff_slot(plan, tl)
    if not an or n is None:
        return out
    g = svc.edit_grid(svc.plan_music_edit(db, plan, af, an), an)
    strong = [float(t) for t in g["downbeats"]] + [float(a["t"]) for a in g["accents"]]
    if not strong:
        return out
    cut = next(r["start"] for r in tl if r["number"] == n)
    off = round(min(abs(t - cut) for t in strong), 3)
    tol = 1.0 / load_settings("render").get("output")["fps"]
    return {**out, "payoff_off_sec": off, "payoff_hit": off <= tol + 1e-6}


def _beat_miss(t: dict) -> bool:
    """The track misses the cuts (pure): without a voiceover fewer than PQ-7's share of the cuts on its beats; with a
    landed voiceover (``voice_led``) its downbeats and accents miss the payoff cut."""
    if t.get("voice_led"):
        return t.get("payoff_hit") is False
    return t["share"] is not None and t["share"] < _min_beat_share()


def _n6_of(db: Session, plan: Plan, audio_file_id: int) -> dict | None:
    try:
        return _svc().bed_n6(db, plan, db.get(AudioFile, audio_file_id))
    except Exception as e:  # a failed measurement never blocks the music; it is logged and the track is unranked
        log.warning("N-6 of track %s for plan %s not measured: %s", audio_file_id, plan.plan_id, e)
        _svc()._log(plan, None, "music_n6_unmeasured", audio_file_id=audio_file_id, error=str(e)[:300])
        return None


def n6_fails(n6: dict | None) -> bool:
    """A measured N-6 over the limit (pure); not measured (no speech, pick off) never fails."""
    return bool(n6) and not n6["pass"]


def pick_key(t: dict) -> tuple:
    """Rank of a generated track among those on the grid tempo (pure).

    After tempo and grid the measured N-6 decides, so a stop-time groove never wins: a track steady under the voice
    (or not measured) ranks above one that is not. Among those, more cuts on the beat win, then the steadier bed;
    among the unsteady ones the steadier bed wins, then the cuts."""
    share = t["share"] if t["share"] is not None else -1.0
    spread = (t.get("n6") or {}).get("spread_db") or 0.0
    if t.get("voice_led"):   # voice-led: N-6 passed first, then the payoff hit, the steadier bed, the cuts
        return (int(not n6_fails(t.get("n6"))), int(bool(t.get("payoff_hit"))), -spread, share)
    return (1, share, -spread) if not n6_fails(t.get("n6")) else (0, -spread, share)


def cap_of(plan: Plan, c: dict) -> tuple[float, dict | None]:
    """The per-plan music cap: ``max_usd_per_plan`` plus the plan's logged allowances.

    The allowances are the sum of the ledger plan_meta.audio.music_allowances (an older single music_cap_allowance
    is read as entries). Returns the cap and {usd, entries} (None without an allowance). The global cap is
    unchanged."""
    from app.p4_planning.audio import allowance as alw

    al = alw.summary(_svc()._meta(plan), "music")
    return round(c["max_usd_per_plan"] + (al["usd"] if al else 0.0), 4), al


def grid_fit(db: Session, plan: Plan, audio_file_id: int) -> dict:
    """{"share", "cuts"}: the share of the plan's cuts that land within one frame of this track's beats after the
    planned edit (stretch + phase lock), the number QA's PQ-7 reads from the edit report; share None without a
    cut grid or beats."""
    from app.p4_planning.audio import grid as gridmod

    svc = _svc()
    grid = gridmod.grid_of(plan)
    af = db.get(AudioFile, audio_file_id)
    an = music_analysis.load_analysis(af.file_path) if grid and af else None
    if not an or not an["measurements"].get("beats"):
        return {"share": None, "cuts": 0}
    beats, _ = svc.edit_beats(svc.plan_music_edit(db, plan, af, an), an)
    t, cuts = 0.0, []
    for r in svc._timeline(db, plan)[:-1]:
        t += r["length"]
        cuts.append(t)
    tol = gridmod.tolerance_sec()
    hit = [c for c in cuts if beats and min(abs(c - b) for b in beats) <= tol + 1e-6]
    return {"share": round(len(hit) / len(cuts), 3) if cuts else None, "cuts": len(cuts)}


def estimate_ai_cost(db: Session, plan: Plan, model: str | None) -> float | None:
    """Price of one generated track for this plan before any call (length from the code targets)."""
    from app.p4_planning.audio import fal_adapter, music_prompt

    svc = _svc()
    model = model or fal_adapter.model_for("music_generation", db.get(Brief, plan.brief_id).project_id)
    spec = load_settings("audio").get("fal_music")["models"].get(model)
    if spec is None:
        return None
    dur = svc.music_targets(db, plan)["duration"]
    dur = max(spec.get("min_sec", 0), min(spec.get("max_sec", dur), dur))
    args = {spec["duration_arg"]: dur * spec.get("duration_scale", 1)} if spec.get("duration_arg") else {}
    return music_prompt.estimate_cost(model, args)


# ----------------------------------------------------------------------------- library pick (code only)
def tempo_fit(bpm: float | None, target: float, tolerance: float) -> float:
    """1 at the target, 0 at ``tolerance`` BPM away; half and double time count as the same pulse."""
    if not bpm or not target:
        return 0.5
    d = min(abs(bpm - target), abs(bpm * 2 - target), abs(bpm / 2 - target))
    return round(max(0.0, 1.0 - d / tolerance), 4)


def length_fit(duration: float | None, total: float, short_factor: float) -> float:
    """1 when the track covers the video; a shorter track loops, scaled down by ``short_factor``."""
    if not duration:
        return 0.5
    return 1.0 if duration >= total else round(short_factor * duration / total, 4)


def score_track(m: dict, target_bpm: float, total: float, moods: list[str], lc: dict) -> tuple[float, dict]:
    """m: {bpm, duration, shape, mood, origin}. Weighted sum of the fits (weights in settings)."""
    parts = {
        "tempo": tempo_fit(m.get("bpm"), target_bpm, lc["tempo_tolerance_bpm"]),
        "length": length_fit(m.get("duration"), total, lc["short_track_factor"]),
        "shape": 1.0 if m.get("shape") in lc["preferred_shapes"] else 0.5 if m.get("shape") is None else 0.0,
        "mood": 0.5 if not m.get("mood") or m.get("mood") == "mixed" else 1.0 if m["mood"] in moods else 0.0,
        "source": lc["source_score"].get(m.get("origin"), 0.0),
    }
    w = lc["weights"]
    return round(sum(w[k] * v for k, v in parts.items()), 4), parts


def _measured(af: AudioFile) -> dict:
    an = music_analysis.load_analysis(af.file_path) or music_analysis.analyze(af.file_path, use_models=False)
    m = an["measurements"]
    dec = an.get("decision") or {}
    origin = "owned" if af.license == "owned" or (af.source or "").startswith("user") else \
        "generated" if af.license == "generated" else "library"
    return {"bpm": m.get("tempo"), "duration": m.get("duration"), "shape": dec.get("energy_shape"),
            "mood": dec.get("mood"), "origin": origin}


def library_query(db: Session, plan: Plan) -> tuple[str, list[str]]:
    lc = cfg()["library"]
    brief = db.get(Brief, plan.brief_id)
    profile = db.get(Profile, brief.profile_id) if brief.profile_id else None
    emo = profile.dominant_emotion if profile is not None and profile.approval_status == "approved" else None
    return (lc["query_by_emotion"].get(emo or "", lc["query_default"]),
            lc["moods_by_emotion"].get(emo or "", lc["moods_default"]))


def pick_library_track(db: Session, plan: Plan) -> dict | None:
    """Best licence-clean track for this plan: uploaded/owned and earlier imported tracks plus the top library
    search results (imported and measured by code). No model judges the fit; the score is code (weights in settings)."""
    svc = _svc()
    lc = cfg()["library"]
    tg = svc.music_targets(db, plan)
    query, moods = library_query(db, plan)
    pool: list[AudioFile] = []
    for af in db.scalars(select(AudioFile).where(AudioFile.type == "music").order_by(AudioFile.audio_file_id)):
        if af.license == "generated" and not lc["include_generated"]:
            continue
        try:
            svc.require_license(af)
        except svc.AudioError:
            continue
        if storage.abspath(af.file_path).is_file():
            pool.append(af)
    found = libraries.search_all(query, "music")
    cands = sorted(found["candidates"], key=lambda c: (-length_fit(c.get("duration_sec"), tg["total"],
                                                                  lc["short_track_factor"]),
                                                      c["provider"], c["external_id"]))
    for c in cands[: lc["import_top_n"]]:
        try:
            af = svc.import_candidate(db, c, "music")
        except Exception as e:  # noqa: BLE001  (network, licence)
            log.info("library candidate %s:%s skipped: %s", c["provider"], c["external_id"], e)
            continue
        if af not in pool:
            pool.append(af)
    ranking = []
    for af in pool:
        try:
            m = _measured(af)
        except Exception as e:  # noqa: BLE001  (unreadable file)
            log.info("track %s not measurable: %s", af.audio_file_id, e)
            continue
        s, parts = score_track(m, tg["bpm"], tg["total"], moods, lc)
        ranking.append({"audio_file_id": af.audio_file_id, "score": s, "parts": parts, **m})
    if not ranking:
        return None
    ranking.sort(key=lambda r: (-r["score"], r["audio_file_id"]))
    best = db.get(AudioFile, ranking[0]["audio_file_id"])
    return {"audio_file": best, "score": ranking[0]["score"], "ranking": ranking[:5],
            "query": {"text": query, "moods": moods, "status": found["status"], "target_bpm": tg["bpm"],
                      "total": tg["total"]}}


# ----------------------------------------------------------------------------- render hook
def wait_for_music(plan_id: int) -> dict:
    """Render waits while the plan's music job is queued or running (up to ``render_wait_sec``). A lost job is
    marked failed at once; when the wait runs out the state is set to failed too, and the render goes ahead without
    music (``report_warnings`` puts the reason into the edit report)."""
    c = cfg()
    t0 = time.time()
    while True:
        db = SessionLocal()
        try:
            plan = db.get(Plan, plan_id)
            st = live_state(db, plan) if plan is not None else {}
            if st.get("status") in ACTIVE and time.time() - t0 > c["render_wait_sec"]:
                st = _commit_state(db, plan, None, status="failed", error=None,
                                   reason=f"the render stopped waiting after {c['render_wait_sec']} s")
                return {"waited_sec": round(time.time() - t0, 1), "status": "failed", "timed_out": True}
        finally:
            db.close()
        if st.get("status") not in ACTIVE:
            out = {"waited_sec": round(time.time() - t0, 1), "status": st.get("status")}
            return {**out, "reason": st.get("reason")} if st.get("status") == "failed" else out
        time.sleep(c["render_poll_sec"])
