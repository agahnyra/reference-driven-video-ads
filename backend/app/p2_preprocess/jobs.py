"""DFD 2.0 Preprocess Media job (UC02 -> UC04), run by the RQ worker.

A media is processed as a chain of short jobs instead of one long job: ``process_media`` (proxy,
shots, measurements, rejection, windows, keyframes, transcript, beats) enqueues one ``analyze_segment_job`` per
analysis request and then ``finish_media_job`` (clip measurements, overlay observation, near-duplicate hashes,
long-shot ranking). Progress, per-request status and the LLM cost of the run are kept in
MEDIA.processing_progress; a run that stops (error, timeout, cost cap) is resumed from its first unfinished request
(``resume_media``). Called without ``chain`` (tests, scripts), ``process_media`` runs every stage inline with the
same resumable steps.
"""
from __future__ import annotations

import json
import logging
import traceback

from sqlalchemy import delete, select

from app.core import storage
from app.core.db import SessionLocal
from app.core.llm import budget
from app.core.rules import load_settings
from app.models import Media, Shot
from app.p2_preprocess import analyzers, media_io, progress, quality

log = logging.getLogger(__name__)


def excluded_as_rejects(media: Media) -> list[dict]:
    """Spans of MEDIA.exclusions set before processing (e.g. by a user) are never sent to the model: they join
    the reject report like a measured rejection (R8)."""
    return [{"start": sp["start"], "end": sp["end"], "reason": sp["reason"], "measure": "excluded span",
             "value": None, "threshold": None, "rule": f"span excluded by {sp.get('source', 'user')}"
             + (f": {sp['note']}" if sp.get("note") else ""),
             "source": "design decision (report §3.4, CLAUDE.md §6)", "settings": "screen_content"}
            for sp in (media.exclusions or [])]


def media_dir(media: Media) -> str:
    return f"media/{media.project_id}/{media.media_id}"


def replace_shots(db, media: Media, shots: list[tuple[float, float]]) -> dict:
    """Swap the media's shots for a new detection. Earlier clips go as in a re-analysis (supersede_clips): a clip
    that a plan slot, storyboard feedback, the brand kit or an RQ1 sample item refers to is kept as superseded and
    moved to the new shot it overlaps most (its own in/out times are media seconds and stay; the earlier shot's
    bounds are kept in analysis_meta.superseded.shot_before); every other earlier clip is deleted with its shot."""
    from app.core.rules import load_instruction
    from app.models import Clip
    from app.p3_analysis.gates import overlap
    from app.p3_analysis.pipeline import supersede_clips

    old = list(db.scalars(select(Shot).where(Shot.media_id == media.media_id)))
    out = supersede_clips(db, [s.shot_id for s in old], load_instruction("clip_analysis").tag) if old else {}
    new = [Shot(media_id=media.media_id, order_index=i, start_time=s, end_time=e) for i, (s, e) in enumerate(shots)]
    db.add_all(new)
    db.flush()
    by_id = {s.shot_id: s for s in old}
    kept = list(db.scalars(select(Clip).where(Clip.shot_id.in_(list(by_id))))) if old else []
    for c in kept:
        was = by_id[c.shot_id]
        to = max(new, key=lambda s: (overlap(c.start_time, c.end_time, s.start_time, s.end_time),
                                     -abs((s.start_time + s.end_time) / 2 - (c.start_time + c.end_time) / 2)))
        meta = dict(c.analysis_meta or {})
        meta["superseded"] = {**meta.get("superseded", {}), "shot_before": {
            "shot_id": was.shot_id, "order_index": was.order_index, "start": was.start_time, "end": was.end_time}}
        c.analysis_meta, c.shot_id = meta, to.shot_id
    db.flush()
    if old:
        db.execute(delete(Shot).where(Shot.shot_id.in_(list(by_id))))
    return {**out, "moved": len(kept)}


def preprocess(db, media: Media) -> dict:
    from app.p3_analysis import segments as segplan

    cfg = load_settings("preprocess")
    base = media_dir(media)
    src = storage.abspath(media.file_path)
    info = media_io.probe(src)
    media.duration_sec, media.frame_rate = info["duration_sec"], info["frame_rate"]
    media.resolution = info["resolution"]

    proxy_rel = f"{base}/proxy.mp4"
    media_io.make_proxy(src, storage.abspath(proxy_rel), cfg.get("proxy"), info["has_audio"])
    media.proxy_path = proxy_rel
    proxy = storage.abspath(proxy_rel)

    shots = analyzers.detect_shots(proxy, cfg.get("shot_detection_footage"), info["duration_sec"])
    replace_shots(db, media, shots)  # earlier clips: deleted, or kept as superseded when something refers to them

    # code measurements; clearly unusable stretches are never sent to the model (quality.json report)
    pinfo = media_io.probe(proxy)
    meas = quality.measure_media(proxy, info["duration_sec"], pinfo["width"], pinfo["height"], info["has_audio"],
                                 [s for s, _ in shots])
    rejects = quality.inherit_short_tails(shots, quality.reject_intervals(meas)) + excluded_as_rejects(media)
    min_len = load_settings("clip_rules").get("duration")["min_sec"]
    spans, leftovers = quality.usable_spans(shots, rejects, min_len)
    report = quality.write_report(storage.abspath(f"{base}/quality.json"), meas, rejects, spans, leftovers)
    # long usable spans become windows; keyframes are taken per window
    windows = segplan.windows_of(spans, cfg.get("long_shot")["window_sec"])

    kcfg = cfg.get("keyframes")
    keyframes: dict[str, list] = {str(i): [] for i in range(len(shots))}
    for i, wins in segplan.keyframe_windows(windows).items():
        for wk, (s, e) in enumerate(wins):
            for k, t in enumerate(analyzers.keyframe_times(s, e, kcfg)):
                rel = f"{base}/keyframes/shot_{i:03d}_w{wk}_{k}.jpg"
                media_io.extract_frame(proxy, t, storage.abspath(rel), kcfg["width"], kcfg["jpeg_quality"])
                keyframes[str(i)].append({"t": t, "path": rel})

    transcript: dict = {"segments": []}
    beats: list[float] = []
    if info["has_audio"]:
        wav = storage.abspath(f"{base}/audio.wav")
        media_io.extract_audio_wav(src, wav, cfg.get("beats")["sample_rate"])
        try:  # word timestamps for the whole media, filtered like the subtitles
            transcript = analyzers.transcribe_footage(wav, cfg.get("transcript_footage"),
                                                      load_settings("audio").get("transcript_filter"))
        except Exception as e:  # transcript is context only; analysis continues without it
            log.warning("transcription failed: %s", e)
            transcript = {"segments": [], "error": str(e)[:300]}
        beats = analyzers.detect_beats(wav, cfg.get("beats"))
    media.beats = beats
    manifest = {"probe": info, "shots": shots, "keyframes": keyframes, "transcript": transcript, "segments": {},
                "windows": windows, "quality": {"report": f"{base}/quality.json", **report["summary"],
                                                "settings": meas["settings"]},
                "settings": f"preprocess@{cfg.version}"}
    storage.abspath(f"{base}/preprocess.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False),
                                                          encoding="utf-8")
    db.commit()
    return manifest


def measure_clips_safely(db, media_id: int) -> None:
    """Per-clip motion and brightness measurements, as a secondary signal.

    A failure is logged and the media stays ready; consumers treat a missing CLIP.analysis_meta["measures"] as
    unknown."""
    from app.p2_preprocess.clip_motion import measure_media_clips

    try:
        measure_media_clips(db, db.get(Media, media_id))
    except Exception as e:
        db.rollback()
        log.warning("clip measurements of media %s failed: %s", media_id, e)


def observe_overlays_safely(db, media_id: int) -> None:
    """Supplementary observation of interface overlays and empty frame areas (p3_analysis.overlay). A secondary
    signal like the measurements: a failure is logged, the media stays ready, and consumers treat a missing
    CLIP.analysis_meta["overlay"] as unknown."""
    from app.p3_analysis.overlay import observe_media_overlays

    try:
        observe_media_overlays(db, media_id, only_missing=True)  # a resumed finish does not ask again
    except Exception as e:
        db.rollback()
        log.warning("overlay observation of media %s failed: %s", media_id, e)


def dedup_safely(db, media_id: int) -> None:
    """Near-duplicate hashes and project groups (secondary signal, like the measurements)."""
    from app.p3_analysis import dedup

    try:
        dedup.hash_media_clips(db, media_id)
        dedup.update_project_groups(db, db.get(Media, media_id).project_id)
    except Exception as e:
        db.rollback()
        log.warning("near-duplicate hashing of media %s failed: %s", media_id, e)


def rank_long_shots_safely(db, media_id: int) -> None:
    """Code ranking of the clips of each long shot (needs the clip measurements)."""
    from app.p3_analysis.pipeline import rank_long_shot_clips

    try:
        rank_long_shot_clips(db, media_id)
    except Exception as e:
        db.rollback()
        log.warning("long-shot ranking of media %s failed: %s", media_id, e)


def _fail(db, media_id: int, e: BaseException, stage: str) -> None:
    db.rollback()
    log.error("processing media %s failed at %s: %s", media_id, stage, traceback.format_exc())
    media = db.get(Media, media_id)
    if media is not None:
        media.processing_status, media.processing_error = "failed", f"{type(e).__name__}: {e}"[:1000]
        progress.save(db, media, media.processing_progress or {}, stage="failed", failed_stage=stage,
                      message=media.processing_error)


def _enqueue(func: str, *args, timeout_key: str, enqueue_fn=None) -> None:
    from rq import Retry

    if enqueue_fn is None:
        from app.core.queue import enqueue as enqueue_fn

    jobs = load_settings("preprocess").get("jobs")
    kw = {"job_timeout": jobs[timeout_key]}
    if func == "analyze_segment_job":
        kw["retry"] = Retry(max=jobs["retries"])
    enqueue_fn(f"app.p2_preprocess.jobs.{func}", *args, **kw)


def process_media(media_id: int, chain: bool = False) -> None:
    """Preprocess (2.0) then analyze and score (3.0). ``chain``: one job per analysis request; without it
    every stage runs inline (tests, scripts)."""
    from app.p3_analysis.pipeline import analyze_media, start_analysis

    db = SessionLocal()
    try:
        media = db.get(Media, media_id)
        if media is None:
            return
        if not media.rights_cleared:
            media.processing_status, media.processing_error = "failed", "usage rights not approved (UC03)"
            db.commit()
            return
        if progress.is_held(media):  # an operator hold: nothing starts until it is released
            log.warning("media %s is held (%s); not processed", media_id, media.processing_error)
            return
        media.processing_status, media.processing_error = "processing", None
        prog = progress.save(db, media, progress.new_run())
        if media.type in ("photo", "logo"):
            media.resolution = media_io.probe_image(storage.abspath(media.file_path))["resolution"]
        elif media.type == "video":
            preprocess(db, media)
            if chain:
                start_analysis(db, media_id, prog["run_id"])
                _enqueue("analyze_segment_job", media_id, prog["run_id"], timeout_key="segment_timeout_sec")
                return
            analyze_media(db, media_id, run_id=prog["run_id"])
            finish_media(db, media_id)
            return
        media = db.get(Media, media_id)
        media.processing_status = "ready"
        progress.save(db, media, media.processing_progress or prog, stage="done")
    except Exception as e:
        _fail(db, media_id, e, "preprocess")
        raise
    finally:
        db.close()


def finish_media(db, media_id: int) -> None:
    from app.p3_analysis.pipeline import finish_analysis

    media = db.get(Media, media_id)
    progress.save(db, media, media.processing_progress or {}, stage="finish")
    finish_analysis(db, media_id)
    measure_clips_safely(db, media_id)
    prog = media.processing_progress or {}
    spent = [progress.spent(media_id)]
    with budget.cost_cap(progress.scope(media_id), prog.get("cost_cap_usd") or progress.cap_for(media, prog)):
        observe_overlays_safely(db, media_id)  # the overlay pass counts against the same cap
        spent.append(progress.spent(media_id))
        screen = check_screens_safely(db, media_id)  # third-party content gate (fail closed)
        spent.append(progress.spent(media_id))
    media = db.get(Media, media_id)
    # cost_usd: every model call of the run (the reportable figure); llm_cost stays the ledger snapshot taken after
    # the last analysis request, so it does not include the finish passes
    by_pass = {"analysis": round(spent[0], 4), "overlay": round(spent[1] - spent[0], 4),
               "screen_content": round(spent[2] - spent[1], 4)}
    progress.save(db, media, media.processing_progress or {}, cost_usd=round(spent[2], 4), cost_by_pass=by_pass)
    dedup_safely(db, media_id)
    rank_long_shots_safely(db, media_id)
    states = observe_states_safely(db, media_id)  # after the clip set is final (dedup, ranking)
    spent.append(progress.spent(media_id))
    by_pass["clip_state"] = round(spent[3] - spent[2], 4)
    media = db.get(Media, media_id)
    media.processing_status = "ready"
    open_checks = len(screen.get("skipped", [])) + sum(1 for _ in screen.get("errors", []))
    msgs = [f"screen-content check incomplete ({open_checks} open); those clips stay excluded, resume to retry"
            if open_checks or screen.get("failed") else None, states.get("message")]
    progress.save(db, media, media.processing_progress or {}, stage="done",
                  message="; ".join(m for m in msgs if m) or None, cost_usd=round(spent[3], 4), cost_by_pass=by_pass,
                  screen_check={k: screen.get(k) for k in ("segments", "checked", "yes", "failed")}, clip_state=states)


def observe_states_safely(db, media_id: int) -> dict:
    """Run the product-state observation (p3_analysis.clip_state) of the ingest (preprocess.json clip_state_pass).

    Only rights-cleared media (UC03) and only clips without an answer under the current rules are asked, so a resumed
    or repeated finish does not ask again; the pass runs only when its cost estimate is within its cap. Over the cap,
    failed or incomplete, the media stays ready and the returned status (MEDIA.processing_progress["clip_state"],
    with a message) says why. Clips without tags fail the gates that read them (planning hook/say_show/closing,
    render N-13) until a resume runs the pass again. Returns {status, requests, clips, seconds, estimate_usd,
    cap_usd, ...}."""
    from app.p3_analysis import clip_state

    cfg = load_settings("preprocess").get("clip_state_pass")
    media = db.get(Media, media_id)
    if not cfg["enabled"]:
        return {"status": "disabled"}
    if not media.rights_cleared:
        return {"status": "skipped", "message": "clip-state observation not run: usage rights not approved (UC03)"}
    try:
        todo = clip_state.pending(db, media_id)
    except Exception as e:  # noqa: BLE001 - the media stays ready; the status shows it
        db.rollback()
        log.warning("clip-state planning of media %s failed: %s", media_id, e)
        return {"status": "failed", "error": f"{type(e).__name__}: {str(e)[:300]}",
                "message": "clip-state observation failed; its gates fail until a resume runs it"}
    est = clip_state.estimate_usd(todo["seconds"], cfg["usd_per_source_minute"])
    out = {**todo, "estimate_usd": est, "cap_usd": cfg["max_usd"],
           "rules": f"clip_state@{load_settings('clip_state').version}"}
    if not todo["clips"]:
        return {**out, "status": "current"}
    if est > cfg["max_usd"]:
        return {**out, "status": "over_cap", "message": (
            f"clip-state observation not run: estimate {est:.2f} USD for {todo['clips']} clips is over the cap "
            f"{cfg['max_usd']:.2f} USD (preprocess.json clip_state_pass); its gates fail until it runs")}
    base = progress.spent(media_id)
    try:
        with budget.cost_cap(progress.scope(media_id), base + cfg["max_usd"]):
            res = clip_state.observe_media_states(db, media_id, only_missing=True)
    except budget.LLMBudgetExceeded as e:
        db.rollback()  # the requests already answered are committed (one commit per request)
        return {**out, "status": "cap_reached", "spent_usd": round(progress.spent(media_id) - base, 4),
                "message": f"clip-state observation stopped at its cap ({e}); resume to continue"}
    except Exception as e:  # noqa: BLE001 - includes a provider chain without an answer; the status shows it
        db.rollback()
        log.warning("clip-state observation of media %s failed: %s", media_id, e)
        return {**out, "status": "failed", "error": f"{type(e).__name__}: {str(e)[:300]}",
                "message": "clip-state observation failed; its gates fail until a resume runs it"}
    out.update(spent_usd=round(progress.spent(media_id) - base, 4), observed=res["observed"],
               skipped=len(res["skipped"]), errors=len(res["errors"]))
    if res["skipped"] or res["errors"]:
        return {**out, "status": "incomplete", "message": (
            f"clip-state observation incomplete ({len(res['skipped'])} clips without a valid answer, "
            f"{len(res['errors'])} requests failed); resume to retry")}
    return {**out, "status": "done"}


def check_screens_safely(db, media_id: int) -> dict:
    """The third-party content gate (p3_analysis.screen_content). A failure leaves the media ready; its clips stay
    excluded (fail closed) and a resume runs the check again for the clips without a valid answer."""
    from app.p3_analysis import gates
    from app.p3_analysis.screen_content import check_media_screens

    try:
        return check_media_screens(db, media_id, only_missing=True)
    except Exception as e:  # noqa: BLE001 - includes the cost cap; clips stay excluded
        db.rollback()
        log.warning("screen-content check of media %s failed: %s", media_id, e)
        gates.refresh_media(db, media_id)
        return {"failed": f"{type(e).__name__}: {str(e)[:300]}"}


def analyze_segment_job(media_id: int, run_id: str) -> None:
    """One analysis request of the run, then the next one, then the finish job. Idempotent: a request that
    is already done is skipped; a request that runs again first removes its own earlier clips."""
    from app.p3_analysis.pipeline import CostCapReached, analyze_next_segment

    db = SessionLocal()
    try:
        media = db.get(Media, media_id)
        if media is None or (media.processing_progress or {}).get("run_id") != run_id:
            return  # a newer run replaced this one
        try:
            more = analyze_next_segment(db, media_id)
        except CostCapReached as e:
            media = db.get(Media, media_id)
            media.processing_status, media.processing_error = "failed", str(e)
            progress.save(db, media, media.processing_progress, stage="paused", message=str(e))
            return
        if more:
            _enqueue("analyze_segment_job", media_id, run_id, timeout_key="segment_timeout_sec")
        else:
            _enqueue("finish_media_job", media_id, run_id, timeout_key="finish_timeout_sec")
    except Exception as e:
        _fail(db, media_id, e, "analysis")
        raise
    finally:
        db.close()


def finish_media_job(media_id: int, run_id: str) -> None:
    db = SessionLocal()
    try:
        media = db.get(Media, media_id)
        if media is None or (media.processing_progress or {}).get("run_id") != run_id:
            return
        finish_media(db, media_id)
    except Exception as e:
        _fail(db, media_id, e, "finish")
        raise
    finally:
        db.close()


def resume_media(db, media: Media, enqueue_fn=None) -> str:
    """Continue a stopped run from its first unfinished request (or its finish stage); a run that never got its
    analysis plan starts over. Requests that ended with a model error are tried again. A paused run (cost cap) gets
    a new allowance of the cap from what it has spent so far. Returns the job that was enqueued."""
    prog = dict(media.processing_progress or {})
    media.processing_status, media.processing_error = "processing", None
    if not prog.get("run_id") or not prog.get("segments"):
        db.commit()
        _enqueue("process_media", media.media_id, True, timeout_key="preprocess_timeout_sec", enqueue_fn=enqueue_fn)
        return "process_media"
    for seg in prog["segments"]:
        if seg["status"] == "error":
            seg["status"] = "pending"
    base = round(progress.spent(media.media_id), 4)
    prog = progress.save(db, media, {**prog, "cost_base_usd": base}, stage="analysis", cost_usd=base, message=None)
    prog = progress.save(db, media, prog, cost_cap_usd=progress.cap_for(media, prog))
    if progress.next_pending(prog) is None:
        _enqueue("finish_media_job", media.media_id, prog["run_id"], timeout_key="finish_timeout_sec",
                 enqueue_fn=enqueue_fn)
        return "finish_media_job"
    _enqueue("analyze_segment_job", media.media_id, prog["run_id"], timeout_key="segment_timeout_sec",
             enqueue_fn=enqueue_fn)
    return "analyze_segment_job"
