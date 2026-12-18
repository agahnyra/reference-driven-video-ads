"""The library decision of a clip, in one place (code; report §3.3.2, R9).

A clip is in the library only when every gate passes, checked in this order (the first failing gate is the
exclusion reason shown to the user; every gate's own result stays in analysis_meta["quality_gate"]):

1. ``model``: the T3.3 quality gate on the feature scores from the model's indicator answers (§3.3.2).
2. ``code``: the footage gate: too much of the clip lies in footage rejected by measurement.
3. ``third_party``: the screen-content check (screen_content.md) answered yes for the clip; with
   screen_content.json fail_closed, a clip analysed with the check in its run (``analysis_meta.screen_required``,
   stamped at analysis) whose answer is missing or invalid is excluded until the check succeeds. A clip analysed
   before the check existed (legacy) is never excluded for a missing answer: a gate refresh keeps its status and marks
   it ``quality_gate.third_party_check = "unchecked (legacy)"`` until the check runs on it.
3b. ``recording_artifact``: the same check answered that the picture is a recording artefact (screen-in-screen,
   an editor or debug window, a torn frame, duplicated interface). An answer recorded under older screen_content
   rules has no such field: the clip keeps its status, ``quality_gate.recording_artifact_check = "unchecked"``,
   until the check runs again (a version bump asks every clip again; the existing answer stays valid for gate 3).
4. ``span``: the clip overlaps a span of MEDIA.exclusions (third-party content / personal data set by the check or
   by a user).

Every place that sets CLIP.library_status (analysis, re-scoring, the screen check, a change of the media's
exclusion spans) goes through ``decide``, so no path re-includes an excluded clip.
"""
from __future__ import annotations

from app.core.rules import load_settings

SETTINGS = "screen_content"


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def span_hit(start: float, end: float, spans: list[dict] | None) -> dict | None:
    """First exclusion span the clip overlaps (any overlap: a frame of personal data is enough, R9)."""
    for sp in spans or []:
        if overlap(start, end, sp["start"], sp["end"]) > 0:
            return sp
    return None


def screen_reason(meta: dict) -> str | None:
    cfg = load_settings(SETTINGS)
    sc = meta.get("screen_content")
    if sc and sc.get("value") == "yes":
        return (f"third_party_content: {sc.get('reason', '')} (screen-content check, "
                f"{cfg.source('exclusion_reasons').split(' (')[0]}; report §3.4)")
    if meta.get("screen_required") and cfg.get("fail_closed") and not answered(meta):
        why = (sc or {}).get("error") or "not checked yet"
        return f"third_party_content check missing: {why} (fail closed, {SETTINGS}@{cfg.version}; resume runs it)"
    return None


def artifact_reason(meta: dict) -> str | None:
    cfg = load_settings(SETTINGS)
    sc = meta.get("screen_content") or {}
    ra = sc.get("recording_artifact") or {}
    if ra.get("value") == cfg.get("recording_artifact")["exclude_on"]:  # cites the rules that produced the answer
        return f"recording_artifact: {ra.get('reason', '')} (screen-content check, {sc.get('rules') or SETTINGS})"
    return None


def artifact_check(meta: dict) -> str:
    sc = meta.get("screen_content") or {}
    if (sc.get("recording_artifact") or {}).get("value") in load_settings(SETTINGS).get("options"):
        return "checked"
    return f"unchecked ({sc.get('rules') or 'no answer'}: no recording-artefact answer; the next check asks it)"


def answered(meta: dict) -> bool:
    sc = meta.get("screen_content") or {}
    return sc.get("value") in load_settings(SETTINGS).get("options")


LEGACY = "unchecked (legacy: analysed before the screen-content check; status kept until the check runs)"


def decide(meta: dict, model_reason: str | None, start: float, end: float,
           spans: list[dict] | None) -> tuple[bool, str | None, dict]:
    """(included, exclusion reason, updated meta)."""
    meta = dict(meta)
    gate = dict(meta.get("quality_gate") or {})
    gate["model"] = model_reason
    gate["third_party"] = screen_reason(meta)
    gate["third_party_check"] = ("checked" if answered(meta) else "required" if meta.get("screen_required")
                                 else LEGACY)
    gate["recording_artifact"] = artifact_reason(meta)
    gate["recording_artifact_check"] = artifact_check(meta)
    hit = span_hit(start, end, spans)
    gate["span"] = (f"{hit['reason']}: overlaps the excluded span {hit['start']:.2f}-{hit['end']:.2f} s "
                    f"({hit.get('source', 'user')}{', ' + hit['note'] if hit.get('note') else ''})") if hit else None
    meta["quality_gate"] = gate
    reason = next((gate[k] for k in ("model", "code", "third_party", "recording_artifact", "span") if gate.get(k)),
                  None)
    meta["exclusion_reason"] = reason
    return reason is None, reason, meta


def refresh_media(db, media_id: int) -> dict:
    """Re-apply every gate to the active clips of a media (after the screen check or a change of the spans)."""
    from sqlalchemy import select

    from app.models import Clip, Media, Shot
    from app.p3_analysis.pipeline import is_superseded
    from app.p3_analysis.scoring import quality_gate

    media = db.get(Media, media_id)
    fcfg = load_settings("feature_scoring")
    changed = {"included": 0, "excluded": 0}
    for c in db.scalars(select(Clip).join(Shot).where(Shot.media_id == media_id)):
        if is_superseded(c) or not c.feature_scores:
            continue
        _, model_reason = quality_gate(c.feature_scores, fcfg)
        ok, _, meta = decide(c.analysis_meta or {}, model_reason, c.start_time, c.end_time, media.exclusions)
        status = "included" if ok else "excluded"
        if status != c.library_status:
            changed[status] += 1
        c.library_status, c.analysis_meta = status, meta
    db.commit()
    return changed
