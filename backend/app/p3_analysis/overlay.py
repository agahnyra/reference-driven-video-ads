"""Supplementary clip observation: interface overlays and empty frame areas, with time spans.

The model only observes (config/instructions/clip_overlay.md): per already-marked clip it answers
``ui_overlay`` (no / brief / most + the spans where a tooltip, popup, dialog or text panel covers the scene) and
``empty_area`` (yes / no + moments where a third of the frame or more has no scene detail). Code validates the
answer (errors are sent back at most twice, T3.5), clamps the times to the clip and computes the overlay share.
Planning decides with code what a window touching a span means; this module scores nothing.

The pass runs through the clip-analysis provider chain (settings clip_overlay.route_task) with its own
instruction, so clip_analysis.md and llm.json stay unchanged for the RQ1 evaluation. Result:
``CLIP.analysis_meta["overlay"]``, times in seconds from the clip start (as ``analysis_meta["measures"]``).
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core import storage
from app.core.llm.base import LLMProvider, TextPart
from app.core.rules import Settings, load_instruction, load_settings
from app.models import Brief, Category, Clip, Media, Project, Shot
from app.p3_analysis.members import MemberAnswer, ask_validated

log = logging.getLogger(__name__)
TASK = "clip_overlay"  # instruction and settings name; the provider route is settings route_task


# ----------------------------------------------------------------------------- pure
def overlay_schema(cfg: Settings | None = None) -> dict:
    cfg = cfg or load_settings(TASK)
    span = {"type": "object", "additionalProperties": False, "required": ["start_sec", "end_sec"],
            "properties": {"start_sec": {"type": "number"}, "end_sec": {"type": "number"}}}
    item = {
        "type": "object", "additionalProperties": False, "required": ["index", "ui_overlay", "empty_area"],
        "properties": {
            "index": {"type": "integer"},
            "ui_overlay": {"type": "object", "additionalProperties": False, "required": ["value", "spans", "reason"],
                           "properties": {"value": {"type": "string", "enum": cfg.get("ui_overlay_options")},
                                          "spans": {"type": "array", "items": span},
                                          "reason": {"type": "string"}}},
            "empty_area": {"type": "object", "additionalProperties": False, "required": ["value", "at_sec", "reason"],
                           "properties": {"value": {"type": "string", "enum": cfg.get("empty_area_options")},
                                          "at_sec": {"type": "array", "items": {"type": "number"}},
                                          "reason": {"type": "string"}}},
        },
    }
    return {"type": "object", "additionalProperties": False, "required": ["clips"],
            "properties": {"clips": {"type": "array", "items": item}}}


def validate_overlay(data: dict, windows: list[tuple[float, float]], cfg: Settings | None = None) -> list[str]:
    """Semantic errors (sent back to the model). ``windows[k]`` is clip k's (start, end) in segment seconds."""
    cfg = cfg or load_settings(TASK)
    tol, max_m = cfg.get("time_tolerance_sec"), cfg.get("empty_area_max_moments")
    no, yes = cfg.get("ui_overlay_options")[0], cfg.get("empty_area_options")[0]
    errs: list[str] = []
    seen: dict[int, int] = {}
    for c in data.get("clips", []):
        seen[c["index"]] = seen.get(c["index"], 0) + 1
    errs += [f"clip {k}: answered {n} times (answer every clip once)" for k, n in seen.items() if n > 1]
    errs += [f"clip {k}: no such clip index (valid: 0-{len(windows) - 1})" for k in seen if not 0 <= k < len(windows)]
    errs += [f"clip {k}: missing (answer every listed clip)" for k in range(len(windows)) if k not in seen]
    for c in data.get("clips", []):
        k = c["index"]
        if not 0 <= k < len(windows):
            continue
        s, e = windows[k]
        ui, ea = c["ui_overlay"], c["empty_area"]
        if ui["value"] == no and ui["spans"]:
            errs.append(f"clip {k}: ui_overlay is '{no}' but spans are given (give an empty list)")
        if ui["value"] != no and not ui["spans"]:
            errs.append(f"clip {k}: ui_overlay is '{ui['value']}' but no span is given (give at least one)")
        for sp in ui["spans"]:
            if sp["end_sec"] <= sp["start_sec"]:
                errs.append(f"clip {k}: ui_overlay span {sp['start_sec']}-{sp['end_sec']} ends before it starts")
            elif sp["start_sec"] < s - tol or sp["end_sec"] > e + tol:
                errs.append(f"clip {k}: ui_overlay span {sp['start_sec']}-{sp['end_sec']} lies outside the clip "
                            f"({s:.2f}-{e:.2f} s, segment seconds)")
        if ea["value"] == yes and not ea["at_sec"]:
            errs.append(f"clip {k}: empty_area is '{yes}' but no at_sec is given (give 1-{max_m})")
        if ea["value"] != yes and ea["at_sec"]:
            errs.append(f"clip {k}: empty_area is '{ea['value']}' but at_sec is given (give an empty list)")
        if len(ea["at_sec"]) > max_m:
            errs.append(f"clip {k}: empty_area has {len(ea['at_sec'])} at_sec (give at most {max_m})")
        errs += [f"clip {k}: empty_area at_sec {t} lies outside the clip ({s:.2f}-{e:.2f} s, segment seconds)"
                 for t in ea["at_sec"] if not s - tol <= t <= e + tol]
    return errs


def bad_clip_indices(errors: list[str]) -> set[int]:
    return {int(m.group(1)) for e in errors if (m := re.match(r"clip (\d+):", e))}


def merge_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def clip_record(ans: dict, start: float, end: float) -> dict:
    """One clip's answer in clip seconds (0 = clip start), clamped to the clip; share = merged span time / clip."""
    dur = max(end - start, 0.0)

    def rel(t: float) -> float:
        return round(min(max(t - start, 0.0), dur), 2)

    spans = merge_spans([(rel(sp["start_sec"]), rel(sp["end_sec"])) for sp in ans["ui_overlay"]["spans"]])
    spans = [(a, b) for a, b in spans if b > a]
    share = round(sum(b - a for a, b in spans) / dur, 3) if dur else 0.0
    return {"ui_overlay": {"value": ans["ui_overlay"]["value"], "spans": [{"start": a, "end": b} for a, b in spans],
                           "share": share, "reason": ans["ui_overlay"]["reason"]},
            "empty_area": {"value": ans["empty_area"]["value"],
                           "at_sec": sorted({rel(t) for t in ans["empty_area"]["at_sec"]}),
                           "reason": ans["empty_area"]["reason"]}}


def clips_text(clips: list[tuple[int, float, float, str]]) -> str:
    """``clips``: (shot number, start, end in segment seconds, description) in index order."""
    lines = ["Clips to check (already marked; answer both questions for every clip, by its index):"]
    lines += [f"  clip {k}: shot {n}, {s:.2f}-{e:.2f} s: {d}" for k, (n, s, e, d) in enumerate(clips)]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- database
def observe_media_overlays(db: Session, media_id: int, only_missing: bool = False) -> dict:
    """Ask the model about every active (not superseded) clip of one media, one segment per call."""
    from app.core.llm.router import NoProviderAvailable, run_task
    from app.p3_analysis.pipeline import _context_text, _input_mode, _parts, is_superseded, make_segments

    cfg = load_settings(TASK)
    media = db.get(Media, media_id)
    if media is None:
        raise ValueError(f"media {media_id} not found")
    if not media.rights_cleared:  # UC03 gate (R9)
        raise PermissionError("usage rights not approved; media is not analyzed")
    project = db.get(Project, media.project_id)
    category = db.get(Category, project.category_id)
    brief = db.scalars(select(Brief).where(Brief.project_id == project.project_id)
                       .order_by(Brief.created_at.desc(), Brief.brief_id.desc())).first()
    base = Path(media.proxy_path).parent.as_posix()
    manifest = json.loads(storage.abspath(f"{base}/preprocess.json").read_text(encoding="utf-8"))
    transcript = manifest.get("transcript") or {}
    shots = list(db.scalars(select(Shot).where(Shot.media_id == media_id).order_by(Shot.order_index)))
    seg_cfg = load_settings("preprocess").get("analysis_segment")
    instruction = load_instruction(TASK)
    rounds = load_settings("llm").get("max_correction_rounds")
    schema = overlay_schema(cfg)
    summary: dict = {"segments": 0, "observed": 0, "skipped": [], "errors": []}
    cuts_before = dict(manifest.get("segments") or {})

    # the analysis requests of the media (usable windows only, never a rejected stretch); a media analysed before
    # analysis plans were stored keeps the shot grouping it was analysed with
    if manifest.get("analysis_plan"):
        from app.p3_analysis.pipeline import _load_ctx, _segments_from_plan

        segs = _segments_from_plan(_load_ctx(db, media_id))
    else:
        segs = make_segments(shots, seg_cfg["max_sec"], seg_cfg["max_shots"])
    for seg in segs:
        num = {s.shot_id: s.order_index + 1 for s in seg.shots}
        clips = [c for c in db.scalars(select(Clip).where(Clip.shot_id.in_(list(num))).order_by(Clip.start_time,
                                                                                                  Clip.clip_id))
                 if not is_superseded(c) and seg.start - 1e-3 <= c.start_time and c.end_time <= seg.end + 1e-3]
        if only_missing:
            clips = [c for c in clips if "overlay" not in (c.analysis_meta or {})]
        if not clips:
            continue
        windows = [(c.start_time - seg.start, c.end_time - seg.start) for c in clips]
        listed = clips_text([(num[c.shot_id], s, e, c.description or "")
                             for c, (s, e) in zip(clips, windows, strict=True)])

        def attempt(provider: LLMProvider, pcfg: dict, seg=seg, windows=windows, listed=listed) -> MemberAnswer:
            mode = _input_mode(provider, pcfg, seg, media, manifest, base)
            parts = _parts(seg, media, manifest, _context_text(seg, brief, category, transcript, mode), mode)
            parts.append(TextPart(listed))
            data, remaining, used, logs = ask_validated(
                provider, system=instruction.text, parts=parts, schema=schema, task=TASK,
                validate=lambda d: validate_overlay(d, windows, cfg),
                correction=lambda errs: "Your answer has these errors; return the corrected full JSON:\n- "
                                        + "\n- ".join(errs),
                max_tokens=pcfg.get("max_tokens", 16000), rounds=rounds)
            return MemberAnswer(pcfg["provider"], provider.model_id(), data, mode, used, remaining, logs)

        summary["segments"] += 1
        try:
            out = run_task(cfg.get("route_task"), attempt, project_id=project.project_id)  # chain only
        except NoProviderAvailable as e:
            log.warning("overlay segment %s of media %s: %s", seg.index, media_id, e)
            summary["errors"].append({"segment": seg.index, "error": str(e)[:500]})
            continue
        a: MemberAnswer = out.result
        bad = bad_clip_indices(a.unresolved_errors)
        by_index = {c["index"]: c for c in a.data["clips"]}
        trace = out.trace()
        for k, clip in enumerate(clips):
            if k in bad or k not in by_index:
                summary["skipped"].append({"clip_id": clip.clip_id, "errors": [x for x in a.unresolved_errors
                                                                               if x.startswith(f"clip {k}:")]})
                continue
            rec = clip_record(by_index[k], *windows[k])
            meta = dict(clip.analysis_meta or {})
            meta["overlay"] = {"instruction": instruction.tag, "rules": f"{TASK}@{cfg.version}",
                               "model_version": a.model_version, "provider": a.provider, "input_mode": a.input_mode,
                               "correction_rounds": a.correction_rounds, "llm_logs": a.logs, "segment": seg.index,
                               "route": {x: trace[x] for x in ("task", "degraded", "selection_source",
                                                               "llm_settings_version")},
                               **rec}
            clip.analysis_meta = meta
            summary["observed"] += 1
        db.commit()

    if manifest.get("segments") != cuts_before:  # a video segment had to be cut again
        storage.abspath(f"{base}/preprocess.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return summary
