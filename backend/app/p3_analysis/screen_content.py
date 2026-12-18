"""Third-party content gate (KVKK 6698, report §3.4).

The model only observes (config/instructions/screen_content.md): per already-marked clip it answers
``third_party_content`` (yes / no, one to three moments, a short reason that names no personal data). Code validates
the answer (errors are sent back at most twice, T3.5) and decides: a yes excludes the clip (p3_analysis.gates) and
records the clip's span on the media (MEDIA.exclusions, source "model"), so a plan window over the same footage is
refused too. A clip whose check fails stays excluded (screen_content.json fail_closed) until the check runs again.

A second fixed question observes what the main device screen shows, ``screen_shows`` (navigation_map /
other_app_ui / video_or_photo_feed / off_or_blank / no_screen_visible) with its ``orientation`` (portrait / landscape /
both / n/a): when the product is used with a device, planning looks for the moment its screen shows that use, and the
clip-analysis description need not mention it. Code only validates and stores it; it excludes nothing.

A third fixed question observes whether the picture itself is a recording artefact, ``recording_artifact`` (yes /
no, moments, reason): screen-in-screen, an editor / debug / recording-tool window, a torn frame or duplicated
interface. A yes excludes the clip like third-party content (p3_analysis.gates) and records its span (reason
"recording_artifact"). Render QA (PQ-18) reads ``recording_artifact.value``; a missing value counts as unchecked.

The pass runs through the clip-analysis provider chain (settings route_task) with its own instruction, so
clip_analysis.md and llm.json stay unchanged for the RQ1 evaluation. Result:
``CLIP.analysis_meta["screen_content"]`` = {value, at_sec, reason (third_party_content), screen_shows {value,
orientation, at_sec, reason}, recording_artifact {value, at_sec, reason}, instruction, rules, model_version, ...},
moments in seconds from the clip start.
"""
from __future__ import annotations

import logging
import time

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.llm.base import LLMProvider, TextPart
from app.core.rules import Settings, load_instruction, load_settings
from app.models import Clip, Media
from app.p3_analysis.members import MemberAnswer, ask_validated
from app.p3_analysis.overlay import bad_clip_indices

log = logging.getLogger(__name__)
TASK = "screen_content"
ARTIFACT = "recording_artifact"


# ----------------------------------------------------------------------------- pure
def screen_schema(cfg: Settings | None = None) -> dict:
    cfg = cfg or load_settings(TASK)
    yes_no = {"type": "object", "additionalProperties": False, "required": ["value", "at_sec", "reason"],
              "properties": {"value": {"type": "string", "enum": cfg.get("options")},
                             "at_sec": {"type": "array", "items": {"type": "number"}},
                             "reason": {"type": "string"}}}
    item = {
        "type": "object", "additionalProperties": False,
        "required": ["index", "third_party_content", "screen_shows", ARTIFACT],
        "properties": {
            "index": {"type": "integer"},
            "third_party_content": yes_no,
            ARTIFACT: yes_no,
            "screen_shows": {
                "type": "object", "additionalProperties": False,
                "required": ["value", "orientation", "at_sec", "reason"],
                "properties": {"value": {"type": "string", "enum": cfg.get("screen_shows_options")},
                               "orientation": {"type": "string", "enum": cfg.get("orientation_options")},
                               "at_sec": {"type": "array", "items": {"type": "number"}},
                               "reason": {"type": "string"}}},
        },
    }
    return {"type": "object", "additionalProperties": False, "required": ["clips"],
            "properties": {"clips": {"type": "array", "items": item}}}


def validate_screen(data: dict, windows: list[tuple[float, float]], cfg: Settings | None = None) -> list[str]:
    """Semantic errors (sent back to the model). ``windows[k]`` is clip k's (start, end) in segment seconds."""
    cfg = cfg or load_settings(TASK)
    tol, max_m, yes = cfg.get("time_tolerance_sec"), cfg.get("max_moments"), cfg.get("options")[0]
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
        for name in ("third_party_content", ARTIFACT):
            tp = c[name]
            if tp["value"] == yes and not tp["at_sec"]:
                errs.append(f"clip {k}: {name} is '{yes}' but no at_sec is given (give 1-{max_m})")
            if tp["value"] != yes and tp["at_sec"]:
                errs.append(f"clip {k}: {name} is '{tp['value']}' but at_sec is given (give an empty list)")
            if len(tp["at_sec"]) > max_m:
                errs.append(f"clip {k}: {name} has {len(tp['at_sec'])} at_sec (give at most {max_m})")
            errs += [f"clip {k}: {name} at_sec {t} lies outside the clip ({s:.2f}-{e:.2f} s, segment seconds)"
                     for t in tp["at_sec"] if not s - tol <= t <= e + tol]
        ss = c["screen_shows"]
        none, na = cfg.get("screen_shows_options")[-1], cfg.get("orientation_options")[-1]
        if ss["value"] == none and ss["orientation"] != na:
            errs.append(f"clip {k}: screen_shows is '{none}' but orientation is '{ss['orientation']}' (give '{na}')")
        if ss["value"] != none and ss["orientation"] == na:
            errs.append(f"clip {k}: screen_shows is '{ss['value']}' but orientation is '{na}' (give the screen's "
                        f"orientation)")
        if ss["value"] == none and ss["at_sec"]:
            errs.append(f"clip {k}: screen_shows is '{none}' but at_sec is given (give an empty list)")
        if ss["value"] != none and not ss["at_sec"]:
            errs.append(f"clip {k}: screen_shows is '{ss['value']}' but no at_sec is given (give 1-{max_m})")
        if len(ss["at_sec"]) > max_m:
            errs.append(f"clip {k}: screen_shows has {len(ss['at_sec'])} at_sec (give at most {max_m})")
        errs += [f"clip {k}: screen_shows at_sec {t} lies outside the clip ({s:.2f}-{e:.2f} s, segment seconds)"
                 for t in ss["at_sec"] if not s - tol <= t <= e + tol]
    return errs


def clip_record(ans: dict, start: float, end: float) -> dict:
    """One clip's answer, moments in clip seconds (0 = clip start), clamped to the clip."""
    dur = max(end - start, 0.0)

    def rel(ts: list[float]) -> list[float]:
        return sorted({round(min(max(t - start, 0.0), dur), 2) for t in ts})

    tp, ss, ra = ans["third_party_content"], ans["screen_shows"], ans[ARTIFACT]
    return {"value": tp["value"], "at_sec": rel(tp["at_sec"]), "reason": tp["reason"],
            "screen_shows": {"value": ss["value"], "orientation": ss["orientation"], "at_sec": rel(ss["at_sec"]),
                             "reason": ss["reason"]},
            ARTIFACT: {"value": ra["value"], "at_sec": rel(ra["at_sec"]), "reason": ra["reason"]}}


def excluding(rec: dict, cfg: Settings) -> list[tuple[str, str]]:
    """The answers of one clip record that exclude it: [(span reason, answer reason)], third-party content first."""
    out = []
    if rec.get("value") == cfg.get("options")[0]:
        out.append(("third_party_content", rec.get("reason", "")))
    ra = rec.get(ARTIFACT) or {}
    if ra.get("value") == cfg.get(ARTIFACT)["exclude_on"]:
        out.append((ARTIFACT, ra.get("reason", "")))
    return out


def is_current(meta: dict, cfg: Settings) -> bool:
    """A valid answer of the current rules (a version bump asks every clip again)."""
    sc = meta.get("screen_content") or {}
    return sc.get("value") in cfg.get("options") and sc.get("rules") == f"{TASK}@{cfg.version}"


def clips_text(clips: list[tuple[int, float, float, str]]) -> str:
    """``clips``: (shot number, start, end in segment seconds, description) in index order."""
    lines = ["Clips to check (already marked; answer every question for every clip, by its index):"]
    lines += [f"  clip {k}: shot {n}, {s:.2f}-{e:.2f} s: {d}" for k, (n, s, e, d) in enumerate(clips)]
    return "\n".join(lines)


def model_spans(media: Media, found: list[tuple], cfg: Settings) -> list[dict]:
    """MEDIA.exclusions after the check: the user's spans stay, the model's spans are those of ``found``
    (clip_id, start, end, answer reason[, span reason]) — the clip's whole span (settings model_span); the span
    reason is third_party_content unless given (e.g. recording_artifact)."""
    keep = [sp for sp in (media.exclusions or []) if sp.get("source") != "model"]
    return keep + [{"start": round(f[1], 3), "end": round(f[2], 3),
                    "reason": f[4] if len(f) > 4 else "third_party_content", "source": "model", "clip_id": f[0],
                    "note": f[3][:200], "rules": f"{TASK}@{cfg.version}", "at": round(time.time())} for f in found]


# ----------------------------------------------------------------------------- database
def check_media_screens(db: Session, media_id: int, only_missing: bool = True) -> dict:
    """Ask the model about every active clip of one media (one request per analysis segment), then re-apply the
    library gates. A clip with an earlier valid answer is skipped when ``only_missing``."""
    from app.core.llm.router import NoProviderAvailable, run_task
    from app.p3_analysis import gates
    from app.p3_analysis.pipeline import (
        _context_text,
        _input_mode,
        _load_ctx,
        _parts,
        _segments_from_plan,
        is_superseded,
        make_segments,
    )

    cfg = load_settings(TASK)
    ctx = _load_ctx(db, media_id)  # rights gate (UC03)
    media, manifest, base = ctx.media, ctx.manifest, ctx.base
    instruction = load_instruction(TASK)
    schema = screen_schema(cfg)
    summary: dict = {"segments": 0, "checked": 0, "yes": 0, ARTIFACT: 0, "skipped": [], "errors": []}
    if manifest.get("analysis_plan"):
        segs = _segments_from_plan(ctx)
    else:
        seg_cfg = load_settings("preprocess").get("analysis_segment")
        segs = make_segments(ctx.shots, seg_cfg["max_sec"], seg_cfg["max_shots"])
    found: list[tuple[int, float, float, str]] = []

    for seg in segs:
        num = {s.shot_id: s.order_index + 1 for s in seg.shots}
        clips = [c for c in db.scalars(select(Clip).where(Clip.shot_id.in_(list(num)))
                                       .order_by(Clip.start_time, Clip.clip_id))
                 if not is_superseded(c) and seg.start - 1e-3 <= c.start_time and c.end_time <= seg.end + 1e-3]
        valid = [c for c in clips if is_current(c.analysis_meta or {}, cfg)] if only_missing else []
        found += [(c.clip_id, c.start_time, c.end_time, why, kind) for c in valid
                  for kind, why in excluding(c.analysis_meta["screen_content"], cfg)]
        clips = [c for c in clips if c not in valid]
        if not clips:
            continue
        windows = [(c.start_time - seg.start, c.end_time - seg.start) for c in clips]
        listed = clips_text([(num[c.shot_id], s, e, c.description or "")
                             for c, (s, e) in zip(clips, windows, strict=True)])

        def attempt(provider: LLMProvider, pcfg: dict, seg=seg, windows=windows, listed=listed) -> MemberAnswer:
            mode = _input_mode(provider, pcfg, seg, media, manifest, base)
            parts = _parts(seg, media, manifest, _context_text(seg, ctx.brief, ctx.category, ctx.transcript, mode),
                           mode)
            parts.append(TextPart(listed))
            data, remaining, used, logs = ask_validated(
                provider, system=instruction.text, parts=parts, schema=schema, task=TASK,
                validate=lambda d: validate_screen(d, windows, cfg),
                correction=lambda errs: "Your answer has these errors; return the corrected full JSON:\n- "
                                        + "\n- ".join(errs),
                max_tokens=pcfg.get("max_tokens", 16000), rounds=ctx.rounds)
            return MemberAnswer(pcfg["provider"], provider.model_id(), data, mode, used, remaining, logs)

        summary["segments"] += 1
        try:
            out = run_task(cfg.get("route_task"), attempt, project_id=ctx.project.project_id)  # chain only
        except NoProviderAvailable as e:
            log.warning("screen check segment %s of media %s: %s", seg.index, media_id, e)
            summary["errors"].append({"segment": seg.index, "error": str(e)[:500]})
            for c in clips:  # fail closed: the clip stays excluded until the check runs again
                meta = dict(c.analysis_meta or {})
                meta["screen_content"] = {"value": None, "error": f"no provider answered: {str(e)[:200]}",
                                          "instruction": instruction.tag}
                c.analysis_meta = meta
            db.commit()
            continue
        a: MemberAnswer = out.result
        bad = bad_clip_indices(a.unresolved_errors)
        by_index = {c["index"]: c for c in a.data["clips"]}
        trace = out.trace()
        for k, clip in enumerate(clips):
            meta = dict(clip.analysis_meta or {})
            if k in bad or k not in by_index:
                left = [x for x in a.unresolved_errors if x.startswith(f"clip {k}:")] or ["no answer"]
                meta["screen_content"] = {"value": None, "error": "; ".join(left)[:300], "instruction": instruction.tag}
                summary["skipped"].append({"clip_id": clip.clip_id, "errors": left})
            else:
                rec = clip_record(by_index[k], *windows[k])
                meta["screen_content"] = {
                    "instruction": instruction.tag, "rules": f"{TASK}@{cfg.version}", "model_version": a.model_version,
                    "provider": a.provider, "input_mode": a.input_mode, "correction_rounds": a.correction_rounds,
                    "llm_logs": a.logs, "segment": seg.index,
                    "route": {x: trace[x] for x in ("task", "degraded", "selection_source", "llm_settings_version")},
                    **rec}
                summary["checked"] += 1
                for kind, why in excluding(rec, cfg):
                    summary["yes" if kind == "third_party_content" else ARTIFACT] += 1
                    found.append((clip.clip_id, clip.start_time, clip.end_time, why, kind))
            clip.analysis_meta = meta
        db.commit()

    media = db.get(Media, media_id)
    media.exclusions = model_spans(media, found, cfg)
    db.commit()
    summary["library"] = gates.refresh_media(db, media_id)
    return summary
