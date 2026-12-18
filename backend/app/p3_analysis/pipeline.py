"""DFD 3.0 Analyze and Score Clips (UC04).

Per group of consecutive shots: send the proxy segment (or keyframes + transcript) to the model,
validate the answer against the fixed-option schema, send errors back at most twice (T3.5),
apply the §3.3.1 clip rules, compute feature scores and the quality gate (T3.3), store CLIP rows with
model_version and analysis metadata, then ROLE_SCORE rows (T3.4).

Providers run through the router (`app.core.llm.router`, F1x design §2): stage A walks the task's
provider chain until one provider marks the candidate clips (a provider that is missing a key, unreachable
or still invalid after the correction rounds is skipped). In ensemble mode, stage B asks the ensemble
members for the indicator answers and hook types of those fixed clips; code merges them question by
question (llm.json ensemble_rule: a disagreement never raises a score). Boundaries, tags and
justifications come from stage A.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core import storage
from app.core.llm.base import ImagePart, LLMError, LLMInvalidOutput, LLMProvider, Part, TextPart, VideoPart
from app.core.rules import load_instruction, load_settings
from app.models import Brief, Category, Clip, Media, Project, Shot
from app.p3_analysis.clip_rules import Candidate, apply_clip_rules
from app.p3_analysis.members import abstain_keyframe_votes, ask_validated, indicator_conservative_orders
from app.p3_analysis.roles import project_context, score_clip_roles
from app.p3_analysis.schema import (
    SegmentShot,
    clip_indicators_schema,
    clip_schema,
    correction_message,
    validate_answer,
    validate_indicator_answer,
)
from app.p3_analysis.scoring import feature_scores, quality_gate
from app.p3_analysis.segments import Segment

log = logging.getLogger(__name__)
TASK = "clip_analysis"
HUMAN_DEPENDENT = ("face_visible", "clear_facial_expression", "interacts_with_product")


@dataclass
class SegAnswer:
    """One provider's answer for one segment (stage A: clips; stage B: indicators of fixed clips)."""
    provider: str
    model: str
    data: dict
    input_mode: str
    correction_rounds: int
    unresolved_errors: list[str] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    reused: bool = False  # stage B: the stage-A provider's own answers, not asked again

    def meta(self) -> dict:
        return {"provider": self.provider, "model_version": self.model, "input_mode": self.input_mode,
                "correction_rounds": self.correction_rounds, "unresolved_errors": self.unresolved_errors,
                "llm_logs": self.logs, "reused_stage_a": self.reused}


def make_segments(shots: list[Shot], max_sec: float, max_shots: int) -> list[Segment]:
    segs: list[Segment] = []
    cur: list[Shot] = []
    for s in shots:
        if cur and (s.end_time - cur[0].start_time > max_sec or len(cur) >= max_shots):
            segs.append(Segment(len(segs), cur[0].start_time, cur[-1].end_time, cur))
            cur = []
        cur.append(s)
    if cur:
        segs.append(Segment(len(segs), cur[0].start_time, cur[-1].end_time, cur))
    return segs


def _context_text(seg: Segment, brief: Brief | None, category: Category, transcript: dict, mode: str) -> str:
    lines = ["Product: " + (brief.product_name if brief else "(not given)"),
             "Brand: " + (brief.brand_name if brief else "(not given)"),
             f"Category: {category.name}; term mapping: {json.dumps(category.term_mapping, ensure_ascii=False)}",
             f"Input: {'video segment' if mode == 'video' else 'keyframes'} of {seg.end - seg.start:.2f} s; "
             "all times are seconds from the start of this segment.",
             "Shot list:"]
    for s in seg.shots:
        lines.append(f"  shot {s.order_index + 1}: {s.start_time - seg.start:.2f}-{s.end_time - seg.start:.2f} s")
    said = [t for t in transcript.get("segments", []) if t["end"] > seg.start and t["start"] < seg.end]
    if said:
        lines.append("Transcript:")
        lines += [f"  [{max(0, t['start'] - seg.start):.1f}-{t['end'] - seg.start:.1f}] {t['text']}" for t in said]
    else:
        lines.append("Transcript: (no speech)")
    return "\n".join(lines)


def _fixed_clips_text(clips: list[dict]) -> str:
    lines = ["Candidate clips are already marked (do not change them). Answer the indicator questions and the "
             "hook types for every clip, by its index:"]
    lines += [f"  clip {k}: shot {c['shot']}, {c['start_sec']:.2f}-{c['end_sec']:.2f} s: {c['description']}"
              for k, c in enumerate(clips)]
    return "\n".join(lines)


def _parts(seg: Segment, media: Media, manifest: dict, context: str, mode: str) -> list[Part]:
    if mode == "video":
        return [VideoPart(storage.abspath(manifest["segments"][str(seg.index)])), TextPart(context)]
    parts: list[Part] = []
    for s in seg.shots:
        for kf in manifest["keyframes"][str(s.order_index)]:
            if not s.start_time - 1e-6 <= kf["t"] <= s.end_time + 1e-6:
                continue  # a keyframe of another window of the shot or of a rejected stretch
            parts.append(ImagePart(storage.abspath(kf["path"]),
                                   label=f"Shot {s.order_index + 1}, keyframe at {kf['t'] - seg.start:.2f} s"))
    parts.append(TextPart(context))
    return parts


def _input_mode(provider: LLMProvider, cfg: dict, seg: Segment, media: Media, manifest: dict, base: str) -> str:
    """Video segment if the provider accepts video and the cut stays within its size limit, else keyframes."""
    from app.p2_preprocess.media_io import cut_segment

    mode = cfg.get("input_mode", "keyframes")
    if mode == "video" and not provider.supports_video():
        mode = "keyframes"
    if mode == "video":
        # the cut is cached by its time range: requests of another plan (overlay, a re-analysis) never reuse a
        # cut of a different range under the same index
        rel = f"{base}/segments/seg_{seg.index:03d}_{round(seg.start * 1000)}_{round(seg.end * 1000)}.mp4"
        if not storage.abspath(rel).is_file():
            cut_segment(storage.abspath(media.proxy_path), seg.start, seg.end, storage.abspath(rel))
        manifest.setdefault("segments", {})[str(seg.index)] = rel
        if storage.abspath(rel).stat().st_size > cfg.get("video_max_mb", 20) * 1024 * 1024:
            mode = "keyframes"
    return mode


def ask_model(provider: LLMProvider, system: str, parts: list[Part], shots: list[SegmentShot], max_tokens: int,
              rounds: int) -> tuple[dict, list[str], int, list[str]]:
    """Stage A. Returns (answer, remaining errors, correction rounds used, llm log paths)."""
    schema = clip_schema()
    history: list[tuple[str, str]] = []
    logs: list[str] = []
    for attempt in range(rounds + 1):
        res = provider.complete_json(system=system, parts=parts, schema=schema, max_tokens=max_tokens, task=TASK,
                                     history=history)
        if res.log_path:
            logs.append(res.log_path)
        v = validate_answer(res.data, shots, schema)
        if v.ok or attempt == rounds:
            if not v.ok and any(e.startswith("schema:") for e in v.errors):
                raise LLMInvalidOutput(f"answer still invalid after {rounds} corrections: {v.errors[:3]}")
            return res.data, v.errors, attempt, logs
        history.append((res.raw_text, correction_message(v.errors)))
    raise AssertionError("unreachable")  # pragma: no cover


# ----------------------------------------------------------------------------- stage B merge (pure)
def _flat_options() -> tuple[dict[str, list[str]], list[str]]:
    ind = load_settings("feature_scoring").get("indicators")
    hooks = load_settings("clip_tags").get("hook_types")
    return {k: v["options"] for k, v in ind.items()}, hooks


def flatten_indicators(clips: list[dict]) -> dict[str, str]:
    out: dict[str, str] = {}
    for c in clips:
        k = c["index"]
        out.update({f"{k}.{q}": v for q, v in c["indicators"].items()})
        out.update({f"{k}.hook.{h}": v for h, v in c["hook_types"].items()})
    return out


def merge_indicator_answers(answers: dict[str, list[dict]], n_clips: int,
                            modes: dict[str, str] | None = None) -> tuple[list[dict], dict]:
    """Merge stage-B answers (provider -> clips[index, indicators, hook_types]) per clip and question with the
    deterministic ensemble rule; keyframe-mode providers do not vote on temporal indicators when a video-mode
    provider answered them (clip_rules.json keyframe_abstain); then the human-presence consistency rule of
    §3.3.1 is applied by code."""
    from app.core.llm.ensemble import merge_answers

    inds, hooks = _flat_options()
    cons = indicator_conservative_orders()
    options: dict[str, list[str]] = {}
    conservative: dict[str, list[str]] = {}
    for k in range(n_clips):
        for q, opts in inds.items():
            options[f"{k}.{q}"], conservative[f"{k}.{q}"] = opts, cons[q]
        for h in hooks:
            options[f"{k}.hook.{h}"], conservative[f"{k}.hook.{h}"] = ["yes", "no"], ["no", "yes"]
    temporal = set(load_settings("clip_rules").get("keyframe_abstain")["indicators"])
    flats = abstain_keyframe_votes({p: flatten_indicators(c) for p, c in answers.items()}, modes or {}, temporal)
    res = merge_answers(flats, options, conservative=conservative)
    merged: list[dict] = []
    notes: dict[int, list[str]] = {}
    for k in range(n_clips):
        ind = {q: res.merged[f"{k}.{q}"] for q in inds}
        if ind["human_present"] == "no":
            for q in HUMAN_DEPENDENT:
                if ind[q] != "no":
                    ind[q] = "no"
                    notes.setdefault(k, []).append(f"{q} set to 'no' because the merged human_present is 'no'")
        merged.append({"index": k, "indicators": ind,
                       "hook_types": {h: res.merged[f"{k}.hook.{h}"] for h in hooks}})
    info = {"rule": res.rule, "disagreements": res.disagreements, "basis": res.basis, "consistency_notes": notes}
    return merged, info


# ----------------------------------------------------------------------------- main
SUPERSEDED = "superseded by re-analysis"


def supersede_clips(db: Session, shot_ids: list[int], instruction_tag: str) -> dict:
    """Remove the earlier clips of these shots before a re-analysis. A clip used by a plan slot, by
    storyboard feedback, as the brand kit's intro/outro or by an RQ1 sample item (whose coders answer about that
    clip; the item's clip_id would otherwise be set to NULL) cannot be deleted without losing that trace: it is
    excluded from the library instead and marked as superseded (kept out of rescoring, planning and RQ1
    sampling)."""
    from datetime import UTC, datetime

    from app.evaluation.models import EvalSampleItem
    from app.models import Feedback, Slot

    old = db.scalars(select(Clip).where(Clip.shot_id.in_(shot_ids))).all()
    ids = [c.clip_id for c in old]
    if not ids:
        return {"deleted": 0, "superseded": 0}
    used = set(db.scalars(select(Slot.clip_id).where(Slot.clip_id.in_(ids))))
    used |= set(db.scalars(select(Feedback.suggested_clip_id).where(Feedback.suggested_clip_id.in_(ids))))
    used |= set(db.scalars(select(Feedback.selected_clip_id).where(Feedback.selected_clip_id.in_(ids))))
    used |= set(db.scalars(select(EvalSampleItem.clip_id).where(EvalSampleItem.clip_id.in_(ids))))  # RQ1 items
    shot = db.get(Shot, shot_ids[0])
    kit = (db.get(Project, db.get(Media, shot.media_id).project_id).brand_kit or {}) if shot else {}
    used |= {int(kit[k]) for k in ("intro_clip_id", "outro_clip_id") if kit.get(k)} & set(ids)  # brand kit pins
    for c in old:
        if c.clip_id in used and not is_superseded(c):  # an earlier supersession keeps its own record
            meta = dict(c.analysis_meta or {})
            meta["superseded"] = {"by_instruction": instruction_tag, "at": datetime.now(UTC).isoformat(),
                                  "previous_status": c.library_status}
            meta["exclusion_reason"] = SUPERSEDED
            c.analysis_meta, c.library_status = meta, "excluded"
    unused = [i for i in ids if i not in used]
    if unused:
        db.execute(delete(Clip).where(Clip.clip_id.in_(unused)))
    return {"deleted": len(unused), "superseded": len(used)}


def is_superseded(clip: Clip) -> bool:
    return bool((clip.analysis_meta or {}).get("superseded"))


class CostCapReached(RuntimeError):
    """The run reached its per-media LLM cost cap (llm.json media_cost_cap); the media can be resumed."""


@dataclass
class _Ctx:
    media: Media
    project: Project
    category: Category
    brief: Brief | None
    base: str
    manifest: dict
    transcript: dict
    words: list
    instruction: object
    rounds: int
    roles: dict
    shots: list[Shot]
    shot_by_num: dict
    rejects: list
    meas: dict


def _load_ctx(db: Session, media_id: int) -> _Ctx:
    from app.p3_analysis.speech import words_of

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
    shots = list(db.scalars(select(Shot).where(Shot.media_id == media_id).order_by(Shot.order_index)).all())
    qpath = (manifest.get("quality") or {}).get("report")
    rep = json.loads(storage.abspath(qpath).read_text(encoding="utf-8")) if qpath else {}
    return _Ctx(media, project, category, brief, base, manifest, transcript,
                words_of(transcript.get("segments", [])) if transcript.get("words") else [],
                load_instruction(TASK), load_settings("llm").get("max_correction_rounds"),
                project_context(db, project.project_id), shots, {s.order_index + 1: s for s in shots},
                rep.get("rejected", []), rep.get("measurements", {}))


def _max_tokens() -> int:
    """The smallest max_tokens of the providers that may answer stage A (a request must fit every one)."""
    spec = load_settings("llm").get(TASK)
    vals = [spec["providers"][p].get("max_tokens", 16000) for p in spec.get("chain", []) if p in spec["providers"]]
    return min(vals) if vals else 16000


def plan_segments(ctx: _Ctx) -> list[Segment]:
    """Analysis requests of the media: usable windows packed by time, shot and output-token budgets.

    The windows come from manifest["windows"]; an older manifest without them makes every shot one usable span."""
    from app.p3_analysis import segments as segplan

    cfg = load_settings("preprocess")
    windows = ctx.manifest.get("windows")
    if windows is None:
        spans = [{"shot": s.order_index, "start": s.start_time, "end": s.end_time} for s in ctx.shots]
        windows = segplan.windows_of(spans, cfg.get("long_shot")["window_sec"])
    seg_cfg = cfg.get("analysis_segment")
    groups = segplan.plan(windows, seg_cfg["max_sec"], seg_cfg["max_shots"], _max_tokens(),
                          cfg.get("segment_budget"))
    return segplan.build(groups, {s.order_index: s for s in ctx.shots})


def _write_manifest(ctx: _Ctx) -> None:
    storage.abspath(f"{ctx.base}/preprocess.json").write_text(json.dumps(ctx.manifest, indent=1, ensure_ascii=False),
                                                              encoding="utf-8")


def _summary_path(ctx: _Ctx) -> Path:
    return storage.abspath(f"{ctx.base}/analysis_summary.json")


def start_analysis(db: Session, media_id: int, run_id: str) -> list[Segment]:
    """Begin an analysis run: earlier clips of the media are superseded, the requests are planned and
    stored in the progress."""
    from app.p2_preprocess import progress

    ctx = _load_ctx(db, media_id)
    shot_ids = [s.shot_id for s in ctx.shots]
    if shot_ids:
        supersede_clips(db, shot_ids, ctx.instruction.tag)
        db.commit()
    segments = plan_segments(ctx)
    ctx.manifest["analysis_plan"] = [{"index": g.index, "start": g.start, "end": g.end,
                                      "windows": [{"shot": v.order_index, "start": v.start_time, "end": v.end_time,
                                                   **v.window} for v in g.shots]} for g in segments]
    _write_manifest(ctx)
    _summary_path(ctx).write_text(json.dumps({"run_id": run_id, "segments": [], "dropped": [], "excluded": 0,
                                              "included": 0}, indent=1), encoding="utf-8")
    from app.core.llm import budget

    budget.reset_scope(progress.scope(media_id))  # a new run counts from zero
    media = db.get(Media, media_id)
    prog = dict(media.processing_progress or progress.new_run())
    prog.update(run_id=run_id, stage="analysis", cost_usd=0.0, cost_base_usd=0.0, llm_cost=None,
                segments=[{"index": g.index, "start": g.start, "end": g.end, "windows": len(g.shots),
                           "status": "pending", "clips": 0, "cost_usd": 0.0, "attempts": 0, "error": None}
                          for g in segments])
    prog["cost_cap_usd"] = progress.cap_for(media, prog)
    progress.save(db, media, prog)
    return segments


def _segments_from_plan(ctx: _Ctx) -> list[Segment]:
    from app.p3_analysis.segments import ShotView

    by_idx = {s.order_index: s for s in ctx.shots}
    return [Segment(g["index"], g["start"], g["end"],
                    [ShotView(by_idx[w["shot"]].shot_id, w["shot"], w["start"], w["end"],
                              {k: w[k] for k in ("k", "of", "span_start", "span_end", "long")})
                     for w in g["windows"]]) for g in ctx.manifest["analysis_plan"]]


def _drop_segment_clips(db: Session, media_id: int, run_id: str, index: int) -> int:
    """Idempotency: the clips an earlier attempt of the same request wrote are removed before it runs again."""
    ids = [c.clip_id for c in db.scalars(select(Clip).join(Shot).where(Shot.media_id == media_id))
           if (c.analysis_meta or {}).get("run_id") == run_id and (c.analysis_meta or {}).get("segment") == index]
    if ids:
        db.execute(delete(Clip).where(Clip.clip_id.in_(ids)))  # new clips of an unfinished request: unused
        db.commit()
    return len(ids)


def analyze_next_segment(db: Session, media_id: int) -> bool:
    """Run the first unfinished request of the media's run. Returns whether another one is left.
    Every model call of the request runs inside the media's cost scope (app.core.llm.budget): a call
    that would pass the cap is not sent; the request stays pending and CostCapReached is raised."""
    from app.core.llm import budget
    from app.p2_preprocess import progress

    media = db.get(Media, media_id)
    prog = dict(media.processing_progress or {})
    k = progress.next_pending(prog)
    if k is None:
        return False
    cap = prog.get("cost_cap_usd") or progress.cap_for(media, prog)
    ctx = _load_ctx(db, media_id)
    seg = next(g for g in _segments_from_plan(ctx) if g.index == k)
    sp = progress.segment(prog, k)
    sp.update(status="running", attempts=sp.get("attempts", 0) + 1, error=None)
    media.processing_status, media.processing_error = "processing", None
    prog = progress.save(db, media, prog, stage="analysis")
    _drop_segment_clips(db, media_id, prog["run_id"], k)

    try:
        with budget.cost_cap(progress.scope(media_id), cap) as b:
            entry, counts = _analyze_one(db, ctx, seg, prog["run_id"])
    except budget.LLMBudgetExceeded as e:
        db.rollback()
        _drop_segment_clips(db, media_id, prog["run_id"], k)
        media = db.get(Media, media_id)
        prog = dict(media.processing_progress)
        progress.segment(prog, k).update(status="pending", error=None)
        progress.save(db, media, prog, cost_usd=round(progress.spent(media_id), 4))
        raise CostCapReached(f"paused before request {k + 1}/{prog['total']}: {e}; finished requests are kept, "
                             f"resume to continue") from e
    snap = b.snapshot()
    entry["llm_cost"] = {x: snap[x] for x in ("job_spent_usd", "calls", "spent_usd", "cap_usd", "ledger",
                                              "llm_settings_version")}
    _write_manifest(ctx)  # the request's video cut is recorded
    path = _summary_path(ctx)
    summ = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    summ["segments"] = sorted([s for s in summ.get("segments", []) if s.get("index") != k] + [entry],
                              key=lambda s: s["index"])
    summ["dropped"] = [d for d in summ.get("dropped", []) if d.get("segment") != k] + entry.pop("_dropped", [])
    summ["included"] = summ.get("included", 0) + counts["included"]
    summ["excluded"] = summ.get("excluded", 0) + counts["excluded"]
    keep = ("scope", "cap_usd", "spent_usd", "ledger", "llm_settings_version")
    summ["llm_cost"] = {"calls": snap["scope_calls"], **{x: snap[x] for x in keep}}
    path.write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    media = db.get(Media, media_id)
    prog = dict(media.processing_progress)
    sp = progress.segment(prog, k)
    sp.update(status="error" if "errors" in entry else "done", clips=counts["included"] + counts["excluded"],
              cost_usd=round(snap["job_spent_usd"], 4), error="; ".join(entry.get("errors", []))[:500] or None)
    prog = progress.save(db, media, prog, cost_usd=round(snap["spent_usd"], 4), llm_cost=summ["llm_cost"])
    return progress.next_pending(prog) is not None


def finish_analysis(db: Session, media_id: int) -> dict:
    ctx = _load_ctx(db, media_id)
    summ = json.loads(_summary_path(ctx).read_text(encoding="utf-8"))
    if summ.get("segments") and all("provider" not in s for s in summ["segments"]):
        raise LLMError("analysis failed for every segment: "
                       + "; ".join(e for s in summ["segments"] for e in s.get("errors", []))[:800])
    return summ


def analyze_media(db: Session, media_id: int, run_id: str | None = None) -> dict:
    """Inline analysis run (tests, scripts): every request in order, then the summary."""
    from app.p2_preprocess import progress

    _load_ctx(db, media_id)  # rights gate before anything is superseded
    if run_id is None:
        media = db.get(Media, media_id)
        run_id = progress.save(db, media, progress.new_run())["run_id"]
    start_analysis(db, media_id, run_id)
    while analyze_next_segment(db, media_id):
        pass
    return finish_analysis(db, media_id)


def _analyze_one(db: Session, ctx: _Ctx, seg: Segment, run_id: str) -> tuple[dict, dict]:
    """One analysis request: stage A (and B in ensemble mode), clip rules, speech snapping, feature scores,
    the combined quality gate, CLIP and ROLE_SCORE rows. Returns (summary entry, counts)."""
    from app.core.llm import registry
    from app.core.llm.router import NoProviderAvailable, run_task
    from app.p2_preprocess import quality
    from app.p2_preprocess.media_io import extract_frame
    from app.p3_analysis import gates
    from app.p3_analysis import speech as sp

    media, project, base, manifest = ctx.media, ctx.project, ctx.base, ctx.manifest
    brief, category, transcript = ctx.brief, ctx.category, ctx.transcript
    instruction, rounds = ctx.instruction, ctx.rounds
    counts = {"included": 0, "excluded": 0}
    seg_shots = [SegmentShot(s.order_index + 1, s.start_time - seg.start, s.end_time - seg.start) for s in seg.shots]
    entry: dict = {"index": seg.index, "start": seg.start, "end": seg.end, "shots": [x.number for x in seg_shots]}

    def attempt_a(provider: LLMProvider, cfg: dict) -> SegAnswer:
        mode = _input_mode(provider, cfg, seg, media, manifest, base)
        parts = _parts(seg, media, manifest, _context_text(seg, brief, category, transcript, mode), mode)
        data, remaining, used, logs = ask_model(provider, instruction.text, parts, seg_shots,
                                                cfg.get("max_tokens", 16000), rounds)
        return SegAnswer(cfg["provider"], provider.model_id(), data, mode, used, remaining, logs)

    try:
        out_a = run_task(TASK, attempt_a, project_id=project.project_id)  # stage A: chain only
    except NoProviderAvailable as e:
        log.warning("segment %s: %s", seg.index, e)
        entry["errors"] = [f"{a.provider}: {a.kind}: {a.reason[:300]}" for a in e.attempts]
        return entry, counts
    a = out_a.result
    entry.update({"provider": a.provider, "model": a.model, "input_mode": a.input_mode,
                  "correction_rounds": a.correction_rounds, "unresolved_errors": a.unresolved_errors,
                  "llm_logs": a.logs, "route": out_a.trace()})
    answer, model_version = a.data, a.model

    v = validate_answer(answer, seg_shots)
    good = [i for i in range(len(answer["clips"])) if i not in v.bad_clips]
    ens: dict | None = None
    rt = registry.resolve_task(TASK, project.project_id)
    if rt.mode == "ensemble" and rt.members and good:
        fixed = [answer["clips"][i] for i in good]
        own = {"clips": [{"index": k, "indicators": c["indicators"], "hook_types": c["hook_types"]}
                         for k, c in enumerate(fixed)]}
        b_schema = clip_indicators_schema()

        def attempt_b(provider: LLMProvider, cfg: dict) -> SegAnswer:
            if cfg["provider"] == a.provider:  # the stage-A provider already answered these questions
                return SegAnswer(a.provider, a.model, own, a.input_mode, 0, [], [], reused=True)
            mode = _input_mode(provider, cfg, seg, media, manifest, base)
            text = _context_text(seg, brief, category, transcript, mode) + "\n" + _fixed_clips_text(fixed)
            data, remaining, used, logs = ask_validated(
                provider, system=instruction.text, parts=_parts(seg, media, manifest, text, mode),
                schema=b_schema, task=TASK, validate=lambda d: validate_indicator_answer(d, len(fixed)),
                correction=lambda errs: correction_message(errs).replace("(all clips)", "(every clip index)"),
                max_tokens=cfg.get("max_tokens", 16000), rounds=rounds)
            return SegAnswer(cfg["provider"], provider.model_id(), data, mode, used, remaining, logs)

        def combine_b(answers: dict[str, SegAnswer], n=len(fixed)) -> tuple[dict, dict]:
            merged, info = merge_indicator_answers({p: s.data["clips"] for p, s in answers.items()}, n,
                                                   {p: s.input_mode for p, s in answers.items()})
            return {"clips": merged, "merge": info}, {"disagreements": len(info["disagreements"])}

        try:
            out_b = run_task(TASK, attempt_b, combine_b, project_id=project.project_id)
        except NoProviderAvailable as e:  # stage A's answers stay; recorded as degraded
            out_b = None
            ens = {"mode": "ensemble", "degraded": True, "note": f"stage B failed: {str(e)[:300]}"}
        if out_b is not None:
            res = out_b.result
            if isinstance(res, SegAnswer):  # one member left: its answer is used as is
                merged_clips, merge_info = res.data["clips"], None
            else:
                merged_clips, merge_info = res["clips"], res["merge"]
            members = {p: s for p, s in out_b.members.items()} if out_b.members else (
                {res.provider: res} if isinstance(res, SegAnswer) else {})
            for k, i in enumerate(good):
                m = next(c for c in merged_clips if c["index"] == k)
                answer["clips"][i]["indicators"] = m["indicators"]
                answer["clips"][i]["hook_types"] = m["hook_types"]
            model_version = out_b.model_version
            ens = {"mode": "ensemble", "degraded": out_b.degraded, "model_version": out_b.model_version,
                   "route": out_b.trace(), "merge": merge_info,
                   "members": {p: s.meta() for p, s in members.items()},
                   "member_answers": {p: s.data["clips"] for p, s in members.items()},
                   "good_clip_index": good}
        entry["ensemble"] = {k: v for k, v in ens.items() if k not in ("member_answers", "good_clip_index")}

    dropped_out: list[dict] = []
    cands = []
    for i, c in enumerate(answer["clips"]):
        if i in v.bad_clips:
            dropped_out.append({"segment": seg.index, "clip": c.get("description"),
                                "reason": "; ".join(v.bad_clips[i])})
            continue
        cands.append(Candidate(c["shot"], c["start_sec"] + seg.start, c["end_sec"] + seg.start,
                               {**c, "_answer_index": i}))
    bounds = {s.order_index + 1: (s.start_time, s.end_time) for s in seg.shots}  # window bounds
    kept, dropped = apply_clip_rules(cands, bounds)
    dropped_out += [{"segment": seg.index, "shot": c.shot_number, "start": c.start, "end": c.end, "reason": reason}
                    for c, reason in dropped]
    entry["_dropped"] = dropped_out
    fcfg = load_settings("feature_scoring")
    pcfg = load_settings("preprocess")
    scfg = pcfg.get("speech")
    dur = load_settings("clip_rules").get("duration")
    versions = {n: load_settings(n).version for n in ("feature_scoring", "clip_rules", "clip_tags")}
    versions.update({n: load_settings(n).version for n in ("preprocess", quality.SETTINGS)})
    view_by_num = {s.order_index + 1: s for s in seg.shots}
    for c in kept:
        p = c.payload
        view = view_by_num[c.shot_number]
        # an edge inside a spoken sentence moves to the nearest sentence boundary inside the window
        speech_info = None
        voiced = transcript.get("speech") or []
        if ctx.words or voiced:
            near = [w for w in ctx.words if w["end"] > view.start_time - scfg["snap_max_sec"]
                    and w["start"] < view.end_time + scfg["snap_max_sec"]]
            ns, ne, snap = sp.snap_clip(c.start, c.end, view.start_time, view.end_time, near, scfg, dur, voiced)
            if snap["snapped"]:
                c.notes += snap["snapped"]
                c.start, c.end = ns, ne
            speech_info = {**sp.speech_meta(c.start, c.end, near, scfg), "language": transcript.get("language"),
                           "cut_mid_sentence": snap["cut_mid_sentence"], "rules": f"preprocess@{pcfg.version}"}
        fr = feature_scores(p["indicators"], fcfg)
        scores = {f: r.score for f, r in fr.items()}
        model_ok, model_reason = quality_gate(scores, fcfg)  # §3.3.2, the model half
        q = quality.window_quality(ctx.meas, c.start, c.end) if ctx.meas.get("bins") else None
        code_ok, code_reason = quality.code_gate(q, ctx.rejects, c.start, c.end) if q else (True, None)
        del model_ok, code_ok  # the decision is gates.decide (model, code, third-party check, excluded spans)
        rationales = {f: {"text": r["text"], "at_sec": round(min(max(r["at_sec"] + seg.start, c.start), c.end), 2)}
                      for f, r in p["rationales"].items()}
        meta = {"instruction": instruction.tag, "rules": versions, "provider": entry["provider"],
                "input_mode": entry["input_mode"], "segment": seg.index, "run_id": run_id,
                # the screen-content check belongs to this run (finish job): fail closed until it answers
                "screen_required": f"{gates.SETTINGS}@{load_settings(gates.SETTINGS).version}",
                "correction_rounds": entry["correction_rounds"], "llm_logs": entry["llm_logs"],
                "rule_notes": c.notes,
                "quality_gate": {"model": model_reason, "code": code_reason},
                "source_window": {"shot": view.order_index, "start": view.start_time, "end": view.end_time,
                                  **view.window},
                "route": {k: entry["route"][k] for k in ("mode", "degraded", "selection_source",
                                                          "llm_settings_version") if k in entry["route"]}}
        if q is not None:
            # the source resolution travels with the measurements (render chooses upscaling from it)
            meta["quality"] = {**q, "source_resolution": media.resolution}
            meta["measures"] = dict(meta["quality"])  # clip_motion adds the motion measurements in the finish job
        if speech_info is not None:
            meta["speech"] = speech_info
        if ens is not None:
            k = ens.get("good_clip_index", []).index(p["_answer_index"]) if "good_clip_index" in ens else None
            meta["ensemble"] = {
                "degraded": ens.get("degraded"), "model_version": ens.get("model_version"),
                "rule": (ens.get("merge") or {}).get("rule"), "note": ens.get("note"),
                "members": ens.get("members"),
                "answers": {pr: next((x for x in cl if x["index"] == k), None)
                            for pr, cl in ens.get("member_answers", {}).items()} if k is not None else {},
                "disagreements": [d.split(".", 1)[1] for d in (ens.get("merge") or {}).get("disagreements", [])
                                  if k is not None and d.split(".", 1)[0] == str(k)],
                "consistency_notes": ((ens.get("merge") or {}).get("consistency_notes") or {}).get(k, []),
            }
        # the screen-content check runs in the finish job; until then the clip is excluded (fail closed)
        included, _, meta = gates.decide(meta, model_reason, c.start, c.end, media.exclusions)
        clip = Clip(shot_id=ctx.shot_by_num[c.shot_number].shot_id, start_time=c.start, end_time=c.end,
                    description=p["description"], tags=p["tags"], indicator_responses=p["indicators"],
                    rationales=rationales, hook_types=p["hook_types"], feature_scores=scores,
                    library_status="included" if included else "excluded", model_version=model_version,
                    analysis_meta=meta)
        db.add(clip)
        db.flush()
        score_clip_roles(db, clip, ctx.roles)
        thumb = f"{base}/thumbs/clip_{clip.clip_id}.jpg"
        try:
            extract_frame(storage.abspath(media.proxy_path), (c.start + c.end) / 2, storage.abspath(thumb), 320)
        except Exception as e:  # thumbnails are cosmetic
            log.warning("thumbnail failed for clip %s: %s", clip.clip_id, e)
        counts["included" if included else "excluded"] += 1
    db.commit()
    return entry, counts


def rank_long_shot_clips(db: Session, media_id: int) -> int:
    """Inside each long shot (a usable span split into windows) code orders the active clips, best first:
    included before excluded, fewer quality warnings (footage_quality soft flags), the stronger measured action
    peak (clip_motion), the sharper picture; lexicographic, no weights. The model's clip bounds are the anchor;
    code only orders them. Stored as analysis_meta["source_window"]["rank_in_shot"] / ["clips_in_shot"]."""
    clips = [c for c in db.scalars(select(Clip).join(Shot).where(Shot.media_id == media_id))
             if not is_superseded(c) and ((c.analysis_meta or {}).get("source_window") or {}).get("long")]
    by_span: dict[tuple, list[Clip]] = {}
    for c in clips:
        w = c.analysis_meta["source_window"]
        by_span.setdefault((w["shot"], w["span_start"]), []).append(c)

    def key(c: Clip) -> tuple:
        m = c.analysis_meta
        q = m.get("quality") or {}
        peak = (m.get("measures") or {}).get("action_peak_value") or 0.0
        return (c.library_status != "included", len(q.get("flags") or []), -peak,
                -(q.get("sharp_rel_median") or 0.0), c.start_time)

    for group in by_span.values():
        for r, c in enumerate(sorted(group, key=key), start=1):
            meta = dict(c.analysis_meta)
            meta["source_window"] = {**meta["source_window"], "rank_in_shot": r, "clips_in_shot": len(group)}
            c.analysis_meta = meta
    db.commit()
    return len(clips)
