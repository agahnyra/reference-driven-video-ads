"""Product-state and product-visibility observation of clips (naturalness check N-10 and the creative-review rules
for an understandable ad).

The model only observes (config/instructions/clip_state.md). Per already-marked clip it answers:

- the state questions of the project's question set (clip_state.json question_sets / project_sets), each at the
  clip's start and end with a fixed answer (yes / no / unclear);
- the whole-clip indicator questions (clip_state.json indicators): product_identifiable (yes / partly / no),
  hand_occludes_product (yes / no), view_angle (front / side / top / back / mixed / not_in_view) and
  product_facing_viewer (yes / partly / no). The questions name the product unit (clip_state.json product_unit; for a
  phone holder, the holder together with a mounted phone) and its front (product_front). A hand on top of the
  product counts by what it hides;
- hand_occludes_product and product_facing_viewer are answered per listed moment (sample_moments, about one a
  second). Code sets hand_occludes_product to yes when the yes share reaches hand_share_min; product_facing_viewer
  takes the answer at the last moment (the clip's end), and the moments let a reader judge any sub-window (render
  N-13, the planning closing slot). The model observes moments; code judges the clip;
- features_visible: which of the project's verified facts (PROJECT.facts) the clip visibly demonstrates, a
  multi-select by fact number;

each with one or two moments and a short reason. Code validates the answer (errors are sent back at most twice,
T3.5) and maps it to tags on ``CLIP.tags``:

- ``tags[state tag]`` = ``yes`` / ``no`` when the state holds through the clip; ``change_value`` (``no_to_yes``)
  when it changes inside the clip; no key when either end is unclear. Render (``transition_vocabulary.state_tags``),
  QA (``n10.state_order``) and the planning gate G7 read these (e.g. ``phone_mounted``).
- ``tags["product_in_use"]``: the value of the set's in-use tag (clip_state.json in_use_tag; for a phone holder
  phone_mounted), so every product has the same "the product is doing its job" key.
- ``tags[indicator]`` = the indicator answer; ``tags["features_visible"]`` = the demonstrated facts' texts, exactly
  as in PROJECT.facts (copy may claim a feature only when a clip shows it).
- ``CLIP.analysis_meta["clip_state"]`` keeps the full answer: {question_set, states, indicators, features_visible,
  state_tags, instruction, rules, model_version, ...}, moments in seconds from the clip start (R8).

Nothing is excluded or scored here. The pass runs through the clip-analysis provider chain (settings route_task) with
its own instruction, so clip_analysis.md and llm.json stay unchanged (RQ1 lock, Ç-33).

The ingest runs the pass after the clip analysis (p2_preprocess.jobs.finish_media, preprocess.json clip_state_pass):
only clips without an answer of the current rules are asked, and only when the cost estimate (``pending`` seconds x
the measured rate) is within the pass's cap; otherwise it stops with a visible status
(MEDIA.processing_progress["clip_state"]).
"""
from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.llm.base import LLMProvider, TextPart
from app.core.rules import Settings, load_instruction, load_settings
from app.models import Clip
from app.p3_analysis.members import MemberAnswer, ask_validated
from app.p3_analysis.overlay import bad_clip_indices

log = logging.getLogger(__name__)
TASK = "clip_state"
IN_USE = "product_in_use"
FEATURES = "features_visible"


# ----------------------------------------------------------------------------- pure
def question_set(project_id: int | None, cfg: Settings | None = None) -> tuple[str, list[dict]]:
    """(set name, [{tag, question}]) for a project: its project_sets entry, else the default set."""
    cfg = cfg or load_settings(TASK)
    name = (cfg.get("project_sets") or {}).get(str(project_id), "default")
    return name, list(cfg.get("question_sets")[name])


def state_schema(questions: list[dict], cfg: Settings | None = None, facts: list[str] | None = None) -> dict:
    cfg = cfg or load_settings(TASK)
    opts = cfg.get("options")
    answer = {"type": "object", "additionalProperties": False, "required": ["at_start", "at_end", "at_sec", "reason"],
              "properties": {"at_start": {"type": "string", "enum": opts}, "at_end": {"type": "string", "enum": opts},
                             "at_sec": {"type": "array", "items": {"type": "number"}},
                             "reason": {"type": "string"}}}
    tags = [q["tag"] for q in questions]
    props: dict = {"index": {"type": "integer"},
                   "states": {"type": "object", "additionalProperties": False, "required": tags,
                              "properties": {t: answer for t in tags}}}
    inds = cfg.get("indicators")
    def ind_schema(i: dict) -> dict:
        if i.get("sampled"):  # one fixed answer per listed moment; code derives the value
            return {"type": "object", "additionalProperties": False, "required": ["moments", "reason"],
                    "properties": {"moments": {"type": "array", "items": {"type": "string", "enum": i["options"]}},
                                   "reason": {"type": "string"}}}
        return {"type": "object", "additionalProperties": False, "required": ["value", "at_sec", "reason"],
                "properties": {"value": {"type": "string", "enum": i["options"]},
                               "at_sec": {"type": "array", "items": {"type": "number"}},
                               "reason": {"type": "string"}}}

    props["indicators"] = {"type": "object", "additionalProperties": False, "required": [i["tag"] for i in inds],
                           "properties": {i["tag"]: ind_schema(i) for i in inds}}
    if facts:
        props[FEATURES] = {"type": "object", "additionalProperties": False, "required": ["facts", "at_sec", "reason"],
                           "properties": {"facts": {"type": "array", "items": {"type": "integer"}},
                                          "at_sec": {"type": "array", "items": {"type": "number"}},
                                          "reason": {"type": "string"}}}
    item = {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}
    return {"type": "object", "additionalProperties": False, "required": ["clips"],
            "properties": {"clips": {"type": "array", "items": item}}}


def validate_states(data: dict, windows: list[tuple[float, float]], questions: list[dict],
                    cfg: Settings | None = None, facts: list[str] | None = None) -> list[str]:
    """Semantic errors (sent back to the model). ``windows[k]`` is clip k's (start, end) in segment seconds."""
    cfg = cfg or load_settings(TASK)
    tol, max_m, unclear = cfg.get("time_tolerance_sec"), cfg.get("max_moments"), cfg.get("options")[-1]
    max_f = cfg.get("max_feature_moments")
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

        def outside(name: str, ts: list[float], k=k, s=s, e=e) -> list[str]:
            return [f"clip {k}: {name} at_sec {x} lies outside the clip ({s:.2f}-{e:.2f} s, segment seconds)"
                    for x in ts if not s - tol <= x <= e + tol]

        for q in questions:
            t = q["tag"]
            a = (c.get("states") or {}).get(t)
            if a is None:
                errs.append(f"clip {k}: {t} is missing (answer every listed tag)")
                continue
            both_unclear = a["at_start"] == unclear and a["at_end"] == unclear
            changes = unclear not in (a["at_start"], a["at_end"]) and a["at_start"] != a["at_end"]
            if both_unclear and a["at_sec"]:
                errs.append(f"clip {k}: {t} is '{unclear}' at start and end but at_sec is given (give an empty list)")
            if not both_unclear and not a["at_sec"]:
                errs.append(f"clip {k}: {t} has no at_sec (give the moment where the state is visible)")
            if changes and len(a["at_sec"]) < 2:
                errs.append(f"clip {k}: {t} changes from '{a['at_start']}' to '{a['at_end']}' but has "
                            f"{len(a['at_sec'])} at_sec (give one moment before and one after the change)")
            if len(a["at_sec"]) > max_m:
                errs.append(f"clip {k}: {t} has {len(a['at_sec'])} at_sec (give at most {max_m})")
            errs += outside(t, a["at_sec"])
        for i in cfg.get("indicators"):
            a = (c.get("indicators") or {}).get(i["tag"])
            if a is None:
                errs.append(f"clip {k}: {i['tag']} is missing (answer every indicator)")
                continue
            if i.get("sampled"):
                n = len(sample_moments(s, e, cfg))
                if len(a["moments"]) != n:
                    errs.append(f"clip {k}: {i['tag']} has {len(a['moments'])} moment answers (give exactly {n}, "
                                f"one per listed moment, in order)")
                continue
            if not 1 <= len(a["at_sec"]) <= max_m:
                errs.append(f"clip {k}: {i['tag']} has {len(a['at_sec'])} at_sec (give 1-{max_m} moments you "
                            f"looked at)")
            errs += outside(i["tag"], a["at_sec"])
        if facts:
            f = c.get(FEATURES)
            if f is None:
                errs.append(f"clip {k}: {FEATURES} is missing (give an empty facts list when none is shown)")
                continue
            bad = [n for n in f["facts"] if not 1 <= n <= len(facts)]
            if bad:
                errs.append(f"clip {k}: {FEATURES} has no such fact number {bad} (valid: 1-{len(facts)})")
            if len(set(f["facts"])) != len(f["facts"]):
                errs.append(f"clip {k}: {FEATURES} lists a fact twice")
            if f["facts"] and not 1 <= len(f["at_sec"]) <= max_f:
                errs.append(f"clip {k}: {FEATURES} has {len(f['at_sec'])} at_sec (give 1-{max_f})")
            if not f["facts"] and f["at_sec"]:
                errs.append(f"clip {k}: {FEATURES} lists no fact but at_sec is given (give an empty list)")
            errs += outside(FEATURES, f["at_sec"])
    return errs


def state_tag(at_start: str, at_end: str, cfg: Settings | None = None) -> str | None:
    """The tag value: the state when it holds through the clip, change_value when it changes, None when either end
    is unclear."""
    cfg = cfg or load_settings(TASK)
    unclear = cfg.get("options")[-1]
    if unclear in (at_start, at_end):
        return None
    return at_start if at_start == at_end else cfg.get("change_value").format(start=at_start, end=at_end)


def sample_moments(start: float, end: float, cfg: Settings | None = None) -> list[float]:
    """The moments a sampled indicator is answered at: about one per hand_sample_sec (at least 2, at most
    hand_max_samples), each in the middle of an equal part of the clip; same unit as start and end."""
    cfg = cfg or load_settings(TASK)
    dur = max(end - start, 0.0)
    n = min(max(round(dur / cfg.get("hand_sample_sec")), 2), cfg.get("hand_max_samples"))
    return [round(start + (j + 0.5) * dur / n, 2) for j in range(n)]


def sampled_value(a: dict, start: float, end: float, cfg: Settings | None = None,
                  options: tuple[str, ...] = ("yes", "no"), aggregate: str = "share") -> dict:
    """The indicator value from the per-moment answers (moments in clip seconds; at_sec = the moments answered with
    the first option). ``share`` (hand_occludes_product): the first option when its share of the moments reaches
    hand_share_min, else the second. ``last`` (product_facing_viewer): the answer at the last moment, so the clip
    tag describes the clip's end while a reader of a sub-window uses the moments."""
    cfg = cfg or load_settings(TASK)
    ts = sample_moments(start, end, cfg)
    first = [t for t, v in zip(ts, a["moments"], strict=True) if v == options[0]]
    share = round(len(first) / len(ts), 3) if ts else 0.0
    if aggregate == "last":
        value, rule = a["moments"][-1], "the answer at the last moment"
    else:
        value = options[0] if share >= cfg.get("hand_share_min") - 1e-9 else options[1]
        rule = f"{options[0]} when share >= {cfg.get('hand_share_min')}"
    return {"value": value, "share": share,
            "moments": [{"t": round(t - start, 2), "value": v} for t, v in zip(ts, a["moments"], strict=True)],
            "at_sec": [round(t - start, 2) for t in first], "reason": a["reason"], "rule": rule}


def clip_record(ans: dict, start: float, end: float, questions: list[dict], cfg: Settings | None = None,
                set_name: str = "default", facts: list[str] | None = None) -> dict:
    """One clip's answer, moments in clip seconds (0 = clip start, clamped to the clip), and its tags."""
    cfg = cfg or load_settings(TASK)
    dur = max(end - start, 0.0)

    def rel(ts: list[float]) -> list[float]:
        return sorted({round(min(max(x - start, 0.0), dur), 2) for x in ts})

    states, tags = {}, {}
    for q in questions:
        a = ans["states"][q["tag"]]
        states[q["tag"]] = {"at_start": a["at_start"], "at_end": a["at_end"], "reason": a["reason"],
                            "at_sec": rel(a["at_sec"])}
        v = state_tag(a["at_start"], a["at_end"], cfg)
        if v is not None:
            tags[q["tag"]] = v
    use = (cfg.get("in_use_tag") or {}).get(set_name)
    if use and use != IN_USE and use in tags:
        tags[IN_USE] = tags[use]
    rec: dict = {"states": states}
    if "indicators" in ans:
        sampled = {i["tag"]: i for i in cfg.get("indicators") if i.get("sampled")}
        rec["indicators"] = {}
        for t, a in ans["indicators"].items():
            if t in sampled:
                rec["indicators"][t] = sampled_value(a, start, end, cfg, tuple(sampled[t]["options"]),
                                                     sampled[t].get("aggregate", "share"))
            else:
                rec["indicators"][t] = {"value": a["value"], "at_sec": rel(a["at_sec"]), "reason": a["reason"]}
            tags[t] = rec["indicators"][t]["value"]
    if facts and FEATURES in ans:
        nums = sorted(set(ans[FEATURES]["facts"]))
        rec[FEATURES] = {"facts": [facts[n - 1] for n in nums], "fact_numbers": nums,
                         "at_sec": rel(ans[FEATURES]["at_sec"]), "reason": ans[FEATURES]["reason"]}
        tags[FEATURES] = rec[FEATURES]["facts"]
    rec["state_tags"] = tags
    return rec


def managed_keys(questions: list[dict], cfg: Settings | None = None) -> set[str]:
    """The CLIP.tags keys this pass owns (replaced on every answer)."""
    cfg = cfg or load_settings(TASK)
    return {q["tag"] for q in questions} | {i["tag"] for i in cfg.get("indicators")} | {IN_USE, FEATURES}


def apply_tags(tags: dict | None, questions: list[dict], state_tags: dict, cfg: Settings | None = None) -> dict:
    """CLIP.tags with this pass's keys replaced: an earlier value of a tag that is now unclear is removed."""
    owned = managed_keys(questions, cfg)
    out = {k: v for k, v in (tags or {}).items() if k not in owned}
    out.update(state_tags)
    return out


def is_current(meta: dict, cfg: Settings) -> bool:
    """A valid answer of the current rules (a version bump asks every clip again)."""
    cs = meta.get("clip_state") or {}
    return isinstance(cs.get("states"), dict) and cs.get("rules") == f"{TASK}@{cfg.version}"


def indicator_question(ind: dict, set_name: str, cfg: Settings | None = None) -> str:
    """The indicator question with the set's product unit (clip_state.json product_unit) and front (product_front)."""
    cfg = cfg or load_settings(TASK)
    units, fronts = cfg.get("product_unit") or {}, cfg.get("product_front") or {}
    return ind["question"].format(unit=units.get(set_name, units.get("default", "the advertised product")),
                                  front=fronts.get(set_name, fronts.get("default", "its main face")))


def request_text(questions: list[dict], clips: list[tuple[int, float, float, str]], cfg: Settings | None = None,
                 facts: list[str] | None = None, set_name: str = "default") -> str:
    """``clips``: (shot number, start, end in segment seconds, description) in index order."""
    cfg = cfg or load_settings(TASK)
    lines = ["State questions (answer every one for every clip, under its tag, at the clip's start and end):"]
    lines += [f"  {q['tag']}: {q['question']}" for q in questions]
    lines += ["Indicator questions (answer every one for every clip, for the whole clip):"]
    lines += [f"  {i['tag']} ({' / '.join(i['options'])}): {indicator_question(i, set_name, cfg)}"
              for i in cfg.get("indicators")]
    if facts:
        lines += [f"Product facts ({FEATURES}: {cfg.get('features_question')}):"]
        lines += [f"  {n}. {f}" for n, f in enumerate(facts, 1)]
    lines += ["Clips to check (already marked; answer by index):"]
    sampled = [i["tag"] for i in cfg.get("indicators") if i.get("sampled")]
    for k, (n, s, e, d) in enumerate(clips):
        lines.append(f"  clip {k}: shot {n}, {s:.2f}-{e:.2f} s: {d}")
        if sampled:
            lines.append(f"    moments for {', '.join(sampled)}: "
                         + ", ".join(f"{t:.2f}" for t in sample_moments(s, e, cfg)))
    return "\n".join(lines)


def estimate_usd(seconds: float, rate_per_minute: float) -> float:
    """Cost estimate of a pass: the seconds of footage its requests send (each request sends its whole analysis
    segment) times the measured rate (preprocess.json clip_state_pass)."""
    return round(max(0.0, seconds) / 60.0 * rate_per_minute, 4)


# ----------------------------------------------------------------------------- database
def _requests(db: Session, ctx, cfg: Settings, only_missing: bool = True,
              clip_ids: list[int] | None = None) -> list[tuple]:
    """The requests a pass sends: [(segment, its clips to ask)], segments without a clip to ask left out."""
    from app.p3_analysis.pipeline import _segments_from_plan, is_superseded, make_segments

    if ctx.manifest.get("analysis_plan"):
        segs = _segments_from_plan(ctx)
    else:
        seg_cfg = load_settings("preprocess").get("analysis_segment")
        segs = make_segments(ctx.shots, seg_cfg["max_sec"], seg_cfg["max_shots"])
    out = []
    for seg in segs:
        shot_ids = [s.shot_id for s in seg.shots]
        clips = [c for c in db.scalars(select(Clip).where(Clip.shot_id.in_(shot_ids))
                                       .order_by(Clip.start_time, Clip.clip_id))
                 if not is_superseded(c) and seg.start - 1e-3 <= c.start_time and c.end_time <= seg.end + 1e-3]
        if clip_ids is not None:
            clips = [c for c in clips if c.clip_id in set(clip_ids)]
        elif only_missing:
            clips = [c for c in clips if not is_current(c.analysis_meta or {}, cfg)]
        if clips:
            out.append((seg, clips))
    return out


def pending(db: Session, media_id: int, only_missing: bool = True) -> dict:
    """What a pass would ask, without asking: {requests, clips, seconds} (the cost estimate's input). Raises
    PermissionError when the media's usage rights are not approved (UC03)."""
    from app.p3_analysis.pipeline import _load_ctx

    reqs = _requests(db, _load_ctx(db, media_id), load_settings(TASK), only_missing)
    return {"requests": len(reqs), "clips": sum(len(c) for _, c in reqs),
            "seconds": round(sum(seg.end - seg.start for seg, _ in reqs), 3)}


def observe_media_states(db: Session, media_id: int, only_missing: bool = True,
                         clip_ids: list[int] | None = None) -> dict:
    """Ask the model the state and indicator questions about every active clip of one media (one request per
    analysis segment) and write the tags. A clip with an earlier valid answer of the current rules is skipped when
    ``only_missing``; ``clip_ids`` asks only those clips (a targeted re-answer after a rules change; the other clips
    keep their answer and its rules version, R8). A failed request leaves its clips untagged (nothing is gated on
    the tags)."""
    from app.core.llm.router import NoProviderAvailable, run_task
    from app.p3_analysis.pipeline import _context_text, _input_mode, _load_ctx, _parts

    cfg = load_settings(TASK)
    ctx = _load_ctx(db, media_id)  # rights gate (UC03)
    media, manifest, base = ctx.media, ctx.manifest, ctx.base
    instruction = load_instruction(TASK)
    set_name, questions = question_set(ctx.project.project_id, cfg)
    facts = [str(f) for f in (ctx.project.facts or []) if str(f).strip()]
    schema = state_schema(questions, cfg, facts)
    summary: dict = {"question_set": set_name, "facts": len(facts), "segments": 0, "observed": 0, "skipped": [],
                     "errors": []}
    for seg, clips in _requests(db, ctx, cfg, only_missing, clip_ids):
        num = {s.shot_id: s.order_index + 1 for s in seg.shots}
        windows = [(c.start_time - seg.start, c.end_time - seg.start) for c in clips]
        listed = request_text(questions, [(num[c.shot_id], s, e, c.description or "")
                                          for c, (s, e) in zip(clips, windows, strict=True)], cfg, facts,
                              set_name)

        def attempt(provider: LLMProvider, pcfg: dict, seg=seg, windows=windows, listed=listed) -> MemberAnswer:
            mode = _input_mode(provider, pcfg, seg, media, manifest, base)
            parts = _parts(seg, media, manifest, _context_text(seg, ctx.brief, ctx.category, ctx.transcript, mode),
                           mode)
            parts.append(TextPart(listed))
            data, remaining, used, logs = ask_validated(
                provider, system=instruction.text, parts=parts, schema=schema, task=TASK,
                validate=lambda d: validate_states(d, windows, questions, cfg, facts),
                correction=lambda errs: "Your answer has these errors; return the corrected full JSON:\n- "
                                        + "\n- ".join(errs),
                max_tokens=pcfg.get("max_tokens", 16000), rounds=ctx.rounds)
            return MemberAnswer(pcfg["provider"], provider.model_id(), data, mode, used, remaining, logs)

        summary["segments"] += 1
        try:
            out = run_task(cfg.get("route_task"), attempt, project_id=ctx.project.project_id)  # chain only
        except NoProviderAvailable as e:
            log.warning("state observation segment %s of media %s: %s", seg.index, media_id, e)
            summary["errors"].append({"segment": seg.index, "error": str(e)[:500]})
            continue
        a: MemberAnswer = out.result
        bad = bad_clip_indices(a.unresolved_errors)
        by_index = {c["index"]: c for c in a.data["clips"]}
        trace = out.trace()
        for k, clip in enumerate(clips):
            meta = dict(clip.analysis_meta or {})
            if k in bad or k not in by_index:
                left = [x for x in a.unresolved_errors if x.startswith(f"clip {k}:")] or ["no answer"]
                meta["clip_state"] = {"states": None, "error": "; ".join(left)[:300], "instruction": instruction.tag}
                clip.tags = apply_tags(clip.tags, questions, {}, cfg)
                summary["skipped"].append({"clip_id": clip.clip_id, "errors": left})
            else:
                rec = clip_record(by_index[k], *windows[k], questions, cfg, set_name, facts)
                meta["clip_state"] = {
                    "question_set": set_name, "instruction": instruction.tag, "rules": f"{TASK}@{cfg.version}",
                    "model_version": a.model_version, "provider": a.provider, "input_mode": a.input_mode,
                    "correction_rounds": a.correction_rounds, "llm_logs": a.logs, "segment": seg.index,
                    "route": {x: trace[x] for x in ("task", "degraded", "selection_source", "llm_settings_version")},
                    **rec}
                clip.tags = apply_tags(clip.tags, questions, rec["state_tags"], cfg)
                summary["observed"] += 1
            clip.analysis_meta = meta
        db.commit()
    return summary
