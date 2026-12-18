"""Final-video quality review (UC13 extension; F1x design §3).

The models observe the rendered creative and answer fixed-choice questions about an opening window,
a closing window and the whole video. Code merges the members' answers, computes T3.3 feature scores
and T3.4 role scores (hook on the opening, closing on the closing window), measures duration, audio
and the dark lead-in, and turns everything into 'ok' / 'warning' checks. The review is advisory: it
never changes a plan or a render and is not an RQ2 measure. It is stored next to the edit report.
"""
from __future__ import annotations

import json
import logging
import time
import traceback
from pathlib import Path

from sqlalchemy.orm import Session

from app.core import storage
from app.core.llm.base import ImagePart, LLMProvider, Part, TextPart, VideoPart
from app.core.rules import load_instruction, load_settings
from app.models import Brief, Category, Creative, Project
from app.p3_analysis.members import MemberAnswer, abstain_keyframe_votes, ask_validated, indicator_conservative_orders
from app.p3_analysis.scoring import FEATURES, RULES, FeatureResult, quality_gate, role_score

log = logging.getLogger(__name__)
TASK = "final_video_review"  # llm.json task (provider chain / ensemble) and instruction name
SETTINGS = "final_video_review"
GROUPS = ("opening", "closing", "technical", "text", "cta", "pacing", "hook_angle", "beats", "end_card",
          "comprehension", "integrity")  # comprehension: N-13 cold-viewer check; integrity: PQ-18
WINDOWS = ("opening", "closing", "whole", "structure")  # answer groups; structure: PQ-2/PQ-4/PQ-10


# ----------------------------------------------------------------------------- questions and schema
def role_features(role: str) -> list[str]:
    """Features weighted for a role in T3.4, plus brand visibility (its weight depends on the goal)."""
    w = load_settings("role_weights").get("weights")[role]
    feats = {f for f in w if f != "scale_fit"} | {"brand_visibility"}
    return [f for f in FEATURES if f in feats]


def _indicator_options(features: list[str]) -> dict[str, list[str]]:
    ind = load_settings("feature_scoring").get("indicators")
    return {k: v["options"] for k, v in ind.items()
            if any(f.strip() in features for f in v["feature"].split(","))}  # shared: "attention, human_presence"


def question_sets() -> dict[str, dict[str, list[str]]]:
    """Flat question -> options per window (`scale` and `hook.<type>` included)."""
    cfg = load_settings(SETTINGS)
    tags = load_settings("clip_tags")
    roles = cfg.get("window_roles")
    out: dict[str, dict[str, list[str]]] = {}
    for win in ("opening", "closing"):
        q = {"scale": list(tags.get("scale"))}
        q.update(_indicator_options(role_features(roles[win])))
        if win == "opening":
            q.update({f"hook.{h}": ["yes", "no"] for h in tags.get("hook_types")})
        out[win] = q
    whole = _indicator_options(["technical_quality"])
    whole.update({k: v["options"] for k, v in cfg.get("output_questions").items()})
    out["whole"] = whole
    out["structure"] = {k: v["options"] for k, v in cfg.get("structure_questions").items()}
    return out


def flat_options() -> dict[str, list[str]]:
    return {f"{w}.{q}": opts for w, qs in question_sets().items() for q, opts in qs.items()}


def review_schema() -> dict:
    def obj(props: dict) -> dict:
        return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}

    def enum(opts: list[str]) -> dict:
        return {"type": "string", "enum": opts}

    qs = question_sets()
    win: dict = {}
    for w, q in qs.items():
        props: dict = {}
        if "scale" in q:
            props["scale"] = enum(q["scale"])
        props["indicators"] = obj({k: enum(v) for k, v in q.items() if k != "scale" and not k.startswith("hook.")})
        hooks = {k[5:]: enum(v) for k, v in q.items() if k.startswith("hook.")}
        if hooks:
            props["hook_types"] = obj(hooks)
        win[w] = obj(props)
    rationale = obj({"text": {"type": "string"}, "at_sec": {"type": "number"}})
    return obj({**win, "rationales": obj(dict.fromkeys(GROUPS, rationale))})


def flatten(data: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    for w in WINDOWS:
        d = data.get(w, {})
        if "scale" in d:
            out[f"{w}.scale"] = d["scale"]
        out.update({f"{w}.{k}": v for k, v in d.get("indicators", {}).items()})
        out.update({f"{w}.hook.{k}": v for k, v in d.get("hook_types", {}).items()})
    return out


def window_answers(flat: dict[str, str], window: str) -> dict[str, str]:
    p = f"{window}."
    return {k[len(p):]: v for k, v in flat.items() if k.startswith(p)}


def validate_review(data: dict, duration: float) -> list[str]:
    """Semantic errors returned to the model (the schema is checked before)."""
    errs: list[str] = []
    for g, r in data["rationales"].items():
        if not -0.01 <= r["at_sec"] <= duration + 0.5:
            errs.append(f"rationales.{g}.at_sec {r['at_sec']} is outside the video (0-{duration:.2f} s)")
    st = data.get("structure", {}).get("indicators", {})
    if st.get("hook_text_visible") == "no" and any(v == "yes" for k, v in st.items() if k.startswith("hook_")
                                                     and k != "hook_text_visible"):
        errs.append("every other hook_ answer must be 'no' when hook_text_visible is 'no'")
    if st.get("ec_present") == "no" and (st.get("ec_logo_or_name") == "yes" or st.get("ec_platform") == "yes"
                                          or st.get("ec_value_props", "none") != "none"
                                          or st.get("ec_cta_size", "none") != "none"):
        errs.append("ec_logo_or_name and ec_platform must be 'no', ec_value_props and ec_cta_size 'none' when "
                    "ec_present is 'no'")
    ind = data["whole"]["indicators"]
    if ind.get("text_present") == "no" and "yes" in (ind.get("text_obstructed"), ind.get("text_cut_off")):
        errs.append("text_obstructed and text_cut_off must be 'no' when text_present is 'no'")
    if ind.get("cta_visible") == "no" and ind.get("cta_legibility") in ("clear", "partial"):
        errs.append("cta_legibility must be 'not_legible' when cta_visible is 'no'")
    return errs


def correction_message(errors: list[str]) -> str:
    return ("Your answer has these errors:\n- " + "\n- ".join(errors)
            + "\nReturn the complete corrected JSON object, with no other text.")


# ----------------------------------------------------------------------------- windows and measures
def windows(rep: dict, duration: float) -> dict[str, list[float]]:
    w = load_settings(SETTINGS).get("windows")
    opening = [0.0, round(min(w["opening_sec"], duration), 3)]
    start = next((s["output_in"] for s in rep.get("slots", []) if s.get("role") == w["closing_role"]), None)
    if start is None or not 0 < start < duration:
        start = max(0.0, duration - w["closing_fallback_sec"])
    out = {"opening": opening, "closing": [round(start, 3), round(duration, 3)], "whole": [0.0, round(duration, 3)]}
    ec = ((rep.get("editing") or {}).get("end_card") or {}).get("start")
    if ec and 0 < float(ec) < duration:  # the end card window for the PQ-10 questions
        out["end_card"] = [round(float(ec), 3), round(duration, 3)]
    return out


def cut_times(rep: dict, duration: float) -> list[float]:
    cuts = {round(s["output_in"], 3) for s in rep.get("slots", []) if 0 < s.get("output_in", 0) < duration}
    ec = ((rep.get("editing") or {}).get("end_card") or {}).get("start")
    if ec and 0 < ec < duration:
        cuts.add(round(float(ec), 3))
    return sorted(cuts)


def collect_measures(video: Path, info: dict, rep: dict) -> dict:
    """Deterministic measurements of the rendered file (code, not the model)."""
    from app.p5_render.ffmpeg import measure_loudness
    from app.p5_render.measure import measure_window

    duration = info["duration_sec"]
    cuts = cut_times(rep, duration)
    m: dict = {"duration_sec": duration, "has_audio": info["has_audio"], "cuts": cuts,
               "cuts_per_10s": round(len(cuts) / duration * 10, 2) if duration else None,
               "target_sec": rep.get("target_sec")}
    out = rep.get("output") or {}
    loud = (out.get("loudness") or {}).get("integrated_lufs")
    if loud is None and info["has_audio"]:
        loud = measure_loudness(video).get("integrated_lufs")
    m["integrated_lufs"] = loud
    m["loudness_target"] = out.get("loudness_target", load_settings("render").get("loudness")["lufs_target"])
    try:
        head = load_settings("selection").get("measure_labels")["head_sec"]
        st = measure_window(video, 0.0, min(duration, load_settings(SETTINGS).get("windows")["opening_sec"]),
                            load_settings("style").get("measure"), None, head)
        m["dark_lead_sec"] = round(st.dark_lead_sec, 3)
        m["motion_head"] = round(st.motion_head, 3)
    except Exception as e:  # measurement is a secondary signal; the model answer still covers dark frames
        log.warning("opening measurement failed: %s", e)
        m["dark_lead_sec"] = None
    profile_cuts = rep.get("profile_cuts_per_10s")
    if profile_cuts is not None:
        m["profile_cuts_per_10s"] = profile_cuts
    return m


# ----------------------------------------------------------------------------- scoring (pure)
def _features(answers: dict[str, str], features: list[str]) -> dict[str, FeatureResult]:
    fcfg = load_settings("feature_scoring")
    out = {}
    for f in features:
        score, steps, inputs = RULES[f](answers, fcfg.get(f))
        out[f] = FeatureResult(f, score, steps, inputs, fcfg.source(f), fcfg.ref(f))
    return out


def _goal(goal: str | None) -> str:
    rw = load_settings("role_weights")
    return goal if goal and f"brand_weight_{goal}" in rw.items else rw.get("default_goal")


def score_review(flat: dict[str, str], goal: str | None) -> dict:
    """T3.3 feature scores per window, T3.4 role scores for the opening (hook) and closing windows,
    technical quality and the quality gate for the whole video. Step-by-step traces (R8)."""
    cfg = load_settings(SETTINGS)
    roles = cfg.get("window_roles")
    goal = _goal(goal)
    out: dict = {"goal": goal, "features": {}, "role_scores": {}}
    for win in ("opening", "closing"):
        ans = window_answers(flat, win)
        fr = _features(ans, role_features(roles[win]))
        out["features"][win] = {f: r.as_dict() for f, r in fr.items()}
        rr = role_score(roles[win], {f: r.score for f, r in fr.items()}, ans["scale"], goal)
        out["role_scores"][roles[win]] = rr.as_dict()
    whole = _features(window_answers(flat, "whole"), ["technical_quality"])
    out["features"]["whole"] = {f: r.as_dict() for f, r in whole.items()}
    passed, reason = quality_gate({"technical_quality": whole["technical_quality"].score})
    out["quality_gate"] = {"passed": passed, "reason": reason}
    out["hook_types"] = {k[5:]: v for k, v in window_answers(flat, "opening").items() if k.startswith("hook.")}
    return out


def _evidence(questions: list[str], flat: dict, per_member: dict[str, dict], rationales: dict, group: str) -> dict:
    return {"answers": {q: flat.get(q) for q in questions},
            "members": {m: {q: a.get(q) for q in questions} for m, a in per_member.items()},
            "rationale": rationales.get(group)}


def run_checks(flat: dict[str, str], scores: dict, measures: dict, per_member: dict[str, dict],
               rationales: dict) -> list[dict]:
    cfg = load_settings(SETTINGS)
    sel, rnd, fs = load_settings("selection"), load_settings("render"), load_settings("feature_scoring")
    pc = sel.get("plan_checks")
    roles = cfg.get("window_roles")
    out: list[dict] = []
    group_of = {f"whole.{k}": v["group"] for k, v in cfg.get("output_questions").items()}

    for cid, c in cfg.get("checks").items():
        kind = c["kind"]
        level, value, rule, source, ev = "ok", None, "", cfg.source("checks"), None
        if kind == "role_score":
            role = roles[c["window"]]
            value = scores["role_scores"][role]["score"]
            rule = f"RS({role}) >= {pc['min_role_score']} on the {c['window']} window"
            level = "ok" if value >= pc["min_role_score"] else "warning"
            source = f"{sel.source('plan_checks')} (T3.5); T3.4"
            qs = [q for q in flat if q.startswith(f"{c['window']}.") and not q.startswith(f"{c['window']}.hook.")]
            ev = _evidence(qs, flat, per_member, rationales, c["window"])
        elif kind == "hook_types_any":
            yes = sorted(k for k, v in scores["hook_types"].items() if v == "yes")
            value, rule = yes, "at least one hook type in the opening window"
            level = "ok" if yes else "warning"
            source = load_settings("clip_tags").source("hook_types")
            ev = _evidence([f"opening.hook.{k}" for k in scores["hook_types"]], flat, per_member, rationales,
                           "opening")
        elif kind == "quality_gate":
            value = scores["features"]["whole"]["technical_quality"]["score"]
            g = fs.get("quality_gate")
            rule = f"technical quality > {g['exclude_at_or_below']}"
            level = "ok" if scores["quality_gate"]["passed"] else "warning"
            source = fs.source("quality_gate")
            ev = _evidence([q for q in flat if q.startswith("whole.") and q not in group_of], flat, per_member,
                           rationales, "technical")
        elif kind in ("answer", "answer_or_measure"):
            only = c.get("only_if", {})
            applies = all(flat.get(f"whole.{q}") in opts for q, opts in only.items())
            hits = [f"{q}={flat.get(f'whole.{q}')}" for q, opts in c["warn_if"].items()
                    if flat.get(f"whole.{q}") in opts]
            rule = " or ".join(f"{q} in {opts}" for q, opts in c["warn_if"].items()) + " -> warning"
            if kind == "answer_or_measure":
                mv = measures.get(c["measure"])
                if mv:
                    hits.append(f"{c['measure']}={mv}")
                rule += f"; measured {c['measure']} > 0 -> warning"
            value = hits if applies else "not applicable"
            level = "warning" if applies and hits else "ok"
            qs = [f"whole.{q}" for q in [*only, *c["warn_if"]]]
            ev = _evidence(qs, flat, per_member, rationales, group_of.get(qs[-1], "pacing"))
        elif kind == "duration":
            tgt, dur = measures.get("target_sec"), measures["duration_sec"]
            if tgt:
                value = dur
                rule = f"|{dur} - {tgt}| <= {pc['total_tolerance']} x {tgt}"
                level = "ok" if abs(dur - tgt) <= pc["total_tolerance"] * tgt else "warning"
            else:
                value, rule = "not applicable", "no target length in the brief"
            source = f"{sel.source('plan_checks')} (T3.5)"
        elif kind == "audio_present":
            floor = cfg.get("audio_silence_floor_lufs")
            lufs = measures.get("integrated_lufs")
            value = {"has_audio": measures["has_audio"], "integrated_lufs": lufs}
            rule = f"audio stream present and integrated loudness >= {floor} LUFS"
            level = "ok" if measures["has_audio"] and lufs is not None and lufs >= floor else "warning"
            source = cfg.source("audio_silence_floor_lufs")
        elif kind == "loudness":
            ld = rnd.get("loudness")
            lufs, tgt = measures.get("integrated_lufs"), measures.get("loudness_target")
            if lufs is None:
                value, rule = "not applicable", "no audio"
            else:
                value = lufs
                rule = f"|{lufs} - ({tgt})| <= {ld['tolerance_lu']} LU"
                level = "ok" if abs(lufs - tgt) <= ld["tolerance_lu"] else "warning"
            source = rnd.source("loudness")
        else:
            raise ValueError(f"unknown check kind '{kind}'")
        out.append({"id": cid, "kind": kind, "level": level, "value": value, "rule": rule, "source": source,
                    "evidence": ev})
    return out


def is_weak(checks: list[dict]) -> bool:
    weak_ids = set(load_settings(SETTINGS).get("weak_video_checks"))
    return any(c["level"] == "warning" for c in checks if c["id"] in weak_ids)


# ----------------------------------------------------------------------------- model input
def closing_keyframe_times(win: dict, duration: float) -> list[float]:
    n = load_settings(SETTINGS).get("keyframes")["closing_count"]
    c0, c1 = win["closing"]
    return [round(min(c0 + (c1 - c0) * (i + 0.5) / n, max(0.0, duration - 0.05)), 2) for i in range(n)]


def keyframe_times(win: dict, rep: dict, duration: float) -> list[float]:
    k = load_settings(SETTINGS).get("keyframes")
    ts = [t for t in k["opening_at"] if t < duration]
    if k["slot_midpoints"]:
        ts += [(s["output_in"] + s["output_out"]) / 2 for s in rep.get("slots", [])]
    c0 = win["closing"][0]
    ts += closing_keyframe_times(win, duration)
    if win.get("end_card") and k.get("before_end_card_sec"):  # N-13: the last footage frame before the card
        ts.append(max(0.0, win["end_card"][0] - k["before_end_card_sec"]))
    ts = sorted({round(min(max(t, 0.0), max(0.0, duration - 0.05)), 2) for t in ts})
    if len(ts) > k["max_frames"]:  # keep the opening and closing, thin the middle
        head = [t for t in ts if t <= win["opening"][1]]
        tail = [t for t in ts if t >= c0]
        mid = [t for t in ts if win["opening"][1] < t < c0]
        room = max(0, k["max_frames"] - len(head) - len(tail))
        step = len(mid) / room if room else 0
        mid = [mid[int(i * step)] for i in range(room)] if room else []
        ts = sorted(set(head + mid + tail))
    return ts


def context_text(brief: Brief | None, category: Category, win: dict, cuts: list[float], duration: float,
                 mode: str) -> str:
    return "\n".join([
        "Product: " + (brief.product_name if brief and brief.product_name else "(not given)"),
        "Brand: " + (brief.brand_name if brief and brief.brand_name else "(not given)"),
        f"Category: {category.name}; term mapping: {json.dumps(category.term_mapping or {}, ensure_ascii=False)}",
        f"Input: {'the rendered video' if mode == 'video' else 'keyframes of the rendered video'}, "
        f"{duration:.2f} s; all times are seconds from the start.",
        "Cuts at: " + (", ".join(f"{t:.2f}" for t in cuts) or "(none)") + " s",
        f"Opening window: {win['opening'][0]:.2f}-{win['opening'][1]:.2f} s",
        f"Closing window: {win['closing'][0]:.2f}-{win['closing'][1]:.2f} s",
        (f"End card: {win['end_card'][0]:.2f}-{win['end_card'][1]:.2f} s" if win.get("end_card")
         else "End card: (none marked; use the last screen)"),
        (f"Last footage frame before the end card: {last_footage_sec(win, duration):.2f} s"),
    ])


def last_footage_sec(win: dict, duration: float) -> float:
    """The time of the last footage frame the cold-viewer hero question (N-13) is about."""
    k = load_settings(SETTINGS).get("keyframes")
    end = win["end_card"][0] if win.get("end_card") else duration
    return round(max(0.0, end - float(k.get("before_end_card_sec") or 0.05)), 2)


def conservative_orders() -> dict[str, list[str]]:
    """Ensemble merge order per flat question, least credit / most cautious first: T3.3 indicators from
    the scoring points; output questions with the answer that raises a warning first; tags as settings."""
    ind = indicator_conservative_orders()
    warn: dict[str, set[str]] = {}
    for c in load_settings(SETTINGS).get("checks").values():
        for q, opts in c.get("warn_if", {}).items():
            warn.setdefault(q, set()).update(opts)
    structure = load_settings(SETTINGS).get("structure_questions")
    out: dict[str, list[str]] = {}
    for fq, opts in flat_options().items():
        w, q = fq.split(".", 1)
        if w == "structure":  # the failing answer first
            out[fq] = list(structure[q].get("conservative", opts))
        elif q in ind:
            out[fq] = ind[q]
        elif q in warn:
            out[fq] = [o for o in opts if o in warn[q]] + [o for o in opts if o not in warn[q]]
        elif q.startswith("hook."):
            out[fq] = ["no", "yes"]
        else:
            out[fq] = list(opts)
    return out


def _ask_member(provider: LLMProvider, cfg: dict, *, video: Path, work: Path, win: dict, rep: dict, info: dict,
                ctx_args: tuple, schema: dict, system: str, rounds: int) -> MemberAnswer:
    from app.p2_preprocess import media_io

    duration = info["duration_sec"]
    mode = cfg.get("input_mode", "video")
    if mode == "video" and not provider.supports_video():
        mode = "keyframes"
    parts: list[Part] = []
    if mode == "video":
        proxy = work / "proxy.mp4"
        if not proxy.is_file():
            media_io.make_proxy(video, proxy, load_settings("preprocess").get("proxy"), info["has_audio"])
        if proxy.stat().st_size > cfg.get("video_max_mb", 20) * 1024 * 1024:
            mode = "keyframes"
        else:
            parts.append(VideoPart(proxy))
    k = load_settings(SETTINGS).get("keyframes")
    if mode == "video" and cfg["provider"] in k.get("closing_with_video_providers", []):
        for t in closing_keyframe_times(win, duration):
            kf = work / f"kf_close_{t:.2f}.jpg"
            if not kf.is_file():
                media_io.extract_frame(video, t, kf, k["width"], k["jpeg_quality"])
            parts.append(ImagePart(kf, label=f"closing keyframe at {t:.2f} s (also in the video)"))
    if mode != "video":
        for i, t in enumerate(keyframe_times(win, rep, duration)):
            kf = work / f"kf_{i:02d}_{t:.2f}.jpg"
            if not kf.is_file():
                media_io.extract_frame(video, t, kf, k["width"], k["jpeg_quality"])
            parts.append(ImagePart(kf, label=f"keyframe at {t:.2f} s"))
    parts.append(TextPart(context_text(*ctx_args, mode)))
    data, remaining, used, logs = ask_validated(
        provider, system=system, parts=parts, schema=schema, task=TASK,
        validate=lambda d: validate_review(d, duration), correction=correction_message,
        max_tokens=cfg.get("max_tokens", 8000), rounds=rounds)
    return MemberAnswer(cfg["provider"], provider.model_id(), data, mode, used, remaining, logs)


def _combine(answers: dict[str, MemberAnswer]) -> tuple[dict, dict]:
    """Router callback for ensemble mode: deterministic merge per question (llm.json ensemble_rule)."""
    from app.core.llm.ensemble import merge_answers

    temporal = set(load_settings("clip_rules").get("keyframe_abstain")["indicators"]) | set(
        load_settings(SETTINGS).get("keyframe_abstain_output"))
    flats = abstain_keyframe_votes({p: flatten(a.data) for p, a in answers.items()},
                                   {p: a.input_mode for p, a in answers.items()}, temporal)
    res = merge_answers(flats, flat_options(), conservative=conservative_orders())
    first = next(iter(answers.values()))
    combined = {"flat": res.merged, "rationales": first.data["rationales"], "rationales_from": first.provider,
                "merge": res.as_dict()}
    n = len(res.disagreements)
    return combined, {"disagreements": n, "agreement": round(1 - n / max(1, len(res.merged)), 4)}


# ----------------------------------------------------------------------------- orchestration
def review_path(creative: Creative, call: int = 1) -> str:
    """quality_review.json; a repeat call n > 1 (PQ-4 votes) is quality_review.call<n>.json."""
    name = "quality_review.json" if call <= 1 else f"quality_review.call{call}.json"
    return f"{Path(creative.file_path).parent.as_posix()}/{name}"


def write_status(creative: Creative, status: str, call: int = 1, **extra) -> None:
    p = storage.abspath(review_path(creative, call))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"status": status, "creative_id": creative.creative_id, "updated_at": time.time(),
                             **extra}, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def read_review(creative: Creative, call: int = 1) -> dict:
    if not creative.file_path:
        return {"status": "none"}
    p = storage.abspath(review_path(creative, call))
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"status": "none"}


def reviewable(creative: Creative | None) -> str | None:
    """Reason why a creative cannot be reviewed, or None."""
    if creative is None:
        return "creative not found"
    if creative.type != "video":
        return "only video creatives are reviewed"
    if not creative.file_path or not storage.abspath(creative.file_path).is_file():
        return "creative not rendered yet"
    return None


def review_creative(db: Session, creative_id: int, call: int = 1) -> dict:
    from app.p2_preprocess import media_io

    creative = db.get(Creative, creative_id)
    why = reviewable(creative)
    if why:
        raise ValueError(why)
    write_status(creative, "running", call)
    rep = {}
    if creative.edit_report_path and storage.abspath(creative.edit_report_path).is_file():
        rep = json.loads(storage.abspath(creative.edit_report_path).read_text(encoding="utf-8"))
    brief = db.get(Brief, creative.brief_id)
    project = db.get(Project, brief.project_id)
    category = db.get(Category, project.category_id)
    video = storage.abspath(creative.file_path)
    info = media_io.probe(video)
    duration = info["duration_sec"]
    win = windows(rep, duration)
    measures = collect_measures(video, info, rep)
    work = video.parent / ("review" if call <= 1 else f"review_call{call}")  # calls never share frames
    work.mkdir(parents=True, exist_ok=True)

    cfg = load_settings(SETTINGS)
    instruction = load_instruction(TASK)
    schema = review_schema()
    rounds = load_settings("llm").get("max_correction_rounds")
    from app.core.llm.router import run_task

    def attempt(provider: LLMProvider, pcfg: dict) -> MemberAnswer:
        return _ask_member(provider, pcfg, video=video, work=work, win=win, rep=rep, info=info,
                           ctx_args=(brief, category, win, measures["cuts"], duration), schema=schema,
                           system=instruction.text, rounds=rounds)

    out = run_task(TASK, attempt, _combine, project_id=project.project_id)  # NoProviderAvailable if none left
    if isinstance(out.result, MemberAnswer):  # single mode, or one ensemble member left
        a = out.result
        flat, rationales, merge_info = flatten(a.data), a.data["rationales"], None
        member_answers = {a.provider: a}
    else:
        flat, rationales, merge_info = out.result["flat"], out.result["rationales"], out.result["merge"]
        member_answers = out.members
    per_member = {p: flatten(a.data) for p, a in member_answers.items()}
    scores = score_review(flat, rep.get("goal") or (brief.goal if brief else None))
    checks = run_checks(flat, scores, measures, per_member, rationales)
    report = {
        "status": "done", "report": "final-video quality review (F1x, UC13 extension; advisory)",
        "creative_id": creative.creative_id, "plan_id": creative.plan_id, "generated_at": time.time(), "call": call,
        "weak": is_weak(checks), "checks": checks, "scores": scores, "measures": measures, "windows": win,
        "mode": out.mode, "degraded": out.degraded, "model_version": out.model_version,
        "members": [a.meta() for a in member_answers.values()], "route": out.trace(),
        "merge": merge_info, "answers": flat, "member_answers": per_member, "rationales": rationales,
        "versions": {"instruction": instruction.tag, SETTINGS: cfg.version,
                     **{n: load_settings(n).version for n in ("feature_scoring", "role_weights", "selection",
                                                              "render", "llm")}},
        "edit_report": creative.edit_report_path,
    }
    storage.abspath(review_path(creative, call)).write_text(
        json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return report


def review_creative_job(creative_id: int, call: int = 1) -> None:
    from app.core.db import SessionLocal

    db = SessionLocal()
    try:
        review_creative(db, creative_id, call)
    except Exception as e:
        log.error("review of creative %s failed: %s", creative_id, traceback.format_exc())
        c = db.get(Creative, creative_id)
        if c is not None and c.file_path:
            write_status(c, "failed", call, error=f"{type(e).__name__}: {e}"[:1000])
        raise
    finally:
        db.close()
