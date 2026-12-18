"""N-11 listening observation: does the narration of a rendered creative sound natural, not robotic?

An audio-capable model hears the final mix of a rendered creative (the video file with its sound track) and
answers fixed-choice questions about the narration, the music and the effects, each with one short sentence and a
checkable second. It gives no score. ``verdict`` turns the answers into the N-11 check from
narration_review.json; render QA shows it (``python -m app.p5_render.qa --observe``). The review is stored next to
the video as ``narration_review.json`` with the model version, the instruction and settings versions and the cost
(R8). CLI: ``python -m app.p3_analysis.narration_review <creative_id> ...``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from app.core import storage
from app.core.llm.base import AudioPart, LLMProvider, LLMUnsupportedInput, TextPart, VideoPart
from app.core.rules import load_instruction, load_settings
from app.p3_analysis.members import MemberAnswer, ask_validated

TASK = "narration_review"  # llm.json task and instruction name
SETTINGS = "narration_review"
FILE = "narration_review.json"
AUDIO_SUFFIXES = (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg")  # a sound file without picture


# ----------------------------------------------------------------------------- questions, schema, checks
def questions() -> dict[str, list[str]]:
    return {q: v["options"] for q, v in load_settings(SETTINGS).get("questions").items()}


def review_schema() -> dict:
    def obj(props: dict) -> dict:
        return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}

    qs = questions()
    rationale = obj({"text": {"type": "string"}, "at_sec": {"type": "number"}})
    return obj({"answers": obj({q: {"type": "string", "enum": o} for q, o in qs.items()}),
                "rationales": obj(dict.fromkeys(qs, rationale))})


def validate_review(data: dict, duration: float, picture: bool = True) -> list[str]:
    """Semantic errors returned to the model (the schema is checked before). ``picture`` is False for a sound file."""
    errs: list[str] = []
    np_ = load_settings(SETTINGS).get("no_picture")
    for q, r in data["rationales"].items():
        if not -0.01 <= r["at_sec"] <= duration + 0.5:
            errs.append(f"rationales.{q}.at_sec {r['at_sec']} is outside the video (0-{duration:.2f} s)")
    nn = load_settings(SETTINGS).get("no_narration")
    ans = data["answers"]
    silent = ans.get(nn["question"]) == nn["option"]
    if (ans.get(np_["question"]) == np_["option"]) == picture:
        errs.append(f"answers.{np_['question']} must be '{np_['option']}' exactly when the input has no picture "
                    f"(this input {'has' if picture else 'has no'} picture)")
    for q in nn["dependent"]:
        if not picture and q == np_["question"]:
            continue
        if (ans.get(q) == nn["option"]) != silent:
            errs.append(f"answers.{q} must be '{nn['option']}' exactly when answers.{nn['question']} is "
                        f"'{nn['option']}'")
    return errs


def correction_message(errors: list[str]) -> str:
    return ("Your answer has these errors:\n- " + "\n- ".join(errors)
            + "\nReturn the complete corrected JSON object, with no other text.")


def planned_audio(edit_report: dict) -> set[str]:
    """Audio item types the edit report says were mixed in (voiceover, sfx, music)."""
    return {i.get("type") for i in ((edit_report.get("audio") or {}).get("items") or []) if i.get("type")}


def verdict(answers: dict[str, str] | None, planned: set[str], cfg: dict | None = None) -> dict:
    """N-11 from the observed answers (pure). One part per question: FAIL when the answer is a robotic sign
    (``fail_on``), or when something the edit report planned was not heard (``fail_if_planned_but_not_heard``);
    ``warn_on`` answers are listed but pass. ``pass`` is None without answers."""
    cfg = cfg or load_settings(SETTINGS).get("verdict")
    if answers is None:
        return {"pass": None, "why": "no listening observation for this creative", "parts": {}, "warnings": []}
    parts: dict[str, dict] = {}
    for q, a in answers.items():
        bad = cfg["fail_on"].get(q, [])
        part = {"pass": a not in bad, "answer": a}
        if a in cfg.get("not_applicable", {}).get(q, []):
            part["pass"] = None
        cond = cfg["fail_if_planned_but_not_heard"].get(q)
        if cond is not None:
            if cond["planned"] in planned:
                part["pass"] = part["pass"] and a not in cond["not_heard"]
                part["planned"] = cond["planned"]
            elif a in cond["not_heard"]:
                part["pass"] = None  # nothing planned and nothing heard: not applicable
        parts[q] = part
    warnings = [f"{q}={a}" for q, a in answers.items() if a in cfg["warn_on"].get(q, [])]
    verdicts = [p["pass"] for p in parts.values()]
    ok = False if False in verdicts else True
    return {"pass": ok, "failed": [q for q, p in parts.items() if p["pass"] is False], "parts": parts,
            "warnings": warnings}


def combine_calls(verdicts: list[dict], rule: str = "all_pass", gate: dict | None = None) -> dict:
    """N-11 of the delivery gate from several independent listener calls (pure; narration_review.json gate).
    ``all_pass``: FAIL when any call fails, PASS only when every call passes, otherwise not observed (None).
    Per question: the answers of every call, FAIL when any call failed it.
    ``majority``: a single listener call is unreliable (the same file got opposite verdicts in 3 of 8 calls), so each
    question is decided by the majority of its per-call pass values (``gate.min_answer_votes`` of the calls):
    PASS, FAIL or not applicable; any other split FAILs. The majority is taken over the pass value, not the raw
    answer, so two passing answers (unnatural_pauses none / some) count together; ``partly`` still fails a call
    through ``verdict``. N-11 PASSes when no question FAILs and at least ``gate.min_call_passes`` calls pass; a
    call without an answer leaves it not observed (None). ``answer`` is the most common answer when it has
    ``min_answer_votes`` votes, else None; ``votes`` its count."""
    if rule not in ("all_pass", "majority"):
        raise ValueError(f"unknown gate rule {rule!r}")
    if not verdicts:
        return verdict(None, set())
    if rule == "majority":
        return _majority(verdicts, gate or load_settings(SETTINGS).get("gate"))
    passes = [v["pass"] for v in verdicts]
    ok = False if False in passes else (True if all(p is True for p in passes) else None)
    parts: dict[str, dict] = {}
    for q in verdicts[0]["parts"]:
        ps = [v["parts"].get(q, {}) for v in verdicts]
        qp = [x.get("pass") for x in ps]
        parts[q] = {"pass": False if False in qp else (True if all(x is True for x in qp) else None),
                    "answer": ps[0].get("answer"), "answers": [x.get("answer") for x in ps]}
        if any("planned" in x for x in ps):
            parts[q]["planned"] = next(x["planned"] for x in ps if "planned" in x)
    failed = [q for q, x in parts.items() if x["pass"] is False]
    warnings = list(dict.fromkeys(w for v in verdicts for w in v.get("warnings", [])))
    return {"pass": ok, "failed": failed, "parts": parts, "warnings": warnings, "calls": len(verdicts),
            "call_passes": passes, "rule": rule}


def _majority(verdicts: list[dict], gate: dict) -> dict:
    need = int(gate["min_answer_votes"])
    passes = [v["pass"] for v in verdicts]
    parts: dict[str, dict] = {}
    for q in verdicts[0].get("parts") or {}:
        ps = [(v.get("parts") or {}).get(q, {}) for v in verdicts]
        answers = [x.get("answer") for x in ps]
        qp = [x.get("pass") for x in ps]
        top, votes = Counter(answers).most_common(1)[0]
        decided = [val for val in (True, False, None) if qp.count(val) >= need]
        parts[q] = {"pass": decided[0] if decided else False, "answer": top if votes >= need else None,
                    "votes": votes, "answers": answers, "call_passes": qp}
        if any("planned" in x for x in ps):
            parts[q]["planned"] = next(x["planned"] for x in ps if "planned" in x)
    failed = [q for q, x in parts.items() if x["pass"] is False]
    ok = None if None in passes else (not failed and passes.count(True) >= int(gate["min_call_passes"]))
    warnings = list(dict.fromkeys(w for v in verdicts for w in v.get("warnings", [])))
    return {"pass": ok, "failed": failed, "parts": parts, "warnings": warnings, "calls": len(verdicts),
            "call_passes": passes, "rule": "majority", "min_call_passes": gate["min_call_passes"],
            "min_answer_votes": need}


# ----------------------------------------------------------------------------- model call
def context_text(duration: float, language: dict, picture: bool = True) -> str:
    kind = "Video" if picture else "Sound file (no picture)"
    return (f"{kind} duration: {duration:.2f} s.\n"
            f"The narration, if there is any, is meant to be in {language['prompt_name']} "
            f"(language code {language['code']}). Judge the accent against native speakers of that language.")


def _sendable(video: Path, has_audio: bool, work: Path) -> Path:
    """The rendered file itself, or a proxy that keeps the sound track when the file is too large."""
    from app.p2_preprocess import media_io

    lim = load_settings(SETTINGS).get("input")
    if video.stat().st_size <= lim["video_max_mb"] * 1024 * 1024:
        return video
    proxy = work / "proxy_audio.mp4"
    if not proxy.is_file():
        media_io.make_proxy(video, proxy, load_settings("preprocess").get("proxy"), has_audio and lim["proxy_audio"])
    return proxy


def call_cost_usd(log_paths: list[str]) -> float | None:
    """Sum of the logged calls' cost (llm.json price table); None when a call is unpriced or has no usage."""
    from app.core.llm.budget import usage_cost_usd

    total = 0.0
    for p in log_paths:
        try:
            d = json.loads(storage.abspath(p).read_text(encoding="utf-8"))  # logs are storage-relative
        except (OSError, ValueError):
            return None
        c = usage_cost_usd(d.get("provider", ""), d.get("model", ""), d.get("usage") or {})
        if c is None:
            return None
        total += c
    return round(total, 5)


def estimate_usd(duration_sec: float) -> float | None:
    """Expected cost of one listening call on the task's first model (llm.json cost_estimate rates; the sound
    track is counted at the provider's audio rate on top of the video rate)."""
    from app.core.llm.budget import estimate_video_call_usd

    spec = load_settings("llm").get(TASK)
    prov = spec["chain"][0]
    chars = len(load_instruction(TASK).text) + len(context_text(duration_sec, {"prompt_name": "English",
                                                                               "code": "en"}))
    return estimate_video_call_usd(prov, spec["providers"][prov]["model"], duration_sec, chars, 0, TASK,
                                   audio_sec=duration_sec)


def listen(video: Path, duration: float, language: dict, project_id: int | None = None) -> dict:
    """Ask the task's chain (single mode: a listener cannot be outvoted by a model that cannot hear)."""
    from app.core.llm.router import run_task

    instruction = load_instruction(TASK)
    schema = review_schema()
    rounds = load_settings("llm").get("max_correction_rounds")
    work = video.parent / "review"
    work.mkdir(parents=True, exist_ok=True)

    picture = video.suffix.lower() not in AUDIO_SUFFIXES

    def attempt(provider: LLMProvider, pcfg: dict) -> MemberAnswer:
        if not (provider.supports_audio() and (provider.supports_video() or not picture)):
            raise LLMUnsupportedInput(f"{pcfg.get('provider')} cannot hear this input")
        media = (VideoPart(_sendable(video, True, work), label="the rendered ad with its sound track") if picture
                 else AudioPart(video, label="the sound file"))
        parts = [media, TextPart(context_text(duration, language, picture))]
        data, remaining, used, logs = ask_validated(
            provider, system=instruction.text, parts=parts, schema=schema, task=TASK,
            validate=lambda d: validate_review(d, duration, picture), correction=correction_message,
            max_tokens=pcfg.get("max_tokens", 6000), rounds=rounds)
        mode = "video_with_audio" if picture else "audio"
        return MemberAnswer(pcfg["provider"], provider.model_id(), data, mode, used, remaining, logs)

    out = run_task(TASK, attempt, None, project_id=project_id)
    a: MemberAnswer = out.result
    return {"answers": a.data["answers"], "rationales": a.data["rationales"], "model_version": out.model_version,
            "member": a.meta(), "route": out.trace(), "cost_usd": call_cost_usd(a.logs),
            "versions": {"instruction": instruction.tag, SETTINGS: load_settings(SETTINGS).version,
                         "llm": load_settings("llm").version}}


# ----------------------------------------------------------------------------- creative level
def review_path(creative) -> Path:
    return storage.abspath(creative.file_path).parent / FILE


def read_review(creative) -> dict | None:
    p = review_path(creative)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def current(review: dict | None) -> bool:
    """A stored review made with the current instruction version and at least the gate's number of calls."""
    return (bool(review) and review.get("versions", {}).get("instruction") == load_instruction(TASK).tag
            and len(review.get("calls") or []) >= load_settings(SETTINGS).get("gate")["repeats"])


def review_creative(db, creative_id: int) -> dict:
    from app.models import Brief, Creative
    from app.p1_brief.context import language_info
    from app.p2_preprocess import media_io
    from app.p4_planning.audio import language as vo_language

    c = db.get(Creative, creative_id)
    if c is None or not c.file_path or not storage.abspath(c.file_path).is_file():
        raise ValueError(f"creative {creative_id} has no rendered file")
    video = storage.abspath(c.file_path)
    info = media_io.probe(video)
    if not info.get("has_audio"):
        raise ValueError(f"creative {creative_id} has no sound track to listen to")
    rep = {}
    if c.edit_report_path and storage.abspath(c.edit_report_path).is_file():
        rep = json.loads(storage.abspath(c.edit_report_path).read_text(encoding="utf-8"))
    brief = db.get(Brief, c.brief_id)
    lang = language_info(vo_language.resolve(brief).code)
    gate = load_settings(SETTINGS).get("gate")
    planned = planned_audio(rep)
    calls = []
    for _ in range(gate["repeats"]):  # independent calls: listener variance (narration_review.json gate)
        res = listen(video, info["duration_sec"], lang, project_id=brief.project_id if brief else None)
        calls.append(res | {"verdict": verdict(res["answers"], planned)})
    costs = [x.get("cost_usd") for x in calls]
    first = calls[0]
    report = {"report": "N-11 listening observation (07_dogallik_standardi.md); the model observes, code decides",
              "creative_id": c.creative_id, "plan_id": c.plan_id, "generated_at": time.time(),
              "duration_sec": info["duration_sec"], "language": lang, "planned_audio": sorted(planned),
              "answers": first["answers"], "rationales": first["rationales"], "model_version": first["model_version"],
              "member": first["member"], "route": first["route"], "versions": first["versions"],
              "cost_usd": None if None in costs else round(sum(costs), 5), "gate": gate, "calls": calls,
              "verdict": combine_calls([x["verdict"] for x in calls], gate["rule"], gate)}
    review_path(c).write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return report


def observe(db, creative_id: int) -> dict | None:
    """For render QA --observe: listen (gate repeats) unless a current review exists."""
    from app.models import Creative

    c = db.get(Creative, creative_id)
    if c is None or current(read_review(c)):
        return None
    return review_creative(db, creative_id)


def n11_check(creative) -> dict:
    """The N-11 check of a creative from its stored review (re-judged with the current settings), with the
    evidence render QA prints: answers, rationales with timestamps, model and instruction versions (R8)."""
    rev = read_review(creative)
    if not current(rev):
        return verdict(None, set()) | {"why": "no listening observation with the current narration_review "
                                              "instruction (run qa --observe)"}
    planned = set(rev.get("planned_audio") or [])
    per_call = [verdict(x["answers"], planned) for x in rev["calls"]]
    res = combine_calls(per_call, rev["gate"]["rule"], rev["gate"])
    return res | {"rationales": rev["rationales"],
                  "call_rationales": [x["rationales"] for x in rev["calls"]],
                  "observed_by": {"model_version": rev["model_version"], **rev["versions"],
                                  "cost_usd": rev.get("cost_usd"), "calls": len(rev["calls"])}}


def listen_file(path: Path, lang_code: str) -> dict:
    """Listen to a sample file outside a creative (a voice sample, an exported mix): written next to it as
    ``<name>.narration_review.json``; no planned items, so planned-but-not-heard is not judged."""
    from app.core.llm.budget import _probe_seconds
    from app.p1_brief.context import language_info

    dur = _probe_seconds(str(path), path.stat().st_mtime)  # ffprobe; a sound file has no video stream
    if dur is None:
        raise ValueError(f"cannot read the duration of {path}")
    lang = language_info(lang_code)
    res = listen(path, dur, lang)
    report = {"report": "N-11 listening observation of a sample file", "file": str(path),
              "generated_at": time.time(), "duration_sec": dur, "language": lang, **res,
              "verdict": verdict(res["answers"], set())}
    path.with_name(path.name + "." + FILE).write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str),
                                                     encoding="utf-8")
    return report


def _print(label: str, rep: dict) -> None:
    v = rep["verdict"]
    print(f"{label} N-11 {'PASS' if v['pass'] else 'FAIL'} cost ${rep.get('cost_usd')} "
          f"model {rep['model_version']} {rep['versions']['instruction']} warnings {v['warnings']}"
          + (f" calls {v['call_passes']} ({v['rule']})" if "call_passes" in v else ""))
    for q, a in rep["answers"].items():
        r = rep["rationales"][q]
        print(f"  {q} = {a} @{r['at_sec']}s: {r['text']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.p3_analysis.narration_review", description=__doc__.splitlines()[0])
    ap.add_argument("creative_ids", nargs="*", type=int)
    ap.add_argument("--force", action="store_true", help="listen again even if a current review exists")
    ap.add_argument("--file", action="append", default=[], help="storage-relative sound or video file to hear")
    ap.add_argument("--lang", default="tr", help="narration language of --file (brief language code)")
    args = ap.parse_args(argv)
    from app.core.db import SessionLocal
    from app.models import Creative

    bad = False
    for f in args.file:
        rep = listen_file(storage.abspath(f), args.lang)
        _print(f, rep)
        bad |= rep["verdict"]["pass"] is False
    with SessionLocal() as db:
        for cid in args.creative_ids:
            rep = review_creative(db, cid) if args.force else (observe(db, cid) or read_review(db.get(Creative, cid)))
            _print(f"c{cid}", rep)
            bad |= rep["verdict"]["pass"] is False
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
