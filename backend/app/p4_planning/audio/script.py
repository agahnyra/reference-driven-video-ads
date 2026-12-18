"""UC09/UC12: the model writes the voiceover script, the music query and SFX queries; code checks that every line
fits its slot (words per second), claim terms (R9) and the schema; errors go back at most twice.

F1b (Ç-34): when the user wrote brief or project context, the brief_context.md block is appended to the prompt and
numbers the context does not support go back in the correction rounds too. Every voiceover line is fact-checked
(``fact_check``); what is left is a warning, never a block. Without user text the prompt and the rounds are
unchanged (RQ2 freeze).

F5c (voiceover follows BRIEF.language): the brief_context block names the language of all copy; the
words-per-second limit is the language's and the claim terms of the language are checked too. Only an explicit
BRIEF.voiceover.lang that differs from the brief language adds one data line (language.py). The default language
keeps the prompt byte-identical."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator

from app.core.llm.base import LLMProvider, TextPart
from app.core.rules import load_settings
from app.p1_brief.context import brief_context, fact_check, with_brief_context
from app.p4_planning.audio import language as langmod

TASK = "audio_plan"


@dataclass
class SlotBrief:
    number: int  # 1-based
    role: str
    length: float
    description: str
    on_screen_text: str | None
    voiced: bool
    beat: str | None = None  # F3x-4: the concept's voiceover task for this slot (voiceover on only)


def word_limit(length: float, wps: float, lead_in: float) -> int:
    return max(0, int((length - lead_in) * wps))


def audio_schema() -> dict:
    return {
        "type": "object", "additionalProperties": False,
        "required": ["lines", "music_query", "tempo_bpm", "sfx"],
        "properties": {
            "lines": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["slot", "text"],
                "properties": {"slot": {"type": "integer"}, "text": {"type": "string"}}}},
            "music_query": {"type": "string"},
            # [min, max]; the length is checked in validate_audio (Claude structured outputs reject minItems > 1)
            "tempo_bpm": {"type": "array", "items": {"type": "number"}},
            "sfx": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["slot", "query"],
                "properties": {"slot": {"type": "integer"}, "query": {"type": "string"}}}},
        },
    }


def build_prompt(slots: list[SlotBrief], brief: dict, profile: dict | None, wps: float, lead_in: float,
                 lang_line: str | None = None, story: dict | None = None) -> str:
    lines = [f"Product: {brief['product_name']} · Brand: {brief['brand_name']} · Goal: {brief['goal']}",
             f"Voiceover settings from the brief: {json.dumps(brief.get('voiceover') or {}, ensure_ascii=False)}"]
    if lang_line:
        lines.append(lang_line)
    lines.append(f"Call to action: {brief.get('cta_text') or '(none)'}")
    if story:  # F3x-4 (voiceover on only): the concept's narrator and one voiceover beat per slot
        angle = (f" · hook angle: {story['hook_angle']} ({story.get('hook_angle_label') or '-'})"
                 if story.get("hook_angle") else "")  # selection.json voiceover_lines: the hook line's angle
        lines.append(f"Concept: {story.get('name') or '(none)'} · narrator: {story.get('voice') or '-'}{angle}")
    if profile:
        lines.append(f"Reference profile: dominant emotion {profile.get('dominant_emotion')}, "
                     f"music tempo {profile.get('music_tempo')} BPM")
    lines.append("\nStoryboard:")
    for s in slots:
        lim = word_limit(s.length, wps, lead_in)
        v = f"voiceover slot, at most {lim} words" if s.voiced else "no voiceover"
        beat = f" · voiceover beat: {s.beat}" if story and s.beat and s.voiced else ""
        lines.append(f"slot {s.number} · {s.role} · {s.length:.2f} s · {v}{beat} · on-screen text: "
                     f"{s.on_screen_text or '-'} · {s.description}")
    return "\n".join(lines)


def _words(t: str) -> int:
    return len(re.findall(r"\S+", t))


def _norm(s: str) -> str:
    """The QA normalisation (p5_render.qa.normalise_text): lower case, punctuation to spaces, single spaces."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (s or "").lower())).strip()


def says_cta(line: str, cta: str | None, cfg: dict) -> bool:
    """F3x-4 PQ-11 spoken CTA (``audio.json`` ``spoken_cta.match`` = "phrase"): the normalised CTA phrase is
    in the normalised line, the same test as render QA ``voiceover_cta``, so a script that passes here passes QA.
    A suffix on the last word counts ("dene" ~ "deneyin"; "Steam'de" is "steam de" on both sides); a reworded
    CTA ("Try the Steam demo." for "Try the demo on Steam") does not. Without a CTA text any
    non-empty line passes."""
    if cfg.get("match") != "phrase":
        raise ValueError(f"spoken_cta.match {cfg.get('match')!r} is not supported")
    have = _norm(line)
    if not have:
        return False
    return not cta or not _norm(cta) or _norm(cta) in have


def voice_rules(story: dict | None) -> dict | None:
    """F3x-4 selection.json voiceover_lines (voiceover on only, None otherwise: RQ2): the spoken patterns of the
    plan's hook angle and the on-screen text echo limits."""
    if story is None:
        return None
    sel = load_settings("selection")
    if "voiceover_lines" not in sel.items:
        return None
    cfg = sel.get("voiceover_lines")
    angle = story.get("hook_angle")
    ha = (sel.get("hook_angles")["angles"] if "hook_angles" in sel.items else {}).get(angle or "", {})
    # an angle without spoken patterns (e.g. quote: the speaker is heard, not the narrator) sets no hook-line rule
    return {"angle": angle if cfg["hook_angle"].get(angle or "") else None,
            "patterns": cfg["hook_angle"].get(angle or "", []),
            "label": ha.get("label"), "hint": ha.get("hint"), "echo": cfg["text_echo"],
            "edit": cfg.get("edit_words", [])}


def _tokens(t: str | None) -> list[str]:
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)?", (t or "").casefold())


def echoes_text(line: str, text: str | None, cfg: dict, cta: str | None = None) -> bool:
    """A line repeats its slot's on-screen text: the whole text (``phrase_min_words`` words or more) is inside the
    line, or at least ``max_word_share`` of the text's words (``min_word_chars`` letters or more, not in
    ``ignore_words``) are in it. The brief's call to action is left out on both sides: the closing line must say it
    out loud (spoken_cta) even when the closing text is the call to action."""
    drop = set(_tokens(cta))
    lw, tw = [w for w in _tokens(line) if w not in drop], [w for w in _tokens(text) if w not in drop]
    if not lw or not tw:
        return False
    n = len(tw)
    if n >= cfg["phrase_min_words"] and any(lw[i:i + n] == tw for i in range(len(lw) - n + 1)):
        return True
    key = {w for w in tw if len(w) >= cfg["min_word_chars"] and w not in set(cfg["ignore_words"])}
    return bool(key) and len(key & set(lw)) / len(key) >= cfg["max_word_share"] - 1e-9


def speaks_angle(line: str, patterns: list[str]) -> bool:
    return any(re.search(p, line or "", re.IGNORECASE) for p in patterns)


def narrates_edit(line: str, patterns: list[str]) -> str | None:
    """selection.json voiceover_lines.edit_words: the camera or edit word a line narrates, or None."""
    for p in patterns:
        if m := re.search(p, line or "", re.IGNORECASE):
            return m.group(0)
    return None


def voice_issues(answer: dict, slots: list[SlotBrief], voice: dict, cta: str | None = None) -> list[str]:
    """selection.json voiceover_lines: the hook line speaks from the hook angle; no line repeats its on-screen text
    (the call to action ``cta`` excepted); no line narrates the camera or the edit."""
    errs = []
    by = {s.number: s for s in slots}
    for ln in answer["lines"]:
        s, t = by.get(ln["slot"]), ln["text"].strip()
        if s and t and (w := narrates_edit(t, voice.get("edit") or [])):
            errs.append(f"slot {s.number} ({s.role}): the line narrates the camera or the edit ('{w}'); say what "
                        "the user does, feels or gains in this moment")
        if s and t and s.on_screen_text and echoes_text(t, s.on_screen_text, voice["echo"], cta):
            errs.append(f"slot {s.number} ({s.role}): the line repeats the on-screen text '{s.on_screen_text}'; "
                        "say what the text leaves out, in other words")
    hook = next((s for s in slots if s.role == "hook" and s.voiced), None)
    if hook and voice.get("angle"):
        line = next((ln["text"] for ln in answer["lines"] if ln["slot"] == hook.number), "").strip()
        if line and not speaks_angle(line, voice["patterns"]):
            errs.append(f"slot {hook.number} (hook): the line must speak from the hook angle {voice['angle']} "
                        f"({voice['label']}: {voice['hint']}), as the hook headline does")
    return errs


def validate_audio(answer: dict, slots: list[SlotBrief], wps: float, lead_in: float, claim_terms: list[str],
                   max_sfx: int, lang: str | None = None, spoken_cta: dict | None = None,
                   voice: dict | None = None) -> list[str]:
    errs = [f"schema: {e.message}" for e in Draft202012Validator(audio_schema()).iter_errors(answer)]
    if errs:
        return errs
    by = {s.number: s for s in slots}
    for ln in answer["lines"]:
        s = by.get(ln["slot"])
        if s is None:
            errs.append(f"slot {ln['slot']} does not exist")
            continue
        t = ln["text"].strip()
        if t and not s.voiced:
            errs.append(f"slot {s.number} ({s.role}) has no voiceover; leave its text empty")
        lim = word_limit(s.length, wps, lead_in)
        if _words(t) > lim:
            errs.append(f"slot {s.number}: {_words(t)} words, at most {lim} fit in {s.length:.2f} s")
        low = t.lower()
        hit = [w for w in claim_terms if re.search(rf"(?<![a-z0-9]){re.escape(w.lower())}(?![a-z0-9])", low)]
        if lang:  # F5c: claim terms of the brief language (selection.json claim_terms_language)
            hit += [w for w in langmod.language_claim_hits(t, lang) if w not in hit]
        if hit:
            errs.append(f"slot {s.number}: unverified claim term(s) {hit} (R9)")
        if voice and lang and t and (other := langmod.line_language_error(t, lang)):  # F5c G-3, VO on only
            errs.append(f"slot {s.number}: the line {other}; write it in "
                        f"{langmod.language_info(lang)['prompt_name']}, the brief language")
    tempo = answer["tempo_bpm"]
    if len(tempo) != 2 or not (0 < tempo[0] <= tempo[1]):
        errs.append("tempo_bpm must be [min, max] with 0 < min ≤ max")
    if not answer["music_query"].strip():
        errs.append("music_query is empty")
    if len(answer["sfx"]) > max_sfx:
        errs.append(f"at most {max_sfx} sfx entries")
    for x in answer["sfx"]:
        if x["slot"] not in by:
            errs.append(f"sfx slot {x['slot']} does not exist")
    if spoken_cta and spoken_cta.get("slot") in by:  # F3x-4: voiceover on, the closing line says the CTA
        n = spoken_cta["slot"]
        line = next((ln["text"] for ln in answer["lines"] if ln["slot"] == n), "")
        if not says_cta(line, spoken_cta.get("cta"), spoken_cta["rule"]):
            cta = spoken_cta.get("cta")
            errs.append(f"slot {n} ({by[n].role}): the line must say the call to action out loud"
                        + (f", word for word ('{cta}')" if cta else ""))
    if voice:  # F3x-4 selection.json voiceover_lines (voiceover on only)
        errs += voice_issues(answer, slots, voice, (spoken_cta or {}).get("cta"))
    return errs


def voiceover_fact_warnings(lines: list[dict], brief_row: Any | None, project: Any | None) -> list[dict]:
    """F1b fact check (R9) of each voiceover line: a number must appear in the brief or project text, the CTA, or
    the product or brand name. Warnings only; code never rewrites the line."""
    ctx = brief_context(brief_row, project)
    cta = getattr(brief_row, "cta_text", None) if brief_row is not None else None
    out = []
    for ln in lines:
        text = (ln.get("text") or "").strip()
        for i in fact_check(text, ctx, extra=[cta]) if text else []:
            out.append({"ref": "F1b §4 fact_check", "rule": "fact_check", "level": i["severity"],
                        "source": "design decision (R9, report §3.4)", "check": i["rule"], "slot": ln.get("slot"),
                        "token": i["token"], "message": f"voiceover slot {ln.get('slot')}: {i['message']}"})
    return out


def _fact_feedback(warnings: list[dict]) -> list[str]:
    return [f"slot {w['slot']}: '{w['token']}' is not in the brief or the verified product facts; remove it or use "
            "only the stated facts (R9)" for w in warnings]


@dataclass
class ScriptResult:
    answer: dict
    errors: list[str]
    rounds: int
    logs: list[str]
    model_version: str
    brief_context: str | None = None  # brief_context.md tag when the block was appended (R8)
    fact_warnings: list[dict] = field(default_factory=list)
    language: str | None = None  # F5c: the script language (None: legacy call without language)
    words_per_second: float | None = None


def write_script(provider: LLMProvider, instruction: str, slots: list[SlotBrief], brief: dict,
                 profile: dict | None, max_tokens: int, rounds: int, *, brief_row: Any | None = None,
                 project: Any | None = None, lang: str | None = None,
                 lang_line: str | None = None, story: dict | None = None,
                 spoken_cta: dict | None = None) -> ScriptResult:
    cfg = load_settings("audio")
    vo = cfg.get("voiceover")
    terms = load_settings("selection").get("claim_terms")
    wps = vo["words_per_second_max"] if lang is None else langmod.words_per_second(lang, vo["words_per_second_max"])
    max_sfx = cfg.get("sfx")["max_per_video"]
    voice = voice_rules(story)  # F3x-4: hook angle and text echo, voiceover on only
    prompt, bc_tag = with_brief_context(build_prompt(slots, brief, profile, wps, vo["lead_in_sec"], lang_line,
                                                     story), brief_row, project)
    parts = [TextPart(prompt)]
    history: list[tuple[str, str]] = []
    logs: list[str] = []
    for attempt in range(rounds + 1):
        res = provider.complete_json(system=instruction, parts=parts, schema=audio_schema(), max_tokens=max_tokens,
                                     task=TASK, history=history)
        if res.log_path:
            logs.append(res.log_path)
        errs = validate_audio(res.data, slots, wps, vo["lead_in_sec"], terms, max_sfx, lang, spoken_cta, voice)
        schema_ok = not any(e.startswith("schema:") for e in errs)
        facts = voiceover_fact_warnings(res.data["lines"], brief_row, project) if schema_ok else []
        # unsupported numbers go back only when the context block was sent (RQ2: no extra rounds otherwise)
        fix = errs + (_fact_feedback(facts) if bc_tag else [])
        if not fix or attempt == rounds:
            return ScriptResult(res.data, errs, attempt, logs, res.model_version, bc_tag, facts, lang,
                                None if lang is None else wps)
        history.append((res.raw_text, "Fix these errors and return the complete JSON again:\n"
                        + "\n".join(f"- {e}" for e in fix)))
    raise AssertionError("unreachable")  # pragma: no cover
