"""F5b music description. Code fixes the length, the BPM target and the sections from the approved
storyboard; the model (task ``music_prompt``) only writes style words for the whole track and for each section.
Code checks the answer (schema, section names and order, word counts, no vocal terms) and builds the provider
arguments; errors go back to the model at most twice (T3.5)."""
from __future__ import annotations

import json
import re
import statistics
from dataclasses import asdict, dataclass

from jsonschema import Draft202012Validator

from app.core.rules import load_settings

TASK = "music_prompt"


@dataclass
class Section:
    name: str       # intro | build | peak | outro
    start: float
    end: float
    roles: list[str]

    @property
    def length(self) -> float:
        return round(self.end - self.start, 3)

    def as_dict(self) -> dict:
        return {**asdict(self), "length": self.length}


# ----------------------------------------------------------------------------- code decisions (pure)
def sections_from_timeline(roles: list[str], lengths: list[float], section_of_role: dict[str, str],
                           min_section_sec: float, tail_sec: float = 0.0) -> list[Section]:
    """Consecutive slots of the same section merge. A section shorter than ``min_section_sec`` first moves its end
    into the next section, then its start into the previous one (so the peak keeps its start on the climax), as long
    as that neighbour stays at least ``min_section_sec``; otherwise it merges with a neighbour (the peak keeps its
    name). The tail goes to the last section."""
    secs: list[Section] = []
    t = 0.0
    for role, ln in zip(roles, lengths, strict=True):
        name = section_of_role.get(role, "build")
        if secs and secs[-1].name == name:
            secs[-1].end = round(t + ln, 3)
            secs[-1].roles.append(role)
        else:
            secs.append(Section(name, round(t, 3), round(t + ln, 3), [role]))
        t += ln
    if secs and tail_sec > 0:
        secs[-1].end = round(secs[-1].end + tail_sec, 3)
    i = 0
    while i < len(secs) and len(secs) > 1:
        s = secs[i]
        short = round(min_section_sec - s.length, 3)
        if short <= 0:
            i += 1
            continue
        nxt = secs[i + 1] if i + 1 < len(secs) else None
        prv = secs[i - 1] if i > 0 else None
        if nxt is not None and nxt.length - short >= min_section_sec:
            s.end = nxt.start = round(s.end + short, 3)
            i += 1
        elif prv is not None and prv.length - short >= min_section_sec:
            s.start = prv.end = round(s.start - short, 3)
            i += 1
        else:
            j = i + 1 if nxt is not None and (prv is None or nxt.length <= prv.length) else i - 1
            a, b = (secs[min(i, j)], secs[max(i, j)])
            keep = "peak" if "peak" in (a.name, b.name) else (a.name if a.length >= b.length else b.name)
            secs[min(i, j):max(i, j) + 1] = [Section(keep, a.start, b.end, a.roles + b.roles)]
            i = max(0, min(i, j) - 1)
    return secs


def target_bpm(slot_lengths: list[float], bpm_range: tuple[float, float], beats_per_cut: list[int],
               preferred: float, profile_bpm: float | None = None) -> tuple[float, str]:
    """Tempo target. An approved reference profile tempo inside the range wins; otherwise the tempo that puts the
    median cut on a whole number of beats (``beats_per_cut``), closest to ``preferred``; clamped to the range."""
    lo, hi = bpm_range
    if profile_bpm and lo <= profile_bpm <= hi:
        return round(float(profile_bpm), 1), "profile"
    lengths = [x for x in slot_lengths if x > 0]
    if not lengths:
        return round(float(preferred), 1), "preferred"
    med = statistics.median(lengths)
    cands = [60.0 * k / med for k in beats_per_cut]
    inside = [c for c in cands if lo <= c <= hi]
    if inside:
        return round(min(inside, key=lambda c: abs(c - preferred)), 1), "cut_grid"
    best = min(cands, key=lambda c: min(abs(c - lo), abs(c - hi)))
    return round(min(max(best, lo), hi), 1), "clamped"


# ----------------------------------------------------------------------------- model answer
def prompt_schema() -> dict:
    words = {"type": "array", "items": {"type": "string"}}
    return {
        "type": "object", "additionalProperties": False,
        "required": ["summary", "global_styles", "negative_styles", "sections"],
        "properties": {
            "summary": {"type": "string"},
            "global_styles": words,
            "negative_styles": words,
            "sections": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["name", "styles"],
                "properties": {"name": {"type": "string"}, "styles": words}}},
        },
    }


def build_prompt(brief: dict, sections: list[Section], bpm: float, duration: float, plan_info: dict,
                 profile: dict | None, style_profile: str | None) -> str:
    lines = [f"Product: {brief['product_name']} · Brand: {brief['brand_name']} · Goal: {brief['goal']}",
             f"Call to action: {brief.get('cta_text') or '(none)'}",
             f"Track length: {duration:.1f} s · tempo: {bpm:.0f} BPM (fixed by code) · instrumental only"]
    if style_profile:
        lines.append(f"Editing style profile: {style_profile}")
    if profile:
        lines.append(f"Reference profile: dominant emotion {profile.get('dominant_emotion')}, "
                     f"music tempo {profile.get('music_tempo')} BPM")
    if plan_info.get("story"):
        lines.append(f"Storyline: {plan_info['story']}")
    lines.append("\nSections (fixed by code; write styles for each, same names, same order):")
    for s in sections:
        lines.append(f"- {s.name}: {s.start:.1f}–{s.end:.1f} s ({s.length:.1f} s) · storyboard roles: "
                     f"{', '.join(s.roles)}")
    if plan_info.get("slots"):
        lines.append("\nStoryboard:")
        for sl in plan_info["slots"]:
            lines.append(f"slot {sl['number']} · {sl['role']} · {sl['length']:.2f} s · {sl.get('description') or ''}")
    return "\n".join(lines)


def _n_words(s: str) -> int:
    return len(re.findall(r"\S+", s))


def validate_prompt(answer: dict, sections: list[Section], cfg: dict) -> list[str]:
    errs = [f"schema: {e.message}" for e in Draft202012Validator(prompt_schema()).iter_errors(answer)]
    if errs:
        return errs
    names = [s.name for s in sections]
    got = [s["name"] for s in answer["sections"]]
    if got != names:
        errs.append(f"sections must be exactly {names} in this order (got {got})")
    forbidden = [w.lower() for w in cfg["forbidden_positive_terms"]]
    groups = [("global_styles", answer["global_styles"])] + [
        (f"section {s['name']}", s["styles"]) for s in answer["sections"]]
    for where, styles in groups:
        if where == "global_styles" and not styles:
            errs.append("global_styles is empty")
        if len(styles) > cfg["max_styles"]:
            errs.append(f"{where}: at most {cfg['max_styles']} styles")
        for st in styles:
            if _n_words(st) > cfg["max_style_words"]:
                errs.append(f"{where}: '{st}' has more than {cfg['max_style_words']} words")
            low = st.lower()
            hit = [w for w in forbidden if re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", low)]
            if hit:
                errs.append(f"{where}: '{st}' asks for {hit}; the track is instrumental")
            if re.search(r"\d+\s*bpm", low):
                errs.append(f"{where}: '{st}' sets a tempo; code fixes the tempo")
    if len(answer["negative_styles"]) > cfg["max_styles"]:
        errs.append(f"negative_styles: at most {cfg['max_styles']} styles")
    return errs


# ----------------------------------------------------------------------------- provider arguments (pure)
def _dedupe(xs: list[str]) -> list[str]:
    seen, out = set(), []
    for x in xs:
        k = x.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(x.strip())
    return out


def voiced_styles(voiced: bool) -> tuple[list[str], list[str]]:
    """(positive, negative) global styles code adds under a voiceover (N-6): the bed under the voice is continuous,
    not a stop-time groove. Voiceover off: none (RQ2)."""
    vs = load_settings("audio").get("music_generation").get("voiced_styles_always") or {}
    return (list(vs.get("positive") or []), list(vs.get("negative") or [])) if voiced else ([], [])


def text_prompt(answer: dict, sections: list[Section], bpm: float, duration: float, voiced: bool = False) -> str:
    """One prompt string for models without a section plan."""
    by = _with_fixed({s["name"]: s["styles"] for s in answer["sections"]})
    pos, negv = voiced_styles(voiced)
    parts = [", ".join(_dedupe(answer["global_styles"] + pos))
             + f". Instrumental, {bpm:.0f} BPM, {duration:.0f} seconds."]
    parts.append("Structure: " + "; ".join(
        f"{s.name} {s.start:.0f}-{s.end:.0f}s: {', '.join(by.get(s.name, []))}" for s in sections) + ".")
    neg = _dedupe(answer["negative_styles"] + load_settings("audio").get("music_generation")["negative_always"]
                  + negv)
    parts.append("No " + ", no ".join(neg) + ".")
    return " ".join(parts)


def _with_fixed(by: dict[str, list[str]]) -> dict[str, list[str]]:
    """G9: code adds ``music_generation.section_styles_always`` to its sections (the peak
    opens on a clear drop, the outro ends on a hard final hit), whatever the model wrote."""
    fixed = load_settings("audio").get("music_generation").get("section_styles_always") or {}
    return {**by, **{k: _dedupe(by.get(k, []) + v) for k, v in fixed.items() if k in by}}


def composition_plan(answer: dict, sections: list[Section], bpm: float, voiced: bool = False) -> dict:
    """ElevenLabs music composition plan: section durations come from code (sum = track length)."""
    neg_always = load_settings("audio").get("music_generation")["negative_always"]
    pos, negv = voiced_styles(voiced)
    by = _with_fixed({s["name"]: s["styles"] for s in answer["sections"]})
    secs = []
    for s in sections:
        secs.append({"section_name": s.name, "positive_local_styles": _dedupe(by.get(s.name, [])),
                     "negative_local_styles": [], "duration_ms": int(round(s.length * 1000)), "lines": []})
    return {"positive_global_styles": _dedupe(answer["global_styles"] + pos + ["instrumental", f"{bpm:.0f} bpm"]),
            "negative_global_styles": _dedupe(answer["negative_styles"] + neg_always + negv),
            "sections": secs}


def generation_args(model: str, answer: dict, sections: list[Section], bpm: float, duration: float,
                    seed: int | None = None, voiced: bool = False) -> dict:
    spec = load_settings("audio").get("fal_music")["models"][model]
    d = min(max(duration, spec["min_sec"]), spec["max_sec"])
    if spec.get("composition_plan"):
        return {"composition_plan": composition_plan(answer, sections, bpm, voiced),
                "output_format": "mp3_44100_128"}
    args: dict = {"prompt": text_prompt(answer, sections, bpm, d, voiced)}
    if spec.get("duration_arg"):
        args[spec["duration_arg"]] = int(round(d * spec["duration_scale"]))
    if spec.get("instrumental_arg"):
        args[spec["instrumental_arg"]] = True
    if spec.get("negative_arg"):
        args[spec["negative_arg"]] = ", ".join(_dedupe(load_settings("audio").get("music_generation")["negative_always"]
                                                       + voiced_styles(voiced)[1]))
    if spec.get("seed_arg") and seed is not None:
        args[spec["seed_arg"]] = seed
    return args


def estimate_cost(model: str, arguments: dict) -> float | None:
    """Pre-run estimate from fal.json pricing; the run itself logs the final estimate."""
    from app.core.fal import estimate_cost as fal_estimate
    from app.core.fal import fal_settings

    # composition-plan length (sum of section durations) is handled by app.core.fal.estimate_cost
    return fal_estimate(model, arguments, {}, fal_settings()["pricing"]).get("est_cost_usd")


def summary_json(answer: dict) -> str:
    return json.dumps(answer, ensure_ascii=False)
