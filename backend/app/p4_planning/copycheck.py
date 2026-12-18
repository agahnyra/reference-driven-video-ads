"""Brief context and fact check of the plan's copy (R8, R9, UC12, T3.5).

- `BriefContext`: what the copy-writing calls (concept, selection) get: a prompt wrapper that appends the
  brief_context.md block through `with_brief_context`, and the instruction tag to record (None when the user wrote
  none of these fields: the prompts stay byte-identical, so the configuration evaluated in RQ2 stays fixed).
- `text_issues`: p1_brief `fact_check` on every slot's on-screen text, as plan warnings (rule "fact_check").
- `correction_lines`: the lines sent back to the model in a correction round for unsupported numbers.
- `claim_issues` / `language_issues` (BRIEF.language): the claim terms of the brief language (selection.json
  claim_terms_language; the base claim_terms stay in rules.check_plan) and a cheap cue check that the text is in
  the brief language (rule_text_language). Both are warnings only.

The check is deterministic code; the model never judges its own copy.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from app.core.rules import Settings, load_settings
from app.p1_brief.context import brief_context, fact_check, language_info, with_brief_context
from app.p4_planning.rules import Issue, PlannedSlot

RULE = "fact_check"
CLAIMS = "claim_terms_language"
LANGUAGE = "rule_text_language"


@dataclass(frozen=True)
class FactIssue(Issue):
    token: str = ""


@dataclass
class BriefContext:
    brief: Any
    project: Any
    tag: str | None
    ctx: dict
    extra: list[str]

    def wrap(self, prompt: str) -> str:
        """The prompt with the brief context block (unchanged without user text)."""
        return with_brief_context(prompt, self.brief, self.project)[0]

    @property
    def wrapper(self) -> Callable[[str], str] | None:
        return self.wrap if self.tag else None


def _resolve(path: str, brief: Any, project: Any) -> str | None:
    head, *rest = path.split(".")
    if head == "brief":
        v: Any = getattr(brief, rest[0], None) if brief is not None and rest else None
    elif head == "brand_kit":
        v = (getattr(project, "brand_kit", None) or {}) if project is not None else {}
        for k in rest:
            v = v.get(k) if isinstance(v, dict) else None
    else:
        raise ValueError(f"selection.json fact_check.extra_support: unknown field '{path}'")
    return str(v) if v not in (None, "") else None


def for_plan(brief: Any, project: Any, cfg: Settings | None = None) -> BriefContext:
    cfg = cfg or load_settings("selection")
    _, tag = with_brief_context("", brief, project)
    paths = cfg.get(RULE)["extra_support"] if RULE in cfg.items else []
    extra = [t for t in (_resolve(p, brief, project) for p in paths) if t]
    return BriefContext(brief, project, tag, brief_context(brief, project), extra)


def text_issues(texts: Iterable[tuple[int, str | None]], ctx: dict, extra: Iterable[str],
                cfg: Settings | None = None, bcfg: Settings | None = None) -> list[FactIssue]:
    """One warning per unsupported number; ``texts`` are (0-based slot index, on-screen text)."""
    cfg = cfg or load_settings("selection")
    if RULE not in cfg.items:
        return []
    bcfg = bcfg or load_settings("brief_context")
    level = bcfg.get("fact_check")["severity"]
    extra = list(extra)
    out = []
    for idx, text in texts:
        if not text:
            continue
        for f in fact_check(text, ctx, bcfg, extra=extra):
            out.append(FactIssue(RULE, level, [idx], f"slot {idx + 1} on-screen text: {f['message']}",
                                 cfg.source(RULE), cfg.ref(RULE), token=f["token"]))
    return out


def fold(text: str) -> str:
    """Case fold that treats Turkish I/İ/ı/i alike, so terms and cues match in either language."""
    return text.replace("İ", "i").replace("I", "i").lower().replace("ı", "i")


def claim_hits(text: str, terms: Iterable[str], match: str = "word") -> list[str]:
    """Claim terms found in ``text``; ``prefix`` lets a term take suffixes (Turkish: garantili-dir, en iyi-si)."""
    t = fold(text)
    tail = "" if match == "prefix" else r"(?!\w)"
    return [w for w in terms if re.search(rf"(?<!\w){re.escape(fold(w))}{tail}", t)]


def claim_terms_hits(text: str, language: str | None, cfg: Settings | None = None) -> list[str]:
    """All claim terms in ``text`` for a brief language: the base claim_terms (every language, whole words) plus
    claim_terms_language[language] with its own match mode. Case folding is Turkish-aware and shared with the
    audio module's voiceover check."""
    cfg = cfg or load_settings("selection")
    hits = claim_hits(text, cfg.get("claim_terms"))
    lang = (cfg.get(CLAIMS) if CLAIMS in cfg.items else {}).get(language or "")
    if lang:
        hits += [w for w in claim_hits(text, lang["terms"], lang.get("match", "word")) if w not in hits]
    return hits


def detect_language(text: str, cues: dict, min_margin: int = 1, strip: Iterable[str | None] = ()) -> tuple[
        str | None, list[str]]:
    """(language code, the cues that decided it) or (None, []) when the cues do not clearly point to one language.
    Score per language: stopword hits + 1 if any of its specific letters occurs. Names are removed first."""
    for name in strip:
        if name:
            text = re.sub(re.escape(name), " ", text, flags=re.IGNORECASE)
    words = re.findall(r"[^\W\d_]+", fold(text))
    scores, why = {}, {}
    for code, cue in cues.items():
        stop = {fold(w) for w in cue.get("stopwords", [])}
        hits = [w for w in words if w in stop]
        chars = sorted({ch for ch in text if ch in cue.get("chars", "")})
        scores[code], why[code] = len(hits) + (1 if chars else 0), hits + chars
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    if not ranked or ranked[0][1] == 0 or (len(ranked) > 1 and ranked[0][1] - ranked[1][1] < min_margin):
        return None, []
    return ranked[0][0], why[ranked[0][0]]


def _code(ctx: dict) -> str | None:
    return (ctx.get("language") or {}).get("code")


def claim_issues(texts: Iterable[tuple[int, str | None]], ctx: dict, cfg: Settings | None = None) -> list[Issue]:
    """Claim terms of the brief language (R9, warning); the English base list is checked by rules.check_plan."""
    cfg = cfg or load_settings("selection")
    lang = (cfg.get(CLAIMS) if CLAIMS in cfg.items else {}).get(_code(ctx) or "")
    if not lang:
        return []
    out = []
    for idx, text in texts:
        hit = claim_hits(text or "", lang["terms"], lang.get("match", "word"))
        if hit:
            out.append(Issue("r9_claim", "warning", [idx], f"slot {idx + 1}: on-screen text contains claim term(s) "
                             f"{hit}; confirm the claim is verified", cfg.source(CLAIMS), cfg.ref(CLAIMS)))
    return out


def language_issues(texts: Iterable[tuple[int, str | None]], ctx: dict, cfg: Settings | None = None) -> list[Issue]:
    """A warning when a slot's text clearly reads as another language than the brief's."""
    cfg = cfg or load_settings("selection")
    code = _code(ctx)
    if LANGUAGE not in cfg.items or not code:
        return []
    r = cfg.get(LANGUAGE)
    out = []
    for idx, text in texts:
        if not text:
            continue
        found, why = detect_language(text, r["cues"], r["min_margin"],
                                     strip=(ctx.get("product_name"), ctx.get("brand_name")))
        if found and found != code:
            out.append(Issue("text_language", r["level"], [idx],
                             f"slot {idx + 1}: on-screen text reads as {language_info(found)['prompt_name']} "
                             f"({', '.join(repr(w) for w in why)}), but the brief language is "
                             f"{ctx['language']['prompt_name']}", cfg.source(LANGUAGE), cfg.ref(LANGUAGE)))
    return out


def plan_text_issues(planned: list[PlannedSlot], bc: BriefContext, cfg: Settings | None = None) -> list[Issue]:
    texts = [(p.index, p.on_screen_text) for p in planned]
    # selection.json headline_rules: the step counter of a numbered concept ("3 adımda kur" over three
    # numbered steps) and the step numbers up to it are the ad's own structure, not an unsupported fact
    n = len({p.number for p in planned if p.number})
    extra = [*bc.extra, *(str(k) for k in range(1, n + 1))]
    return [*text_issues(texts, bc.ctx, extra, cfg), *claim_issues(texts, bc.ctx, cfg),
            *language_issues(texts, bc.ctx, cfg)]


def corrects(bc: BriefContext, cfg: Settings | None = None) -> bool:
    """Unsupported numbers go back to the model only when it was given the brief context; otherwise the calls stay
    as evaluated in RQ2."""
    cfg = cfg or load_settings("selection")
    return bool(bc.tag) and RULE in cfg.items and bool(cfg.get(RULE)["correction"])


def correction_lines(issues: Iterable[Issue]) -> list[str]:
    return [f"- {RULE}: slot {i.slots[0] + 1}: number '{getattr(i, 'token', '')}' in on_screen_text is not in the "
            "brief or the verified product facts; remove it or use a stated fact" for i in issues if i.rule == RULE]
