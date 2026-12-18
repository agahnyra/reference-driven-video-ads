"""Brief and project context for the copy-writing tasks (R1, UC01, R8, R9).

- `brief_context`: the non-empty user text of a brief and its project, and the brief language (pure).
- `context_block` / `with_brief_context`: the instruction partial brief_context.md plus the context, for a
  copy-writing prompt. Appended ONLY when the user wrote one of the context fields (settings user_text_fields) or
  chose a language other than the default, so prompts stay byte-identical otherwise and the behaviour
  evaluated in RQ2 does not change; returns the instruction version for the model-output record (R8).
- `fact_check`: deterministic check of generated copy (on-screen text, headline, voiceover line). Rule:
  every number must appear in the brief/project text, the CTA, or the product or brand name (R9). Turkish and
  English number forms (1.000, 4,5, %50, 10 bin, 2 million, 31.08.2026, 31 Ağustos 2026) are normalised.

Never used by clip or reference analysis: those tasks only observe, and their prompts stay
unchanged for the RQ1 evaluation.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from app.core.rules import Settings, load_instruction, load_settings

SETTINGS = "brief_context"
INSTRUCTION = "brief_context"
BRIEF_KEYS = ("product_name", "brand_name", "purpose", "target_audience", "avoid")
LABELS = {"language": "Language of all copy", "product_name": "Product", "brand_name": "Brand",
          "purpose": "Purpose of this ad (key message)", "target_audience": "Target audience",
          "avoid": "Must not say or show",
          "project_description": "About the product", "project_facts": "Verified product facts"}


def _text(v: Any) -> str | None:
    if v is None:
        return None
    v = str(v).strip()
    return v or None


def language_info(code: str | None, cfg: Settings | None = None) -> dict:
    """{code, label, prompt_name} of a brief language; a missing code is the settings default."""
    lang = (cfg or load_settings(SETTINGS)).get("language")
    code = code or lang["default"]
    opt = lang["options"].get(code)
    if opt is None:
        raise ValueError(f"unknown brief language {code!r}; allowed: {sorted(lang['options'])}")
    return {"code": code, "label": opt["label"], "prompt_name": opt["prompt_name"]}


def brief_context(brief: Any | None, project: Any | None, cfg: Settings | None = None) -> dict:
    """`language` ({code, label, prompt_name}; the default when there is no brief) and only the non-empty items:
    product_name, brand_name, purpose, target_audience, avoid (brief), project_description, project_facts
    (project). Facts are stripped and empty ones dropped."""
    ctx: dict = {"language": language_info(getattr(brief, "language", None) if brief is not None else None, cfg)}
    for k in BRIEF_KEYS:
        v = _text(getattr(brief, k, None)) if brief is not None else None
        if v:
            ctx[k] = v
    if project is not None:
        d = _text(getattr(project, "description", None))
        if d:
            ctx["project_description"] = d
        facts = [t for t in (_text(f) for f in (getattr(project, "facts", None) or [])) if t]
        if facts:
            ctx["project_facts"] = facts
    return ctx


def has_user_text(ctx: dict, cfg: Settings | None = None) -> bool:
    cfg = cfg or load_settings(SETTINGS)
    return any(ctx.get(k) for k in cfg.get("user_text_fields"))


def non_default_language(ctx: dict, cfg: Settings | None = None) -> bool:
    cfg = cfg or load_settings(SETTINGS)
    lang = ctx.get("language")
    return bool(lang) and lang["code"] != cfg.get("language")["default"]


def needs_block(ctx: dict, cfg: Settings | None = None) -> bool:
    """The block is appended when the user wrote context text or chose a non-default language."""
    return has_user_text(ctx, cfg) or non_default_language(ctx, cfg)


def render_context(ctx: dict) -> str:
    lines = ["Brief context:"]
    if ctx.get("language"):
        lines.append(f"- {LABELS['language']}: {ctx['language']['prompt_name']}")
    for k in ("product_name", "brand_name", "purpose", "target_audience", "avoid", "project_description"):
        if ctx.get(k):
            lines.append(f"- {LABELS[k]}: {ctx[k]}")
    if ctx.get("project_facts"):
        lines.append(f"- {LABELS['project_facts']}:")
        lines += [f"  - {f}" for f in ctx["project_facts"]]
    else:
        lines.append(f"- {LABELS['project_facts']}: (none given)")
    return "\n".join(lines)


def context_block(brief: Any | None, project: Any | None, cfg: Settings | None = None) -> tuple[str, str | None]:
    """(block_text, instruction tag) — ("", None) when the user wrote none of the context fields and the language is
    the default."""
    ctx = brief_context(brief, project, cfg)
    if not needs_block(ctx, cfg):
        return "", None
    ins = load_instruction(INSTRUCTION)
    return f"{ins.text}\n\n{render_context(ctx)}", ins.tag


def with_brief_context(prompt: str, brief: Any | None, project: Any | None,
                       cfg: Settings | None = None) -> tuple[str, str | None]:
    """The prompt with the block appended after a blank line, and the instruction tag to record (R8). Without
    user text and with the default language the prompt is returned unchanged (byte-identical) and the tag is
    None."""
    block, tag = context_block(brief, project, cfg)
    return (f"{prompt}\n\n{block}" if block else prompt), tag


# ----------------------------------------------------------------------------- fact check (R9)
_NUM = re.compile(
    r"(?<![\d.,])"
    r"(?P<num>\d{1,3}(?:(?P<sep>[.,])\d{3})(?:(?P=sep)\d{3})*(?![.,]?\d)|\d+(?:[.,]\d+)?)"
    r"(?P<suffix>[A-Za-z](?![A-Za-z]))?")


_DATE = re.compile(r"(?<![\d.,/])(?P<a>\d{1,2})(?P<sep>[./])(?P<b>\d{1,2})(?P=sep)(?P<y>\d{4})(?![\d])")
_WORD_AFTER = re.compile(r"[ \u00a0]*(?P<w>[^\W\d_]+)")
_NUM_BEFORE = re.compile(r"\d\.?[ \u00a0]+$")
_NUM_AFTER = re.compile(r",?[ \u00a0]+\d")


@dataclass(frozen=True)
class NumberToken:
    raw: str
    value: Decimal
    start: int


def _lower_forms(word: str) -> set[str]:
    """Lower case both ways: plain and Turkish (I -> ı, İ -> i), so 'MİLYON' and 'MILLION' both match."""
    return {word.lower(), word.replace("İ", "i").replace("I", "ı").lower()}


def _word_multipliers(fc: dict) -> dict[str, Decimal]:
    """Every form of the number words (word + one of its suffixes) -> multiplier, all languages at once, so a
    Turkish line is checked against English facts and the other way round."""
    out: dict[str, Decimal] = {}
    for words in (fc.get("word_multipliers") or {}).values():
        for w, spec in words.items():
            for suf in spec["suffixes"]:
                out[(w + suf).lower()] = Decimal(str(spec["value"]))
    return out


def _month_regex(fc: dict) -> tuple[re.Pattern | None, dict[str, int]]:
    months: dict[str, int] = {}
    for names in (fc.get("month_names") or {}).values():
        for i, n in enumerate(names):
            months[n.lower()] = i + 1
    if not months:
        return None, months
    alt = "|".join(re.escape(n) for n in sorted(months, key=len, reverse=True))
    return re.compile(rf"(?<![^\W\d_])(?P<m>{alt})(?![^\W\d_])", re.IGNORECASE), months


def number_tokens(text: str, cfg: Settings | None = None) -> list[NumberToken]:
    """Numbers in a text, normalised (Turkish and English forms):
    - thousands separators removed (1.000 / 1,000), decimal comma read as a point (4,5); %50 and 50% give 50;
    - k/m/b suffixes multiplied (10K = 10000) and number words too (10 bin, 1 milyondan, 2 million);
    - a numeric date (31.08.2026, 08/31/2026) gives its day, month and year as three numbers;
    - a month name next to a number (31 Ağustos 2026, August 31) counts as its month number (8).
    Suffixes, number words and month names come from settings (fact_check)."""
    cfg = cfg or load_settings(SETTINGS)
    fc = cfg.get("fact_check")
    mult = {k.lower(): Decimal(str(v)) for k, v in fc["suffix_multipliers"].items()}
    words = _word_multipliers(fc)
    month_re, months = _month_regex(fc)
    text = text or ""
    out: list[NumberToken] = []
    dates: list[tuple[int, int]] = []
    for m in _DATE.finditer(text):
        dates.append(m.span())
        out += [NumberToken(m.group(g), Decimal(m.group(g)), m.start(g)) for g in ("a", "b", "y")]
    for m in _NUM.finditer(text):
        if any(a <= m.start() < b for a, b in dates):
            continue
        num = m.group("num")
        val = Decimal(num.replace(m.group("sep"), "")) if m.group("sep") else Decimal(num.replace(",", "."))
        raw = num
        suf = (m.group("suffix") or "").lower()
        if suf in mult:
            val, raw = val * mult[suf], num + m.group("suffix")
        elif not suf:
            w = _WORD_AFTER.match(text, m.end())
            hit = next((words[f] for f in _lower_forms(w.group("w")) if f in words), None) if w else None
            if hit is not None:
                val, raw = val * hit, text[m.start():w.end()]
        out.append(NumberToken(raw, val, m.start()))
    if month_re is not None:
        for m in month_re.finditer(text):
            if _NUM_BEFORE.search(text[max(0, m.start() - 8):m.start()]) or _NUM_AFTER.match(text, m.end()):
                n = next(months[f] for f in _lower_forms(m.group("m")) if f in months)
                out.append(NumberToken(m.group("m"), Decimal(n), m.start()))
    return sorted(out, key=lambda t: t.start)


def _support_texts(ctx: dict, fields: Iterable[str], extra: Iterable[str | None]) -> list[str]:
    texts: list[str] = []
    for k in fields:
        v = ctx.get(k)
        if isinstance(v, list):
            texts += [str(x) for x in v]
        elif v:
            texts.append(str(v))
    return texts + [str(x) for x in extra if x]


def _close(a: Decimal, b: Decimal, abs_tol: Decimal, rel_tol: Decimal) -> bool:
    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))


def fact_check(text: str, ctx: dict, cfg: Settings | None = None, *, extra: Iterable[str | None] = ()) -> list[dict]:
    """Issues of one piece of generated copy. `ctx` is `brief_context(...)`; `extra` adds supporting text that
    is not part of the context block, such as the brief's CTA text. 'avoid' never supports a number."""
    cfg = cfg or load_settings(SETTINGS)
    fc = cfg.get("fact_check")
    if "unsupported_number" not in fc["rules"]:
        return []
    abs_tol, rel_tol = Decimal(str(fc["abs_tolerance"])), Decimal(str(fc["rel_tolerance"]))
    support = [t.value for s in _support_texts(ctx, fc["support_fields"], extra) for t in number_tokens(s, cfg)]
    issues = []
    for tok in number_tokens(text, cfg):
        if not any(_close(tok.value, v, abs_tol, rel_tol) for v in support):
            issues.append({"rule": "unsupported_number", "severity": fc["severity"], "token": tok.raw,
                           "start": tok.start,
                           "message": f"'{tok.raw}' does not appear in the brief, the project information, the CTA "
                                      "or the product or brand name (R9: no unverified claims)"})
    return issues
