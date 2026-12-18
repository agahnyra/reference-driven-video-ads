"""F5c voiceover language (F5c design §5): the voiceover follows the brief language.

BRIEF.language holds it; options and default are in brief_context.json -> language. The script prompt gets the
language through the brief_context.md block (p1_brief.context, appended for a non-default language); the TTS request
and the voiceover subtitles use the same code. A BRIEF.voiceover.lang set explicitly wins for the voiceover only,
with a warning when it differs from the brief language.

audio.json -> voiceover_language holds the per-language speaking-rate limits; a value not calibrated yet is listed
under ``placeholders`` (F5c G-4) and is reported as such, never as a measured value. Claim terms (R9) of the
language come from selection.json claim_terms_language, matched by the shared copycheck helper."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.core.rules import load_settings
from app.p1_brief.context import language_info

REF = "F5c §5 decision 1 (voiceover follows BRIEF.language, Ç-35)"


@dataclass(frozen=True)
class VoiceLanguage:
    code: str  # ISO 639-1, e.g. "en" or "tr"
    source: str  # "voiceover.lang" | "brief.language" | "default"
    brief_language: str
    warnings: list[dict] = field(default_factory=list)

    @property
    def overrides_brief(self) -> bool:
        return self.code != self.brief_language


def _norm(v: Any) -> str | None:
    s = str(v).strip().lower()[:2] if v is not None else ""
    return s or None


def _source() -> str:
    return load_settings("audio").items["voiceover_language"]["source"]


def resolve(brief_row: Any | None) -> VoiceLanguage:
    """BRIEF.voiceover.lang when set, else BRIEF.language, else the brief_context.json default."""
    raw = getattr(brief_row, "language", None) if brief_row is not None else None
    brief_lang = language_info(raw)["code"]
    vo = (getattr(brief_row, "voiceover", None) or {}) if brief_row is not None else {}
    vo_lang = _norm(vo.get("lang")) if isinstance(vo, dict) else None
    warnings: list[dict] = []
    if vo_lang and vo_lang != brief_lang:
        try:
            language_info(vo_lang)
            supported = True
        except ValueError:
            supported = False
        warnings.append({"ref": REF, "rule": "voiceover_language", "level": "warning", "source": _source(),
                         "check": "language_mismatch" if supported else "unsupported_language",
                         "voiceover_lang": vo_lang, "brief_language": brief_lang,
                         "message": (f"voiceover language '{vo_lang}' (brief voiceover settings) differs from the "
                                     f"brief language '{brief_lang}'; the voiceover and its subtitles use "
                                     f"'{vo_lang}'") if supported else
                                    (f"voiceover language '{vo_lang}' is not a brief language option; the voiceover "
                                     f"uses the brief language '{brief_lang}'")})
        if not supported:
            vo_lang = None
    if vo_lang:
        return VoiceLanguage(vo_lang, "voiceover.lang", brief_lang, warnings)
    return VoiceLanguage(brief_lang, "brief.language" if raw else "default", brief_lang, warnings)


def override_line(vl: VoiceLanguage) -> str | None:
    """The audio_plan data line for an explicit voiceover language that differs from the brief language (the
    brief_context block names the brief language for all copy). None otherwise, so the prompt is unchanged."""
    if not vl.overrides_brief:
        return None
    name = language_info(vl.code)["prompt_name"]
    return (f"Voiceover language: {name}. The user chose {name} for the voiceover lines only; it overrides the "
            "language of all copy for the voiceover.")


def words_per_second(code: str, base: float) -> float:
    """The language's speaking-rate limit, or the voiceover default ``base`` when the language has none."""
    return float(load_settings("audio").get("voiceover_language")["words_per_second_max"].get(code, base))


def placeholder_notes(code: str) -> list[str]:
    """Settings of this language that are placeholders until calibrated (F5c G-4)."""
    return [p for p in load_settings("audio").get("voiceover_language")["placeholders"] if p.endswith(f".{code}")]


def language_claim_hits(text: str, code: str) -> list[str]:
    """Claim terms of the language (selection.json claim_terms_language[code], its own match mode), matched with
    the shared Turkish-aware helper of the on-screen text check. The base claim_terms are checked separately and
    unchanged (validate_audio)."""
    from app.p4_planning.copycheck import CLAIMS, claim_hits

    cfg = load_settings("selection")
    entry = (cfg.get(CLAIMS) if CLAIMS in cfg.items else {}).get(code)
    return claim_hits(text, entry["terms"], entry.get("match", "word")) if entry else []


def line_language_error(text: str, lang: str) -> str | None:
    """The language a voiceover line clearly reads as when it is not ``lang``, else None (F5c G-3).

    The cues and the margin are those of the on-screen text check (selection.json rule_text_language), so a short or
    name-only line is never flagged. audio.json script_language turns the check on for the script."""
    from app.p4_planning.copycheck import LANGUAGE, detect_language

    if not load_settings("audio").get("script_language")["enabled"]:
        return None
    sel = load_settings("selection")
    if LANGUAGE not in sel.items:
        return None
    r = sel.get(LANGUAGE)
    found, why = detect_language(text, r["cues"], r["min_margin"])
    if found and found != lang:
        return f"reads as {language_info(found)['prompt_name']} ({', '.join(repr(w) for w in why)})"
    return None
