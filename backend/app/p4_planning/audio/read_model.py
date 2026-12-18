"""Read-time helpers that the planning narration estimate calls.

Pure: settings only, no DB. They use the current audio.json voiceover_language rates and pauses plus the
spelled-abbreviation mechanism."""
from __future__ import annotations

import re

from app.core.rules import load_settings
from app.p4_planning.audio import naturalness as nat
from app.p4_planning.audio import set_voice


def voice_pace(lang: str, voice: str | None) -> float:
    """The voice's as-read rate against the language's control voice (set_variety_audio voices[].pace, key or
    name); 1.0 for the control voice, an unknown voice or None. Same field and meaning as set_voice.read_floor."""
    return set_voice.voice_pace(lang, voice)


def _lang_cfg() -> dict:
    return load_settings("audio").get("voiceover_language")


def spelled_parts(word: str, lang: str) -> list[str]:
    """The parts of ``word`` (split at hyphens) read letter by letter: all capitals and letters only, at least
    ``min_capitals`` letters or one capital consonant, at most ``max_letters``; none for a language without
    letter_syllables."""
    sa = _lang_cfg().get("spelled_abbreviations") or {}
    if not (sa.get("letter_syllables") or {}).get((lang or "")[:2]):
        return []
    core = re.sub(r"[^\w-]", "", word or "")
    out = []
    for part in (x for x in core.split("-") if x):
        if not (part.isalpha() and part.isupper()) or len(part) > int(sa["max_letters"]):
            continue
        if len(part) >= int(sa["min_capitals"]) or nat.syllables(part, lang) == 0:
            out.append(part)
    return out


def word_extra_syllables(word: str, lang: str) -> int:
    """Syllables a spelled abbreviation adds beyond the N-2 counter (letter_syllables per letter, else default)."""
    sa = _lang_cfg().get("spelled_abbreviations") or {}
    lets = (sa.get("letter_syllables") or {}).get((lang or "")[:2]) or {}
    extra = 0
    for part in spelled_parts(word, lang):
        spoken = sum(int(lets.get(ch.lower(), lets.get("default", 1))) for ch in part)
        extra += max(0, spoken - nat.syllables(part, lang))
    return extra


def text_extra_syllables(text: str, lang: str) -> int:
    return sum(word_extra_syllables(w, lang) for w in (text or "").split())


def word_extra_sec(word: str, lang: str) -> float:
    """The extra time of one word as read (seconds) at the language's control rate
    (voiceover_language.syllables_per_second); 0.0 without a rate or a spelled part."""
    rate = (_lang_cfg().get("syllables_per_second") or {}).get((lang or "")[:2])
    n = word_extra_syllables(word, lang)
    return round(n / float(rate), 4) if n and rate else 0.0


def text_extra_sec(text: str, lang: str) -> float:
    """The extra time of ``text`` as read: its spelled abbreviations at the language rate (the pauses aside)."""
    rate = (_lang_cfg().get("syllables_per_second") or {}).get((lang or "")[:2])
    n = text_extra_syllables(text, lang)
    return round(n / float(rate), 4) if n and rate else 0.0


def copy_measures(text: str, lang: str) -> dict:
    """Plain measures of a script for the rate-probe log (copy style): words, sentences, questions, commas,
    syllables per word (the N-2 counter) and spelled abbreviations."""
    t = re.sub(r"\[[^\]]*\]", " ", text or "").strip()
    words = t.split()
    syl = nat.syllables(t, lang) if words else 0
    return {"words": len(words), "sentences": len(re.findall(r"[.!?](?=\s|$)", t)) or (1 if words else 0),
            "questions": t.count("?"), "commas": t.count(","),
            "syllables_per_word": round(syl / len(words), 3) if words else 0.0,
            "spelled_abbreviations": sum(1 for w in words if spelled_parts(w, lang))}


def overflow_allowance_sec(lang: str, read_sec: float, rate: float) -> float:
    """Seconds of script overflow the voice's landing absorbs.

    ``read_sec`` is the read the overflow is measured on: the sentences before a fixed cut, or the whole script for
    the total. The landing may speed each stretch up by voiceover.take.land.max_stretch, so it absorbs read_sec
    times that, at most voiceover_language.overflow_absorb.max_syllables at ``rate`` (syllables per second). 0.0 for
    no read, no rate or no setting. The caller's slower-take margin covers the read error; this is for the script."""
    if not read_sec or read_sec <= 0 or not rate or rate <= 0:
        return 0.0
    oa = _lang_cfg().get("overflow_absorb") or {}
    ms = float(((load_settings("audio").get("voiceover").get("take") or {}).get("land") or {}).get("max_stretch")
               or 0.0)
    if not oa or ms <= 0:
        return 0.0
    return round(min(read_sec * ms, float(oa["max_syllables"]) / rate), 4)


def early_absorb_sec(lang: str, stretch_texts: list[str], stretch_sec: float, prefix_sec: float,
                     prefix_syllables: int) -> float:
    """Seconds by which the landing can bring a sentence that would start early to its window (audio 1.98).

    ``stretch_texts`` / ``stretch_sec``: the stretch of the read the landing can slow and pause for it (planning
    passes the sentences since the previous anchored sentence); ``prefix_sec`` / ``prefix_syllables``: the whole read
    before it, which keeps the N-2 floor. Sums, from audio.json: each stretch sentence ending in
    take.land.sentence_ends may grow its pause to naturalness max_word_gap_sec less take.land.margin_sec from its
    voiceover_language.pauses_per_mark estimate; the stretch may slow by take.land.max_stretch, but the read before
    the sentence not below the N-2 floor (naturalness syllables_per_sec min for the language); plus the first
    take.land.relax_sec step, which the landing accepts and reports. 0.0 with the landing off."""
    au = load_settings("audio")
    land = (au.get("voiceover").get("take") or {}).get("land") or {}
    if not land.get("enabled"):
        return 0.0
    limits = nat.limits_for(au.get("naturalness")["limits"], lang)
    cap = float(limits["max_word_gap_sec"]["max"]) - float(land.get("margin_sec", 0.0))
    marks = (_lang_cfg().get("pauses_per_mark") or {}).get((lang or "")[:2]) or {}
    ends = land.get("sentence_ends", ".?!")
    pauses = 0.0
    for t in stretch_texts:
        t = (t or "").strip()
        if t and t[-1] in ends:
            pauses += max(0.0, cap - float(marks.get(t[-1], marks.get("sentence_end", 0.0))))
    floor = float(limits["syllables_per_sec"]["min"])
    slow = 0.0
    if stretch_sec > 0 and floor > 0:
        slow = max(0.0, min(stretch_sec * float(land.get("max_stretch", 0.0)),
                            prefix_syllables / floor - prefix_sec))
    relax = float((land.get("relax_sec") or [0.0])[0])
    return round(pauses + slow + relax, 4)
