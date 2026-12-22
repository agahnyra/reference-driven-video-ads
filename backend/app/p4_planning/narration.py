"""Continuous narration for a plan (naturalness checks N-1 and N-2).

The voiceover is one read for the whole ad, stored in ``plan_meta.voiceover`` (the contract with the audio module).
The model writes the script as ordered sentences; each sentence either starts on a slot (its anchor) or flows on
from the one before. Code checks the script and sends errors back at most twice (T3.5): the syllable budget for the
video (N-2: the language's syllable rate), that every group of sentences fits the slots it covers (slot ranges of
the template, so audio can move cuts to the phrases), the anchors (the hook on slot 1, every headline slot, the
closing call to action), the call to action word for word, claim terms and the brief language (R9), no camera
words, no first-person ownership (no invented testimonial), the hook angle, and that a headline's keyword is spoken
in its slot (the text is timed to its spoken word). Facts are checked as for every voiceover line; unsupported
numbers go back in the rounds when the brief context was sent. The audio module synthesises the whole script in one
take and places it (audio.json voiceover.take); it writes ``plan_meta.voiceover.lines`` (words by the slot they are
heard in) after placement.

With the voiceover off nothing is written, so the configuration evaluated in RQ2 stays fixed. The call uses the
audio_plan provider and model of llm.json, logged under the task ``plan_narration``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field

from jsonschema import Draft202012Validator
from sqlalchemy.orm import Session

from app.core.llm.base import LLMProvider, TextPart
from app.core.llm.registry import get_provider, task_config
from app.core.rules import Settings, load_instruction, load_settings
from app.models import Brief, Clip, Feedback, Plan, Project
from app.p1_brief.context import with_brief_context
from app.p4_planning import claim_check
from app.p4_planning.audio import language as langmod
from app.p4_planning.audio.script import narrates_edit, says_cta, speaks_angle, voice_rules, voiceover_fact_warnings
from app.p4_planning.rules import retried

log = logging.getLogger(__name__)

TASK = "plan_narration"
PROVIDER_TASK = "audio_plan"
INSTRUCTION = "audio_plan_voiceover"
MODE = "narration"
# Settings files a narration write's checks read (the model write, the editor's edit, the listener rewrite and
# restamp_narration): stamped as plan_meta.voiceover.settings_versions for the render QA check PQ-14
# (narration_settings part).
# test_narration traces every settings file the writes load and fails when one is missing here.
NARRATION_SETTINGS = ("selection", "audio", "text_styles", "qa", "render", "edit_tools", "end_cards", "llm",
                      "templates", "narration_review", "brief_context", "style")


# ----------------------------------------------------------------------------- pure parts
def cfg_of(sel: Settings | None = None) -> dict:
    return (sel or load_settings("selection")).get("narration")


def syllables(text: str, lang: str, cfg: dict) -> int:
    """Syllables of spoken text (N-2): Turkish has one vowel per syllable; other languages count vowel groups."""
    rule = cfg["syllables"].get(lang) or cfg["syllables"]["default"]
    low = (text or "").casefold()
    vowels = re.escape(rule["vowels"])
    pat = f"[{vowels}]" if rule["method"] == "vowels" else f"[{vowels}]+"
    return len(re.findall(pat, low))


def rate_of(lang: str, cfg: dict, voice: str | None = None) -> tuple[float, str]:
    """Syllables per second of the language, with the source of the value.

    Uses the measured rate in audio.json voiceover_language.syllables_per_second when present, else the narration
    default. With ``voice`` the rate is scaled by audio read_model.voice_pace (the as-read factor against the
    control voice; 1.0 for the control voice or an unknown one), so the size check reads at the take's voice."""
    aud = load_settings("audio")
    vl = aud.get("voiceover_language") if "voiceover_language" in aud.items else {}
    measured = (vl.get("syllables_per_second") or {}).get(lang)
    if measured:
        rate, src = float(measured), "audio.json voiceover_language.syllables_per_second"
    else:
        rate, src = float(cfg["syllables_per_second_default"]), "selection.json narration.syllables_per_second_default"
    if voice:
        from app.p4_planning.audio.read_model import voice_pace

        pace = float(voice_pace(lang, voice))
        if pace != 1.0:
            rate, src = round(rate * pace, 3), f"{src} x voice pace {pace:g} ({voice}, audio read_model.voice_pace)"
    return rate, src


def plan_voice(plan, lang: str) -> str | None:
    """Return the voice a plan's script is sized for.

    That is set_ledger.voice_used (picked or built by audio), else set_ledger.voice_hint when it is in the audio
    voice pool, else None (the control voice)."""
    led = ((plan.plan_meta or {}).get("set_ledger") or {}) if plan is not None else {}
    if not isinstance(led, dict):
        return None
    if led.get("voice_used"):
        return str(led["voice_used"])
    hint = led.get("voice_hint")
    if hint:
        from app.p4_planning.audio.set_voice import pool

        if any(hint in (v.get("voice"), v.get("name")) for v in pool(lang)):
            return str(hint)
    return None


def probe_rate(plan, lang: str, voice: str | None, rate: float, src: str) -> tuple[float, str]:
    """Scale the size-check rate by a failed rate probe of the same voice.

    When the audio rate probe stopped the plan's build (voiceover.rate_probe pass False) for the voice the script is
    sized for, its measured ratio (rate / (est_read_rate x voice_pace)) is take evidence: the size check reads at
    rate x ratio, and the source string names the probe."""
    vo = (((plan.plan_meta or {}).get("audio") or {}).get("voiceover") or {}) if plan is not None else {}
    pr = vo.get("rate_probe") if isinstance(vo, dict) else None
    if not isinstance(pr, dict) or pr.get("pass") is not False or not pr.get("ratio"):
        return rate, src
    if voice and vo.get("voice") and _voice_key(vo["voice"], lang) != _voice_key(voice, lang):
        return rate, src  # a probe of another voice says nothing about this one
    ratio = float(pr["ratio"])
    why = f"rate probe ratio {ratio:g} (audio voiceover.rate_probe, seed {pr.get('seed')})"
    return round(rate * ratio, 3), f"{src} x {why}"


def calibrated_rate(lang: str, rate: float, src: str, cfg: dict, fit: float = 1.0) -> tuple[float, str]:
    """Apply selection.json narration.estimate_rate to the size-check rate.

    ``rate`` is the estimate rate after the voice pace, the rate probe and the tempo fit. When the language has a
    calibrated estimate rate (the control voice's, after the tempo fit), the rate is scaled by calibrated / (control
    rate x ``fit``), so the control voice reads at exactly the calibrated value and other voices and probes keep their
    factors. Without an entry the rate is returned unchanged."""
    cal = (cfg.get("estimate_rate") or {}).get((lang or "")[:2])
    if not cal:
        return rate, src
    base = round(rate_of(lang, cfg)[0] * fit, 3)
    if base <= 0 or round(float(cal), 3) == base:
        return rate, src
    k = float(cal) / base
    why = f"estimate_rate {float(cal):g} / {base:g} (selection.json narration.estimate_rate)"
    return round(rate * k, 3), f"{src} x {why}"


def _voice_key(v: str, lang: str) -> str:
    """A voice's pool key from its key or name (audio set_voice pool); itself when it is not in the pool."""
    from app.p4_planning.audio.set_voice import pool

    return next((str(x["voice"]) for x in pool(lang) if v in (x.get("voice"), x.get("name"))), str(v))


def _extra(text: str, lang: str) -> float:
    """As-read density cost of a text in seconds (audio read_model.text_extra_sec).

    Covers clusters, abbreviations and noun runs; 0.0 for a language without a penalty."""
    from app.p4_planning.audio.read_model import text_extra_sec

    return float(text_extra_sec(text, lang))


@dataclass
class SlotLine:
    number: int  # 1-based
    slot_id: int
    role: str
    start: float
    length: float
    min_sec: float
    max_sec: float
    shows: str
    text: str | None
    beat: str | None = None
    end_card: float = 0.0  # the end card inside this (closing) slot


@dataclass
class Budget:
    rate: float
    rate_source: str
    video_sec: float
    lead_in: float
    tail: float
    card_sec: float
    syllables_min: int
    syllables_max: int

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def budget_of(video_sec: float, card_sec: float, lead_in: float, tail: float, rate: float, rate_source: str,
              cfg: dict) -> Budget:
    """N-2 / N-1: at most the read of the whole video less lead-in and tail; at least ``speech_coverage_min`` of the
    time before the end card."""
    hi = int((video_sec - lead_in - tail) * rate)
    lo = int(cfg["speech_coverage_min"] * max(0.0, video_sec - card_sec) * rate + 0.999)
    return Budget(rate, rate_source, video_sec, lead_in, tail, card_sec, min(lo, hi), hi)


def required_anchors(slots: list[SlotLine]) -> list[int]:
    """Slot numbers a sentence must start on: the hook (slot 1), every slot with on-screen text (the text is timed
    to its spoken keyword) and the last slot (the call to action over the end card)."""
    need = {1, slots[-1].number} | {s.number for s in slots if (s.text or "").strip()}
    return sorted(need)


def schema() -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["sentences"],
            "properties": {"sentences": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["text", "slot", "tags"],
                "properties": {"text": {"type": "string"}, "slot": {"type": ["integer", "null"]},
                               "tags": {"type": "array", "items": {"type": "string"}}}}}}}


def groups_of(sentences: list[dict]) -> list[tuple[int, list[int]]]:
    """(anchor slot number, sentence indexes): an anchored sentence opens a group, a sentence without a slot joins
    the group before it (the audio contract)."""
    out: list[tuple[int, list[int]]] = []
    for i, s in enumerate(sentences):
        if s.get("slot") is not None:
            out.append((int(s["slot"]), [i]))
        elif out:
            out[-1][1].append(i)
    return out


def _tokens(t: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", (t or "").casefold())


def keyword_spoken(headline: str, spoken: str, cfg: dict) -> bool:
    """A content word of the headline (``keyword.min_chars`` letters or more, not an ignored word) is spoken in
    the slot's group; a word matches by its stem (the word less ``keyword.suffix_slack`` letters, at least
    ``keyword.min_chars``), so Turkish suffixes still match ("bandı" ~ "bandını")."""
    kc = cfg["keyword"]
    words = [w for w in _tokens(headline) if len(w) >= kc["min_chars"] and w not in set(kc["ignore_words"])]
    said = _tokens(spoken)
    for w in words:
        stem = w[:max(kc["min_chars"], len(w) - kc["suffix_slack"])]
        if any(t.startswith(stem) for t in said):
            return True
    return not words


# A mark is a pause only before a space, a closing quote or the end (not in 'example.co' or '1,000'); an ellipsis is
# one stop.
_MARK = re.compile(r"(\.\.\.|…|[.!?:;,—–])(?=[\s\"'”’)]|$)")
_MARK_KEY = {"...": "sentence_end", "…": "sentence_end", ".": "sentence_end", "!": "sentence_end", "–": "—"}


def pause_model(lang: str | None) -> tuple[dict, float] | None:
    """Return the measured pause model of a language, or None for the flat pause_sec per sentence.

    The model is (audio.json voiceover_language.pauses_per_mark for the language, the tempo fit's max_ratio). A flat
    pause per sentence underestimates punctuated copy noticeably (one English script read 14 % slower than predicted),
    so measured per-mark pauses are used where audio has them."""
    audio = load_settings("audio")
    vl = audio.get("voiceover_language") if "voiceover_language" in audio.items else {}
    marks = ((vl.get("pauses_per_mark") or {}).get((lang or "")[:2]))
    if not marks:
        return None
    from app.p4_planning.audio.delivery import tempo_fit_for

    tf = tempo_fit_for(audio.get("voiceover_delivery") or {}, lang)
    fit = float(tf.get("max_ratio") or 1.0) if tf.get("enabled") else 1.0
    return dict(marks), max(fit, 1.0)


def mark_pauses(text: str, marks: dict, end: bool = True) -> float:
    """Seconds of pauses (as read) at the punctuation of ``text``: each mark once (a '?' or ':' that ends a sentence
    stands in for sentence_end); ``end`` False leaves out the pause after the text's last mark (the script's final
    sentence, or a word inside a sentence whose end is counted elsewhere). Marks without a measured value add none."""
    t = (text or "").strip()
    if not end:
        t = re.sub(r"[\s.!?:;,—–…]+$", "", t)
    return sum(float(marks.get(_MARK_KEY.get(m, m), 0.0)) for m in _MARK.findall(t))


def est_read_rate(sents: list[str], lang: str, cfg: dict) -> tuple[float, dict]:
    """Estimate the script's read rate for the control voice, counted the way N-2 counts it.

    Used by set variety and audio set_voice read_floor. The rate is naturalness.syllables of the whole script over
    the as-read speech span: syllables at rate_of plus the pauses as read (measured pauses_per_mark, else the flat
    pause_sec between sentences; no tempo fit, no pause after the last sentence). Returns (syllables per second,
    evidence)."""
    from app.p4_planning.audio.naturalness import syllables as n2_syllables

    rate, src = rate_of(lang, cfg)
    texts = [t for t in (x.strip() for x in sents) if t]
    if not texts:
        return 0.0, {"rate": rate, "rate_source": src, "sec": 0.0}
    speech = sum(syllables(t, lang, cfg) for t in texts) / rate + sum(_extra(t, lang) for t in texts)
    model = pause_model(lang)
    if model is None:
        pauses = cfg["pause_sec"] * (len(texts) - 1)
    else:
        pauses = sum(mark_pauses(t, model[0], i < len(texts) - 1) for i, t in enumerate(texts))
    sec = speech + pauses
    n2 = n2_syllables(" ".join(texts), lang)
    return (round(n2 / sec, 3) if sec > 0 else 0.0), {"rate": rate, "rate_source": src, "sec": round(sec, 3),
                                                       "syllables_n2": n2, "pauses_sec": round(pauses, 3)}


def est_sec(sents: list[str], lang: str, rate: float, cfg: dict, final: bool = False) -> float:
    """Estimated read of ``sents``: syllables / rate plus the pauses. A language without measured pauses: pause_sec
    per sentence. A language with audio.json pauses_per_mark: ``rate`` is the post-fit rate (as read x tempo-fit
    max_ratio, from context), the pauses are measured per mark as read and shortened by the same fit, and ``final``
    True drops the pause after the last sentence (the end of the read is no pause)."""
    model = pause_model(lang)
    if model is None:
        return sum(syllables(t, lang, cfg) / rate + _extra(t, lang) for t in sents) + cfg["pause_sec"] * len(sents)
    marks, fit = model  # the density cost is as read, like the pauses, so the fit shortens it the same way
    return sum(syllables(t, lang, cfg) / rate
               + (mark_pauses(t, marks, not (final and i == len(sents) - 1)) + _extra(t, lang)) / fit
               for i, t in enumerate(sents))


def sentence_times(text: str, lang: str, rate: float, cfg: dict) -> tuple[float, float]:
    """(spoken seconds of one sentence, the pause after it): syllables / rate and pause_sec without measured pauses; a
    language with measured pauses keeps its inner marks inside the sentence and its end mark after it."""
    if pause_model(lang) is None:
        return syllables(text, lang, cfg) / rate + _extra(text, lang), cfg["pause_sec"]
    inner = est_sec([text], lang, rate, cfg, final=True)
    return inner, est_sec([text], lang, rate, cfg) - inner


def word_sec(word: str, lang: str, rate: float, cfg: dict) -> float:
    """One word and the pause its trailing mark adds (a language with measured pauses); else syllables / rate."""
    if pause_model(lang) is None:
        return syllables(word, lang, cfg) / rate + _extra(word, lang)
    return est_sec([word], lang, rate, cfg)


@dataclass
class Checks:
    """Everything the checks need besides the answer."""
    slots: list[SlotLine]
    lang: str
    budget: Budget
    cta: str | None
    cta_rule: dict
    claim_terms: list[str]
    voice: dict | None
    cfg: dict
    offers: list[tuple[str, list[str]]] = field(default_factory=list)  # (chip label, spoken forms)
    delivery: dict | None = None  # audio.json voiceover_delivery (the tag catalogue, emphasis limits)
    names: list[str] = field(default_factory=list)  # product and brand names (their capitals are not emphasis)
    require_tags: bool = True  # the model gives every sentence its tag; a user edit (UC12) may leave tags out
    # Slot numbers whose cut does not follow the voice (a voice-led draft's bar cuts; every slot otherwise) and the
    # audio anchor window (voiceover.take max_lead_sec, anchor_late_sec).
    fixed: list[int] = field(default_factory=list)
    window: tuple[float, float] = (0.3, 0.6)
    # audio.json naturalness.limits.syllables_per_sec.min (N-2), per language (pace_limits); 0 = no check
    rate_floor: float = 0.0
    hook_angle: str | None = None  # plan_meta.concept.hook_angle (the question rule's angles)
    rate_target: float = 0.0  # audio.json voiceover_delivery.tempo_fit.target_syllables_per_sec (warning)
    on_word: dict = field(default_factory=dict)  # edit_tools text_system.on_word; {} = off
    reading: dict = field(default_factory=dict)  # text_styles.json reading_time
    gap_min: float = 0.5  # qa pq13_picture.min_headline_gap_sec (render stops a carry before the next text)
    text_extra: float = 0.0  # a typical headline's entry lead + exit (rules.entry_lead/exit)
    # selection say_show with its facts resolved to PROJECT.facts, and each slot's clip features_visible (None: the
    # clip_state pass did not observe it)
    say_show: dict = field(default_factory=dict)
    facts: list = field(default_factory=list)  # PROJECT.facts (the product parts 'X da' may add to)
    overrides: dict = field(default_factory=dict)  # {(slot number, fact): reason} from say_show_overrides
    shows: dict = field(default_factory=dict)
    # plan_meta.window_overrides: logged records with take evidence, each correcting the estimator's fixed-cut window
    # prediction for one sentence (window_override_of); [] = no change
    window_overrides: list = field(default_factory=list)


# The evidence a window override must carry: the sentence and its slot, the take it was measured on, the time the
# sentences before it read to on that take (measured) and the estimator's prediction for the same text (predicted),
# why, and who decided.
WINDOW_OVERRIDE_FIELDS = ("sentence", "slot", "take", "measured_sec", "predicted_sec", "reason", "by")


def window_override_record(o: dict, sentences: list[dict]) -> dict:
    """Check a window override against the new script and return its stored record.

    Every evidence field must be set, the sentence must start on the slot it names, and the two times must be
    numbers; otherwise ValueError. The record keeps the text of the sentences up to that one, so any later change
    before it retires the override (window_override_of)."""
    missing = [k for k in WINDOW_OVERRIDE_FIELDS if o.get(k) in (None, "", {}, [])]
    if missing:
        raise ValueError(f"window override without evidence: missing {', '.join(missing)}")
    n, num = o["sentence"], o["slot"]
    if not (isinstance(n, int) and isinstance(num, int)) or not 2 <= n <= len(sentences):
        raise ValueError("window override: 'sentence' is the number of a sentence after the first, 'slot' a number")
    if sentences[n - 1].get("slot") != num:
        raise ValueError(f"window override: sentence {n} does not start on slot {num}")
    if not isinstance(o["take"], dict):
        raise ValueError("window override: 'take' names the take ({plan audio built_at, seed, file})")
    try:
        measured, predicted = float(o["measured_sec"]), float(o["predicted_sec"])
    except (TypeError, ValueError) as ex:
        raise ValueError("window override: measured_sec and predicted_sec are seconds") from ex
    return {**{k: o[k] for k in WINDOW_OVERRIDE_FIELDS}, "measured_sec": measured, "predicted_sec": predicted,
            "texts": [str(s.get("text") or "").strip() for s in sentences[:n]]}


def window_override_of(ck: Checks, sentence: int, slot: int, texts: list[str]) -> dict | None:
    """The logged override for this sentence on this slot while the script up to it is the text it was recorded
    with; None otherwise (no record: the check is exactly the estimator's)."""
    have = [t.strip() for t in texts[:sentence]]
    for o in ck.window_overrides:
        if o.get("sentence") == sentence and o.get("slot") == slot and o.get("texts") == have:
            return o
    return None


def delivery_cfg() -> dict | None:
    """audio.json voiceover_delivery when enabled: the closed tag catalogue planning picks from."""
    au = load_settings("audio")
    d = au.get("voiceover_delivery") if "voiceover_delivery" in au.items else None
    return d if d and d.get("enabled") else None


def tag_catalogue(ck: Checks) -> dict[str, dict]:
    """{tag: {use, stages}} of the audio tag catalogue for the brief language (audio.delivery.catalogue)."""
    if not ck.delivery:
        return {}
    from app.p4_planning.audio.delivery import catalogue

    return catalogue(ck.delivery, ck.lang, None)


def stages_of(sents: list[dict], slots: list[SlotLine], cfg: dict) -> list[str]:
    """Each sentence's arc stage (selection.json narration.delivery), from the role of the slot it starts
    on (or of the last anchored slot before it); the last sentence is the call to action."""
    dv = cfg["delivery"]
    role = {s.number: s.role for s in slots}
    out, cur = [], None
    for s in sents:
        if s.get("slot") is not None:
            cur = role.get(s["slot"], cur)
        out.append(dv["role_stage"].get(cur, dv["default_stage"]) if cur else dv["default_stage"])
    if out:
        out[-1] = dv["last_stage"]
    return out


def caps_words(text: str, min_len: int, names: list[str]) -> list[str]:
    """Capitalised keywords (the audio emphasis rule: a word of min_len letters or more in capitals), names aside."""
    skip = {n.casefold() for name in names for n in re.findall(r"\w+", name or "")}
    out = []
    for w in text.split():
        core = re.sub(r"[^\w]", "", w)
        if (len(core) >= min_len and not core.isdigit() and core.upper() == core and core.lower() != core
                and core.casefold() not in skip):
            out.append(core)
    return out


def ellipses(text: str) -> int:
    return len(re.findall(r"\.\.\.|…", text))


def joiners(fc: dict | None, lang: str | None) -> str:
    """The connectors the feedback offers for joining two sentences (selection.json narration.flow.join_words)."""
    ws = ((fc or {}).get("join_words") or {}).get((lang or "")[:2]) or []
    return f" ({', '.join(repr(w) for w in ws)})" if ws else ""


def rhythm_errors(texts: list[str], rc: dict, angle: str | None = None, join: str = "") -> list[str]:
    """Check that the script has a spoken rhythm, not a list (selection.json narration.rhythm).

    Requires at least min_questions question and no run of more than max_same_length_run sentences of about the
    same length (word counts within same_length_words). The question is required only when the plan's hook angle is
    one of question_angles, since a forced question weakens other hooks."""
    errs = []
    asks = angle in rc.get("question_angles", [angle])
    if asks and sum(t.count("?") for t in texts) < rc["min_questions"]:
        errs.append("ask the viewer at least one question (the hook is a good place): spoken, not a list")
    words = [len(t.split()) for t in texts]
    run = 1
    for i in range(1, len(words)):
        run = run + 1 if abs(words[i] - words[i - 1]) <= rc["same_length_words"] else 1
        if run > rc["max_same_length_run"]:
            # name the sentences and word counts: a model tends to ignore generic advice in the correction rounds
            a, w, d = i - run + 2, words[i], rc["same_length_words"]
            errs.append(f"sentences {a}–{i + 1} all have about {w} words: mix short and long sentences so the read "
                        f"does not sound like a list: join sentences {a} and {a + 1} into one sentence with a "
                        f"connector{join}, or make sentence {a + 1} at least {w + d + 3} words or at most "
                        f"{max(2, w - d - 1)}")
            break
    return errs


def linked(text: str, words: list[str]) -> bool:
    """A sentence carries on from the one before: it holds a connector or a back-reference of the list (whole words or
    word sequences, Turkish-folded)."""
    low = " " + " ".join(re.findall(r"\w+", fold(text))) + " "
    return any(f" {fold(w)} " in low for w in words)


def flow_errors(texts: list[str], fc: dict | None, lang: str, names: list[str] | None = None,
                facts: list[str] | None = None) -> list[str]:
    """Check that the sentences read as one spoken thought (selection.json narration.flow).

    Without connectors a voice reads sentences as separate fragments (N-11). So no run of more than max_unlinked
    sentences in a row may hold none of the language's connectors or back-references; the opening sentence and the
    call to action (the last sentence) are not counted. When colon_labels is false there is no label line either: a
    colon whose lead-in (at most label_words words) names the brand or product ("Brand product: ...").

    clitic[lang] guards the Turkish additive 'da/de', which the connector rule otherwise tends to produce where it
    makes no sense: at most max_per_pair in two sentences in a row, and only after a clause end (clause_suffixes:
    -ınca, -ken, -ması ...), a back-reference word, or a word whose stem (stem_letters) the sentence before or a
    verified product fact (such as a product part) names. 'X da' means 'X too' and needs something X adds to."""
    if not fc or not fc.get("enabled"):
        return []
    words = (fc.get("links") or {}).get(lang) or []
    errs, run = [], []
    for i, t in enumerate(texts[1:-1], start=1):
        if words and not linked(t, words):
            run.append(i + 1)
            if len(run) == fc["max_unlinked"] + 1:
                errs.append(f"sentences {run[0]}–{run[-1]} each stand alone (no connector or reference to the one "
                            f"before: {', '.join(words[:8])}, ...): the voice reads them as separate fragments; join "
                            "them into one spoken thought (a connector, a run-on with a comma, 'da/de'): start "
                            f"sentence {run[1]} with a connector{joiners(fc, lang)} that carries on from sentence "
                            f"{run[0]}, or join sentences {run[-2]} and {run[-1]} with a comma and a connector")
        else:
            run = []
    cl = (fc.get("clitic") or {}).get(lang)
    if cl:
        known = " ".join(fold(f) for f in facts or [] if isinstance(f, str))
        prev_n = 0
        for i, t in enumerate(texts):
            # a suffix after an apostrophe is a case ending ("example.co'da", "İstanbul'da"), never the clitic:
            # the word and its suffix stay one token
            toks = re.findall(r"\w+(?:['’]\w+)*", fold(t))
            at = [k for k, w in enumerate(toks) if w in cl["words"]]
            if at and prev_n and prev_n + len(at) > cl["max_per_pair"]:
                errs.append(f"sentences {i}–{i + 1} both lean on 'da/de': use another connector (ve, üstelik, "
                            "böylece, yani) or none in one of them")
            prev_n = len(at)
            before = fold(texts[i - 1]) if i else ""
            for k in at:
                head = toks[k - 1] if k else ""
                stem = head[:cl["stem_letters"]]
                if not head or any(re.search(x, head) for x in cl["clause_suffixes"]) or linked(head, words) or (
                        stem and (stem in before or stem in known)):
                    continue
                errs.append(f"sentence {i + 1}: '{head} {toks[k]}' means '{head} too', but nothing before it is "
                            f"what '{head}' adds to; drop '{toks[k]}' or join the sentences another way")
    if not fc.get("colon_labels", True):
        keys = {fold(w) for n in names or [] for w in re.findall(r"\w+", n) if len(w) > 2}
        for i, t in enumerate(texts, start=1):
            head = t.split(":", 1)[0] if ":" in t else None
            if head is not None and len(head.split()) <= fc.get("label_words", 4) and keys & set(
                    re.findall(r"\w+", fold(head))):
                errs.append(f"sentence {i}: '{head}: ...' reads as a label; say the name inside the sentence")
    return errs


def offers_of(facts: list | None, lang: str) -> list[tuple[str, list[str]]]:
    """selection.json story_continuity.offer: the offers render shows as end-card chips (end_cards.json
    offer_chips on the verified project facts, p5_render.service.offer_chips) with the phrases that say them."""
    sel = load_settings("selection")
    if "story_continuity" not in sel.items or not sel.get("story_continuity").get("offer"):
        return []
    from app.p5_render.service import offer_chips

    rule = load_settings("end_cards").get("offer_chips")
    labels, _ = offer_chips(facts, rule, lang)
    out = []
    for lab in labels:
        r = next(x for x in rule["rules"] if lab in x["label"].values())
        out.append((lab, [lab, *r["match"]]))
    return out


def without_offers(text: str, offers: list[tuple[str, list[str]]]) -> str:
    """The text with the verified offer phrases taken out: "ücretsiz kargo" spoken as the fact says it is not an
    unverified price claim (selection.json claim_terms_language tr); a claim term elsewhere still is."""
    from app.p5_render.overlays import lower_for

    low = lower_for(text, "tr")
    for _, forms in offers:
        for f in sorted(forms, key=len, reverse=True):
            low = low.replace(lower_for(f, "tr"), " ")
    return low


def says_offer(text: str, forms: list[str]) -> bool:
    from app.p5_render.overlays import lower_for

    low = lower_for(text, "tr")
    return any(lower_for(f, "tr") in low for f in forms)


def fold(t: str) -> str:
    """Turkish-aware lower case (İ -> i, I -> ı) for the say_show patterns."""
    return t.replace("İ", "i").replace("I", "ı").lower()


def say_show_facts(rule: dict, facts: list | None) -> list[tuple[str, str, list[str]]]:
    """(id, the PROJECT.facts string, spoken patterns) of every say_show entry whose fact_pattern matches a fact."""
    out = []
    for e in rule.get("facts") or []:
        hit = next((f for f in facts or [] if isinstance(f, str) and re.search(e["fact_pattern"], fold(f))), None)
        if hit:
            out.append((e["id"], hit, list(e["spoken"])))
    return out


def spoken_spans(groups: list[tuple[int, list[int]]], texts: list[str], ck: Checks) -> list[tuple[float, float] | None]:
    """Estimated spoken time of each sentence before a take: a group starts on its anchor slot's cut (audio lands it
    inside the anchor window; slot 1 after the lead-in) and its sentences follow at the rate with their pauses."""
    by = {s.number: s for s in ck.slots}
    out: list[tuple[float, float] | None] = [None] * len(texts)
    for num, idx in groups:
        s = by.get(num)
        if s is None:
            continue
        t = max(s.start, ck.budget.lead_in)
        for i in idx:
            d, gap = sentence_times(texts[i], ck.lang, ck.budget.rate, ck.cfg)
            out[i] = (t, t + d)
            t += d + gap
    return out


def clause_span(text: str, pats: list[str], marks: list[str], lang: str, cfg: dict) -> tuple[float, float, str] | None:
    """Return the part of a sentence that names the fact, as fractions of the sentence by syllables.

    The span runs from the first to the last clause (split after each clause mark, ';' ':') whose folded text
    matches a pattern, and the matched text is returned with it. None when no clause matches alone (the fact spans
    the clauses)."""
    parts = [x for x in re.split("(?<=[" + re.escape("".join(marks)) + "])", text) if x.strip()] if marks else [text]
    syl = [syllables(x, lang, cfg) for x in parts]
    total = sum(syl) or 1
    hit = [k for k, x in enumerate(parts) if any(re.search(p, fold(x)) for p in pats)]
    if not hit:
        return None
    return sum(syl[:hit[0]]) / total, sum(syl[:hit[-1] + 1]) / total, "".join(parts[hit[0]:hit[-1] + 1]).strip()


def say_show_rows(groups: list[tuple[int, list[int]]], texts: list[str], ck: Checks) -> list[dict]:
    """Measure how much of each fact-naming sentence plays over a clip that shows the fact ("say it only if you can
    show it").

    A sentence that names a verified product fact (a say_show spoken pattern) must be spoken at least min_share of
    its time over slots whose clip shows that fact (CLIP.tags features_visible from clip_state analysis); the end
    card shows no fact. Returns one row per (sentence, fact), the record render mirrors in QA (N-13)."""
    rule = ck.say_show
    if not rule.get("facts_resolved"):
        return []
    rows = []
    for i, (t, span) in enumerate(zip(texts, spoken_spans(groups, texts, ck), strict=True)):
        if span is None:
            continue
        low = fold(t)
        for fid, fact, pats in rule["facts_resolved"]:
            kw = next((m.group(0) for p in pats if (m := re.search(p, low))), None)
            if kw is None:
                continue
            a, b = span
            cl = clause_span(t, pats, rule.get("clause_marks") or [], ck.lang, ck.cfg)
            if cl is not None:  # only the clause that names the fact counts (an offer clause after ';' is exempt)
                a, b = a + (b - a) * cl[0], a + (b - a) * cl[1]
            shown, unknown = 0.0, []
            for s in ck.slots:
                lo, hi = max(a, s.start), min(b, s.start + s.length - s.end_card)
                if hi <= lo:
                    continue
                have = ck.shows.get(s.number)
                if have is None:
                    unknown.append(s.number)
                elif fact in have:
                    shown += hi - lo
            share = shown / (b - a) if b > a else 0.0
            rows.append({"sentence": i, "id": fid, "fact": fact, "keyword": kw, "spoken": [round(a, 2), round(b, 2)],
                         "shown_sec": round(shown, 2), "share": round(share, 3), "min_share": rule["min_share"],
                         "showing_slots": [s.number for s in ck.slots if fact in (ck.shows.get(s.number) or [])],
                         "unobserved_slots": unknown, "pass": share >= rule["min_share"] - 1e-6,
                         **({"clause": cl[2]} if cl is not None and cl[2] != t.strip() else {})})
            heard = {s.number for s in ck.slots if s.start < b and s.start + s.length > a}
            ov = {str(n): w for (n, f), w in ck.overrides.items() if f == fact and n in heard}
            if ov:
                rows[-1]["overrides"] = ov  # an editor's logged decision counted this clip as showing the fact
    return rows


def say_show_errors(rows: list[dict], ck: Checks) -> list[str]:
    errs = []
    for r in rows:
        if r["pass"]:
            continue
        a, b = r["spoken"]
        where = (f"slots {', '.join(map(str, r['showing_slots']))} show it" if r["showing_slots"] else
                 "no clip of this plan shows it")
        miss = f"; slots {r['unobserved_slots']} have no features_visible observation" if r["unobserved_slots"] else ""
        errs.append(f"sentence {r['sentence'] + 1} says '{r['keyword']}' ({r['id']}) but only {r['share']:.0%} of its "
                    f"{b - a:.1f} s plays over a clip that shows it (at least {r['min_share']:.0%}: say it only if "
                    f"you can show it); {where}{miss}: put the sentence on those slots, or say what this footage shows")
    return errs


@dataclass
class Findings:
    """The narration findings, split by whether they block the script.

    ``critical`` makes the script unusable (NarrationUnusable): structure, R9, symbols and brackets, the call to
    action and offers, the total read and a fixed cut's late window beyond the voice's tempo allowance. ``advisory``
    goes back to the writer in its correction rounds and is recorded, never blocking. ``gap`` is the timing
    overflow beyond the allowance, in syllables (0 inside it). ``listen`` is the part of ``advisory`` that predicts
    the N-11 listen (rhythm, stand-alone sentences and density, which a listener hears as separate fragments). The
    best round has the fewest critical findings, then the fewest listen findings, then the smallest gap, then the
    fewest advisories."""
    critical: list[str] = field(default_factory=list)
    advisory: list[str] = field(default_factory=list)
    gap: float = 0.0
    listen: list[str] = field(default_factory=list)

    @property
    def all(self) -> list[str]:
        return self.critical + self.advisory


def allowance_sec(ck: Checks, read_sec: float) -> float:
    """Seconds of overflow the voice's tempo absorbs on a read of ``read_sec`` (audio read_model, one source)."""
    from app.p4_planning.audio.read_model import overflow_allowance_sec

    return overflow_allowance_sec(ck.lang, read_sec, ck.budget.rate)


def absorbed(allow: float, rate: float) -> str:
    return (f" (inside the voice's tempo allowance of about {allow * rate:.1f} syllables: the take absorbs it; "
            "cutting still helps)")


def validate(answer: dict, ck: Checks) -> list[str]:
    """Every finding, critical first: what the writer's correction rounds send back."""
    return findings(answer, ck).all


def critical(answer: dict, ck: Checks) -> list[str]:
    """The findings that make a script unusable."""
    return findings(answer, ck).critical


def findings(answer: dict, ck: Checks) -> Findings:
    errs = [f"schema: {e.message}" for e in Draft202012Validator(schema()).iter_errors(answer)]
    if errs:
        return Findings(errs)
    cfg, sents = ck.cfg, answer["sentences"]
    if not sents:
        return Findings(["the script is empty"])
    by_num = {s.number: s for s in ck.slots}
    texts = [s["text"].strip() for s in sents]
    for i, (s, t) in enumerate(zip(sents, texts, strict=True)):
        n = i + 1
        if not t:
            errs.append(f"sentence {n} is empty")
            continue
        if s["slot"] is not None and s["slot"] not in by_num:
            errs.append(f"sentence {n}: slot {s['slot']} does not exist")
        if re.search(r"\[|\]", t):
            errs.append(f"sentence {n}: no brackets in the text; a delivery tag goes in tags")
        if (sym := re.findall(cfg["symbols_pattern"], t)):
            errs.append(f"sentence {n}: write {sorted(set(sym))} as words, the way they are said")
        if (w := narrates_edit(t, (ck.voice or {}).get("edit") or [])):
            errs.append(f"sentence {n}: it narrates the camera or the edit ('{w}'); say what the user does, sees or "
                        "gains")
        own = [p for p in cfg["ownership_patterns"].get(ck.lang, []) + cfg["ownership_patterns"].get("any", [])
               if re.search(p, t, re.IGNORECASE)]
        if own:
            errs.append(f"sentence {n}: the narrator shows the product and never claims to own or use it (no "
                        "invented testimonial)")
        low = without_offers(t, ck.offers) if ck.offers else t.lower()  # a verified offer is no claim
        hit = [w for w in ck.claim_terms if re.search(rf"(?<![a-z0-9]){re.escape(w.lower())}(?![a-z0-9])", low)]
        hit += [w for w in langmod.language_claim_hits(low, ck.lang) if w not in hit]
        if hit:
            errs.append(f"sentence {n}: unverified claim term(s) {hit} (R9)")
        if (other := langmod.line_language_error(t, ck.lang)):
            errs.append(f"sentence {n}: the sentence {other}; write it in "
                        f"{langmod.language_info(ck.lang)['prompt_name']}, the brief language")
    if sents[0]["slot"] != 1:
        errs.append("sentence 1 must start on slot 1 (the hook)")
    anchored = [int(s["slot"]) for s in sents if s["slot"] is not None]
    if anchored != sorted(set(anchored)):
        errs.append(f"anchored slots must rise, one sentence start per slot (got {anchored})")
    missing = [n for n in required_anchors(ck.slots) if n not in anchored]
    if missing:
        errs.append(f"slots {missing} need a sentence that starts on them (the hook, each headline slot, the call "
                    "to action on the last slot)")
    if not says_cta(texts[-1], ck.cta, ck.cta_rule):
        errs.append("the last sentence must say the call to action out loud"
                    + (f", word for word ('{ck.cta}')" if ck.cta else ""))
    if ck.cta and sum(1 for t in texts if says_cta(t, ck.cta, ck.cta_rule)) > 1:
        errs.append("say the call to action once, in the last sentence")
    for lab, forms in ck.offers:  # each verified offer once (render shows it on the end card)
        n = sum(1 for t in texts if says_offer(t, forms))
        if n != 1:
            errs.append(f"say the offer '{lab}' {'once' if n == 0 else f'only once (it is said {n} times)'}: the "
                        "verified facts hold it and the end card shows it"
                        # says_offer matches these words in order: 'ödeme kapıda' does not count as 'kapıda ödeme'
                        + (f"; in these words, in this order: {' or '.join(repr(x) for x in forms)}" if n == 0 else ""))
    if errs:  # the per-sentence and delivery errors first; the timing is checked once they are fixed
        lf = listen_findings(texts, ck)
        return Findings(errs, delivery_tag_errors(sents, texts, ck) + lf, listen=lf)
    adv: list[str] = []
    gap = 0.0
    b = ck.budget
    total = sum(syllables(t, ck.lang, cfg) for t in texts)
    spread = float(cfg.get("read_spread", 0.0))
    room = b.video_sec - b.lead_in - b.tail
    read = est_sec(texts, ck.lang, b.rate, cfg, final=True)  # the pauses count, as in every other estimate
    if total > b.syllables_max or read * (1 + spread) > room + 1e-6:
        over = max(total - b.syllables_max, int((read * (1 + spread) - room) * b.rate + 0.999))
        msg = (f"the script reads about {read:.1f} s ({read * (1 + spread):.1f} s at a {spread:.0%} slower take) "
               f"with its {len(texts)} sentence pauses; {room:.1f} s fit the {b.video_sec:g} s video at "
               f"{b.rate:g} syllables per second: cut about {over} syllables")
        excess = max(read * (1 + spread) - room, (total - b.syllables_max) / b.rate)
        allow = allowance_sec(ck, read)
        if excess > allow + 1e-6:  # PQ-14: the exact total; the take would run past the video
            errs.append(msg)
            gap += (excess - allow) * b.rate
        else:
            adv.append(msg + absorbed(allow, b.rate))
    elif total < b.syllables_min:
        adv.append(f"the script has {total} syllables; at least {b.syllables_min} keep the voice going through "
                    f"the ad (no long silences): add about {b.syllables_min - total}")
    groups = groups_of(sents)
    for k, (num, idx) in enumerate(groups):
        last = groups[k + 1][0] - 1 if k + 1 < len(groups) else ck.slots[-1].number
        cover = [by_num[x] for x in range(num, last + 1) if x in by_num]
        lo = sum(s.min_sec for s in cover) - cfg["slack_sec"] - (b.lead_in if num == 1 else 0.0)
        hi = sum(s.max_sec for s in cover) + cfg["slack_sec"] - (b.lead_in if num == 1 else 0.0) - (
            b.tail if last == ck.slots[-1].number else 0.0)
        sec = est_sec([texts[i] for i in idx], ck.lang, b.rate, cfg, final=idx[-1] == len(texts) - 1)
        what = f"sentences {idx[0] + 1}–{idx[-1] + 1}" if len(idx) > 1 else f"sentence {idx[0] + 1}"
        span = f"slot {num}" if last == num else f"slots {num}–{last}"
        if sec > hi + 1e-6:
            adv.append(f"{what} ({span}) take about {sec:.1f} s; {span} hold at most {hi:.1f} s: cut about "
                        f"{int((sec - hi) * b.rate + 0.999)} syllables or start the next sentence on a later slot")
        elif sec < lo - 1e-6:
            adv.append(f"{what} ({span}) take about {sec:.1f} s; {span} last at least {lo:.1f} s, so the voice "
                        f"would stop: add about {int((lo - sec) * b.rate + 0.999)} syllables")
    fc = fixed_cut_findings(groups, texts, ck)
    errs += fc.critical
    adv += fc.advisory
    gap += fc.gap
    adv += rate_floor_errors(groups, texts, ck)
    adv += keyword_time_errors(groups, texts, ck)
    for num, idx in groups:
        s = by_num.get(num)
        if s and (s.text or "").strip() and not s.end_card and not keyword_spoken(
                s.text, " ".join(texts[i] for i in idx), cfg):
            adv.append(f"slot {num} shows '{s.text}': say its keyword in the sentence that starts there, so the text "
                        "appears with its spoken word")
    if ck.voice and ck.voice.get("angle") and groups:
        hook = " ".join(texts[i] for i in groups[0][1])
        if not speaks_angle(hook, ck.voice["patterns"]):
            adv.append(f"the hook sentence must speak from the hook angle {ck.voice['angle']} "
                        f"({ck.voice['label']}: {ck.voice['hint']}), as the hook headline does")
    if retried(ck.say_show.get("level", "")):  # issue_levels: advisory_retry still goes back to the writer
        adv += say_show_errors(say_show_rows(groups, texts, ck), ck)
    slow = slow_read_findings(texts, ck)
    adv += slow
    lf = listen_findings(texts, ck)  # arc, emphasis, rhythm, flow, density: advisory; the listen part is ranked
    # an early landing beyond the take's reach (fc.listen, already in adv) ranks with the listen findings
    return Findings(errs, adv + delivery_tag_errors(sents, texts, ck) + lf, round(gap, 2),
                    slow + fc.listen + lf)


def fixed_cut_errors(groups: list[tuple[int, list[int]]], texts: list[str], ck: Checks) -> list[str]:
    """Every fixed-cut finding (fixed_cut_findings), critical first."""
    return fixed_cut_findings(groups, texts, ck).all


def fixed_cut_findings(groups: list[tuple[int, list[int]]], texts: list[str], ck: Checks) -> Findings:
    """Check that sentences anchored on fixed cuts start inside the audio anchor window.

    An early start is advisory (the landing widens the pauses before it). A late start is advisory inside the voice's
    tempo allowance on the prefix read; beyond it the cut would break, so it is critical.

    A sentence anchored on a cut that does not move with the voice must start in [cut - max_lead_sec,
    cut + anchor_late_sec], estimated as lead-in + the read of every sentence before it. If the read arrives well
    before a bar cut the take falls apart. A take read ``read_spread`` slower must still not land late (audio cannot
    shorten a pause); a faster take that lands early is absorbed by audio (voiceover.take.breath widens the sentence
    pauses before it)."""
    cfg, b, out = ck.cfg, ck.budget, Findings()
    spread = float(cfg.get("read_spread", 0.0))
    starts = {s.number: s.start for s in ck.slots}
    lead, late = ck.window
    for num, idx in groups:
        if num == 1:
            continue
        fixed = num in ck.fixed
        before = est_sec(texts[:idx[0]], ck.lang, b.rate, cfg)
        at, slow = b.lead_in + before, b.lead_in + before * (1 + spread)
        cut = starts[num] if fixed else earliest_cut(ck.slots, ck.fixed, num)
        ov = window_override_of(ck, idx[0] + 1, num, texts)
        if ov is not None:  # a take showed the estimate off by (predicted - measured) for this text: correct by it
            d = float(ov["predicted_sec"]) - float(ov["measured_sec"])
            at, slow = at - d, slow - d * (1 + spread)
        if at < cut - lead - 1e-6:
            # the landing widens the pauses before it and stretches the read: advisory within that reach, a listen
            # finding beyond it, because the words would then play before the picture they describe; a voice-led cut
            # can come no earlier than earliest_cut
            miss, reach = cut - lead - at, landing_reach(ck, texts, groups, num)
            where = (f"whose cut at {cut:.2f} s does not move with the voice" if fixed else
                     f"whose cut can come no earlier than {cut:.2f} s (the slots before it at their shortest)")
            msg = (f"sentence {idx[0] + 1} starts on slot {num}, {where}, but the sentences before it read to about "
                   f"{at:.2f} s, {miss:.1f} s before its window ({cut - lead:.2f}-{cut + late:.2f} s): add about "
                   f"{int(miss * b.rate + 0.999)} syllables before it {fill_hint(ck)} or anchor it later")
            if miss > reach + 1e-6:
                out.advisory.append(msg + f"; the take's pauses and stretch reach only about {reach:.1f} s")
                out.listen.append(out.advisory[-1])
            elif fixed:
                out.advisory.append(msg)
        elif fixed and slow > cut + late + 1e-6:
            msg = (f"sentence {idx[0] + 1} starts on slot {num}, whose cut at {cut:.2f} s does not move with the "
                   f"voice, but the sentences before it read to about {at:.2f} s ({slow:.2f} s at a {spread:.0%} "
                   f"slower take), past its window ({cut - lead:.2f}-{cut + late:.2f} s): cut about "
                   f"{int((slow - cut - late) * b.rate + 0.999)} syllables before it")
            allow = allowance_sec(ck, before)
            if slow - cut - late > allow + 1e-6:
                out.critical.append(msg)
                out.gap += (slow - cut - late - allow) * b.rate
            else:
                out.advisory.append(msg + absorbed(allow, b.rate))
    return out


def landing_reach(ck: Checks, texts: list[str], groups: list[tuple[int, list[int]]], num: int) -> float:
    """How much later the audio landing can bring the sentence anchored on slot ``num``.

    Computed by the audio module's read_model.early_absorb_sec: sentence-end pauses up to the N-1 limit, the stretch
    capped by the N-2 floor, the first relax step. The pauses and the stretch count only over the part since the
    previous anchored sentence, a conservative choice because each part has its own ratio and pauses. The N-2 floor
    counts over the whole read before the sentence."""
    from app.p4_planning.audio import read_model as rm

    starts = [idx[0] for _, idx in groups]
    k = next(i for i, (n, _) in enumerate(groups) if n == num)
    part, prefix = texts[(starts[k - 1] if k else 0):starts[k]], texts[:starts[k]]
    return rm.early_absorb_sec(ck.lang, part, est_sec(part, ck.lang, ck.budget.rate, ck.cfg),
                               est_sec(prefix, ck.lang, ck.budget.rate, ck.cfg),
                               sum(syllables(t, ck.lang, ck.cfg) for t in prefix))


def earliest_cut(slots: list[SlotLine], fixed: list[int], num: int) -> float:
    """Return the earliest time the cut into slot ``num`` can reach when audio moves the voice-led cuts.

    Follows audio beats.cuts_to_voice: a fixed cut stays; a voice-led cut stays inside its stretch (between the
    fixed cuts, the video end) with every slot in its template range. A cut out of reach moves part of the way (the
    slots after it at their longest), so the last slot and the slot before a fixed cut can also change length.
    Optimistic when an earlier voice-led cut is pulled later by its own sentence."""
    by = {s.number: s for s in slots}
    last = slots[-1].number
    if num in fixed:
        return by[num].start
    prev = max([f for f in fixed if f < num] + [1])
    nxt = min([f for f in fixed if f > num] + [last + 1])
    end = by[nxt].start if nxt <= last else slots[-1].start + slots[-1].length
    lo = by[prev].start + sum(by[j].min_sec for j in range(prev, num))
    return round(max(lo, end - sum(by[j].max_sec for j in range(num, nxt))), 3)


def _pace_short(groups: list[tuple[int, list[int]]], texts: list[str], ck: Checks,
                rate: float) -> tuple[int, int, int, float] | None:
    """The worst anchored sentence k for a read at ``rate`` syllables per second: (deficit, sentence index, slot,
    earliest start) or None. The read from the first word to sentence k cannot be faster than the cuts allow, so the
    syllables before it must cover rate x (earliest start - lead_in), where the earliest start is its earliest cut
    (earliest_cut) less take.max_lead_sec; that holds only while the read from k to the end is itself no slower than
    the rate, so a slower estimate there (syllables / rate + pauses, est_sec) adds what it lacks."""
    worst = None
    syl = [syllables(t, ck.lang, ck.cfg) for t in texts]
    for num, idx in groups[1:]:
        span = earliest_cut(ck.slots, ck.fixed, num) - ck.window[0] - ck.budget.lead_in
        tail = est_sec(texts[idx[0]:], ck.lang, ck.budget.rate, ck.cfg, final=True)
        need = rate * span + max(0.0, rate * tail - sum(syl[idx[0]:]))
        short = int(need + 0.999) - sum(syl[:idx[0]])
        if short > 0 and (worst is None or short > worst[0]):
            worst = (short, idx[0], num, span + ck.budget.lead_in)
    return worst


def pace_limits(lang: str | None) -> tuple[float, float]:
    """Return (N-2 floor, tempo-fit target) in syllables per second for the narration language.

    The limits are per language because syllable rates differ a lot (Turkish-calibrated limits made English scripts
    far too long). The floor comes from audio.json naturalness.limits.syllables_per_sec via naturalness.limits_for
    (its by_lang entry, else the shared min), the target from voiceover_delivery.tempo_fit via
    delivery.tempo_fit_for. Target 0 when the tempo fit is off, floor 0 when no limit is configured."""
    from app.p4_planning.audio.delivery import tempo_fit_for
    from app.p4_planning.audio.naturalness import limits_for

    audio = load_settings("audio")
    limits = (audio.get("naturalness") or {}).get("limits") or {}
    lim = limits_for(limits, lang).get("syllables_per_sec") or {}
    tf = tempo_fit_for(audio.get("voiceover_delivery") or {}, lang)
    floor = float(lim.get("min") or 0.0)
    # the estimate of a language with measured pauses already runs after the tempo fit (est_sec), so it meets the
    # window min as it is; no further allowance
    return floor, float(tf.get("target_syllables_per_sec") or 0.0) if tf.get("enabled") else 0.0


def rate_floor_errors(groups: list[tuple[int, list[int]]], texts: list[str], ck: Checks) -> list[str]:
    """Check that the read before every anchored sentence keeps the N-2 floor.

    The floor is audio.json naturalness.limits.syllables_per_sec.min; a script stretched too thin to reach a late
    cut reads below it and the take splits. Every anchored sentence is checked (_pace_short), and the read from it
    to the end counts when that is slower than the floor; the worst one is reported."""
    if not ck.rate_floor or len(groups) < 2:
        return []
    w = _pace_short(groups, texts, ck, ck.rate_floor)
    if w is None:
        return []
    short, i, num, at = w
    return [f"sentence {i + 1} on slot {num} cannot start before about {at:.1f} s, so the read before it would be "
            f"under {ck.rate_floor:g} syllables per second (N-2): add about {short} syllables before it "
            f"{fill_hint(ck)}"]


def slow_read_findings(texts: list[str], ck: Checks) -> list[str]:
    """Tell the writer when its pauses make the whole read slower than the N-2 floor.

    The voice's pace is fixed, so the script sets the rate through its pauses: many short sentences read slower than
    a few long ones. ``est_read_rate`` measures the script the way N-2 measures the take, before any paid read."""
    if not ck.rate_floor or not texts:
        return []
    rate, ev = est_read_rate(texts, ck.lang, ck.cfg)
    if not rate or rate >= ck.rate_floor:
        return []
    spare = ev["sec"] - ev.get("syllables_n2", 0) / ck.rate_floor
    return [f"the {len(texts)} sentences read at about {rate:.2f} syllables per second, under {ck.rate_floor:g} (N-2), "
            f"because {ev.get('pauses_sec', 0):.1f} s of it are pauses: take about {spare:.1f} s of pauses out by "
            f"joining short sentences{joiners(ck.cfg.get('flow'), ck.lang)} and dropping commas; keep the length and "
            "add no claim"]


def fill_hint(ck: Checks) -> str:
    """How a short read is filled: connectors that join the sentences before the cut, never a new claim."""
    return (f"(no new claim: join the sentences before it with connectors{joiners(ck.cfg.get('flow'), ck.lang)} "
            "or a run-on clause about what is on screen)")


def rate_margin_warnings(groups: list[tuple[int, list[int]]], texts: list[str], ck: Checks) -> list[str]:
    """Warn when the read before an anchored sentence sits between the N-2 floor and the tempo-fit target.

    In that band (target from audio.json voiceover_delivery.tempo_fit.target_syllables_per_sec) the take lands on
    the N-2 edge, so the warning asks for margin. Stored as plan_meta.voiceover.pace_check."""
    if not ck.rate_floor or ck.rate_target <= ck.rate_floor or len(groups) < 2 or rate_floor_errors(groups, texts, ck):
        return []
    w = _pace_short(groups, texts, ck, ck.rate_target)
    if w is None:
        return []
    short, i, num, _ = w
    return [f"sentence {i + 1} on slot {num}: the read before it sits between the N-2 floor {ck.rate_floor:g} and "
            f"the tempo-fit target {ck.rate_target:g} syllables per second: add about {short} syllables before "
            f"sentence {i + 1} {fill_hint(ck)} for margin"]


def text_extra(text_spec: dict | None) -> float:
    """Seconds a headline needs on top of its reading time, for the creative's text style; 0 without one.

    That is the entry lead before it is fully shown plus the exit (exit_before_cut_sec + its fade-out), as render
    applies them."""
    if not text_spec:
        return 0.0
    from app.p4_planning.rules import entry_lead, exit_sec

    tcfg = load_settings("text_styles")
    return entry_lead(text_spec, "Xxxxxxxxxx", False, tcfg) + exit_sec(text_spec, text_spec, tcfg)


def keyword_time_errors(groups: list[tuple[int, list[int]]], texts: list[str], ck: Checks) -> list[str]:
    """Check before any take that each headline's keyword is spoken early enough to time the text to it (N-9).

    Render starts a headline on its first spoken keyword (or up to on_word.max_lead_sec before it) and may carry it
    across the next cut, but only when its reading time + min_hold_sec fits before the room end; otherwise it stays
    on the cut, out of sync with the voice. This estimates when the sentence starting on a headline slot says the
    keyword (the syllables before the first word render would match, at a read_spread slower take) and checks that
    room. The room is the slot from where its sentence starts (a voice-led cut moves to the voice; a fixed cut
    stays) plus the next slot when render may carry into it, up to gap_min before the following headline and the
    end card. The check after the take is rules.text_windows (selection text_on_word)."""
    rule, cfg, b = ck.on_word, ck.cfg, ck.budget
    if not rule.get("enabled") or not ck.reading:
        return []
    from app.p4_planning.rules import reading_sec
    from app.p5_render.service import spoken_word

    by = {s.number: s for s in ck.slots}
    last = ck.slots[-1].number
    spread = 1 + float(cfg.get("read_spread", 0.0))
    errs = []
    for num, idx in groups:
        s = by.get(num)
        text = (s.text or "").strip() if s else ""
        if num == 1 or not text:
            continue  # the hook keeps frame 0 (PQ-3)
        t0 = b.lead_in + est_sec(texts[:idx[0]], ck.lang, b.rate, cfg)
        start = s.start if num in ck.fixed else t0  # a voice-led cut moves to its sentence
        stays = num in ck.fixed or num == last or (num + 1) in ck.fixed  # its end cut does not follow the voice
        end = (s.start if stays else start) + s.length - s.end_card
        nxt = by.get(num + 1)
        if rule.get("carry_cut") and nxt and not (nxt.text or "").strip() and not (
                nxt.number == last and nxt.role == "closing" and not nxt.end_card):
            c_end = end + nxt.length - nxt.end_card
            after = by.get(num + 2)
            if after and (after.text or "").strip():
                c_end = min(c_end, end + nxt.length - ck.gap_min)
            end = max(end, c_end)
        sent = texts[idx[0]]
        at, words = t0, []
        for w in sent.split():  # estimated word starts, as a slower take would say them
            words.append((w, at, at))
            at += word_sec(w, ck.lang, b.rate, cfg) * spread
        ow = spoken_word(text, words, start, float("inf"), rule)
        if ow is None:
            continue  # nothing render would match: it stays on the cut (the keyword check names the word)
        need = reading_sec(text, ck.reading) + ck.text_extra  # + entry lead + exit and fade
        short = ow["start"] + need + rule["min_hold_sec"] - end
        if short > rule.get("max_lead_sec", 0.0) + 1e-6 or (short > 1e-6 and ow["start"] - short < start - 1e-6):
            errs.append(f"slot {num} shows '{text}' but its sentence says '{ow['word']}' about "
                        f"{ow['start'] - t0:.1f} s in, too late to read it before the slot ends (render keeps it on "
                        f"the cut, out of sync with the voice): start the sentence with the headline's keyword, or "
                        f"use a headline word the sentence says early")
    return errs


def delivery_errors(sents: list[dict], texts: list[str], ck: Checks) -> list[str]:
    """Check the delivery arc, emphasis limits, rhythm, flow and density of the script."""
    return delivery_tag_errors(sents, texts, ck) + listen_findings(texts, ck)


def listen_findings(texts: list[str], ck: Checks) -> list[str]:
    """The checks that predict the N-11 listen (narration_flow: separate fragments): rhythm, stand-alone sentences and
    density. Advisory, but ranked in the writer's best round right after the critical findings."""
    cfg = ck.cfg
    join = joiners(cfg.get("flow"), ck.lang)
    return (rhythm_errors(texts, cfg["rhythm"], ck.hook_angle, join)
            + flow_errors(texts, cfg.get("flow"), ck.lang, ck.names, ck.facts) + density_check(texts, ck.lang, join)
            + offer_order(texts, ck))


def offer_order(texts: list[str], ck: Checks) -> list[str]:
    """A verified offer is said next to the call to action, in one of the last max_from_end + 1 sentences
    (selection.json narration.flow.offer_near_cta). An offer between two product moments breaks the thread, and a
    listener hears separate fragments."""
    rule = (ck.cfg.get("flow") or {}).get("offer_near_cta")
    if not rule or not ck.offers or len(texts) < 3:
        return []
    first = len(texts) - 1 - int(rule["max_from_end"])
    out = []
    for lab, forms in ck.offers:
        at = [i for i, t in enumerate(texts) if says_offer(t, forms)]
        if at and at[0] < first:
            out.append(f"sentence {at[0] + 1} says the offer '{lab}' between the product's moments, which breaks the "
                       f"thread: say it in sentence {first + 1} or later, next to the call to action, and carry the "
                       "product's actions on in slot order")
    return out


def delivery_tag_errors(sents: list[dict], texts: list[str], ck: Checks) -> list[str]:
    """Check the delivery arc and emphasis limits.

    The arc uses the closed audio tag catalogue (one tag per sentence fitting its stage); the emphasis limits come
    from audio.json voiceover_delivery."""
    cfg, errs = ck.cfg, []
    cat = tag_catalogue(ck)
    want = cfg["delivery"]["tags_per_sentence"] if cat else 0
    stages = stages_of(sents, ck.slots, cfg)
    for i, (s, t, st) in enumerate(zip(sents, texts, stages, strict=True)):
        n, tags = i + 1, [str(x).strip().strip("[]").strip().lower() for x in s["tags"]]
        fits = [k for k, v in cat.items() if st in (v.get("stages") or [])]
        if len(tags) > want or (ck.require_tags and len(tags) != want):
            errs.append(f"sentence {n} ({st}): give exactly {want} delivery tag(s) in tags"
                        + (f", one of {fits}" if fits else "") if want else
                        f"sentence {n}: no delivery tags (this voice reads none)")
        for x in tags:
            if cat and x not in cat:
                errs.append(f"sentence {n}: tag '{x}' is not in the catalogue; for the {st} use one of {fits}")
            elif cat and x not in fits:
                errs.append(f"sentence {n}: tag '{x}' does not fit the {st}; use one of {fits}")
        if ck.delivery:
            e = ck.delivery["emphasis"]
            if len(caps := caps_words(t, e["caps_min_len"], ck.names)) > e["max_caps_words"]:
                errs.append(f"sentence {n}: at most {e['max_caps_words']} word in capitals for emphasis (got {caps})")
            if ellipses(t) > e["max_ellipses"]:
                errs.append(f"sentence {n}: at most {e['max_ellipses']} ellipsis beat (...)")
    return errs


def density_check(texts: list[str], lang: str | None, join: str = "") -> list[str]:
    """Apply selection.json set_variety.script_density to every plan, with or without a set.

    Too many stops, commas, questions or colons make the take read as separate fragments."""
    from app.p4_planning import set_variety as sv
    from app.p4_planning.audio.naturalness import syllables as n2

    sel = load_settings("selection")
    sc = sel.get("set_variety") if "set_variety" in sel.items else None
    if not sc:
        return []
    return sv.density_errors(texts, lang, n2(" ".join(texts), lang or ""), sc, join)


def delivery_prompt(ck: Checks) -> list[str]:
    cat = tag_catalogue(ck)
    if not cat:
        return ["Delivery tags: none (leave tags empty)"]
    e = ck.delivery["emphasis"]
    order = list(dict.fromkeys(st for v in cat.values() for st in v.get("stages") or []))
    lines = [f"Delivery: every sentence has exactly {ck.cfg['delivery']['tags_per_sentence']} tag from this list, "
             "one that fits the sentence's part of the ad (the hook's slot, the feature slots, the payoff slot, the "
             "last sentence is the call to action):"]
    lines += [f"  {st}: " + ", ".join(f"{k} ({v['use']})" for k, v in cat.items() if st in v.get("stages", []))
              for st in order]
    lines.append(f"Emphasis: at most {e['max_caps_words']} keyword in CAPITALS and {e['max_ellipses']} ellipsis "
                 "(...) per sentence, only where a speaker would lean on it. No pause tags.")
    return lines


def build_prompt(brief: dict, slots: list[SlotLine], b: Budget, lang_name: str, story: dict | None,
                 cfg: dict, delivery: list[str] | None = None) -> str:
    st = story or {}
    lines = [f"Product: {brief['product_name']} · Brand: {brief['brand_name']} · Goal: {brief['goal']}",
             f"Language of the script: {lang_name}",
             f"Call to action (the last sentence says it word for word): {brief.get('cta_text') or '(none)'}",
             *([f"Offers to say once, in a sentence near the end (verified facts; the end card shows them): "
                f"{', '.join(brief['offers'])}"] if brief.get("offers") else []),
             *([f"Lead fact: {brief['lead_fact']}"] if brief.get("lead_fact") else []),
             f"Concept: {st.get('name') or '(none)'} · narrator: {st.get('voice') or '-'}"
             + (f" · hook angle: {st['hook_angle']} ({st.get('hook_angle_label') or '-'})"
                if st.get("hook_angle") else ""),
             f"Length: {b.syllables_min}–{b.syllables_max} syllables in total (about {b.rate:g} syllables per second "
             f"for a {b.video_sec:g} s ad; count the syllables of every word)",
             *(delivery or []),
             "", "Storyboard (times are where the cuts are now; audio moves each cut to the start of its sentence, "
                 "within the slot's range):"]
    need = set(required_anchors(slots))
    for s in slots:
        anchor = " · A SENTENCE STARTS HERE" if s.number in need else ""
        card = f" · end card for its last {s.end_card:.1f} s" if s.end_card else ""
        beat = f" · beat: {s.beat}" if s.beat else ""
        lines.append(f"slot {s.number} · {s.role} · {s.start:.2f}–{s.start + s.length:.2f} s (range "
                     f"{s.min_sec:.2f}–{s.max_sec:.2f} s){card} · on-screen text: {s.text or '-'}{anchor}{beat} · "
                     f"shows: {s.shows}")
    return "\n".join(lines)


@dataclass
class NarrationResult:
    answer: dict
    errors: list[str]
    rounds: int
    logs: list[str] = field(default_factory=list)
    model_version: str | None = None
    fact_warnings: list[dict] = field(default_factory=list)
    brief_context: str | None = None
    advisories: list[str] = field(default_factory=list)
    round_chosen: int | None = None


def _fact_lines(sents: list[dict]) -> list[dict]:
    return [{"slot": i + 1, "text": s.get("text", "")} for i, s in enumerate(sents)]


def write(provider: LLMProvider, system: str, prompt: str, ck: Checks, rounds: int, max_tokens: int,
          brief_row=None, project=None, claims=None) -> NarrationResult:
    """Ask the model for the script and send errors back for at most ``rounds`` corrections (T3.5).

    ``claims(sentences) -> errors`` (claim_check) is asked on every round whose answer fits the schema; its errors go
    back to the model like the others and stay as remaining errors after the last round. It is asked even when the
    round has planning errors, so a claim is fed back from the first answer.

    Every finding (critical and advisory) goes back in the rounds; the result is the BEST round, not the last: the
    fewest critical findings and claims, then the fewest listen findings (rhythm, stand-alone sentences, density: they
    predict an N-11 separate_fragments take), then the smallest timing gap beyond the voice's tempo allowance, then
    the fewest advisories (a tie keeps the later round). Its ``errors`` are the critical findings and claims only;
    ``advisories`` are recorded, never blocking."""
    prompt, bc_tag = with_brief_context(prompt, brief_row, project)
    history: list[tuple[str, str]] = []
    logs: list[str] = []
    best: tuple | None = None
    for attempt in range(rounds + 1):
        res = provider.complete_json(system=system, parts=[TextPart(prompt)], schema=schema(),
                                     max_tokens=max_tokens, task=TASK, history=history)
        if res.log_path:
            logs.append(res.log_path)
        f = findings(res.data, ck)
        schema_ok = not any(e.startswith("schema:") for e in f.critical)
        facts = voiceover_fact_warnings(_fact_lines(res.data["sentences"]), brief_row, project) if schema_ok else []
        cl = claims(res.data["sentences"]) if claims is not None and schema_ok else []  # every round
        fact_fix = [f"sentence {w['slot']}: '{w['token']}' is not in the brief or the verified product facts; remove "
                    "it or use only the stated facts (R9)" for w in facts] if bc_tag else []
        # the listen findings come right after the critical ones: they predict an N-11 separate_fragments take
        fix = f.critical + cl + fact_fix + f.listen + [x for x in f.advisory if x not in f.listen]
        score = (len(f.critical) + len(cl) + len(fact_fix), len(f.listen), f.gap, len(f.advisory))
        if best is None or score <= best[0]:
            best = (score, attempt, res, f, cl, facts)
        if not fix or attempt == rounds:
            _, k, r, bf, bcl, bfacts = best
            return NarrationResult(r.data, bf.critical + bcl, attempt, logs, r.model_version, bfacts, bc_tag,
                                   bf.advisory, k)
        history.append((res.raw_text, "Fix these errors and return the complete JSON again:\n"
                        + "\n".join(f"- {e}" for e in fix)))
    raise AssertionError("unreachable")  # pragma: no cover


# ----------------------------------------------------------------------------- plan side
def fingerprint(slots: list[SlotLine], clips: list[int], cta: str | None) -> str:
    raw = json.dumps([[s.slot_id, c, s.text] for s, c in zip(slots, clips, strict=True)] + [cta], ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def outdated(db: Session, plan: Plan) -> bool:
    """True when the model wrote the stored script for another storyboard: a clip, an on-screen text or the call to
    action changed since. The render then has the script written and recorded again. An editor's script is never
    outdated here, because the model does not replace the editor's words."""
    v = stored(plan)
    if not v or v.get("source") == "user" or not v.get("storyboard"):
        return False
    brief, slots, clips, _, _ = context(db, plan)
    return v["storyboard"] != fingerprint(slots, clips, brief.cta_text)


def context(db: Session, plan: Plan) -> tuple[Brief, list[SlotLine], list[int], Checks, dict | None]:
    from app.p4_planning import service as svc
    from app.p4_planning.audio.service import voiceover_story

    brief = db.get(Brief, plan.brief_id)
    cfg = cfg_of()
    story = voiceover_story(plan, brief)
    tslots = (plan.plan_meta or {}).get("template", {}).get("slots", [])
    rows = svc.plan_slots(db, plan)
    rc = svc.render_ctx(db, brief, plan)
    end_card = rc["end_card"]
    slots, clips, t = [], [], 0.0
    whole = sum(round(s.out_point - s.in_point, 3) for _, s in rows)  # the video length (end-card beat snap)
    for i, (seq, s) in enumerate(rows):
        length = round(s.out_point - s.in_point, 3)
        spec = tslots[i] if i < len(tslots) else {"min_sec": length, "max_sec": length}
        card = (svc.end_card_cut_len(length, end_card, whole) if i == len(rows) - 1 and seq.role == "closing"
                else 0.0)
        slots.append(SlotLine(i + 1, s.slot_id, seq.role, round(t, 3), length, float(spec["min_sec"]),
                              float(spec["max_sec"]), db.get(Clip, s.clip_id).description or "", s.on_screen_text,
                              (story or {}).get("beats", {}).get(seq.role), card or 0.0))
        clips.append(s.clip_id)
        t += length
    lang = langmod.resolve(brief).code
    vo = load_settings("audio").get("voiceover")
    voice = plan_voice(plan, lang)
    rate, src = rate_of(lang, cfg, voice)  # the voice the take will use
    rate, src = probe_rate(plan, lang, voice, rate, src)
    model = pause_model(lang)
    if model is not None:  # the rate is measured as read; the estimate runs after the tempo fit
        rate, src = round(rate * model[1], 3), f"{src} (as read) x tempo_fit max_ratio {model[1]:g}"
    rate, src = calibrated_rate(lang, rate, src, cfg, model[1] if model is not None else 1.0)
    b = budget_of(svc.target_sec_of(plan, brief), slots[-1].end_card if slots else 0.0, vo["lead_in_sec"],
                  vo["tail_sec"], rate, src, cfg)
    project = db.get(Project, brief.project_id)
    ck = Checks(slots, lang, b, brief.cta_text, load_settings("audio").get("spoken_cta"),
                list(load_settings("selection").get("claim_terms")), voice_rules(story), cfg,
                offers_of(getattr(project, "facts", None), lang), delivery_cfg(),
                [x for x in (brief.product_name, brief.brand_name) if x])
    take = vo.get("take") or {}
    ck.window = (float(take.get("max_lead_sec", 0.3)), float(take.get("anchor_late_sec", 0.6)))
    ck.fixed = fixed_slots(plan, slots, take)
    ck.rate_floor, ck.rate_target = pace_limits(lang)
    ck.hook_angle = (story or {}).get("hook_angle") or ((plan.plan_meta or {}).get("concept") or {}).get("hook_angle")
    ck.on_word = dict(((rc.get("text_spec") or {}).get("text_system") or {}).get("on_word") or {})
    ck.reading = dict(load_settings("text_styles").get("reading_time"))
    ck.gap_min = float(load_settings("qa").get("pq13_picture")["min_headline_gap_sec"])
    ck.text_extra = text_extra(rc.get("text_spec"))
    ck.facts = [f for f in getattr(project, "facts", None) or [] if isinstance(f, str)]
    ck.window_overrides = [o for o in (plan.plan_meta or {}).get("window_overrides") or [] if isinstance(o, dict)]
    sel = load_settings("selection")
    if "say_show" in sel.items:
        rule = dict(sel.get("say_show"))
        ck.say_show = {**rule, "facts_resolved": say_show_facts(rule, getattr(project, "facts", None))}
        for s, cid in zip(slots, clips, strict=True):
            tags = db.get(Clip, cid).tags or {}
            fv = tags.get("features_visible")
            ck.shows[s.number] = list(fv) if isinstance(fv, list) else None
        by_id = {fid: fact for fid, fact, _ in ck.say_show["facts_resolved"]}
        for o in (plan.plan_meta or {}).get("say_show_overrides") or []:  # a logged editor decision, per clip + fact
            fact = by_id.get(o.get("fact_id"))
            for s, cid in zip(slots, clips, strict=True):
                if fact and cid == o.get("clip_id"):
                    ck.shows[s.number] = [*(ck.shows[s.number] or []), fact]
                    ck.overrides[(s.number, fact)] = o.get("reason")
    return brief, slots, clips, ck, story


def fixed_slots(plan: Plan, slots: list[SlotLine], take: dict) -> list[int]:
    """Slot numbers whose cut does not follow the voice, as audio places the take (audio service _fixed_cuts).

    In a draft with voice-led cuts only the planned bar cuts are fixed (cut k ends slot k, so slot k + 1 starts on
    it); otherwise every slot is."""
    from app.p4_planning.audio import grid as gridmod

    if plan.status == "draft" and take.get("voice_led_cuts"):
        g = gridmod.grid_of(plan)
        bars = (((g or {}).get("snap") or {}).get("template") or {}).get("bars") or []
        return sorted(b["cut"] + 1 for b in bars if isinstance(b, dict) and isinstance(b.get("cut"), int))
    return [s.number for s in slots]


class NarrationUnusable(ValueError):
    """The plan's narration may not be voiced.

    Covers a script with remaining planning errors, fact_check errors, or an editor's script that no longer fits a
    changed storyboard. Raised by ensure_narration; the audio build fails on it (build_ai_audio_job sets the audio
    plan to failed with this message) and never falls back to the slot lines, so a faulty script is not voiced."""


def unusable_errors(v: dict | None, fp: str | None = None) -> list[str]:
    """Why the stored narration v may not be voiced ([] when it may): its remaining planning errors, its fact_check
    errors, and (for the storyboard fp) the errors that made an editor's script stale."""
    if not v:
        return []
    errs = [str(e) for e in v.get("remaining_errors") or []]
    errs += [str(f.get("message")) for f in v.get("fact_check") or []
             if isinstance(f, dict) and f.get("level") == "error"]
    st = v.get("stale")
    if isinstance(st, dict) and (fp is None or st.get("storyboard") == fp):
        errs += [str(e) for e in st.get("errors") or []]
    return errs


def _usable(plan: Plan, v: dict, fp: str) -> dict:
    errs = unusable_errors(v, fp)
    if errs:
        raise NarrationUnusable(f"plan {plan.plan_id}: the narration ({v.get('source')}) has {len(errs)} planning "
                                f"error(s) and is not voiced: {'; '.join(errs[:3])}; fix the script (UC12) or "
                                "write it again")
    return v


def _sentences_of(v: dict, slots: list[SlotLine]) -> list[dict]:
    """The stored sentences as validate takes them, anchored by slot id (a moved slot keeps its sentence)."""
    by_id = {s.slot_id: s.number for s in slots}
    return [{"text": x["text"], "tags": list(x.get("tags") or []),
             "slot": by_id.get((x.get("anchor") or {}).get("slot_id")) if x.get("anchor") else None}
            for x in v.get("sentences") or []]


def _keep_editor_script(db: Session, plan: Plan, have: dict, slots: list[SlotLine], clips: list[int], ck: Checks,
                        brief: Brief, fp: str) -> dict:
    """The storyboard changed after the editor wrote the script (UC12): the editor's words are never replaced by
    the model. Checked again on the new storyboard: still clean, it is kept (fingerprint refreshed, logged); not,
    it is marked stale and NarrationUnusable tells the editor what to fix."""
    from app.p4_planning import service as svc

    ck.require_tags = False  # as in edit_narration
    sents = _sentences_of(have, slots)
    f = findings({"sentences": sents}, ck)
    errs = f.critical  # advisories are recorded, never stale
    if errs:
        plan.plan_meta = {**(plan.plan_meta or {}), "voiceover": {**have, "stale": {
            "storyboard": fp, "errors": errs, "at": svc.now_iso()}}}
        svc._log(plan, None, "narration_stale", errors=errs[:6])
        db.commit()
        return _usable(plan, stored(plan), fp)
    v = _record(plan, sents, slots, ck, fp,
                {**{k: have[k] for k in ("source", "instruction", "model_version") if k in have},
                 "advisories": f.advisory,
                 "fact_check": voiceover_fact_warnings(_fact_lines(sents), brief, db.get(Project, brief.project_id)),
                 "pace_check": rate_margin_warnings(groups_of(sents), [x["text"].strip() for x in sents], ck)})
    svc._log(plan, None, "narration_kept", reason="the storyboard changed; the editor's script still passes")
    db.commit()
    return _usable(plan, v, fp)


def _claim_record(cl, sents: list[dict], author: str) -> dict:
    """Build voiceover.claim_check (R8): the answers, the author and the findings at the author's level.

    The model's errors are also remaining errors; the editor's are warnings."""
    if not cl.enabled:
        return {}
    lines = claim_check.voiceover_lines(sents)
    found = cl.check(lines, author)
    rec = cl.record(lines, author)
    return {"claim_check": {**rec, "findings": found}} if (rec or found) else {}


def narration_settings_versions() -> dict[str, str]:
    """{file: version} of NARRATION_SETTINGS at the current settings (a missing optional file is left out)."""
    out = {}
    for n in NARRATION_SETTINGS:
        try:
            out[n] = load_settings(n).version
        except FileNotFoundError:
            continue
    return out


def restamp_narration(db: Session, plan_id: int, user_id: int | None = None,
                      reason: str = "PQ-14 set QA: narration settings stamp") -> dict:
    """Re-run the stored script's narration checks under the current settings and stamp voiceover.settings_versions
    (read by the render QA check PQ-14, narration_settings part; set QA calls it for a missing or older stamp).

    No model call. A separate write, never _record: text, sentences, storyboard fingerprint, source and the model-run
    keys (rounds, round_chosen, remaining_errors, rewrite, llm_logs, lines, claim answers) stay byte-identical; only
    settings_versions and the re-run checks' advisories change. The checks are the deterministic ones of the write
    (findings; an editor's script without delivery tags, as in edit_narration). A critical finding at the current
    settings leaves everything as it is and returns restamped False with the finding (the fix is a rebuild). Draft or
    approved plans (as rebase_versions). A stamp is logged as change_log narration_restamp with from/to and the reason.

    Returns {"plan_id", "restamped", "current", "settings_versions", "why"}: restamped = this call wrote the stamp;
    current = the stored stamp now equals the current settings (also true when it already did)."""
    from app.p4_planning import service as svc

    plan = db.get(Plan, plan_id)
    new = narration_settings_versions()
    out = {"plan_id": plan_id, "restamped": False, "current": False, "settings_versions": None, "why": ""}
    have = stored(plan) if plan is not None else None
    if plan is None or plan.status not in ("draft", "approved"):
        return {**out, "why": f"plan {plan_id} is {plan.status if plan else 'missing'}; only a draft or approved "
                              "plan's narration is re-stamped"}
    if have is None or not have.get("sentences"):
        return {**out, "why": "no narration to re-stamp"}
    old = have.get("settings_versions")
    out["settings_versions"] = old
    if old == new:
        return {**out, "current": True, "why": "the stamp already matches the current settings"}
    _, slots, _, ck, _ = context(db, plan)
    ck.require_tags = have.get("source") != "user"
    f = findings({"sentences": _sentences_of(have, slots)}, ck)
    if f.critical:
        return {**out, "why": "the script fails its checks under the current settings (rebuild): "
                              + "; ".join(f.critical[:4])}
    plan.plan_meta = {**(plan.plan_meta or {}), "voiceover": {**have, "settings_versions": new,
                                                              "advisories": f.advisory}}
    svc._log(plan, user_id, "narration_restamp", **{"from": old, "to": new}, **svc._why(reason))
    db.commit()
    return {**out, "restamped": True, "current": True, "settings_versions": new,
            "why": "checks re-run under the current settings: no critical finding"}


def stored(plan: Plan) -> dict | None:
    v = (plan.plan_meta or {}).get("voiceover")
    return v if isinstance(v, dict) and v.get("mode") == MODE else None


def _record(plan: Plan, sents: list[dict], slots: list[SlotLine], ck: Checks, fp: str, extra: dict) -> dict:
    by_num = {s.number: s for s in slots}
    out = []
    for i, s in enumerate(sents):
        a = by_num.get(s.get("slot")) if s.get("slot") is not None else None
        out.append({"i": i, "text": s["text"].strip(), "tags": list(s.get("tags") or []),
                    "anchor": {"slot_id": a.slot_id, "slot": a.number, "kind": "start"} if a else None,
                    "beat": a.beat if a else None,
                    "syllables": syllables(s["text"], ck.lang, ck.cfg)})
    show = say_show_rows(groups_of(sents), [x["text"] for x in out], ck)
    v = {"mode": MODE, "language": ck.lang, "text": " ".join(x["text"] for x in out), "sentences": out,
         **({"say_show": show} if ck.say_show.get("facts_resolved") else {}),
         "budget": {**ck.budget.as_dict(), "syllables": sum(x["syllables"] for x in out)},
         "cta": {"sentence": len(out) - 1, "phrase": ck.cta}, "storyboard": fp, **extra,
         "settings_versions": narration_settings_versions()}  # PQ-14 narration_settings: every write stamps here
    meta = {**(plan.plan_meta or {}), "voiceover": v}
    if isinstance(meta.get("set_ledger"), dict):  # set variety: audio set_voice's voice skip reads it (read_floor)
        rr, ev = est_read_rate([x["text"] for x in out], ck.lang, ck.cfg)
        meta["set_ledger"] = {**meta["set_ledger"], "est_read_rate": rr, "est_read_source": ev}
    plan.plan_meta = meta
    return v


def rewrite_for_listener(db: Session, plan: Plan, feedback: str, trigger: str = "N-11 narration_flow") -> dict:
    """A forced model rewrite after the N-11 listener rejected the take; called once per audio job by
    build_ai_audio_job (audio.json voiceover_delivery.listener.flow_rewrite). The listener's verdict goes into the
    prompt as one more correction; the rounds, best round and critical/advisory rules are those of ensure_narration.
    Stores plan_meta.voiceover (source model) with ``rewrite: {trigger, feedback, at}`` and commits. Raises
    NarrationUnusable for an editor's script (source user: never rewritten by the model, UC12), when the voiceover is
    off or the model call failed, and when the result has critical findings."""
    from app.p4_planning import service as svc

    have = stored(plan)
    if have and have.get("source") == "user":
        raise NarrationUnusable(f"plan {plan.plan_id}: the editor's script is never rewritten by the model; the "
                                "listener's verdict is for the editor (UC12)")
    fb = " ".join((feedback or "").split())
    if not fb:
        raise ValueError("rewrite_for_listener needs the listener's verdict")
    svc._log(plan, None, "narration_listener_rewrite", reason=fb[:500])
    v = ensure_narration(db, plan, force=True, listener=fb, trigger=trigger)
    if v is None:
        raise NarrationUnusable(f"plan {plan.plan_id}: no narration (the voiceover is off or the model call failed)")
    return v


def ensure_narration(db: Session, plan: Plan, force: bool = False, listener: str | None = None,
                     trigger: str = "N-11 narration_flow") -> dict | None:
    """The plan's narration (plan_meta.voiceover), written by the model when there is none or the storyboard changed
    since the model wrote it (clips, on-screen texts, call to action). None with the voiceover off (RQ2) or when the
    model call failed (the error is logged; audio then falls back to the slot lines). An editor's script (source
    user) is never rewritten by the model unless asked (force): it is kept if it still passes, else marked stale. A
    script with planning or fact_check errors is stored for the editor to see but raises NarrationUnusable instead
    of being voiced. ``listener`` (rewrite_for_listener) is the N-11 listener's verdict on the last take: it goes
    into the prompt and is stored as voiceover.rewrite."""
    from app.p4_planning import service as svc
    from app.p4_planning.audio import voiceover as vomod

    brief = db.get(Brief, plan.brief_id)
    if brief is None or not vomod.enabled_for(brief):
        return None
    brief, slots, clips, ck, story = context(db, plan)
    fp = fingerprint(slots, clips, brief.cta_text)
    have = stored(plan)
    if have and have.get("storyboard") == fp and not force:
        return _usable(plan, have, fp)
    if have and have.get("source") == "user" and not force:
        return _keep_editor_script(db, plan, have, slots, clips, ck, brief, fp)
    ins = load_instruction(INSTRUCTION)
    lead = ((plan.plan_meta or {}).get("requested") or {}).get("lead_fact")  # set variety (instruction 3.3)
    prompt = build_prompt({"product_name": brief.product_name, "brand_name": brief.brand_name, "goal": brief.goal,
                           "cta_text": brief.cta_text, "offers": [lab for lab, _ in ck.offers], "lead_fact": lead},
                          slots, ck.budget,
                          langmod.language_info(ck.lang)["prompt_name"], story, ck.cfg, delivery_prompt(ck))
    if listener:
        prompt += ("\n\n## A listener's verdict on the last take of this ad\n" + listener + "\nWrite the script "
                   "again so a listener hears one spoken thought: carry each sentence on from the one before with a "
                   "connector or a run-on, and mix short and long sentences. Every other rule still holds.")
    rounds = load_settings("llm").get("max_correction_rounds")
    project = db.get(Project, brief.project_id)
    cl = claim_check.for_brief(db, brief, [lab for lab, _ in ck.offers])  # claims beyond the facts block

    def claims(sents: list[dict]) -> list[str]:
        return [f["message"] for f in cl.check(claim_check.voiceover_lines(sents), "model") if f["level"] == "error"]

    res, fails = None, []
    for fb in (False, True):
        try:
            res = write(get_provider(PROVIDER_TASK, fb), ins.text, prompt, ck, rounds,
                        task_config(PROVIDER_TASK, fb).get("max_tokens", 8000), brief, project,
                        claims if cl.enabled else None)
            break
        except Exception as e:  # provider, quota, network
            fails.append(f"{type(e).__name__}: {str(e)[:200]}")
            log.warning("plan %s: narration failed: %s", plan.plan_id, fails[-1])
    if res is None:
        svc._log(plan, None, "narration_failed", errors=fails)
        db.commit()
        return None
    v = _record(plan, res.answer["sentences"], slots, ck, fp,
                {"source": "model", "instruction": ins.tag, "brief_context": res.brief_context,
                 "model_version": res.model_version, "rounds": res.rounds, "remaining_errors": res.errors,
                 "advisories": res.advisories, "round_chosen": res.round_chosen,
                 "fact_check": res.fact_warnings, "llm_logs": res.logs,
                 **({"rewrite": {"trigger": trigger, "feedback": listener, "at": svc.now_iso()}}
                    if listener else {}),
                 **_claim_record(cl, res.answer["sentences"], "model"),
                 "pace_check": rate_margin_warnings(groups_of(res.answer["sentences"]),
                                                    [x["text"].strip() for x in res.answer["sentences"]], ck)})
    svc._log(plan, None, "narration_written", sentences=len(v["sentences"]), syllables=v["budget"]["syllables"],
             model_version=res.model_version, remaining_errors=res.errors)
    db.commit()
    return _usable(plan, v, fp)


def drop_window_overrides(db, plan: Plan, user_id: int | None, reason: str, sentences: list[int] | None = None
                          ) -> list[dict]:
    """Remove window overrides whose take evidence a newer take replaced.

    edit_narration keeps a record while the text before its sentence is unchanged, so it cannot drop one; this is
    the cleanup path. Removes the records of ``sentences`` (every record when None), logs window_override_removed
    with each record and the reason (required, R6/R8), commits, and returns the removed records. Draft plans only."""
    from app.p4_planning import service as svc

    svc._require_draft(plan)
    if not (reason or "").strip():
        raise svc.PlanningError("a reason is required to remove a window override (R6/R8)")
    recs = [o for o in (plan.plan_meta or {}).get("window_overrides") or [] if isinstance(o, dict)]
    gone = [o for o in recs if sentences is None or o.get("sentence") in set(sentences)]
    if not gone:
        raise svc.PlanningError("no window override to remove")
    plan.plan_meta = {**(plan.plan_meta or {}), "window_overrides": [o for o in recs if o not in gone]}
    for o in gone:
        svc._log(plan, user_id, "window_override_removed", record=o, **svc._why(reason))
    svc.recheck(db, plan)
    db.commit()
    return gone


def edit_narration(db: Session, plan: Plan, sentences: list[dict], user_id: int, reason: str | None = None,
                   window_overrides: list[dict] | None = None) -> dict:
    """UC12: the editor rewrites the script (whole text, sentences with their slot); the same checks as for the
    model; the change is logged and every anchor slot whose words changed gets FEEDBACK edit_voiceover (R6). Audio
    makes a new take from the new text. ``window_overrides`` are records with take evidence (WINDOW_OVERRIDE_FIELDS)
    that correct the fixed-cut window estimate of one sentence each; one without evidence is refused. Each is stored
    in plan_meta.window_overrides and logged; a stored one whose text before it changed is dropped. Every other
    check stays."""
    from app.p4_planning import service as svc

    svc._require_draft(plan)
    have = stored(plan)
    if have is None:
        raise svc.PlanningError("no narration yet; write it first")
    brief, slots, clips, ck, _ = context(db, plan)
    ck.require_tags = False  # UC12: the editor's sentences may leave the delivery tag out (none is sent)
    by_id = {s.slot_id: s.number for s in slots}
    ans = {"sentences": [{"text": str(s.get("text") or ""),
                          "slot": by_id.get(s["slot_id"]) if s.get("slot_id") is not None else s.get("slot"),
                          "tags": list(s.get("tags") or [])} for s in sentences]}
    try:
        recs = [window_override_record(o, ans["sentences"]) for o in window_overrides or []]
    except ValueError as ex:
        raise svc.PlanningError(str(ex)) from ex
    new = {r["sentence"] for r in recs}
    kept = [o for o in ck.window_overrides if o.get("sentence") not in new and o.get("texts") == [
        str(s["text"]).strip() for s in ans["sentences"][:o.get("sentence") or 0]]]
    had = "window_overrides" in (plan.plan_meta or {})
    ck.window_overrides = kept + recs
    f = findings(ans, ck)
    if f.critical:  # advisories are recorded with the script
        raise svc.PlanningError("; ".join(f.critical[:4]))
    cl = claim_check.for_brief(db, brief, [lab for lab, _ in ck.offers])  # the editor's claims only warn
    before = {(x["anchor"] or {}).get("slot_id"): x["text"] for x in have["sentences"] if x.get("anchor")}
    v = _record(plan, ans["sentences"], slots, ck, fingerprint(slots, clips, brief.cta_text),
                {"source": "user", "instruction": have.get("instruction"), "model_version": have.get("model_version"),
                 "advisories": f.advisory,
                 "fact_check": voiceover_fact_warnings(_fact_lines(ans["sentences"]), brief,
                                                       db.get(Project, brief.project_id)),
                 **_claim_record(cl, ans["sentences"], "editor"),
                 "pace_check": rate_margin_warnings(groups_of(ans["sentences"]),
                                                    [x["text"].strip() for x in ans["sentences"]], ck)})
    after = {(x["anchor"] or {}).get("slot_id"): x["text"] for x in v["sentences"] if x.get("anchor")}
    for sid in sorted(k for k in set(before) | set(after) if k is not None and before.get(k) != after.get(k)):
        slot_clip = clips[[s.slot_id for s in slots].index(sid)]
        db.add(Feedback(slot_id=sid, suggested_clip_id=slot_clip, selected_clip_id=slot_clip, type="edit_voiceover"))
    if had or ck.window_overrides:  # no record before or now: plan_meta keeps no window_overrides key
        plan.plan_meta = {**(plan.plan_meta or {}), "window_overrides": ck.window_overrides}
    svc._log(plan, user_id, "edit_narration", before=have.get("text"), after=v["text"], **svc._why(reason))
    for r in recs:
        svc._log(plan, user_id, "window_override", record=r, reason=r["reason"])
    db.commit()
    return v
