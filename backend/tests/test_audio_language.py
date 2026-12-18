"""Voiceover language (tr/en per brief, Ç-35). The voiceover script (through the brief_context block), the TTS
language code and the voiceover subtitles follow BRIEF.language; BRIEF.voiceover.lang wins for the voiceover with a
warning when it differs. The default language keeps the audio_plan prompt byte-identical (RQ2 freeze). The claim
terms of the brief language (selection.json claim_terms_language) are checked on voiceover lines (R9)."""
from types import SimpleNamespace as NS

from app.core.llm.fake import FakeProvider
from app.core.rules import load_settings
from app.p1_brief.context import context_block
from app.p4_planning.audio import language as langmod
from app.p4_planning.audio.script import SlotBrief, build_prompt, validate_audio, write_script

SLOTS = [SlotBrief(1, "hook", 4.0, "a hero charges", None, True), SlotBrief(2, "cta", 2.0, "logo", None, False)]
CTX = {"product_name": "Hexlon", "brand_name": "Orba", "goal": "conversion", "voiceover": {}, "cta_text": "Play now"}
DEFAULT = load_settings("brief_context").get("language")["default"]


def _brief(**kw):
    base = {"product_name": "Hexlon", "brand_name": "Orba", "purpose": None, "target_audience": None, "avoid": None,
            "cta_text": "Play now", "goal": "conversion", "profile_id": None, "project_id": 1, "voiceover": None}
    return NS(**(base | kw))


def _answer(line: str) -> dict:
    return {"lines": [{"slot": 1, "text": line}, {"slot": 2, "text": ""}], "music_query": "epic orchestral",
            "tempo_bpm": [100, 120], "sfx": []}


def _write(brief_row=None, line="Join the heroes"):
    vl = langmod.resolve(brief_row) if brief_row is not None else None
    fake = FakeProvider({"audio_plan": [_answer(line)] * 3})
    res = write_script(fake, "SYSTEM", SLOTS, CTX, None, 4000, 2, brief_row=brief_row, project=None,
                       lang=vl.code if vl else None, lang_line=langmod.override_line(vl) if vl else None)
    return fake.calls[0]["parts"][0].text, res


def _base_prompt(wps=None) -> str:
    vo = load_settings("audio").get("voiceover")
    return build_prompt(SLOTS, CTX, None, wps or vo["words_per_second_max"], vo["lead_in_sec"])


# ----------------------------------------------------------------------------- language resolution
def test_resolve_follows_brief_language_and_voiceover_override():
    old = langmod.resolve(NS(voiceover=None))  # a row without the field (older callers)
    assert (old.code, old.source, old.warnings) == (DEFAULT, "default", [])
    tr = langmod.resolve(_brief(language="tr"))
    assert (tr.code, tr.source, tr.warnings) == ("tr", "brief.language", [])
    same = langmod.resolve(_brief(language="tr", voiceover={"lang": "TR"}))
    assert (same.code, same.source, same.warnings) == ("tr", "voiceover.lang", [])
    assert langmod.override_line(same) is None
    # an explicit voiceover language that differs from the brief language wins for the voiceover, with a warning
    mixed = langmod.resolve(_brief(language="tr", voiceover={"lang": "en"}))
    assert (mixed.code, mixed.brief_language) == ("en", "tr")
    assert [(w["rule"], w["check"], w["level"]) for w in mixed.warnings] == [
        ("voiceover_language", "language_mismatch", "warning")]
    assert mixed.warnings[0]["source"] and "differs from the brief language 'tr'" in mixed.warnings[0]["message"]
    assert langmod.override_line(mixed).startswith("Voiceover language: English.")
    # a value that is not a brief language option is ignored with a warning
    odd = langmod.resolve(_brief(language="tr", voiceover={"lang": "de"}))
    assert odd.code == "tr" and [w["check"] for w in odd.warnings] == ["unsupported_language"]


def test_turkish_speaking_rate_is_measured():
    """The Turkish speaking-rate limit is measured (test_voiceover_quality.py), not a placeholder."""
    base = load_settings("audio").get("voiceover")["words_per_second_max"]
    assert langmod.words_per_second("en", base) == base
    assert langmod.words_per_second("tr", base) < base
    assert load_settings("audio").get("voiceover_language")["placeholders"] == []
    assert langmod.placeholder_notes("tr") == [] and langmod.placeholder_notes("en") == []


# ----------------------------------------------------------------------------- script prompt
def test_default_language_prompt_is_byte_identical():
    """RQ2 freeze: the default brief language adds nothing; the prompt equals the legacy call byte for byte."""
    legacy, old = _write(None)
    text, res = _write(_brief(language=DEFAULT))
    assert text.encode() == legacy.encode() == _base_prompt().encode()
    assert res.brief_context is None and res.language == DEFAULT and old.language is None
    same, _ = _write(_brief(language=DEFAULT, voiceover={"lang": DEFAULT}))
    assert same == legacy


def test_turkish_brief_gets_the_language_block_and_turkish_limit():
    brief = _brief(language="tr")
    text, res = _write(brief, "Kahramanlara katıl")
    block, tag = context_block(brief, None)
    wps = load_settings("audio").get("voiceover_language")["words_per_second_max"]["tr"]
    assert text == f"{_base_prompt(wps)}\n\n{block}" and "- Language of all copy: Turkish" in text
    assert res.brief_context == tag and res.language == "tr" and res.words_per_second == wps
    assert "Voiceover language:" not in text  # the block alone names the language


def test_voiceover_language_override_adds_one_data_line():
    text, res = _write(_brief(language="tr", voiceover={"lang": "en"}))
    lines = text.split("\n")
    assert lines[1].startswith("Voiceover settings from the brief") and lines[3].startswith("Call to action")
    assert lines[2].startswith("Voiceover language: English.") and res.language == "en"


# ----------------------------------------------------------------------------- claim terms (R9)
def test_turkish_claim_terms_on_voiceover_lines():
    vo = load_settings("audio").get("voiceover")
    base = load_settings("selection").get("claim_terms")
    tr_terms = load_settings("selection").get("claim_terms_language")["tr"]["terms"]
    assert "garanti" in tr_terms
    answer = _answer("GARANTİLİ eğlence")
    errs = validate_audio(answer, SLOTS, vo["words_per_second_max"], vo["lead_in_sec"], base, 3, "tr")
    assert errs == ["slot 1: unverified claim term(s) ['garanti'] (R9)"]
    # English briefs: no language list, the base check is unchanged
    assert validate_audio(answer, SLOTS, vo["words_per_second_max"], vo["lead_in_sec"], base, 3, "en") == []
    assert validate_audio(answer, SLOTS, vo["words_per_second_max"], vo["lead_in_sec"], base, 3) == []
    # the base English terms are still checked on a Turkish line
    proven = _answer("Proven strateji")
    assert validate_audio(proven, SLOTS, vo["words_per_second_max"], vo["lead_in_sec"], base, 3, "tr") == [
        "slot 1: unverified claim term(s) ['proven'] (R9)"]


# ----------------------------------------------------------------------------- TTS request
class _DB:
    def __init__(self, brief):
        self.brief = brief

    def get(self, model, _id):
        return self.brief


class _RecTTS:
    name = "rec"

    def __init__(self):
        self.langs = []

    def enabled(self):
        return True

    def estimate_usd(self, text):
        return 0.0

    def synthesize(self, text, dst, voice=None, lang=None):
        self.langs.append(lang)
        raise RuntimeError("stop after recording the request")


def _tts_lang(monkeypatch, brief, off=False):
    from app.p4_planning.audio import service

    rec = _RecTTS()
    monkeypatch.setattr(service, "get_tts", lambda project_id=None: rec)
    st = service._voiceover(_DB(brief), NS(plan_id=1, brief_id=1, status="draft", plan_meta={}), None, [],
                            [{"slot_id": 7, "slot": 1, "text": "Merhaba"}])
    assert st["generated"] is False and st["status"].startswith("off" if off else "slot 7")
    return rec.langs


def test_tts_request_passes_the_brief_language_code(monkeypatch):
    on = {"voice": "Brian"}  # the voiceover is on only when the brief has voiceover settings
    assert set(_tts_lang(monkeypatch, _brief(language="tr", voiceover=on))) == {"tr"}
    # no language on the brief: the default (the stub carries BRIEF's required product and brand names, which the
    # delivery context reads)
    assert set(_tts_lang(monkeypatch, _brief(voiceover=on))) == {DEFAULT}
    assert set(_tts_lang(monkeypatch, _brief(language="tr", voiceover={"lang": "en"}))) == {"en"}
    assert _tts_lang(monkeypatch, _brief(language="tr"), off=True) == []


def test_fal_tts_maps_the_language_code(monkeypatch):
    from app.p4_planning.audio import tts

    calls = []

    def run(model, args, task=None, download_dir=None):
        calls.append(args)
        raise RuntimeError("no network in tests")

    monkeypatch.setattr(tts.fal_adapter, "enabled", lambda: True)
    monkeypatch.setattr(tts.fal_adapter, "run", run)
    t = tts.FalTTS()
    monkeypatch.setattr(t, "model", lambda: "fal-ai/elevenlabs/tts/multilingual-v2")
    try:
        t.synthesize("Merhaba", tts.storage.abspath("plans/0/audio/x.mp3"), None, "tr")
    except RuntimeError:
        pass
    assert calls[0]["language_code"] == "tr" and calls[0]["text"] == "Merhaba"
