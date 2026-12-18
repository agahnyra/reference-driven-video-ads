"""With the voiceover on, a script line that clearly reads as another language than the brief's goes back to the
model (correction round) before any TTS spend. Short or name-only lines are not flagged; the cues are the on-screen
text check's (selection.json rule_text_language)."""
import pytest

from app.core.rules import load_settings
from app.p4_planning.audio import language as langmod
from app.p4_planning.audio.script import SlotBrief, validate_audio, voice_rules


@pytest.mark.parametrize("text,lang,flag", [
    ("Your run starts here, and every card counts.", "en", None),
    ("Kartlarını seç ve yolu sen kur.", "en", "Turkish"),
    ("Every card is a new path for you.", "tr", "English"),
    ("Kartlarını seç ve yolu sen kur.", "tr", None),
    ("Hexlon!", "tr", None),                      # name only: no cue, never flagged
    ("Demoyu Steam'de dene.", "tr", None),
])
def test_line_language(text, lang, flag):
    got = langmod.line_language_error(text, lang)
    assert (got is None) if flag is None else (flag in got)


def _slots():
    return [SlotBrief(1, "hook", 2.5, "", None, True, "the dare"),
            SlotBrief(2, "closing", 3.0, "", None, True, "the call to action, said out loud")]


def _answer(*lines):
    return {"lines": [{"slot": i + 1, "text": t} for i, t in enumerate(lines)], "music_query": "x",
            "tempo_bpm": [100, 120], "sfx": []}


def test_a_line_in_another_language_goes_back_to_the_model():
    assert load_settings("audio").get("script_language")["enabled"] is True
    voice = voice_rules({"name": "challenge", "hook_angle": None})
    bad = _answer("Bu yolu kim kurabilir?", "Play it on Steam now.")
    errs = validate_audio(bad, _slots(), 2.6, 0.15, [], 3, "en", None, voice)
    assert any(e.startswith("slot 1: the line reads as Turkish") and "write it in English" in e for e in errs)
    ok = _answer("Who can build this path?", "Play it on Steam now.")
    assert not any("reads as" in e for e in validate_audio(ok, _slots(), 2.6, 0.15, [], 3, "en", None, voice))


def test_no_language_check_without_the_voiceover():
    """RQ2: voiceover off (no voice rules) leaves the script call unchanged."""
    bad = _answer("Bu yolu kim kurabilir?", "Play it on Steam now.")
    assert not any("reads as" in e for e in validate_audio(bad, _slots(), 2.6, 0.15, [], 3, "en", None, None))
