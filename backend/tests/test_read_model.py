"""read_model. Golden values: spelled abbreviations (USB-C read as four letters, BPA as three) and the voice pace
lookup."""
import pytest

from app.p4_planning.audio import naturalness as nat
from app.p4_planning.audio import read_model as rm


def test_voice_pace_resolves_by_name_or_id_and_defaults_to_the_control_voice():
    assert rm.voice_pace("tr", "Warm Turkish Female") == rm.voice_pace("tr", "4XsbOSxQHw4NUVaEeo2o") < 1.0
    assert rm.voice_pace("tr", None) == rm.voice_pace("tr", "Yunus") == 1.0
    assert rm.voice_pace("en", "Brian") < 1.0


def test_golden_spelled_abbreviations():
    assert rm.spelled_parts("USB-C", "en") == ["USB", "C"]
    assert rm.word_extra_syllables("USB-C", "en") == 4 - nat.syllables("USB", "en") - nat.syllables("C", "en")
    assert rm.word_extra_syllables("BPA-free", "en") == 3 - nat.syllables("BPA", "en")
    assert rm.word_extra_syllables("WWE", "en") == 7 - nat.syllables("WWE", "en")       # W is three syllables
    assert rm.word_extra_syllables("USB-C,", "tr") == rm.word_extra_syllables("USB-C", "tr") > 0


def test_ordinary_words_add_nothing():
    for w in ("Hexlon's", "macOS", "Vexora", "A", "I", "deckbuilder,", "Halden"):
        assert rm.word_extra_syllables(w, "en") == 0, w
    assert rm.text_extra_sec("Can you outrun the wolves in Hexlon?", "en") == 0.0
    assert rm.text_extra_sec("anything", "xx") == 0.0                                      # no language entry


def test_extra_seconds_are_at_the_language_rate():
    n = rm.text_extra_syllables("A USB-C base and BPA-free seals.", "en")
    assert rm.text_extra_sec("A USB-C base and BPA-free seals.", "en") == pytest.approx(n / 5.0, abs=1e-4)
    assert rm.word_extra_sec("BPA", "tr") == pytest.approx(rm.word_extra_syllables("BPA", "tr") / 6.53, abs=1e-4)


def test_copy_measures_strip_the_lead_tag():
    m = rm.copy_measures("[energetic, fast-paced] Ever lose your keys? Clip a USB-C tag on, then go.", "en")
    assert m["words"] == 11 and m["questions"] == 1 and m["sentences"] == 2 and m["commas"] == 1
    assert m["spelled_abbreviations"] == 1 and m["syllables_per_word"] > 0


def test_overflow_allowance_is_the_landing_stretch_capped_at_three_syllables():
    """An 8.5 s read before a fixed cut absorbs 0.425 s; longer reads are capped at three syllables."""
    assert rm.overflow_allowance_sec("en", 8.5, 5.0) == 0.425          # 5 % of the read, about 2.1 syllables
    assert rm.overflow_allowance_sec("tr", 8.5, 6.53) == 0.425         # about 2.8 syllables
    assert rm.overflow_allowance_sec("en", 14.0, 5.0) == 0.6           # 0.7 s capped at 3 syllables / 5.0
    assert rm.overflow_allowance_sec("tr", 14.0, 6.53) == round(3 / 6.53, 4)
    assert rm.overflow_allowance_sec("en", 0.0, 5.0) == 0.0 == rm.overflow_allowance_sec("en", 8.5, 0.0)
