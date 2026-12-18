"""Prompt priming: the audio instructions (audio_plan.md, music_prompt.md) give patterns, not example words that
leak into outputs."""
from app.core.rules import load_instruction

LEAKED = ["epic orchestral adventure", "sword swing", "orchestral adventure", "warm strings", "light percussion",
          "harsh distortion", "long silence"]


def test_audio_instructions_use_patterns_not_example_words():
    for name in ("audio_plan", "music_prompt"):
        ins = load_instruction(name)
        low = ins.text.lower()
        assert not [w for w in LEAKED if w in low], name
        assert "<" in ins.text, name


def test_voiceover_addendum_has_no_example_words():
    """audio_plan_voiceover.md states rules only, with no example lines to copy."""
    ins = load_instruction("audio_plan_voiceover_slots")
    low = ins.text.lower()
    assert not [w for w in LEAKED if w in low] and '"' not in ins.text
