"""voiceover_lines (voiceover on only): the hook line speaks from the plan's hook angle and
no line repeats its on-screen text; failures go back to the model in the script's correction rounds (T3.5: at most
2). With the voiceover off nothing is checked and the prompt is unchanged (RQ2)."""
from types import SimpleNamespace as NS

import pytest

from app.core.rules import load_settings
from app.p4_planning.audio import service as svc
from app.p4_planning.audio.script import (
    SlotBrief,
    build_prompt,
    echoes_text,
    speaks_angle,
    validate_audio,
    voice_rules,
)

SEL = load_settings("selection")
VL = SEL.get("voiceover_lines")
ECHO = VL["text_echo"]


def test_every_hook_angle_has_voiceover_lines():
    assert set(VL["hook_angle"]) == set(SEL.get("hook_angles")["angles"])


@pytest.mark.parametrize("line,text,echo", [
    ("Your move. Play it on Steam.", "Your move", True),  # a short text read out
    ("Spend your gold on cards.", "First, spend gold on cards", True),
    ("build your road out.", "Third, build your road out", True),
    ("Three things you do here.", "Three things you do in Hexlon", True),
    ("One: gold buys new cards.", "First, spend gold on cards", False),
    ("Now it's your run.", "Now plot your own route", False),
    ("Bet you can't escape.", "Can you reach the exit?", False),
    ("Every step drains me. Keep moving.", "Reach the exit before energy ends", False),
    ("Anything", None, False),
])
def test_text_echo(line, text, echo):
    assert echoes_text(line, text, ECHO) is echo


@pytest.mark.parametrize("angle,line,ok", [
    ("challenge", "Bet you can't escape.", True),
    ("challenge", "Think you can reach the exit?", True),
    ("challenge", "How did this path get built?", False),  # a curiosity question under a dare
    ("curiosity", "So how did it get here?", True),
    ("curiosity", "Wait for the last card...", True),
    ("curiosity", "One card. Your move.", False),
    ("problem", "Energy running out fast?", True),
    ("problem", "Build a road.", False),
    ("list", "Three reasons to play Hexlon.", True),
    ("pov", "My next card grows a forest.", True),
    ("pov", "Your next card grows a forest.", False),
    ("challenge", "Çıkışa ulaşabilir misin?", True),
    ("curiosity", "Bu yol nasıl açıldı?", True),
])
def test_hook_line_speaks_from_the_angle(angle, line, ok):
    assert speaks_angle(line, VL["hook_angle"][angle]) is ok


def _slots():
    return [SlotBrief(1, "hook", 2.5, "", "Can you get this route to the exit?", True, "the dare"),
            SlotBrief(2, "usage", 2.5, "", None, True, "what the player tries"),
            SlotBrief(3, "closing", 3.0, "", "Your move", True, "the call to action, said out loud")]


def _answer(*lines):
    return {"lines": [{"slot": i + 1, "text": t} for i, t in enumerate(lines)], "music_query": "x",
            "tempo_bpm": [100, 120], "sfx": []}


def test_validate_returns_both_errors_with_the_voice_rules():
    voice = voice_rules({"name": "payoff_first", "hook_angle": "challenge"})
    assert voice["angle"] == "challenge" and voice["label"] and voice["hint"]
    ans = _answer("How did this path get built?", "Drop the first card.", "Your move. Play it on Steam.")
    errs = validate_audio(ans, _slots(), 2.6, 0.15, [], 3, "en", None, voice)
    assert any("slot 1 (hook): the line must speak from the hook angle challenge" in e for e in errs)
    assert any("slot 3 (closing): the line repeats the on-screen text 'Your move'" in e for e in errs)
    ok = _answer("Think you can get it there?", "Drop the first card.", "Your turn now. Play it on Steam.")
    assert validate_audio(ok, _slots(), 2.6, 0.15, [], 3, "en", None, voice) == []


def test_the_call_to_action_is_not_an_echo():
    """The closing text is the call to action and the line says it out loud (spoken_cta): no echo, both rules pass."""
    voice = voice_rules({"name": "challenge", "hook_angle": "challenge"})
    slots = [*_slots()[:2], SlotBrief(3, "closing", 3.0, "", "Play it on Steam", True, "the call to action")]
    cta = {"slot": 3, "cta": "Play it on Steam", "rule": load_settings("audio").get("spoken_cta")}
    ans = _answer("Think you can get it there?", "Drop the first card.", "Your run awaits. Play it on Steam.")
    assert validate_audio(ans, slots, 2.6, 0.15, [], 3, "en", cta, voice) == []
    assert echoes_text("Play it on Steam now.", "Play it on Steam", ECHO, "Play it on Steam") is False
    assert echoes_text("Your move. Play it on Steam.", "Your move", ECHO, "Play it on Steam") is True
    assert echoes_text("Play it on Steam now.", "Play it on Steam", ECHO) is True  # without the CTA it is an echo


def test_no_rules_without_the_voiceover():
    """RQ2: voiceover off -> no story -> no voice rules; validate_audio without them is unchanged."""
    assert voice_rules(None) is None
    ans = _answer("How did this path get built?", "Drop the first card.", "Your move. Play it on Steam.")
    assert validate_audio(ans, _slots(), 2.6, 0.15, [], 3, "en") == []
    assert voice_rules({"name": None, "voice": None, "beats": {}})["angle"] is None


def test_story_and_prompt_name_the_hook_angle():
    plan = NS(plan_meta={"concept": {"concept": "challenge", "hook_angle": "challenge"}})
    story = svc.voiceover_story(plan, NS(voiceover={"lang": "en", "voice": "Eric"}, language="en"))
    assert story["hook_angle"] == "challenge" and story["hook_angle_label"] == "a dare or challenge to the viewer"
    p = build_prompt(_slots(), {"product_name": "T", "brand_name": "N", "goal": "conversion", "cta_text": "Play"},
                     None, 2.6, 0.15, None, story)
    assert "Concept: challenge · narrator: " in p and "· hook angle: challenge (a dare or challenge to the viewer)" in p
    assert svc.voiceover_story(plan, NS(voiceover=None, language="en")) is None


@pytest.mark.parametrize("line,word", [
    ("Zoom in on your traveler.", "Zoom"),
    ("Rewind it all.", "Rewind"),
    ("Look closer, plan smarter.", None),  # the viewer's attention, not the camera
    ("A close-up of the board.", "close-up"),
    ("Pan across the forest.", "Pan across"),
    ("Every card bends terrain.", None),
    ("Watch that meter drop.", None),
    ("I cut a path through the woods.", None),
])
def test_a_line_never_narrates_the_camera_or_the_edit(line, word):
    """voiceover_lines.edit_words: the player's experience, never the camera or the edit."""
    from app.p4_planning.audio.script import narrates_edit
    assert narrates_edit(line, VL["edit_words"]) == word


def test_edit_narration_goes_back_to_the_model():
    voice = voice_rules({"name": "challenge", "hook_angle": "challenge"})
    assert voice["edit"] == VL["edit_words"] and "v1.32" in SEL.source("voiceover_lines")
    ans = _answer("Think you can get it there?", "Zoom in on your traveler.", "Your turn now. Play it on Steam.")
    errs = validate_audio(ans, _slots(), 2.6, 0.15, [], 3, "en", None, voice)
    assert errs == ["slot 2 (usage): the line narrates the camera or the edit ('Zoom'); say what the user does, "
                    "feels or gains in this moment"]
    assert validate_audio(ans, _slots(), 2.6, 0.15, [], 3, "en") == []  # voiceover off: nothing is checked (RQ2)
