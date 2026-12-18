"""Voiceover story: with the voiceover on, the script call gets the plan's concept (narrator + one beat per
slot, templates.json concepts) and the closing line must say the call to action out loud; with it off, the prompt
and the voiced roles are unchanged (RQ2 freeze)."""
from types import SimpleNamespace as NS

import pytest

from app.core.rules import load_instruction, load_settings
from app.p4_planning.audio import service as svc
from app.p4_planning.audio.script import SlotBrief, build_prompt, says_cta, validate_audio

RULE = load_settings("audio").get("spoken_cta")
LIB = {"pov_story": {"voiceover": "first person: the player tells their own run",
                     "beats": {"hook": {"vo": "the POV line"}, "establishing": {"vo": "where I am"},
                               "usage": {"vo": "what I do"}, "climax": {"vo": "what I get"},
                               "closing": {"vo": "the call to action, said out loud"}}}}


class _Templates:
    items = {"concepts": {}}

    def get(self, key):
        return LIB if key == "concepts" else None


@pytest.fixture()
def lib(monkeypatch):
    real = svc.load_settings
    monkeypatch.setattr(svc, "load_settings", lambda name: _Templates() if name == "templates" else real(name))


def _slots(story=None):
    beats = (story or {}).get("beats", {})
    roles = ["hook", "establishing", "usage", "climax", "closing"]
    voiced = svc.voiced_roles_of(story)
    return [SlotBrief(i + 1, r, 3.0, f"clip {i}", "Text" if r != "establishing" else None, r in voiced, beats.get(r))
            for i, r in enumerate(roles)]


BRIEF = {"product_name": "Hexlon", "brand_name": "Orba", "goal": "sharing", "voiceover": None,
         "cta_text": "Wishlist on Steam"}


def test_prompt_unchanged_without_a_story():
    slots = _slots()
    assert build_prompt(slots, BRIEF, None, 2.6, 0.15) == build_prompt(slots, BRIEF, None, 2.6, 0.15, None, None)
    assert "Concept:" not in build_prompt(slots, BRIEF, None, 2.6, 0.15)
    assert "voiceover beat" not in build_prompt(_slots({"beats": {"hook": "x"}}), BRIEF, None, 2.6, 0.15)


def test_voiceover_off_means_no_story_and_base_roles(lib):
    plan = NS(plan_meta={"concept": {"concept": "pov_story"}})
    assert svc.voiceover_story(plan, NS(voiceover=None)) is None
    assert svc.voiced_roles_of(None) == set(load_settings("audio").get("voiceover_roles"))


def test_pov_story_narrates_the_establishing_slot_in_first_person(lib):
    plan = NS(plan_meta={"concept": {"concept": "pov_story"}})
    story = svc.voiceover_story(plan, NS(voiceover={"lang": "en", "voice": "Brian"}))
    assert story["name"] == "pov_story" and story["voice"].startswith("first person")
    assert "establishing" in svc.voiced_roles_of(story)
    p = build_prompt(_slots(story), BRIEF, None, 2.6, 0.15, None, story)
    assert "Concept: pov_story · narrator: first person" in p
    assert "slot 2 · establishing · 3.00 s · voiceover slot, at most 7 words · voiceover beat: where I am" in p
    # an unknown concept: still a story (spoken CTA), base roles
    s2 = svc.voiceover_story(NS(plan_meta={"concept": {"concept": "nope"}}), NS(voiceover={"lang": "en"}))
    assert s2 == {"name": "nope", "voice": None, "beats": {}}


@pytest.mark.parametrize("line,cta,ok", [
    ("Wishlist it on Steam now.", "Wishlist it on Steam", True),
    ("Wishlist it now on Steam.", "Wishlist on Steam", False),  # QA PQ-11 needs the phrase in order
    ("Try the Steam demo.", "Try the demo on Steam", False),
    ("Play it now.", "Wishlist on Steam", False),
    ("Hemen Steam'de istek listene ekle!", "Steam'de istek listene ekle", True),
    ("Demoyu Steam'de deneyin.", "Demoyu Steam'de dene", True),  # suffix on the last word
    ("Steam'de dene.", "Steam'de istek listene ekle", False),
    ("Join the run.", None, True),
    ("", None, False),
])
def test_spoken_cta_match(line, cta, ok):
    assert says_cta(line, cta, RULE) is ok


def test_closing_line_without_the_cta_goes_back_to_the_model():
    slots = _slots({"beats": {}})
    ans = {"lines": [{"slot": 1, "text": "Can you reach the exit?"}, {"slot": 5, "text": "Your turn now."}],
           "music_query": "synth", "tempo_bpm": [100, 120], "sfx": []}
    rule = {"slot": 5, "cta": "Wishlist on Steam", "rule": RULE}
    errs = validate_audio(ans, slots, 2.6, 0.15, [], 3, "en", rule)
    assert errs == ["slot 5 (closing): the line must say the call to action out loud, word for word ('Wishlist on "
                    "Steam')"]
    ans["lines"][1]["text"] = "Wishlist Hexlon on Steam."  # reworded: QA PQ-11 fails it, so the script check does
    assert validate_audio(ans, slots, 2.6, 0.15, [], 3, "en", rule) != []
    ans["lines"][1]["text"] = "Hexlon is waiting. Wishlist on Steam."
    assert validate_audio(ans, slots, 2.6, 0.15, [], 3, "en", rule) == []
    assert validate_audio({**ans, "lines": ans["lines"][:1]}, slots, 2.6, 0.15, [], 3, "en") == []  # VO off


def test_spoken_cta_rule_targets_the_closing_slot():
    tl = [{"number": 1, "role": "hook"}, {"number": 2, "role": "climax"}, {"number": 3, "role": "closing"}]
    r = svc.spoken_cta_rule({"beats": {}}, tl, NS(cta_text="Play free"))
    assert r["slot"] == 3 and r["cta"] == "Play free"
    assert svc.spoken_cta_rule(None, tl, NS(cta_text="x")) is None


def test_instruction_2_2():
    add = load_instruction("audio_plan_voiceover_slots")
    assert tuple(map(int, add.version.split("."))) >= (2, 2)
    for phrase in ("voiceover beat", "narrator", "call to action from the brief out loud", "same message as that text",
                   "Never a different idea", "stops the scroll"):
        assert phrase in add.text
