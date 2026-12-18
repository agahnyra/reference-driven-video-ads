"""selection.json closing_cta (PQ-11): with the voiceover on, the last closing slot is long enough to speak the
brief's call to action as one phrase: words / words_per_second_max + lead_in_sec + tail_sec (audio.json voiceover),
rounded up to the cut grid. Example: in a 20 s pov_story plan a 5-word CTA did not fit a 2.0 s last closing slot
(4 words), so the voiceover split it over two slots."""
from types import SimpleNamespace

from app.core.rules import load_settings
from app.p4_planning import service as svc
from app.p4_planning import template as tpl
from app.p4_planning.audio import grid as ag
from app.p4_planning.audio.script import word_limit

SEL = load_settings("selection")
VO = load_settings("audio").get("voiceover")
CTA = "Try the demo on Steam"


def _brief(cta=CTA, voiceover=None, language="en"):
    return SimpleNamespace(cta_text=cta, voiceover=voiceover, language=language)


def test_the_rule_is_on_and_sourced():
    assert tuple(map(int, SEL.version.split("."))) >= (1, 28) and SEL.get("closing_cta")["enabled"]
    assert "manager decision 2026-12-08" in SEL.source("closing_cta")


def test_room_is_the_spoken_length_of_the_cta():
    need = svc.cta_room_sec(_brief(voiceover={}))
    assert need == round(5 / VO["words_per_second_max"] + VO["lead_in_sec"] + VO["tail_sec"], 3)
    assert svc.cta_room_sec(_brief(voiceover=None)) is None  # voiceover off: template unchanged (RQ2 freeze)
    assert svc.cta_room_sec(_brief(cta=None, voiceover={})) is None


def test_pov_story_closing_holds_the_cta_on_the_grid():
    t = tpl.from_goal("sharing", "build", 20, concept="pov_story")
    before = svc.grid_template(t)
    assert word_limit(before.slots[-1].duration, VO["words_per_second_max"], VO["lead_in_sec"]) < 5
    after = svc.grid_template(t, svc.cta_room_sec(_brief(voiceover={})))
    lengths = [s.duration for s in after.slots]
    beat = after.grid["beat_sec"]
    assert after.grid["bpm"] == before.grid["bpm"] and abs(sum(lengths) - 20) < 1e-6
    assert lengths[-1] == 2.5 and abs(lengths[-1] / beat - round(lengths[-1] / beat)) < 1e-6
    assert word_limit(lengths[-1], VO["words_per_second_max"], VO["lead_in_sec"]) >= 5
    assert ag.on_beat(lengths, ag.beats(after.grid, 20 + beat), ag.tolerance_sec())["ratio"] == 1.0
    for s in after.slots:
        assert s.min_sec - 1e-6 <= s.duration <= s.max_sec + 1e-6


def test_a_long_enough_closing_is_left_alone():
    t = tpl.from_goal("conversion", "punchy", 15, concept="challenge")
    need = svc.cta_room_sec(_brief(cta="Play it on Steam", voiceover={}))
    assert [s.duration for s in svc.grid_template(t, need).slots] == [s.duration for s in svc.grid_template(t).slots]
    assert tpl.with_closing_room(t, None) is t
