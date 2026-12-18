"""Headline reading time (design §13.9): a headline shown shorter than its reading time holds into the next
text-less slot of the same sequence with
the same picture area, up to the reading time, never past that slot's end or the end card; the hold is recorded."""
from __future__ import annotations

import pytest

from app.core.rules import load_settings
from app.p5_render.service import headline_hold, reading_sec

RT = load_settings("text_styles").get("reading_time")


def test_reading_time_golden_values():
    assert reading_sec("Shape your route, card by card", RT) == pytest.approx(30 / 15)  # a real slot: 2.0 s
    assert reading_sec("Reach the exit before energy runs out", RT) == pytest.approx(37 / 15)  # 2.467 s
    assert reading_sec("Go", RT) == RT["min_sec"]  # Netflix minimum event, 5/6 s


def test_the_c180_case_holds_into_the_next_slot():
    """A headline shown 8.40–9.73 (1.33 s); the next slot (same sequence, no text) runs to 11.07 → held to 10.40."""
    end, rec = headline_hold("Shape your route, card by card", 8.4, 9.733, {"index": 5, "end": 11.067}, 18.8, RT)
    assert end == pytest.approx(10.4)
    assert rec["held"] and rec["into_slot"] == 5 and rec["until"] == pytest.approx(10.4)
    assert rec["needed_sec"] == pytest.approx(2.0) and rec["slot_sec"] == pytest.approx(1.333)
    assert rec["extra_sec"] == pytest.approx(0.667) and "still_short_sec" not in rec


def test_long_enough_slots_are_untouched():
    assert headline_hold("Spend gold on new cards", 4.4, 6.4, {"index": 3, "end": 8.4}, None, RT) == (6.4, None)


def test_the_hold_stops_at_the_next_slot_end_and_at_the_end_card():
    text = "Reach the exit before energy runs out"  # needs 2.467 s
    end, rec = headline_hold(text, 10.65, 11.98, {"index": 8, "end": 12.6}, None, RT)
    assert end == pytest.approx(12.6) and rec["held"] and rec["still_short_sec"] == pytest.approx(0.517)
    end, rec = headline_hold(text, 10.65, 11.98, {"index": 8, "end": 14.0}, 12.4, RT)
    assert end == pytest.approx(12.4)  # never reaches the end card
    end, rec = headline_hold(text, 10.65, 11.98, {"index": 8, "end": 14.0}, 12.0, RT)
    assert end == 11.98 and not rec["held"] and "no room" in rec["why"]  # a gain under min_gain_sec


@pytest.mark.parametrize("why", ["next slot starts a new sequence", "next slot has its own text",
                                 "next slot has a different picture area"])
def test_no_hold_across_a_sequence_boundary_text_or_picture_change(why):
    end, rec = headline_hold("Shape your route, card by card", 8.4, 9.733, {"index": 5, "why_not": why}, None, RT)
    assert end == 9.733 and rec == {"needed_sec": 2.0, "slot_sec": 1.333, "held": False, "why": why}


def test_last_slot_is_recorded_without_a_hold():
    end, rec = headline_hold("A hex-grid roguelite deckbuilder", 12.0, 13.4, None, 13.4, RT)
    assert end == 13.4 and not rec["held"] and rec["why"] == "last slot"


def test_disabled_rule_changes_nothing():
    assert headline_hold("Shape your route, card by card", 8.4, 9.733, {"index": 5, "end": 11.0}, None,
                         {**RT, "enabled": False}) == (9.733, None)


class _Slot:
    def __init__(self, text):
        self.on_screen_text = text


def test_a_held_headline_hides_the_voiceover_caption_in_the_next_slot():
    """The caption hook gets the windows as drawn: the hold above (to 10.40 s, in the next slot) hides a VO word
    spoken at 10.0–10.2 s that the per-slot windows alone (8.40–9.73) would have burned under the headline."""
    from app.p4_planning.audio.subtitles import Word, burn_cues
    from app.p5_render.service import caption_windows

    info = [{"out_start": 8.4, "out_end": 9.733, "slot": _Slot("Shape your route, card by card")},
            {"out_start": 9.733, "out_end": 11.067, "slot": _Slot(None)},
            {"out_start": 11.067, "out_end": 12.4, "slot": _Slot(None)}]
    end, rec = headline_hold("Shape your route, card by card", 8.4, 9.733, {"index": 1, "end": 11.067}, None, RT)
    assert rec["held"] and end > info[0]["out_end"]
    wins = caption_windows(info, [(8.4, end)], cta_last=False)
    assert (8.4, end) in wins and max(b for _, b in wins) == pytest.approx(10.4)  # reaches into slot 5
    words = [Word("energy", 10.0, 10.2), Word("drains", 10.6, 10.9)]
    cues, rep = burn_cues(words, wins, None, 32, 2, 3.0, 0.5, 1)
    assert rep["hidden_words"]["headline"] == 1 and [c.text for c in cues] == ["drains"]
    cues, _ = burn_cues(words, caption_windows(info, [], cta_last=False), None, 32, 2, 3.0, 0.5, 1)
    assert "energy" in " ".join(c.text for c in cues)  # without the drawn window the word would be burned
    cta = caption_windows(info, [], cta_last=True)
    assert (11.067, 12.4) in cta  # the closing CTA-only slot stays hidden too


def test_a_small_hold_is_taken_when_the_exit_keeps_the_text_inside_the_slot():
    """A real headline ("Kurmak kolay"): the hold gains 0.041 s (< min_gain_sec), but with the 0.1 s exit the
    text is gone before the cut, so nothing spills: hold rather than leave the text 0.034 s short."""
    rt = {**RT, "min_gain_sec": 0.1}
    text = "Kurmak kolay"
    need = reading_sec(text, rt)
    # exit_before_cut 0.1 + fade 0.1 in the need; the text (fade included) is gone 0.1 s before the layer end
    end, rec = headline_hold(text, 11.357, 12.417, {"index": 5, "end": 13.437}, 17.54, rt, 0.067 + 0.2, 0.1)
    assert rec["held"] and end == pytest.approx(11.357 + need + 0.267) and end - 0.1 <= 12.417
    # without the exit the same small gain would put a sliver past the cut: refused as before
    end, rec = headline_hold(text, 11.357, 12.417, {"index": 5, "end": 13.437}, 17.54, rt, 0.067 + 0.2)
    assert not rec["held"] and end == 12.417
