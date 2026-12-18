"""Voiceover in the mix: the read is levelled
to one loudness before the master stage, keeping its own dynamics, so the voice sits over the ducked bed whatever
the model or voice."""
import pytest

from app.core.rules import load_settings
from app.p4_planning.audio import voiceover as vomod


def test_one_gain_levels_the_read_and_keeps_its_dynamics():
    vo = load_settings("audio").get("voiceover")
    lines = [(2.0, -20.0), (2.0, -20.0)]
    g = vomod.plan_gain_db(lines, vo["lufs"], vo["max_gain_db"])
    assert g["measured_lufs"] == pytest.approx(-20.0) and g["gain_db"] == pytest.approx(vo["lufs"] + 20.0)
    # a louder hook stays louder: one gain for the plan, weighted by duration
    g2 = vomod.plan_gain_db([(1.0, -14.0), (3.0, -22.0)], -16.0, 12.0)
    assert -22.0 < g2["measured_lufs"] < -14.0 and not g2["clamped"]


def test_gain_is_clamped_and_unmeasurable_lines_are_ignored():
    assert vomod.plan_gain_db([(2.0, -50.0)], -16.0, 12.0)["gain_db"] == 12.0
    assert vomod.plan_gain_db([(2.0, -50.0)], -16.0, 12.0)["clamped"]
    assert vomod.plan_gain_db([(2.0, None)], -16.0, 12.0)["gain_db"] == 0.0
    assert vomod.plan_gain_db([(2.0, None), (1.0, -18.0)], -16.0, 12.0)["gain_db"] == 2.0


def test_each_line_is_brought_to_the_target_within_the_trim():
    """G-7: lines of one plan can come in 2.7-4.1 dB apart; each line is brought to the target."""
    vo = load_settings("audio").get("voiceover")
    assert vo["line_trim_db"] == 4.0
    lines = [(1.5, -19.8), (2.0, -23.5), (1.0, None), (2.5, -21.0)]
    g = vomod.line_gains_db(lines, -16.0, 12.0, 4.0)
    assert g["line_gains_db"][2] == g["gain_db"]  # unmeasurable: the plan gain
    for (_, v), gain in zip(lines, g["line_gains_db"], strict=True):
        if v is not None:
            assert v + gain == pytest.approx(-16.0, abs=0.01)
    assert g["line_spread_db"] == {"before": 3.7, "after": 0.0}
    # a line far off is trimmed at most line_trim_db from the plan gain, and never beyond max_gain_db
    far = vomod.line_gains_db([(2.0, -20.0), (0.3, -40.0)], -16.0, 12.0, 4.0)
    pg = far["gain_db"]
    assert far["line_gains_db"][1] == pytest.approx(min(12.0, pg + 4.0)) and far["line_spread_db"]["after"] > 0
