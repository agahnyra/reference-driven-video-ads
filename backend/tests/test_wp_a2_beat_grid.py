"""WP-A2 beat grid (render side): the CTA's beat delay on the end card and QA PQ-7's accent parts."""
import pytest

from app.core.rules import load_settings
from app.p5_render.endcard import cta_appear_sec, cta_on_beat, stagger
from app.p5_render.qa import accent_parts

CB = load_settings("end_cards").get("cta_beat")
TOL = 1 / 30


def test_cta_waits_for_the_next_downbeat_or_accent_never_earlier():
    s = cta_on_beat(0.28, [(0.1, "downbeat"), (0.45, "section"), (0.9, "downbeat")], CB)
    assert s == {"from": 0.28, "to": 0.45, "shift": 0.17, "kind": "section"}  # 0.1 is earlier: never
    assert cta_on_beat(0.28, [(0.6, "downbeat")], CB) is None  # beyond max_delay_sec 0.25
    assert cta_on_beat(0.28, [(0.28, "peak")], CB)["shift"] == 0.0
    assert cta_on_beat(0.28, [], CB) is None and cta_on_beat(0.28, [(0.3, "x")], {**CB, "enabled": False}) is None


def test_shift_moves_the_whole_entry_and_the_cta_time_together():
    anim = load_settings("end_cards").get("animations")["rise_stagger"]
    names = ["brand_mark", "tagline", "cta_glow", "cta", "platforms"]
    base = cta_appear_sec(names, anim, 1.6)
    moved = cta_appear_sec(names, {**anim, "shift": 0.17}, 1.6)
    assert moved == pytest.approx(base + 0.17, abs=1e-3)
    assert stagger(names, {**anim, "shift": 0.17}, 1.6)[1:] == stagger(names, anim, 1.6)[1:]


def _rep(climax_in: float, cta_beat=None):
    slots = [{"role": "hook", "output_in": 0.0}, {"role": "usage", "output_in": 3.0},
             {"role": "climax", "output_in": climax_in}, {"role": "closing", "output_in": 14.0}]
    return {"slots": slots, "editing": {"end_card": {"start": 18.4, "cta_appear_sec": 0.45, "cta_beat": cta_beat}}}


BEATS = {"times": [i * 0.5 for i in range(40)], "downbeats": [i * 2.0 for i in range(10)],
         "accents": [{"t": 9.0, "kind": "peak", "strength": 1.0}, {"t": 18.85, "kind": "mystery", "strength": 0.4}]}


def test_payoff_on_accent_passes_on_downbeat_or_accent_warns_on_beat_fails_off_beat():
    assert accent_parts(_rep(8.0), BEATS, TOL)[0]["on"] == "downbeat"
    assert accent_parts(_rep(9.01), BEATS, TOL)[0]["on"] == "peak"
    warn = accent_parts(_rep(8.5), BEATS, TOL)[0]
    assert warn["pass"] is True and warn["warning"]
    assert accent_parts(_rep(8.3), BEATS, TOL)[0]["pass"] is False


def test_cta_on_accent_reads_the_delayed_cta_and_treats_unknown_kinds_as_accents():
    cta = accent_parts(_rep(8.0, {"shift": 0.17}), BEATS, TOL)[1]
    assert cta["pass"] is True and cta["on"] == "mystery"  # 18.4 + 0.45 = 18.85
    assert accent_parts(_rep(8.0, None), BEATS, TOL)[1]["pass"] is None  # nothing in range: N/A


def test_no_grid_is_not_applicable():
    assert accent_parts(_rep(8.0), {"times": [0.5, 1.0]}, TOL)[0]["pass"] is None
    assert accent_parts(_rep(8.0), {}, TOL)[1]["pass"] is None
