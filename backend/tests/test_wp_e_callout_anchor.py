"""Feature callouts sit on the measured motion centre from analysis, never on a guess."""
from types import SimpleNamespace

import pytest

from app.core.rules import load_settings
from app.p5_render.edit_apply import SlotOut
from app.p5_render.effects import Piece
from app.p5_render.pro_edit import anchor_on_canvas, callout_anchor, source_time
from app.p5_render.service import callout_place

AC = load_settings("edit_tools").get("callout_anchor")


def win(t, x=0.6, y=0.4, s=0.05, cam=False, still=False):
    if still or cam:
        return {"t": t, "camera_only": cam, "x": None, "y": None, "spread_x": None, "spread_y": None}
    return {"t": t, "camera_only": False, "x": x, "y": y, "spread_x": s, "spread_y": s}


def meas(*ws):
    return {"action_centroid": {"step_sec": 0.5, "windows": list(ws)}}


def test_anchor_is_the_measured_centre_at_the_span_start():
    m = meas(win(0.0, 0.2, 0.2), win(0.5, 0.6, 0.4), win(1.0, 0.62, 0.42), win(1.5, 0.9, 0.9))
    anc, why = callout_anchor(m, 10.0, (10.6, 11.4), AC)  # clip starts at 10 s; the span covers windows 0.5 and 1.0
    assert anc["x"] == 0.6 and anc["y"] == 0.4 and anc["windows"] == 2 and anc["t"] == 10.5
    assert why == "measured motion centre"


@pytest.mark.parametrize("ws,word", [
    ([], "no measured"),
    ([win(0.5, still=True)], "still"),
    ([win(0.5, cam=True)], "camera"),
    ([win(0.5, s=0.2)], "spread"),
    ([win(0.5, 0.3, 0.3), win(1.0, 0.6, 0.6)], "moves"),
])
def test_no_anchor_without_a_clear_measured_subject(ws, word):
    anc, why = callout_anchor(meas(*ws), 10.0, (10.6, 11.4), AC)
    assert anc is None and word in why


def test_canvas_mapping_follows_crop_pan_and_layout():
    fr = {"window": {"x0": 0.25, "y0": 0.0, "w": 0.5, "h": 1.0}, "pan": []}
    assert anchor_on_canvas((0.5, 0.5), fr, None, 0.0, (1080, 1920)) == (540, 960)
    assert anchor_on_canvas((0.1, 0.5), fr, None, 0.0, (1080, 1920)) is None  # cropped out
    panned = {**fr, "pan": [[0.0, 0.25], [1.0, 0.5]]}
    assert anchor_on_canvas((0.5, 0.5), panned, None, 1.0, (1080, 1920))[0] == pytest.approx(0)
    stacked = {**fr, "foreground_px": [400, 1000]}
    assert anchor_on_canvas((0.5, 0.5), stacked, None, 0.0, (1080, 1920)) == (540, 900)
    assert anchor_on_canvas((0.5, 0.5), fr, (420, 1080), 0.0, (1920, 1080)) == (960, 540)  # pillar


def test_source_time_through_a_ramp():
    core = [Piece(0.0, 2.0), Piece(2.0, 3.0, 2.0)]
    assert source_time([], 1.3) == 1.3
    assert source_time(core, 1.0) == 1.0 and source_time(core, 2.25) == pytest.approx(2.5)


def slot(**kw):
    clip = SimpleNamespace(start_time=10.0, analysis_meta={"measures": meas(win(0.5), win(1.0))})
    return {"clip": clip, "render_in": 10.0, "out_start": 5.0, "out_end": 8.0,
            "render": {"framing": {"window": {"x0": 0.0, "y0": 0.0, "w": 1.0, "h": 1.0}, "pan": []},
                       "headline_box_px": kw.get("hb")}}


def test_place_puts_the_ring_on_the_subject_and_respects_budgets_and_zooms():
    s = SlotOut(consumed=3.0)
    why, anc = callout_place(s, slot(), "callout", 5.6, 6.4, 0, 0, 80, 30, None, (1080, 1920), AC)
    assert why is None and anc["canvas_px"] == [648, 768] and anc["measured"]["x"] == 0.6
    assert "per slot" in callout_place(s, slot(), "callout", 5.6, 6.4, 1, 0, 80, 30, None, (1080, 1920), AC)[0]
    assert "per video" in callout_place(s, slot(), "callout", 5.6, 6.4, 0, 2, 80, 30, None, (1080, 1920), AC)[0]
    zoomed = SlotOut(consumed=3.0, kb={"zoom": 0.07})
    assert "zoom" in callout_place(zoomed, slot(), "callout", 5.6, 6.4, 0, 0, 80, 30, None, (1080, 1920), AC)[0]
    hb = [500, 700, 800, 850]  # the headline covers the subject
    assert "headline" in callout_place(s, slot(hb=hb), "callout", 5.6, 6.4, 0, 0, 80, 30, None, (1080, 1920),
                                       AC)[0]


def test_settings_are_sourced_and_bounded():
    assert AC["max_per_video"] == load_settings("edit_tools").get("tools")["callout"]["max_per_video"]
    assert AC["max_label_words"] == 3 and 0 < AC["max_drift"] and 0 < AC["max_spread"] < 0.5
