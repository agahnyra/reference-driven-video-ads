"""Short UI overlays inside a clip, such as a tile tooltip shown for under a second in an otherwise clean window.

Analysis observes the overlay with time spans (CLIP.analysis_meta.overlay.ui_overlay). Planning moves the window off
the padded spans, and a window that still meets one, or a clip whose overlay covers most of it, counts as a UI panel."""
from types import SimpleNamespace

from app.core.rules import load_settings
from app.p4_planning.rules import is_ui_panel
from app.p4_planning.selection import SlotSpec, candidate_lists, overlay_free, overlay_hit, window_in
from app.p4_planning.service import overlay_of
from app.p4_planning.template import from_channel
from tests.test_weak_window import MOVING, _cfg, _clip

SEL = load_settings("selection")


def _row(start, end, value, spans):
    return SimpleNamespace(start_time=start, end_time=end, analysis_meta={
        "overlay": {"ui_overlay": {"value": value, "spans": [{"start": a, "end": b} for a, b in spans],
                                   "share": 0.1, "reason": "a tile tooltip appears over the board"}}})


def test_spans_are_media_time_padded_and_clamped():
    pad = SEL.get("ui_overlay")["pad_sec"]
    # a clip at media 7.0-14.5 s: tooltip 4.0-4.8 s from the clip start
    assert overlay_of(_row(7.0, 14.5, "brief", [(4.0, 4.8)]), pad) == ([(10.5, 12.3)], False)
    # a clip at media 9.22-11.27 s: a span from the clip start is clamped to the clip
    assert overlay_of(_row(9.22, 11.27, "brief", [(0.0, 0.78)]), pad) == ([(9.22, 10.5)], False)
    assert overlay_of(_row(0.0, 2.0, "most", [(0.0, 2.0)]), pad)[1] is True
    # no record, a "no" answer or the rule switched off: unknown, nothing is claimed
    assert overlay_of(SimpleNamespace(start_time=0.0, end_time=7.0, analysis_meta={}), pad) == ([], False)
    assert overlay_of(_row(0.0, 7.0, "no", []), pad) == ([], False)
    assert overlay_of(_row(0.0, 7.0, "brief", [(4.0, 4.8)]), None) == ([], False)


def test_overlap_rules():
    c = _clip(217)
    c.overlay_spans = [(3.5, 5.3)]
    assert overlay_free(c, 0.0, 3.5) and overlay_free(c, 5.3, 1.7)
    assert not overlay_free(c, 2.0, 2.0) and not overlay_free(c, 4.0, 0.5)
    assert overlay_hit(c, 3.0, 5.0) and not overlay_hit(c, 0.0, 3.0)
    c.overlay_most = True
    assert overlay_hit(c, 0.0, 3.0)


def test_the_window_moves_off_the_tooltip():
    spec = SlotSpec(sequence_index=0, role="feature", order_index=0, duration=2.0, min_sec=2.0, max_sec=2.0)
    base, _, _ = window_in(spec, _clip(217))
    c = _clip(217)
    c.overlay_spans = [(base + 0.5, base + 1.0)]  # a tooltip inside the evidence window
    in_p, feat, _ = window_in(spec, c)
    assert feat == "ui_overlay" and overlay_free(c, in_p, 2.0)
    assert any(abs(in_p - x) < 1e-6 for x in (base - 1.5, base + 1.0))  # the nearest clean in point on either side
    # a clip covered by the overlay from start to end keeps its evidence window (nothing cleaner exists)
    c.overlay_spans = [(0.0, 8.0)]
    assert window_in(spec, c)[0] == base


def test_overlap_or_most_is_a_panel():
    ui, ml = SEL.get("ui_panel"), SEL.get("measure_labels")
    tags = {"product_part": "hex grid gameplay", "setting": "green hex tiles"}
    assert not is_ui_panel(tags, MOVING, ui, ml)
    assert is_ui_panel(tags, MOVING, ui, ml, overlay=True)


def test_a_clip_under_a_menu_is_not_offered():
    t = from_channel("instagram_reels", 15)
    menu = _clip(189, {"product_part": "hex grid gameplay", "setting": "green hex tiles"})
    menu.role_scores = {r: 9.0 for r in menu.role_scores}
    menu.overlay_spans, menu.overlay_most = [(0.0, 8.0)], True
    clips = [menu] + [_clip(i) for i in range(30, 45)]
    cands, notes = candidate_lists(t, clips, _cfg(), {}, lambda cid, a, b: MOVING)
    assert all(189 not in [c.clip_id for c in cs] for cs in cands)
