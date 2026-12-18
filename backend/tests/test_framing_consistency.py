"""One stable, centred picture area per creative (design §18.9): the area the picture covers must not change
from slot to slot. consistent_rect picks one full-width
rect for the whole video; choose(fixed=...) frames every slot into exactly that rect."""
from __future__ import annotations

import numpy as np
import pytest

from app.core.rules import load_settings
from app.p5_render.framing import choose, consistent_rect, rect_height

FCFG = load_settings("edit_tools").get("framing")
RCFG = load_settings("style").get("reframe")
FORMATS = {k: tuple(v) for k, v in load_settings("render").get("formats").items()}
SRC = (1920, 1080)


def _blob(cx, cy, w, h, rows=54, cols=96):
    e = np.full((rows, cols), 1e-4)
    r0, r1 = int((cy - h / 2) * rows), int((cy + h / 2) * rows)
    c0, c1 = int((cx - w / 2) * cols), int((cx + w / 2) * cols)
    e[max(0, r0):r1, max(0, c0):c1] += 1
    return e / e.sum()


# a real mix: centred board, a wide UI panel (the archetype screen), hand at the bottom, a dense scene with text
MIX = [
    (_blob(0.5, 0.45, 0.3, 0.5), {}),
    (_blob(0.5, 0.45, 0.9, 0.5), {"static_share": 0.9, "length": 3.0}),
    (_blob(0.5, 0.45, 0.3, 0.4) + 2 * _blob(0.5, 0.88, 0.35, 0.16), {}),
    (_blob(0.5, 0.55, 0.3, 0.9), {"text_box": (140, 316, 940, 536)}),
    (_blob(0.62, 0.4, 0.12, 0.2), {"static_share": 0.55, "length": 3.0, "forced": "split"}),
]


def _rect(maps_kw, ar="9:16"):
    W, H = FORMATS[ar]
    return consistent_rect([e for e, _ in maps_kw], [SRC] * len(maps_kw), [kw.get("text_box") for _, kw in maps_kw],
                           [0.5] * len(maps_kw), (W, H), ar, FCFG, RCFG)


def _place(e, kw, fixed, ar="9:16"):
    W, H = FORMATS[ar]
    args = dict(prefer=["fill", "tall", "split", "stacked"], role="usage", clutter=False, static_share=0.0,
                length=2.0, anchor_x=0.5, direction=None)
    return choose(e, [], SRC, (W, H), ar, FCFG, RCFG, **{**args, **kw}, fixed=fixed)


@pytest.mark.parametrize("ar", ["9:16", "4:5"])
def test_every_slot_gets_the_identical_centred_picture_rect(ar):
    W, H = FORMATS[ar]
    a, top, trace = _rect(MIX, ar)
    fh = rect_height(a, W, H)
    assert top == int(round((H - fh) / 4)) * 2 and abs(top - (H - fh) / 2) <= 1  # centred, even row
    places = [_place(e, kw, (a, top), ar) for e, kw in MIX]
    rects = {(p.mode, p.fg) for p in places}
    assert len(rects) == 1, rects  # identical across slots: no per-slot mode, height or y
    mode, fg = rects.pop()
    assert (mode == "fill" and fg is None) if fh >= H else (mode == "tall" and fg == (top, fh))
    assert all("consistent framing" in p.reason for p in places)
    assert "requested split not applied" in places[-1].reason  # a per-slot mode request cannot move the rect
    assert trace["aspect"] == a and trace["foreground_px"] == [top, fh] and trace["tried"]


def test_the_tallest_candidate_that_keeps_enough_wins():
    W, H = FORMATS["9:16"]
    compact = [(_blob(0.5, 0.45, 0.2, 0.5), {})] * 3  # small centred content: the full 9:16 crop keeps it
    a, top, _ = _rect(compact)
    assert a == [9, 16] and top == 0
    a2, _, tr = _rect(MIX)  # wide content: a shorter, wider rect
    assert rect_height(a2, W, H) < H
    assert tr["tried"][-1]["aspect"] == a2  # the chosen rect is the last one tried
    for t in tr["tried"][:-1]:  # every taller candidate tried first failed the thresholds
        assert t["mean_visible"] < FCFG["formats"]["9:16"]["tall_min_visible"] or \
            t["min_visible"] < FCFG["formats"]["9:16"]["force_min_visible"]


def test_nothing_passes_the_widest_candidate_is_used():
    edge = [(_blob(0.05, 0.5, 0.08, 0.9), {}), (_blob(0.95, 0.5, 0.08, 0.9), {})]  # content at both frame edges
    last = FCFG["consistent"]["candidates"]["9:16"][-1]
    a, _, tr = _rect(edge)
    assert tr["tried"][-1]["aspect"] == a
    assert ("fallback" in tr["why"]) == (a == last and (tr["tried"][-1]["mean_visible"]
                                                        < FCFG["formats"]["9:16"]["tall_min_visible"]
                                                        or tr["tried"][-1]["min_visible"]
                                                        < FCFG["formats"]["9:16"]["force_min_visible"]))
    tiny = consistent_rect([edge[0][0]], [SRC], [None], [0.5], FORMATS["9:16"], "9:16",
                           {**FCFG, "consistent": {**FCFG["consistent"], "candidates": {"9:16": [[9, 16]]}}}, RCFG)
    assert tiny[0] == [9, 16] and "fallback" in tiny[2]["why"]  # a single failing candidate is still used


def test_framing_candidates_start_with_the_full_canvas():
    c = FCFG["consistent"]
    assert c["enabled"] and c["position"] == "center"
    for ar, cands in c["candidates"].items():
        W, H = FORMATS[ar]
        hs = [rect_height(a, W, H) for a in cands]
        assert hs == sorted(hs, reverse=True) and hs[0] == H  # tallest first, the full canvas first
