"""WP-E E3: direction-matched whip, match cuts, J/L split edits (F3x design §22)."""
import numpy as np
import pytest

from app.core.rules import load_settings
from app.p5_render.timeline import SegTime, plan_handles
from app.p5_render.transitions import content_motion, mark_matches, match_score, split_edit, whip_direction

TV = load_settings("edit_tools").get("transition_vocabulary")
STYLE_T = {"audio_xfade_sec": 0.06, "j_cut_sec": 0.1, "scene_change_sec": 0.2}


def _texture(h=90, w=160, seed=0):
    rng = np.random.default_rng(seed)
    import cv2

    t = cv2.GaussianBlur(rng.random((h * 2, w * 2)).astype(np.float32), (0, 0), 3)
    t = (t - t.min()) / (t.max() - t.min()) * 255
    return np.repeat(t[..., None], 3, axis=2).astype(np.uint8)


def _pan(dx_px: int, dy_px: int, n=6, h=90, w=160):
    big = _texture(h, w)
    return np.stack([big[40 + k * dy_px:40 + k * dy_px + h, 80 + k * dx_px:80 + k * dx_px + w] for k in range(n)])


def test_content_motion_sign_and_whip_direction():
    fps = 10.0
    left = content_motion(_pan(4, 0), fps)  # the window moves right over the texture: content moves left
    assert left[0] == pytest.approx(-4 * fps / 160, abs=0.02) and abs(left[1]) < 0.02
    assert whip_direction(left, TV["whip"]["min_speed"])[0] == "left"
    down = content_motion(_pan(0, -3), fps)
    assert whip_direction(down, TV["whip"]["min_speed"])[0] == "down"
    d, why = whip_direction((0.01, -0.02), TV["whip"]["min_speed"])
    assert d is None and "kept" in why
    assert whip_direction(None, 0.1)[0] is None and content_motion(_pan(1, 0, n=1), fps) is None


def test_match_score_needs_colour_and_shape_and_ignores_a_static_overlay():
    big = _texture(seed=1)
    a, near = big[:90, :160], big[2:92, 3:163]  # the same shape a few pixels on: a match
    m = match_score(a, near, TV["match"])
    assert m["match"] and m["colour"] > 0.9 and m["shape"] > 0.6
    other = _texture(seed=7)[:90, :160]
    assert not match_score(a, other, TV["match"])["match"]  # same colour, different shape
    tinted = np.clip(near.astype(int) + [60, -40, -40], 0, 255).astype(np.uint8)
    t = match_score(a, tinted, TV["match"])
    assert t["shape"] > 0.6 and not t["match"]  # same shape, different colour
    hud_a, hud_b = a.copy(), other.copy()  # a shared HUD band does not make two different shots a match
    hud_a[60:], hud_b[60:] = 255, 255
    hud_a[60:, ::8], hud_b[60:, ::8] = 0, 0
    h = match_score(hud_a, hud_b, TV["match"])
    assert h["static_share"] > 0.3 and not h["match"]


def test_a_match_stands_out_from_the_edit():
    sim = {"colour": 0.7, "shape": 0.8, "match": True}
    typical = [{"colour": 0.65, "shape": 0.78, "match": True} for _ in range(4)]
    out = mark_matches([dict(sim)] + [dict(t) for t in typical], TV["match"])
    assert not out[0]["match"]  # every cut looks like this one (one camera view): not a match
    out = mark_matches([{"colour": 0.9, "shape": 0.95, "match": True}] +
                       [{"colour": 0.4, "shape": 0.5, "match": False} for _ in range(4)] + [None], TV["match"])
    assert out[0]["match"] and out[0]["edit_median"] == [0.4, 0.5] and out[-1] is None
    few = mark_matches([{"colour": 0.9, "shape": 0.95, "match": True}], TV["match"])
    assert not few[0]["match"]


def test_split_edits():
    cfg = TV["split_edits"]
    assert split_edit("scene_change", ("feature", "usage"), "cut", cfg, 0.1) == (cfg["j_scene_change_sec"],
                                                                                 "J-cut: the next scene is heard "
                                                                                 "before it is seen")
    assert split_edit("same_scene", ("climax", "closing"), "cut", cfg, 0.1)[0] == -cfg["l_after_climax_sec"]
    assert split_edit("after_hook", ("hook", "feature"), "cut", cfg, 0.1)[0] == 0.0
    assert split_edit("same_scene", ("feature", "usage"), "fade", cfg, 0.1)[0] == 0.1  # style J on a transition
    assert split_edit("scene_change", ("a", "b"), "cut", {"enabled": False}, 0.1)[0] == 0.0


def _seg(i, o):
    return SegTime(i, o, 0.0, 20.0, 30.0)


def test_plan_handles_signed_split():
    segs = [_seg(5.0, 7.0), _seg(5.0, 7.0), _seg(5.0, 7.0)]
    b = plan_handles(segs, [("cut", "r"), ("cut", "r")], STYLE_T, [0.12, -0.15])
    assert b[0].j == 0.12 and segs[1].a_pre == pytest.approx(0.03 + 0.12)  # J: the next sound starts early
    assert b[1].j == -0.15 and segs[1].a_post == pytest.approx(0.03 + 0.15)  # L: the outgoing sound continues
    segs = [_seg(5.0, 7.0), _seg(0.0, 2.0)]  # no audio before the incoming in point: J dropped
    b = plan_handles(segs, [("cut", "r")], STYLE_T, [0.12])
    assert b[0].j == 0.0 and "J-cut dropped" in b[0].notes[0]
    segs = [_seg(5.0, 7.0), _seg(5.0, 7.0)]
    assert plan_handles(segs, [("cut", "r")], STYLE_T)[0].j == 0.0  # unchanged default
