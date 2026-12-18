"""WP-E E1: white balance across cuts, one brand grade, PQ-15 colour consistency (F3x design §20)."""
import math

import numpy as np
import pytest

from app.core.rules import load_settings
from app.p5_render import qa
from app.p5_render.edit_tools import SlotCtx, resolve_edit
from app.p5_render.ffmpeg import grade_chain
from app.p5_render.grade import cast_delta, wb_estimate, wb_gains
from app.p5_render.measure import analyse, neutral_rgb

ET = load_settings("edit_tools")
WB = ET.get("wb_match")
MCFG = load_settings("style").get("measure")
Q15 = load_settings("qa").get("pq15_colour")


def _frames(rgb, n=3, h=27, w=48):
    return np.tile(np.asarray(rgb, np.uint8), (n, h, w, 1))


def test_neutral_rgb_reads_the_cast_from_near_greys():
    f = np.zeros((1, 10, 10, 3), np.float32)
    f[..., :] = (0.55, 0.5, 0.45)  # warm grey: saturation 0.18 < 0.2, counted
    f[0, :5] = (0.9, 0.1, 0.1)  # saturated red half: not neutral
    neu, mean, share = neutral_rgb(f, MCFG)
    assert share == 0.5 and neu == pytest.approx([0.55, 0.5, 0.45], abs=1e-3)
    assert mean[0] > neu[0]  # the frame mean is pulled by the red half
    st = analyse(_frames((140, 128, 115)), 4.0, MCFG)
    assert st.neutral_share == 1.0 and st.rgb_neutral[0] > st.rgb_neutral[2]


def test_wb_gains_move_toward_the_plan_median_bounded_and_luma_neutral():
    neutral, warm, cool = [0.5, 0.5, 0.5], [0.6, 0.5, 0.4], [0.45, 0.5, 0.58]
    est = [wb_estimate(e, e, 0.3, WB) for e in (neutral, neutral, warm, cool)]
    g = wb_gains(est, WB)
    assert g[0] is None and g[1] is None  # already at the median cast (neutral)
    r, gg, b = g[2]["gains"]
    assert r < 1 < b and 1 - WB["max_gain_dev"] - 0.02 <= r and b <= 1 + WB["max_gain_dev"] + 0.02
    assert 0.2126 * r + 0.7152 * gg + 0.0722 * b == pytest.approx(1.0, abs=2e-3)  # exposure unchanged
    r2, _, b2 = g[3]["gains"]
    assert r2 > 1 > b2
    # the warm slot's cast after the gains is closer to the median than before
    after = [warm[0] * r, warm[1] * gg, warm[2] * b]
    assert cast_delta(after, neutral) < cast_delta(warm, neutral)
    assert g[2]["basis"] == "near-neutral pixels" and g[2]["strength"] == WB["strength"]


def test_wb_without_near_greys_uses_the_frame_mean_weakly_and_off_does_nothing():
    e = wb_estimate([0.6, 0.5, 0.4], [0.3, 0.6, 0.3], 0.01, WB)  # a green field: few near-neutral pixels
    assert e[0] == [0.3, 0.6, 0.3] and e[1] == WB["frame_mean_strength"] and "frame mean" in e[2]
    assert wb_gains([e, e], {**WB, "enabled": False}) == [None, None]
    assert wb_gains([e], WB) == [None]  # one slot: nothing to match
    n = wb_estimate([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], 0.3, WB)
    g = wb_gains([n, n, e], WB)  # the target is the near-neutral median; the frame-mean slot moves at most 3 %
    assert g[0] is None and g[2]["cast_target"] == [0.0, 0.0]
    assert all(abs(v - 1) <= WB["frame_mean_max_gain_dev"] + 0.02 for v in g[2]["gains"])


def test_grade_chain_applies_the_gains_first():
    g = {"gamma": 1.0, "saturation": 1.0, "contrast": 1.0, "wb": {"gains": [0.95, 1.01, 1.08]}}
    assert grade_chain(g).startswith("colorchannelmixer=rr=0.95:gg=1.01:bb=1.08,eq=")
    assert grade_chain({"gamma": 1.0, "saturation": 1.0, "contrast": 1.0}).startswith("eq=")


def test_cast_delta_units():
    assert cast_delta([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]) == 0
    assert cast_delta([0.55, 0.5, 0.5], [0.5, 0.5, 0.5]) == pytest.approx(100 * math.log(1.1), abs=0.01)


def _slots(n=4):
    roles = ["hook", "feature", "climax", "closing"]
    return [SlotCtx(i + 1, roles[i % 4], False, None, 2.0) for i in range(n)]


def test_brand_grade_gives_every_creative_the_same_look():
    bg = ET.get("brand_grade")
    ep = resolve_edit(_slots(), "conversion", {"video": {"look": "warm_cinematic"}})
    assert ep.video["look"].params == {"name": bg["default_look"], "intensity": bg["intensity"]}
    assert ep.video["look"].source == "brand_grade"
    assert any("replaced by the brand grade" in d["reason"] for d in ep.dropped)
    ep = resolve_edit(_slots(), "conversion", None, kit={"look": "cool_tech"})
    assert ep.video["look"].params["name"] == "cool_tech" and ep.video["look"].source == "brand_kit"
    ep = resolve_edit(_slots(), "conversion", None, overrides={"look": "neon_night"})
    assert ep.video["look"].params["name"] == "neon_night"  # a render override still wins
    ep = resolve_edit(_slots(), "conversion", None, overrides={"edit_profile": "classic"})
    assert ep.video.get("look") is None or ep.video["look"].source != "brand_grade"


def _side(neutral, luma, share=0.3):
    return {"neutral": neutral, "mean": neutral, "share": share, "luma": luma}


def test_pq15_colour_judges_cast_and_exposure_jumps():
    same = _side([0.5, 0.5, 0.5], 0.35)
    warm = _side([0.6, 0.5, 0.4], 0.35)
    dark = _side([0.5, 0.5, 0.5], 0.15)
    res = qa.pq15_colour([{"t": 2.0, "slots": [0, 1], "out": same, "in": same}], Q15)
    assert res["pass"] is True
    res = qa.pq15_colour([{"t": 2.0, "slots": [0, 1], "out": same, "in": warm}], Q15)
    assert res["pass"] is False and res["failed_parts"] == ["cast"] and res["cuts"][0]["cast_delta"] > 8
    res = qa.pq15_colour([{"t": 2.0, "slots": [0, 1], "out": same, "in": dark}], Q15)
    assert res["failed_parts"] == ["exposure"] and res["cuts"][0]["exposure_ratio"] > Q15["exposure_ratio_max"]
    few = _side([0.9, 0.1, 0.1], 0.35, share=0.0)  # no near-greys: the cast is not judged, exposure still is
    res = qa.pq15_colour([{"t": 2.0, "slots": [0, 1], "out": same, "in": few}], Q15)
    assert res["pass"] is True and res["cuts"][0]["cast_delta"] is None
    assert qa.pq15_colour([], Q15)["pass"] is None


def test_cut_side_on_a_rendered_frame():
    fr = np.full((40, 30, 3), 128, np.uint8)
    s = qa.cut_side(fr, MCFG)
    assert s["share"] == 1.0 and s["luma"] == pytest.approx(128 / 255, abs=0.01)


# ------------------------------------------------------------------ E1 exposure match
def test_exposure_match_pulls_every_pair_within_the_goal():
    from app.p5_render.grade import exposure_match
    xc = ET.get("exposure_match")
    def after(lumas, gammas, out):
        return [x["luma_after"] if x else m ** (1 / g) for m, g, x in zip(lumas, gammas, out, strict=True)]

    lumas, gammas = [0.2, 0.35, 0.5, 0.33], [1.2, 1.0, 0.9, 1.0]
    out = exposure_match(lumas, gammas, [None] * 4, xc)
    a = after(lumas, gammas, out)
    assert max(a) / min(a) <= xc["ratio_goal"] + 1e-3
    far = [0.2, 0.35, 0.9, 0.33]  # a blown-out shot: the step is bounded, the jump only shrinks
    out_far = exposure_match(far, gammas, [None] * 4, xc)
    b = after(far, gammas, out_far)
    assert out_far[2]["gamma"] == pytest.approx(max(xc["gamma_min"], 0.9 * np.exp(-xc["max_step"])), abs=1e-3)
    assert max(b) / min(b) < 0.9 ** (1 / 0.9) / min(b)
    for x, g in zip(out + out_far, gammas + gammas, strict=True):
        if x is not None:  # bounded: within max_step of the slot's gamma and inside the gamma range
            assert xc["gamma_min"] <= x["gamma"] <= xc["gamma_max"]
            assert abs(np.log(x["gamma"] / g)) <= xc["max_step"] + 1e-3
    assert exposure_match([0.3, 0.33], [1.0, 1.0], [None, None], xc) == [None, None]  # already matched


def test_a_light_beat_keeps_its_jump_and_qa_lists_it():
    from app.p5_render.edit_tools import Treatment
    from app.p5_render.grade import exposure_match, light_beat
    from app.p5_render.qa import pq15_colour
    xc = ET.get("exposure_match")
    reveal = Treatment("zoom_through", {}, "model", purpose="reveal")
    assert light_beat(reveal, [], xc).startswith("reveal accent")
    assert light_beat(Treatment("flash", {}, "model"), [], xc) == "flash cut"
    assert light_beat(None, [Treatment("punch_in", {}, "model", purpose="turn")], xc).startswith("turn accent")
    assert light_beat(Treatment("fade", {}, "model", purpose="build"), [], xc) is None
    out = exposure_match([0.3, 0.32, 0.8], [1.0, 1.0, 1.0], [None, None, "reveal accent (zoom_through)"], xc)
    assert out[2] is None  # the revealed bright shot keeps its exposure
    side = {"neutral": [0.5, 0.5, 0.5], "share": 0.0}
    cuts = [{"t": 2.0, "slots": [0, 1], "out": {**side, "luma": 0.2}, "in": {**side, "luma": 0.6},
             "light_beat": "reveal accent (zoom_through)"},
            {"t": 4.0, "slots": [1, 2], "out": {**side, "luma": 0.3}, "in": {**side, "luma": 0.35}}]
    res = pq15_colour(cuts, load_settings("qa").get("pq15_colour"))
    exp = res["parts"]["exposure"]
    assert exp["pass"] and exp["exempt"] == [{"t": 2.0, "why": "reveal accent (zoom_through)", "ratio": 3.0}]
    assert res["cuts"][0]["exposure_exempt"].startswith("reveal")


def test_edge_bridge_matches_the_frames_at_the_cut():
    from app.p5_render.ffmpeg import grade_chain
    from app.p5_render.framing import gamma_expr
    from app.p5_render.grade import bridge_points, edge_ratios, exposure_bridge
    xc = ET.get("exposure_match")
    rising = [np.full((9, 16), v) for v in np.linspace(0.2, 0.6, 30)]  # a shot that brightens toward its end
    r_in, r_out = edge_ratios(rising, (0.0, 0.0, 1.0, 1.0), 10.0, xc["edge_sec"])
    assert r_in < 1.0 < r_out
    flat = [np.full((9, 16), 0.4)] * 30
    assert edge_ratios(flat, None, 10.0, xc["edge_sec"]) == (1.0, 1.0)
    lumas, gammas = [0.4, 0.4], [1.0, 1.0]
    br = exposure_bridge(lumas, gammas, [(1.0, 1.6), (0.6, 1.0)], [None, None], xc)
    a, b = (0.4 * 1.6) ** (1 / br[0]["out"]), (0.4 * 0.6) ** (1 / br[1]["in"])
    assert br[0]["out"] < 1.0 < br[1]["in"]  # the bright outgoing end down, the dark incoming start up
    assert max(a, b) / min(a, b) == pytest.approx(min(br[0]["cuts"][0]["ratio"], 9), abs=1e-3)
    assert br[0]["cuts"][0]["ratio"] < br[0]["cuts"][0]["ratio_from"]
    assert exposure_bridge(lumas, gammas, [(1.0, 1.6), (0.6, 1.0)], [None, "flash cut"], xc) == [None, None]
    pts = bridge_points(1.0, br[1], 0.2, 3.0, xc)
    assert pts[0] == (0.0, br[1]["in"]) and pts[2][1] == 1.0 and pts[-1][1] == 1.0
    short = bridge_points(1.0, br[1], 0.0, 1.0, xc)  # shortened in proportion, still ordered
    assert all(t2 >= t1 for (t1, _), (t2, _) in zip(short, short[1:], strict=False))
    expr = gamma_expr(pts)
    chain = grade_chain({"gamma": expr, "saturation": 1.0, "contrast": 1.0})
    assert "eval=frame" in chain and expr in chain
    assert "eval=frame" not in grade_chain({"gamma": 1.1, "saturation": 1.0, "contrast": 1.0})


def test_cut_exposure_level_is_a_trimmed_mean():
    from app.p5_render.qa import cut_side
    mcfg = load_settings("style").get("measure")
    trim = tuple(load_settings("qa").get("pq15_colour")["exposure_trim"])
    two_tone_a = np.zeros((40, 40, 3), np.uint8)
    two_tone_a[:21], two_tone_a[21:] = 200, 40  # 52 % bright: the median sits on the bright mode
    two_tone_b = two_tone_a.copy()
    two_tone_b[:19], two_tone_b[19:] = 200, 40  # 48 % bright: the median flips to the dark mode
    a, b = cut_side(two_tone_a, mcfg, trim), cut_side(two_tone_b, mcfg, trim)
    assert a["luma_median"] / b["luma_median"] > 1.5  # the old measure saw a large jump
    assert a["luma"] / b["luma"] < 1.2  # the frames are alike


def test_a_colour_temperature_change_across_scenes_is_kept_and_listed():
    from app.p5_render.grade import lighting_changes, temperature_change
    from app.p5_render.qa import pq15_colour
    xc = ET.get("exposure_match")["temperature_exempt"]
    sun, storm = [0.62, 0.5, 0.38], [0.42, 0.5, 0.62]  # warm daylight → cool storm: R/G down, B/G up
    green = [0.45, 0.58, 0.45]  # a tint: R/G and B/G down together
    assert temperature_change(sun, storm)[1] < 10 and temperature_change([0.5] * 3, green)[1] > 80
    mild_storm = [0.58, 0.5, 0.42]  # a 12 cast change, on the warm-cool axis
    out = lighting_changes([sun, mild_storm, [0.48, 0.5, 0.53]], [0.1, 0.1, 0.1], [None, None, None],
                           ["scene_change", "same_scene"], xc, 0.04)
    assert out[1] and "warm → cool" in out[1] and out[2] is None  # same scene: never exempt
    tint = lighting_changes([[0.5] * 3, green], [0.1, 0.1], [None, None], ["scene_change"], xc, 0.04)
    assert tint == [None, None]  # a tint is an error: stays judged
    side = {"luma": 0.3, "share": 0.1}
    cuts = [{"t": 2.0, "slots": [0, 1], "out": {**side, "neutral": sun}, "in": {**side, "neutral": mild_storm},
             "lighting_change": out[1]}]
    res = pq15_colour(cuts, load_settings("qa").get("pq15_colour"))
    assert res["parts"]["cast"]["pass"] is None and res["parts"]["cast"]["exempt"][0]["why"] == out[1]


def test_the_incoming_probe_stops_before_the_end_card():
    """Golden case: cut 17.5 into the closing (until 20.0), card at 17.8, 30 fps.

    A probe 0.35 s in would land on 17.85, the card's plate; it takes the last frame before the card instead."""
    p = Q15["probe_sec"]
    t_out, t_in = qa.cut_probe_times(14.5, 17.5, 20.0, 17.8, 30.0, p)
    assert t_out == pytest.approx(17.15) and t_in == pytest.approx(17.8 - 1 / 30) and t_in < 17.8
    assert qa.cut_probe_times(14.5, 17.5, 20.0, None, 30.0, p)[1] == pytest.approx(17.85)  # no card: as before
    # a cut at 2.143 (card at 12.6) is untouched; a cut right at the card start never probes before the cut
    assert qa.cut_probe_times(0.0, 2.143, 3.429, 12.6, 30.0, p) == pytest.approx((1.793, 2.493))
    assert qa.cut_probe_times(2.0, 2.143, 3.429, 12.6, 30.0, p)[0] == pytest.approx(2.0)  # not before its slot
    assert qa.cut_probe_times(12.0, 12.59, 15.0, 12.6, 30.0, p)[1] == pytest.approx(12.59)


def test_both_sides_of_a_cut_are_measured_on_the_same_rows():
    """Golden case for the cut at 2.143: the same picture on both sides, a cool grey upper half and a
    warm grey lower half; the incoming slot's headline covers the upper half. Removing the headline rows on the
    incoming side only compares the warm half with the whole frame (a false cast); the shared rows compare like
    with like."""
    from app.p5_render.grade import cast_delta

    fr = np.zeros((100, 40, 3), np.uint8)
    fr[:50] = (128, 140, 143)  # cool grey (saturation 0.10)
    fr[50:] = (140, 133, 120)  # warm grey (saturation 0.14)
    out_cut, in_cut = [], [(0, 50)]  # rows of the incoming headline
    trim = tuple(Q15["exposure_trim"])

    def side(cut):
        return qa.cut_side(fr[qa.rows_without(0, 100, cut)], MCFG, trim)

    old = cast_delta(side(out_cut)["neutral"], side(in_cut)["neutral"])
    shared = qa.cut_rows_shared(out_cut, in_cut)
    new = cast_delta(side(shared)["neutral"], side(shared)["neutral"])
    assert side(in_cut)["share"] >= Q15["neutral_min_share"] and side(out_cut)["share"] == 1.0
    assert old > Q15["cast_delta_max"] and new == pytest.approx(0.0, abs=1e-6)
    assert qa.cut_rows_shared([(10, 20)], [(30, 40)]) == [(10, 20), (30, 40)]
