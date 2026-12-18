"""Designed layout (PQ-9), opaque reading time (PQ-3), climax emphasis (PQ-6), digital close-up (PQ-12),
reward end card (PQ-10) and the build fingerprint (PQ-14)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.core.rules import load_settings
from app.p5_render.endcard import cta_appear_sec, item_states
from app.p5_render.ffmpeg import EndCard, SeqLayer, reward_chain
from app.p5_render.layout import frame_overlay, hud_px, hud_rows, text_zone, wordmark_shadow
from app.p5_render.measure import motion_stats
from app.p5_render.pro_edit import (
    action_trace,
    choose_closeups,
    closeup_ramp_yield,
    closeup_window,
    emphasis_moment,
    motion_share,
    slot_action,
)
from app.p5_render.reframe import Window
from app.p5_render.service import fade_tail, fingerprint, platforms_of
from app.p5_render.textstyle import TextState, readable, readable_span, timeline

FPS = 30
BRAND = {"primary_color": "#E8B33A", "secondary_color": "#15171C", "on_primary_color": "#1A1208"}


@pytest.fixture(scope="module")
def tools():
    return load_settings("edit_tools")


# ----------------------------------------------------------------------------------------------- PQ-9 layout
def _energy(seed: int, hud: bool = True) -> np.ndarray:
    """54×96 edge energy: a random board under a HUD strip (rows 1–3, bright in the middle columns)."""
    rng = np.random.default_rng(seed)
    e = rng.uniform(0.5, 1.5, (54, 96))
    if hud:
        e[1:4, 30:66] = 6.0
    return e


def test_hud_rows_found_across_gameplay_slots(tools):
    cfg = tools.get("layout")["hud"]
    win = Window(0.3, 0.0, 0.4, 1.0, 1.0)
    hud = hud_rows([_energy(k) for k in range(4)], [win] * 4, [False] * 4, cfg)
    assert hud["rows"] == [1, 3]
    assert hud["share"] == [round(1 / 54, 4), round(5 / 54, 4)]  # one margin row
    assert hud["slots"] == 4


def test_hud_rows_ignores_panels_and_needs_min_slots(tools):
    cfg = tools.get("layout")["hud"]
    win = Window(0.3, 0.0, 0.4, 1.0, 1.0)
    maps = [_energy(0), _energy(1), _energy(2, hud=False)]
    assert hud_rows(maps, [win] * 3, [False, False, True], cfg) is None  # 2 gameplay slots < min_slots 3
    # a HUD drawn on only one slot is the board, not a HUD (minimum over the slots)
    assert hud_rows([_energy(0), _energy(1, False), _energy(2, False)], [win] * 3, [False] * 3, cfg) is None


def test_text_zone_starts_under_the_hud():
    hud = {"share": [0.0185, 0.0926]}
    px = hud_px(hud, (240, 1440))
    assert px == [266, 374]
    safe = {"top": 0.14, "bottom": 0.35}
    zone = text_zone((1080, 1920), safe, px, int(0.02 * 1920))
    assert zone == [412, 1248]  # under the HUD + gap, above the bottom 35 %
    assert text_zone((1080, 1920), safe, None, 38) == [268, 1248]  # no HUD: the top safe edge
    assert hud_px(hud, (240, 1440), win_y0=0.2, win_h=0.8) is None  # the HUD cropped away


def test_frame_overlay_is_transparent_on_the_picture(tools):
    design = tools.get("layout")["designs"]["brand_card"]
    img = np.asarray(frame_overlay((1080, 1920), (240, 1440), design, BRAND))
    assert img.shape == (1920, 1080, 4)
    assert img[960, 540, 3] == 0  # picture centre untouched
    assert img[100, 540, 3] >= 240 and img[1800, 540, 3] >= 240  # opaque designed bands
    assert img[241, 2, 3] == 255  # a rounded corner is filled with the band tone


def test_wordmark_in_the_top_band_only(tools):
    design = tools.get("layout")["designs"]["brand_card"]
    wm = design["wordmark"]
    plain = np.asarray(frame_overlay((1080, 1920), (240, 1440), design, BRAND)).astype(int)
    marked = np.asarray(frame_overlay((1080, 1920), (240, 1440), design, BRAND, "Hexlon", 24)).astype(int)
    diff = np.abs(marked - plain).sum(axis=2) > 0
    rows = np.where(diff.any(axis=1))[0]
    cols = np.where(diff.any(axis=0))[0]
    assert rows.size and rows.min() > 24 and rows.max() < 240  # under the bar, inside the top band
    assert rows.max() - rows.min() <= wm["max_band_share"] * 240  # small: under a third of the band
    assert cols.max() - cols.min() <= wm["max_width_share"] * 1080 and abs((cols.min() + cols.max()) / 2 - 540) < 4
    assert not diff[1680:].any()  # the bottom band stays empty (Reels UI)


# ----------------------------------------------------------------------------------------------- PQ-3 opaque reading
def test_tail_frames_keep_the_body_readable():
    anim = {"in": "slam", "in_sec": 0.2, "slam_first_from": 1.08, "slam_from": 1.3, "out": "fade", "out_sec": 0.15}
    pacing = load_settings("text_styles").get("pacing")
    n = 54  # a hook that needs 1.8 s
    old, _ = timeline(anim, pacing, 5, 27, n, FPS, True, 0)
    assert sum(k for _, k in old) == n and readable_span(old, 5)[1] < n  # the fade eats into the reading time
    runs, _ = timeline(anim, pacing, 5, 27, n, FPS, True, 0, tail_frames=4)
    assert sum(k for _, k in runs) == n + 4
    first, count = readable_span(runs, 5)
    assert first == 0 and count == n  # first layer: readable from frame 0 for all 1.8 s
    hard, _ = timeline(anim, pacing, 5, 27, n, FPS, True, 0, tail_frames=0)
    assert sum(k for _, k in hard) == n


def test_readable_rejects_partial_states():
    assert readable(TextState(), 3)
    assert not readable(TextState(alpha=0.5), 3)
    assert not readable(TextState(words=2), 3)
    assert not readable(TextState(wipe=0.6), 3)
    assert readable(TextState(scale=1.04), 3)  # settling scale stays readable


def _info(spans, texts):
    return [{"out_start": a, "out_end": b, "slot": SimpleNamespace(on_screen_text=t)} for (a, b), t in
            zip(spans, texts, strict=True)]


BLOCK = ["own_text", "ui_panel", "end_card", "video_end"]


def test_fade_tail_blockers():
    info = _info([(0, 1.8), (1.8, 3.2), (3.2, 4.6)], ["Hook", None, "Next"])
    assert fade_tail(0, 1.8, 0.15, info, [False, True, False], 13.2, 15.0, False, BLOCK)[0] == 0.0  # next: a panel
    sec, why = fade_tail(0, 1.8, 0.15, info, [False] * 3, 13.2, 15.0, False, BLOCK)
    assert sec == 0.15 and "fades out" in why
    assert fade_tail(1, 3.2, 0.15, info, [False] * 3, 13.2, 15.0, False, BLOCK)[0] == 0.0  # own text next
    assert fade_tail(2, 13.2, 0.15, info, [False] * 3, 13.2, 15.0, False, BLOCK)[1].endswith("end card starts")
    assert fade_tail(0, 1.8, 0.0, info, [False] * 3, None, 15.0, False, BLOCK)[0] == 0.0


# ----------------------------------------------------------------------------------------------- PQ-6 emphasis
def test_slot_action_prefers_the_analysis_trace(tools):
    cfg = tools.get("emphasis")
    motion = {"fps": 10, "diffs": [0, 1, 9, 1, 0], "centroids": [[0.5, 0.5]] * 5, "grid": [[1.0]]}
    a = slot_action({"peak_sec": 2.4, "centroid": [[2.4, 0.3, 0.6]]}, motion, 2.0, 1.0, cfg)
    assert a["peak"] == 0.4 and a["centroid"] == [0.3, 0.6]
    assert a["source"].startswith("analysis (CLIP.analysis_meta.measures")
    b = slot_action({"peak_sec": 9.0}, motion, 2.0, 1.0, cfg)  # the trace's peak is outside the slot
    assert b["source"].startswith("frame difference") and b["peak"] == pytest.approx(0.3)


def test_emphasis_snaps_to_the_beat_within_one_frame(tools):
    cfg = tools.get("emphasis")
    m = emphasis_moment(0.75, 9.3, 1.35, [9.7, 10.02, 10.5], FPS, cfg)
    assert m["beat"] == 10.02 and abs(m["offset_frames"]) <= 1
    assert abs(m["t"] - m["beat"]) <= 1 / FPS + 1e-9
    far = emphasis_moment(0.75, 9.3, 1.35, [5.0], FPS, cfg)
    assert far["beat"] is None and far["t"] == pytest.approx(10.05, abs=1 / FPS)
    edge = emphasis_moment(1.34, 9.3, 1.35, [], FPS, cfg)  # kept min_hold_sec before the slot end
    assert edge["t_slot"] <= 1.35 - cfg["min_hold_sec"] + 1 / FPS


# ----------------------------------------------------------------------------------------------- PQ-12 close-up
def test_closeup_pixel_floor_on_a_3x4_rect_from_4k(tools):  # zoom range x1.5-2.5; the pixel floor wins
    cfg = tools.get("closeup")
    win = Window(0.3229, 0.0, 0.4167, 1.0, 0.874)  # 3:4 window of a 16:9 source
    w, rec = closeup_window(win, [0.52, 0.64], (3840, 2160), (1080, 1440), cfg)
    assert rec["zoom_cap_by_pixels"] == pytest.approx(1.646, abs=0.002)  # under the asked x1.8: the floor wins
    assert rec["zoom"] == rec["zoom_cap_by_pixels"] and not rec["capped_by_pixels"]  # inside x1.5-2.5
    assert rec["source_px_per_output_px"] >= cfg["min_source_px_ratio"] - 1e-3
    assert win.x0 <= w.x0 and w.x0 + w.w <= win.x0 + win.w + 1e-9 and 0 <= w.y0 and w.y0 + w.h <= 1 + 1e-9
    # 4:5 (a near-square rect): the target zoom fits under the floor
    _, rec45 = closeup_window(Window(0.2187, 0, 0.5625, 1.0, 1.0), [0.5, 0.5], (3840, 2160), (1080, 1080), cfg)
    assert rec45["zoom"] == cfg["zoom_target"] and not rec45["capped_by_pixels"]
    # a 1080p source cannot be zoomed without upscaling
    none, why = closeup_window(win, [0.5, 0.5], (1920, 1080), (1080, 1440), cfg)
    assert none is None and "zoom_floor" in why["why"]


def test_choose_closeups_alternates(tools):
    cfg = tools.get("closeup")
    cands = [{"index": k, "eligible": True, "score": s} for k, s in [(1, 0.9), (2, 0.8), (3, 0.7), (5, 0.6)]]
    assert choose_closeups(cands, 9, cfg) == [1, 3, 5]  # max_share 0.4 of 9 → 3, never adjacent
    assert choose_closeups(cands, 5, cfg) == [1, 3]
    assert choose_closeups([{"index": 4, "eligible": False, "score": 1}], 9, cfg) == []


def test_ramp_yields_one_slot_to_the_closeup_only_when_ramps_take_every_open_slot(tools):
    """Golden cases from the edit reports of a rendered set: the slots the close-up rules leave open (ignoring the
    retime), the slots the speed ramps took and the slot lengths."""
    assert tools.get("closeup")["ramp_yield"] is True
    # slot 4 (1.24 s) open, ramps on 2 and 3 -> it yields
    assert closeup_ramp_yield([3], {2, 3}, [1.8, 1.92, 1.8, 1.237, 1.24, 1.11, 2.15, 3.75]) == 3
    # slot 5 (1.67 s) open, ramps on 3 and 4 -> it yields
    assert closeup_ramp_yield([4], {3, 4}, [2.67, 2.73, 3.0, 2.4, 1.671, 1.93, 2.5, 3.1]) == 4
    # unchanged: open slots without a ramp, nothing open, or no ramps at all
    assert closeup_ramp_yield([2], {3, 4}, [2.14, 1.29, 1.71, 2.06, 1.71, 1.37, 2.0, 2.71]) is None
    assert closeup_ramp_yield([], {3}, [1.68, 2.54, 2.07, 2.15, 1.0, 2.13, 3.44]) is None
    assert closeup_ramp_yield([3, 5, 7], {5, 6}, [1.76, 1.99, 1.5, 1.4, 1.5, 1.15, 1.44, 1.26, 2.5, 3.0, 2.5]) is None
    assert closeup_ramp_yield([3], set(), [2.14, 1.72, 1.71, 1.71, 1.71, 1.29, 2.0, 2.71]) is None
    # two ramp-only slots: the longer one, the earlier on a tie; only one slot ever yields
    assert closeup_ramp_yield([2, 4], {2, 4}, [2.0, 2.0, 1.5, 2.0, 1.8]) == 4
    assert closeup_ramp_yield([2, 4], {2, 4}, [2.0, 2.0, 1.8, 2.0, 1.8]) == 2


def test_motion_share_and_motion_stats():
    g = [[0, 0, 0, 0], [0, 4, 4, 0], [0, 0, 0, 0]]
    assert motion_share(g, Window(0.25, 0.3, 0.5, 0.4, 1.0)) == 1.0
    frames = np.zeros((3, 96, 160, 3), np.uint8)
    frames[1, 10:20, 120:140] = 200
    st = motion_stats(frames, 10.0)
    assert len(st["diffs"]) == 2 and st["diffs"][0] > 0
    assert st["centroids"][0][0] > 0.7  # the change sits on the right


# ----------------------------------------------------------------------------------------------- PQ-10 end card
GAME_BRIEF = ("Get PC and Mac strategy players to play Hexlon on Steam. "
                "PC and Mac players who enjoy roguelite deckbuilders.")


def test_badge_never_repeats_the_store_the_cta_names():
    ecfg = load_settings("end_cards")
    plats, why = platforms_of({}, "Play it on Steam", ecfg, GAME_BRIEF)
    assert plats == ["PC · Mac"] and "Steam" in why  # the device line, not STEAM again
    assert platforms_of({}, "Play it on Steam", ecfg, "Strategy fans.")[0] == []  # no device named: no badge
    assert platforms_of({"platforms": ["Steam"]}, "Play it on Steam", ecfg, GAME_BRIEF)[0] == ["PC · Mac"]
    assert platforms_of({"platforms": ["Steam", "Xbox"]}, "Play it on Steam", ecfg, "")[0] == ["Xbox"]
    assert platforms_of({"platforms": ["PC"]}, "Wishlist now", ecfg, "")[0] == ["PC"]
    assert platforms_of({}, "Wishlist now", ecfg, GAME_BRIEF) == ([], "none")
    assert platforms_of({}, "Play it on Steam", ecfg, "Macintosh and PCs")[0] == []  # whole words only


def test_cta_keeps_breathing_with_its_glow():
    anim = load_settings("end_cards").get("animations")["pop_loop"]
    names = ["brand_mark", "tagline", "cta_glow", "cta", "platforms"]
    runs = item_states(names, anim, 1.8, FPS, (1080, 1920))
    frames = [st for st, n in runs for _ in range(n)]
    assert len(frames) == 54
    cta = [f[names.index("cta")][3] for f in frames[30:]]
    glow = [f[names.index("cta_glow")][0] for f in frames[30:]]
    assert max(cta) > 1.03 and min(cta) < 1.01  # the pulse keeps going after the CTA lands
    assert max(glow) - min(glow) > 0.3


def test_reward_chain_zooms_blurs_darkens_and_flashes():
    r = load_settings("end_cards").get("backgrounds")["reward_freeze"]
    e = EndCard(13.2, 1.8, SeqLayer(Path("x"), 0, 0, 1080, 1920, 13.2, 15.0, 1, 54), mode="reward", darken=r["darken"],
                reward=r["reward"], reward_zoom=1.3333, reward_center=(0.4, 0.5))
    s = reward_chain(e, 1080, 1920)
    assert "eval=frame" in s and "gblur=sigma=" in s and "lutyuv=y=val*0.55" in s
    assert "eq=gamma='1+0.600*pow(max(0,1-t/0.150),2)'" in s and "color=white" not in s  # no white
    assert "1.3333" in s and "\\," not in s


# ----------------------------------------------------------------------------------------------- PQ-14
def test_fingerprint_changes_with_content(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text("1")
    b.write_text("2")
    f1 = fingerprint([a, b], tmp_path)
    assert f1 == fingerprint([b, a], tmp_path) and len(f1) == 12
    b.write_text("3")
    assert fingerprint([a, b], tmp_path) != f1


# -------------------------------------------------------------------------------------- the analysis action trace
MEASURES = {"action_peak_sec": 3.0, "action_peak_value": 6.0, "action_peak_is_still": False,
            "action_peaks": [{"t": 3.0, "value": 6.0}, {"t": 1.5, "value": 4.0}],
            "action_centroid": {"step_sec": 0.5, "windows": [
                {"t": 1.0, "x": 0.3, "y": 0.6, "camera_only": False},
                {"t": 1.5, "x": None, "y": None, "camera_only": False},
                {"t": 2.0, "x": 0.9, "y": 0.1, "camera_only": True}]}}


def test_action_trace_maps_clip_seconds_to_the_slot(tools):
    tr = action_trace(MEASURES, 10.0, 11.0, 1.5)  # slot = clip seconds 1.0–2.5: the 1.5 s peak, not the 3.0 s one
    assert tr["peak_sec"] == 11.5
    assert tr["centroid"] == [[11.25, 0.3, 0.6]]  # window centre; still and camera-only windows dropped
    a = slot_action(tr, {"fps": 4, "diffs": [], "centroids": []}, 11.0, 1.5, tools.get("emphasis"))
    assert a["peak"] == 0.5 and a["centroid"] == [0.3, 0.6]
    assert a["source"].startswith("analysis (CLIP.analysis_meta.measures")
    assert action_trace({**MEASURES, "action_peak_is_still": True}, 10.0, 11.0, 1.5)["peak_sec"] is None
    assert action_trace(None, 0, 0, 1) is None


def test_cta_appear_time():
    anim = load_settings("end_cards").get("animations")["pop_loop"]
    names = ["brand_mark", "tagline", "cta_glow", "cta", "platforms", "brand_line"]
    t = cta_appear_sec(names, anim, 1.8)
    assert t == round(anim["start"] + 2 * anim["item_delay"], 3)  # the glow takes no stagger slot
    assert cta_appear_sec(["brand_mark"], anim, 1.8) is None


# ----------------------------------------------------------------------------------------------- dim lift
def test_dim_clip_is_never_darkened_by_the_look(tools):
    from app.p5_render.grade import dim_lift, look_luma

    cfg = tools.get("dim_lift")
    punchy = tools.get("looks")["punchy_contrast"]
    g = {"gamma": 1.2, "contrast": 1.0}
    assert look_luma(0.12, punchy, 1.0) < 0.12  # the punchy look darkens the climax clip (luma 0.12)
    gam, rec = dim_lift(0.12, g, punchy, 1.0, cfg)
    assert gam > 1.2 and rec["after_look"] > 0.12  # brighter than its source after the look
    mild = dim_lift(0.17, g, punchy, 1.0, cfg)  # a less dim clip reaches the floor within the bound
    assert mild[1]["after_look"] >= cfg["floor_luma"] - 1e-3 and not mild[1]["capped"]
    assert dim_lift(0.35, g, punchy, 1.0, cfg) == (1.2, None)  # not dim: untouched
    very = dim_lift(0.02, {"gamma": 1.0, "contrast": 1.0}, punchy, 1.0, cfg)
    assert very[0] == cfg["gamma_max"] and very[1]["capped"]  # bounded


def test_wordmark_shadow_sits_under_the_letters_and_only_when_set(tools):
    """The band wordmark carries a soft shadow; none without a shadow setting."""
    from PIL import Image

    sprite = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
    sprite.paste((255, 255, 255, 255), (10, 5, 30, 15))
    assert wordmark_shadow(sprite, None, (100, 50), (300, 200)) is None
    assert wordmark_shadow(sprite, {"alpha": 0.0, "blur_px": 4}, (100, 50), (300, 200)) is None
    sh = np.asarray(wordmark_shadow(sprite, {"alpha": 0.6, "blur_px": 3, "offset_px": 4}, (100, 50), (300, 200)))
    assert sh.shape == (200, 300, 4) and not sh[..., :3].any()  # black only
    a = sh[..., 3].astype(int)
    assert a[50 + 10 + 4, 100 + 20] >= 0.5 * 255  # under the letters' centre, moved down by the offset
    assert a[50 + 10 + 4, 100 + 20] <= 0.6 * 255 + 1
    assert a[0:40].max() == 0 and a[:, :80].max() == 0  # soft, but local
    assert 0 < a[50 + 4 + 3, 100 + 20] < a[50 + 10 + 4, 100 + 20]  # the blurred edge fades
    design = tools.get("layout")["designs"]["brand_card"]
    wm = design["wordmark"]
    if (wm.get("shadow") or {}).get("alpha", 0) > 0:  # the configured design draws it in the top band only
        plain = dict(design, wordmark=dict(wm, shadow=None))
        lit = np.asarray(frame_overlay((1080, 1920), (240, 1440), design, BRAND, "Hexlon", 24)).astype(int)
        flat = np.asarray(frame_overlay((1080, 1920), (240, 1440), plain, BRAND, "Hexlon", 24)).astype(int)
        diff = np.abs(lit - flat).sum(axis=2) > 0
        rows = np.where(diff.any(axis=1))[0]
        assert rows.size and rows.min() > 24 and rows.max() < 240 and not diff[240:].any()


def test_wordmark_variation_sets_the_weight_axis():
    """The variable font's weight axis by name; a static font or an unknown axis is a settings error."""
    from PIL import ImageFont

    from app.p5_render.layout import varied
    from app.p5_render.style import font_path

    var = str(font_path("Cinzel[wght].ttf"))
    regular = ImageFont.truetype(var, 80).getlength("HEXLON")
    bold = varied(ImageFont.truetype(var, 80), {"Weight": 700}).getlength("HEXLON")
    assert bold > regular
    assert varied(ImageFont.truetype(var, 80), None).getlength("HEXLON") == regular
    with pytest.raises(ValueError):
        varied(ImageFont.truetype(var, 80), {"Width": 100})
    with pytest.raises(ValueError):
        varied(ImageFont.truetype(str(font_path("Montserrat-Black.ttf")), 80), {"Weight": 700})
