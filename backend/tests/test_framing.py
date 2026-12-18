"""Per-slot framing (design §18): visible content, mode choice, headline rule, pans, requested modes,
the resolver flag for uncounted tools and a real ffmpeg run of the tall / split / panned fill branches."""
from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

from app.core.rules import load_settings
from app.p5_render.edit_tools import SlotCtx, resolve_edit, uncounted
from app.p5_render.ffmpeg import Join, RenderJob, Segment, build_command
from app.p5_render.framing import (
    FULL,
    Cover,
    Placement,
    backdrop,
    choose,
    crop_x_expr,
    gamma_expr,
    on_overview,
    scan_path,
    track_path,
    visible,
)
from app.p5_render.reframe import Window

ROWS, COLS = 54, 96
CANVAS = (1080, 1920)
SRC = (3840, 2160)


def _cfg():
    e = load_settings("edit_tools")
    return e.get("framing"), load_settings("style").get("reframe")


def _blob(cx: float, cy: float, w: float, h: float, value: float = 1.0) -> np.ndarray:
    e = np.full((ROWS, COLS), 1e-4)
    r0, r1 = int((cy - h / 2) * ROWS), int((cy + h / 2) * ROWS)
    c0, c1 = int((cx - w / 2) * COLS), int((cx + w / 2) * COLS)
    e[max(0, r0):r1, max(0, c0):c1] += value
    return e / e.sum()


def _choose(e, **kw):
    fcfg, rcfg = _cfg()
    args = dict(prefer=["fill", "tall", "split", "stacked"], role="usage", clutter=False, static_share=0.0,
                length=2.0, anchor_x=0.5, direction=None)
    return choose(e, kw.pop("chunks", []), SRC, CANVAS, "9:16", fcfg, rcfg, **{**args, **kw})


def test_visible_drops_content_under_the_overlay_and_the_headline():
    e = _blob(0.5, 0.9, 0.2, 0.1)  # content at the bottom of the frame
    cv = Cover(1080, 1920, 0.8 * 1920)
    assert visible(e, FULL, 0, 1920, cv) < 0.05  # stretched to the full canvas it lands under the overlay
    assert visible(e, FULL, 0, 1000, cv) > 0.95  # a shorter picture keeps it above the line
    top = _blob(0.5, 0.2, 0.3, 0.1)
    assert visible(top, FULL, 0, 1920, Cover(1080, 1920, 1920, (0, 300, 1080, 500))) < 0.1


def test_compact_central_action_fills_the_canvas():
    p = _choose(_blob(0.5, 0.45, 0.2, 0.5))
    assert p.mode == "fill" and p.fg is None and p.visible >= 0.74
    assert set(p.candidates) >= {"fill", "tall", "split", "tall_tried"}


def test_content_near_the_bottom_gets_a_tall_foreground_above_the_overlay():
    e = _blob(0.5, 0.45, 0.3, 0.4) + 2 * _blob(0.5, 0.88, 0.35, 0.16)  # board, and a card hand at the bottom edge
    p = _choose(e)
    assert p.mode == "tall" and p.aspect == [2, 3]
    top, fh = p.fg
    assert fh == 1620 and top + fh <= 1920 and p.visible >= 0.8


def test_headline_over_dense_detail_moves_the_picture_into_a_band():
    e = _blob(0.5, 0.55, 0.3, 0.9)  # detail from top to bottom
    box = (140, 316, 940, 536)  # headline under the top safe edge
    p = _choose(e, text_box=box)
    assert p.mode in ("tall", "stacked")
    if p.mode == "tall":
        assert p.fg[0] >= box[3] or "headline covers" not in p.reason
        assert any("headline covers" in t for t in p.candidates["tall_tried"]) or p.fg[0] >= box[3]


def test_wide_static_ui_panel_scans_or_splits_but_gameplay_does_not_scan():
    panel = _blob(0.5, 0.45, 0.7, 0.6)
    ui = _choose(panel, static_share=0.9, length=3.0)
    assert ui.mode in ("tall", "split")
    if ui.mode == "tall":
        assert ui.pan_kind == "scan" and len(ui.pan) == 2
    game = _choose(panel, static_share=0.1, length=3.0)
    assert game.pan_kind != "scan"


def test_wide_ui_panel_is_shown_whole_instead_of_scanned():
    """§18.7: a static panel wider than the tall window takes split or stacked over a scan."""
    fcfg, _ = _cfg()
    panel = _blob(0.5, 0.45, 0.9, 0.5)
    stacked = Placement("stacked", Window(0.1, 0.0, 0.8, 1.0, 0.9), (490, 864), [5, 4], reason="plan layout")
    p = _choose(panel, static_share=0.9, length=3.0, stacked=stacked)
    assert p.mode in fcfg["wide_panel"]["prefer"] and p.pan_kind != "scan"
    assert p.reason.startswith("wide UI panel") and "wide_panel" in p.candidates
    assert p.visible >= fcfg["wide_panel"]["min_visible"]
    game = _choose(panel, static_share=0.1, length=3.0, stacked=stacked)  # moving gameplay: no scan, no rule
    assert "wide_panel" not in game.candidates
    slow = _choose(panel, static_share=0.55, length=3.0, stacked=stacked)  # UI-like, but not a still panel
    assert "wide_panel" not in slow.candidates


def test_backdrop_floor_lifts_a_dim_background_only():
    """§18.6: the shown background keeps ratio × the picture's luma, frame by frame."""
    fcfg, rcfg = _cfg()
    bf, q = fcfg["backdrop_floor"], rcfg["content_quantile"]
    e = _blob(0.5, 0.4, 0.4, 0.4)
    bg = Window(0.34, 0.0, 0.32, 1.0, 0.0)
    win = Window(0.25, 0.0, 0.5, 1.0, 0.0)
    flat = np.full((9, 16), 0.3)
    w, gs, info = backdrop([flat, flat], e, bg, win, (0, 1440), 1920, 1.0, bf, q)
    assert (w, gs, info["background"], info["lifted_share"]) == (bg, [1.0, 1.0], "full height", 0.0)  # lit
    dim = np.full((9, 16), 0.12)
    dim[:2, :] = 0.3  # dim everywhere, a little brighter only at the very top
    _, gs, info = backdrop([dim], e, bg, win, (0, 1440), 1920, 0.82, bf, q)
    assert 1.0 < gs[0] <= bf["gamma_max"]
    b0, t0 = info["background_luma"][0], info["target"][0]
    assert b0 ** (1 / gs[0]) == pytest.approx(t0, abs=0.01) or gs[0] == bf["gamma_max"]
    void = np.full((9, 16), 0.3)
    void[6:, :] = 0.0  # the board floats over a black void in the lower part of the frame
    w, _, info = backdrop([void], e, bg, win, (0, 1440), 1920, 0.82, bf, q)
    assert info["background"] == "content box" and w.h < 1.0 and w.y0 + w.h <= 1.0
    assert info["background_luma"][0] > info["background_luma_full"][0] + bf["zoom_min_gain"]
    lit_top = np.full((9, 16), 0.3)
    lit_top[7:, :] = 0.04  # stacked: a lit band above the picture, a black one below
    _, gs, info = backdrop([lit_top], e, bg, win, (490, 994), 1920, 0.82, bf, q)
    assert info["background_luma_full"][0] < 0.05 and (gs[0] > 1.0 or info["background"] == "content box")
    # a dark moment at the start of the slot (in-shot transition): only those frames are lifted
    later = np.full((9, 16), 0.3)
    _, gs, info = backdrop([dim, dim, later, later], e, bg, win, (0, 1440), 1920, 0.82, bf, q)
    assert gs[0] > 1.0 and gs[-1] == 1.0 and info["lifted_share"] == 0.5
    assert backdrop([dim], e, bg, win, (0, 1920), 1920, 0.82, bf, q) == (bg, [1.0], {})  # no background shown


def test_gamma_expression_holds_ramps_and_collapses():
    assert gamma_expr([(0.1, 1.0), (0.35, 1.0), (0.6, 1.0)]) == 1.0
    ex = gamma_expr([(0.1, 1.8), (0.35, 1.8), (0.6, 1.0), (0.85, 1.0), (1.1, 1.0)])
    assert ex.startswith("if(lt(t,0.100),1.800,") and "(-0.800)*(t-0.350)/0.250" in ex and ex.endswith(",1.000))))")


def test_requested_mode_is_applied_only_within_bounds():
    e = _blob(0.5, 0.45, 0.3, 0.4) + 2 * _blob(0.5, 0.88, 0.35, 0.16)
    ok = _choose(e, forced="tall")
    assert ok.mode == "tall" and ok.reason.startswith("requested")
    wide = _blob(0.5, 0.5, 0.95, 0.6)  # a full crop would cut most of a wide panel
    p = _choose(wide, forced="fill")
    assert p.mode != "fill" and "forced_dropped" in p.candidates


def test_track_and_scan_paths_respect_speed_and_hold():
    fcfg, rcfg = _cfg()
    chunks = [_blob(x, 0.5, 0.15, 0.4) for x in (0.3, 0.4, 0.5, 0.6)]
    base = Window(0.3, 0.0, 0.316, 1.0, 0.0)
    path = track_path(chunks, base, 0.316, 0.5, fcfg["pan"], {**rcfg, "max_pan_from_anchor": 0.5}, 2.0)
    assert len(path) == 4 and path[-1][1] > path[0][1]
    assert path[-1][1] - path[0][1] <= fcfg["pan"]["max_speed"] * 2.0 + 1e-9
    assert track_path(chunks[:1], base, 0.316, 0.5, fcfg["pan"], rcfg, 2.0) == []
    sc = scan_path(_blob(0.5, 0.5, 0.8, 0.5), Window(0.3, 0, 0.375, 1, 0), fcfg["pan"], 0.04, 3.0, None)
    assert sc[0][0] == fcfg["pan"]["scan_hold_share"] and sc[1][1] > sc[0][1]
    assert scan_path(_blob(0.5, 0.5, 0.8, 0.5), Window(0.3, 0, 0.375, 1, 0), fcfg["pan"], 0.04, 1.0, None) == []
    left = scan_path(_blob(0.5, 0.5, 0.8, 0.5), Window(0.3, 0, 0.375, 1, 0), fcfg["pan"], 0.04, 3.0, "left")
    assert left[0][1] > left[1][1]


def test_crop_x_expression_holds_and_eases():
    expr = crop_x_expr([(0.12, 0.2), (0.88, 0.3)], 3840, 1440, 0.1, 2.0)
    assert expr.startswith("if(lt(t,0.340),768.0") and "pow(" in expr and expr.endswith(",1152.0))")
    assert crop_x_expr([], 3840, 1440, 0.0, 2.0) is None


def test_framing_tool_is_not_counted_in_the_slot_limit():
    cfg = load_settings("edit_tools")
    assert {"headline", "framing"} <= uncounted(cfg.get("tools"))
    slots = [SlotCtx(1, "hook", False, "after_hook"), SlotCtx(2, "closing", False, None)]
    dec = {"slots": {"1": {"treatments": [{"tool": "punch_in"}, {"tool": "impact"},
                                          {"tool": "framing", "params": {"mode": "fill"}},
                                          {"tool": "headline", "params": {"style": "bold_outline"}}]}}}
    ep = resolve_edit(slots, "conversion", dec, cfg=cfg)
    assert [t.tool for t in ep.slots[0]] == ["punch_in", "framing", "headline"]  # one accent on the open (§19)
    assert any(d["tool"] == "impact" and d["reason"].startswith("accent budget") for d in ep.dropped)
    assert cfg.get("profiles")["punchy"]["framing"][0] == "fill" and "framing" not in cfg.get("profiles")["classic"]


def test_placement_trace_is_serialisable():
    p = Placement("tall", Window(0.2, 0, 0.375, 1, 0.9), (36, 1620), [2, 3], [(0.12, 0.2), (0.88, 0.3)], "scan",
                  None, 0.9, "x")
    d = p.as_dict()
    assert d["foreground_px"] == [36, 1620] and d["pan"] == [[0.12, 0.2], [0.88, 0.3]]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_tall_split_and_panned_fill_run_in_ffmpeg(tmp_path):
    src = tmp_path / "g.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=15:d=3", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=3", "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-c:a",
                    "aac", "-y", str(src)], check=True)
    cfg = {k: v["value"] for k, v in load_settings("render").items.items()}
    cfg["output"] = {**cfg["output"], "width": 180, "height": 320, "fps": 15}
    cfg["loudness"] = {**cfg["loudness"], "mode": "single_pass"}
    base = dict(src=src, v_in=0.0, v_len=1.0, a_in=0.0, a_len=1.0, length=1.0, has_audio=True)
    tall = Segment(**base, crop=(100, 0, 120, 180), bg_crop=(110, 0, 100, 180), fg=(10, 270),
                   bg_gamma="if(lt(t,0.100),1.600,if(lt(t,0.600),1.600+(-0.600)*(t-0.100)/0.500,1.000))",
                   crop_x=crop_x_expr([(0.1, 0.2), (0.9, 0.5)], 320, 120, 0.0, 1.0))
    split = Segment(**base, crop=(90, 20, 140, 140), overview_h=100, divider_px=2, divider_color="0xFFD23F")
    fill = Segment(**base, crop=(0, 0, 100, 180), crop_x=crop_x_expr([(0.2, 0.1), (0.8, 0.6)], 320, 100, 0.0, 1.0))
    job = RenderJob(segments=[tall, split, fill], out=tmp_path / "o.mp4", workdir=tmp_path, cfg=cfg,
                    joins=[Join("cut", 0.0, 0.06), Join("cut", 0.0, 0.06)], layout="full_bleed", band_scrim=0.4)
    cmd = build_command(job)
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "vstack=inputs=2" in fc and "overlay=0:10" in fc and "crop=120:180:'if(lt(t" in fc
    assert "drawbox=x=0:y=0:w=iw:h=10:color=black@0.4" in fc and ",eq=gamma='if(lt(t,0.100),1.600" in fc
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-1500:]
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                            "-select_streams", "v", str(job.out)], capture_output=True, text=True)
    assert probe.stdout.strip() == "180,320"


def test_measure_keeps_a_coarse_luma_map():
    from app.p5_render.measure import LUMA_GRID, SegmentStats, analyse
    frames = np.zeros((4, 90, 160, 3), np.uint8)
    frames[:, :45] = 200  # bright upper half, black lower half
    st = analyse(frames, 4.0, load_settings("style").get("measure"))
    lm = st.luma_map()
    assert lm.shape == LUMA_GRID and lm[0].mean() > 0.7 and lm[-1].mean() < 0.01
    old = SegmentStats(4.0, [0.2], 0.2, 0.1, 0.0, 0.0, 0.0, [[1.0]])  # cached before the field existed
    assert old.luma_map().shape == LUMA_GRID and float(old.luma_map().max()) == 0.2


def test_split_needs_a_real_close_up():
    """§18.8: a full-height detail strip repeats the overview, so split is not taken, unless
    the headline lies on the overview or the shot is a still panel (the close-up magnifies text)."""
    fcfg, _ = _cfg()
    scene = _blob(0.5, 0.5, 0.9, 0.8)
    wide = _choose(scene, static_share=0.55, length=3.0)
    assert wide.mode != "split" and "repeat the overview" in wide.candidates["split_why"]
    titled = _choose(scene, static_share=0.55, length=3.0, text_box=(217, 316, 863, 687))
    assert "repeat the overview" not in titled.candidates["split_why"]
    panel = _choose(scene, static_share=0.9, length=3.0)
    assert "repeat the overview" not in panel.candidates["split_why"]
    slow = _choose(scene, static_share=0.6, length=3.0)  # a slow landscape is not a panel
    assert "repeat the overview" in slow.candidates["split_why"]
    small = _choose(_blob(0.6, 0.4, 0.12, 0.2), static_share=0.55, length=3.0)  # one compact UI element
    assert "repeat the overview" not in small.candidates["split_why"]
    if small.mode == "split":
        assert small.window.w * small.window.h <= fcfg["split_max_detail_area"]
    assert on_overview((0, 316, 100, 687), 608) == pytest.approx((608 - 316) / (687 - 316))
    assert on_overview(None, 608) == 0.0 and on_overview((0, 700, 10, 800), 608) == 0.0
