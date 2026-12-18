"""Render aesthetics: style resolution, content-aware framing, colour matching, cut/transition timeline,
text layers and the FFmpeg graph (pure units)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from app.core.rules import load_settings
from app.p5_render import grade, reframe, timeline
from app.p5_render.anim import SeqLayer
from app.p5_render.ffmpeg import EndCard, Join, RenderJob, Segment, build_command
from app.p5_render.measure import analyse, dark_lead
from app.p5_render.style import deep_merge, resolve


def rcfg() -> dict:
    return load_settings("style").get("reframe")


# --------------------------------------------------------------------------- style
def test_style_resolution_order_and_trace():
    s = resolve("conversion", "instagram_reels", "gameplay", "9:16")
    assert s.preset == "clean_bold"
    assert s.end["sec"] == 1.8 and s.end["cta_style"] == "button" and s.end["variant"] == "reward_card"  # PQ-10
    assert s.text["name"] == "clean_box"
    assert s.safe == {"top": 0.14, "bottom": 0.35, "side": 0.08}
    assert any("conversion" in t for t in s.trace)
    s2 = resolve("sharing", "reddit", None, "4:5")
    # every goal ends on the filled button
    assert s2.end["sec"] == 1.6 and s2.end["cta_style"] == "button" and s2.end["components"]["brand_line"] is False
    assert s2.text["name"] == "white_pills" and s2.end["variant"] == "reward_card"
    assert s2.safe["top"] == 0.05


def test_brand_kit_wins_over_rules():
    kit = {"style_preset": "gameplay_punchy", "primary_color": "#9E1B32", "end_card": False}
    s = resolve("conversion", "instagram_reels", None, "9:16", kit)
    assert s.preset == "gameplay_punchy"
    assert s.text["font"] == "Anton-Regular.ttf" and s.text["case"] == "upper"
    assert s.end["sec"] == 1.8  # preset did not drop the goal rule values it does not set
    assert s.end["enabled"] is False
    assert s.brand["primary_color"] == "#9E1B32" and s.brand["on_primary_color"] == "#141414"


def test_deep_merge_keeps_unset_keys():
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}


def test_fonts_are_shipped_with_licences():
    from app.p5_render.style import font_path

    styles = load_settings("text_styles").get("styles").values()
    ccfg = load_settings("end_cards").get("components")
    fonts = {st.get("font") for st in styles}
    fonts |= {c["font"] for c in ccfg.values() if isinstance(c, dict) and "font" in c}
    for f in fonts - {None}:
        assert font_path(f).is_file(), f
    d = font_path("x").parent
    readme = (d / "README.md").read_text(encoding="utf-8")
    for lic in ("OFL-Montserrat.txt", "OFL-Anton.txt", "OFL-BebasNeue.txt", "OFL-Poppins.txt", "OFL-ArchivoBlack.txt",
                "OFL-Bangers.txt", "LICENSE-PermanentMarker.txt"):
        assert (d / lic).is_file() and lic in readme


# --------------------------------------------------------------------------- framing
def _blob(x0: float, x1: float, y0: float = 0.2, y1: float = 0.8) -> np.ndarray:
    e = np.zeros((54, 96))
    e[int(y0 * 54):int(y1 * 54), int(x0 * 96):int(x1 * 96)] = 1.0
    return e / e.sum()


def test_centre_content_keeps_full_bleed_wide_ui_stacks():
    c = rcfg()
    narrow = reframe.full_bleed_retained(_blob(0.36, 0.64), (1080, 1920), (3840, 2160), 0.5, c)
    wide = reframe.full_bleed_retained(_blob(0.18, 0.82), (1080, 1920), (3840, 2160), 0.5, c)
    assert narrow > 0.95 and wide < c["crop_min_retained"]
    assert reframe.plan_layout([narrow, narrow], "9:16", c) == "full_bleed"
    assert reframe.plan_layout([narrow, wide], "9:16", c) == "stacked"
    # a landscape canvas has a pillar template; a 16:9 game frame keeps all of its content there
    full = reframe.full_bleed_retained(_blob(0.18, 0.82), (1920, 1080), (3840, 2160), 0.5, c)
    assert full > c["crop_min_retained"] and reframe.plan_layout([full], "16:9", c, [0.5]) == "full_bleed"
    assert reframe.plan_layout([wide], "16:9", c) == "pillar"


def test_stacked_foreground_widens_until_ui_fits():
    c = rcfg()
    assert reframe.choose_fg_aspect([_blob(0.3, 0.7)], [(3840, 2160)], [0.5], "9:16", c) == [1, 1]
    assert reframe.choose_fg_aspect([_blob(0.1, 0.9)], [(3840, 2160)], [0.5], "9:16", c) != [1, 1]


def test_window_holds_content_and_respects_zoom_limit():
    c = rcfg()
    w = reframe.window_for(_blob(0.18, 0.82), "stacked", (1080, 1920), (3840, 2160), 0.5, "9:16", c, [4, 3])
    assert w.x0 <= 0.18 + 1e-9 and w.x0 + w.w >= 0.82 - 1e-9
    small = reframe.window_for(_blob(0.45, 0.55, 0.45, 0.55), "full_bleed", (1080, 1920), (3840, 2160), 0.5,
                               "9:16", c)
    assert small.h >= c["min_window_share"] - 1e-9  # no deeper zoom than the source resolution allows
    x, y, ww, hh = small.pixels(3840, 2160)
    assert ww % 2 == 0 and hh % 2 == 0 and x + ww <= 3840 and y + hh <= 2160


def test_landscape_canvas_keeps_the_whole_landscape_frame():
    w = reframe.window_for(_blob(0.4, 0.6, 0.4, 0.6), "full_bleed", (1920, 1080), (3840, 2160), 0.5, "16:9", rcfg())
    assert w.zoom == 1.0 and w.x0 == 0 and w.y0 == 0  # the game HUD at the frame edges stays in the picture


def test_centre_prior_damps_corner_hud():
    e = _blob(0.4, 0.6)
    e[48:54, 0:6] = e.max() * 6  # bright HUD badge in the bottom-left corner
    e = e / e.sum()
    w = reframe.window_for(e, "full_bleed", (1080, 1920), (3840, 2160), 0.5, "9:16", rcfg())
    assert abs((w.x0 + w.w / 2) - 0.5) < 0.12


# --------------------------------------------------------------------------- colour
def test_gamma_moves_dark_shots_toward_the_plan_target():
    cfg = load_settings("style").get("presets")["clean_bold"]["color"]
    gs = grade.grades([0.16, 0.45, 0.30], [0.40, 0.40, 0.50], cfg)
    assert gs[0]["gamma"] > 1.0 > gs[1]["gamma"]
    t = gs[0]["target_luma"]
    assert cfg["target_luma_min"] <= t <= cfg["target_luma_max"]
    # golden: m = 0.16, T = 0.30, strength 0.75 → goal 0.265, g = ln 0.16 / ln 0.265
    assert gs[0]["gamma"] == round(min(math.log(0.16) / math.log(0.16 + 0.75 * (t - 0.16)), cfg["gamma_max"]), 3)
    assert all(cfg["gamma_min"] <= g["gamma"] <= cfg["gamma_max"] for g in gs)


def test_dark_lead_is_measured_and_capped():
    cfg = load_settings("style").get("measure")
    assert dark_lead([0.0, 0.02, 0.3, 0.32, 0.31], 4, cfg) == 0.5
    assert dark_lead([0.3, 0.3, 0.3], 4, cfg) == 0.0
    assert dark_lead([0.01, 0.01], 4, cfg) == 0.0  # a dark shot is not a lead-in


def test_analyse_motion_and_energy():
    cfg = load_settings("style").get("measure")
    f = np.zeros((4, 270, 480, 3), np.uint8)
    f[:, 100:170, 200:280] = (200, 60, 60)  # static saturated block
    st = analyse(f, 4.0, cfg)
    assert st.motion == 0.0 and abs(st.energy_map().sum() - 1) < 1e-4
    bx0, bx1, _, _ = reframe.content_box(st.energy_map(), 0.04)
    assert 0.35 < bx0 < 0.45 and 0.55 < bx1 < 0.65


# --------------------------------------------------------------------------- cuts and transitions
TCFG = {"same_scene": "cut", "scene_change": "dissolve", "scene_change_sec": 0.2, "after_hook": "cut",
        "scene_luma_jump": 0.12, "audio_xfade_sec": 0.06, "j_cut_sec": 0.1}


def _same(a, b):
    return a == b


def test_boundary_kinds():
    meta = [{"role": "hook", "setting": "a", "luma": 0.2}, {"role": "feature", "setting": "b", "luma": 0.2},
            {"role": "usage", "setting": "b", "luma": 0.5}, {"role": "climax", "setting": "b", "luma": 0.52}]
    kinds = [k for k, _ in timeline.boundary_kinds(meta, TCFG, _same)]
    assert kinds == ["cut", "dissolve", "cut"]  # after hook · luma jump 0.3 · same scene


def test_handles_keep_total_and_fall_back_to_cut():
    segs = [timeline.SegTime(1.0, 3.0, 0.0, 5.0, 10.0), timeline.SegTime(2.0, 4.0, 2.0, 4.0, 10.0),
            timeline.SegTime(0.0, 2.0, 0.0, 2.0, 2.0)]
    b = timeline.plan_handles(segs, [("dissolve", "x"), ("dissolve", "y")], TCFG)
    # boundary 1: no handle before the second clip's start → the whole 0.2 s comes from the outgoing clip
    assert b[0].kind == "dissolve" and segs[0].post == 0.2 and segs[1].pre == 0.0
    # boundary 2: the last clip has no room on either side → cut; audio crossfade shortened to fit the media
    assert b[1].kind == "cut" and b[1].d == 0.0
    total_out = sum(s.length for s in segs)
    video = sum(s.v_len for s in segs) - sum(x.d for x in b)
    assert abs(video - total_out) < 1e-6
    audio = sum(s.a_len for s in segs) - sum(x.audio_d for x in b)
    assert abs(audio - total_out) < 1e-6


def test_dark_lead_shift_stays_inside_the_clip():
    s = timeline.SegTime(1.0, 3.0, 1.0, 3.3, 10.0)
    assert timeline.shift_dark_lead(s, 0.5) == 0.3 and s.in_point == 1.3 and s.out_point == 3.3


# --------------------------------------------------------------------------- text layers
def test_headline_inside_safe_zone_and_band(tmp_path):
    from app.p5_render.textstyle import text_layer

    st = resolve("conversion", "instagram_reels", None, "9:16")
    seq, info = text_layer("Unlock farms, mines and towers", st.text, st.brand, (1080, 1920), st.safe, (269, 490),
                           False, "Hexlon", 1.0, 3.0, False, 30, tmp_path, "t")
    x0, y0, x1, y1 = info["block"]
    assert y0 >= 0.14 * 1920 - 1 and y1 <= 490 and x0 >= 0.08 * 1080 - 1 and x1 <= 1080 * 0.92 + 1
    assert seq.frames == 60 and seq.start == 1.0 and abs(seq.end - 3.0) < 1e-6
    lines = seq.list_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "ffconcat version 1.0" and lines[-1] == lines[-3]  # last image repeated for its duration


# --------------------------------------------------------------------------- ffmpeg graph
def _job(tmp_path: Path, layout: str = "stacked") -> RenderJob:
    cfg = {k: v["value"] for k, v in load_settings("render").items.items()}
    seg = Segment(src=Path("a.mp4"), v_in=1.0, v_len=2.1, a_in=0.97, a_len=2.13, length=2.0, has_audio=True,
                  crop=(0, 0, 2700, 2160), bg_crop=(1312, 0, 1216, 2160), push_in=0.05)
    seg2 = Segment(src=Path("b.mp4"), v_in=0.9, v_len=2.1, a_in=0.8, a_len=2.2, length=2.0, has_audio=False,
                   crop=(0, 0, 2700, 2160), bg_crop=(1312, 0, 1216, 2160))
    seg3 = Segment(src=Path("c.mp4"), v_in=0.0, v_len=2.0, a_in=0.0, a_len=2.0, length=2.0, has_audio=True,
                   crop=(0, 0, 2700, 2160), bg_crop=(1312, 0, 1216, 2160))
    return RenderJob(segments=[seg, seg2, seg3], out=tmp_path / "o.mp4", workdir=tmp_path, cfg=cfg,
                     joins=[Join("dissolve", 0.2, 0.2), Join("cut", 0.0, 0.06)], layout=layout, fg=(490, 864),
                     texts=[SeqLayer(tmp_path / "t.ffconcat", 40, 300, 1000, 200, 0.0, 1.9, 4, 57)],
                     end_card=EndCard(4.5, 1.5, SeqLayer(tmp_path / "e.ffconcat", 90, 400, 900, 800, 4.5, 6.0, 9, 45),
                                      mode="blur", blur_sigma=50, darken=0.6, fade_sec=0.3,
                                      bg_png=tmp_path / "bg.png"))


def test_command_graph_has_transitions_crossfades_and_layers(tmp_path):
    cmd = build_command(_job(tmp_path))
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "xfade=transition=fade:duration=0.200:offset=1.900" in fc  # offset = first length (2.1) − d
    assert fc.count("acrossfade") == 2 and "concat=n=2:v=1:a=0" in fc
    assert "gblur" in fc and "overlay=0:490" in fc and "eval=frame" in fc  # stacked + push-in
    assert "setpts=PTS+4.500/TB" in fc and "setpts=PTS-STARTPTS+4.500/TB" in fc  # end card at 4.5 s
    assert "overlay=x=90:y=400" in fc and "overlay=x=40:y=300" in fc  # sequences placed at their crop boxes
    assert cmd[cmd.index("-t", len(cmd) - 12) + 1] == "6.000"
    assert cmd.count("-loop") == 1 and cmd.count("concat") >= 2  # background still + two ffconcat inputs


def test_end_card_freeze_and_keep_modes(tmp_path):
    job = _job(tmp_path)
    job.end_card.mode, job.end_card.bg_png = "freeze", None
    fc = build_command(job)[build_command(job).index("-filter_complex") + 1]
    assert "tpad=stop_mode=clone:stop_duration=1.500" in fc and "trim=start=4.500:duration=" in fc
    job.end_card.mode = "keep"
    fc = build_command(job)[build_command(job).index("-filter_complex") + 1]
    assert "split=2[em][ee]" not in fc and "[ecp]" in fc


def test_full_bleed_has_no_background(tmp_path):
    job = _job(tmp_path, "full_bleed")
    job.end_card, job.texts = None, []
    fc = build_command(job)[build_command(job).index("-filter_complex") + 1]
    assert "split=2[s0a]" not in fc and "scale=1080:1920:flags=lanczos" in fc


@pytest.mark.parametrize("ar", ["9:16", "4:5", "16:9"])
def test_safe_zones_exist_for_every_channel_and_format(ar):
    zones = load_settings("style").get("safe_zones")
    for ch in load_settings("templates").get("channels"):
        z = zones[ch][ar]
        assert 0 <= z["top"] < 0.5 and 0 <= z["bottom"] < 0.5 and 0 <= z["side"] < 0.2


# --------------------------------------------------------------------------- hooks for planning and audio
def test_dark_share_and_static_share():
    cfg = load_settings("style").get("measure")
    f = np.full((8, 270, 480, 3), 120, np.uint8)
    f[4] = 0  # one black frame mid-window (in-source screen transition)
    f[6, 100:170, 200:280] = 255  # a short animation in an otherwise static menu
    st = analyse(f, 4.0, cfg)
    assert st.dark_lead_sec == 0.0 and abs(st.dark_share - 1 / 8) < 1e-9
    s = st.summary(static_max=0.45)
    assert s["dark_share"] == 0.125 and 0 < s["static_share"] < 1
    assert "static_share" not in st.summary()


def test_duck_expr_replaces_static_duck(tmp_path):
    job = _job(tmp_path)
    job.extra_audio = [(tmp_path / "v.wav", 0.0, 4.0, -3.0)]
    job.duck_db = -12.0
    fc = build_command(job)[build_command(job).index("-filter_complex") + 1]
    assert "[ac]volume=-12.0dB[ad]" in fc
    job.duck_expr = "if(between(t,1,2),0.3,1)"
    fc = build_command(job)[build_command(job).index("-filter_complex") + 1]
    assert "[ac]volume='if(between(t,1,2),0.3,1)':eval=frame[ad]" in fc and "volume=-12.0dB" not in fc


def test_edit_events_for_sfx():
    from types import SimpleNamespace as NS

    from app.p5_render.effects import Hit
    from app.p5_render.service import edit_events

    ep = NS(boundaries=[NS(tool="whip"), None])
    info = [{"out_end": 2.0}, {"out_end": 4.0}, {"out_end": 6.0}]
    bounds = [NS(kind="cut"), NS(kind="dissolve")]
    outs = [NS(hits=[Hit(0.4, 0.5, 0.3, 0.2)], flashes=[]), NS(hits=[], flashes=[(3.1, -1, 0)]),
            NS(hits=[Hit(5.5, 0.5, 0.3, 0.2)], flashes=[])]
    ev = edit_events(ep, info, bounds, outs, until=5.0)
    assert ev == [{"t": 0.4, "kind": "impact"}, {"t": 2.0, "kind": "whip"}, {"t": 3.1, "kind": "freeze"},
                  {"t": 4.0, "kind": "dissolve"}]
