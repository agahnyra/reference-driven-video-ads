"""Video QA gate (PQ-1…PQ-14): pure measurement helpers and check functions on synthetic inputs."""
from __future__ import annotations

import copy
import shutil
import subprocess

import numpy as np
import pytest

from app.core.rules import load_settings
from app.p5_render import qa

FPS = 30.0
QA = load_settings("qa")


def slot(k: int, t0: float, t1: float, *, role: str = "feature", clip: int = 100, text: str | None = "Headline",
         layer: tuple[float, float] | None = None, block: list[int] | None = None, opaque: dict | None = None,
         closeup: dict | None = None, luma: float = 0.25) -> dict:
    s = {"sequence": k + 1, "role": role, "clip_id": clip + k, "output_in": t0, "output_out": t1,
         "on_screen_text": text,
         "render": {"measure": {"luma_med": luma}, "framing": {"mode": "tall", "foreground_px": [240, 1440]}}}
    if text:
        lw = layer or (t0, t1)
        tl = {"layer": {"start": lw[0], "end": lw[1], "box": [0, 240, 1080, 651]},
              "block": block or [200, 320, 880, 540], "font_px": 90,
              "size": {"style_px": 90, "floor_met": True, "where": "over the picture"}, "hold": None}
        if opaque is not None:
            tl["opaque"] = opaque
        s["render"]["text_layer"] = tl
    if closeup is not None:
        s["render"]["closeup"] = closeup
    return s


def report(slots: list[dict], *, end_card: float | None = 9.0, duration: float = 10.0, with_build: bool = True,
           profile: str = "punchy", beats: dict | None = None, emphasis: dict | None = None,
           layout: dict | None = None, audio: dict | None = None) -> dict:
    edit: dict = {"profile": profile, "beats": beats if beats is not None else {"source": "x", "count": 0}}
    if emphasis is not None:
        edit["emphasis"] = emphasis
    rep = {"plan_id": 1, "slots": slots, "settings_versions": {"text_styles": "1.7"},
           "output": {"width": 1080, "height": 1920, "duration_sec": duration, "frame_rate": FPS},
           "editing": {"edit": edit, "layout": "stacked",
                       "end_card": {"start": end_card, "sec": duration - end_card, "copy": {"cta": "Play it on Steam"}}
                       if end_card is not None else None},
           "audio": audio}
    if layout is not None:
        rep["editing"]["frame_layout"] = layout
    if with_build:
        rep["build"] = {"code_fingerprint": "abc", "settings_fingerprint": "s1"}
    return rep


def three_slots(**kw) -> list[dict]:
    return [slot(0, 0.0, 3.0, role="hook", **kw), slot(1, 3.0, 6.0, text=None),
            slot(2, 6.0, 9.0, role="climax", text="Payoff", layer=(6.6, 8.4))]


# ------------------------------------------------------------------ result helpers
def test_combine_semantics():
    t, f = qa.ok(True), qa.ok(False)
    assert qa.combine({"a": t, "b": qa.na("n/a")})["pass"] is True
    assert qa.combine({"a": t, "b": f})["pass"] is False
    assert qa.combine({"a": t, "b": f})["failed_parts"] == ["b"]
    assert qa.combine({"a": t, "b": qa.missing("x")})["pass"] is None
    assert qa.combine({"a": f, "b": qa.missing("x")})["pass"] is False
    res = qa.combine({"a": qa.na("nothing")})
    assert res["pass"] is None and "nothing" in res["why"]
    assert qa.MISSING in qa.missing("x")["why"]
    assert [qa.verdict(x) for x in (t, f, qa.na("y"))] == ["PASS", "FAIL", "N/A"]


def test_aspect_label():
    assert qa.aspect_label(1080, 1920) == "9:16"
    assert qa.aspect_label(1080, 1350) == "4:5"
    assert qa.aspect_label(1920, 1080) == "16:9"


# ------------------------------------------------------------------ pixel measures
def test_frame_diffs_and_still_runs():
    frames = np.zeros((11, 4, 4))
    frames[6:] = 10.0  # one jump between frame 5 and 6
    d = qa.frame_diffs(frames)
    assert d.shape == (10,) and d[5] == 10.0 and d.sum() == 10.0
    assert qa.frame_diffs(frames[:1]).size == 0
    runs = qa.still_runs(d, 10.0, 0.6)
    assert runs == [[0.0, 0.5], [0.6, 1.0]]
    assert qa.still_runs(d, 10.0, 0.6, 0.0, 0.3) == [[0.0, 0.2]]  # frames before 0.3 s


def test_steps_in_window_is_inclusive_of_both_frames():
    assert qa.steps_in(10, 10.0, 0.0, 0.5) == [0, 1, 2, 3, 4]
    assert qa.steps_in(10, 10.0, 0.2, 0.4) == [2, 3]
    assert qa.steps_in(150, 10.0, 12.0, 13.4, end_exclusive=True)[-1] == 132  # frame 134 (13.4 s) is the end card
    assert qa.steps_in(150, 10.0, 12.0, 13.45, end_exclusive=True)[-1] == 133


def test_motion_peak_and_still_tail():
    d = np.array([1.0, 5.0, 2.0, 0.1, 0.1, 0.1])
    assert qa.motion_peak(d, 10.0, 0.0, 0.6) == (0.2, 5.0)
    assert qa.motion_peak(d, 10.0, 0.3, 0.6) == (0.4, 0.1)
    assert qa.motion_peak(d, 10.0, 0.55, 0.6) is None
    assert qa.still_tail(d, 10.0, 0.0, 0.7, 0.6) == 0.3
    assert qa.still_tail(d, 10.0, 0.0, 0.3, 0.6) == 0.0


def test_luma_edge_and_laplacian():
    flat = np.full((20, 20, 3), 128, np.uint8)
    checker = (np.indices((20, 20)).sum(axis=0) % 2 * 255).astype(np.float64)
    assert qa.mean_luma(flat) == pytest.approx(128 / 255, abs=1e-6)
    assert qa.edge_energy(qa.gray(flat)) == 0.0
    assert qa.edge_energy(checker) > 300
    assert qa.laplacian_var(qa.gray(flat)) == 0.0
    assert qa.laplacian_var(checker) > 1e5
    assert qa.laplacian_var(np.zeros((2, 2))) == 0.0


def test_contrast_and_luminance():
    assert qa.rel_lum((255, 255, 255)) == pytest.approx(1.0)
    assert qa.rel_lum((0, 0, 0)) == 0.0
    assert qa.contrast_ratio(1.0, 0.0) == pytest.approx(21.0)
    region = np.zeros((4, 4, 3), np.uint8)
    region[0, 0] = 255  # one bright background pixel
    mask = np.zeros((4, 4), bool)
    mask[0, 0] = True  # ... hidden under the glyphs
    assert qa.block_contrast(region, mask, [(255, 255, 255, 255)], 100) == pytest.approx(21.0)
    assert qa.block_contrast(region, np.ones((4, 4), bool), [(255, 255, 255, 255)], 100) is None


def test_band_edge_steps_designed_vs_letterbox():
    pic = np.full((100, 10, 3), 90, np.uint8)
    letterbox = qa.band_edge_steps(pic, 20, 60, 8)  # the band continues the picture's colour
    assert letterbox == {"top": 0.0, "bottom": 0.0}
    designed = pic.copy()
    designed[:20] = (232, 179, 58)  # brand tone band
    designed[80:] = (21, 23, 28)
    steps = qa.band_edge_steps(designed, 20, 60, 8)
    assert steps["top"] > 100 and steps["bottom"] > 100
    assert qa.band_edge_steps(pic, 0, 100, 8) == {}  # picture fills the canvas: no band


def test_footage_rows_skip_text_and_bar():
    rows = qa.footage_rows((240, 1440), [0, 240, 1080, 651], 1920, 192, skip=3)
    assert rows[0] == 66 and rows[-1] == 167  # picture 24..168, text 24..66 removed
    assert list(qa.footage_rows(None, None, 1920, 192, skip=3)) == list(range(3, 192))


def test_rows_without_and_union():
    assert list(qa.rows_without(0, 10, [(2, 4), (8, 20)])) == [0, 1, 4, 5, 6, 7]
    assert qa.interval_union([(0, 2), (1, 3), (5, 6)], 0, 10) == 4
    assert qa.interval_union([(0, 2), (8, 12)], 0, 9) == 3


def test_bar_fill_edge():
    row = np.zeros((10, 3))
    row[:4] = (232, 179, 58)
    assert qa.bar_fill_edge(row, (232, 179, 58), 60) == 4
    assert qa.bar_fill_edge(np.tile([232, 179, 58], (10, 1)), (232, 179, 58), 60) == 10
    assert qa.bar_fill_edge(np.zeros((10, 3)), (232, 179, 58), 60) == 0


# ------------------------------------------------------------------ ffmpeg output parsers
def test_parse_ebur128():
    err = ("[Parsed_ebur128_0] t: 1 M: -20 S: -20 I: -30.0 LUFS\n"
           "[Parsed_ebur128_0] Summary:\n\n  Integrated loudness:\n    I:         -13.9 LUFS\n"
           "    Threshold: -24.0 LUFS\n\n  True peak:\n    Peak:       -2.4 dBFS\n")
    assert qa.parse_ebur128(err) == (-13.9, -2.4)
    assert qa.parse_ebur128("no summary") == (None, None)


def test_first_sound_sec():
    assert qa.first_sound_sec("silence_start: 0\n silence_end: 0.42 | silence_duration: 0.42", 3.0) == 0.42
    assert qa.first_sound_sec("silence_start: 1.2\n silence_end: 1.5", 3.0) == 0.0
    assert qa.first_sound_sec("", 3.0) == 0.0
    assert qa.first_sound_sec("silence_start: -0.001", 3.0) == 3.0  # silent for the whole probe


def test_text_helpers():
    assert qa.normalise_text("Play it on STEAM!") == "play it on steam"
    assert qa.flatten_text({"lines": ["Ready?", {"text": "Play it on Steam."}]}) == "Ready? Play it on Steam."
    assert qa.flatten_text(None) == ""


# ------------------------------------------------------------------ report accessors
def test_picture_rect_and_layout_block():
    rep = report(three_slots())
    assert qa.layout_block(rep) is None  # older report: only the plan layout string
    assert qa.picture_rect(rep) == (240, 1440)
    rep["editing"]["frame_layout"] = {"design": "brand_bands", "picture_px": [300, 1200]}
    assert qa.picture_rect(rep) == (300, 1200)
    rep2 = report(three_slots())
    rep2["slots"][1]["render"]["framing"]["foreground_px"] = [0, 1920]
    assert qa.picture_rect(rep2) is None
    assert qa.content_end(rep) == 9.0
    assert qa.content_end(report(three_slots(), end_card=None)) == 10.0
    assert qa.cta_text(rep) == "Play it on Steam"


# ------------------------------------------------------------------ render output checks
def test_check_bar():
    cfg = QA.get("bar")
    ts = [0.25, 0.75, 1.25]
    good = [int(1080 * t / 9.0) for t in ts]
    res = qa.check_bar([0, 0, 1080, 16], 1080, ts, good, 9.0, 9.0, 10.0, cfg)
    assert res["pass"] is True
    assert qa.check_bar([0, 0, 1080, 16], 1080, ts, [good[0], 10, good[2]], 9.0, 9.0, 10.0, cfg)["pass"] is False
    assert qa.check_bar([0, 30, 1080, 46], 1080, ts, good, 9.0, 9.0, 10.0, cfg)["pass"] is False  # not flush
    assert qa.check_bar([0, 0, 1080, 16], 1080, ts, good, 9.0 - 1.0, 9.0, 10.0, cfg)["pass"] is False  # ends early
    assert qa.check_bar(None, 1080, [], [], 0.0, None, 10.0, cfg)["pass"] is None


def test_check_one_rect():
    sl = three_slots()
    assert qa.check_one_rect(sl)["pass"] is True
    sl[2]["render"]["framing"]["foreground_px"] = [300, 1200]
    assert qa.check_one_rect(sl)["pass"] is False


def test_check_reading_time_hold():
    sl = three_slots()
    res, rows = qa.check_reading_time_hold(sl, 9.0, lambda text: 1.5, 0.05)
    assert res["pass"] is True and len(rows) == 2
    res, _ = qa.check_reading_time_hold(sl, 9.0, lambda text: 3.5, 0.05)
    assert res["pass"] is False and res["failed"] == [0, 2]
    sl[0]["render"]["text_layer"]["hold"] = {"held": False, "why": "last slot"}
    sl[2]["render"]["text_layer"]["hold"] = {"held": False, "why": "no room"}
    res, _ = qa.check_reading_time_hold(sl, 9.0, lambda text: 3.5, 0.05)
    assert res["pass"] is True and len(res["short_unheld"]) == 2


def test_check_reading_time_hold_into_next_slot():
    sl = three_slots()
    sl[0]["render"]["text_layer"]["layer"]["end"] = 3.6
    sl[0]["render"]["text_layer"]["hold"] = {"held": True, "until": 3.6, "into_slot": 1}
    sl[1]["sequence"] = sl[0]["sequence"]
    sl[1]["render"]["text_held_from_slot"] = 0
    res, _ = qa.check_reading_time_hold(sl, 9.0, lambda text: 1.5, 0.05)
    assert res["pass"] is True and res["held"] == [(0, 3.6)]
    sl[1]["render"]["text_held_from_slot"] = None
    assert qa.check_reading_time_hold(sl, 9.0, lambda text: 1.5, 0.05)[0]["pass"] is False


def test_text_size_clear_of_bar_and_hyphen():
    rep = report(three_slots())
    assert qa.check_text_size(rep, 1080, 0.083)["pass"] is True
    rep["slots"][2]["render"]["text_layer"]["font_px"] = 70
    res = qa.check_text_size(rep, 1080, 0.083)
    assert res["pass"] is False and res["bad"] == [2]
    assert qa.check_text_clear_of_bar(rep, 16)["pass"] is True
    assert qa.check_text_clear_of_bar(rep, 300)["under_bar"] == [0, 2]
    assert qa.check_no_hyphen_break({0: ["Play cards,", "reshape"]})["pass"] is True
    assert qa.check_no_hyphen_break({0: ["Play re-", "shape"]})["broken"] == [0]


def test_check_clips_hook_from_plan_or_flag():
    res = qa.check_clips([5, 6, 7], [5, 6, 7], None)
    assert all(v["pass"] for v in res.values())
    assert res["hook_clip"]["expected_from"] == "plan first slot"
    res = qa.check_clips([5, 6, 7], [5, 6, 7], 9)
    assert res["hook_clip"]["pass"] is False and res["hook_clip"]["expected"] == 9
    res = qa.check_clips([5, 8, 7], [5, 6, 9], None)
    assert res["closing_clip"]["pass"] is False and res["slots_as_planned"]["pass"] is False
    assert qa.check_clips([5], None, None)["hook_clip"]["pass"] is None


def test_loudness_and_onset():
    cfg = QA.get("pq11_audio")
    assert qa.check_loudness(-13.9, -2.4, cfg)["pass"] is True
    assert qa.check_loudness(-15.5, -2.4, cfg)["pass"] is False
    assert qa.check_loudness(-14.0, -0.5, cfg)["pass"] is False
    assert qa.check_loudness(None, None, cfg)["pass"] is None
    assert qa.check_music_onset(0.1, cfg)["pass"] is True
    assert qa.check_music_onset(1.1, cfg)["pass"] is False
    assert qa.check_music_onset(None, cfg, why="no music item")["pass"] is None


def test_check_scrim_contrast():
    heads = [{"slot_index": 0, "scrim_needed": True, "contrast_min": 5.2},
             {"slot_index": 2, "scrim_needed": True, "contrast_min": 3.9},
             {"slot_index": 4, "scrim_needed": False, "contrast_min": None}]
    res = qa.check_scrim_contrast(heads, 4.5)
    assert res["pass"] is False and res["failed"] == [2] and res["min"] == 3.9
    assert qa.check_scrim_contrast(heads[:1], 4.5)["pass"] is True
    assert qa.check_scrim_contrast(heads[2:], 4.5)["pass"] is None


# ------------------------------------------------------------------ PQ checks
def test_pq1_hook_motion():
    cfg = QA.get("pq1_hook_motion")
    moving = np.full(20, cfg["min_mean_diff"] + 1.0)
    assert qa.pq1_hook_motion(moving, 10.0, 0.3, 10.0, cfg)["pass"] is True
    calm = moving.copy()
    calm[:5] = 0.2
    res = qa.pq1_hook_motion(calm, 10.0, 0.3, 10.0, cfg)
    assert res["pass"] is False and res["failed_parts"] == ["motion"]
    res = qa.pq1_hook_motion(moving, 10.0, 0.03, 1.0, cfg)  # dark, flat first frame
    assert res["failed_parts"] == ["first_luma", "first_edge"]


def test_pq3_pq5_opaque_reading_time():
    tol = 1 / FPS
    good = {"sec": 1.8, "needed_sec": 1.8, "met": True}
    short = {"sec": 1.67, "needed_sec": 1.8, "met": False}
    within_frame = {"sec": 1.78, "needed_sec": 1.8, "met": False}
    assert qa.pq3_hook_opaque(report(three_slots()), FPS, 1)["pass"] is None  # older report
    assert qa.MISSING in qa.pq3_hook_opaque(report(three_slots()), FPS, 1)["why"]
    assert qa.pq3_hook_opaque(report(three_slots(opaque=good)), FPS, 1)["pass"] is True
    assert qa.pq3_hook_opaque(report(three_slots(opaque=within_frame)), FPS, 1)["pass"] is True
    res = qa.pq3_hook_opaque(report(three_slots(opaque=short)), FPS, 1)
    assert res["pass"] is False and res["gap_sec"] == pytest.approx(0.13)
    assert res["tolerance_sec"] == pytest.approx(round(tol, 4))
    sl = three_slots(opaque=good)
    sl[0]["on_screen_text"] = None
    assert qa.pq3_hook_opaque(report(sl), FPS, 1)["pass"] is False
    sl = three_slots(opaque=good)
    assert qa.pq5_reading_time(report(sl), FPS, 1)["pass"] is None  # slot 2 lacks opaque
    sl[2]["render"]["text_layer"]["opaque"] = short
    res = qa.pq5_reading_time(report(sl), FPS, 1)
    assert res["pass"] is False and res["failed"] == [2]


def test_pq6_emphasis():
    cfg = QA.get("pq6_emphasis")
    audio = {"items": [{"type": "music", "start": 0, "end": 10}, {"type": "sfx", "start": 7.0, "end": 7.5}]}
    emp = {"slot": 2, "t": 7.0, "beat": 7.02, "tools": ["punch_in"], "peak_sec": 1.0, "peak_source": "x"}
    assert qa.pq6_emphasis(report(three_slots()), FPS, 1, cfg)["pass"] is None
    assert qa.pq6_emphasis(report(three_slots(), emphasis=emp, audio=audio), FPS, 1, cfg)["pass"] is True
    off = {**emp, "beat": 7.1}
    res = qa.pq6_emphasis(report(three_slots(), emphasis=off, audio=audio), FPS, 1, cfg)
    assert res["pass"] is False and res["failed_parts"] == ["on_beat"]
    wrong = {**emp, "slot": 1}
    assert qa.pq6_emphasis(report(three_slots(), emphasis=wrong, audio=audio), FPS, 1, cfg)["failed_parts"] == [
        "on_climax"]
    # an SFX layer placement: the impact's sound starts before the moment it lands on (lead-in)
    layer = {"items": [{"type": "music", "start": 0, "end": 10}],
             "mix": {"sfx_layer": {"placements": [{"kind": "climax_accent", "sound": "impact", "t": 7.0,
                                                   "start": 6.7, "end": 8.1}]}}}
    assert qa.pq6_emphasis(report(three_slots(), emphasis=emp, audio=layer), FPS, 1, cfg)["pass"] is True
    layer["mix"]["sfx_layer"]["placements"][0]["t"] = 8.0
    assert qa.pq6_emphasis(report(three_slots(), emphasis=emp, audio=layer), FPS, 1, cfg)["failed_parts"] == [
        "impact_sfx"]
    layer["mix"]["sfx_layer"]["placements"][0]["t"] = 7.0
    lcfg = QA.get("pq11_audio")
    loud, onset = qa.check_loudness(-14.0, -1.5, lcfg), qa.check_music_onset(0.0, lcfg)
    assert qa.pq11_audio(report(three_slots(), audio=layer), loud, onset, lcfg)["parts"]["sfx"]["pass"] is True
    no_beat = {**emp, "beat": None, "tools": ["shake"]}
    res = qa.pq6_emphasis(report(three_slots(), emphasis=no_beat, audio=audio), FPS, 1, cfg)
    assert res["failed_parts"] == ["tool"] and res["parts"]["on_beat"]["pass"] is None
    res = qa.pq6_emphasis(report(three_slots(), emphasis={"slot": None, "why": "no climax"}), FPS, 1, cfg)
    assert res["pass"] is False and "no climax" in res["why"]
    no_sfx = {"items": [{"type": "music", "start": 0, "end": 10}]}
    assert qa.pq6_emphasis(report(three_slots(), emphasis=emp, audio=no_sfx), FPS, 1, cfg)["failed_parts"] == [
        "impact_sfx"]


def test_pq7_rhythm():
    cfg = QA.get("pq7_rhythm")
    moving = np.full(100, 3.0)
    rep = report(three_slots(), beats={"source": "x", "count": 4})
    res = qa.pq7_rhythm(rep, moving, 10.0, FPS, 1, 0.6, cfg)
    assert res["pass"] is None and res["parts"]["no_still"]["pass"] is True
    rep = report(three_slots(), beats={"source": "x", "count": 4, "times": [1.0, 3.02, 6.0, 8.0]})
    assert qa.pq7_rhythm(rep, moving, 10.0, FPS, 1, 0.6, cfg)["pass"] is True
    rep = report(three_slots(), beats={"source": "x", "count": 4, "times": [1.0, 3.2, 6.0, 8.0]})
    res = qa.pq7_rhythm(rep, moving, 10.0, FPS, 1, 0.6, cfg)
    assert res["pass"] is False and res["parts"]["beat_cuts"]["share"] == 0.5
    calm = report(three_slots(), profile="standard", beats={"source": "x", "count": 0})
    still = moving.copy()
    still[40:50] = 0.1  # 1.0 s still picture at 4..5 s
    res = qa.pq7_rhythm(calm, still, 10.0, FPS, 1, 0.6, cfg)
    assert res["pass"] is False and res["failed_parts"] == ["no_still"]
    assert res["parts"]["beat_cuts"]["pass"] is None
    still_ec = moving.copy()
    still_ec[90:] = 0.1  # the end card may be still
    assert qa.pq7_rhythm(calm, still_ec, 10.0, FPS, 1, 0.6, cfg)["pass"] is True


def test_pq8_closing():
    cfg = QA.get("pq8_closing")
    rep = report(three_slots())  # closing slot 6..9 s, end card 9 s
    d = np.full(100, 2.0)
    d[85] = 9.0  # peak at 8.6 s
    assert qa.pq8_closing(rep, d, 10.0, 0.6, cfg)["pass"] is True
    early = np.full(100, 2.0)
    early[65] = 9.0  # peak at 6.6 s
    res = qa.pq8_closing(rep, early, 10.0, 0.6, cfg)
    assert res["failed_parts"] == ["peak_late"]
    cut = d.copy()
    cut[60] = 50.0  # the cut / transition into the slot falls in its first scan step: not the action peak
    assert qa.pq8_closing(rep, cut, 10.0, 0.6, cfg)["parts"]["peak_late"]["peak_t"] == 8.6
    tail = d.copy()
    tail[84:89] = 0.1  # still 8.4..8.9 → steps 84..88 = 0.5 s before the end card
    tail[83] = 9.5
    res = qa.pq8_closing(rep, tail, 10.0, 0.6, cfg)
    assert res["failed_parts"] == ["still_tail"] and res["parts"]["still_tail"]["tail_sec"] == 0.5


def test_pq9_layout():
    cfg = QA.get("pq9_layout")
    rep = report(three_slots())
    one = qa.check_one_rect(rep["slots"])
    res = qa.pq9_layout(rep, one, {"top": [30.0], "bottom": [25.0]}, cfg)
    assert res["pass"] is None and qa.MISSING in res["parts"]["design"]["why"]
    res = qa.pq9_layout(rep, one, {"top": [2.0], "bottom": [25.0]}, cfg)
    assert res["pass"] is False and res["failed_parts"] == ["designed_bands"]
    lay = {"design": "brand_bands", "picture_px": [240, 1440], "text_safe_px": [250, 1200], "hud_px": [560, 700]}
    rep = report(three_slots(), layout=lay)
    assert qa.pq9_layout(rep, one, {"top": [30.0], "bottom": [25.0]}, cfg)["pass"] is True
    rep["slots"][2]["render"]["text_layer"]["block"] = [200, 600, 880, 760]
    res = qa.pq9_layout(rep, one, {"top": [30.0]}, cfg)
    assert res["failed_parts"] == ["hud_clear"] and res["parts"]["hud_clear"]["over_hud"] == [2]
    rep["slots"][2]["render"]["text_layer"]["block"] = [200, 1100, 880, 1300]
    assert qa.pq9_layout(rep, one, {"top": [30.0]}, cfg)["failed_parts"] == ["text_safe"]
    rep["slots"][2]["render"]["text_layer"]["block"] = [200, 320, 880, 540]
    rep["slots"][2]["render"]["text_layer"]["zone"] = {"text_safe_px": [250, 1200], "hud_px": None, "inside": False}
    res = qa.pq9_layout(rep, one, {"top": [30.0]}, cfg)
    assert res["failed_parts"] == ["text_safe"] and res["parts"]["text_safe"]["report_zone_outside"] == [2]
    rep = report(three_slots(), layout={**lay, "design": "none", "hud_px": None})
    res = qa.pq9_layout(rep, one, None, cfg)
    assert res["failed_parts"] == ["design"] and res["parts"]["hud_clear"]["pass"] is None


def test_pq11_audio():
    cfg = QA.get("pq11_audio")
    loud, onset = qa.check_loudness(-14.2, -1.5, cfg), qa.check_music_onset(0.0, cfg)
    assert qa.pq11_audio(report(three_slots()), loud, onset, cfg)["pass"] is True  # no audio block: sfx N/A
    music = {"type": "music", "start": 0, "end": 10}
    rep = report(three_slots(), audio={"items": [music]})
    assert qa.pq11_audio(rep, loud, onset, cfg)["failed_parts"] == ["sfx"]
    sfx = {"type": "sfx", "start": 7, "end": 7.4}
    rep = report(three_slots(), audio={"items": [music, sfx]})
    assert qa.pq11_audio(rep, loud, onset, cfg)["pass"] is True
    vo = {"type": "voiceover", "start": 0.5, "end": 8}
    rep = report(three_slots(), audio={"items": [music, sfx, vo], "voiceover_script": "Ready? Play it on Steam!"})
    assert qa.pq11_audio(rep, loud, onset, cfg)["parts"]["voiceover_cta"]["pass"] is True
    rep["audio"]["voiceover_script"] = "Reshape the map."
    assert qa.pq11_audio(rep, loud, onset, cfg)["failed_parts"] == ["voiceover_cta"]
    bad = qa.check_loudness(-12.0, -0.2, cfg)
    assert qa.pq11_audio(rep, bad, onset, cfg)["failed_parts"] == ["loudness", "voiceover_cta"]


def test_pq12_shot_variety():
    cfg = QA.get("pq12_shot_variety")
    assert qa.pq12_shot_variety(report(three_slots(), with_build=False), cfg)["pass"] is None
    assert qa.pq12_shot_variety(report(three_slots()), cfg)["pass"] is False  # all wide
    sl = three_slots()
    sl[2]["render"]["closeup"] = {"zoom": 2.0, "center": [0.5, 0.5], "source_px_per_output_px": 1.0}
    res = qa.pq12_shot_variety(report(sl), cfg)
    assert res["pass"] is True and res["closeup_slots"] == [2] and res["wide_slots"] == [0, 1]
    sl[2]["render"]["closeup"]["source_px_per_output_px"] = 0.6
    assert qa.pq12_shot_variety(report(sl), cfg)["upscaled_closeups"] == [2]
    sl[2]["render"]["closeup"].update(source_px_per_output_px=0.9, zoom=1.646)  # 9:16 from 4K: the floor wins
    assert qa.pq12_shot_variety(report(sl), cfg)["pass"] is True
    sl[2]["render"]["closeup"]["zoom"] = 1.3
    res = qa.pq12_shot_variety(report(sl), cfg)
    assert res["pass"] is False and res["too_little_zoom"] == [2]


def test_pq13_picture():
    cfg = QA.get("pq13_picture")
    sl = three_slots()
    rep = report(sl)
    res = qa.pq13_picture(rep, {0: 200.0, 1: 150.0, 2: 90.0}, cfg)
    # headlines 0..3 and 6.6..8.4: coverage 4.8 / 9 = 0.533, gap 3.6 s
    assert res["pass"] is True and res["parts"]["text_coverage"]["coverage"] == pytest.approx(0.533, abs=1e-3)
    sl[1]["render"]["measure"]["luma_med"] = 0.05
    res = qa.pq13_picture(report(sl), {0: 200.0, 1: 5.0, 2: 90.0}, cfg)
    assert res["failed_parts"] == ["no_dark", "no_blur"]
    sl = three_slots()
    sl[1]["on_screen_text"] = "More"
    sl[1]["render"]["text_layer"] = copy.deepcopy(sl[0]["render"]["text_layer"])
    sl[1]["render"]["text_layer"]["layer"].update(start=3.05, end=6.6)  # coverage 8.35 / 9 = 0.928 > 0.9
    res = qa.pq13_picture(report(sl), {}, cfg)
    assert set(res["failed_parts"]) == {"text_coverage", "headline_gaps"}
    assert res["parts"]["no_blur"]["pass"] is None


def test_pq14_set():
    a, b = report(three_slots()), report(three_slots())
    assert qa.pq14_set({1: a, 2: b})["pass"] is True
    b["settings_versions"] = {"text_styles": "1.6"}
    res = qa.pq14_set({1: a, 2: b})
    assert res["failed_parts"] == ["settings_versions"]
    assert res["parts"]["settings_versions"]["differing"] == {"text_styles": {1: "1.7", 2: "1.6"}}
    b = report(three_slots())
    b["build"]["code_fingerprint"] = "def"
    assert qa.pq14_set({1: a, 2: b})["failed_parts"] == ["code_fingerprint"]
    old = report(three_slots(), with_build=False)
    assert qa.pq14_set({1: a, 2: old})["pass"] is None


def test_pq14_lists_rebased_plans_without_changing_the_verdict():
    """A plan re-stamped by rebase_versions is listed (info), other change-log entries are not, and the verdict
    still compares the stamps."""
    a, b = report(three_slots()), report(three_slots())
    stamp = {"action": "rebase_versions", "at": "2026-12-14T10:00:00+00:00", "reason": "PQ-14 one settings state",
             "from": {"selection": "1.71", "llm": "2.11"}, "to": {"selection": "1.73", "llm": "2.11"}}
    b["change_log"] = [{"action": "approve", "at": "2026-12-13T10:00:00+00:00"}, stamp]
    res = qa.pq14_set({1: a, 2: b}, {"rebase_action": "rebase_versions"})
    assert res["pass"] is True
    assert res["parts"]["settings_versions"]["rebased"] == {2: [
        {"at": "2026-12-14T10:00:00+00:00", "reason": "PQ-14 one settings state",
         "changed": {"selection": ["1.71", "1.73"]}}]}
    assert qa.rebased_line(res) == "c2 selection 1.71->1.73 (2026-12-14T10:00)"
    b["settings_versions"] = {"text_styles": "1.6"}  # a stamp does not excuse a still differing state
    assert qa.pq14_set({1: a, 2: b})["failed_parts"] == ["settings_versions"]
    assert qa.rebased_line(qa.pq14_set({1: a, 2: report(three_slots())})) is None


# ------------------------------------------------------------------ sheet and settings
def test_contact_sheet_size():
    from PIL import Image

    thumbs = [(Image.new("RGB", (27, 48), (k * 20, 0, 0)), f"{k * 0.5:.1f}s S1 c1") for k in range(7)]
    sheet = qa.contact_sheet(thumbs, "c1 header", ["PQ-1: motion"], 5)
    assert sheet.size == (5 * 27, 40 + 18 + 2 * (48 + 18))


def test_slot_at():
    sl = three_slots()
    assert qa.slot_at(sl, 3.0)[0] == 1
    assert qa.slot_at(sl, 9.5) is None


# ------------------------------------------------------------------ ffmpeg readers on a tiny synthetic video
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_frame_readers_on_synthetic_video(tmp_path):
    path = tmp_path / "t.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x36:rate=10:duration=1",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    info = qa.probe(str(path))
    assert (info.width, info.height, info.fps) == (64, 36, 10.0) and not info.has_audio
    got = list(qa.iter_frames(str(path), 64, 36, [5, 0, 5]))
    assert [i for i, _ in got] == [0, 5]
    assert got[0][1].shape == (36, 64, 3) and not np.array_equal(got[0][1], got[1][1])
    g = qa.scan_gray(str(path), 10.0, 32, 64, 36)
    assert g.shape == (10, 18, 32)
    d = qa.frame_diffs(g)
    assert d.shape == (9,) and d.sum() > 0  # testsrc2 moves


# ----------------------------------------------------------------------------- voice-led cuts and soft sources
def test_pq7_with_a_voiceover_counts_only_the_bar_locked_cuts():
    """With a voiceover the cuts follow the voice; only the cut into the held payoff is on a bar."""
    cfg = QA.get("pq7_rhythm")
    moving = np.full(100, 3.0)
    sl = [slot(0, 0.0, 3.0, role="hook"), slot(1, 3.0, 5.0, role="climax", text=None),
          slot(2, 5.0, 9.0, role="climax", text="Payoff", layer=(5.6, 8.4))]
    beats = {"source": "x", "count": 4, "times": [1.0, 5.0, 7.0, 8.0], "downbeats": [5.0], "accents": []}
    vo = {"items": [{"type": "voiceover", "start": 0.2}, {"type": "music", "start": 0.0}]}
    rep = report(sl, beats=beats, audio=vo)
    all_cuts = qa.pq7_rhythm(rep, moving, 10.0, FPS, 1, 0.6, cfg)  # no voice-led rule: 3.0 is off the beat
    assert all_cuts["parts"]["beat_cuts"]["share"] == 0.5
    lead = {"bar_roles": ["climax"], "payoff": "climax"}
    res = qa.pq7_rhythm(rep, moving, 10.0, FPS, 1, 0.6, cfg, lead)
    bc = res["parts"]["beat_cuts"]
    assert bc["pass"] is True and bc["cuts"] == 1 and bc["voice_led_cuts"] == 1
    assert res["parts"]["payoff_on_accent"]["cut"] == 5.0  # the cut into the held payoff (last climax slot)
    assert qa.bar_cuts(sl, ["climax", "closing"], "climax") == [2]


def test_pq13_and_pq1_judge_soft_source_footage_by_ratio():
    """Under the close-up floor the source is soft; only blur the edit adds fails."""
    cfg = QA.get("pq13_picture")
    lim = {"min_ratio": 0.4225, "why": "source below the close-up floor"}
    sl = three_slots()
    soft = {0: 14.0, 1: 13.2, 2: 15.0}  # every slot under the absolute 30
    assert qa.pq13_picture(report(sl), soft, cfg)["parts"]["no_blur"]["pass"] is False
    nb = qa.pq13_picture(report(sl), soft, cfg, lim)["parts"]["no_blur"]
    assert nb["pass"] is True and nb["judged"].startswith("source-limited") and nb["below_absolute_floor"] == [0, 1, 2]
    added = qa.pq13_picture(report(sl), {0: 14.0, 1: 4.0, 2: 15.0}, cfg, lim)["parts"]["no_blur"]
    assert added["pass"] is False and added["blurry_slots"] == [1]
    p1 = QA.get("pq1_hook_motion")
    assert qa.first_edge_part(2.315, 2.095, p1)["pass"] is False  # frame 0 under the floor
    fe = qa.first_edge_part(2.315, 2.095, p1, lim)
    assert fe["pass"] is True and fe["passed_by"] == "source-limited ratio" and fe["source_limited"] == lim
    assert qa.first_edge_part(1.0, 2.095, p1, lim)["pass"] is False  # a veil on frame 0 still fails
