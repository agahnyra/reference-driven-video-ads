"""Code-side footage measurements and the pre-LLM rejection (pure functions, golden values)."""
from __future__ import annotations

import numpy as np
import pytest

from app.core.rules import load_settings
from app.p2_preprocess import quality

CFG = load_settings(quality.SETTINGS)
M = CFG.get("measure")


def _bins(n: int, **kw) -> list[dict]:
    base = {"sharp": 2.0, "sharp_rel": 1.0, "jitter": 0.001, "luma": 0.4, "bright_p99": 0.8, "crushed": 0.0,
            "clipped": 0.0}
    return [{"t": i * 0.5, "end": (i + 1) * 0.5, "n": 4, **{**base, **kw}} for i in range(n)]


def test_tile_sharpness_keeps_a_sharp_subject_over_a_blurred_background():
    import cv2

    rng = np.random.default_rng(1)
    sharp = rng.random((360, 640)).astype(np.float32)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 6)
    mixed = blurred.copy()
    mixed[:120, :160] = sharp[:120, :160]  # one sharp tile (a dialog over a blurred game scene)
    s_sharp = quality.tile_sharpness(sharp, (3, 4), 2, M["flat_var_min"])
    s_blur = quality.tile_sharpness(blurred, (3, 4), 2, M["flat_var_min"])
    s_mixed = quality.tile_sharpness(mixed, (3, 4), 2, M["flat_var_min"])
    assert s_blur < 0.05 * s_sharp
    assert s_mixed > 0.4 * s_sharp  # mean of the 2 sharpest tiles: one is fully sharp
    assert quality.tile_sharpness(np.zeros((360, 640), np.float32), (3, 4), 2, M["flat_var_min"]) is None


def test_frame_stats_exposure_percentiles():
    g = np.full((360, 640), 0.05, np.float32)
    g[:4, :] = 0.15  # a few slightly brighter rows (1.1% of the pixels)
    st = quality.frame_stats(g, M)
    assert st["bright_p99"] == pytest.approx(0.15)
    assert st["crushed"] == 0.0 and st["clipped"] == 0.0
    white = np.ones((360, 640), np.float32)
    assert quality.frame_stats(white, M)["clipped"] == 1.0


def test_jitter_is_the_change_of_translation():
    # a steady pan (constant shift) has no jitter; a jolt does; a missing pair (cut) gives None
    j = quality.jitter_values([(5.0, 0.0), (5.0, 0.0), (35.0, 40.0), None, (1.0, 1.0)], 1000)
    assert j[0] is None and j[1] == 0.0
    assert j[2] == pytest.approx(0.05)  # hypot(30, 40) / 1000
    assert j[3] is None and j[4] is None


def test_bin_series_and_relative_sharpness():
    samples = [{"t": t / 8, "sharp": 2.0 if t < 8 else 0.02, "jitter": 0.0, "luma": 0.5, "bright_p99": 0.9,
                "crushed": 0.0, "clipped": 0.0} for t in range(24)]
    bins = quality.bin_series(samples, 3.0, 0.5)
    assert len(bins) == 6 and all(b["n"] == 4 for b in bins)
    med = quality.add_relative_sharpness(bins, skip=[])
    assert med == pytest.approx(0.02)  # 4 of 6 bins are soft: the median follows the media
    assert bins[0]["sharp_rel"] == pytest.approx(100.0)


def test_reject_needs_both_relative_and_absolute_blur():
    # golden: 2 s of sharp_rel 0.1 AND sharp 0.03 -> blur; a soft source (sharp 0.3, rel 0.15) is kept
    bins = _bins(20)
    for b in bins[4:8]:
        b.update(sharp=0.03, sharp_rel=0.1)
    for b in bins[12:18]:
        b.update(sharp=0.3, sharp_rel=0.15)
    rej = quality.reject_intervals({"bins": bins}, CFG)
    assert [(x["start"], x["end"], x["reason"]) for x in rej] == [(2.0, 4.0, "blur")]
    x = rej[0]
    assert x["value"] == 0.1 and x["sharp"] == 0.03 and x["threshold"] == 0.2
    assert x["rule"] == "sharp_rel < 0.2 and sharp < 0.05 for >= 1.5 s"
    assert x["source"] == CFG.source("reject") and x["settings"] == "footage_quality@1.1"


def test_reject_min_run_and_reason_order():
    bins = _bins(20)
    for b in bins[2:4]:  # 1.0 s of shake: shorter than min_reject_sec 1.5 -> kept
        b["jitter"] = 0.2
    for b in bins[10:16]:  # 3 s of shake
        b["jitter"] = 0.05
    for b in bins[14:18]:  # overlapping underexposure: black/frozen > blur > shake > underexposed
        b["bright_p99"] = 0.1
    rej = quality.reject_intervals({"bins": bins}, CFG)
    assert [(x["start"], x["end"], x["reason"]) for x in rej] == [(5.0, 8.0, "shake"), (8.0, 9.0, "underexposed")] \
        or [(x["start"], x["end"], x["reason"]) for x in rej] == [(5.0, 8.0, "shake")]
    assert rej[0]["also"] == ["underexposed"]


def test_detector_stretches_black_frozen_and_dark_relabel():
    bins = _bins(40)
    for b in bins[20:30]:  # 10-15 s: very dark, but the brightest 1% is above the black floor
        b["bright_p99"] = 0.06
    for b in bins[2:6]:
        b["bright_p99"] = 0.0
    meas = {"bins": bins, "black": [(1.0, 3.0), (10.0, 15.0), (18.0, 18.3)], "frozen": [(16.0, 18.0), (5.0, 9.0)]}
    rej = quality.reject_intervals(meas, CFG)
    got = [(x["start"], x["end"], x["reason"]) for x in rej]
    assert (1.0, 3.0, "black") in got
    assert (10.0, 15.0, "underexposed") in got  # blackdetect stretch relabelled
    assert (5.0, 9.0, "frozen") in got
    assert all(x["reason"] not in x.get("also", []) for x in rej)
    assert all(not (a == 16.0 and b == 18.0) for a, b, _ in got)  # a 2 s still is a usable hold (min 3 s)
    assert all(not (a == 18.0) for a, _, _ in got)  # 0.3 s black is shorter than min_reject_sec


def test_overexposure_needs_a_blown_out_share_and_a_bright_frame():
    # golden: a washed-out stretch with a quarter of the frame clipped at a mean luma of 0.67 is
    # rejected; the same clipped share in a normally exposed frame (a white sky or UI) is kept
    bins = _bins(30)
    for b in bins[2:8]:
        b.update(clipped=0.2545, luma=0.6695)
    for b in bins[14:22]:
        b.update(clipped=0.35, luma=0.49)
    for b in bins[24:28]:
        b.update(clipped=0.19, luma=0.8)
    rej = quality.reject_intervals({"bins": bins}, CFG)
    assert [(x["start"], x["end"], x["reason"]) for x in rej] == [(1.0, 4.0, "overexposed")]
    assert rej[0]["rule"] == "clipped >= 0.2 and luma >= 0.6 for >= 1.5 s" and rej[0]["luma"] == 0.6695


def test_short_rest_of_a_shot_inherits_the_rejection():
    # golden, from real footage: freezedetect stopped 1.67 s before the cut -> the rest is frozen too (min 3 s);
    # a 3.5 s rest is kept; a rest that holds another rejection is not touched; heads inherit as well
    shots = [(142.167, 152.167), (152.167, 160.0), (160.0, 170.0), (170.0, 180.0)]
    rej = [{"start": 142.167, "end": 150.5, "reason": "frozen", "source": "s", "settings": "x"},
           {"start": 152.167, "end": 156.5, "reason": "frozen", "source": "s", "settings": "x"},
           {"start": 161.0, "end": 165.0, "reason": "shake", "source": "s", "settings": "x"},
           {"start": 166.0, "end": 168.0, "reason": "blur", "source": "s", "settings": "x"},
           {"start": 171.0, "end": 179.0, "reason": "black", "source": "s", "settings": "x"}]
    out = quality.inherit_short_tails(shots, rej, CFG)
    new = [(x["start"], x["end"], x["reason"]) for x in out if x.get("inherited")]
    assert new == [(150.5, 152.167, "frozen"), (160.0, 161.0, "shake")]  # 2 s after blur >= 1.5; black 1 s >= 0.5
    x = next(x for x in out if x.get("inherited") and x["reason"] == "frozen")
    assert x["threshold"] == 3.0 and "shorter than the 3.0 s detection minimum" in x["rule"]
    assert x["source"] == CFG.source("inherit_short_tails")
    spans, _ = quality.usable_spans(shots, out, 1.5)
    assert all(not (s["start"] < 152.167 and s["end"] > 150.5) for s in spans)
    assert {"shot": 1, "start": 156.5, "end": 160.0} in spans  # 3.5 s >= 3 s: the detector would have seen it


def test_usable_spans_cut_rejections_out_of_shots():
    shots = [(0.0, 10.0), (10.0, 12.0), (12.0, 30.0)]
    rej = [{"start": 4.0, "end": 9.5}, {"start": 10.0, "end": 11.4}, {"start": 20.0, "end": 22.0}]
    spans, left = quality.usable_spans(shots, rej, 1.0)
    assert spans == [{"shot": 0, "start": 0.0, "end": 4.0}, {"shot": 2, "start": 12.0, "end": 20.0},
                     {"shot": 2, "start": 22.0, "end": 30.0}]
    assert left == [{"shot": 0, "start": 9.5, "end": 10.0}, {"shot": 1, "start": 11.4, "end": 12.0}]


def test_window_quality_flags_and_code_gate():
    bins = _bins(10, jitter=0.015, bright_p99=0.3)
    meas = {"bins": bins, "silence": [(0.0, 5.0)], "black": [], "frozen": [], "loudness_short_term": [-30.0] * 5}
    q = quality.window_quality(meas, 1.0, 4.0, CFG)
    assert q["jitter_median"] == 0.015 and q["bright_p99_min"] == 0.3
    assert q["flags"] == ["slight_shake", "dark_areas", "silent"]
    assert q["silent_share"] == 1.0 and q["loudness_lufs_mean"] == -30.0
    rej = [{"start": 0.0, "end": 1.5, "reason": "blur"}]
    assert quality.code_gate(q, rej, 1.0, 4.0, CFG) == (True, None)  # 0.5 of 3 s = 17% <= 20%
    ok, why = quality.code_gate(q, rej, 0.5, 3.0, CFG)  # 1.0 of 2.5 s = 40%
    assert not ok and "40% of the clip lies in rejected footage (blur)" in why


def test_parse_ffmpeg_detectors():
    vid = ("[blackdetect @ 0x1] black_start:82.3 black_end:88.3 black_duration:6\n"
           "[freezedetect @ 0x2] lavfi.freezedetect.freeze_start: 142.167\n"
           "[freezedetect @ 0x2] lavfi.freezedetect.freeze_duration: 8.3\n"
           "[freezedetect @ 0x2] lavfi.freezedetect.freeze_end: 150.5\n"
           "[freezedetect @ 0x2] lavfi.freezedetect.freeze_start: 490\n")
    d = quality.parse_video_detectors(vid, 494.0)
    assert d["black"] == [(82.3, 88.3)]
    assert d["frozen"] == [(142.167, 150.5), (490.0, 494.0)]  # an open freeze runs to the end
    aud = ("[silencedetect @ 0x3] silence_start: 1.5\n[silencedetect @ 0x3] silence_end: 4 | silence_duration: 2.5\n"
           "[Parsed_ebur128_1 @ 0x4] t: 0.9    TARGET:-23 LUFS    M: -30.1 S: -120.7     I: -30 LUFS\n"
           "[Parsed_ebur128_1 @ 0x4] t: 1      TARGET:-23 LUFS    M: -28.0 S: -29.5     I: -29 LUFS\n"
           "[Parsed_ebur128_1 @ 0x4] t: 2.5    TARGET:-23 LUFS    M: -inf S: -inf     I: -29 LUFS\n")
    a = quality.parse_audio_detectors(aud, 3.0)
    assert a["silence"] == [(1.5, 3.0)]  # clamped to the media duration
    assert a["loudness_short_term"] == [-29.5, None, None]
