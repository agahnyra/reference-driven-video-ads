"""Per-clip measurements (PQ-8, PQ-12, PQ-13): action peak, action centroid, motion profile and the dark
flag are deterministic code on synthetic frames (golden values), camera motion is told apart from local motion,
and the thresholds share one definition with the render measurement labels."""
import subprocess

import numpy as np
import pytest

from app.core.rules import load_settings
from app.p2_preprocess.clip_motion import (
    analyse_frames,
    centroid,
    find_peaks,
    frame_size,
    global_shift,
    measure_clip,
    smooth,
)

CFG = load_settings("preprocess").get("clip_motion")
FPS = 20
H, W = 90, 160


def _frames(n, fn):
    return [fn(i) for i in range(n)]


def _square(i, x_of, y=50, size=12, bg=None):
    """A bright square over a static textured background (phase correlation then locks on the background, as on
    real footage; on a flat background the square itself would read as the camera moving)."""
    f = (_texture(7)[:H, :W] if bg is None else np.full((H, W), bg, np.float32)).copy()
    x = int(x_of(i))
    f[y:y + size, x:x + size] = 0.9
    return f


def _texture(seed=0):
    rng = np.random.default_rng(seed)
    t = rng.random((H + 40, W + 200)).astype(np.float32)
    import cv2

    return cv2.GaussianBlur(t, (0, 0), 2.0) * 0.6 + 0.2


# ----------------------------------------------------------------------------- pure helpers
def test_settings_share_the_render_label_thresholds():
    ml = load_settings("selection").get("measure_labels")
    assert CFG["dim_luma_max"] == ml["dark_max"]
    assert CFG["peak_min_motion"] == ml["static_max"]


def test_frame_size_keeps_aspect():
    assert frame_size(1280, 720, 270) == (480, 270)
    assert frame_size(720, 1280, 270) == (270, 480)
    assert frame_size(3840, 2160, 270) == (480, 270)
    with pytest.raises(ValueError):
        frame_size(0, 720, 270)


def test_smooth_and_peaks_golden():
    assert smooth([0, 0, 3, 0, 0], 3) == [0.0, 1.0, 1.0, 1.0, 0.0]
    vals = [0.1, 0.2, 2.0, 0.3, 0.2, 0.9, 0.2, 1.5, 0.1, 3.0, 0.1]
    times = [i * 0.5 for i in range(len(vals))]
    cfg = {**CFG, "peak_min_motion": 0.45, "peak_min_gap_sec": 1.5, "peaks_max": 3}
    # local maxima ≥ 0.45: 2.0@1.0, 0.9@2.5, 1.5@3.5, 3.0@4.5; greedy by height, 1.5@3.5 is too close to 3.0@4.5
    assert find_peaks(vals, times, cfg) == [{"t": 4.5, "value": 3.0}, {"t": 1.0, "value": 2.0},
                                            {"t": 2.5, "value": 0.9}]
    assert find_peaks(vals, times, {**cfg, "peak_min_gap_sec": 1.0})[2] == {"t": 3.5, "value": 1.5}
    assert find_peaks([0.1, 0.2, 0.1], [0, 0.1, 0.2], cfg) == []


def test_centroid_golden():
    m = np.zeros((4, 8))
    m[3, 6] = 1.0
    assert centroid(m) == {"x": 0.8125, "y": 0.875, "spread_x": 0.0, "spread_y": 0.0}
    m[3, 7] = 1.0
    c = centroid(m)
    assert c["x"] == 0.875 and c["spread_x"] == 0.0625 and c["spread_y"] == 0.0
    assert centroid(np.zeros((4, 8))) is None


def test_global_shift_finds_a_pan():
    tex = _texture()
    a, b = tex[:H, 20:20 + W], tex[:H, 12:12 + W]  # content moves 8 px to the right
    dx, dy = global_shift(a, b, CFG["phase_min_response"])
    assert dx == pytest.approx(8, abs=0.5) and dy == pytest.approx(0, abs=0.5)


# ----------------------------------------------------------------------------- whole-clip measurements
def test_static_clip_has_no_action():
    tex = _texture()[:H, :W]
    r = analyse_frames(_frames(40, lambda i: tex.copy()), FPS, CFG)
    assert r["action_peaks"] == [] and r["action_peak_is_still"]
    assert max(r["motion_profile"]["raw"]) == 0.0
    assert all(w["x"] is None and not w["camera_only"] for w in r["action_centroid"]["windows"])
    assert r["action_centroid"]["overall"] is None


def test_moving_square_peak_time_and_centroid():
    """A square still for 1.0 s, then moving fast for 0.5 s in the right half, then still: the action peak lies in
    the moving part and the centroid is at the square's path; profile step 0.1 s, lag 0.25 s."""
    def x_of(i):
        t = i / FPS
        return 100 if t < 1.0 else (100 + min(t - 1.0, 0.5) * 80)

    r = analyse_frames(_frames(60, lambda i: _square(i, x_of)), FPS, CFG)
    mp = r["motion_profile"]
    assert mp["step_sec"] == 0.1 and mp["lag_sec"] == 0.25 and mp["t0_sec"] == 0.125
    assert len(mp["raw"]) == len(mp["local"]) == 28
    assert 1.0 <= r["action_peak_sec"] <= 1.5 and not r["action_peak_is_still"]
    assert len(r["action_peaks"]) == 1
    moving = [w for w in r["action_centroid"]["windows"] if w["x"] is not None]
    assert moving and all(not w["camera_only"] for w in moving)
    ov = r["action_centroid"]["overall"]
    assert 0.6 < ov["x"] < 0.85 and 0.5 < ov["y"] < 0.75  # square path: x 100-152 of 160, y 50-62 of 90
    assert mp["raw"][-1] == 0.0  # still tail


def test_camera_pan_is_camera_only():
    tex = _texture(1)
    r = analyse_frames(_frames(40, lambda i: tex[10:10 + H, 4 * i:4 * i + W].copy()), FPS, CFG)
    wins = r["action_centroid"]["windows"]
    assert wins and all(w["camera_only"] for w in wins)
    assert r["action_centroid"]["camera_only_share"] == 1.0
    assert all(w["x"] is None for w in wins)
    assert np.mean(r["motion_profile"]["local"]) < CFG["camera_only_ratio"] * np.mean(r["motion_profile"]["raw"])


def test_dim_flag():
    dark = analyse_frames(_frames(10, lambda i: np.full((H, W), 0.1, np.float32)), FPS, CFG)["dim"]
    assert dark == {"luma_mean": 0.1, "luma_median": 0.1, "dark_share": 1.0, "flag": True}
    lit = analyse_frames(_frames(10, lambda i: np.full((H, W), 0.3, np.float32)), FPS, CFG)["dim"]
    assert not lit["flag"] and lit["dark_share"] == 0.0
    assert analyse_frames([], FPS, CFG)["dim"]["flag"] is False


def test_measure_clip_on_a_generated_video(tmp_path):
    """End to end through ffmpeg: a white box moves right between 1 s and 2 s of a 3 s video over static bars."""
    src = tmp_path / "box.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "smptehdbars=s=640x360:d=3:r=25", "-f",
                    "lavfi", "-i", "color=c=white:s=60x60:d=3:r=25", "-filter_complex",
                    "[0][1]overlay=x='if(lt(t,1),400,if(lt(t,2),400+150*(t-1),550))':y=240",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)], check=True)
    r = measure_clip(src, 0.0, 3.0, frame_size(640, 360, CFG["short_side"]), CFG)
    assert 1.0 <= r["action_peak_sec"] <= 2.0
    ov = r["action_centroid"]["overall"]
    assert ov["x"] > 0.6 and ov["y"] > 0.6  # the box moves in the lower right
    assert not r["dim"]["flag"]  # bright bars
    assert r["motion_profile"]["raw"][0] < CFG["peak_min_motion"]  # still start
