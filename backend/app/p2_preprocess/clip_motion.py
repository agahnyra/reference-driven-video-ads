"""Per-clip motion and brightness measurements for PQ-8 (closing action peak), PQ-12 (digital close-up) and
PQ-13 (dark clip). Code, not the model: deterministic OpenCV/numpy measurements on the 720p proxy (§3.3.1).

Stored in CLIP.analysis_meta["measures"] (existing JSONB, no new column):
- ``action_peak_sec`` / ``action_peak_value`` / ``action_peaks``: peak of the smoothed LOCAL motion energy (camera
  motion removed), seconds from the clip start; up to ``peaks_max`` peaks at least ``peak_min_gap_sec`` apart.
- ``action_centroid``: per ``centroid_step_sec`` window, the normalised (x, y) centre of the local motion mass and its
  spread (weighted standard deviation, also normalised), plus whether the window's motion is camera motion only.
- ``motion_profile``: motion energy every ``profile_step_sec`` (raw = whole-frame change, local = after camera
  compensation). Unit: mean absolute luma difference × 100 between frames ``diff_lag_sec`` apart, the same unit as
  the render measurement (style.json measure at 4 fps, so selection.json measure_labels.static_max applies).
- ``dim``: mean / median luma (0..1) of the clip, share of dark frames and the dark flag.

Camera motion: the global translation between the two frames of a pair is estimated by phase correlation and the
earlier frame is shifted by it before the difference (translation only; zoom and rotation stay in the local energy).
"""
from __future__ import annotations

import subprocess
from collections import deque
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)  # same weights as p5_render.measure (one luma unit)
CENTROID_GRID = (27, 48)  # rows × cols of the motion-mass grid used for the centroid


# ----------------------------------------------------------------------------- pure measurements
def global_shift(a: np.ndarray, b: np.ndarray, min_response: float) -> tuple[float, float]:
    """Translation (dx, dy) in pixels with b ≈ a shifted by (dx, dy); (0, 0) when phase correlation is not reliable."""
    import cv2

    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), win)
    if not np.isfinite(resp) or resp < min_response:
        return 0.0, 0.0
    return float(dx), float(dy)


def pair_maps(a: np.ndarray, b: np.ndarray, cfg: dict) -> tuple[float, float, np.ndarray, tuple[float, float]]:
    """(raw, local, residual map, shift) of one frame pair (luma 0..1). raw/local are mean |difference| × 100; the
    residual map is the camera-compensated |difference| minus the codec noise floor, zero outside the valid area."""
    import cv2

    raw = float(np.abs(b - a).mean() * 100)
    dx, dy = global_shift(a, b, cfg["phase_min_response"])
    h, w = a.shape
    if dx == 0.0 and dy == 0.0:
        res = np.abs(b - a)
        m = 0
    else:
        warped = cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        res = np.abs(b - warped)
        m = int(np.ceil(max(abs(dx), abs(dy)))) + 1
    valid = np.zeros_like(res, dtype=bool)
    if 2 * m < h and 2 * m < w:
        valid[m:h - m, m:w - m] = True
    local = float(res[valid].mean() * 100) if valid.any() else 0.0
    res = np.where(valid, np.maximum(res - cfg["pixel_noise"], 0.0), 0.0).astype(np.float32)
    return raw, local, res, (dx, dy)


def smooth(values: list[float], n: int) -> list[float]:
    """Centred moving average over n samples (edges use the samples that exist)."""
    if n <= 1 or not values:
        return list(values)
    a = np.asarray(values, np.float64)
    k = n // 2
    out = []
    for i in range(len(a)):
        lo, hi = max(0, i - k), min(len(a), i - k + n)
        out.append(float(a[lo:hi].mean()))
    return out


def find_peaks(values: list[float], times: list[float], cfg: dict) -> list[dict]:
    """Local maxima of the series at least ``peak_min_motion`` high, greedily by height with ``peak_min_gap_sec``
    between them, at most ``peaks_max`` (highest first)."""
    cands = [i for i, v in enumerate(values)
             if v >= cfg["peak_min_motion"]
             and (i == 0 or v >= values[i - 1]) and (i == len(values) - 1 or v >= values[i + 1])]
    out: list[dict] = []
    for i in sorted(cands, key=lambda j: (-values[j], times[j])):
        if all(abs(times[i] - p["t"]) >= cfg["peak_min_gap_sec"] for p in out):
            out.append({"t": round(times[i], 3), "value": round(values[i], 3)})
        if len(out) >= cfg["peaks_max"]:
            break
    return out


def centroid(mass: np.ndarray) -> dict | None:
    """Normalised (x, y) centre of a mass grid and its weighted standard deviation; None without mass."""
    tot = float(mass.sum())
    if tot <= 0:
        return None
    rows, cols = mass.shape
    ys = (np.arange(rows) + 0.5) / rows
    xs = (np.arange(cols) + 0.5) / cols
    px, py = mass.sum(axis=0) / tot, mass.sum(axis=1) / tot
    x, y = float((px * xs).sum()), float((py * ys).sum())
    sx = float(np.sqrt((px * (xs - x) ** 2).sum()))
    sy = float(np.sqrt((py * (ys - y) ** 2).sum()))
    return {"x": round(x, 4), "y": round(y, 4), "spread_x": round(sx, 4), "spread_y": round(sy, 4)}


def analyse_frames(frames: Iterable[np.ndarray], fps: float, cfg: dict) -> dict:
    """All measurements of one clip from its luma frames (0..1, 2-D) at ``fps``; streaming (keeps ``lag`` frames)."""
    import cv2

    lag = max(1, int(round(cfg["diff_lag_sec"] * fps)))
    step = max(1, int(round(cfg["profile_step_sec"] * fps)))
    cstep = max(1, int(round(cfg["centroid_step_sec"] / (step / fps))))  # samples per centroid window
    buf: deque[np.ndarray] = deque(maxlen=lag + 1)
    lumas: list[float] = []
    raw, local, times = [], [], []
    windows: list[dict] = []
    acc = np.zeros(CENTROID_GRID, np.float64)
    acc_raw: list[float] = []
    acc_local: list[float] = []
    w_start = None
    n = 0

    def close_window() -> None:
        nonlocal acc, acc_raw, acc_local, w_start
        if not acc_raw:
            return
        r, lo = float(np.mean(acc_raw)), float(np.mean(acc_local))
        cam = r >= cfg["peak_min_motion"] and lo < cfg["camera_only_ratio"] * r
        still = lo < cfg["peak_min_motion"]
        c = None if (still or cam) else centroid(acc)
        windows.append({"t": round(w_start, 3), "raw": round(r, 3), "local": round(lo, 3), "camera_only": cam,
                        **(c or {"x": None, "y": None, "spread_x": None, "spread_y": None})})
        acc = np.zeros(CENTROID_GRID, np.float64)
        acc_raw, acc_local, w_start = [], [], None

    for g in frames:
        lumas.append(float(g.mean()))
        buf.append(g)
        k = n - lag  # index of the earlier frame of the pair ending at frame n
        n += 1
        if k < 0 or k % step:
            continue
        r, lo, res, _ = pair_maps(buf[0], buf[-1], cfg)
        t = (k + lag / 2) / fps  # pair midpoint, seconds from the clip start
        raw.append(r)
        local.append(lo)
        times.append(t)
        if w_start is None:
            w_start = k / fps
        acc += cv2.resize(res, (CENTROID_GRID[1], CENTROID_GRID[0]), interpolation=cv2.INTER_AREA)
        acc_raw.append(r)
        acc_local.append(lo)
        if len(acc_raw) >= cstep:
            close_window()
    close_window()

    sm = smooth(local, max(1, int(round(cfg["peak_smooth_sec"] / (step / fps)))))
    peaks = find_peaks(sm, times, cfg)
    if peaks:
        peak_t, peak_v = peaks[0]["t"], peaks[0]["value"]
    elif sm:
        i = int(np.argmax(sm))
        peak_t, peak_v = round(times[i], 3), round(sm[i], 3)
    else:
        peak_t = peak_v = None
    moving = [w for w in windows if w["x"] is not None]
    wt = sum(w["local"] for w in moving)
    overall = ({"x": round(sum(w["x"] * w["local"] for w in moving) / wt, 4),
                "y": round(sum(w["y"] * w["local"] for w in moving) / wt, 4)} if wt > 0 else None)
    med = float(np.median(lumas)) if lumas else 0.0
    return {
        "action_peak_sec": peak_t, "action_peak_value": peak_v, "action_peaks": peaks,
        "action_peak_is_still": not peaks,
        "action_centroid": {"step_sec": cfg["centroid_step_sec"], "overall": overall,
                            "camera_only_share": round(sum(w["camera_only"] for w in windows) / len(windows), 3)
                            if windows else 0.0,
                            "windows": windows},
        "motion_profile": {"step_sec": round(step / fps, 3), "lag_sec": round(lag / fps, 3),
                           "t0_sec": round(times[0], 3) if times else None,
                           "raw": [round(v, 3) for v in raw], "local": [round(v, 3) for v in local]},
        "dim": {"luma_mean": round(float(np.mean(lumas)), 4) if lumas else None, "luma_median": round(med, 4),
                "dark_share": round(sum(v < cfg["dim_luma_max"] for v in lumas) / len(lumas), 3) if lumas else None,
                "flag": bool(lumas) and med < cfg["dim_luma_max"]},
    }


# ----------------------------------------------------------------------------- frame reading (ffmpeg)
def frame_size(width: int, height: int, short_side: int) -> tuple[int, int]:
    """Analysis size with the shorter side = short_side, aspect kept, even numbers."""
    if width <= 0 or height <= 0:
        raise ValueError("unknown frame size")
    s = short_side / min(width, height)
    return max(2, int(round(width * s / 2)) * 2), max(2, int(round(height * s / 2)) * 2)


def read_luma(src: Path, t0: float, dur: float, fps: float, size: tuple[int, int]) -> Iterator[np.ndarray]:
    """Luma frames (0..1) of a window, one at a time (memory stays flat for long clips)."""
    w, h = size
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t0):.3f}", "-t", f"{max(dur, 0.05):.3f}", "-i", str(src),
           "-vf", f"fps={fps},scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    n = w * h * 3
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        while True:
            chunk = p.stdout.read(n)
            if len(chunk) < n:
                break
            rgb = np.frombuffer(chunk, np.uint8).reshape(h, w, 3).astype(np.float32) / 255.0
            yield rgb @ LUMA
    finally:
        p.stdout.close()
        err = p.stderr.read()
        p.stderr.close()
        if p.wait() != 0:
            raise RuntimeError(f"frame read failed: {err[-500:]!r}")


def measure_clip(src: Path, start: float, end: float, size: tuple[int, int], cfg: dict) -> dict:
    return analyse_frames(read_luma(src, start, end - start, cfg["fps"], size), float(cfg["fps"]), cfg)


# ----------------------------------------------------------------------------- DB step
def measure_media_clips(db, media, only_missing: bool = False) -> int:
    """Measure every clip of a media item and store the result in CLIP.analysis_meta["measures"]."""
    from sqlalchemy import select

    from app.core import storage
    from app.core.rules import load_settings
    from app.models import Clip, Shot
    from app.p2_preprocess import media_io

    s = load_settings("preprocess")
    cfg = s.get("clip_motion")
    if not media.proxy_path:
        return 0
    src = storage.abspath(media.proxy_path)
    info = media_io.probe(src)
    size = frame_size(info["width"], info["height"], cfg["short_side"])
    clips = db.scalars(select(Clip).join(Shot).where(Shot.media_id == media.media_id)
                       .order_by(Clip.start_time)).all()
    done = 0
    for c in clips:
        if only_missing and (c.analysis_meta or {}).get("measures"):
            continue
        m = measure_clip(src, c.start_time, c.end_time, size, cfg)
        meta = dict(c.analysis_meta or {})
        # the window measurements (p2_preprocess.quality.window_quality, written by the analysis) are kept in
        # the same place: p5_render.restore reads jitter_median, sharp_rel_median, luma_mean, bright_p99_min here
        meta["measures"] = {**(meta.get("quality") or {}), "rules": f"preprocess@{s.version}", "source": "proxy",
                            "fps": cfg["fps"], "size": list(size), **m}
        c.analysis_meta = meta
        db.commit()
        done += 1
    return done
