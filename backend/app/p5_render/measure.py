"""Deterministic measurements of a slot window (code, not the model): brightness, saturation, motion,
dark lead-in and the brightness-weighted edge-energy map used for framing (spec: F3x design §3.1).

Frames come from the 720p proxy (report §3.3.1), sampled at `measure.fps` and reduced to `measure.width × height`.
Results are cached as JSON next to the render work files.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

GRID = (54, 96)  # rows × cols of the stored energy map
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
LUMA_GRID = (27, 48)  # rows × cols of the stored mean-luma map (backdrop floor)
LUMA_FRAME_GRID = (9, 16)  # rows × cols of the per-frame luma maps (backdrop floor over time)
STATS_VERSION = 5  # bump when SegmentStats gains fields, so cached windows are measured again


@dataclass
class SegmentStats:
    fps: float
    luma: list[float]  # mean luma per sampled frame (0..1)
    luma_med: float
    sat_med: float
    motion: float  # mean absolute difference of consecutive frames × 100
    motion_head: float  # same, first `head_sec` only
    dark_lead_sec: float
    energy: list[list[float]]  # GRID map, normalised to sum 1
    diffs: list[float] = field(default_factory=list)  # per-frame motion (same unit as `motion`)
    dark_share: float = 0.0  # share of frames below the dark threshold anywhere in the window (mid-window dips)
    luma_grid: list[list[float]] = field(default_factory=list)  # LUMA_GRID map of the mean luma over the frames (0..1)

    luma_frames: list[list[list[float]]] = field(default_factory=list)  # LUMA_FRAME_GRID map per sampled frame
    # white balance: mean RGB of the near-neutral pixels (grey world on low-saturation mid-tones) and of
    # the whole frame, over the window (0..1), and the share of near-neutral pixels
    rgb_neutral: list[float] = field(default_factory=list)
    rgb_mean: list[float] = field(default_factory=list)
    neutral_share: float = 0.0

    def luma_frame_maps(self) -> list[np.ndarray]:
        """Per-frame luma maps at the measure fps; the mean map once when they were not stored."""
        if not self.luma_frames:
            return [self.luma_map()]
        return [np.asarray(f, np.float64) for f in self.luma_frames]

    def luma_map(self) -> np.ndarray:
        if not self.luma_grid:
            return np.full(LUMA_GRID, self.luma_med, np.float64)
        return np.asarray(self.luma_grid, np.float64)

    def energy_map(self) -> np.ndarray:
        return np.asarray(self.energy, np.float64)

    def static_share(self, static_max: float) -> float:
        """Share of frame steps below the static motion threshold (selection.json measure_labels.static_max): a
        static menu with a short animation averages above the threshold but is mostly static."""
        if not self.diffs:
            return 1.0 if self.motion < static_max else 0.0
        return sum(d < static_max for d in self.diffs) / len(self.diffs)

    def summary(self, static_max: float | None = None) -> dict:
        out = {"luma_med": round(self.luma_med, 4), "sat_med": round(self.sat_med, 4),
               "motion": round(self.motion, 3), "motion_head": round(self.motion_head, 3),
               "dark_lead_sec": round(self.dark_lead_sec, 3), "dark_share": round(self.dark_share, 3)}
        if static_max is not None:
            out["static_share"] = round(self.static_share(static_max), 3)
        return out


def read_frames(src: Path, t0: float, dur: float, cfg: dict) -> np.ndarray:
    w, h = cfg["width"], cfg["height"]
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t0):.3f}", "-t", f"{max(dur, 0.05):.3f}", "-i",
                        str(src), "-vf", f"fps={cfg['fps']},scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt",
                        "rgb24", "-"], capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"frame read failed: {p.stderr[-500:]!r}")
    a = np.frombuffer(p.stdout, np.uint8)
    n = a.size // (w * h * 3)
    if n == 0:
        raise RuntimeError(f"no frames read from {src} at {t0:.2f}s")
    return a[: n * w * h * 3].reshape(n, h, w, 3)


def dark_lead(luma: list[float], fps: float, cfg: dict) -> float:
    """Seconds of dark frames at the start (fade-in from black): frames darker than
    max(dark_lead_abs, dark_lead_ratio × median), capped at dark_lead_max_sec."""
    if not luma:
        return 0.0
    med = float(np.median(luma))
    thr = max(cfg["dark_lead_abs"], cfg["dark_lead_ratio"] * med)
    n = 0
    for v in luma:
        if v >= thr:
            break
        n += 1
    if n == len(luma):  # the whole window is dark: not a lead-in
        return 0.0
    return round(min(n / fps, cfg["dark_lead_max_sec"]), 3)


def dark_share(luma: list[float], cfg: dict) -> float:
    """Share of frames darker than max(dark_lead_abs, dark_lead_ratio × median), anywhere in the window (the same
    threshold as the dark lead-in, so an in-source screen transition mid-window is visible too)."""
    if not luma:
        return 0.0
    thr = max(cfg["dark_lead_abs"], cfg["dark_lead_ratio"] * float(np.median(luma)))
    return sum(v < thr for v in luma) / len(luma)


def neutral_rgb(f: np.ndarray, cfg: dict) -> tuple[list[float], list[float], float]:
    """(mean RGB of near-neutral pixels, mean RGB, near-neutral share) of float RGB frames (n, h, w, 3).
    Near-neutral = HSV saturation below `wb_sat_max` and luma inside [wb_luma_min, wb_luma_max] after the cast
    estimated so far is divided out: a strong cast lifts the saturation of the real greys above the limit, so the
    estimate is refined `wb_iterations` times (grey-world on near-greys, made self-consistent)."""
    flat = f.reshape(-1, 3)
    y = flat @ LUMA
    lum_ok = (y > cfg["wb_luma_min"]) & (y < cfg["wb_luma_max"])
    gain = np.ones(3, np.float32)
    m = np.zeros(len(flat), bool)
    for _ in range(max(1, int(cfg["wb_iterations"]))):
        g = flat * gain
        mx, mn = g.max(-1), g.min(-1)
        m = lum_ok & ((mx - mn) / np.maximum(mx, 1e-3) < cfg["wb_sat_max"])
        if not m.any():
            break
        est = flat[m].mean(axis=0)
        gain = (est[1] / np.maximum(est, 1e-3)).astype(np.float32)
    mean = [round(float(v), 4) for v in flat.mean(axis=0)]
    neu = [round(float(v), 4) for v in flat[m].mean(axis=0)] if m.any() else []
    return neu, mean, round(float(m.mean()), 4)


def analyse(frames: np.ndarray, fps: float, cfg: dict, head_sec: float = 1.0) -> SegmentStats:
    import cv2

    f = frames.astype(np.float32) / 255.0
    gray = f @ LUMA
    luma = [float(x) for x in gray.mean(axis=(1, 2))]
    mx, mn = f.max(-1), f.min(-1)
    sat = float(np.median(((mx - mn) / np.maximum(mx, 1e-3)).mean(axis=(1, 2))))
    diffs = [float(np.abs(gray[i + 1] - gray[i]).mean() * 100) for i in range(len(gray) - 1)]
    head_n = max(1, int(round(head_sec * fps)))
    e = np.zeros(gray.shape[1:], np.float32)
    for g in gray:
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        e += np.sqrt(gx * gx + gy * gy) * np.clip((g - cfg["dark_floor"]) / cfg["bright_ramp"], 0, 1)
    if cfg.get("sat_floor") is not None:  # grey fog and rock texture carry little content: weight by colourfulness
        sat_map = ((mx - mn) / np.maximum(mx, 1e-3)).mean(axis=0)
        e *= np.clip((sat_map - cfg["sat_floor"]) / cfg["sat_ramp"], 0, 1)
    grid = cv2.resize(e, (GRID[1], GRID[0]), interpolation=cv2.INTER_AREA).astype(np.float64)
    tot = grid.sum()
    grid = grid / tot if tot > 0 else np.full(GRID, 1.0 / (GRID[0] * GRID[1]))
    neu, mean_rgb, nshare = neutral_rgb(f, cfg)
    return SegmentStats(fps=fps, luma=[round(x, 4) for x in luma], luma_med=float(np.median(luma)), sat_med=sat,
                        motion=float(np.mean(diffs)) if diffs else 0.0,
                        motion_head=float(np.mean(diffs[:head_n])) if diffs[:head_n] else 0.0,
                        dark_lead_sec=dark_lead(luma, fps, cfg),
                        energy=[[round(v, 6) for v in row] for row in grid.tolist()],
                        diffs=[round(d, 4) for d in diffs], dark_share=dark_share(luma, cfg),
                        luma_grid=[[round(v, 4) for v in row] for row in cv2.resize(
                            gray.mean(axis=0), (LUMA_GRID[1], LUMA_GRID[0]), interpolation=cv2.INTER_AREA).tolist()],
                        luma_frames=[[[round(v, 3) for v in row] for row in cv2.resize(
                            g, (LUMA_FRAME_GRID[1], LUMA_FRAME_GRID[0]), interpolation=cv2.INTER_AREA).tolist()]
                            for g in gray],
                        rgb_neutral=neu, rgb_mean=mean_rgb, neutral_share=nshare)


def measure_window(src: Path, t0: float, dur: float, cfg: dict, cache_dir: Path | None = None,
                   head_sec: float = 1.0) -> SegmentStats:
    key = hashlib.sha1(json.dumps([STATS_VERSION, str(src), round(t0, 3), round(dur, 3), cfg, head_sec],
                                  sort_keys=True).encode()).hexdigest()[:16]
    cp = cache_dir / f"stats_{key}.json" if cache_dir else None
    if cp is not None and cp.is_file():
        return SegmentStats(**json.loads(cp.read_text(encoding="utf-8")))
    st = analyse(read_frames(src, t0, dur, cfg), float(cfg["fps"]), cfg, head_sec)
    if cp is not None:
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(asdict(st)), encoding="utf-8")
    return st


MOTION_GRID = (27, 48)  # rows × cols of the frame-difference map (action centre fallback)
MOTION_VERSION = 1


def motion_stats(frames: np.ndarray, fps: float) -> dict:
    """Frame-difference measures of a window (PQ-6/PQ-12 fallback when the analysis action trace is missing):
    the mean absolute luma difference per MOTION_GRID cell, the per-step mean and the per-step centroid of the
    difference (share of the frame). Pure."""
    import cv2

    gray = (frames.astype(np.float32) / 255.0) @ LUMA
    n = len(gray) - 1
    if n <= 0:
        return {"fps": fps, "grid": [[0.0] * MOTION_GRID[1]] * MOTION_GRID[0], "diffs": [], "centroids": []}
    acc = np.zeros(MOTION_GRID, np.float64)
    diffs, cents = [], []
    ys = (np.arange(MOTION_GRID[0]) + 0.5) / MOTION_GRID[0]
    xs = (np.arange(MOTION_GRID[1]) + 0.5) / MOTION_GRID[1]
    for i in range(n):
        d = cv2.resize(np.abs(gray[i + 1] - gray[i]), (MOTION_GRID[1], MOTION_GRID[0]),
                       interpolation=cv2.INTER_AREA).astype(np.float64)
        acc += d
        tot = d.sum()
        diffs.append(round(float(d.mean() * 100), 4))
        cents.append([round(float((d.sum(0) * xs).sum() / tot), 4), round(float((d.sum(1) * ys).sum() / tot), 4)]
                     if tot > 0 else [0.5, 0.5])
    return {"fps": fps, "grid": [[round(v, 5) for v in row] for row in (acc / n).tolist()], "diffs": diffs,
            "centroids": cents}


def motion_window(src: Path, t0: float, dur: float, cfg: dict, cache_dir: Path | None = None) -> dict:
    """motion_stats of a source window, cached like measure_window."""
    key = hashlib.sha1(json.dumps(["motion", MOTION_VERSION, str(src), round(t0, 3), round(dur, 3), cfg],
                                  sort_keys=True).encode()).hexdigest()[:16]
    cp = cache_dir / f"motion_{key}.json" if cache_dir else None
    if cp is not None and cp.is_file():
        return json.loads(cp.read_text(encoding="utf-8"))
    out = motion_stats(read_frames(src, t0, dur, cfg), float(cfg["fps"]))
    if cp is not None:
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(out), encoding="utf-8")
    return out
