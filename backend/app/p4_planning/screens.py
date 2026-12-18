"""Same-screen measurement for planning (DFD 4.0): a small colour signature of a slot window.

The same-screen editor rule (selection.json rule_p5_same_screen) uses it to see one unchanged screen held too long
and the same screen on both sides of a cut.

Deterministic code on the 720p proxy frames that measure.py reads: measured, never a model answer. A frame is
reduced to a ``grid × grid`` CIELAB thumbnail; the distance of two frames is the mean absolute difference of their
thumbnails (0–255 scale).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

SIG_VERSION = 2  # 2: sig_med (median frame) for the same screen anywhere in the video


def frame_sigs(frames: np.ndarray, grid: int) -> np.ndarray:
    import cv2

    out = []
    for f in frames:
        lab = cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2LAB).astype(np.float32)
        out.append(cv2.resize(lab, (grid, grid), interpolation=cv2.INTER_AREA))
    return np.stack(out)


def dist(a, b) -> float:
    """Mean absolute difference of two signatures (arrays or flat lists of the same length)."""
    a = np.asarray(a, np.float32).ravel()
    b = np.asarray(b, np.float32).ravel()
    return float(np.abs(a - b).mean())


def longest_hold(sigs: np.ndarray, hold_dist: float, fps: float) -> float:
    """Seconds of the longest run of frames that stay within ``hold_dist`` of the run's first frame."""
    n, best = len(sigs), 0
    for i in range(n):
        j = i
        while j + 1 < n and dist(sigs[j + 1], sigs[i]) < hold_dist:
            j += 1
        best = max(best, j - i + 1)
    return round(best / fps, 3)


def screen_summary(sigs: np.ndarray, hold_dist: float, fps: float) -> dict:
    return {"hold_sec": longest_hold(sigs, hold_dist, fps),
            "sig_first": [round(float(x), 1) for x in sigs[0].ravel()],
            "sig_last": [round(float(x), 1) for x in sigs[-1].ravel()],
            "sig_med": [round(float(x), 1) for x in np.median(sigs, axis=0).ravel()]}


def measure_screen(src: Path, t0: float, dur: float, mcfg: dict, rule: dict, cache_dir: Path | None) -> dict:
    """Cached screen summary of one window (hold_sec, first and last frame signatures)."""
    from app.p5_render.measure import read_frames

    key = hashlib.sha1(json.dumps([SIG_VERSION, str(src), round(t0, 3), round(dur, 3), mcfg["fps"], mcfg["width"],
                                   mcfg["height"], rule["grid"], rule["hold_dist"]], sort_keys=True).encode()
                       ).hexdigest()[:16]
    cp = cache_dir / f"screen_{key}.json" if cache_dir else None
    if cp is not None and cp.is_file():
        return json.loads(cp.read_text(encoding="utf-8"))
    sigs = frame_sigs(read_frames(src, t0, dur, mcfg), int(rule["grid"]))
    out = screen_summary(sigs, float(rule["hold_dist"]), float(mcfg["fps"]))
    if cp is not None:
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(out), encoding="utf-8")
    return out
