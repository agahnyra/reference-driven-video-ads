"""Transition vocabulary decided from measurements (spec: F3x design §22).

- Direction-matched whip: the whip travels the way the outgoing shot's content already moves at its tail (phase
  correlation of the proxy frames), so the camera move continues through the cut instead of reversing it.
- Match cut: when the last frame of the outgoing shot and the first frame of the incoming one share their colour
  layout and their shape (edge) layout, the boundary is a hard cut: a transition would hide the match.
- Split edits (J/L): the incoming slot's own sound leads its picture at a scene change (J); the payoff's sound rings
  over the cut after the climax (L). Signed audio lead j for timeline.plan_handles (positive J, negative L).

Pure decisions plus small frame readers; every decision is returned with its measurement for the edit report (R8).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from app.p5_render.measure import read_frames


def content_motion(frames: np.ndarray, fps: float) -> tuple[float, float] | None:
    """Median content motion (dx, dy) in frame widths / heights per second of RGB frames (n, h, w, 3), by phase
    correlation of consecutive luma frames. None with fewer than two frames."""
    import cv2

    if len(frames) < 2:
        return None
    g = (frames.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32))
    h, w = g.shape[1:]
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    sh = [cv2.phaseCorrelate(g[k], g[k + 1], win)[0] for k in range(len(g) - 1)]
    dx = float(np.median([s[0] for s in sh])) * fps / w
    dy = float(np.median([s[1] for s in sh])) * fps / h
    return round(dx, 4), round(dy, 4)


def whip_direction(motion: tuple[float, float] | None, min_speed: float) -> tuple[str | None, str]:
    """(direction, why): the axis and sign of the faster content motion when it is at least min_speed (frame share
    per second); None keeps the planned direction. xfade whip 'left' moves the picture to the left."""
    if motion is None:
        return None, "motion not measured"
    dx, dy = motion
    if max(abs(dx), abs(dy)) < min_speed:
        return None, f"content motion ({dx:+.3f}, {dy:+.3f})/s below {min_speed}: planned direction kept"
    d = ("left" if dx < 0 else "right") if abs(dx) >= abs(dy) else ("up" if dy < 0 else "down")
    return d, f"outgoing content moves ({dx:+.3f}, {dy:+.3f}) frame/s: whip {d}"


def match_score(a: np.ndarray, b: np.ndarray, cfg: dict) -> dict:
    """Similarity of two RGB frames: colour = 1 − mean CIELAB ΔE of a grid of cell means / colour_de_scale (≥ 0);
    shape = correlation of the downsampled edge-magnitude maps. Pixels that are the same in both frames (within
    static_tol levels: a HUD, a logo bug, a letterbox) are left out: a fixed overlay is not a match. `match` here is
    the absolute test; mark_matches adds the test against the other cuts of the same edit."""
    import cv2

    def lab_grid(x: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        lab[..., 0] *= 100 / 255
        lab[..., 1:] -= 128
        r, c = cfg["colour_grid"]
        return cv2.resize(lab, (c, r), interpolation=cv2.INTER_AREA)

    moving = (np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=-1) > cfg["static_tol"]).astype(np.float32)
    moving = cv2.dilate(moving, np.ones((3, 3), np.uint8))

    def edges(x: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        m = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) * moving
        r, c = cfg["shape_grid"]
        return cv2.resize(m, (c, r), interpolation=cv2.INTER_AREA).ravel()

    de = float(np.linalg.norm(lab_grid(a) - lab_grid(b), axis=-1).mean())
    r, c = cfg["shape_grid"]
    valid = cv2.resize(moving, (c, r), interpolation=cv2.INTER_AREA).ravel() >= 0.5  # cells of changing pixels
    ea, eb = edges(a)[valid], edges(b)[valid]
    shape = (float(np.corrcoef(ea, eb)[0, 1]) if valid.sum() >= 3 and ea.std() > 1e-6 and eb.std() > 1e-6
             else 0.0)
    colour = max(0.0, 1.0 - de / cfg["colour_de_scale"])
    return {"colour": round(colour, 3), "delta_e": round(de, 2), "shape": round(shape, 3),
            "static_share": round(1.0 - float(moving.mean()), 3),
            "match": colour >= cfg["colour_min"] and shape >= cfg["shape_min"]}


def mark_matches(scores: list[dict | None], cfg: dict) -> list[dict | None]:
    """A match cut also stands out from the other cuts of the same edit: colour and shape both at least `margin`
    above the edit's median (footage shot from one fixed camera or game view is similar at every cut; only the
    pair that is unusually alike is a match). Adds `edit_median` and the final `match` to each score."""
    known = [s for s in scores if s is not None]
    if len(known) < cfg["min_cuts"]:
        for s in known:
            s["match"], s["why"] = False, f"fewer than {cfg['min_cuts']} cuts to compare"
        return scores
    mc = float(np.median([s["colour"] for s in known]))
    ms = float(np.median([s["shape"] for s in known]))
    for s in known:
        s["edit_median"] = [round(mc, 3), round(ms, 3)]
        stands = s["colour"] >= mc + cfg["margin"] and s["shape"] >= ms + cfg["margin"]
        s["match"] = bool(s["match"] and stands)
    return scores


def frame_at(src: Path, t: float, size: tuple[int, int]) -> np.ndarray | None:
    try:
        f = read_frames(src, max(0.0, t), 0.05, {"width": size[0], "height": size[1], "fps": 25})
    except RuntimeError:
        return None
    return f[0]


def split_edit(category: str, roles: tuple[str, str], kind: str, cfg: dict, default_j: float) -> tuple[float, str]:
    """Signed audio lead of a boundary: + J (incoming sound first), − L (outgoing sound continues)."""
    if not cfg.get("enabled"):
        return (default_j if kind != "cut" else 0.0), "split edits off"
    if roles[0] == "climax" and category != "after_hook":
        return -cfg["l_after_climax_sec"], "L-cut: the payoff's sound rings over the cut"
    if category == "scene_change":
        return cfg["j_scene_change_sec"], "J-cut: the next scene is heard before it is seen"
    return (default_j if kind != "cut" else 0.0), "no split edit"
