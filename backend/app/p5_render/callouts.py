"""Callouts (spec: F3x design §17.5): a ring, an arrow or corner brackets drawn onto the subject, with an optional
short label pill, as an animated PNG sequence. No emoji or stickers. The focus point comes from the measured energy
map of the framed window (code), never from the model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from app.p5_render.anim import SeqLayer, ease_out_back, ease_out_cubic, frames_of, write_sequence
from app.p5_render.overlays import draw_text, font, rgba, text_len


def focus_point(energy: np.ndarray, window: tuple[float, float, float, float], k: int = 5) -> tuple[float, float]:
    """Energy peak inside the window (x0, y0, w, h as shares of the source frame), smoothed over a k×k box, returned
    as a share of the window. Falls back to the centre when the window has no energy."""
    rows, cols = energy.shape
    x0, y0, w, h = window
    c0, c1 = int(x0 * cols), max(int(x0 * cols) + 1, int(math.ceil((x0 + w) * cols)))
    r0, r1 = int(y0 * rows), max(int(y0 * rows) + 1, int(math.ceil((y0 + h) * rows)))
    sub = energy[r0:r1, c0:c1]
    if sub.size == 0 or float(sub.sum()) <= 0:
        return 0.5, 0.5
    pad = k // 2
    p = np.pad(sub, pad, mode="edge")
    cs = p.cumsum(0).cumsum(1)
    cs = np.pad(cs, ((1, 0), (1, 0)))
    box = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    ry, rx = np.unravel_index(int(np.argmax(box)), box.shape)
    # refine to the energy-weighted centre of the winning box (ties between overlapping boxes do not shift it)
    ya, yb = max(0, ry - pad), min(sub.shape[0], ry + pad + 1)
    xa, xb = max(0, rx - pad), min(sub.shape[1], rx + pad + 1)
    cell = sub[ya:yb, xa:xb]
    if float(cell.sum()) > 0:
        yy, xx = np.mgrid[ya:yb, xa:xb]
        ry, rx = float((yy * cell).sum() / cell.sum()), float((xx * cell).sum() / cell.sum())
    fx = ((c0 + rx + 0.5) / cols - x0) / w
    fy = ((r0 + ry + 0.5) / rows - y0) / h
    return float(min(max(fx, 0.08), 0.92)), float(min(max(fy, 0.08), 0.92))


@dataclass(frozen=True)
class CallState:
    draw: float = 1.0  # share of the shape drawn
    label: float = 1.0  # label pop progress
    pulse: float = 0.0  # ring breathing (0..1)
    alpha: float = 1.0


def _stroke(d: ImageDraw.ImageDraw, pts: list[tuple[float, float]], color, outline, width: int) -> None:
    if len(pts) < 2:
        return
    d.line(pts, fill=outline, width=width + max(4, width // 2), joint="curve")
    d.line(pts, fill=color, width=width, joint="curve")


def _partial(pts: list[tuple[float, float]], share: float) -> list[tuple[float, float]]:
    """The first `share` of a polyline by length."""
    if share >= 1:
        return pts
    segs = [math.dist(a, b) for a, b in zip(pts, pts[1:], strict=False)]
    goal = sum(segs) * max(share, 0.0)
    out = [pts[0]]
    for (a, b), L in zip(zip(pts, pts[1:], strict=False), segs, strict=True):
        if goal <= L:
            r = goal / L if L else 0
            out.append((a[0] + (b[0] - a[0]) * r, a[1] + (b[1] - a[1]) * r))
            return out
        out.append(b)
        goal -= L
    return out


def shape_points(shape: str, cx: float, cy: float, r: float, canvas: tuple[int, int]) -> list[list[tuple]]:
    """Polylines of the shape around (cx, cy) with radius r; the arrow comes from the side with more room."""
    W, H = canvas
    if shape == "ring":
        n = 64
        return [[(cx + r * math.cos(-math.pi / 2 + 2 * math.pi * i / n), cy + r * math.sin(-math.pi / 2 +
                                                                                           2 * math.pi * i / n))
                 for i in range(n + 1)]]
    if shape == "brackets":
        a = r * 0.45
        out = []
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            x, y = cx + sx * r, cy + sy * r
            out.append([(x, y - sy * a), (x, y), (x - sx * a, y)])
        return out
    # arrow: from up-left/up-right (where there is room) toward the point, stopping short of it
    sx = -1 if cx > W / 2 else 1
    sy = -1 if cy > H * 0.45 else 1
    L = r * 2.2
    tip = (cx - sx * r * 0.55, cy - sy * r * 0.55)
    tail = (tip[0] - sx * L * 0.75, tip[1] - sy * L * 0.75)
    ang = math.atan2(tip[1] - tail[1], tip[0] - tail[0])
    hl = r * 0.55
    head = [(tip[0] - hl * math.cos(ang - 0.5), tip[1] - hl * math.sin(ang - 0.5)), tip,
            (tip[0] - hl * math.cos(ang + 0.5), tip[1] - hl * math.sin(ang + 0.5))]
    return [[tail, tip], head]


def label_anchor(shape: str, cx: float, cy: float, r: float, canvas: tuple[int, int]) -> tuple[float, float]:
    W, H = canvas
    if shape == "arrow":
        sx = -1 if cx > W / 2 else 1
        sy = -1 if cy > H * 0.45 else 1
        return cx - sx * r * 2.3, cy - sy * r * 2.3
    return cx, cy + (r * 1.55 if cy < H * 0.6 else -r * 1.55)


def ring_inside(center: tuple[float, float], r: float, canvas: tuple[int, int], safe: dict) -> bool:
    """True when the shape's box (center ± r) lies inside the safe zone: outside it the app UI (Reels caption/CTA
    band, header) or the progress bar would cover the marked spot."""
    W, H = canvas
    return (safe["side"] * W <= center[0] - r and center[0] + r <= (1 - safe["side"]) * W
            and safe["top"] * H <= center[1] - r and center[1] + r <= (1 - safe["bottom"]) * H)


def label_box(shape: str, center: tuple[float, float], r: float, label: str, canvas: tuple[int, int], safe: dict,
              rc: dict) -> tuple[float, float, float, float]:
    """Canvas box of a callout label pill at full size: next to the shape, kept inside the safe zone (the content
    safe zone when a progress bar takes the top or bottom edge)."""
    W, H = canvas
    size = int(rc["label_size_share"] * min(W, H))
    px, py = int(size * 0.5), int(size * 0.3)
    bw, bh = int(text_len(font("Montserrat-ExtraBold.ttf", size), label) + 2 * px), int(size * 1.25 + 2 * py)
    lx, ly = label_anchor(shape, center[0], center[1], r, canvas)
    side, top, bottom = safe["side"] * W, safe["top"] * H, (1 - safe["bottom"]) * H
    lx = min(max(lx, side + bw / 2), W - side - bw / 2)
    ly = min(max(ly, top + bh / 2), bottom - bh / 2)
    return lx - bw / 2, ly - bh / 2, lx - bw / 2 + bw, ly - bh / 2 + bh


def draw_callout(st: CallState, shape: str, center: tuple[float, float], r: float, label: str, brand: dict,
                 canvas: tuple[int, int], safe: dict, rc: dict) -> Image.Image:
    W, H = canvas
    img = Image.new("RGBA", canvas, (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    unit = min(W, H)
    width = max(4, int(rc["callout_stroke_share"] * unit))
    color = rgba("brand_primary", st.alpha, brand)
    outline = (0, 0, 0, int(140 * st.alpha))
    cx, cy = center
    rr = r * (1 + 0.06 * st.pulse)
    polys = shape_points(shape, cx, cy, rr, canvas) if shape != "none" else []
    if shape == "arrow":  # shaft first, then the head
        _stroke(d, _partial(polys[0], min(1.0, st.draw / 0.7)), color, outline, width)
        if st.draw > 0.7:
            _stroke(d, _partial(polys[1], (st.draw - 0.7) / 0.3), color, outline, width)
    else:
        for p in polys:
            _stroke(d, _partial(p, st.draw), color, outline, width)
    if label and st.label > 0:
        size = int(rc["label_size_share"] * unit)
        f = font("Montserrat-ExtraBold.ttf", size)
        px, py = int(size * 0.5), int(size * 0.3)
        x0, y0, x1, y1 = label_box(shape, (cx, cy), rr, label, canvas, safe, rc)
        bw, bh = int(x1 - x0), int(y1 - y0)
        lx, ly = (x0 + x1) / 2, (y0 + y1) / 2
        s = 0.6 + 0.4 * ease_out_back(st.label, 1.6)
        pill = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        pd = ImageDraw.Draw(pill)
        pd.rounded_rectangle((0, 0, bw - 1, bh - 1), radius=bh // 2, fill=rgba("brand_primary", st.alpha, brand))
        draw_text(pd, (px, py), label, f, rgba("brand_on_primary", st.alpha, brand))
        if s != 1:
            pill = pill.resize((max(2, int(bw * s)), max(2, int(bh * s))), Image.LANCZOS)
        img.alpha_composite(pill, (int(lx - pill.width / 2), int(ly - pill.height / 2)))
    return img


def callout_layer(shape: str, center: tuple[float, float], label: str, brand: dict, canvas: tuple[int, int],
                  safe: dict, rc: dict, start: float, end: float, fps: int, out_dir: Path, name: str
                  ) -> tuple[SeqLayer, dict]:
    """Shape draws on, the label pops, the ring breathes, everything fades out over the last frames."""
    W, H = canvas
    total = max(1, frames_of(end - start, fps))
    n_draw = min(total // 2, max(1, frames_of(rc["callout_draw_sec"], fps)))
    n_out = min(total // 4, frames_of(0.15, fps))
    r = rc["callout_ring_share"] * min(W, H) / 2
    runs = []
    for k in range(total):
        draw = ease_out_cubic((k + 1) / n_draw)
        lab = ease_out_cubic(max(0.0, (k + 1 - n_draw * 0.6) / max(1, n_draw)))
        pulse = round(0.5 - 0.5 * math.cos(2 * math.pi * max(0, k - n_draw) / fps * 1.6), 2) if shape == "ring" else 0
        alpha = 1.0 if k < total - n_out else round(1 - (k - (total - n_out) + 1) / max(1, n_out), 3)
        runs.append((CallState(round(draw, 3), round(lab, 3), pulse, alpha), 1))
    seq = write_sequence(runs, lambda st: draw_callout(st, shape, center, r, label, brand, canvas, safe, rc),
                         out_dir, name, fps, start)
    lb = [int(v) for v in label_box(shape, center, r, label, canvas, safe, rc)] if label else None
    return seq, {"shape": shape, "center": [int(center[0]), int(center[1])], "radius": int(r), "label": label,
                 "label_box": lb, "layer": seq.as_dict()}
