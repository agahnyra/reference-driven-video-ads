"""Content-aware framing (pure): where the content of a 16:9 shot is and which window of it the canvas shows.

Input is the coarse brightness-weighted edge-energy map of a slot window (measure.py). A window is given as shares
of the source frame (x0, y0, w, h in 0..1). Two layouts exist (spec: F3x design §3.2):

* full_bleed — the window has the canvas aspect ratio and fills the canvas (crop);
* stacked    — every slot shows a window of a fixed foreground aspect ratio (1:1) over a blurred, darkened copy of
               the same frame; used for the whole plan when any slot would lose too much content to the crop.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Window:
    x0: float
    y0: float
    w: float
    h: float
    retained: float  # share of the content energy inside the window

    @property
    def zoom(self) -> float:
        return round(1.0 / self.h, 3)

    def as_dict(self) -> dict:
        return {k: round(v, 4) for k, v in asdict(self).items()} | {"zoom": self.zoom}

    def pixels(self, sw: int, sh: int) -> tuple[int, int, int, int]:
        """Even-sized crop rectangle (x, y, w, h) inside a sw×sh source."""
        w = min(sw, max(2, int(round(self.w * sw / 2)) * 2))
        h = min(sh, max(2, int(round(self.h * sh / 2)) * 2))
        x = min(max(0, int(round(self.x0 * sw))), sw - w)
        y = min(max(0, int(round(self.y0 * sh))), sh - h)
        return x, y, w, h


def _integral(e: np.ndarray) -> np.ndarray:
    s = np.zeros((e.shape[0] + 1, e.shape[1] + 1), np.float64)
    s[1:, 1:] = e.cumsum(0).cumsum(1)
    return s


def _centred_position(e: np.ndarray, wb: int, hb: int, anchor_x: float | None, max_pan: float | None
                      ) -> tuple[int, int]:
    """Top-left bin of a wb×hb window centred on the energy centroid (keep the subject centred), at most max_pan
    from anchor_x horizontally, clamped inside the frame."""
    rows, cols = e.shape
    tot = e.sum() or 1.0
    cx = float((e.sum(0) * ((np.arange(cols) + 0.5) / cols)).sum() / tot)
    cy = float((e.sum(1) * ((np.arange(rows) + 0.5) / rows)).sum() / tot)
    if anchor_x is not None and max_pan is not None:
        cx = min(max(cx, anchor_x - max_pan), anchor_x + max_pan)
    x = min(max(0, int(round(cx * cols - wb / 2))), cols - wb)
    y = min(max(0, int(round(cy * rows - hb / 2))), rows - hb)
    return x, y


def best_window(energy: np.ndarray, aspect_share: float, h_min: float, h_max: float = 1.0,
                target_rel: float = 1.0, anchor_x: float | None = 0.5, max_pan: float | None = None,
                steps: int = 15) -> Window:
    """Smallest window (height share in [h_min, h_max]) whose energy is ≥ target_rel × the energy of the largest
    window; width share = height share × aspect_share (aspect_share = window aspect / source aspect)."""
    e = np.asarray(energy, np.float64)
    total = float(e.sum()) or 1.0
    rows, cols = e.shape
    ii = _integral(e)
    cands = []
    for hs in np.linspace(h_max, h_min, steps) if h_max > h_min else [h_max]:
        ws = min(1.0, hs * aspect_share)
        hb, wb = max(1, round(hs * rows)), max(1, round(ws * cols))
        x, y = _centred_position(e, wb, hb, anchor_x, max_pan)
        v = ii[y + hb, x + wb] - ii[y, x + wb] - ii[y + hb, x] + ii[y, x]
        cands.append(Window(x / cols, y / rows, wb / cols, hb / rows, v / total))
    top = cands[0].retained
    ok = [c for c in cands if c.retained >= target_rel * top - 1e-9]
    return ok[-1] if ok else cands[0]


def center_prior(energy: np.ndarray, sigma: float | None) -> np.ndarray:
    """Weight the energy map with a Gaussian centre prior (corner HUDs and frame edges count less), renormalised."""
    e = np.asarray(energy, np.float64)
    if not sigma:
        return e
    rows, cols = e.shape
    y = (np.arange(rows) + 0.5) / rows - 0.5
    x = (np.arange(cols) + 0.5) / cols - 0.5
    w = np.exp(-(y[:, None] ** 2 + x[None, :] ** 2) / (2 * sigma ** 2))
    out = e * w
    return out / (out.sum() or 1.0)


def cover_aspect_share(canvas_w: int, canvas_h: int, src_w: int, src_h: int) -> float:
    return (canvas_w / canvas_h) / (src_w / src_h)


def cover_upscale(canvas: tuple[int, int], src: tuple[int, int]) -> float:
    """Enlargement of the source when it covers the canvas (full bleed, no zoom)."""
    return max(canvas[0] / src[0], canvas[1] / src[1])


def plan_layout(retained: list[float], aspect_ratio: str, cfg: dict, upscales: list[float] | None = None) -> str:
    """One layout for the whole plan. The foreground layout of the format (stacked on a portrait canvas, pillar on a
    square or landscape one) when any slot keeps less than crop_min_retained of its content in the
    full-bleed window, or when its full-bleed crop would be enlarged more than max_full_bleed_upscale (the pixel
    floor: no deep crops of low-resolution sources); full bleed otherwise or without a template."""
    up_max = cfg.get("max_full_bleed_upscale")
    deep = up_max is not None and any(u > up_max + 1e-9 for u in upscales or [])
    need = deep or any(r < cfg["crop_min_retained"] for r in retained)
    if aspect_ratio in (cfg.get("pillar") or {}):
        return "pillar" if need else "full_bleed"
    if aspect_ratio not in cfg["stacked"]:
        return "full_bleed"
    return "stacked" if need else "full_bleed"


def content_box(e: np.ndarray, q: float) -> tuple[float, float, float, float]:
    """Content extent: the q and 1−q quantiles of the column and row energy (x0, x1, y0, y1 as shares)."""
    tot = e.sum() or 1.0
    cx = np.cumsum(e.sum(0)) / tot
    cy = np.cumsum(e.sum(1)) / tot
    cols, rows = len(cx), len(cy)
    return (float(np.searchsorted(cx, q) / cols), float((np.searchsorted(cx, 1 - q) + 1) / cols),
            float(np.searchsorted(cy, q) / rows), float((np.searchsorted(cy, 1 - q) + 1) / rows))


def fit_window(e: np.ndarray, aspect_share: float, h_min: float, h_max: float, q: float, margin: float,
               anchor_x: float | None, max_pan: float | None) -> Window:
    """Smallest window of the given aspect that holds the content box plus margin (height share in
    [h_min, h_max]); centred on the energy centroid but shifted to keep the box inside when it fits."""
    rows, cols = e.shape
    bx0, bx1, by0, by1 = content_box(e, q)
    need_h = (by1 - by0) * (1 + 2 * margin)
    need_w = (bx1 - bx0) * (1 + 2 * margin)
    hs = min(max(need_h, need_w / aspect_share, h_min), h_max)
    ws = min(1.0, hs * aspect_share)
    hb, wb = max(1, round(hs * rows)), max(1, round(ws * cols))
    x, y = _centred_position(e, wb, hb, anchor_x, max_pan)
    # keep the content box inside the window where possible
    lo_x, hi_x = int(np.ceil(bx1 * cols)) - wb, int(np.floor(bx0 * cols))
    if lo_x <= hi_x:
        x = min(max(x, lo_x), hi_x)
    lo_y, hi_y = int(np.ceil(by1 * rows)) - hb, int(np.floor(by0 * rows))
    if lo_y <= hi_y:
        y = min(max(y, lo_y), hi_y)
    x, y = min(max(0, x), cols - wb), min(max(0, y), rows - hb)
    ii = _integral(e)
    v = ii[y + hb, x + wb] - ii[y, x + wb] - ii[y + hb, x] + ii[y, x]
    return Window(x / cols, y / rows, wb / cols, hb / rows, float(v / (e.sum() or 1.0)))


def choose_fg_aspect(energies: list[np.ndarray], src: list[tuple[int, int]], anchors: list[float],
                     aspect_ratio: str, cfg: dict, kind: str = "stacked") -> list[int]:
    """Foreground aspect of the plan (stacked: full canvas width; pillar: full canvas height): the first listed
    aspect, largest foreground first, at which every slot keeps at least min_kept of its (centre-weighted) content
    at full source height; the last one otherwise."""
    st = cfg[kind][aspect_ratio]
    aspects = st["fg_aspects"]
    for fa in aspects:
        ok = True
        for e, (sw, sh), ax in zip(energies, src, anchors, strict=True):
            share = (fa[0] / fa[1]) / (sw / sh)
            w = best_window(center_prior(e, cfg.get("center_prior_sigma")), share, 1.0, 1.0, 1.0, ax,
                            cfg["max_pan_from_anchor"])
            if w.retained < st["min_kept"]:
                ok = False
                break
        if ok:
            return list(fa)
    return list(aspects[-1])


def window_for(energy: np.ndarray, layout: str, canvas: tuple[int, int], src: tuple[int, int], anchor_x: float,
               aspect_ratio: str, cfg: dict, fg_aspect: list[int] | None = None) -> Window:
    """Window of one slot under the plan layout. The zoom is limited by the source resolution."""
    cw, ch = canvas
    sw, sh = src
    energy = center_prior(energy, cfg.get("center_prior_sigma"))
    if layout == "stacked":
        fa = fg_aspect or cfg["stacked"][aspect_ratio]["fg_aspects"][0]
        fg_h = cw * fa[1] / fa[0]
        share = (fa[0] / fa[1]) / (sw / sh)
        out_h = fg_h
    elif layout == "pillar":  # full canvas height, the foreground aspect
        fa = fg_aspect or cfg["pillar"][aspect_ratio]["fg_aspects"][0]
        share = (fa[0] / fa[1]) / (sw / sh)
        out_h = ch
    else:
        share = cover_aspect_share(cw, ch, sw, sh)
        out_h = ch
    h_max = min(1.0, 1.0 / share) if share > 1 else 1.0  # landscape window wider than the source: limit by width
    h_min = max(min(h_max, out_h * cfg["min_source_px_per_output_px"] / sh), cfg["min_window_share"])
    if layout == "full_bleed" and share >= 1.0 - 1e-9:  # landscape canvas: punch-in only up to max_zoom_full_bleed
        h_min = max(h_min, h_max / cfg["max_zoom_full_bleed"])
    h_min = min(h_min, h_max)
    return fit_window(energy, share, h_min, h_max, cfg["content_quantile"], cfg["content_margin"], anchor_x,
                      cfg["max_pan_from_anchor"])


def full_bleed_retained(energy: np.ndarray, canvas: tuple[int, int], src: tuple[int, int], anchor_x: float,
                        cfg: dict) -> float:
    """Content kept by the plain full-height crop (no zoom): the layout decision input."""
    share = cover_aspect_share(canvas[0], canvas[1], src[0], src[1])
    energy = center_prior(energy, cfg.get("center_prior_sigma"))
    return best_window(energy, share, 1.0, 1.0, 1.0, anchor_x, cfg["max_pan_from_anchor"]).retained
