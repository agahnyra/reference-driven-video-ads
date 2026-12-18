"""Per-slot framing (pure): how much of the vertical canvas a 16:9 shot fills (spec: F3x design §18).

Four modes, decided per slot by code from the measured energy map (measure.py), the shot's observations (clutter)
and the edit profile's preference order; the model or the user may ask for a mode with the `framing` slot tool, and
code applies it only inside the same bounds:

* fill    — a window of the canvas aspect fills the whole canvas; may pan with the action (track);
* tall    — a tall foreground (2:3 … 1:1 at full width) over thin blurred bands; may track the action, or scan
            across a wide UI panel (UI-like shots only);
* split   — the whole frame at the top (overview) and a close-up of the content below (detail), UI-like shots;
* stacked — the original layout: one small foreground for the whole plan (fallback; the classic profile).

Every candidate is measured by its *visible content*: the share of the centre-weighted content energy that is
inside the window and is hidden neither by the platform's bottom overlay (`cover_bottom`: captions and buttons) nor
by the slot's own headline when it sits over the picture. The vertical position of a tall foreground is chosen
the same way, so a headline gets a free band above the picture when that hides less of the game (its titles and
UI text are edges in the energy map). Windows are shares of the source frame (reframe.Window).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from app.p5_render.reframe import Window, best_window, center_prior, content_box, fit_window

MODES = ("fill", "tall", "split", "stacked")
FULL = Window(0.0, 0.0, 1.0, 1.0, 1.0)


@dataclass
class Placement:
    mode: str
    window: Window  # the picture window (split: the detail window)
    fg: tuple[int, int] | None  # (top, height) of the window picture on the canvas; None = the whole canvas
    aspect: list[int] | None = None  # foreground aspect (tall, stacked)
    pan: list[tuple[float, float]] = field(default_factory=list)  # (share of the slot, x0 share) keyframes
    pan_kind: str | None = None  # track | scan
    overview_h: int | None = None  # split: overview height at the top of the canvas
    visible: float = 0.0
    reason: str = ""
    candidates: dict = field(default_factory=dict)  # trace of the other modes
    overview_top: int = 0  # split: canvas row of the overview (> 0 under a header lane)

    def as_dict(self) -> dict:
        return {"mode": self.mode, "window": self.window.as_dict(), "foreground_px": list(self.fg) if self.fg else None,
                "aspect": self.aspect, "pan": [[round(a, 3), round(b, 4)] for a, b in self.pan],
                "pan_kind": self.pan_kind, "overview_px": self.overview_h,
                **({"overview_top_px": self.overview_top} if self.overview_top else {}),
                "visible": round(self.visible, 3),
                "reason": self.reason, "candidates": self.candidates}


@dataclass(frozen=True)
class Cover:
    """What hides the picture on the canvas: the platform overlay below `line` and the headline box (canvas px)."""
    W: int
    H: int
    line: float
    text: tuple[float, float, float, float] | None = None  # x0, y0, x1, y1


def shown(e: np.ndarray, win: Window, top: float, height: float, cv: Cover) -> np.ndarray:
    """Boolean mask over the energy map: cells inside the window that land on a visible canvas point."""
    rows, cols = e.shape
    ry = (np.arange(rows) + 0.5) / rows
    rx = (np.arange(cols) + 0.5) / cols
    inside = ((ry >= win.y0) & (ry < win.y0 + win.h))[:, None] & ((rx >= win.x0) & (rx < win.x0 + win.w))[None, :]
    cy = top + (ry - win.y0) / win.h * height
    cx = (rx - win.x0) / win.w * cv.W
    ok = np.broadcast_to((cy < cv.line)[:, None], inside.shape).copy()
    if cv.text is not None:
        x0, y0, x1, y1 = cv.text
        ok &= ~(((cy >= y0) & (cy < y1))[:, None] & ((cx >= x0) & (cx < x1))[None, :])
    return inside & ok


def _share(e: np.ndarray, mask: np.ndarray) -> float:
    return float(e[mask].sum() / (e.sum() or 1.0))


def visible(e: np.ndarray, win: Window, top: float, height: float, cv: Cover) -> float:
    return _share(e, shown(e, win, top, height, cv))


def text_hidden(e_raw: np.ndarray, win: Window, top: float, height: float, cv: Cover) -> float:
    """Share of the raw content energy (game titles and UI text are strong edges) under the headline box."""
    if cv.text is None:
        return 0.0
    hidden = shown(e_raw, win, top, height, Cover(cv.W, cv.H, cv.H + 1, None)) & ~shown(e_raw, win, top, height,
                                                                                          Cover(cv.W, cv.H, cv.H + 1,
                                                                                                cv.text))
    return _share(e_raw, hidden)


def on_overview(text_box: tuple[float, float, float, float] | None, ov: int, top: int = 0) -> float:
    """Share of the headline box's height that lies on a split overview of height `ov` from canvas row `top`."""
    if text_box is None or text_box[3] <= text_box[1]:
        return 0.0
    return max(0.0, min(text_box[3], top + ov) - max(text_box[1], top)) / (text_box[3] - text_box[1])


def _slide(win: Window, x0: float) -> Window:
    return Window(min(max(x0, 0.0), 1.0 - win.w), win.y0, win.w, win.h, win.retained)


def track_path(chunks: list[np.ndarray], base: Window, share: float, anchor_x: float, cfg: dict, rcfg: dict,
               length: float) -> list[tuple[float, float]]:
    """Pan keyframes that follow the action: per time chunk, the window of the same size centred on that chunk's
    content, speed-limited (max_speed, source widths per second); empty when the action stays put (min_shift)."""
    if len(chunks) < 2:
        return []
    xs = []
    for ce in chunks:
        w = best_window(center_prior(ce, rcfg.get("center_prior_sigma")), share, base.h, base.h, 1.0, anchor_x,
                        rcfg["max_pan_from_anchor"])
        xs.append(min(max(w.x0, 0.0), 1.0 - base.w))
    if max(xs) - min(xs) < cfg["min_shift"]:
        return []
    n = len(xs)
    ts = [(k + 0.5) / n for k in range(n)]
    lim = cfg["max_speed"] * length  # largest x change over the whole slot
    out = [xs[0]]
    for k in range(1, n):
        step = lim * (ts[k] - ts[k - 1])
        out.append(out[-1] + max(-step, min(step, xs[k] - out[-1])))
    if max(out) - min(out) < cfg["min_shift"]:
        return []
    return [(round(t, 4), round(x, 4)) for t, x in zip(ts, out, strict=True)]


def scan_path(e: np.ndarray, base: Window, cfg: dict, quantile: float, length: float, direction: str | None
              ) -> list[tuple[float, float]]:
    """Pan across a content panel wider than the window (a UI screen), edge to edge of the content box, within
    max_speed and scan_max; the shot's observed direction picks the side to start from."""
    if length < cfg["scan_min_sec"]:
        return []
    bx0, bx1, _, _ = content_box(e, quantile)
    span = min((bx1 - bx0) - base.w, cfg["scan_max"], cfg["max_speed"] * length)
    if span < cfg["min_shift"]:
        return []
    c = (bx0 + bx1) / 2
    a = min(max(c - base.w / 2 - span / 2, 0.0), 1.0 - base.w)
    b = min(max(c - base.w / 2 + span / 2, 0.0), 1.0 - base.w)
    if direction == "left":
        a, b = b, a
    lead = cfg["scan_hold_share"]
    return [(lead, round(a, 4)), (1 - lead, round(b, 4))]


def _path_visible(e: np.ndarray, chunks: list[np.ndarray], win: Window, pan: list, kind: str | None, top: float,
                  height: float, cv: Cover) -> float:
    if not pan:
        return visible(e, win, top, height, cv)
    if kind == "scan":  # everything the scan passes is shown at some point
        m = np.zeros(e.shape, bool)
        for k in range(9):
            x = pan[0][1] + (pan[-1][1] - pan[0][1]) * k / 8
            m |= shown(e, _slide(win, x), top, height, cv)
        return _share(e, m)
    return float(np.mean([visible(ce, _slide(win, x), top, height, cv)
                          for ce, (_, x) in zip(chunks, pan, strict=True)]))


def choose(e_raw: np.ndarray, chunks_raw: list[np.ndarray], src: tuple[int, int], canvas: tuple[int, int],
           aspect_ratio: str, cfg: dict, rcfg: dict, *, prefer: list[str], role: str, clutter: bool,
           static_share: float, length: float, anchor_x: float, direction: str | None,
           text_box: tuple[float, float, float, float] | None = None, forced: str | None = None,
           pan_mode: str = "auto", stacked: Placement | None = None, lane: int | None = None,
           fixed: tuple[list[int], int] | None = None) -> Placement:
    """Framing of one slot: the first mode in the profile's preference order that keeps enough visible content;
    a requested mode (`forced`) is used when it keeps at least force_min_visible, else the automatic choice.

    `fixed` = (aspect, top): the creative's one picture area (consistent_rect). The slot is
    framed into that rect only (its window and a steady pan inside the rect); no per-slot mode, height or position.

    `lane` (canvas px): a header lane above the picture for the progress bar; every picture starts
    at or below it, so fill (the whole canvas) is not possible, a tall foreground must fit below it and a split moves
    down by it. The stacked placement passed in already starts below it (build_job)."""
    W, H = canvas
    sw, sh = src
    fcfg = cfg["formats"].get(aspect_ratio)
    if fcfg is None:  # a landscape canvas keeps the full-bleed rule
        return stacked if stacked is not None else Placement("fill", FULL, None)
    sig, q, pcfg = rcfg.get("center_prior_sigma"), rcfg["content_quantile"], cfg["pan"]
    e = center_prior(e_raw, sig)
    chunks = [center_prior(c, sig) for c in chunks_raw]
    ui_like = clutter or static_share >= fcfg["split_min_static_share"]
    line = (1 - fcfg["cover_bottom"]) * H
    over = Cover(W, H, line, text_box)  # headline over the picture
    clear = Cover(W, H, line, None)
    gap = fcfg["band_min_share"] * H
    tmax = fcfg["text_max_hidden"]

    def best_pan(win: Window, share: float, top: float, height: float, cv: Cover, allow_scan: bool):
        best = ([], None, visible(e, win, top, height, cv))
        if pan_mode == "none":
            return best
        tr = track_path(chunks_raw, win, share, anchor_x, pcfg, rcfg, length)
        if tr:
            v = _path_visible(e, chunks, win, tr, "track", top, height, cv)
            if v > best[2] + 1e-9:
                best = (tr, "track", v)
        if allow_scan:
            sc = scan_path(e, win, pcfg, q, length, direction)
            if sc:
                v = _path_visible(e, chunks, win, sc, "scan", top, height, cv)
                if v > best[2] + pcfg["scan_min_gain"]:
                    best = (sc, "scan", v)
        return best

    if fixed is not None:
        a, top = fixed
        fh = rect_height(a, W, H)
        share = (a[0] / a[1]) / (sw / sh)
        hs = min(1.0, 1.0 / share)
        win = best_window(e, share, hs, hs, 1.0, anchor_x, rcfg["max_pan_from_anchor"])
        cv = clear if text_box is None or top >= text_box[3] else over
        pan, kind, v = best_pan(win, share, top, fh, cv, ui_like)
        mode = "fill" if fh >= H else "tall"
        p = Placement(mode, win, None if mode == "fill" else (int(top), fh), list(a), pan, kind, None, v,
                      f"consistent framing: {a[0]}:{a[1]} at y {int(top)}, height {fh} for every slot (§18.9)"
                      + (f", {kind}" if kind else ""))
        if forced:
            p.reason += f"; requested {forced} not applied: one picture area per video"
        return p

    cands: dict[str, Placement] = {}
    # fill: the canvas aspect at full source height (the headline, if any, lies over the picture)
    share = (W / H) / (sw / sh)
    win = best_window(e, share, 1.0, 1.0, 1.0, anchor_x, rcfg["max_pan_from_anchor"])
    pan, kind, v = best_pan(win, share, 0, H, over, False)
    need = fcfg["fill_min_visible_hook"] if role == "hook" else fcfg["fill_min_visible"]
    p = Placement("fill", win, None, None, pan, kind, None, v, f"visible {v:.2f} vs {need}")
    th_fill = max(text_hidden(e_raw, _slide(win, x), 0, H, over) for x in [win.x0] + [x for _, x in pan])
    if th_fill > tmax:
        p.reason += f"; the headline would cover {th_fill:.2f} of the game detail"
    if clutter:
        p.reason += "; cluttered frame: a full crop loses the context"
    if lane:
        p.reason += f"; header lane: the progress bar would lie over the picture (lane {lane}px)"
    cands["fill"] = p
    lo = float(lane or 0)

    # tall: the tallest listed aspect that keeps enough; its top is placed where the least content is hidden
    tried, tall_th = [], 0.0
    for a in fcfg["tall_aspects"]:
        fh = min(H, int(round(W * a[1] / a[0] / 2)) * 2)
        if fh > H - lo:  # does not fit under the header lane
            tried.append(f"{a[0]}:{a[1]} taller than the canvas below the header lane ({fh} > {H - lo:.0f})")
            continue
        share = (a[0] / a[1]) / (sw / sh)
        win = best_window(e, share, 1.0, 1.0, 1.0, anchor_x, rcfg["max_pan_from_anchor"])
        _, _, _, by1 = content_box(e, q)
        rel = min(1.0, max(0.0, (by1 - win.y0) / win.h))
        tops = {lo, float(H - fh), line - rel * fh, (H - fh) / 2}
        if text_box is not None:
            tops.add(text_box[3] + gap / 2)
        best, best_th = None, 0.0
        centre = (H - fh) / 2
        for top in sorted({float(int(round(min(max(t, lo), float(H - fh)) / 2)) * 2) for t in tops}):  # lo is even
            cv = clear if text_box is None or top >= text_box[3] else over
            pan, kind, v = best_pan(win, share, top, fh, cv, ui_like)
            th = max(text_hidden(e_raw, _slide(win, x), top, fh, cv) for x in [win.x0] + [x for _, x in pan])
            c = Placement("tall", win, (int(top), fh), list(a), pan, kind, None, v)
            key = (th <= tmax, round(v, 3), -abs(top - centre))  # headline rule, then content, then centred
            if best is None or key > (best_th <= tmax, round(best.visible, 3), -abs(best.fg[0] - centre)):
                best, best_th = c, th
        tried.append(f"{a[0]}:{a[1]} {best.visible:.2f}" + (f" (headline covers {best_th:.2f})"
                                                            if best_th > tmax else ""))
        if "tall" not in cands or (best_th <= tmax and best.visible >= fcfg["tall_min_visible"]):
            cands["tall"], tall_th = best, best_th
        if best.visible >= fcfg["tall_min_visible"] and best_th <= tmax:
            break
    t = cands.get("tall")
    if t is not None:
        t.reason = (f"{t.aspect[0]}:{t.aspect[1]} visible {t.visible:.2f} vs {fcfg['tall_min_visible']}"
                    + (f", {t.pan_kind}" if t.pan_kind else "")
                    + (", headline in the band" if text_box is not None and t.fg[0] >= text_box[3] else "")
                    + (f", below the header lane ({lane}px)" if lane else ""))

    # split: overview of the whole frame on top (below the header lane), close-up of the content below (UI-like shots)
    ov = int(round(W * sh / sw / 2)) * 2
    otop = int(lo)
    dh = H - otop - ov
    if dh > 0:
        dshare = (W / dh) / (sw / sh)
        h_min = max(fcfg["detail_min_window_share"], dh * rcfg["min_source_px_per_output_px"] / sh)
        dwin = fit_window(e, dshare, min(h_min, 1.0), 1.0, q, rcfg["content_margin"], anchor_x,
                          rcfg["max_pan_from_anchor"])
        dmask = shown(e, dwin, otop + ov, dh, over)
        dv = _share(e, dmask)
        v = _share(e, dmask | shown(e, FULL, otop, ov, over))
        p = Placement("split", dwin, None, None, [], None, ov, v, overview_top=otop)
        if not ui_like:
            p.reason = f"moving gameplay (static share {static_share:.2f}): the overview would repeat the action"
        elif dv < fcfg["split_min_detail_visible"]:
            p.reason = f"the close-up shows {dv:.2f} < {fcfg['split_min_detail_visible']} of the content"
        elif dwin.w * dwin.h > cfg["split_max_detail_area"] and not (
                on_overview(text_box, ov, otop) >= cfg["split_repeat_text_on_overview"]
                or static_share >= cfg["split_repeat_min_static_share"]):
            # a full-height strip repeats the overview; it does not read as a duplicate when the headline
            # covers the overview (the top band is the text's backdrop) or on a still panel (the close-up magnifies
            # its text)
            p.reason = (f"the close-up would repeat the overview (window {dwin.w * dwin.h:.2f} of the frame > "
                        f"{cfg['split_max_detail_area']})")
        else:
            p.reason = f"UI screen: whole frame on top, close-up below (close-up {dv:.2f})"
        cands["split"] = p
    if stacked is not None:
        stacked.visible = visible(e, stacked.window, stacked.fg[0], stacked.fg[1], clear) if stacked.fg else \
            visible(e, stacked.window, 0, H, over)
        cands["stacked"] = stacked

    def ok(m: str) -> bool:
        p = cands.get(m)
        if p is None:
            return False
        if m == "fill":
            return p.visible >= need and not clutter and th_fill <= tmax
        if m == "tall":
            return p.visible >= fcfg["tall_min_visible"] and tall_th <= tmax
        if m == "split":
            return ui_like and p.reason.startswith("UI screen")
        return True

    trace = {m: round(p.visible, 3) for m, p in cands.items()}
    trace["tall_tried"] = tried
    trace |= {f"{m}_why": p.reason for m, p in cands.items()}
    # header lane: a picture that would start above the lane is not a candidate (fill: the whole canvas)
    out = [m for m, p in cands.items() if lane and (p.fg[0] if p.fg else p.overview_top if p.overview_h else 0) < lane]
    for m in out:
        del cands[m]
    if out:
        trace["header_lane"] = {"lane_px": lane, "not_possible": out}
    if forced in MODES:
        p = cands.get(forced)
        if p is not None and p.visible >= fcfg["force_min_visible"]:
            p.reason = f"requested; {p.reason}"
            p.candidates = trace
            return p
        trace["forced_dropped"] = (f"{forced} keeps {p.visible:.2f} < {fcfg['force_min_visible']}"
                                   if p is not None else
                                   f"{forced} would lie under the header lane's progress bar" if forced in out else
                                   f"{forced} not possible here")
    first = next((m for m in prefer if ok(m)), None)
    wp = cfg["wide_panel"]
    if first == "tall" and ui_like and cands["tall"].pan_kind == "scan" and static_share >= wp["min_static_share"]:
        # a UI or text panel wider than the tall window would be shown in pieces by the scan: the whole panel
        # (split overview, or the stacked picture) comes first when it keeps enough content
        alt = next((m for m in wp["prefer"] if m in prefer and ok(m) and cands[m].visible >= wp["min_visible"]),
                   None)
        trace["wide_panel"] = (f"tall needs a scan across the panel; {alt} shows it whole" if alt else
                               f"tall needs a scan; no whole-panel mode keeps {wp['min_visible']}")
        if alt:
            first = alt
            cands[alt].reason = f"wide UI panel, whole instead of a scan; {cands[alt].reason}"
    if first is not None:
        p = cands[first]
        p.candidates = trace
        return p
    p = cands.get("stacked") or cands["tall"]
    p.reason = f"fallback; {p.reason}"
    p.candidates = trace
    return p


def rect_height(aspect: list[int], W: int, H: int) -> int:
    """Canvas height of a full-width picture of the given aspect (even, at most H)."""
    return min(H, int(round(W * aspect[1] / aspect[0] / 2)) * 2)


def source_fills(srcs: list[tuple[int, int]], canvas: tuple[int, int], first: list[int], cfg: dict | None,
                 max_upscale: float | None) -> str | None:
    """Why the picture should fill the canvas, or None.

    It fills when every source is at least as tall as the canvas (aspect w/h ≤ canvas w/h × (1 + aspect_tolerance))
    and the tallest candidate is the canvas aspect: a portrait phone clip framed in a 16:9 band (608 of 1920 px)
    only throws its height away. Not when filling would enlarge a source beyond max_full_bleed_upscale."""
    W, H = canvas
    if not cfg or not cfg.get("enabled") or not srcs or abs(first[0] / first[1] - W / H) > 1e-3:
        return None
    if any(sw / sh > W / H * (1 + cfg["aspect_tolerance"]) for sw, sh in srcs):
        return None
    up = max(max(W / sw, H / sh) for sw, sh in srcs)
    if max_upscale is not None and up > max_upscale + 1e-9:
        return None
    return (f"every source is at least as tall as the canvas ({first[0]}:{first[1]}, enlarged at most x{up:.3f}): "
            "the picture fills the canvas (§33)")


def consistent_rect(maps: list[np.ndarray], srcs: list[tuple[int, int]], text_boxes: list, anchors: list[float],
                    canvas: tuple[int, int], aspect_ratio: str, cfg: dict, rcfg: dict,
                    panels: list[bool] | None = None) -> tuple[list[int], int, dict]:
    """One picture area for every slot of a creative: the area the picture covers does not change between slots.

    Candidates (framing.consistent.candidates, tallest first) are full-width rects of a fixed aspect, centred
    vertically. Each is measured on every slot as in choose (the centre-weighted content inside the best window of
    that aspect, above the bottom overlay line and not under the slot's headline); the first whose mean visible
    share >= tall_min_visible and whose weakest slot >= force_min_visible is used, else the last (the widest: the
    most of every frame). Returns (aspect, top, trace).

    `panels` (edit_tools consistent.exclude_ui_panels): slots whose clip is a UI or text
    panel (rules.is_ui_panel) do not drive the choice; the rect is chosen on the gameplay slots only (on all slots
    when every slot is a panel). A panel slot is then cropped into that rect like any slot (choose with `fixed`);
    the trace records, per panel slot, what the crop keeps and what a whole-frame letterbox in the rect would give
    (its height and scale), for R8."""
    W, H = canvas
    fcfg = cfg["formats"][aspect_ratio]
    ccfg = cfg["consistent"]
    every = [maps, srcs, text_boxes, anchors]
    skip = [i for i, p in enumerate(panels or []) if p] if ccfg.get("exclude_ui_panels") else []
    if skip and len(skip) < len(maps):
        maps, srcs, text_boxes, anchors = ([x for i, x in enumerate(v) if i not in skip] for v in every)
    else:
        skip = []
    line = (1 - fcfg["cover_bottom"]) * H
    sig = rcfg.get("center_prior_sigma")
    es = [center_prior(m, sig) for m in maps]
    tried = []
    cands = ccfg["candidates"][aspect_ratio]
    fill = source_fills(srcs, (W, H), cands[0], ccfg.get("source_fills"), rcfg.get("max_full_bleed_upscale"))
    if fill is not None:  # a source as tall as the canvas fills it; a band would only shrink it
        a = list(cands[0])
        trace = {"aspect": a, "foreground_px": [0, H], "why": fill, "tried": [], "source_fills": True}
        if skip:
            trace["ui_panel_slots"] = {"excluded": skip, "fit": ccfg["panel_fit"],
                                       "slots": [_panel_fit(every, i, a, 0, H, W, H, line, rcfg) for i in skip]}
        return a, 0, trace
    for k, a in enumerate(cands):
        fh = rect_height(a, W, H)
        top = int(round((H - fh) / 4)) * 2 if ccfg["position"] == "center" else 0
        vs = []
        for e, (sw, sh), tb, ax in zip(es, srcs, text_boxes, anchors, strict=True):
            share = (a[0] / a[1]) / (sw / sh)
            hs = min(1.0, 1.0 / share)
            win = best_window(e, share, hs, hs, 1.0, ax, rcfg["max_pan_from_anchor"])
            vs.append(visible(e, win, top, fh, Cover(W, H, line, tb if tb is not None and top < tb[3] else None)))
        mean, low = float(np.mean(vs)), float(min(vs))
        tried.append({"aspect": list(a), "foreground_px": [top, fh], "mean_visible": round(mean, 3),
                      "min_visible": round(low, 3)})
        if (mean >= fcfg["tall_min_visible"] and low >= fcfg["force_min_visible"]) or k == len(cands) - 1:
            why = (f"{a[0]}:{a[1]} keeps mean {mean:.2f} >= {fcfg['tall_min_visible']} and every slot >= "
                   f"{fcfg['force_min_visible']}" if mean >= fcfg["tall_min_visible"]
                   and low >= fcfg["force_min_visible"] else f"{a[0]}:{a[1]}: the widest candidate (fallback)")
            trace = {"aspect": list(a), "foreground_px": [top, fh], "why": why, "tried": tried}
            if skip:
                trace["ui_panel_slots"] = {"excluded": skip, "fit": ccfg["panel_fit"],
                                           "slots": [_panel_fit(every, i, a, top, fh, W, H, line, rcfg) for i in skip]}
            return list(a), top, trace
    raise ValueError("framing.consistent.candidates is empty")  # pragma: no cover


def _panel_fit(every: list, i: int, a: list[int], top: int, fh: int, W: int, H: int, line: float, rcfg: dict
               ) -> dict:
    """R8 record of a UI panel slot in the creative's rect: the share of its content the crop keeps and the scale of
    the source on the canvas, against a whole-frame letterbox centred in the rect."""
    e = center_prior(every[0][i], rcfg.get("center_prior_sigma"))
    sw, sh = every[1][i]
    tb = every[2][i]
    share = (a[0] / a[1]) / (sw / sh)
    hs = min(1.0, 1.0 / share)
    win = best_window(e, share, hs, hs, 1.0, every[3][i], rcfg["max_pan_from_anchor"])
    lh = min(fh, int(round(W * sh / sw / 2)) * 2)
    lt = top + (fh - lh) // 2
    cv = Cover(W, H, line, tb if tb is not None and top < tb[3] else None)
    return {"slot": i, "crop_visible": round(visible(e, win, top, fh, cv), 3), "crop_scale": round(fh / (sh * hs), 3),
            "letterbox_px": [lt, lh], "letterbox_visible": round(visible(e, FULL, lt, lh, cv), 3),
            "letterbox_scale": round(lh / sh, 3)}


def _bg_luma(lmap: np.ndarray, bg: Window, fg: tuple[int, int], H: int) -> float | None:
    """Mean source luma of the darker background band the canvas shows (above or below the foreground; bg spans
    the canvas). Each band is judged on its own: a lit band above must not hide a black band below."""
    rows, cols = lmap.shape
    ry = (np.arange(rows) + 0.5) / rows
    rx = (np.arange(cols) + 0.5) / cols
    cy = (ry - bg.y0) / bg.h * H
    cols_in = ((rx >= bg.x0) & (rx < bg.x0 + bg.w))[None, :]
    bands = [(cy >= 0) & (cy < fg[0]), (cy >= fg[0] + fg[1]) & (cy < H)]
    means = [float(lmap[b[:, None] & cols_in].mean()) for b in bands if (b[:, None] & cols_in).any()]
    return min(means) if means else None


def backdrop(lmaps: list[np.ndarray], e: np.ndarray, bg: Window, win: Window, fg: tuple[int, int], H: int,
             darken: float, cfg: dict, quantile: float) -> tuple[Window, list[float], dict]:
    """Brightness floor of the blurred background around a tall or stacked picture. In every
    sampled frame the darker shown background band, after the backdrop's darkening, should keep at least `ratio` x
    that frame's picture luma (and `min_luma`, never more than `max_ratio` x the picture). A dim source otherwise
    leaves most of the 9:16 frame near black, often the game's own black void around the board, which no gamma can
    lift: when the full-height background falls short over the slot, the blur is taken from the content box
    (height share >= zoom_min_h) if that lowers the shortfall by zoom_min_gain; what is still missing is lifted per
    frame by an eq gamma <= gamma_max (1 where the background is lit, so a short dark moment does not brighten the
    rest of the slot). lmaps: luma maps per sampled frame (measure.luma_frames); e: energy map; bg, win: shares of
    the source frame. Returns the background window, one gamma per frame and the report trace."""
    if not lmaps:
        return bg, [], {}
    rows, cols = lmaps[0].shape
    ry = (np.arange(rows) + 0.5) / rows
    rx = (np.arange(cols) + 0.5) / cols
    m_fg = ((ry >= win.y0) & (ry < win.y0 + win.h))[:, None] & ((rx >= win.x0) & (rx < win.x0 + win.w))[None, :]
    if not m_fg.any() or _bg_luma(lmaps[0], bg, fg, H) is None:
        return bg, [1.0] * len(lmaps), {}
    targets = [min(cfg["max_ratio"] * f, max(cfg["min_luma"], cfg["ratio"] * f))
               for f in (float(lm[m_fg].mean()) for lm in lmaps)]

    def series(w: Window) -> list[float]:
        return [(_bg_luma(lm, w, fg, H) or 0.0) * darken for lm in lmaps]

    def short(bl: list[float]) -> float:
        return float(np.mean([max(0.0, t - b) for t, b in zip(targets, bl, strict=True)]))

    full = series(bg)
    out, bl, how = bg, full, "full height"
    if short(full) > 0:
        x0, x1, y0, y1 = content_box(e, quantile)
        zh = min(1.0, max(cfg["zoom_min_h"], y1 - y0))
        zw = min(1.0, bg.w * zh)
        zx = min(max((x0 + x1) / 2 - zw / 2, 0.0), 1.0 - zw)
        zy = min(max((y0 + y1) / 2 - zh / 2, 0.0), 1.0 - zh)
        zoom = Window(zx, zy, zw, zh, 0.0)
        zs = series(zoom)
        if short(zs) < short(full) - cfg["zoom_min_gain"]:
            out, bl, how = zoom, zs, "content box"
    gammas = [round(min(cfg["gamma_max"], math.log(b) / math.log(t)), 3) if 0.0 < b < t < 1.0 else 1.0
              for b, t in zip(bl, targets, strict=True)]
    return out, gammas, {"background": how, "background_luma_full": [round(min(full), 3), round(max(full), 3)],
                         "background_luma": [round(min(bl), 3), round(max(bl), 3)],
                         "target": [round(min(targets), 3), round(max(targets), 3)],
                         "gamma": [min(gammas), max(gammas)],
                         "lifted_share": round(sum(g > 1.0 for g in gammas) / len(gammas), 3)}


def gamma_expr(points: list[tuple[float, float]]) -> float | str:
    """eq gamma over the segment's local time: linear between (t, gamma) points, held outside; a constant when
    every point is the same."""
    pts = [p for k, p in enumerate(points) if k in (0, len(points) - 1) or p[1] != points[k - 1][1]
           or p[1] != points[k + 1][1]]
    if not pts or all(g == pts[0][1] for _, g in pts):
        return pts[0][1] if pts else 1.0
    expr = f"{pts[-1][1]:.3f}"
    for (ta, ga), (tb, gb) in reversed(list(zip(pts, pts[1:], strict=False))):
        expr = f"if(lt(t,{tb:.3f}),{ga:.3f}+({gb - ga:.3f})*(t-{ta:.3f})/{max(tb - ta, 1e-3):.3f},{expr})"
    return f"if(lt(t,{pts[0][0]:.3f}),{pts[0][1]:.3f},{expr})"


def crop_x_expr(pan: list[tuple[float, float]], sw: int, cw: int, t0: float, length: float) -> str | None:
    """ffmpeg crop x as a function of the segment's local time t (handles included): eased between keyframes,
    held before the first and after the last. Keyframe times are shares of the slot starting at t0."""
    if not pan:
        return None
    pts = [(t0 + a * length, min(max(0.0, x * sw), sw - cw)) for a, x in pan]
    expr = f"{pts[-1][1]:.1f}"
    for (ta, xa), (tb, xb) in reversed(list(zip(pts, pts[1:], strict=False))):
        d = max(tb - ta, 1e-3)
        u = f"(t-{ta:.3f})/{d:.3f}"
        expr = f"if(lt(t,{tb:.3f}),{xa:.1f}+({xb - xa:.1f})*(3*pow({u},2)-2*pow({u},3)),{expr})"
    return f"if(lt(t,{pts[0][0]:.3f}),{pts[0][1]:.1f},{expr})"


def chunk_count(length: float, cfg: dict) -> int:
    return max(1, min(cfg["max_chunks"], int(math.ceil(length / cfg["chunk_sec"]))))
