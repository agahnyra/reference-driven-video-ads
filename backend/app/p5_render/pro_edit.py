"""Professional accents decided by code (PQ-6, PQ-12; spec: F3x design §18.12–§18.13).

- the action of a slot: its peak moment and centre, from the analysis trace (CLIP.analysis_meta["measures"])
  when present, else from the frame-difference measure in measure.motion_window;
- the climax emphasis: punch-in + impact at the action peak, moved onto the nearest music beat (±1 frame);
- digital close-ups: an action-centred crop of the 4K source inside the same picture area, never upscaled past
  the source-pixel floor, alternating wide and close slots.

Pure functions; build_job applies them and records every decision (R8).
"""
from __future__ import annotations

import math

import numpy as np

from app.p5_render.reframe import Window


def _smooth(x: list[float], k: int) -> np.ndarray:
    a = np.asarray(x, np.float64)
    if k <= 1 or a.size < k:
        return a
    return np.convolve(a, np.ones(k) / k, mode="same")


def action_trace(measures: dict | None, clip_start: float, in_point: float, length: float) -> dict | None:
    """The analysis action trace of a clip (CLIP.analysis_meta["measures"], times from the clip start) in the
    slot's source seconds: the strongest of `action_peaks` inside the slot (none for a still clip) and the centres
    of the moving 0.5 s windows (window centre; still and camera-only windows have no centre)."""
    m = measures or {}
    if not m.get("action_peaks") and m.get("action_peak_sec") is None and not m.get("action_centroid"):
        return None
    lo, hi = in_point, in_point + length
    peaks = [] if m.get("action_peak_is_still") else (
        m.get("action_peaks") or ([{"t": m["action_peak_sec"], "value": m.get("action_peak_value") or 0.0}]
                                  if m.get("action_peak_sec") is not None else []))
    inside = [p for p in peaks if lo <= clip_start + float(p["t"]) <= hi]
    best = max(inside, key=lambda p: float(p.get("value") or 0.0)) if inside else None
    ac = m.get("action_centroid") or {}
    half = float(ac.get("step_sec") or 0.5) / 2
    cents = [[clip_start + float(w["t"]) + half, float(w["x"]), float(w["y"])] for w in ac.get("windows") or []
             if w.get("x") is not None and w.get("y") is not None and not w.get("camera_only")]
    return {"peak_sec": None if best is None else clip_start + float(best["t"]), "centroid": cents}


def slot_action(action: dict | None, motion: dict, in_point: float, length: float, cfg: dict) -> dict:
    """Peak (slot seconds) and centre (share of the source frame) of a slot's action. The analysis trace wins when
    its peak lies inside the slot; else the largest smoothed frame difference. The centre is the mean action centre
    within `centroid_window_sec` of the peak (the analysis samples, else the difference centroids weighted by the
    difference)."""
    a = action or {}
    pk, cents = a.get("peak_sec"), a.get("centroid") or []
    fps = float(motion.get("fps") or 1.0)
    diffs = motion.get("diffs") or []
    if pk is not None and in_point <= float(pk) <= in_point + length:
        peak, src = float(pk) - in_point, "analysis (CLIP.analysis_meta.measures, WP-S)"
    elif diffs:
        k = int(np.argmax(_smooth(diffs, cfg["smooth_steps"])))
        peak, src = min(length, (k + 1) / fps), "frame difference (render measure)"
    else:
        peak, src = length / 2, "slot middle (no motion measured)"
    win = cfg["centroid_window_sec"]
    near = [(x, y) for t, x, y in cents if abs((float(t) - in_point) - peak) <= win]
    if near:
        cx, cy = float(np.mean([p[0] for p in near])), float(np.mean([p[1] for p in near]))
    else:
        steps = [(c, d) for k, (c, d) in enumerate(zip(motion.get("centroids") or [], diffs, strict=False))
                 if abs((k + 1) / fps - peak) <= win and d > 0]
        if steps:
            w = np.array([d for _, d in steps])
            cx = float(np.dot([c[0] for c, _ in steps], w) / w.sum())
            cy = float(np.dot([c[1] for c, _ in steps], w) / w.sum())
        else:
            g = np.asarray(motion.get("grid") or [[1.0]], np.float64)
            tot = g.sum() or 1.0
            cx = float((g.sum(0) * (np.arange(g.shape[1]) + 0.5) / g.shape[1]).sum() / tot)
            cy = float((g.sum(1) * (np.arange(g.shape[0]) + 0.5) / g.shape[0]).sum() / tot)
    return {"peak": round(peak, 3), "centroid": [round(cx, 4), round(cy, 4)], "source": src}


def motion_peak_moments(acts: dict[int, dict], starts: list[float], lengths: list[float], fps: int,
                        cfg: dict) -> list[dict]:
    """The output moment of each given slot's measured motion peak.

    `acts` maps slot → slot_action result; the caller leaves out slots already marked by the climax accent, an
    action punch or a tactile sound. The moment sits on a frame, inside the slot's edge guards, and is never moved
    onto a beat because it marks what is seen. A slot without measured motion (source "slot middle") gets none."""
    out = []
    for k in sorted(acts):
        act = acts[k]
        if str(act.get("source", "")).startswith("slot middle"):
            continue
        mo = emphasis_moment(act["peak"], starts[k], lengths[k], [], fps, cfg)
        out.append({"slot": k, "t": mo["t"], "peak": mo["peak"], "peak_source": act["source"]})
    return out


def emphasis_moment(peak: float, out_start: float, length: float, beats: list[float], fps: int,
                    cfg: dict) -> dict:
    """Output moment of the climax emphasis: the music beat nearest the action peak within `snap_sec` (and inside
    the slot, `edge_guard_sec` after its start, `min_hold_sec` before its end), on a frame; without such a beat the
    peak itself. offset_frames = frames between the emphasis frame and the beat."""
    lo, hi = cfg["edge_guard_sec"], max(cfg["edge_guard_sec"], length - cfg["min_hold_sec"])
    p = out_start + min(max(peak, lo), hi)
    near = [b for b in beats if out_start + lo <= b <= out_start + hi and abs(b - p) <= cfg["snap_sec"]]
    beat = min(near, key=lambda b: abs(b - p)) if near else None
    t = round(round((beat if beat is not None else p) * fps) / fps, 3)
    return {"t": t, "t_slot": round(t - out_start, 3), "beat": None if beat is None else round(beat, 3),
            "offset_frames": None if beat is None else int(round((t - beat) * fps)),
            "peak": round(out_start + peak, 3), "why": "on the beat nearest the action peak" if beat is not None
            else f"no beat within {cfg['snap_sec']} s of the action peak: on the peak"}


def closeup_window(win: Window, centre: list[float], src_size: tuple[int, int], out_wh: tuple[int, int], cfg: dict,
                   dyn_zoom: float = 0.0) -> tuple[Window | None, dict]:
    """Action-centred crop inside the slot's window: zoom_target, at most zoom_max, and never below the source-pixel
    floor (crop pixels ≥ min_source_px_ratio × output pixels, counting any zoom the slot adds on top, `dyn_zoom`).
    When the floor allows less than zoom_min the crop uses what the floor allows, down to zoom_floor; below that no
    close-up (None)."""
    sw, sh = src_size
    W, fh = out_wh
    cap = min(win.w * sw / (cfg["min_source_px_ratio"] * W), win.h * sh / (cfg["min_source_px_ratio"] * fh))
    cap /= 1.0 + dyn_zoom
    z = min(cfg["zoom_target"], cfg["zoom_max"], cap)
    rec = {"zoom_cap_by_pixels": round(cap, 3), "zoom_target": cfg["zoom_target"]}
    if z < cfg["zoom_floor"]:
        return None, {**rec, "why": f"source pixels allow ×{cap:.2f} only (< zoom_floor ×{cfg['zoom_floor']})"}
    nw, nh = win.w / z, win.h / z
    cx = min(max(centre[0], win.x0 + nw / 2), win.x0 + win.w - nw / 2)
    cy = min(max(centre[1], win.y0 + nh / 2), win.y0 + win.h - nh / 2)
    out = Window(cx - nw / 2, cy - nh / 2, nw, nh, win.retained)
    ratio = min(nw * sw / W, nh * sh / fh) / (1.0 + dyn_zoom)
    return out, {**rec, "zoom": round(z, 3), "center": [round(cx, 4), round(cy, 4)],
                 "source_px_per_output_px": round(ratio, 3), "capped_by_pixels": z < cfg["zoom_min"] - 1e-9,
                 "window_before": win.as_dict()}


def _cells(g: np.ndarray, win: Window) -> np.ndarray:
    r, c = g.shape
    r0, r1 = int(win.y0 * r), max(int(win.y0 * r) + 1, int(math.ceil((win.y0 + win.h) * r)))
    c0, c1 = int(win.x0 * c), max(int(win.x0 * c) + 1, int(math.ceil((win.x0 + win.w) * c)))
    return g[r0:r1, c0:c1]


def motion_share(grid: list[list[float]], win: Window, within: Window | None = None) -> float:
    """Share of the frame difference inside the slot's shown window (`within`; the whole source frame when None)
    that falls inside a sub-window `win` (a close-up keeps the action when most of what the viewer saw moving is
    inside). Measured against the whole 16:9 source instead, a 3:4 slot whose action filled its own window could
    still score below the threshold and lose its close-up."""
    g = np.asarray(grid, np.float64)
    tot = _cells(g, within).sum() if within is not None else g.sum()
    if tot <= 0:
        return 0.0
    return round(float(min(1.0, _cells(g, win).sum() / tot)), 4)


def closeup_ramp_yield(open_slots: list[int], ramped: set[int] | frozenset[int], lengths: list[float]) -> int | None:
    """Free one speed-ramped slot for a close-up when every open slot has a ramp (edit_tools closeup.ramp_yield).

    `open_slots` are the slots every close-up rule except the retime leaves open (role, first/last, climax emphasis,
    UI panel, min_slot_sec, headline). When all of them are slots a speed ramp takes, the longest (the earliest on a
    tie) keeps its natural speed and is offered to the close-up; None when no slot is open or one is open without a
    ramp (the ramp is never moved to another slot)."""
    if not open_slots or any(k not in ramped for k in open_slots):
        return None
    return min(open_slots, key=lambda k: (-lengths[k], k))


def choose_closeups(cands: list[dict], n_slots: int, cfg: dict) -> list[int]:
    """Slots that become close-ups: eligible candidates ({index, eligible, score}) by score, never two adjacent
    slots (wide ↔ close alternation), at most max_share of the slots (at least one)."""
    limit = max(1, int(cfg["max_share"] * n_slots))
    out: list[int] = []
    for c in sorted((c for c in cands if c["eligible"]), key=lambda c: (-c["score"], c["index"])):
        if len(out) >= limit:
            break
        if all(abs(c["index"] - k) > 1 for k in out):
            out.append(c["index"])
    return sorted(out)


def source_time(core: list, t: float) -> float:
    """Slot-local source seconds shown at slot output time `t`, through the slot's retime pieces (effects.Piece;
    none = normal speed)."""
    if not core:
        return t
    acc = 0.0
    for p in core:
        if t <= acc + p.out_len + 1e-9:
            return p.a if p.factor == 0 else p.a + (t - acc) * p.factor
        acc += p.out_len
    return core[-1].b


def callout_anchor(measures: dict | None, clip_start: float, src: tuple[float, float], cfg: dict
                   ) -> tuple[dict | None, str]:
    """Where a feature callout points: the measured local-motion centroid from analysis, never a guess.

    Reads CLIP.analysis_meta.measures.action_centroid (camera motion removed; shares of the source frame). `src` is
    the callout's span in media seconds. The windows overlapping the span must all have a centre (no still or
    camera-only window), each with a spread up to max_spread, and the centre may drift at most max_drift over the
    span; the anchor is the centre at the span start. Returns (anchor, reason)."""
    ac = (measures or {}).get("action_centroid") or {}
    step = float(ac.get("step_sec") or 0.5)
    a, b = src
    wins = [w for w in ac.get("windows") or [] if clip_start + float(w["t"]) < b
            and clip_start + float(w["t"]) + step > a]
    if not wins:
        return None, "no measured motion centre at this moment (analysis action_centroid)"
    if any(w.get("x") is None or w.get("camera_only") for w in wins):
        return None, "the subject is still or only the camera moves: no measured centre to point at"
    spread = max(max(float(w["spread_x"]), float(w["spread_y"])) for w in wins)
    if spread > cfg["max_spread"]:
        return None, f"motion is spread over the frame (spread {spread:.3f} > {cfg['max_spread']}): no single subject"
    x0, y0 = float(wins[0]["x"]), float(wins[0]["y"])
    drift = max(math.hypot(float(w["x"]) - x0, float(w["y"]) - y0) for w in wins)
    if drift > cfg["max_drift"]:
        return None, f"the subject moves {drift:.3f} of the frame during the callout (> {cfg['max_drift']})"
    return {"x": x0, "y": y0, "spread": round(spread, 4), "drift": round(drift, 4),
            "t": round(clip_start + float(wins[0]["t"]), 3), "windows": len(wins)}, "measured motion centre"


def anchor_on_canvas(pt: tuple[float, float], framing: dict, pillar: tuple[int, int] | None, share: float,
                     canvas: tuple[int, int]) -> tuple[float, float] | None:
    """A point in source-frame shares on the canvas: through the slot's crop window (panned to `share` of the
    slot) and the picture area of its layout (full canvas, stacked foreground, split close-up or pillar). None when
    the crop leaves the point out of the picture."""
    W, H = canvas
    w = framing["window"]
    x0 = float(w["x0"])
    pan = framing.get("pan") or []
    if pan:
        pts = sorted((float(s), float(x)) for s, x in pan)
        if share <= pts[0][0]:
            x0 = pts[0][1]
        elif share >= pts[-1][0]:
            x0 = pts[-1][1]
        else:
            for (s1, v1), (s2, v2) in zip(pts, pts[1:], strict=False):
                if s1 <= share <= s2:
                    x0 = v1 + (v2 - v1) * (share - s1) / max(1e-9, s2 - s1)
                    break
    u, v = (pt[0] - x0) / float(w["w"]), (pt[1] - float(w["y0"])) / float(w["h"])
    if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        return None
    if framing.get("overview_px"):
        top = framing["overview_px"]
        return u * W, top + v * (H - top)
    if framing.get("foreground_px"):
        top, fh = framing["foreground_px"]
        return u * W, top + v * fh
    if pillar:
        return pillar[0] + u * pillar[1], v * H
    return u * W, v * H
