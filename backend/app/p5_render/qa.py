"""Video QA gate of a rendered creative: the PQ and N checks (spec: F3x-4 design §2).

Measures the rendered file with FFmpeg (frames, ebur128, silencedetect) and reads the edit report (R8) for what
cannot be seen. Every threshold is in config/settings/qa.json with its source. Code measures and
decides; no model call (the observed PQ-2, PQ-4 and PQ-10 questions belong to final_video_review).

Each check is {"pass": True | False | None, ...details}; None = not applicable or data missing, with a "why".
A PQ check that needs an edit-report field added in F3x-4 returns None with why = MISSING on an older report.

    python -m app.p5_render.qa <creative_id> [<creative_id> ...] [--out review/qa] [--hook-clip N]

writes <out>/c{id}_qa.json and <out>/c{id}_sheet.jpg per creative and, with several ids, <out>/set_qa.json
(PQ-14, and PQ-17 set variety with SET DELIVERABLE, app/p5_render/set_qa.py). Exit code 1 when any check fails.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

MISSING = "field missing (report older than F3x-4)"
LUMA709 = np.array([0.2126, 0.7152, 0.0722])
EPS = 1e-3  # float slack of times read from JSON (ms), not a rule
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


# ---------------------------------------------------------------------------------------------------------------
# check results
# ---------------------------------------------------------------------------------------------------------------
def ok(flag: bool, **details: Any) -> dict:
    return {"pass": bool(flag), **details}


def na(why: str, **details: Any) -> dict:
    """Not applicable (by design, or data that does not exist for this creative)."""
    return {"pass": None, "why": why, **details}


def missing(what: str, **details: Any) -> dict:
    """An F3x-4 report field is absent: the check cannot be judged on this (older) report."""
    return {"pass": None, "why": f"{MISSING}: {what}", "missing": True, **details}


def combine(parts: dict[str, dict], **details: Any) -> dict:
    """A check made of parts: False if any part fails; else None if a needed field is missing (marked missing, so the
    N-12 gate holds it); else True if any part passed; else None (every part not applicable)."""
    vals = [p["pass"] for p in parts.values()]
    if any(v is False for v in vals):
        res = False
    elif any(p["pass"] is None and p.get("missing") for p in parts.values()):
        res = None
        details = {**details, "missing": True}  # an unmeasured part keeps the check open for the gate
    elif any(v is True for v in vals):
        res = True
    else:
        res = None
    out: dict[str, Any] = {"pass": res, **details, "parts": parts}
    if res is None:
        out["why"] = "; ".join(f"{k}: {p.get('why')}" for k, p in parts.items() if p["pass"] is None)
    elif res is False:
        out["failed_parts"] = [k for k, p in parts.items() if p["pass"] is False]
    return out


def verdict(check: dict) -> str:
    return {True: "PASS", False: "FAIL", None: "N/A"}[check.get("pass")]


# ---------------------------------------------------------------------------------------------------------------
# pure measurement helpers
# ---------------------------------------------------------------------------------------------------------------
def aspect_label(width: int, height: int) -> str:
    g = math.gcd(int(width), int(height)) or 1
    return f"{width // g}:{height // g}"


def gray(rgb: np.ndarray) -> np.ndarray:
    """8-bit gray (Rec. 709 weights on the encoded values), float64."""
    return np.asarray(rgb, np.float64)[..., :3] @ LUMA709


def lum_map(rgb: np.ndarray) -> np.ndarray:
    """WCAG relative luminance (linearised sRGB) per pixel, 0..1."""
    x = np.asarray(rgb, np.float64)[..., :3] / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return lin @ LUMA709


def rel_lum(col: Iterable[float]) -> float:
    return float(lum_map(np.array([[list(col)[:3]]], np.float64))[0, 0])


def contrast_ratio(a: float, b: float) -> float:
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def frame_diffs(frames: np.ndarray) -> np.ndarray:
    """Mean absolute difference of consecutive frames (n, h, w) → (n-1,)."""
    f = np.asarray(frames, np.float64)
    if len(f) < 2:
        return np.zeros(0)
    return np.abs(np.diff(f, axis=0)).mean(axis=tuple(range(1, f.ndim)))


def steps_in(n_steps: int, fps: float, t0: float, t1: float, end_exclusive: bool = False) -> list[int]:
    """Diff steps whose both frames lie in the window; step k joins frames k and k+1. The window is [t0, t1], or
    [t0, t1) with end_exclusive (frames before a cut at t1, e.g. the end card start); ms slack on both ends."""
    def inside_end(t: float) -> bool:
        return t < t1 - EPS if end_exclusive else t <= t1 + EPS

    return [k for k in range(n_steps) if k / fps >= t0 - EPS and inside_end((k + 1) / fps)]


def still_runs(diffs: np.ndarray, fps: float, still_max: float, t0: float = 0.0,
               t1: float | None = None) -> list[list[float]]:
    """Runs of consecutive still steps (diff < still_max) on the frames in [t0, t1) (all steps when t1 is None), as
    [start, end] seconds."""
    ks = set(range(len(diffs))) if t1 is None else set(steps_in(len(diffs), fps, t0, t1, end_exclusive=True))
    runs, k0 = [], None
    for k in range(len(diffs) + 1):
        still = k in ks and diffs[k] < still_max
        if still and k0 is None:
            k0 = k
        elif not still and k0 is not None:
            runs.append([round(k0 / fps, 3), round(k / fps, 3)])
            k0 = None
    return runs


def motion_peak(diffs: np.ndarray, fps: float, t0: float, t1: float) -> tuple[float, float] | None:
    """(time, value) of the largest step on the frames in [t0, t1); time = the later frame of the step."""
    ks = steps_in(len(diffs), fps, t0, t1, end_exclusive=True)
    if not ks:
        return None
    k = max(ks, key=lambda i: diffs[i])
    return round((k + 1) / fps, 3), float(diffs[k])


def still_tail(diffs: np.ndarray, fps: float, t0: float, t1: float, still_max: float) -> float:
    """Seconds of still steps immediately before t1 (frames in [t0, t1))."""
    ks = steps_in(len(diffs), fps, t0, t1, end_exclusive=True)
    n = 0
    for k in reversed(ks):
        if diffs[k] >= still_max:
            break
        n += 1
    return round(n / fps, 3)


def mean_luma(rgb: np.ndarray) -> float:
    """Mean Rec. 709 luma of the encoded values, 0..1 (the render.measure luma convention)."""
    return float(gray(rgb).mean() / 255.0)


def edge_energy(g: np.ndarray) -> float:
    """Mean gradient magnitude of an 8-bit gray image (grey levels per pixel)."""
    g = np.asarray(g, np.float64)
    if g.shape[0] < 2 or g.shape[1] < 2:
        return 0.0
    gx = np.diff(g, axis=1)[:-1, :]
    gy = np.diff(g, axis=0)[:, :-1]
    return float(np.sqrt(gx * gx + gy * gy).mean())


def laplacian_var(g: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian of an 8-bit gray image (focus measure)."""
    g = np.asarray(g, np.float64)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4.0 * g[1:-1, 1:-1]
    return float(lap.var())


def rows_without(top: int, bottom: int, cut: list[tuple[int, int]]) -> np.ndarray:
    """Row indices of [top, bottom) not covered by any (y0, y1) range."""
    keep = np.ones(max(0, bottom - top), bool)
    for y0, y1 in cut:
        a, b = max(top, y0), min(bottom, y1)
        if b > a:
            keep[a - top:b - top] = False
    return np.arange(top, bottom)[keep]


def footage_rows(rect: tuple[int, int] | None, text_box: list[int] | None, src_h: int, proxy_h: int,
                 skip: int = 0, extra: list[tuple[int, int]] | None = None) -> np.ndarray:
    """Proxy rows of the picture rect that show footage only.

    Leaves out the slot's text layer rows, the `extra` row ranges (source px, e.g. the burned caption block) and the
    top `skip` bar rows, so motion measured there is footage, not a headline's entry or a caption's karaoke."""
    top, height = rect if rect else (0, src_h)
    k = proxy_h / src_h
    spans = ([(text_box[1], text_box[3])] if text_box else []) + list(extra or [])
    cut = [(int(math.floor(a * k)), int(math.ceil(b * k))) for a, b in spans]
    return rows_without(max(skip, int(math.floor(top * k))), int(math.ceil((top + height) * k)), cut)


def caption_block(rep: dict, max_lines: int) -> tuple[list[int], list[list[float]]] | None:
    """Rows [y0, y1] of the burned voiceover caption block and its phrase windows.

    The block is max_lines lines of the ASS size around the recorded centre. None without render-styled captions."""
    cap = ((rep.get("audio") or {}).get("mix") or {}).get("captions") or {}
    look = cap.get("look")
    if not cap.get("burned") or not look:
        return None
    half = look["ass_fontsize"] * max_lines / 2
    cy = look["center_px"][1]
    return [round(cy - half), round(cy + half)], [list(w) for w in look.get("phrase_windows") or []]


def caption_rows_in(block: tuple[list[int], list[list[float]]] | None, t0: float, t1: float) -> list[tuple[int, int]]:
    """The caption block rows when a caption phrase is shown in [t0, t1); none otherwise."""
    if block is None:
        return []
    rows, wins = block
    return [(rows[0], rows[1])] if any(a < t1 and b > t0 for a, b in wins) else []


def band_edge_steps(rgb: np.ndarray, top: int, height: int, rows: int) -> dict[str, float]:
    """Colour step across the picture's top and bottom edges: Euclidean distance of the mean RGB of `rows` rows just
    outside and just inside the edge. An edge with no band (picture flush with the canvas) is left out."""
    h = rgb.shape[0]
    f = np.asarray(rgb, np.float64)[..., :3]
    out: dict[str, float] = {}
    bottom = top + height
    if top >= rows and top + rows <= h:
        out["top"] = float(np.linalg.norm(f[top - rows:top].mean(axis=(0, 1)) - f[top:top + rows].mean(axis=(0, 1))))
    if bottom + rows <= h and bottom - rows >= 0:
        out["bottom"] = float(np.linalg.norm(f[bottom:bottom + rows].mean(axis=(0, 1))
                                             - f[bottom - rows:bottom].mean(axis=(0, 1))))
    return out


def bar_fill_edge(row: np.ndarray, color_rgb: Iterable[float], tol: float) -> int:
    """x of the first pixel of a bar row that is not the bar colour (row width when the whole row is filled)."""
    r = np.asarray(row, np.float64)[..., :3]
    is_fill = np.linalg.norm(r - np.asarray(list(color_rgb)[:3], np.float64), axis=1) < tol
    return int(r.shape[0]) if is_fill.all() else int(np.argmin(is_fill))


def interval_union(windows: Iterable[tuple[float, float]], lo: float, hi: float) -> float:
    """Total length of the union of windows clipped to [lo, hi]."""
    iv = sorted((max(lo, a), min(hi, b)) for a, b in windows if min(hi, b) > max(lo, a))
    total, cur0, cur1 = 0.0, None, None
    for a, b in iv:
        if cur1 is None or a > cur1:
            if cur1 is not None:
                total += cur1 - cur0
            cur0, cur1 = a, b
        else:
            cur1 = max(cur1, b)
    if cur1 is not None:
        total += cur1 - cur0
    return total


def parse_ebur128(stderr: str) -> tuple[float | None, float | None]:
    """Integrated loudness (LUFS) and true peak (dBFS = dBTP) from ffmpeg ebur128=peak=true output."""
    summ = stderr[stderr.rfind("Summary:"):] if "Summary:" in stderr else ""
    m_i = re.search(r"I:\s+(-?[\d.]+|-inf) LUFS", summ)
    m_p = re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", summ)

    def num(m: re.Match | None) -> float | None:
        return None if m is None else (-math.inf if m.group(1) == "-inf" else float(m.group(1)))

    return num(m_i), num(m_p)


def first_sound_sec(stderr: str, probe_sec: float) -> float:
    """Onset from ffmpeg silencedetect output: the end of a silence that starts at 0, 0 when the file starts with
    sound, probe_sec when the whole probe is silent."""
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.e+-]+)", stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: (-?[\d.e+-]+)", stderr)]
    if not starts or abs(starts[0]) > 0.02:
        return 0.0
    return ends[0] if ends else float(probe_sec)


def normalise_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def flatten_text(x: Any) -> str:
    """Text of a voiceover script: a string, or the strings inside a dict / list."""
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        return " ".join(flatten_text(v) for v in x.values())
    if isinstance(x, list | tuple):
        return " ".join(flatten_text(v) for v in x)
    return ""


# ---------------------------------------------------------------------------------------------------------------
# report accessors
# ---------------------------------------------------------------------------------------------------------------
def end_card_start(rep: dict) -> float | None:
    ec = (rep.get("editing") or {}).get("end_card")
    return float(ec["start"]) if isinstance(ec, dict) and ec.get("start") is not None else None


def content_end(rep: dict) -> float:
    """End of the slots' picture: the end card start, else the video end."""
    ec = end_card_start(rep)
    return ec if ec is not None else float(rep["output"]["duration_sec"])


def layout_block(rep: dict) -> dict | None:
    """editing.frame_layout, the F3x-4 designed frame {design, picture_px, hud, hud_px, text_safe_px, until} (not
    editing.layout, which is the plan layout string 'stacked' / 'full_bleed'); None on older reports."""
    lay = (rep.get("editing") or {}).get("frame_layout")
    return lay if isinstance(lay, dict) else None


def picture_rect(rep: dict) -> tuple[int, int] | None:
    """(top, height) of the picture area: frame_layout.picture_px, else the slots' common framing foreground_px."""
    lay = layout_block(rep)
    if lay and lay.get("picture_px"):
        return int(lay["picture_px"][0]), int(lay["picture_px"][1])
    fg = {tuple(((s.get("render") or {}).get("framing") or {}).get("foreground_px") or ()) for s in rep["slots"]}
    if len(fg) == 1:
        (t,) = fg
        if len(t) == 2:
            return int(t[0]), int(t[1])
    return None


def text_layer(slot: dict) -> dict | None:
    tl = (slot.get("render") or {}).get("text_layer")
    return tl if isinstance(tl, dict) and tl.get("layer") else None


def headline_slots(rep: dict) -> list[tuple[int, dict, dict]]:
    """(index, slot, text_layer) of every slot that draws a headline layer."""
    return [(k, s, tl) for k, s in enumerate(rep["slots"]) if (tl := text_layer(s)) and s.get("on_screen_text")]


def audio_items(rep: dict) -> list[dict] | None:
    a = rep.get("audio")
    return None if not isinstance(a, dict) else list(a.get("items") or [])


def sfx_moments(rep: dict) -> list[dict]:
    """Every sound effect with the moment it marks.

    Covers the code-decided SFX layer (audio.mix.sfx_layer placements, where `t` is the moment and `start` may lead
    it) and the planned sfx items (their start)."""
    a = rep.get("audio") if isinstance(rep.get("audio"), dict) else {}
    layer = ((a.get("mix") or {}).get("sfx_layer") or {})
    out = [{"t": p.get("t", p.get("start")), "kind": p.get("kind"), "sound": p.get("sound"), "source": "sfx_layer"}
           for p in layer.get("placements") or [] if p.get("t", p.get("start")) is not None]
    out += [{"t": it.get("start"), "kind": None, "sound": None, "source": "audio item"}
            for it in a.get("items") or [] if it.get("type") == "sfx" and it.get("start") is not None]
    return out


def cta_text(rep: dict) -> str | None:
    ed = rep.get("editing") or {}
    ec = ed.get("end_card") if isinstance(ed.get("end_card"), dict) else {}
    cta = (ec.get("copy") or {}).get("cta") or ((ed.get("style") or {}).get("end_card") or {}).get("cta_text")
    return cta or None


# ---------------------------------------------------------------------------------------------------------------
# layout and text checks
# ---------------------------------------------------------------------------------------------------------------
def check_bar(box: list[int] | None, width: int, ts: list[float], edges: list[int], until: float,
              ec_start: float | None, duration: float, cfg: dict) -> dict:
    """Time bar flush at the top over the full width, filling monotonically and in time until the end card."""
    if not box:
        return na("no progress bar in the report")
    at_edge = box[0] == 0 and box[1] == 0 and box[2] == width and box[3] > 0
    mono = all(b >= a - cfg["monotonic_tolerance_px"] for a, b in zip(edges, edges[1:], strict=False))
    expect = [int(width * t / until) for t in ts] if until else []
    err = max((abs(e - x) for e, x in zip(edges, expect, strict=True)), default=0)
    covers = until >= (ec_start if ec_start is not None else duration) - cfg["until_slack_sec"]
    return ok(at_edge and mono and err <= cfg["max_edge_error_share"] * width and covers,
              box_px=box, until=until, end_card_start=ec_start, duration=duration, fill_edge_max_err_px=err,
              monotonic=mono, flush_full_width=at_edge, until_reaches_end_card=covers, probes=len(edges))


def check_one_rect(slots: list[dict]) -> dict:
    rects = {(((s.get("render") or {}).get("framing") or {}).get("mode"),
              tuple(((s.get("render") or {}).get("framing") or {}).get("foreground_px") or ())) for s in slots}
    return ok(len(rects) == 1, rects=sorted(map(str, rects)))


def check_reading_time_hold(slots: list[dict], ec_start: float | None, need_fn: Callable[[str], float],
                            until_tol: float) -> tuple[dict, list[dict]]:
    """Check that every headline is shown for at least its reading time.

    A headline may instead be held into the next slot (as recorded), or the report may say why it could not be."""
    good, holds = True, []
    for k, s in enumerate(slots):
        tl = text_layer(s)
        if not tl or not s.get("on_screen_text"):
            continue
        need = need_fn(s["on_screen_text"])
        shown = tl["layer"]["end"] - tl["layer"]["start"]
        h = tl.get("hold")
        fine = True
        if h and h.get("held"):
            j = h["into_slot"]
            nxt = slots[j] if 0 <= j < len(slots) else {}
            # a text-system exit trims the layer before the hold's end; its untrimmed end is exit.cut
            ex = (tl.get("text_system") or {}).get("exit") or {}
            # an on-word carry may cross a sequence change; the render allows it and the layer records it
            carried = ((tl.get("text_system") or {}).get("on_word") or {}).get("carried_into") == j
            fine = (abs(float(ex.get("cut", tl["layer"]["end"])) - h["until"]) <= until_tol
                    and (nxt.get("render") or {}).get("text_held_from_slot") == k
                    and not nxt.get("on_screen_text") and (carried or nxt.get("sequence") == s.get("sequence"))
                    and (ec_start is None or h["until"] <= ec_start + EPS)
                    and h["until"] <= nxt.get("output_out", -1) + EPS)
        elif shown < need - until_tol:
            fine = bool(h and h.get("why"))
        good &= fine
        holds.append({"slot_index": k, "seq": s.get("sequence"), "text": s["on_screen_text"],
                      "needed_sec": round(need, 2), "shown_sec": round(shown, 2), "hold": h, "ok": fine})
    res = ok(good, held=[(x["slot_index"], x["hold"]["until"]) for x in holds if x["hold"] and x["hold"].get("held")],
             short_unheld=[(x["slot_index"], x["shown_sec"], x["needed_sec"], x["hold"].get("why"))
                           for x in holds if x["hold"] and not x["hold"].get("held")],
             failed=[x["slot_index"] for x in holds if not x["ok"]])
    return res, holds


def check_captions(rep: dict, unit: int, cfg: dict) -> dict:
    """Check burned voiceover captions for size and placement.

    Captions must be at least min_font_share of the short side. Their block (max_lines lines of the ASS size around
    the recorded centre) must sit inside the text zone and clear of the game HUD."""
    mix = ((rep.get("audio") or {}).get("mix") or {})
    cap = mix.get("captions")
    if cap and (cap.get("mode") == "sidecar" or str(cap.get("burned") or "").startswith("none")):
        # the design burns keyword text only (judged by text_size); the full captions are the sidecar, which must
        # exist
        side = (rep.get("audio") or {}).get("captions_sidecar")
        if not side or not side.get("cues"):
            return ok(False, why="captions are a sidecar by design (text_system.captions none) but no sidecar was "
                                 "written (audio.captions_sidecar)")
        return na("captions are a sidecar by design: keyword text burned (text_size), full captions in "
                  f"{side['file']} ({side['cues']} cues)", sidecar=side)
    if not cap or not cap.get("burned"):
        return na("no burned voiceover captions")
    look = cap.get("look")
    if not look:
        return ok(False, why="captions burned without the render caption style (audio cue ASS)", burned=cap.get(
            "burned"))
    min_px = round(cfg["min_font_share"] * unit, 1)
    parts = {"size": ok(look["font_px"] >= min_px - 0.5, font_px=look["font_px"], min_px=min_px)}
    block = caption_block(rep, cfg["max_lines"])[0]
    lay = layout_block(rep) or {}
    zone = lay.get("text_safe_px") or look.get("zone_px")
    hud = lay.get("hud_px")
    parts["in_text_zone"] = ok(zone[0] - EPS <= block[0] and block[1] <= zone[1] + EPS, block_px=block,
                               zone_px=zone)
    parts["hud_clear"] = (na("no HUD in the footage") if not hud else
                          ok(block[0] >= hud[1] or block[1] <= hud[0], block_px=block, hud_px=hud))
    return combine(parts, karaoke=look.get("karaoke"), phrases=look.get("phrases"))


def check_text_clear_of_bar(rep: dict, bar_bottom: int) -> dict:
    tops = {k: tl["layer"]["box"][1] for k, _, tl in headline_slots(rep) if tl["layer"].get("box")}
    return ok(all(t >= bar_bottom for t in tops.values()), bar_bottom=bar_bottom,
              under_bar=[k for k, t in tops.items() if t < bar_bottom])


def check_text_size(rep: dict, unit: int, min_share: float) -> dict:
    sizes, bad = set(), []
    for k, _, tl in headline_slots(rep):
        sz = tl.get("size") or {}
        sizes.add(tl.get("font_px"))
        if not (sz.get("floor_met") and tl.get("font_px") == sz.get("style_px")
                and (tl.get("font_px") or 0) >= min_share * unit - 0.5):
            bad.append(k)
    return ok(not bad, sizes=sorted(x for x in sizes if x is not None), min_px=round(min_share * unit, 1), bad=bad)


def check_no_hyphen_break(lines: dict[int, list[str]]) -> dict:
    bad = [k for k, ls in lines.items() if any(ln.endswith("-") for ln in ls)]
    return ok(not bad, broken=bad)


def check_clips(used: list[int], planned: list[int] | None, hook_clip: int | None) -> dict[str, dict]:
    if planned is None:
        why = "planned slots not found (plan missing)"
        return {"hook_clip": na(why), "closing_clip": na(why), "slots_as_planned": na(why)}
    exp_hook = hook_clip if hook_clip is not None else (planned[0] if planned else None)
    return {
        "hook_clip": ok(bool(used) and used[0] == exp_hook, used=used[0] if used else None, expected=exp_hook,
                        expected_from="--hook-clip" if hook_clip is not None else "plan first slot"),
        "closing_clip": ok(bool(used) and bool(planned) and used[-1] == planned[-1],
                           used=used[-1] if used else None, planned=planned[-1] if planned else None),
        "slots_as_planned": ok(used == list(planned), used=used, planned=list(planned)),
    }


def check_loudness(lufs: float | None, tp: float | None, cfg: dict) -> dict:
    """Loudness in two parts: true_peak (no clipping, critical) and lufs (the platform target)."""
    if lufs is None or tp is None:
        return na("ebur128 measurement missing (no audio stream?)")
    parts = {"true_peak": ok(tp <= cfg["max_true_peak_dbtp"], true_peak_dbtp=tp, max=cfg["max_true_peak_dbtp"]),
             "lufs": ok(abs(lufs - cfg["target_lufs"]) <= cfg["lufs_tolerance"], lufs=lufs,
                        target=cfg["target_lufs"], tolerance=cfg["lufs_tolerance"])}
    return combine(parts, lufs=lufs, true_peak_dbtp=tp, target=cfg["target_lufs"], tolerance=cfg["lufs_tolerance"],
                   max_true_peak=cfg["max_true_peak_dbtp"])


def check_music_onset(onset: float | None, cfg: dict, **details: Any) -> dict:
    if onset is None:
        details = dict(details)
        return na(details.pop("why", "no music measured"), **details)
    return ok(onset <= cfg["max_music_onset_sec"], onset_sec=round(onset, 3), max=cfg["max_music_onset_sec"],
              **details)


def check_scrim_contrast(heads: list[dict], min_contrast: float) -> dict:
    need = [h for h in heads if h.get("scrim_needed")]
    if not need:
        return na("no headline over the picture needs a scrim")
    bad = [h["slot_index"] for h in need if h.get("contrast_min") is None or h["contrast_min"] < min_contrast]
    vals = [h["contrast_min"] for h in need if h.get("contrast_min") is not None]
    return ok(not bad, min=round(min(vals), 2) if vals else None, required=min_contrast, failed=bad)


# ---------------------------------------------------------------------------------------------------------------
# PQ checks
# ---------------------------------------------------------------------------------------------------------------
def first_edge_part(edge: float | None, ref: float | None, cfg: dict, source_limited: dict | None = None) -> dict:
    """Check that frame 0 is crisp.

    The footage gradient must reach min_first_edge or, for flat art whose even fills read low in absolute terms,
    first_edge_ratio of the creative's typical frame (median over the slot mid frames, same rows) and at least
    first_edge_floor. A veil, fog or fade-in on frame 0 is softer than the ad's own footage; flat art is flat
    everywhere. Footage below the close-up floor (``source_limited``, the PQ-12 measure) is soft at its source, so
    frame 0 then passes on the ratio alone ("no added blur") and the record says so."""
    if edge is None:
        return na("frame 0 not measured")
    absolute = edge >= cfg["min_first_edge"]
    rel = None if not ref else edge / ref
    relative = rel is not None and rel >= cfg["first_edge_ratio"] and (
        edge >= cfg["first_edge_floor"] or source_limited is not None)
    return ok(absolute or relative, edge=round(edge, 3), min=cfg["min_first_edge"],
              ref_edge=None if ref is None else round(ref, 3), ratio=None if rel is None else round(rel, 3),
              min_ratio=cfg["first_edge_ratio"], floor=cfg["first_edge_floor"],
              passed_by="absolute" if absolute else (("source-limited ratio" if source_limited is not None
                                                      and edge < cfg["first_edge_floor"] else "relative")
                                                     if relative else None),
              **({"source_limited": source_limited} if source_limited is not None else {}))


def pq1_hook_motion(diffs: np.ndarray, scan_fps: float, first_luma: float | None, first_edge: float | None,
                    cfg: dict, ref_edge: float | None = None, source_limited: dict | None = None) -> dict:
    ks = steps_in(len(diffs), scan_fps, 0.0, cfg["window_sec"])
    motion = float(np.mean([diffs[k] for k in ks])) if ks else None
    parts = {
        "motion": (na("video shorter than the window") if motion is None else
                   ok(motion >= cfg["min_mean_diff"], mean_diff=round(motion, 3), min=cfg["min_mean_diff"])),
        "first_luma": (na("frame 0 not measured") if first_luma is None else
                       ok(first_luma >= cfg["min_first_luma"], luma=round(first_luma, 4), min=cfg["min_first_luma"])),
        "first_edge": first_edge_part(first_edge, ref_edge, cfg, source_limited),
    }
    return combine(parts)


def _opaque_rows(rep: dict, slots: list[tuple[int, dict, dict]], tol: float) -> tuple[list[dict], list[int]]:
    rows, missing_at = [], []
    for k, s, tl in slots:
        op = tl.get("opaque")
        if not isinstance(op, dict) or op.get("sec") is None or op.get("needed_sec") is None:
            missing_at.append(k)
            continue
        rows.append({"slot_index": k, "text": s.get("on_screen_text"), "opaque_sec": op["sec"],
                     "needed_sec": op["needed_sec"], "met_report": op.get("met"),
                     "gap_sec": round(max(0.0, op["needed_sec"] - op["sec"]), 3),
                     "ok": op["sec"] >= op["needed_sec"] - tol})
    return rows, missing_at


def pq3_hook_opaque(rep: dict, fps: float, tol_frames: int) -> dict:
    slots = rep["slots"]
    if not slots:
        return na("no slots")
    tl = text_layer(slots[0])
    if not tl or not slots[0].get("on_screen_text"):
        return ok(False, why="slot 0 has no hook headline")
    rows, miss = _opaque_rows(rep, [(0, slots[0], tl)], tol_frames / fps)
    if miss:
        return missing("slots[0].render.text_layer.opaque")
    r = rows[0]
    return ok(r["ok"], **{k: v for k, v in r.items() if k != "ok"}, tolerance_sec=round(tol_frames / fps, 4))


def pq5_reading_time(rep: dict, fps: float, tol_frames: int) -> dict:
    heads = headline_slots(rep)
    if not heads:
        return na("no headlines")
    rows, miss = _opaque_rows(rep, heads, tol_frames / fps)
    if miss:
        return missing(f"text_layer.opaque on slots {miss}")
    bad = [r["slot_index"] for r in rows if not r["ok"]]
    return ok(not bad, failed=bad, headlines=rows, tolerance_sec=round(tol_frames / fps, 4))


def pq6_emphasis(rep: dict, fps: float, tol_frames: int, cfg: dict) -> dict:
    edit = (rep.get("editing") or {}).get("edit") or {}
    emp = edit.get("emphasis")
    if not isinstance(emp, dict):
        return missing("editing.edit.emphasis")
    if emp.get("slot") is None:
        return ok(False, why=f"no emphasis: {emp.get('why')}")
    k, t = int(emp["slot"]), emp.get("t")
    slots = rep["slots"]
    climax = [i for i, s in enumerate(slots) if s.get("role") in cfg["climax_roles"]]
    tol = tol_frames / fps
    parts: dict[str, dict] = {
        "on_climax": (na("no climax slot") if not climax else
                      ok(k in climax, slot=k, role=slots[k].get("role") if 0 <= k < len(slots) else None,
                         climax_slots=climax)),
        "tool": ok(bool(set(emp.get("tools") or []) & set(cfg["tools_any"])), tools=emp.get("tools"),
                   any_of=cfg["tools_any"]),
    }
    if emp.get("beat") is None:
        parts["on_beat"] = na("no beat recorded for the emphasis")
    elif t is None:
        parts["on_beat"] = ok(False, why="emphasis time missing")
    else:
        off = abs(float(t) - float(emp["beat"]))
        parts["on_beat"] = ok(off <= tol + EPS, t=t, beat=emp["beat"], offset_sec=round(off, 4),
                              tolerance_sec=round(tol, 4))
    items = audio_items(rep)
    if items is None:
        parts["impact_sfx"] = na("report has no audio block")
    elif t is None:
        parts["impact_sfx"] = ok(False, why="emphasis time missing")
    else:
        sfx = sfx_moments(rep)
        near = [x for x in sfx if abs(float(x["t"]) - float(t)) <= cfg["sfx_window_sec"] + EPS]
        parts["impact_sfx"] = ok(bool(near), window_sec=cfg["sfx_window_sec"], near=near,
                                 sfx_moments=[x["t"] for x in sfx])
    return combine(parts, emphasis=emp)


def bar_cuts(slots: list[dict], bar_roles: list[str], payoff: str | None) -> list[int]:
    """Indexes of the slots whose incoming cut planning puts on a bar.

    Reads templates beat_grid.bar_roles / template.snap_bars: the first slot of each listed role, and the last slot
    of the payoff role (the cut into the held payoff)."""
    out = []
    for r in bar_roles:
        idx = [k for k, s in enumerate(slots) if s.get("role") == r]
        if idx and (k := idx[-1] if r == payoff else idx[0]) > 0:
            out.append(k)
    return sorted(set(out))


def pq7_rhythm(rep: dict, diffs: np.ndarray, scan_fps: float, fps: float, tol_frames: int, still_max: float,
               cfg: dict, voice_led: dict | None = None) -> dict:
    """PQ-7 rhythm: cuts on the beat, no long still stretch, payoff cut and CTA on an accent.

    With a voiceover the cuts follow the voice by design, since the audio step moves them to the phrases (Ç-49). Then
    beat_cuts counts only the bar-locked cuts (``voice_led``: {bar_roles, payoff}); without one every cut counts.
    payoff_on_accent judges the cut into the held payoff, which planning puts on a bar."""
    edit = (rep.get("editing") or {}).get("edit") or {}
    beats = edit.get("beats") if isinstance(edit.get("beats"), dict) else {}
    profile = edit.get("profile")
    applies = profile in cfg["beat_profiles"] or (beats.get("count") or 0) > 0
    bounds = [float(s["output_in"]) for s in rep["slots"][1:]]
    locked = bar_cuts(rep["slots"], voice_led["bar_roles"], voice_led.get("payoff")) if voice_led else None
    if locked is not None:
        bounds = [float(rep["slots"][k]["output_in"]) for k in locked]
    tol = tol_frames / fps
    if not applies:
        beat_part = na(f"profile {profile!r} without beats")
    elif not bounds:
        beat_part = na("single slot, no cuts" if locked is None else "voiceover: no bar-locked cut (voice-led cuts)")
    elif "times" not in beats:
        beat_part = missing("editing.edit.beats.times")
    else:
        times = [float(x) for x in beats["times"] or []]
        hit = [b for b in bounds if times and min(abs(b - x) for x in times) <= tol + EPS]
        share = len(hit) / len(bounds)
        beat_part = ok(share >= cfg["min_beat_share"], share=round(share, 3), on_beat=len(hit), cuts=len(bounds),
                       min_share=cfg["min_beat_share"], tolerance_sec=round(tol, 4), profile=profile,
                       off_beat=[b for b in bounds if b not in hit],
                       **({"counted": "bar-locked cuts only (voiceover: the other cuts follow the voice, Ç-49)",
                           "bar_roles": voice_led["bar_roles"], "voice_led_cuts": len(rep["slots"]) - 1 - len(bounds)}
                          if locked is not None else {}))
    runs = still_runs(diffs, scan_fps, still_max, 0.0, content_end(rep))
    long_runs = [r for r in runs if r[1] - r[0] > cfg["max_still_sec"] + EPS]
    still_part = ok(not long_runs, longest_sec=round(max((r[1] - r[0] for r in runs), default=0.0), 3),
                    max_sec=cfg["max_still_sec"], runs_over=long_runs)
    payoff, cta = accent_parts(rep, beats, tol, (voice_led or {}).get("payoff"))
    return combine({"beat_cuts": beat_part, "no_still": still_part, "payoff_on_accent": payoff,
                    "cta_on_accent": cta})


def accent_parts(rep: dict, beats: dict, tol: float, payoff_role: str | None = None) -> tuple[dict, dict]:
    """Check that the climax cut and the end card's CTA land on a downbeat or an accent.

    The grid is editing.edit.beats (downbeats + accents); any accent kind counts. A climax cut on a plain beat passes
    with a warning, because the audio step skips its bar shift when it would move the peak too far. The CTA button
    is delayed onto a strong beat by the render (end_cards cta_beat). With ``payoff_role`` the cut judged is the one
    into that role's last slot (the held payoff); otherwise the cut into the first climax slot."""
    times = [float(x) for x in beats.get("times") or []]
    strong = sorted([(float(x), "downbeat") for x in beats.get("downbeats") or []]
                    + [(float(a["t"]), str(a.get("kind") or "accent")) for a in beats.get("accents") or []])
    if not times:
        return na("no music beats"), na("no music beats")
    if not strong:
        why = "no downbeats or accents recorded (user track or a report before the WP-A2 grid)"
        return na(why), na(why)

    def near(t: float, pts: list[tuple[float, str]]) -> tuple[float, str] | None:
        best = min(pts, key=lambda p: abs(p[0] - t))
        return best if abs(best[0] - t) <= tol + EPS else None

    slots = rep.get("slots") or []
    pk = [k for k, s in enumerate(slots) if payoff_role and s.get("role") == payoff_role]
    ci = pk[-1] if pk else next((k for k, s in enumerate(slots) if s.get("role") == "climax"), None)
    if ci is None or ci == 0:
        payoff = na("no cut into a climax slot")
    else:
        t = float(slots[ci]["output_in"])
        hit = near(t, strong)
        if hit is not None:
            payoff = ok(True, cut=t, on=hit[1], at=hit[0], tolerance_sec=round(tol, 4))
        elif near(t, [(b, "beat") for b in times]) is not None:
            payoff = ok(True, cut=t, on="beat", warning="beat, not downbeat or accent", tolerance_sec=round(tol, 4))
        else:
            payoff = ok(False, cut=t, nearest_accent=min(strong, key=lambda p: abs(p[0] - t))[0],
                        tolerance_sec=round(tol, 4))
    ec = (rep.get("editing") or {}).get("end_card") or {}
    if ec.get("cta_appear_sec") is None or ec.get("start") is None:
        cta = na("no end-card CTA")
    elif not ec.get("cta_beat"):
        cta = na("no downbeat or accent within the CTA delay range (end_cards cta_beat)")
    else:
        t = round(float(ec["start"]) + float(ec["cta_appear_sec"]), 3)
        hit = near(t, strong)
        cta = ok(hit is not None, cta_t=t, on=hit[1] if hit else None, delay=ec["cta_beat"].get("shift"),
                 tolerance_sec=round(tol, 4))
    return payoff, cta


def pq8_closing(rep: dict, diffs: np.ndarray, scan_fps: float, still_max: float, cfg: dict) -> dict:
    slots = rep["slots"]
    if not slots:
        return na("no slots")
    last = slots[-1]
    end = content_end(rep)
    t0 = float(last["output_in"])
    peak = motion_peak(diffs, scan_fps, min(t0 + cfg["cut_guard_sec"], end), end)
    if peak is None:
        return na("closing slot shorter than one scan step", slot_window=[t0, end])
    tail = still_tail(diffs, scan_fps, t0, end, still_max)
    parts = {
        "peak_late": ok(peak[0] >= end - cfg["peak_within_sec"] - EPS, peak_t=peak[0], peak_diff=round(peak[1], 3),
                        window_from=round(end - cfg["peak_within_sec"], 3), report_action_peak_out=(
                            last.get("render") or {}).get("action_peak_out")),
        "still_tail": ok(tail <= cfg["max_still_tail_sec"] + EPS, tail_sec=tail, max_sec=cfg["max_still_tail_sec"]),
    }
    return combine(parts, closing_slot=len(slots) - 1, clip_id=last.get("clip_id"), slot_window=[t0, end])


def pq9_layout(rep: dict, one_rect: dict, band_steps: dict[str, list[float]] | None, cfg: dict) -> dict:
    lay = layout_block(rep)
    parts: dict[str, dict] = {"one_rect": {k: v for k, v in one_rect.items()}}
    if lay is None:
        parts["design"] = missing("editing.frame_layout")
        parts["hud_clear"] = missing("editing.frame_layout.hud_px")
        parts["text_safe"] = missing("editing.frame_layout.text_safe_px")
    else:
        design = lay.get("design")
        parts["design"] = (missing("editing.frame_layout.design") if "design" not in lay else
                           ok(bool(design) and design != "none", design=design))
        blocks = {k: tl.get("block") for k, _, tl in headline_slots(rep) if tl.get("block")}
        zone_out = [k for k, _, tl in headline_slots(rep) if isinstance(tl.get("zone"), dict)
                    and tl["zone"].get("inside") is False]
        hud = lay.get("hud_px")
        if "hud_px" not in lay:
            parts["hud_clear"] = missing("editing.frame_layout.hud_px")
        elif not hud:
            parts["hud_clear"] = na("no HUD in the footage")
        else:
            over = [k for k, b in blocks.items() if b[1] < hud[1] and b[3] > hud[0]]
            parts["hud_clear"] = ok(not over, hud_px=hud, over_hud=over)
        safe = lay.get("text_safe_px")
        if not safe:
            parts["text_safe"] = missing("editing.frame_layout.text_safe_px")
        else:
            out = [k for k, b in blocks.items() if b[1] < safe[0] - EPS or b[3] > safe[1] + EPS]
            parts["text_safe"] = ok(not out and not zone_out, text_safe_px=safe, outside=out,
                                    report_zone_outside=zone_out)
    if not band_steps:
        parts["designed_bands"] = na("no band (picture fills the canvas) or picture rect unknown")
    else:
        med = {edge: round(float(np.median(v)), 2) for edge, v in band_steps.items() if v}
        parts["designed_bands"] = ok(all(v >= cfg["min_band_step"] for v in med.values()), median_step=med,
                                     min_step=cfg["min_band_step"])
    return combine(parts)


# ---------------------------------------------------------------------------------------------------------------
# naturalness standard: the render-QA side of N-1, N-7, N-8, N-9, N-10, N-11 and the N-12 release gate.
# Pure functions over the edit report and the plan meta.
# ---------------------------------------------------------------------------------------------------------------
def merged_spans(spans: list[tuple[float, float]], gap: float) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] <= gap + 1e-9:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def n1_narration(rep: dict, words: list | None, card: float | None, duration: float, cfg: dict,
                 vo_required: str | None = None) -> dict:
    """N-1 narration continuity: few voiceover items, speech covering the body, no long pauses.

    Allows one voiceover item (two when the CTA is its own) and requires speech over min_cover of the time before the
    end card (words merged across pauses up to max_word_gap_sec), with no pause between words longer than
    max_word_gap_sec. ``words`` = plan_meta.audio.subtitles.words ([text, start, end]). When ``vo_required`` says why
    the brief requires a voiceover, a render without one fails."""
    items = audio_items(rep)
    if items is None:
        return missing("audio report")
    vo = [it for it in items if it.get("type") == "voiceover"]
    if not vo:
        return (ok(False, why="the brief requires a voiceover and the render has none", required_by=vo_required)
                if vo_required else na("no voiceover"))
    end = card if card is not None else duration
    parts = {"items": ok(len(vo) <= cfg["max_vo_items"], voiceover_items=len(vo), max=cfg["max_vo_items"])}
    if not words:
        parts["words"] = missing("plan_meta.audio.subtitles.words (voiceover)")
        return combine(parts)
    ws = sorted((float(s), float(e)) for _, s, e in words if float(e) > float(s) and float(s) < end)
    gaps = [round(b[0] - a[1], 3) for a, b in zip(ws, ws[1:], strict=False)]
    long_gaps = [(round(a[1], 2), g) for a, b, g in zip(ws, ws[1:], gaps, strict=False) if g > cfg["max_word_gap_sec"]]
    cover = sum(min(b, end) - a for a, b in merged_spans(ws, cfg["max_word_gap_sec"]) if a < end) / end if end else 0
    parts["cover"] = ok(cover >= cfg["min_cover"] - EPS, speech_share=round(cover, 3), min=cfg["min_cover"],
                        until=round(end, 3))
    parts["gaps"] = ok(not long_gaps, max_gap_sec=max(gaps, default=0.0), max=cfg["max_word_gap_sec"],
                       long_gaps=long_gaps)
    return combine(parts)


def n7_sfx(rep: dict, card: float | None, duration: float, cfg: dict) -> dict:
    """N-7 SFX density and audibility.

    Requires placements per 20 s inside [min, max], no stretch without a sound effect longer than max_gap_sec before
    the end card, and the audio module's audibility measure (sfx_layer.n7 checks). A riser is heard from its start,
    not from its "t" (the moment it lands on), so the gaps count it from its start, as sfx_layer.gap_fill does."""
    a = rep.get("audio") if isinstance(rep.get("audio"), dict) else None
    if a is None:
        return missing("audio report")
    layer = (a.get("mix") or {}).get("sfx_layer")
    if not isinstance(layer, dict) or not layer.get("enabled"):
        return na("no SFX layer (audio mode without sound effects)")
    ts = sorted(float(p["start"]) if p.get("sound") == "riser" and p.get("start") is not None
                else float(p.get("t", p.get("start"))) for p in layer.get("placements") or [])
    end = card if card is not None else duration
    per20 = round(len(ts) * 20.0 / duration, 2) if duration else 0.0
    lo, hi = cfg["per_20s"]
    marks = [0.0] + [t for t in ts if t < end] + [end]
    gaps = [(round(x, 2), round(y - x, 2)) for x, y in zip(marks, marks[1:], strict=False)]
    long_gaps = [g for g in gaps if g[1] > cfg["max_gap_sec"] + EPS]
    parts = {"density": ok(lo - EPS <= per20 <= hi + EPS, sfx_per_20s=per20, min=lo, max=hi, placed=len(ts)),
             "gaps": ok(not long_gaps, longest_sec=max((g[1] for g in gaps), default=0.0), max=cfg["max_gap_sec"],
                        long_gaps=long_gaps)}
    rows = [r for r in ((layer.get("n7") or {}).get("checks") or []) if r.get("measure") == "sfx_min_vs_voice_db"]
    parts["audible"] = (ok(all(r["pass"] for r in rows), rows=rows) if rows else
                        missing("audio's audibility measure (sfx_layer.n7 sfx_min_vs_voice_db)"))
    return combine(parts)


def n8_coverage(rep: dict, cfg: dict) -> dict:
    """N-8 treatment coverage: the share of slots that carry an edit treatment (kept), a text entry or a non-cut
    transition in or out is at least min_share."""
    slots = rep.get("slots") or []
    edit = (rep.get("editing") or {}).get("edit")
    if not slots or not isinstance(edit, dict):
        return missing("editing.edit")
    tr = edit.get("slots") or []
    bnd = (rep.get("editing") or {}).get("boundaries") or []
    ramps = {r.get("into") for r in edit.get("speed_ramps") or [] if r.get("applied") or r.get("params")}
    rows = []
    for i, s in enumerate(slots):
        why = []
        if i < len(tr) and any(t.get("tool") != "headline" for t in tr[i] or []):
            why.append("treatment")
        if text_layer(s):
            why.append("text")
        if any(0 <= k < len(bnd) and (bnd[k] or {}).get("kind") not in (None, "cut") for k in (i - 1, i)):
            why.append("transition")
        if i in ramps:
            why.append("speed ramp")
        rows.append({"slot": i + 1, "covered": bool(why), "by": why})
    share = sum(r["covered"] for r in rows) / len(rows)
    return ok(share >= cfg["min_share"] - EPS, share=round(share, 3), min=cfg["min_share"],
              bare=[r["slot"] for r in rows if not r["covered"]], slots=rows)


def n9_text(rep: dict, fps: float, cfg: dict) -> dict:
    """N-9 text consistency across the ad.

    One font family and one entry animation per ad (the hook's frame-0 settle aside), headlines of max_chars or
    fewer, no ordinal prefix ("Birinci:"), burned captions all or none. A text timed to its spoken word starts within
    on_word_frames of it, or up to max_lead_sec before it."""
    heads = [(s, text_layer(s)) for s in rep.get("slots") or []]
    heads = [(s, t) for s, t in heads if t is not None]
    if not heads:
        return na("no on-screen text")
    fams = sorted({str(t.get("font") or "").split("-")[0] for _, t in heads})
    entries = sorted({str(t.get("animation")) for k, (_, t) in enumerate(heads)
                      if not (k == 0 and t.get("animation") in ("settle", "none"))})
    texts = [str(s.get("on_screen_text") or "").replace("*", "").strip() for s, _ in heads]
    long_ = [x for x in texts if len(x) > cfg["max_chars"]]
    pat = re.compile(cfg["ordinal_pattern"], re.IGNORECASE)
    ordinal = [x for x in texts if pat.search(x)]
    late, unmatched = [], []
    for s, t in heads:
        ow = (t.get("text_system") or {}).get("on_word")
        if not ow:
            continue
        if not ow.get("matched"):
            unmatched.append(s.get("slot_id"))
            continue
        start = float((t.get("layer") or {}).get("start", 0.0))
        d = start - float(ow["start"])
        if d > cfg["on_word_frames"] / fps + EPS or d < -cfg["max_lead_sec"] - cfg["on_word_frames"] / fps - EPS:
            late.append({"slot_id": s.get("slot_id"), "word": ow.get("word"), "word_at": ow["start"],
                         "text_at": round(start, 3), "why": ow.get("why")})
    cap = ((rep.get("audio") or {}).get("mix") or {}).get("captions") if isinstance(rep.get("audio"), dict) else None
    if not isinstance(cap, dict):
        cap_part = na("no captions report")
    elif isinstance(cap.get("burned"), str):
        cap_part = ok(True, burned="none", why=cap["burned"])
    else:
        hidden = sum((cap.get("hidden_words") or {}).values())
        shown = int(cap.get("words") or 0)
        cap_part = ok(shown == 0 or hidden == 0, words_burned=shown, words_hidden=hidden)
    parts = {"one_family": ok(len(fams) <= 1, families=fams), "one_entry": ok(len(entries) <= 1, entries=entries),
             "length": ok(not long_, max_chars=cfg["max_chars"], too_long=long_),
             "no_ordinal": ok(not ordinal, ordinal=ordinal),
             "on_word": ok(not late, late=late, not_spoken=unmatched, frames=cfg["on_word_frames"],
                           max_lead_sec=cfg["max_lead_sec"]),
             "captions_all_or_none": cap_part}
    return combine(parts)


def n10_state(rep: dict, story: dict | None, concept: str | None, offers: list[str], cfg: dict,
              state: dict, source: dict | None = None) -> dict:
    """N-10 state continuity, render part.

    In a how-to concept the product stage never goes back in slot order. Stages come from plan_meta.story_state
    {slot_id: stage or None}, which planning builds from the clip state tags; the stage order, concepts and exempt
    roles are read from selection.story_continuity.state, so render and planning judge the same thing. When the
    verified facts name an offer, the end card must show it on a card of offer_min_card_sec or more. A step back
    from a stage set by a warning-level tag rule (e.g. holder_attached=yes, which a holder resting on the dashboard
    can read before it is attached) is a warning, as in the planning check, not a failure."""
    parts: dict[str, dict] = {}
    if concept not in state["concepts"]:
        parts["order"] = na(f"concept {concept!r} is not a how-to")
    elif not story:
        parts["order"] = missing("plan_meta.story_state")
    else:
        order = [x["name"] if isinstance(x, dict) else x for x in state["stages"]]
        soft = {f"{r['tag']}={r['value']}" for r in state.get("from_tags") or [] if r.get("level") == "warning"}
        back, warn, seen, best, best_rule = [], [], [], None, None
        for i, s in enumerate(rep.get("slots") or []):
            sid = str(s.get("slot_id"))
            v = story.get(sid)
            if v not in order or s.get("role") in state["exempt_roles"]:
                continue
            rule = ((source or {}).get(sid) or {}).get("rule")
            seen.append({"slot": i + 1, "stage": v, "rule": rule})
            if best is not None and order.index(v) < order.index(best):
                (warn if best_rule in soft else back).append({"slot": i + 1, "stage": v, "after": best,
                                                              "after_rule": best_rule})
            if best is None or order.index(v) > order.index(best):
                best, best_rule = v, rule
        parts["order"] = (ok(not back, backwards=back, observed=seen, order=order,
                             **({"warning": f"step back after an advisory tag: {warn}"} if warn else {}))
                          if seen else na("no product stage observed on the slots (plan_meta.story_state all null)"))
    ec = (rep.get("editing") or {}).get("end_card")
    if not offers:
        parts["offer"] = na("the verified facts name no offer")
    elif not isinstance(ec, dict):
        parts["offer"] = ok(False, why="no end card", offers=offers)
    else:
        shown = list((ec.get("copy") or {}).get("offers") or [])
        sec = float(ec.get("sec") or 0.0)
        parts["offer"] = ok(set(offers) <= set(shown) and sec >= cfg["offer_min_card_sec"] - EPS, offers=offers,
                            shown=shown, card_sec=round(sec, 3), min_card_sec=cfg["offer_min_card_sec"])
    return combine(parts)


def n3_metronome(rep: dict, words: list | None, card: float | None, cfg: dict) -> dict:
    """N-3 no metronome: the voice must not enter at the same offset after every cut.

    Per cut before the end card, measures the offset to the first voiceover word that starts in the next slot; a
    word up to j_cut_sec before the cut counts as a J-cut (negative offset). The offsets must vary (standard
    deviation >= min_std_sec), and at most max_same_run in a row may be equal within same_tol_sec."""
    slots = rep.get("slots") or []
    if not words:
        return missing("plan_meta.audio.subtitles.words (voiceover)") if audio_items(rep) and any(
            it.get("type") == "voiceover" for it in audio_items(rep) or []) else na("no voiceover")
    end = card if card is not None else math.inf
    starts = sorted(float(s) for _, s, _ in words)
    offs = []
    for k in range(1, len(slots)):
        cut = float(slots[k]["output_in"])
        nxt = float(slots[k]["output_out"])
        if cut >= end:
            break
        first = next((s for s in starts if cut - cfg["j_cut_sec"] <= s < min(nxt, end)), None)
        if first is not None:
            offs.append({"cut": round(cut, 3), "offset": round(first - cut, 3)})
    if len(offs) < cfg["min_cuts"]:
        return na(f"fewer than {cfg['min_cuts']} cuts with a spoken word", offsets=offs)
    xs = [o["offset"] for o in offs]
    std = round(float(np.std(xs)), 3)
    run, worst, at = 1, 1, None
    for i in range(1, len(xs)):
        run = run + 1 if abs(xs[i] - xs[i - 1]) <= cfg["same_tol_sec"] + EPS else 1
        if run > worst:
            worst, at = run, offs[i - run + 1]["cut"]
    return combine({"spread": ok(std >= cfg["min_std_sec"] - EPS, std_sec=std, min=cfg["min_std_sec"], offsets=offs),
                    "repeats": ok(worst <= cfg["max_same_run"], longest_same_run=worst, from_cut=at,
                                  max=cfg["max_same_run"], tol_sec=cfg["same_tol_sec"])})


def audio_gate(pm: dict, gate: str) -> dict:
    """Judge N-2 / N-4 / N-5 from the audio module's measured rows for `gate`.

    Reads plan_meta.audio.voiceover.naturalness.checks (limits in audio.json naturalness.limits); all rows must pass.
    No generated voiceover: N/A; a voiceover without the rows: missing."""
    vo = (pm.get("audio") or {}).get("voiceover") or {}
    if not vo.get("generated"):
        return na("no generated voiceover")
    rows = [r for r in ((vo.get("naturalness") or {}).get("checks") or []) if r.get("gate") == gate]
    if not rows:
        return missing(f"audio's {gate} measure (plan_meta.audio.voiceover.naturalness.checks)")
    return combine({r["measure"]: ok(bool(r["pass"]), value=r.get("value"), min=r.get("min"), max=r.get("max"))
                    for r in rows})


def n6_music(rep: dict, cfg: dict) -> dict:
    """N-6 music bed: steady under the voice, one drop-out before the peak, a hit ending.

    Steadiness comes from the audio module's spread rows (bed.steady.checks). The drop-out (music[].dropout) is
    required only when the ad has a climax slot; the hit ending instead of a fade is music[].edit.release_at.
    No music: N/A; a report without these fields: missing."""
    items = audio_items(rep)
    if items is None:
        return missing("audio report")
    if not any(it.get("type") == "music" for it in items):
        return na("no music")
    mus = (((rep.get("audio") or {}).get("mix") or {}).get("music") or [])
    if not mus:
        return missing("audio.mix.music")
    rows = [r for m in mus for r in (((m.get("bed") or {}).get("steady") or {}).get("checks") or [])
            if r.get("gate") == "N-6"]
    parts = {"steady": ok(all(r["pass"] for r in rows), rows=rows) if rows else
             missing("audio's N-6 bed spread (music[].bed.steady.checks)")}
    climax = any(s.get("role") in cfg["peak_roles"] for s in rep.get("slots") or [])
    if not climax:
        parts["dropout"] = na("no peak slot")
    elif not all("dropout" in m for m in mus):
        parts["dropout"] = missing("music[].dropout")
    else:
        n = sum(1 for m in mus if m.get("dropout"))
        parts["dropout"] = ok(n == 1, dropouts=n, want=1)
    if not all("release_at" in (m.get("edit") or {}) for m in mus):
        parts["ending"] = missing("music[].edit.release_at")
    else:
        parts["ending"] = ok(all((m.get("edit") or {}).get("release_at") is not None for m in mus),
                             release_at=[(m.get("edit") or {}).get("release_at") for m in mus])
    return combine(parts)


def vo_required(brief, cfg: dict) -> str | None:
    """Why the brief requires a voiceover, else None.

    A voiceover is required when the brief's audio_mode is one of cfg.audio_modes and its voiceover settings are
    set."""
    if brief is None or getattr(brief, "audio_mode", None) not in cfg["audio_modes"]:
        return None
    return (f"brief {brief.brief_id}: audio_mode {brief.audio_mode}, {cfg['brief_field']} set"
            if getattr(brief, cfg["brief_field"], None) else None)


def voice_led_of(db, rep: dict) -> dict | None:
    """{bar_roles, payoff} when the report has a voiceover, else None.

    The bar roles and payoff role come from planning (templates.json beat_grid / shot_rhythm / the concept's
    rhythm)."""
    if not any(it.get("type") == "voiceover" for it in audio_items(rep) or []):
        return None
    from app.core.rules import load_settings
    from app.models import Plan
    from app.p4_planning import template as tpl

    tcfg = load_settings("templates")
    bg = tcfg.get("beat_grid") if "beat_grid" in tcfg.items else {}
    plan = db.get(Plan, rep["plan_id"]) if rep.get("plan_id") else None
    concept = (((plan.plan_meta or {}).get("concept") or {}).get("concept")) if plan is not None else None
    return {"bar_roles": list(bg.get("bar_roles") or []), "payoff": tpl.payoff_role(tpl.concept_def(concept, tcfg),
                                                                                    tcfg)}


def ec_layout(rep: dict, canvas: tuple[int, int], cfg: dict, comps: dict) -> dict:
    """EC-1 end-card layout: boxes in the safe zone, CTA and chips readable.

    Every end-card design keeps its boxes inside the safe zone it was laid out in (editing.style.safe_zone), its CTA
    at least cta_min_px_1080 px on a 1080 short side and its chips at or above their readability floor (end_cards
    components min_text_share). Read from the report (R8); nothing is measured."""
    ec = (rep.get("editing") or {}).get("end_card")
    if not isinstance(ec, dict) or not ec.get("boxes"):
        return na("no end card")
    if ec.get("text_px") is None:
        return missing("editing.end_card.text_px (report older than §34.39)")
    W, H = canvas
    unit = min(W, H)
    safe = ((rep.get("editing") or {}).get("style") or {}).get("safe_zone") or {}
    tol = cfg["box_tolerance_px"]
    parts: dict[str, dict] = {}
    if safe:
        x0, y0, x1, y1 = (safe["side"] * W, safe["top"] * H, (1 - safe["side"]) * W, (1 - safe["bottom"]) * H)
        out = {k: b for k, b in ec["boxes"].items() if k != "cta_glow"
               and (b[0] < x0 - tol or b[1] < y0 - tol or b[2] > x1 + tol or b[3] > y1 + tol)}
        parts["safe_zone"] = ok(not out, outside=out, safe_px=[round(x0), round(y0), round(x1), round(y1)])
    else:
        parts["safe_zone"] = na("no safe zone in the report")
    need = cfg["cta_min_px_1080"] * unit / 1080
    cta = ec["text_px"].get("cta")
    parts["cta_px"] = (na("no CTA drawn") if cta is None else
                       ok(cta >= need - 0.5, font_px=cta, min_px=round(need, 1)))
    low = {k: px for k, px in (ec.get("chip_px") or {}).items()
           if px is not None and px < int(comps[k].get("min_text_share", 0.0) * unit) - 1}
    parts["chip_px"] = (na("no chips drawn") if not ec.get("chip_px") else
                        ok(not low, chip_px=ec.get("chip_px"), below_floor=low))
    return combine(parts, variant=ec.get("variant"), style_choice=(ec.get("style_choice") or {}).get("reason"))


END_CARD_CLAIMS = "end_card_claims.json"  # qa --observe: claim record for the end-card copy of an older render


def r9_end_card(record: dict | None, copy: dict | None, has_card: bool) -> dict:
    """R9-EC: the drawn end-card copy states no more than the verified facts (R9).

    The copy is editing.end_card.copy (the brand kit's tagline, the offer chips). Planning's claim check observes;
    the render stores its record in editing.end_card.claim_check, and qa --observe fills it in for older renders.
    Code decides with the brand-kit levels: an error issue fails, a drawn text with no stored answer is missing
    (release missing_blocks), and a warning passes and is listed."""
    from app.core.rules import load_settings
    from app.p4_planning.claim_check import KEY, end_card_check, end_card_lines

    if not has_card:
        return na("no end card")
    sel = load_settings("selection")
    cfg = sel.get(KEY) if KEY in sel.items else {}
    if not cfg.get("enabled") or not cfg.get("end_card"):
        return na("claim_check.end_card is off (selection.json)")
    lines = end_card_lines(copy, cfg["end_card"]["fields"], cfg["end_card"].get("only_from"))
    if not lines:
        return na(f"no end-card text of {cfg['end_card']['fields']} drawn")
    res = end_card_check(record, copy)
    details = {"texts": [ln.text for ln in lines], "issues": res["issues"], "unobserved": res["unobserved"],
               "author": (record or {}).get("author"), "observed_by": (record or {}).get("observed_by", "render"),
               "failed": (record or {}).get("failed") or [], "rules": f"selection@{sel.version}"}
    errors = [i for i in res["issues"] if i.get("level") == "error"]
    if errors:
        return {"pass": False, "why": "; ".join(i["message"] for i in errors), **details}
    if res["unobserved"]:
        why = "end-card text not observed by the claim check: " + "; ".join(repr(t) for t in res["unobserved"])
        if details["failed"]:
            why += f" (observation failed: {details['failed'][0][:160]})"
        return {"pass": None, "why": why, "missing": True, **details}
    return ok(True, warnings=[i["message"] for i in res["issues"] if i.get("level") == "warning"], **details)


def drawn_copy(rep: dict) -> dict | None:
    """The end-card copy as drawn (editing.end_card.copy) with its cta_source.

    cta_source lets the claim check's only_from rule ask about the CTA only when the brand kit wrote it."""
    ecr = (rep.get("editing") or {}).get("end_card") or {}
    return {**ecr["copy"], "cta_source": ecr.get("cta_source")} if ecr.get("copy") else None


def end_card_record_of(rep: dict, creative_dir: Path | None) -> dict | None:
    """The end-card claim record of a render: the edit report's, else qa --observe's file for the same drawn copy."""
    ecr = (rep.get("editing") or {}).get("end_card") or {}
    rec = ecr.get("claim_check")
    if rec:
        return rec
    f = creative_dir / END_CARD_CLAIMS if creative_dir is not None else None
    if f is not None and f.is_file():
        saved = json.loads(f.read_text(encoding="utf-8"))
        if saved.get("copy") == drawn_copy(rep):
            return {**(saved.get("record") or {}), "observed_by": "qa --observe"}
    return None


def advisory_checks(qa_cfg=None) -> set[str]:
    """qa.json advisory.checks: checks that are measured and listed but never block release.

    The planning mirrors of these checks (p4_planning) read the same set."""
    if qa_cfg is None:
        from app.core.rules import load_settings

        qa_cfg = load_settings("qa")
    return set(qa_cfg.get("advisory")["checks"]) if "advisory" in qa_cfg.items else set()


def critical_parts(qa_cfg=None) -> dict[str, list[str]]:
    """qa.json advisory.critical_parts: parts that still block inside an advisory check."""
    if qa_cfg is None:
        from app.core.rules import load_settings

        qa_cfg = load_settings("qa")
    return dict(qa_cfg.get("advisory").get("critical_parts") or {}) if "advisory" in qa_cfg.items else {}


def release_gate(checks: dict[str, dict], cid: int, waivers: list[dict], cfg: dict,
                 advisory: set[str] | frozenset = frozenset(), critical: dict[str, list[str]] | None = None) -> dict:
    """N-12 release gate: decide whether a creative is deliverable.

    A failed PQ or N check, or an unmeasured check named in missing_blocks, blocks delivery unless a named waiver
    ({creative_id, check, by, reason}) covers that check. An advisory check (qa.json advisory) never
    blocks: when it fails or is unmeasured it is listed under "advisory" as a recommendation; only a failed critical
    part of it (advisory.critical_parts) still blocks."""
    critical = critical or {}

    def crit_failed(k: str, v: dict) -> bool:
        return any(((v.get("parts") or {}).get(p) or {}).get("pass") is False for p in critical.get(k, []))

    blocking = [k for k, v in checks.items() if v.get("pass") is False and (k not in advisory or crit_failed(k, v))]
    blocking += [k for k, v in checks.items() if k in cfg["missing_blocks"] and v.get("pass") is None
                 and v.get("missing") and k not in advisory]
    advised = [k for k, v in checks.items() if k in advisory and not crit_failed(k, v)
               and (v.get("pass") is False or (v.get("pass") is None and v.get("missing")))]
    named = {w["check"]: w for w in waivers or [] if int(w.get("creative_id", -1)) == cid and w.get("check")
             and str(w.get("by") or "").strip() and str(w.get("reason") or "").strip()}
    waived = [{"check": k, "by": named[k]["by"], "reason": named[k]["reason"]} for k in blocking if k in named]
    open_ = [k for k in blocking if k not in named]
    return {"deliverable": not open_, "blocking": open_, "waived": waived, "advisory": advised,
            "rule": "no PQ/N failure without a named waiver (N-12); advisory checks never block "
                    "(qa.json advisory)"}


def bed_levels(path: str, frame_sec: float, sr: int = 8000) -> np.ndarray:
    """Mean power (linear) of a music bed per frame_sec frame, mono at sr Hz."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float64) / 32768.0
    n = max(1, int(round(frame_sec * sr)))
    k = len(x) // n
    return (x[: k * n].reshape(k, n) ** 2).mean(axis=1) if k else np.zeros(0)


def duck_db(t: np.ndarray, intervals: list, depth_db, attack: float, release: float) -> np.ndarray:
    """The ducking gain (dB, <= 0) at times t.

    Full depth inside each interval, with linear ramps of `attack` before and `release` after it (the same shape as
    the audio mix's duck_expr). `depth_db` is one depth, or one per interval (music_duck_depths_db, shallower from
    the climax on)."""
    g = np.zeros_like(t)
    depths = list(depth_db) if isinstance(depth_db, list | tuple) else [depth_db] * len(intervals or [])
    for (a, b), depth in zip(intervals or [], depths, strict=False):
        a, b = float(a), float(b)
        w = np.ones_like(t) * 0.0
        w[(t >= a) & (t <= b)] = 1.0
        if attack > 0:
            m = (t >= a - attack) & (t < a)
            w[m] = np.maximum(w[m], (t[m] - (a - attack)) / attack)
        if release > 0:
            m = (t > b) & (t <= b + release)
            w[m] = np.maximum(w[m], 1.0 - (t[m] - b) / release)
        g = np.minimum(g, w * -abs(float(depth)))
    return g


def music_tail(power: np.ndarray, frame_sec: float, bed_start: float, card: float, cta: float, hold: float,
               duck: dict | None, cfg: dict) -> dict:
    """Check that the music bed still plays up to the end card.

    Compares the mean power of the window [card - before_card_sec, card + hold] with the body [body_from_sec, cta],
    on the bed as mixed with its voice ducking undone. A drop of warn_db warns, fail_db fails. `power` comes from
    bed_levels; times are on the output timeline, with the bed placed at bed_start."""
    t = bed_start + (np.arange(len(power)) + 0.5) * frame_sec
    db = 10 * np.log10(np.maximum(power, 1e-12))
    if duck:
        db = db - duck_db(t, duck["intervals"], duck["depth_db"], duck["attack_sec"], duck["release_sec"])
    lin = 10 ** (db / 10)
    w0, w1 = card - cfg["before_card_sec"], card + hold
    b0, b1 = cfg["body_from_sec"], cta
    win, body = lin[(t >= w0) & (t < w1)], lin[(t >= b0) & (t < b1)]
    if not len(body) or not len(win):
        return na("music bed shorter than the measured windows", window=[round(w0, 3), round(w1, 3)],
                  body=[round(b0, 3), round(b1, 3)])
    wdb, bdb = float(10 * np.log10(max(win.mean(), 1e-12))), float(10 * np.log10(max(body.mean(), 1e-12)))
    drop = round(bdb - wdb, 2)
    d = {"drop_db": drop, "window_db": round(wdb, 2), "body_db": round(bdb, 2), "window": [round(w0, 3), round(w1, 3)],
         "body": [round(b0, 3), round(b1, 3)], "warn_db": cfg["warn_db"], "fail_db": cfg["fail_db"],
         "undocked": bool(duck)}
    if drop > cfg["fail_db"] + EPS:
        return ok(False, **d)
    if drop > cfg["warn_db"] + EPS:
        return ok(True, warning=f"the music drops {drop} dB before the end card", **d)
    return ok(True, **d)


def music_tail_of(rep: dict, creative_dir: Path, card: float | None, cfg: dict, hold: float) -> dict:
    """The music_tail part of a creative from its report and its kept work/music_bed_<item>.wav."""
    if card is None:
        return na("no end card")
    mix = (rep.get("audio") or {}).get("mix") or {}
    mus = (mix.get("music") or [None])[0]
    if not mus:
        return na("no music bed")
    bed = creative_dir / "work" / f"music_bed_{mus['audio_item_id']}.wav"
    if not bed.is_file():
        return na("music bed file not kept", bed=str(bed.name))
    items = audio_items(rep) or []
    m_item = next((it for it in items if it.get("type") == "music"), {})
    vos = sorted(float(it["start"]) for it in items if it.get("type") == "voiceover")
    cta = vos[-1] if vos else card
    dk, role = mix.get("ducking") or {}, mix.get("music_role") or {}
    depth = mix.get("music_duck_depths_db") or float(role.get("music_depth_db") or 0.0)  # per interval when given
    duck = ({"intervals": mix["music_duck_intervals"], "depth_db": depth,
             "attack_sec": float(dk.get("attack_sec", 0.0)), "release_sec": float(dk.get("release_sec", 0.0))}
            if (mus.get("bed") or {}).get("ducked") and mix.get("music_duck_intervals") and depth
            else None)
    res = music_tail(bed_levels(str(bed), cfg["frame_sec"]), cfg["frame_sec"], float(m_item.get("start", 0.0)),
                     card, cta, hold, duck, cfg)
    return {**res, "cta_line_start": cta, "measured_on": f"work/{bed.name}"}


def pq11_audio(rep: dict, loudness: dict, onset: dict, cfg: dict, tail: dict | None = None) -> dict:
    parts: dict[str, dict] = {"loudness": loudness, "music_onset": onset}
    if tail is not None:
        parts["music_tail"] = tail  # the bed still plays up to the end card
    items = audio_items(rep)
    if items is None:
        parts["sfx"] = na("report has no audio block")
        parts["voiceover_cta"] = na("report has no audio block")
        return combine(parts)
    n_sfx = len(sfx_moments(rep))
    parts["sfx"] = ok(n_sfx >= cfg["min_sfx_items"], sfx_items=n_sfx, min=cfg["min_sfx_items"])
    audio = rep.get("audio") or {}
    has_vo = any(it.get("type") == "voiceover" for it in items) or bool((audio.get("mix") or {}).get("voiceover"))
    if not has_vo:
        parts["voiceover_cta"] = na("no voiceover")
    else:
        cta = cta_text(rep)
        script = flatten_text(audio.get("voiceover_script"))
        if not cta:
            parts["voiceover_cta"] = na("no CTA text in the report")
        elif not script:
            parts["voiceover_cta"] = ok(False, why="voiceover without a script in the report", cta=cta)
        else:
            parts["voiceover_cta"] = ok(normalise_text(cta) in normalise_text(script), cta=cta)
    return combine(parts)


def closeup_room(rep: dict, canvas: tuple[int, int], cfg: dict) -> dict[int, float]:
    """Per slot, the largest close-up zoom its source pixels allow at the pixel floor.

    That is the slot's source crop (render.crop_px) over min_source_px_per_output_px × the picture it fills (canvas
    width × picture height)."""
    W, H = canvas
    pic = picture_rect(rep)
    ph = pic[1] if pic else H
    out = {}
    for k, s in enumerate(rep["slots"]):
        c = (s.get("render") or {}).get("crop_px")
        if c and len(c) == 4 and c[2] > 0 and c[3] > 0:
            r = cfg["min_source_px_per_output_px"]
            out[k] = round(min(c[2] / (r * W), c[3] / (r * ph)), 3)
    return out


def pq12_shot_variety(rep: dict, cfg: dict, canvas: tuple[int, int] | None = None) -> dict:
    if "build" not in rep:
        return missing("slot.render.closeup (absence means wide only on an F3x-4 report)")
    close, wide = [], []
    for k, s in enumerate(rep["slots"]):
        cu = (s.get("render") or {}).get("closeup")
        (close if isinstance(cu, dict) else wide).append(k)
    room = closeup_room(rep, canvas, cfg) if canvas else {}
    if not close and room and max(room.values()) < cfg.get("min_zoom", 0.0) - EPS:
        # a low-resolution source (e.g. a 576 px wide phone clip) cannot give any close-up at the pixel floor
        return na("source resolution below close-up floor", max_zoom_by_pixels=max(room.values()),
                  zoom_by_pixels=room, min_zoom=cfg.get("min_zoom"),
                  min_source_px_per_output_px=cfg["min_source_px_per_output_px"])
    soft = [k for k in close if float(rep["slots"][k]["render"]["closeup"].get("source_px_per_output_px") or 0.0)
            < cfg["min_source_px_per_output_px"] - EPS]
    # x1.5-2.5 counts as a close-up because the pixel floor takes precedence; only a zoom below min_zoom fails
    low = [k for k in close if float(rep["slots"][k]["render"]["closeup"].get("zoom") or 0.0)
           < cfg.get("min_zoom", 0.0) - EPS]
    return ok(len(close) >= cfg["min_closeup_slots"] and len(wide) >= cfg["min_wide_slots"] and not soft and not low,
              closeup_slots=close, wide_slots=wide, upscaled_closeups=soft, too_little_zoom=low,
              min_source_px_per_output_px=cfg["min_source_px_per_output_px"], min_zoom=cfg.get("min_zoom"))


def pq13_picture(rep: dict, sharpness: dict[int, float], cfg: dict, source_limited: dict | None = None) -> dict:
    """PQ-13 picture quality: no dark or blurry slot, bounded text coverage, room between headlines.

    Footage below the close-up floor (``source_limited`` {min_ratio, ...}) is judged for added blur only: a slot
    fails when it is softer than min_ratio of the creative's median slot sharpness rather than the absolute floor,
    and the record says source-limited."""
    slots = rep["slots"]
    lumas = {k: ((s.get("render") or {}).get("measure") or {}).get("luma_med") for k, s in enumerate(slots)}
    dark = [k for k, v in lumas.items() if v is not None and v < cfg["min_slot_luma_med"]]
    parts: dict[str, dict] = {
        "no_dark": ok(not dark, dark_slots=dark, min_luma_med=cfg["min_slot_luma_med"],
                      lowest=min((v for v in lumas.values() if v is not None), default=None)),
    }
    if sharpness and source_limited is not None:
        med = float(np.median(list(sharpness.values())))
        blur = [k for k, v in sharpness.items() if v < source_limited["min_ratio"] * med]
        parts["no_blur"] = ok(not blur, blurry_slots=blur, judged="source-limited: ratio to the creative's median slot",
                              median_laplacian_var=round(med, 2), min_ratio=source_limited["min_ratio"],
                              absolute_floor=cfg["min_laplacian_var"],
                              below_absolute_floor=[k for k, v in sharpness.items() if v < cfg["min_laplacian_var"]],
                              lowest=round(min(sharpness.values()), 2), source_limited=source_limited)
    elif sharpness:
        blur = [k for k, v in sharpness.items() if v < cfg["min_laplacian_var"]]
        parts["no_blur"] = ok(not blur, blurry_slots=blur, min_laplacian_var=cfg["min_laplacian_var"],
                              lowest=round(min(sharpness.values()), 2))
    else:
        parts["no_blur"] = na("no slot frame measured")
    end = content_end(rep)
    heads = sorted((float(tl["layer"]["start"]), float(tl["layer"]["end"]), k) for k, _, tl in headline_slots(rep))
    wins = [(x, y) for x, y, _ in heads]
    cover = interval_union(wins, 0.0, end) / end if end > 0 else 0.0
    parts["text_coverage"] = ok(cover <= cfg["max_text_coverage"] + EPS, coverage=round(cover, 3),
                                max=cfg["max_text_coverage"])
    # with cut_counts (selection text_breath.cut_counts), a hard cut between headlines on different slots is their
    # breath; editing.boundaries[k] is the join after slot k. The pause still applies within one shot, across a
    # transition, or for a headline held over the cut.
    bnd = (rep.get("editing") or {}).get("boundaries") or []
    slots = rep["slots"]
    gaps, short, by_cut = [], [], []
    for (_a0, a1, ka), (b0, _b1, kb) in zip(heads, heads[1:], strict=False):
        g = round(b0 - a1, 3)
        gaps.append(g)
        j = bnd[kb - 1] if 0 < kb <= len(bnd) else None
        cut = (cfg.get("cut_counts") and ka < kb and isinstance(j, dict) and j.get("kind") == "cut"
               and float(j.get("d") or 0.0) <= EPS and a1 <= float(slots[kb]["output_in"]) + EPS)
        if cut and g < cfg["min_headline_gap_sec"] - EPS:
            by_cut.append({"between_slots": [ka, kb], "gap_sec": g, "cut_at": round(float(slots[kb]["output_in"]), 3)})
        elif g < cfg["min_headline_gap_sec"] - EPS:
            short.append({"between_slots": [ka, kb], "gap_sec": g})
    parts["headline_gaps"] = (na("fewer than two headlines") if not gaps else
                              ok(not short, gaps_sec=gaps, min_gap_sec=cfg["min_headline_gap_sec"], short=short or None,
                                 breath_by_cut=by_cut or None))
    return combine(parts)


def cut_side(rgb: np.ndarray, mcfg: dict, trim: tuple[float, float] = (0.1, 0.9)) -> dict:
    """Colour and exposure of one side of a cut, measured on the footage rows of a rendered frame.

    Colour is the near-neutral mean RGB and share, the same estimate the render matches on (style.json measure
    wb_*). Exposure is the mean luma between the `trim` quantiles: the plain median can flip between the two modes
    of a two-tone game frame (0.34 vs 0.27 on frames that read alike). The median is kept for the record."""
    from app.p5_render.measure import neutral_rgb

    f = rgb[::2, ::2].astype(np.float32)[None] / 255.0
    neu, mean, share = neutral_rgb(f, mcfg)
    y = (f[0] @ LUMA709).ravel()
    lo, hi = np.quantile(y, trim)
    mid = y[(y >= lo) & (y <= hi)]
    level = float(mid.mean()) if mid.size else float(y.mean())
    return {"neutral": neu, "mean": mean, "share": share, "luma": round(level, 4),
            "luma_median": round(float(np.median(y)), 4)}


def cut_probe_times(out_in: float, cut: float, in_out: float, card_start: float | None, fps: float,
                    probe_sec: float) -> tuple[float, float]:
    """Times of the PQ-15 probe frames on either side of the cut at `cut`.

    The outgoing slot starts at `out_in` and the incoming slot ends at `in_out`. The probes sit probe_sec before and
    after the cut, clamped to those slots and to the last frame before the end card: the closing shot runs on under
    the card, whose plate darkens the frame and would skew the exposure reading."""
    last = in_out if card_start is None else min(in_out, card_start)
    return max(out_in, cut - probe_sec), max(cut, min(last - 1.0 / fps, cut + probe_sec))


def cut_rows_shared(out_cut: list[tuple[int, int]], in_cut: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Rows to drop on both sides of a cut for PQ-15: the text and caption rows of either side.

    Measuring both sides on the same rows matters: comparing a small region left by a headline against a whole
    picture can read a large cast change (Δ 8 where full frames read under 2)."""
    return [*out_cut, *in_cut]


def pq15_colour(cuts: list[dict], cfg: dict, footage: dict | None = None) -> dict:
    """PQ-15 colour consistency across cuts.

    Per cut: the change of cast (grade.cast_delta of the near-neutral means, judged only when both sides have enough
    near-neutral pixels) and the exposure ratio of the lumas. For CG / screen-capture footage (editing.footage kind
    cg) the cast is not judged, since the palette is art direction; the deltas stay in the rows."""
    from app.p5_render.grade import cast_delta

    if not cuts:
        return {"pass": None, "why": "no cut between slots"}
    rows, cast_bad, exp_bad, exempt, cast_exempt = [], [], [], [], []
    for c in cuts:
        a, b = c["out"], c["in"]
        row = {"t": c["t"], "slots": c["slots"], "neutral": [a["neutral"], b["neutral"]],
               "neutral_share": [a["share"], b["share"]], "luma": [a["luma"], b["luma"]]}
        if a["share"] >= cfg["neutral_min_share"] and b["share"] >= cfg["neutral_min_share"]:
            row["cast_delta"] = cast_delta(a["neutral"], b["neutral"])
            if c.get("lighting_change"):  # scenes lit differently, exempt for its stated reason
                row["cast_exempt"] = c["lighting_change"]
                cast_exempt.append({"t": c["t"], "why": c["lighting_change"], "delta": row["cast_delta"]})
            elif row["cast_delta"] > cfg["cast_delta_max"] + EPS:
                cast_bad.append(c["t"])
        else:
            row["cast_delta"] = None
            row["cast_why"] = "too few near-neutral pixels on a side"
        lo, hi = sorted((max(a["luma"], cfg["luma_floor"]), max(b["luma"], cfg["luma_floor"])))
        row["exposure_ratio"] = round(hi / lo, 3)
        if c.get("light_beat"):  # a deliberate light change, exempt for its stated reason
            row["exposure_exempt"] = c["light_beat"]
            exempt.append({"t": c["t"], "why": c["light_beat"], "ratio": row["exposure_ratio"]})
        elif row["exposure_ratio"] > cfg["exposure_ratio_max"] + EPS:
            exp_bad.append(c["t"])
        rows.append(row)
    judged = [r["cast_delta"] for r in rows if r["cast_delta"] is not None and "cast_exempt" not in r]
    cg = (footage or {}).get("kind") == "cg"
    parts = {
        "cast": (na(footage.get("why") or "CG/screen-capture footage: palette is art direction",
                    content_types=footage.get("content_types"), source=footage.get("source"),
                    max_delta=max(judged) if judged else None) if cg else
                 na("no cut with near-neutral pixels on both sides", exempt=cast_exempt) if not judged else
                 ok(not cast_bad, failed_cuts_sec=cast_bad, max_delta=max(judged), limit=cfg["cast_delta_max"],
                    exempt=cast_exempt)),
        "exposure": ok(not exp_bad, failed_cuts_sec=exp_bad,
                       max_ratio=max([r["exposure_ratio"] for r in rows if "exposure_exempt" not in r] or [0.0]),
                       limit=cfg["exposure_ratio_max"], exempt=exempt),
    }
    return combine(parts, cuts=rows)


def border_excess(pic: np.ndarray, cfg: dict) -> float:
    """Share of near-black pixels in the outer strips of the picture minus that share inside it: a stabiliser that
    moved the frame past its zoom margin leaves a black wedge at an edge (0 or less = no border)."""
    y = pic.astype(np.float32) @ LUMA709 / 255.0
    h, w = y.shape
    b = max(1, int(round(min(h, w) * cfg["border_share"])))
    dark = y < cfg["black_luma"]
    strips = [dark[:b], dark[-b:], dark[:, :b], dark[:, -b:]]
    inner = dark[b:-b, b:-b] if h > 2 * b and w > 2 * b else dark
    return round(max(float(s_.mean()) for s_ in strips) - float(inner.mean()), 4)


def stabilised_slots(rep: dict) -> list[int]:
    return [k for k, s in enumerate(rep["slots"])
            if (((s.get("render") or {}).get("recovery") or {}).get("stabilise") or {}).get("applied", True)
            and ((s.get("render") or {}).get("recovery") or {}).get("stabilise")]


def pq16_stabilised(rep: dict, excess: dict[int, list[float]], cfg: dict,
                    exact: dict[int, float | None] | None = None) -> dict:
    """PQ-16: no stabilisation border in the slots the render stabilised (render.recovery.stabilise).

    A slot whose transform file is kept is judged on its exact border (restore.stab_border, re-measured here as
    crop=black vs crop=keep) against max_exact_border. The dark-pixel border_excess stays in the record but decides
    only slots without a kept transform, because dark content such as a black dashboard reads as a border there."""
    stab = stabilised_slots(rep)
    if not stab:
        return {"pass": None, "why": "no slot stabilised"}
    exact = {k: v for k, v in (exact or {}).items() if v is not None}
    worst = {k: max(excess.get(k) or [0.0]) for k in stab}
    bad = [k for k in stab if (exact[k] > cfg["max_exact_border"] + EPS if k in exact
                               else worst[k] > cfg["max_border_excess"] + EPS)]
    return ok(not bad, stabilised_slots=stab, exact_border=exact, max_exact_border=cfg["max_exact_border"],
              border_excess=worst, failed_slots=bad, limit=cfg["max_border_excess"],
              judged_on={k: "exact" if k in exact else "dark-pixel strips" for k in stab})


def exact_borders(db, rep: dict, creative_dir: Path, cfg: dict) -> dict[int, float | None]:
    """Re-measure each stabilised slot's exact border from its kept transform (work/vidstab/<trf>)."""
    from app.core import storage
    from app.models import Clip, Media, Shot
    from app.p5_render.restore import stab_border

    out: dict[int, float | None] = {}
    for k in stabilised_slots(rep):
        s = rep["slots"][k]
        st = s["render"]["recovery"]["stabilise"]
        trf = creative_dir / "work" / "vidstab" / str(st.get("trf") or "")
        if not st.get("trf") or not trf.is_file() or st.get("border_crop_px") is None:
            continue
        clip = db.get(Clip, s["clip_id"])
        media = db.get(Media, db.get(Shot, clip.shot_id).media_id) if clip else None
        if media is None:
            continue
        out[k] = stab_border(storage.abspath(media.file_path), trf, st, float(st["v_in"]), float(st["v_len"]),
                             tuple(st["border_crop_px"]), cfg)
    return out


def _version_tuple(v: str | None) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in str(v).split("."))
    except ValueError:
        return ()


def review_answers(review: dict | None, min_instruction: str) -> tuple[dict[str, str] | None, dict, str | None]:
    """The structure.* answers of a final-video review, its trace and the reason when it cannot be used.

    The trace holds model_version, the instruction version and the stored rationales (R8). Reviews made with an
    instruction older than `min_instruction` have no structure answers."""
    if not review or review.get("status") != "done":
        return None, {}, "no final-video review for this creative (run final_video_review 1.2)"
    ver = (review.get("versions") or {}).get("instruction") or ""
    num = ver.rsplit("@", 1)[-1]  # Instruction.tag: "final_video_review.md@1.2"
    trace = {"model_version": review.get("model_version"), "instruction": ver,
             "settings": (review.get("versions") or {}).get("final_video_review"),
             "generated_at": review.get("generated_at")}
    ans = {k.split(".", 1)[1]: v for k, v in (review.get("answers") or {}).items() if k.startswith("structure.")}
    if not ans or _version_tuple(num) < _version_tuple(min_instruction):
        return None, trace, f"final-video review older than instruction {min_instruction} (no structure answers)"
    return ans, {**trace, "rationales": review.get("rationales") or {}}, None


def pq_observed(check: str, answers: dict[str, str] | None, trace: dict, why: str | None, cfg: dict,
                **code_parts: dict) -> dict:
    """Judge PQ-2 / PQ-4 / PQ-10 from the model's fixed-choice observations; the model answers, code judges.

    One part per required answer (it must be one of the allowed options), an any_yes part when listed, plus code
    parts such as the PQ-10 end card length. Evidence kept: the answer, the group's rationale with its timestamp,
    model_version and the instruction version (R8)."""
    rule = cfg[check]
    parts: dict[str, dict] = dict(code_parts)
    if answers is None:  # code parts alone never pass an observation check: FAIL if one fails, else N/A
        parts["observed"] = na(why or "no observation")
        res = combine(parts, observed_by=trace or None)
        if res["pass"] is True:
            res["pass"] = None
        return res
    for q, allowed in rule["require"].items():
        a = answers.get(q)
        parts[q] = missing(f"structure.{q}") if a is None else ok(a in allowed, answer=a, allowed=allowed)
    if rule.get("any_yes"):
        yes = [q for q in rule["any_yes"] if answers.get(q) == "yes"]
        parts["any_angle"] = ok(bool(yes), yes=yes, of=rule["any_yes"])
    rat = (trace.get("rationales") or {}).get(rule["group"])
    return combine(parts, rationale=rat, observed_by={k: v for k, v in trace.items() if k != "rationales"})


SPLIT = "(no majority)"  # no answer reached the minimum votes; never an allowed answer


def vote(answer_sets: list[dict[str, str]], keys: Iterable[str], min_votes: int) -> dict[str, dict]:
    """Per question, the answer given by at least min_votes of the calls (pure).

    Returns {question: {answer, votes, answers}}; answer is None when no answer has enough votes, and answers lists
    every call's answer in call order."""
    out: dict[str, dict] = {}
    for q in keys:
        given = [a.get(q) for a in answer_sets]
        counts = Counter(x for x in given if x is not None)
        top, n = counts.most_common(1)[0] if counts else (None, 0)
        out[q] = {"answer": top if n >= min_votes else None, "votes": n, "answers": given}
    return out


def pq_voted(check: str, answer_sets: list[dict[str, str] | None], traces: list[dict], why: str | None, cfg: dict,
             **code_parts: dict) -> dict:
    """Judge an observed check on the majority answer of repeated final-video review calls.

    With `votes` configured, each question takes the answer given by at least votes.min_votes of votes.calls
    calls; a question without such an answer fails (SPLIT). With fewer usable calls the majority of those present
    counts and `votes.short` says so; a single call is judged by pq_observed alone. Each part keeps its votes and
    every call's answer, which fragile_parts reads."""
    rule = cfg[check]
    vcfg = rule.get("votes")
    usable = [(a, t) for a, t in zip(answer_sets, traces, strict=False) if a is not None]
    if not vcfg or len(usable) <= 1:
        a, t = usable[0] if usable else (None, traces[0] if traces else {})
        res = pq_observed(check, a, t, why, cfg, **code_parts)
        if vcfg and a is not None:
            res["votes"] = {"calls": 1, "required": vcfg["calls"], "short": vcfg["calls"] > 1}
        return res
    n = len(usable)
    need = vcfg["min_votes"] if n >= vcfg["calls"] else n // 2 + 1
    v = vote([a for a, _ in usable], list(rule["require"]), need)
    maj = {q: (x["answer"] if x["answer"] is not None else SPLIT) for q, x in v.items()}
    res = pq_observed(check, maj, usable[0][1], why, cfg, **code_parts)
    for q, x in v.items():
        if q in res.get("parts", {}):
            res["parts"][q].update(votes=x["votes"], answers=x["answers"], min_votes=need)
    res["votes"] = {"calls": n, "required": vcfg["calls"], "min_votes": need, "short": n < vcfg["calls"],
                    "observed_by": [{k: val for k, val in t.items() if k != "rationales"} for _, t in usable]}
    return res


def fragile_parts(check: dict) -> list[dict]:
    """The voted parts of a check that passed with exactly their minimum votes (e.g. 2/3 or 3/5).

    Reported as a warning for the plan owner, never a blocker."""
    lim = check.get("min_answer_votes")
    out = []
    for q, part in (check.get("parts") or {}).items():
        if not isinstance(part, dict):
            continue
        need, got, given = part.get("min_votes", lim), part.get("votes"), part.get("answers") or []
        if part.get("pass") is True and need and got is not None and got <= need and len(given) > need:
            out.append({"part": q, "votes": f"{got}/{len(given)}", "answers": given})
    return out


def n13_fragile(answer_sets: list[dict[str, str] | None], rule: dict) -> list[dict]:
    """N-13 cold-viewer answers that pass on call 1 but not on every usable call (warning only).

    N-13's gate is judged on call 1 alone; the repeat calls only flag answers that are fragile."""
    sets = [a for a in answer_sets if a is not None]
    if len(sets) < 2:
        return []
    out = []
    for q, allowed in rule["require"].items():
        if sets[0].get(q) in allowed:
            good = sum(a.get(q) in allowed for a in sets)
            if good < len(sets):
                out.append({"part": q, "votes": f"{good}/{len(sets)}", "answers": [a.get(q) for a in sets]})
    return out


def _keys(text: str, min_len: int) -> list[str]:
    from app.p5_render.overlays import lower_for

    return [k for k in ("".join(ch for ch in lower_for(w, "tr") if ch.isalnum()) for w in str(text).split())
            if len(k) >= min_len]


def _says(text: str, phrase_keys: list[str], n: int) -> bool:
    """Every word of the phrase appears in the text, by its first n letters (Turkish suffixes: telefonunu)."""
    words = _keys(text, 1)
    return bool(phrase_keys) and all(any(w[:n] == k[:n] for w in words) for k in phrase_keys)


def n13_fact_keys(fact_text: list[str], cfg: dict) -> set[str]:
    """The keywords N-13 matches headlines against.

    Every word of at least n13.min_keyword_len letters of the verified facts, product name, brand, tagline and
    category noun (Turkish lower-case, letters and digits). The planning recheck calls this function rather than
    copying it."""
    return {k for f in fact_text or [] for k in _keys(f, cfg["min_keyword_len"])}


def _names_fact(words: list[str], fact_keys: set[str], n: int) -> str | None:
    """The first word that shares its first n letters with a fact keyword (prompt_pattern's match), else None."""
    return next((w for w in words if any(w[:n] == f[:n] for f in fact_keys)), None)


def n13_count_exemption(text: str, fact_keys: set[str], cfg: dict) -> dict | None:
    """Why a headline that opens with a count (n13.count_pattern) still carries content, else None.

    Returns {"by": "idiom", "idiom": ...} when its words begin with a listed n13.count_idioms phrase (whole words,
    Turkish lower-case: "Bir adım önde"), or {"by": "fact keyword", "word": ...} when a word after the count names
    a verified fact ("3 reasons: deep runs"). None when the text has no count or a bare one ("3 things")."""
    m = re.compile(cfg["count_pattern"], re.IGNORECASE).search(text)
    if not m:
        return None
    words = _keys(text, 1)
    for idiom in cfg.get("count_idioms") or []:
        iw = _keys(idiom, 1)
        if iw and words[:len(iw)] == iw:
            return {"by": "idiom", "idiom": idiom}
    w = _names_fact(_keys(text[m.end():], cfg["min_keyword_len"]), fact_keys, cfg["min_keyword_len"])
    return {"by": "fact keyword", "word": w} if w else None


def n13_content_free(text: str, fact_keys: set[str], cfg: dict) -> str | None:
    """Why one headline is content-free for N-13 no_content_free, else None.

    "a bare count" is count_pattern without a n13_count_exemption; "a prompt with no fact keyword" is prompt_pattern
    with no word naming a fact. The planning recheck calls this same function with the same n13 settings."""
    n = cfg["min_keyword_len"]
    if re.compile(cfg["count_pattern"], re.IGNORECASE).search(text):
        return None if n13_count_exemption(text, fact_keys, cfg) else "a bare count"
    if re.compile(cfg["prompt_pattern"], re.IGNORECASE).search(text) and not _names_fact(_keys(text, n), fact_keys, n):
        return "a prompt with no fact keyword"
    return None


def n13_code(rep: dict, vo_words: list | None, card: float | None, duration: float, cfg: dict, category: dict,
             brand: str | None, fact_text: list[str]) -> dict[str, dict]:
    """The code-judged parts of N-13 (creative review rules 2 and 6).

    A headline names the category by category_by_sec; the brand is spoken or shown by brand_by_sec; no footage
    stretch runs over max_untexted_sec without a headline; no headline is content-free (a bare count, or a prompt
    with no fact keyword)."""
    n = cfg["prefix_letters"]
    heads = sorted(((float(tl["layer"]["start"]), float(tl["layer"]["end"]), str(s.get("on_screen_text") or ""))
                    for _, s, tl in headline_slots(rep)), key=lambda x: x[0])
    clean = [(a, b, t.replace("*", "")) for a, b, t in heads]
    ck = _keys(category.get("phrase") or "", 1)
    first_cat = next((a for a, _, t in clean if _says(t, ck, n)), None)
    parts = {"category_by": (missing("no category noun (brand_kit.category_noun or the product name)") if not ck else
                             ok(first_cat is not None and first_cat <= cfg["category_by_sec"] + EPS,
                                first_at=first_cat, by_sec=cfg["category_by_sec"], noun=category.get("phrase"),
                                source=category.get("source")))}
    bk = _keys(brand or "", 1)
    shown = next((a for a, _, t in clean if _says(t, bk, n)), None)
    spoken = next((float(s) for t, s, _e in vo_words or [] if bk and _says(str(t), bk[:1], n)), None)
    first_brand = min([x for x in (shown, spoken) if x is not None], default=None)
    parts["brand_by"] = (missing("no brand name") if not bk else
                         ok(first_brand is not None and first_brand <= cfg["brand_by_sec"] + EPS, shown_at=shown,
                            spoken_at=spoken, by_sec=cfg["brand_by_sec"], brand=brand))
    end = card if card is not None else duration
    marks = sorted((max(0.0, a), min(b, end)) for a, b, _ in clean if a < end)
    free, t0 = [], 0.0
    for a, b in marks + [(end, end)]:
        if a - t0 > cfg["max_untexted_sec"] + EPS:
            free.append([round(t0, 2), round(a, 2)])
        t0 = max(t0, b)
    parts["text_gaps"] = ok(not free, untexted=free, max_sec=cfg["max_untexted_sec"], until=round(end, 3))
    facts = n13_fact_keys(fact_text, cfg)
    empty, freed = [], []
    for a, _, t in clean:
        why = n13_content_free(t, facts, cfg)
        if why:
            empty.append({"text": t, "at": round(a, 2), "why": why})
        elif (ex := n13_count_exemption(t, facts, cfg)) is not None:
            freed.append({"text": t, "at": round(a, 2), **ex})  # a count read as content, with its reason
    parts["no_content_free"] = ok(not empty, content_free=empty, **({"count_with_content": freed} if freed else {}))
    return parts


def _window_moments(moments: list[dict], w0: float, w1: float, pad: float) -> list[dict]:
    """The per-moment answers inside a clip window (clip seconds, widened by pad); the nearest one when none is."""
    inside = [m for m in moments if w0 - pad - EPS <= float(m["t"]) <= w1 + pad + EPS]
    return inside or [min(moments, key=lambda m: abs(float(m["t"]) - (w0 + w1) / 2))]


def n13_hero_clip(rep: dict, clips: dict[int, dict], card: float | None, cfg: dict,
                  vertical: str | None = None) -> dict:
    """N-13 hero_clip (creative review rule 8): the last footage slot before the end card shows the product in use.

    The product must be in use, with no hand over it and not turned away. `clips` maps clip_id to {"tags": CLIP.tags,
    "start": CLIP.start_time, "hand_moments", "facing_moments"}, the moments being
    analysis_meta.clip_state.indicators.<indicator>.moments or None. product_in_use is the clip tag ("no_to_yes"
    fails).
    The hand is judged on the slot's own window when the clip has per-moment answers ([{t, value}] in clip
    seconds): any "yes" moment within the window, widened by hand_window_pad_sec, fails; with no moment in it, the
    nearest one decides. Without moments the clip tag decides. An absent tag is missing and holds the gate.
    Facing: any window moment in n13.facing_fail_on ("no") fails; "partly" passes and is left to the observed
    cold_front_last. Without facing moments it is not judged here, since the clip tag describes the clip's end.
    N/A for a vertical in n13.hero_na_verticals (via selection.vertical_of of CATEGORY.conversion_type), whose
    products are not physical; the observed cold_hero_last and cold_front_last still judge the last shot."""
    if vertical is not None and vertical in (cfg.get("hero_na_verticals") or []):
        return na(f"vertical {vertical!r}: no physical product in use to tag (n13.hero_na_verticals)",
                  vertical=vertical)
    end = card if card is not None else math.inf
    foot = [s for s in rep.get("slots") or [] if s.get("clip_id") is not None and float(s["output_in"]) < end - EPS]
    if not foot:
        return na("no footage slot before the end card")
    last = foot[-1]
    cid = int(last["clip_id"])
    c = clips.get(cid) or {}
    tags = c.get("tags") or {}
    want = cfg["hero_tags"]
    hand_m, face_m = c.get("hand_moments"), c.get("facing_moments")
    need = [k for k in want if k != "hand_occludes_product" or not hand_m]
    absent = [k for k in need if k not in tags]
    where = {"clip_id": cid, "slot_id": last.get("slot_id")}
    if absent:
        return missing(f"CLIP.tags {absent} of clip {cid} (clip_state 1.1)", **where)
    seen = {k: tags[k] for k in need}
    good = all(seen[k] in want[k] for k in need)
    if hand_m or face_m:
        a = last.get("render_in", last.get("source_in"))
        b = last.get("render_out", last.get("source_out"))
        if a is None or b is None or c.get("start") is None:
            return missing(f"source window of slot {last.get('slot_id')} or start of clip {cid}", **where)
        pad = cfg["hand_window_pad_sec"]
        w0, w1 = float(a) - float(c["start"]), float(b) - float(c["start"])
        o0, o1 = float(last["output_in"]), float(last.get("output_out") or math.inf)
        if card is not None and o1 > card > o0 and math.isfinite(o1):  # only the footage seen before the card
            w1 = w0 + (w1 - w0) * (card - o0) / (o1 - o0)
        where["window_clip_sec"] = [round(w0, 2), round(w1, 2)]
        if hand_m:
            inside = _window_moments(hand_m, w0, w1, pad)
            hand = "yes" if any(m.get("value") == "yes" for m in inside) else "no"
            seen["hand_occludes_product"] = hand
            good = good and hand in want["hand_occludes_product"]
            where["hand_moments"] = inside
        if face_m:
            inside = _window_moments(face_m, w0, w1, pad)
            bad = [m for m in inside if m.get("value") in cfg["facing_fail_on"]]
            seen["product_facing_viewer"] = [m.get("value") for m in inside]
            good = good and not bad
            where |= {"facing_moments": inside, "facing_fail_on": cfg["facing_fail_on"]}
    return ok(good, tags=seen, allowed=want, **where)


def _split_after(words: list, marks: tuple[str, ...]) -> list[list]:
    """Groups of words, each ending after a word whose text (closing quotes stripped) ends with one of `marks`."""
    out, cur = [], []
    for w in words:
        cur.append(w)
        if marks and str(w[0]).rstrip("\"'»)”’").endswith(marks):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def _text_span(g: list) -> tuple[str, float, float]:
    return " ".join(str(w[0]) for w in g), float(g[0][1]), max(float(w[2]) for w in g)


def take_sentence_words(words: list) -> list[list]:
    """The words of each sentence of a take, split after a word ending in . ! ? or an ellipsis.

    Same rule as the audio module's naturalness.sentence_spans."""
    return _split_after(sorted(words or [], key=lambda w: float(w[1])), (".", "!", "?", "…"))


def take_sentences(words: list) -> list[tuple[str, float, float]]:
    """(text, start, end) of each sentence of a take."""
    return [_text_span(g) for g in take_sentence_words(words)]


def n13_say_show(rep: dict, words: list | None, card: float | None, facts: list[tuple[str, str, list[str]]],
                 shows: dict[int, list | None], overrides: list[dict] | None, cfg: dict,
                 clause_marks: list[str] | None = None) -> dict:
    """N-13 say_show (creative review rule 5): say a fact only while footage shows it.

    Every take sentence that names a verified fact (selection say_show spoken patterns) must be spoken at least
    say_show_min_share of its time over footage slots before the end card whose clip shows that fact
    (CLIP.tags features_visible; a clip without the key does not count), or that an editor's logged override
    (plan_meta.say_show_overrides {clip_id, fact_id}) counts. Measured on the take's word times and the rendered
    slots, not the planning estimate. `facts`: (id, PROJECT.facts string, spoken patterns).
    A sentence is cut into clauses after each word ending in a clause mark (";" ":", the mark staying with the
    clause before it). The measured span runs from the first clause naming the fact to the last, so an offer or CTA
    clause shown on the end card does not dilute the fact; when no single clause names it, the whole sentence
    counts."""
    from app.p4_planning.narration import fold

    if not words:
        return na("no voiceover take words")
    if not facts:
        return na("no verified fact has a say_show pattern")
    end = card if card is not None else math.inf
    foot = [(k + 1, s) for k, s in enumerate(rep.get("slots") or []) if s.get("clip_id") is not None
            and float(s["output_in"]) < end - EPS]
    ov = {(int(o["clip_id"]), o["fact_id"]): o for o in overrides or [] if o.get("clip_id") is not None
          and o.get("fact_id") and str(o.get("reason") or "").strip()}
    rows = []
    marks = tuple(clause_marks or ())
    for i, sw in enumerate(take_sentence_words(words)):
        text, a0, b0 = _text_span(sw)
        low = fold(text)
        clauses = _split_after(sw, marks)
        for fid, fact, pats in facts:
            kw = next((m.group(0) for pt in pats if (m := re.search(pt, low))), None)
            if kw is None:
                continue
            hit = [k for k, c in enumerate(clauses) if any(re.search(pt, fold(_text_span(c)[0])) for pt in pats)]
            part = [w for c in clauses[hit[0]: hit[-1] + 1] for w in c] if hit else sw
            ptext, a, b = _text_span(part)
            shown, unknown, showing, used = 0.0, [], [], {}
            for n, sl in foot:
                lo, hi = max(a, float(sl["output_in"])), min(b, float(sl["output_out"]), end)
                cid = int(sl["clip_id"])
                have = shows.get(cid)
                o = ov.get((cid, fid))
                yes = o is not None or (have is not None and fact in have)
                if yes:
                    showing.append(n)
                if hi <= lo:
                    continue
                if o is not None:
                    used[str(n)] = {"clip_id": cid, "reason": o["reason"], "by": o.get("user_id"),
                                    "at": o.get("at"), "source": o.get("source")}
                if yes:
                    shown += hi - lo
                elif have is None:
                    unknown.append(n)
            share = shown / (b - a) if b > a else 0.0
            row = {"sentence": i, "text": text, **({"clause": ptext} if ptext != text else {}), "id": fid,
                   "fact": fact, "keyword": kw,
                   "spoken": [round(a, 2), round(b, 2)], "shown_sec": round(shown, 2), "share": round(share, 3),
                   "min_share": cfg["say_show_min_share"], "showing_slots": showing, "unobserved_slots": unknown,
                   "pass": share >= cfg["say_show_min_share"] - EPS}
            if used:
                row["overrides"] = used  # an editor's logged decision counted this clip (named in the record)
            rows.append(row)
    if not rows:
        return na("no take sentence names a verified fact")
    return ok(all(r["pass"] for r in rows), rows=rows, failed=[r for r in rows if not r["pass"]] or None)


def category_noun(kit: dict | None, product_name: str | None, cfg: dict) -> dict:
    """The category noun N-13 looks for: brand_kit.category_noun, else the last words of the product name (Turkish
    and English product titles end on their category: "... Telefon Tutucu")."""
    v = ((kit or {}).get("category_noun") or "").strip()
    if v:
        return {"phrase": v, "source": "brand_kit.category_noun"}
    words = [w for w in str(product_name or "").split() if any(ch.isalpha() for ch in w)]
    if not words:
        return {"phrase": None, "source": None}
    return {"phrase": " ".join(words[-cfg["name_tail_words"]:]),
            "source": f"BRIEF.product_name, last {cfg['name_tail_words']} words"}


def n13_comprehension(answers: dict[str, str] | None, trace: dict, why: str | None, ocfg: dict,
                      code: dict[str, dict]) -> dict:
    """N-13 cold-viewer comprehension: the model's cold-viewer answers plus the code parts.

    The answers are judged by the pq_observed N-13 rule, where `partly` fails as in N-11. A review made before the
    cold-viewer questions existed leaves the observed parts missing."""
    rule = ocfg["N-13"]
    num = str(trace.get("instruction") or "").rsplit("@", 1)[-1]
    if answers is not None and _version_tuple(num) < _version_tuple(rule["min_instruction"]):
        answers, why = None, f"final-video review older than instruction {rule['min_instruction']} (no cold answers)"
    res = pq_observed("N-13", answers, trace, why, ocfg, **code)
    if answers is not None and rule.get("record"):  # kept for the record, never a blocker
        res["recorded"] = {q: answers.get(q) for q in rule["record"]}
    if answers is None:
        res["missing"] = True  # not observed: blocks (release missing_blocks)
    rat = (trace.get("rationales") or {}).get(rule["group"]) or {}
    if rat:
        res["one_phrase"] = rat.get("text")  # the cold viewer's own words, kept for the record (R8)
    return res


def pq18_clips(rep: dict, screen: dict[int, dict | None], card: float | None) -> dict:
    """PQ-18 clip part: the recording_artifact answer on every footage clip before the end card.

    `screen` maps clip_id to CLIP.analysis_meta.screen_content or None. A "yes" fails; analysis excludes such clips,
    so this catches a plan built before the answer existed. A failed screen check (value None with an "error",
    excluded by the third_party gate) fails closed. A clip without the key is listed as unchecked, never a failure.
    N/A when no footage clip has an answer."""
    end = card if card is not None else math.inf
    foot = sorted({int(x["clip_id"]) for x in rep.get("slots") or []
                   if x.get("clip_id") is not None and float(x["output_in"]) < end - EPS})
    if not foot:
        return na("no footage slot before the end card")
    bad, failed, unchecked = [], [], []
    for cid in foot:
        sc = screen.get(cid) or {}
        ra = sc.get("recording_artifact")
        if isinstance(ra, dict) and ra.get("value") == "yes":
            bad.append({"clip_id": cid, "at_sec": ra.get("at_sec"), "reason": ra.get("reason")})
        elif sc.get("value") is None and sc.get("error"):
            failed.append({"clip_id": cid, "error": str(sc["error"])[:200]})
        elif not (isinstance(ra, dict) and ra.get("value") == "no"):
            unchecked.append(cid)
    if not bad and not failed and len(unchecked) == len(foot):
        return na("no footage clip answered under screen_content 1.2 (unchecked)", unchecked=unchecked)
    return ok(not bad and not failed, artifact=bad, check_failed=failed, unchecked=unchecked,
              clean=len(foot) - len(bad) - len(failed) - len(unchecked))


def pq18_integrity(answers: dict[str, str] | None, trace: dict, ocfg: dict, clips: dict) -> dict:
    """PQ-18 frame integrity: the clip part decides; the whole-ad observation is advisory.

    The model's recording_artifact answer on the whole ad is recorded with its rationale but never judged, because
    it proved unreliable (a 1.9 s damaged stretch read "no"). A review older than min_instruction records nothing."""
    rule = ocfg["PQ-18"]
    res = combine({"clips": clips})
    num = str(trace.get("instruction") or "").rsplit("@", 1)[-1]
    if answers is None or _version_tuple(num) < _version_tuple(rule["min_instruction"]):
        res["observed_advisory"] = None
    else:
        res["observed_advisory"] = {"answers": {q: answers.get(q) for q in rule["record"]},
                                    "rationale": (trace.get("rationales") or {}).get(rule["group"]),
                                    "observed_by": {k: v for k, v in trace.items() if k != "rationales"}}
    return res


def rebased_of(rep: dict, action: str) -> list[dict]:
    """The plan's settings re-stamps as {at, reason, changed: {setting: [from, to]}}.

    Read from the report's change_log entries with the given `action` (planning rebase_versions). Shown, never
    judged here."""
    out = []
    for e in rep.get("change_log") or []:
        if not isinstance(e, dict) or e.get("action") != action:
            continue
        old, new = e.get("from") or {}, e.get("to") or {}
        out.append({"at": e.get("at"), "reason": e.get("reason"),
                    "changed": {k: [old.get(k), new.get(k)] for k in sorted(set(old) | set(new))
                                if old.get(k) != new.get(k)}})
    return out


def narration_stamp_part(narr: dict[int, dict]) -> dict:
    """PQ-14 narration_settings: every voiced creative's narration carries one settings stamp.

    ``narr[cid]`` = {voiced, text_match, restamp: planning restamp_narration result or None}. A creative without a
    voiceover is skipped. A voiced creative fails when its plan's voiceover text no longer matches the rendered
    script (stale render, rebuild) or when the re-stamp is refused (its checks fail at the current settings); the
    stamps of the rest must be equal. Re-stamps made by this run are listed under ``restamped``."""
    voiced = {cid: n for cid, n in narr.items() if n.get("voiced")}
    if not voiced:
        return na("no voiced creative in the set")
    stale = sorted(cid for cid, n in voiced.items() if n.get("text_match") is False)
    refused = {cid: (n.get("restamp") or {}).get("why") for cid, n in voiced.items()
               if n.get("text_match") is not False and not (n.get("restamp") or {}).get("current")}
    stamps = {cid: (n.get("restamp") or {}).get("settings_versions") for cid, n in voiced.items()
              if cid not in stale and cid not in refused}
    keys = sorted(set().union(*[set(s or {}) for s in stamps.values()])) if stamps else []
    differing = {k: {cid: (s or {}).get(k) for cid, s in stamps.items()} for k in keys
                 if len({(s or {}).get(k) for s in stamps.values()}) > 1}
    restamped = sorted(cid for cid, n in voiced.items() if (n.get("restamp") or {}).get("restamped"))
    return ok(not stale and not refused and not differing, voiced=sorted(voiced), stale_render=stale,
              refused=refused, differing=differing, restamped=restamped)


def narration_stamps(db, reports: dict[int, dict], reason: str, restamp=None) -> dict[int, dict]:
    """IO for narration_stamp_part: per creative, whether it is voiced, whether the plan's voiceover text still
    matches the rendered script, and the p4_planning restamp_narration result (free: no model call; it writes only when
    the stamp is missing or older and the checks pass at the current settings, and logs narration_restamp)."""
    from app.models import Plan

    if restamp is None:
        from app.p4_planning.narration import restamp_narration as restamp
    out: dict[int, dict] = {}
    for cid, rep in reports.items():
        plan = db.get(Plan, rep["plan_id"]) if rep.get("plan_id") else None
        v = ((plan.plan_meta or {}).get("voiceover") or {}) if plan is not None else {}
        script = flatten_text((rep.get("audio") or {}).get("voiceover_script"))
        text = v.get("text") or ""
        if not script and not text:
            out[cid] = {"voiced": False}
            continue
        match = normalise_text(script) == normalise_text(text)
        out[cid] = {"voiced": True, "text_match": match,
                    "restamp": restamp(db, rep["plan_id"], reason=reason) if match and plan is not None else None}
    return out


def pq14_set(reports: dict[int, dict], cfg: dict | None = None, narration: dict[int, dict] | None = None) -> dict:
    """PQ-14: one code version and one settings state for the whole set (R8).

    The settings_versions part also lists every plan re-stamp under ``rebased``: a plan built under older planning
    settings that passed recheck at the current ones. This is information only; the verdict is unchanged. With
    ``narration`` (narration_stamps), the narration_settings part requires one narration settings stamp."""
    builds = {cid: rep.get("build") for cid, rep in reports.items()}
    parts: dict[str, dict] = {}
    no_build = [cid for cid, b in builds.items() if not isinstance(b, dict)]
    for key in ("code_fingerprint", "settings_fingerprint"):
        if no_build:
            parts[key] = missing(f"build.{key} on creatives {no_build}")
            continue
        vals = {cid: b.get(key) for cid, b in builds.items()}
        parts[key] = ok(len(set(vals.values())) == 1 and None not in vals.values(), values=vals)
    sv = {cid: json.dumps(rep.get("settings_versions") or {}, sort_keys=True) for cid, rep in reports.items()}
    diff: dict[str, dict] = {}
    keys = set().union(*[set((rep.get("settings_versions") or {}).keys()) for rep in reports.values()])
    for k in sorted(keys):
        vals = {cid: (rep.get("settings_versions") or {}).get(k) for cid, rep in reports.items()}
        if len(set(vals.values())) > 1:
            diff[k] = vals
    action = (cfg or {}).get("rebase_action", "rebase_versions")
    rebased = {cid: r for cid, rep in reports.items() if (r := rebased_of(rep, action))}
    parts["settings_versions"] = ok(len(set(sv.values())) == 1, differing=diff, rebased=rebased)
    if narration is not None:
        parts["narration_settings"] = narration_stamp_part(narration)
    return combine(parts, creatives=sorted(reports))


def rebased_line(pq14: dict) -> str | None:
    """One console line of the PQ-14 re-stamps, None when no plan was re-stamped."""
    reb = ((pq14.get("parts") or {}).get("settings_versions") or {}).get("rebased") or {}
    if not reb:
        return None
    return "; ".join(f"c{cid} " + ", ".join(f"{k} {a}->{b}" for e in recs for k, (a, b) in e["changed"].items())
                     + f" ({recs[-1]['at'][:16] if recs[-1].get('at') else '?'})" for cid, recs in sorted(reb.items()))


# ---------------------------------------------------------------------------------------------------------------
# FFmpeg IO
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    duration: float
    has_audio: bool


def probe(path: str) -> VideoInfo:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,r_frame_rate",
                        "-show_entries", "format=duration", "-of", "json", path],
                       capture_output=True, text=True, check=True)
    doc = json.loads(r.stdout)
    vs = next(s for s in doc["streams"] if s.get("codec_type") == "video")
    num, den = (vs.get("r_frame_rate") or "30/1").split("/")
    return VideoInfo(path=path, width=int(vs["width"]), height=int(vs["height"]),
                     fps=float(num) / float(den or 1), duration=float(doc["format"]["duration"]),
                     has_audio=any(s.get("codec_type") == "audio" for s in doc["streams"]))


def iter_frames(path: str, width: int, height: int, indices: Iterable[int]) -> Iterator[tuple[int, np.ndarray]]:
    """Full-size RGB frames at the given frame numbers, in one decode pass, one frame in memory at a time."""
    idx = sorted(set(int(i) for i in indices if i >= 0))
    if not idx:
        return
    expr = "+".join(f"eq(n,{i})" for i in idx)
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", f"select='{expr}'", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size = width * height * 3
    from app.p5_render.ffmpeg import capped

    with subprocess.Popen(capped(cmd), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        assert proc.stdout is not None
        for i in idx:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield i, np.frombuffer(buf, np.uint8).reshape(height, width, 3)
        proc.stdout.close()
        proc.wait()


def scan_gray(path: str, fps: float, width: int, src_w: int, src_h: int) -> np.ndarray:
    """Gray proxy frames (n, h, width) at `fps` for the frame-difference scan."""
    h = max(2, int(round(src_h * width / src_w)))
    from app.p5_render.ffmpeg import capped

    r = subprocess.run(capped(["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={fps},format=gray,scale={width}:{h}",
                               "-f", "rawvideo", "-"]), capture_output=True, check=True)
    n = len(r.stdout) // (width * h)
    return np.frombuffer(r.stdout[: n * width * h], np.uint8).reshape(n, h, width)


def measure_loudness(path: str) -> tuple[float | None, float | None]:
    r = subprocess.run(["ffmpeg", "-nostats", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True)
    return parse_ebur128(r.stderr)


def measure_onset(path: str, start: float, cfg: dict) -> float:
    r = subprocess.run(["ffmpeg", "-nostats", "-ss", f"{max(0.0, start):.3f}", "-t", f"{cfg['onset_probe_sec']}",
                        "-i", path, "-af", f"silencedetect=n={cfg['silence_db']}dB:d={cfg['silence_min_sec']}",
                        "-f", "null", "-"], capture_output=True, text=True)
    return first_sound_sec(r.stderr, cfg["onset_probe_sec"])


# ---------------------------------------------------------------------------------------------------------------
# headline geometry (re-laid out with the production text code)
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class HeadProbe:
    slot_index: int
    lines: list[str]
    block: list[int]
    needs_scrim: bool
    mask: np.ndarray | None = None  # glyph mask of the block rows (True = text)
    colours: list[tuple[int, ...]] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    contrasts: list[float] = field(default_factory=list)


def headline_probes(rep: dict, width: int, height: int, scfg: dict) -> list[HeadProbe]:
    from PIL import ImageFilter

    from app.core.rules import load_settings
    from app.p5_render.overlays import rgba
    from app.p5_render.style import text_style_spec
    from app.p5_render.textstyle import TextState, layout_text, render_state, size_floor

    tcfg = load_settings("text_styles")
    over_cfg = tcfg.get("over_picture_scrim")
    st = (rep.get("editing") or {}).get("style") or {}
    brand = st.get("brand") or {}
    fmt = aspect_label(width, height)
    side = int(((st.get("safe_zone") or {}).get("side") or 0.0) * width)
    out = []
    for k, s, tl in headline_slots(rep):
        if not tl.get("block") or not tl.get("text_style"):
            continue
        spec = {**text_style_spec(tl["text_style"]), "lang": st.get("language"), "keep_case": [rep.get("product")]}
        lay = layout_text(s["on_screen_text"], spec, min(width, height), width - 2 * side, True, rep.get("product"),
                          tcfg, size_floor(fmt, tcfg))
        lines = [" ".join(w.text for w in lay.words if w.line == li) for li in range(lay.n_lines)]
        b = [int(v) for v in tl["block"]]
        needs = (tl.get("size") or {}).get("where") == "over the picture" and tl.get("background") in over_cfg[
            "backgrounds"]
        hp = HeadProbe(slot_index=k, lines=lines, block=b, needs_scrim=needs)
        if needs and tl.get("scrim"):
            center = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            txt = render_state(lay, spec, brand, TextState(), (width, height), center, None)
            alpha = txt.getchannel("A").filter(ImageFilter.MaxFilter(scfg["mask_dilate_px"]))
            hp.mask = np.array(alpha)[b[1]:b[3]] > scfg["mask_alpha_min"]
            hp.colours = [rgba(spec["color"], 1.0, brand)]
            if lay.emphasis and spec["emphasis"]["mode"] == "color":
                hp.colours.append(rgba(spec["emphasis"]["color"], 1.0, brand))
            s0 = tl["layer"]["start"] + scfg["inset_sec"][0]
            s1 = tl["layer"]["end"] - scfg["inset_sec"][1]
            n = scfg["samples"]
            hp.times = ([s0 + (s1 - s0) * q / (n - 1) for q in range(n)] if s1 > s0 and n > 1
                        else [(tl["layer"]["start"] + tl["layer"]["end"]) / 2])
        out.append(hp)
    return out


def block_contrast(region: np.ndarray, mask: np.ndarray, colours: list[tuple[int, ...]], pct: float) -> float | None:
    """Lowest contrast of the text colours against the brightest footage (percentile) behind the block."""
    bg = lum_map(region)[~mask]
    if bg.size == 0:
        return None
    lb = float(np.percentile(bg, pct))
    return min(contrast_ratio(rel_lum(c), lb) for c in colours)


# ---------------------------------------------------------------------------------------------------------------
# contact sheet
# ---------------------------------------------------------------------------------------------------------------
def _font(path: str, size: int):
    from PIL import ImageFont

    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def contact_sheet(thumbs: list[tuple[Any, str]], header: str, failed: list[str], columns: int):
    """Grid of labelled thumbnails (PIL images of one size) under a header line and the failed checks."""
    from PIL import Image, ImageDraw

    small, big = _font(FONT_PATH, 14), _font(FONT_BOLD_PATH, 22)
    tw, th = thumbs[0][0].size if thumbs else (135, 240)
    lab_h, head_h = 18, 40 + 18 * len(failed)
    n_rows = (len(thumbs) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tw, head_h + n_rows * (th + lab_h)), (0, 0, 0))
    d = ImageDraw.Draw(sheet)
    d.text((6, 8), header, fill=(255, 255, 255), font=big)
    for i, line in enumerate(failed):
        d.text((6, 38 + 18 * i), f"FAIL {line}", fill=(255, 90, 90), font=small)
    for k, (img, label) in enumerate(thumbs):
        x, y = (k % columns) * tw, head_h + (k // columns) * (th + lab_h)
        sheet.paste(img, (x, y + lab_h))
        d.text((x + 3, y + 2), label, fill=(255, 220, 0), font=small)
    return sheet


def slot_at(slots: list[dict], t: float) -> tuple[int, dict] | None:
    return next(((k, s) for k, s in enumerate(slots) if s["output_in"] <= t < s["output_out"]), None)


# ---------------------------------------------------------------------------------------------------------------
# one creative
# ---------------------------------------------------------------------------------------------------------------
def _planned_clips(db, plan_id: int | None) -> list[int] | None:
    if plan_id is None:
        return None
    from sqlalchemy import select

    from app.models import Sequence, Slot

    rows = db.execute(select(Slot.clip_id).join(Sequence, Slot.sequence_id == Sequence.sequence_id)
                      .where(Sequence.plan_id == plan_id).order_by(Sequence.order_index, Slot.order_index)
                      ).scalars().all()
    return list(rows) or None


def _music_onset(db, rep: dict, video: VideoInfo, acfg: dict) -> tuple[float | None, dict]:
    """Onset of the music: on the music track from its edit in-point when the report names the file (the mix holds
    game sound too), else on the mix."""
    from app.core import storage
    from app.models import AudioFile

    items = audio_items(rep)
    if items is not None and not any(it.get("type") == "music" for it in items):
        return None, {"why": "no music item"}
    mix = ((rep.get("audio") or {}).get("mix") or {}).get("music") or []
    mus = mix[0] if mix else {}
    details: dict[str, Any] = {}
    if mus.get("audio_file_id"):
        af = db.get(AudioFile, mus["audio_file_id"])
        if af is not None and storage.abspath(af.file_path).is_file():
            seg0 = ((mus.get("edit") or {}).get("segments") or [{}])[0]
            src_in, dst0 = float(seg0.get("src_in", 0.0)), float(seg0.get("dst_start", 0.0))
            onset = dst0 + measure_onset(str(storage.abspath(af.file_path)), src_in, acfg)
            details.update(measured_on="music track", audio_file_id=af.audio_file_id, src_in=src_in, dst_start=dst0)
            return onset, details
    if not video.has_audio:
        return None, {"why": "no audio stream"}
    details["measured_on"] = "mix"
    return measure_onset(video.path, 0.0, acfg), details


def run_creative(db, cid: int, out_rel: str, hook_clip: int | None = None) -> dict:
    from app.core import storage
    from app.core.rules import load_settings
    from app.models import Creative
    from app.p5_render.overlays import rgba
    from app.p5_render.service import reading_sec

    qa = load_settings("qa")
    c = db.get(Creative, cid)
    if c is None or not c.file_path or not c.edit_report_path:
        raise SystemExit(f"creative {cid}: not found or not rendered")
    rep = json.loads(storage.abspath(c.edit_report_path).read_text(encoding="utf-8"))
    video = probe(str(storage.abspath(c.file_path)))
    W, H, fps = video.width, video.height, video.fps
    dur = float(rep["output"].get("duration_sec") or video.duration)
    slots = rep["slots"]
    ec = end_card_start(rep)
    tol_frames = int(qa.get("frame_tolerance_frames"))
    scan_cfg, sheet_cfg, scfg = qa.get("frame_scan"), qa.get("sheet"), qa.get("scrim_probe")
    rt = load_settings("text_styles").get("reading_time")
    checks: dict[str, dict] = {}

    # --- frame plan: one decode pass, handlers per frame number
    def fidx(t: float) -> int:
        return min(max(0, int(round(t * fps))), max(0, int(video.duration * fps) - 1))

    handlers: dict[int, list[Callable[[np.ndarray], None]]] = {}

    def want(t: float, fn: Callable[[np.ndarray], None]) -> None:
        handlers.setdefault(fidx(t), []).append(fn)

    edit = (rep.get("editing") or {}).get("edit") or {}
    bar = edit.get("progress_bar") or {}
    box = bar.get("box_px")
    until = float(bar.get("until") or 0.0)
    bar_rgb = rgba(bar.get("color") or "brand_primary", 1.0, ((rep.get("editing") or {}).get("style") or {}).get(
        "brand") or {})[:3]
    bar_cfg = qa.get("bar")
    tw = int(sheet_cfg["thumb_width"])
    th = max(2, int(round(H * tw / W)))
    sheet_ts = [round(float(t), 3) for t in np.arange(sheet_cfg["offset_sec"], dur, sheet_cfg["step_sec"])]
    thumbs: dict[float, Any] = {}
    bar_edges: dict[float, int] = {}

    def on_sheet(t: float) -> Callable[[np.ndarray], None]:
        def fn(fr: np.ndarray) -> None:
            from PIL import Image

            thumbs[t] = Image.fromarray(fr).resize((tw, th))
            if box and t < until:
                bar_edges[t] = bar_fill_edge(fr[(box[1] + box[3]) // 2], bar_rgb, bar_cfg["color_tolerance"])
        return fn

    for t in sheet_ts:
        want(t, on_sheet(t))

    rect = picture_rect(rep)
    top, height = rect if rect else (0, H)
    first: dict[str, float] = {}
    capb = caption_block(rep, qa.get("captions")["max_lines"])

    def text_cuts(k: int, t0: float, t1: float) -> list[tuple[int, int]]:
        """Source rows of slot k's headline layer and of the caption block when a phrase shows in [t0, t1)."""
        tl = text_layer(slots[k]) if slots else None
        box_ = tl["layer"].get("box") if tl else None
        return ([(int(box_[1]), int(box_[3]))] if box_ else []) + caption_rows_in(capb, t0, t1)

    first_cut = text_cuts(0, 0.0, 1.0 / fps) if slots else []

    def on_first(fr: np.ndarray) -> None:
        pic = fr[top:top + height]
        first["luma"] = mean_luma(pic)
        first["edge_picture"] = edge_energy(gray(pic))
        rows = rows_without(top, top + height, first_cut)  # the footage, not the headline or caption
        first["edge"] = edge_energy(gray(fr[rows])) if len(rows) >= 3 else first["edge_picture"]

    want(0.0, on_first)

    heads = headline_probes(rep, W, H, scfg)
    for hp in heads:
        for t in hp.times:
            def on_scrim(fr: np.ndarray, hp: HeadProbe = hp) -> None:
                b = hp.block
                cr = block_contrast(fr[b[1]:b[3]], hp.mask, hp.colours, scfg["background_percentile"])
                if cr is not None:
                    hp.contrasts.append(cr)
            want(t, on_scrim)

    lcfg = qa.get("pq9_layout")
    sharp: dict[int, float] = {}
    mid_edge: dict[int, float] = {}
    bands: dict[str, list[float]] = {}
    for k, s in enumerate(slots):
        tl = text_layer(s)
        cut = [(int(tl["layer"]["box"][1]), int(tl["layer"]["box"][3]))] if tl and tl["layer"].get("box") else []
        t_mid = (s["output_in"] + min(s["output_out"], ec if ec is not None else dur)) / 2
        cut_e = cut + caption_rows_in(capb, t_mid, t_mid + 1.0 / fps)

        def on_mid(fr: np.ndarray, k: int = k, cut: list = cut, cut_e: list = cut_e) -> None:
            rows = rows_without(top, top + height, cut)
            if len(rows) >= 3:
                sharp[k] = laplacian_var(gray(fr[rows]))
            rows_e = rows_without(top, top + height, cut_e)
            if len(rows_e) >= 3:
                mid_edge[k] = edge_energy(gray(fr[rows_e]))
            if rect:
                for edge, v in band_edge_steps(fr, top, height, lcfg["band_strip_rows"]).items():
                    bands.setdefault(edge, []).append(v)
        want(t_mid, on_mid)

    # PQ-15: one frame each side of every cut between slots, footage rows only. The incoming probe stops before the
    # end card and both sides are measured on the same rows.
    ccfg15 = qa.get("pq15_colour")
    mcfg = load_settings("style").get("measure")
    cut_sides: dict[tuple[int, str], dict] = {}
    for k in range(1, len(slots)):
        T = float(slots[k]["output_in"])
        if ec is not None and T >= ec - EPS:
            break
        t_out, t_in = cut_probe_times(float(slots[k - 1]["output_in"]), T, float(slots[k]["output_out"]), ec, fps,
                                      ccfg15["probe_sec"])
        cut_rows = cut_rows_shared(text_cuts(k - 1, t_out, t_out + 1.0 / fps), text_cuts(k, t_in, t_in + 1.0 / fps))
        for side, t in (("out", t_out), ("in", t_in)):

            def on_cut(fr: np.ndarray, k: int = k, side: str = side, cut_rows: list = cut_rows) -> None:
                rows = rows_without(top, top + height, cut_rows)
                if len(rows) >= 3:
                    cut_sides[(k, side)] = cut_side(fr[rows], mcfg, tuple(ccfg15["exposure_trim"]))
            want(t, on_cut)

    # PQ-16: border check on frames of the stabilised slots
    c16 = qa.get("pq16_stabilised")
    excess: dict[int, list[float]] = {}
    for k, s in enumerate(slots):
        if not ((s.get("render") or {}).get("recovery") or {}).get("stabilise"):
            continue
        a, b = float(s["output_in"]), min(float(s["output_out"]), ec if ec is not None else dur)
        for q in c16["probe_shares"]:
            t = a + q * (b - a)

            def on_stab(fr: np.ndarray, k: int = k, cut_rows: list = text_cuts(k, t, t + 1.0 / fps)) -> None:
                rows = rows_without(top, top + height, cut_rows)
                if len(rows) >= 3:
                    excess.setdefault(k, []).append(border_excess(fr[rows], c16))
            want(t, on_stab)

    for i, fr in iter_frames(video.path, W, H, handlers):
        for fn in handlers[i]:
            fn(fr)

    # --- frame-difference scan (rows under the progress bar)
    sfps, sw = float(scan_cfg["fps"]), int(scan_cfg["width"])
    g = scan_gray(video.path, sfps, sw, W, H)
    skip = 0
    if box:
        skip = int(math.ceil(box[3] * g.shape[1] / H)) + int(scan_cfg["bar_margin_rows"])
    diffs = frame_diffs(g[:, skip:, :])

    def slot_diffs(proxy: np.ndarray, k: int) -> tuple[np.ndarray, int]:
        tl = text_layer(slots[k]) if slots else None
        s_ = slots[k] if slots else {"output_in": 0.0, "output_out": dur}
        caps = caption_rows_in(capb, float(s_["output_in"]), float(s_["output_out"]))  # no karaoke
        rows = footage_rows(rect, (tl["layer"].get("box") if tl else None), H, proxy.shape[1], skip, caps)
        return (frame_diffs(proxy[:, rows, :]) if len(rows) else diffs), len(rows)

    hook_diffs, hook_rows = slot_diffs(g, 0)
    close_diffs, close_rows = slot_diffs(g, len(slots) - 1)
    del g
    still_max = scan_cfg["still_max_diff"]

    # --- audio
    acfg = qa.get("pq11_audio")
    lufs, tp = measure_loudness(video.path) if video.has_audio else (None, None)
    onset, onset_details = _music_onset(db, rep, video, acfg)

    # --- layout and text checks
    ts_sorted = sorted(bar_edges)
    checks["bar"] = check_bar(box, W, ts_sorted, [bar_edges[t] for t in ts_sorted], until, ec, dur, bar_cfg)
    checks["one_rect"] = check_one_rect(slots)
    checks["reading_time_hold"], holds = check_reading_time_hold(
        slots, ec, lambda text: reading_sec(text, rt), qa.get("headline")["until_tolerance_sec"])
    head_rows = []
    for hp in heads:
        s = slots[hp.slot_index]
        tl = text_layer(s) or {}
        shown = tl["layer"]["end"] - tl["layer"]["start"]
        head_rows.append({"slot_index": hp.slot_index, "seq": s.get("sequence"),
                          "t": [round(tl["layer"]["start"], 2), round(tl["layer"]["end"], 2)],
                          "text": s.get("on_screen_text"), "lines": hp.lines, "font_px": tl.get("font_px"),
                          "where": (tl.get("size") or {}).get("where"), "background": tl.get("background"),
                          "scrim": bool(tl.get("scrim")), "scrim_needed": hp.needs_scrim,
                          "contrast_min": round(min(hp.contrasts), 2) if hp.contrasts else None,
                          "block": hp.block, "opaque": tl.get("opaque"), "shown_sec": round(shown, 2),
                          "words_per_sec": round(len((s.get("on_screen_text") or "").split()) / max(shown, EPS), 2)})
    checks["scrim_contrast"] = check_scrim_contrast(head_rows, scfg["min_contrast"])
    checks["text_clear_of_bar"] = check_text_clear_of_bar(rep, int(box[3]) if box else 0)
    checks["no_hyphen_break"] = check_no_hyphen_break({hp.slot_index: hp.lines for hp in heads})
    checks["text_size"] = check_text_size(rep, min(W, H), qa.get("headline")["min_font_share"])
    checks["caption_size"] = check_captions(rep, min(W, H), qa.get("captions"))
    used = [s["clip_id"] for s in slots]
    checks.update(check_clips(used, _planned_clips(db, rep.get("plan_id")), hook_clip))
    loud = check_loudness(lufs, tp, acfg)
    mon = check_music_onset(onset, acfg, **onset_details)
    checks["music_onset"] = mon
    checks["loudness"] = loud

    # --- PQ checks
    ref_edge = float(np.median(list(mid_edge.values()))) if mid_edge else None
    # footage below the close-up floor (the PQ-12 measure) is soft at its source: only added blur is judged
    room = closeup_room(rep, (W, H), qa.get("pq12_shot_variety")) if "build" in rep else {}
    p1cfg = qa.get("pq1_hook_motion")
    src_lim = ({"max_zoom_by_pixels": max(room.values()), "min_zoom": qa.get("pq12_shot_variety").get("min_zoom"),
                "min_ratio": round(p1cfg["first_edge_ratio"] ** 2, 4),
                "why": "source below the close-up floor (PQ-12): judged against the creative's own frames"}
               if room and max(room.values()) < qa.get("pq12_shot_variety").get("min_zoom", 0.0) - EPS else None)
    checks["PQ-1"] = pq1_hook_motion(hook_diffs, sfps, first.get("luma"), first.get("edge"), p1cfg, ref_edge,
                                     src_lim)
    checks["PQ-3"] = pq3_hook_opaque(rep, fps, tol_frames)
    checks["PQ-5"] = pq5_reading_time(rep, fps, tol_frames)
    checks["PQ-6"] = pq6_emphasis(rep, fps, tol_frames, qa.get("pq6_emphasis"))
    checks["PQ-7"] = pq7_rhythm(rep, diffs, sfps, fps, tol_frames, still_max, qa.get("pq7_rhythm"),
                                voice_led_of(db, rep))
    checks["PQ-8"] = pq8_closing(rep, close_diffs, sfps, still_max, qa.get("pq8_closing"))
    checks["PQ-9"] = pq9_layout(rep, checks["one_rect"], bands if rect else None, lcfg)
    tail = music_tail_of(rep, storage.abspath(Path(c.file_path).parent.as_posix()),
                         (rep.get("editing") or {}).get("end_card", {}).get("start") if isinstance(
                             (rep.get("editing") or {}).get("end_card"), dict) else None,
                         qa.get("pq11_music_tail"), float(load_settings("audio").get("music_ending")["hold_sec"]))
    checks["PQ-11"] = pq11_audio(rep, loud, mon, acfg, tail)
    checks["PQ-12"] = pq12_shot_variety(rep, qa.get("pq12_shot_variety"), (W, H))
    checks["PQ-13"] = pq13_picture(rep, sharp, qa.get("pq13_picture"), src_lim)
    checks["PQ-16"] = pq16_stabilised(rep, excess, c16, exact_borders(
        db, rep, storage.abspath(Path(c.file_path).parent.as_posix()), c16))
    checks["PQ-15"] = pq15_colour([{"t": round(float(slots[k]["output_in"]), 3), "slots": [k - 1, k],
                                    "out": cut_sides[(k, "out")], "in": cut_sides[(k, "in")],
                                    "light_beat": ((slots[k].get("render") or {}).get("grade") or {}).get("light_beat"),
                                    "lighting_change": ((slots[k].get("render") or {}).get("grade") or {}).get(
                                        "lighting_change")}
                                   for k in range(1, len(slots)) if (k, "out") in cut_sides
                                   and (k, "in") in cut_sides], ccfg15,
                                  (rep.get("editing") or {}).get("footage"))
    # --- observed by the model (final_video_review), judged here
    ocfg = qa.get("pq_observed")
    rpath = storage.abspath(f"{Path(c.file_path).parent.as_posix()}/quality_review.json")
    review = json.loads(rpath.read_text(encoding="utf-8")) if rpath.is_file() else None
    answers, trace, why = review_answers(review, ocfg["review_min_instruction"])
    checks["PQ-2"] = pq_observed("PQ-2", answers, trace, why, ocfg)
    # PQ-4 on the majority of the review calls (calls 2.. in quality_review.call<n>.json)
    from app.p3_analysis.creative_review import read_review as read_call

    n_calls = (ocfg["PQ-4"].get("votes") or {}).get("calls", 1)
    more = [review_answers(read_call(c, k), ocfg["review_min_instruction"]) for k in range(2, n_calls + 1)]
    call_sets, call_traces = [answers] + [m[0] for m in more], [trace] + [m[1] for m in more]
    checks["PQ-4"] = pq_voted("PQ-4", call_sets, call_traces, why, ocfg)
    card = None if ec is None else round(dur - ec, 3)
    checks["EC-1"] = ec_layout(rep, (W, H), qa.get("ec_layout"),  # every end-card design
                               load_settings("end_cards").get("components"))
    checks["PQ-10"] = pq_observed("PQ-10", answers, trace, why, ocfg, card_sec=(
        na("no end card") if card is None else
        ok(card >= ocfg["PQ-10"]["min_card_sec"] - EPS, card_sec=card, min_sec=ocfg["PQ-10"]["min_card_sec"])))

    # --- naturalness standard: the render-QA side of the N checks
    from app.models import Brief, Plan, Project
    from app.p5_render.service import offer_chips

    ncfg = qa.get("naturalness")
    plan = db.get(Plan, rep["plan_id"]) if rep.get("plan_id") else None
    pm = (plan.plan_meta or {}) if plan is not None else {}
    sub = (pm.get("audio") or {}).get("subtitles") or {}
    vo_words = sub.get("words") if str(sub.get("source") or "").startswith("voiceover") else None
    brief = db.get(Brief, plan.brief_id) if plan is not None else None
    vo_req = vo_required(brief, ncfg["vo_required"])
    checks["N-1"] = n1_narration(rep, vo_words, ec, dur, ncfg["n1"], vo_req)
    checks["N-2"] = audio_gate(pm, "N-2")  # the audio module's measures, judged in the gate
    checks["N-3"] = n3_metronome(rep, vo_words, ec, ncfg["n3"])
    checks["N-4"] = audio_gate(pm, "N-4")
    checks["N-5"] = audio_gate(pm, "N-5")
    checks["N-6"] = n6_music(rep, ncfg["n6"])
    checks["N-7"] = n7_sfx(rep, ec, dur, ncfg["n7"])
    checks["N-8"] = n8_coverage(rep, ncfg["n8"])
    checks["N-9"] = n9_text(rep, fps, ncfg["n9"])
    project = db.get(Project, brief.project_id) if brief is not None else None
    offers = offer_chips(getattr(project, "facts", None), load_settings("end_cards").get("offer_chips"),
                         (((rep.get("editing") or {}).get("style") or {}).get("language")))[0] if project else []
    checks["N-10"] = n10_state(rep, pm.get("story_state"), (pm.get("concept") or {}).get("concept"), offers,
                               ncfg["n10"], load_settings("selection").get("story_continuity")["state"],
                               pm.get("story_state_source"))
    try:
        from app.p3_analysis.narration_review import n11_check

        n11 = n11_check(c)
    except Exception as e:  # noqa: BLE001 - an unreadable review is reported, never fatal
        n11 = {"pass": None, "why": f"listening observation unreadable: {str(e)[:160]}"}
    if vo_req and not any(it.get("type") == "voiceover" for it in audio_items(rep) or []):
        # a listener that heard no narration on an ad whose brief requires one is not a pass
        n11 = {**n11, "pass": False, "why": "the brief requires a voiceover and the render has none",
               "required_by": vo_req, "listened": n11.get("pass")}
    elif n11.get("pass") is None and not n11.get("parts"):
        n11["missing"] = True  # not observed: the release gate counts it as not green
    checks["N-11"] = n11
    # N-13: cold-viewer comprehension (observed + code)
    n13cfg = ncfg["n13"]
    kit = dict(getattr(project, "brand_kit", None) or {}) if project is not None else {}
    ec_copy = ((rep.get("editing") or {}).get("end_card") or {}).get("copy") or {}
    facts = [str(f) for f in (getattr(project, "facts", None) or [])] + [
        x for x in (getattr(brief, "product_name", None), getattr(brief, "brand_name", None),
                    ((kit.get("end_card") or {}) if isinstance(kit.get("end_card"), dict) else {}).get("tagline"),
                    kit.get("category_noun"), ec_copy.get("tagline")) if x]
    code13 = n13_code(rep, vo_words, ec, dur, n13cfg, category_noun(kit, getattr(brief, "product_name", None), n13cfg),
                      getattr(brief, "brand_name", None), facts)
    from app.models import Clip

    cids = {int(s["clip_id"]) for s in rep.get("slots") or [] if s.get("clip_id") is not None}
    clips13 = {c.clip_id: {"tags": dict(c.tags or {}), "start": c.start_time,
                           "hand_moments": ((((c.analysis_meta or {}).get("clip_state") or {}).get("indicators") or {})
                                            .get("hand_occludes_product") or {}).get("moments"),
                           "facing_moments": ((((c.analysis_meta or {}).get("clip_state") or {}).get("indicators")
                                               or {}).get("product_facing_viewer") or {}).get("moments")}
               for c in db.query(Clip).filter(Clip.clip_id.in_(cids))} if cids else {}
    from app.p5_render.endcard_style import vertical_of

    conv13 = project.category.conversion_type if project is not None and project.category is not None else None
    code13["hero_clip"] = n13_hero_clip(rep, clips13, ec, n13cfg,
                                        vertical_of(conv13, load_settings("end_cards").get("selection")))
    from app.p4_planning.narration import say_show_facts

    sel_ss = load_settings("selection").get("say_show")
    facts13 = say_show_facts(sel_ss, getattr(project, "facts", None)) if project is not None else []
    shows13 = {cid: (v["tags"].get("features_visible") if "features_visible" in v["tags"] else None)
               for cid, v in clips13.items()}
    code13["say_show"] = n13_say_show(rep, vo_words, ec, facts13, shows13, pm.get("say_show_overrides"), n13cfg,
                                      sel_ss.get("clause_marks"))
    checks["N-13"] = n13_comprehension(answers, trace, why, ocfg, code13)
    n13_min = ocfg["N-13"]["min_instruction"]
    frag13 = n13_fragile([a if a is not None and _version_tuple(str(t.get("instruction") or "").rsplit("@", 1)[-1])
                          >= _version_tuple(n13_min) else None for a, t in zip(call_sets, call_traces, strict=False)],
                         ocfg["N-13"])
    # PQ-18 frame integrity: the clips' recording_artifact answers decide; the observed answer on the whole ad is
    # advisory (recorded)
    screen18 = {c.clip_id: (c.analysis_meta or {}).get("screen_content")
                for c in db.query(Clip).filter(Clip.clip_id.in_(cids))} if cids else {}
    checks["PQ-18"] = pq18_integrity(answers, trace, ocfg, pq18_clips(rep, screen18, ec))
    # R9-EC: the end-card copy claims no more than the facts (the planning claim check observes)
    cdir = storage.abspath(Path(c.file_path).parent.as_posix())
    checks["R9-EC"] = r9_end_card(end_card_record_of(rep, cdir), drawn_copy(rep), ec is not None)

    # --- flow (reported, not judged)
    fcfg = qa.get("flow_info")
    bounds = [s["output_in"] for s in slots[1:]] + ([ec] if ec is not None else [])
    jump_thr = max(fcfg["jump_min_diff"], float(np.percentile(diffs, fcfg["jump_percentile"]))) if len(diffs) else 0
    flow = {
        "still_runs_sec": [r for r in still_runs(diffs, sfps, still_max) if r[1] - r[0] >= fcfg["dead_run_sec"]],
        "off_boundary_jumps_sec": [round((k + 1) / sfps, 2) for k, v in enumerate(diffs) if v >= jump_thr and min(
            (abs((k + 1) / sfps - b) for b in bounds), default=math.inf) > fcfg["jump_boundary_sec"]],
        "fast_text_slots": [h["slot_index"] for h in head_rows if h["words_per_sec"] > fcfg["fast_words_per_sec"]
                            or h["shown_sec"] < fcfg["min_shown_sec"]],
    }

    fcheck = qa.get("fragile")["checks"]  # fragile votes: warnings, never blocking
    fragile = [{"check": k, **f} for k in fcheck if k in checks and k != "N-13" for f in fragile_parts(checks[k])]
    fragile += [{"check": "N-13", **f} for f in frag13] if "N-13" in fcheck else []
    failed = [k for k, v in checks.items() if v["pass"] is False]
    wpath = storage.abspath(ncfg["release"]["waivers_file"])
    waivers = json.loads(wpath.read_text(encoding="utf-8")) if wpath.is_file() else []
    release = release_gate(checks, cid, waivers, ncfg["release"], advisory_checks(qa), critical_parts(qa))
    summary = {"pass": sum(v["pass"] is True for v in checks.values()), "fail": len(failed),
               "na": sum(v["pass"] is None for v in checks.values()), "failed": failed,
               "advisory": release["advisory"]}
    result = {
        "deliverable": release["deliverable"], "blocking": release["blocking"],  # the answer first
        "creative_id": cid, "plan_id": rep.get("plan_id"), "video": c.file_path, "edit_report": c.edit_report_path,
        "format": aspect_label(W, H), "width": W, "height": H, "fps": round(fps, 3), "duration": dur,
        "end_card_start": ec, "picture_rect": list(rect) if rect else None,
        "qa_settings_version": qa.version, "settings_versions": rep.get("settings_versions"),
        "build": rep.get("build"), "report_f3x4": "build" in rep,
        "measured": {"lufs": lufs, "true_peak_dbtp": tp, "music_onset_sec": onset, "first_frame": first,
                     "scan_fps": sfps, "scan_skip_rows": skip,
                     "footage_rows": {"hook": hook_rows, "closing": close_rows},
                     "closing_footage_diffs": [round(float(x), 3) for x in close_diffs],
                     "scan_diffs": [round(float(x), 3) for x in diffs],
                     "slot_laplacian_var": {k: round(v, 2) for k, v in sharp.items()},
                     "slot_mid_edge": {k: round(v, 3) for k, v in mid_edge.items()},
                     "caption_block_px": capb[0] if capb else None,
                     "band_steps": {k: [round(x, 2) for x in v] for k, v in bands.items()}},
        "summary": summary, "release": release, "fragile": fragile, "checks": checks, "headlines": head_rows,
        "reading_time": holds, "flow": flow,
    }

    out_dir = storage.ensure_dir(out_rel)
    (out_dir / f"c{cid}_qa.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    header = (f"{'DELIVERABLE' if release['deliverable'] else 'NOT DELIVERABLE'}  "
              f"c{cid} plan {rep.get('plan_id')} {aspect_label(W, H)} {dur:.1f}s  LUFS {lufs} TP {tp}  "
              f"onset {onset if onset is None else round(onset, 2)}  PASS {summary['pass']} FAIL {summary['fail']} "
              f"N/A {summary['na']}")
    fail_lines = [f"{k}: {short_details(checks[k])}" for k in failed]
    labelled = []
    for t in sheet_ts:
        if t not in thumbs:
            continue
        hit = slot_at(slots, t)
        lab = f"{t:.2f}s " + (f"S{hit[1].get('sequence')} c{hit[1]['clip_id']}" if hit and (ec is None or t < ec)
                              else "end card")
        labelled.append((thumbs[t], lab))
    sheet = contact_sheet(labelled, header, fail_lines, int(sheet_cfg["columns"]))
    sheet.save(out_dir / f"c{cid}_sheet.jpg", quality=int(sheet_cfg["jpeg_quality"]))
    result["_report"] = rep
    return result


def short_details(check: dict, limit: int = 240) -> str:
    """One-line detail of a check for the console and the sheet: the why of N/A, the failed parts of a FAIL, the
    parts' numbers of a PASS."""
    def body(d: dict) -> str:
        return json.dumps({a: b for a, b in d.items() if a not in ("pass", "parts", "missing")}, default=str)

    if check.get("pass") is None:
        return str(check.get("why"))[:limit]
    if "parts" in check:
        keys = check.get("failed_parts") or list(check["parts"])
        return "; ".join(f"{k} {verdict(check['parts'][k])} {body(check['parts'][k])}" for k in keys)[:limit]
    return body(check)[:limit]


def observe_end_card(db, c) -> dict | None:
    """Run the claim check on the drawn end-card copy when the edit report has none covering it.

    Covers renders made before the claim check existed. The record is written to the creative's END_CARD_CLAIMS
    file together with the copy it observed."""
    from app.core import storage
    from app.models import Brief, Plan
    from app.p4_planning.claim_check import end_card_check, end_card_record

    rp = storage.abspath(c.edit_report_path) if c.edit_report_path else None
    if rp is None or not rp.is_file():
        return None
    rep = json.loads(rp.read_text(encoding="utf-8"))
    copy = drawn_copy(rep)
    cdir = storage.abspath(Path(c.file_path).parent.as_posix())
    if not copy or not end_card_check(end_card_record_of(rep, cdir), copy)["unobserved"]:
        return None
    plan = db.get(Plan, c.plan_id)
    rec = end_card_record(db, db.get(Brief, plan.brief_id), copy)
    if rec:
        (cdir / END_CARD_CLAIMS).write_text(json.dumps({"copy": copy, "record": rec}, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    return rec


def observe(db, cid: int) -> dict | None:
    """Run the paid observations a creative lacks.

    - the final-video review (PQ-2/4/10), unless one with structure answers at pq_observed.review_min_instruction
      exists, plus the repeat calls PQ-4 votes on;
    - the listening review (N-11), which narration_review.observe skips when the current instruction made one;
    - the end-card claim check (R9-EC), unless the edit report or an earlier run has one for the drawn copy."""
    from app.core.rules import load_settings
    from app.models import Creative
    from app.p3_analysis.creative_review import read_review, review_creative

    c = db.get(Creative, cid)
    if c is None:
        return None
    from app.p3_analysis import narration_review

    narration_review.observe(db, cid)
    observe_end_card(db, c)
    po = load_settings("qa").get("pq_observed")
    need = max(po["review_min_instruction"], po["N-13"]["min_instruction"], key=_version_tuple)  # N-13 cold answers
    ans, _, _ = review_answers(read_review(c), need)
    first = None if ans is not None else review_creative(db, cid)
    for k in range(2, (po["PQ-4"].get("votes") or {}).get("calls", 1) + 1):  # the repeat calls PQ-4 votes on
        if review_answers(read_review(c, k), need)[0] is None:
            review_creative(db, cid, call=k)
    return first


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.p5_render.qa", description=__doc__.splitlines()[0])
    ap.add_argument("creative_ids", nargs="+", type=int)
    ap.add_argument("--out", default="review/qa", help="storage-relative output directory")
    ap.add_argument("--hook-clip", type=int, default=None, help="expected hook clip (default: the plan's first slot)")
    ap.add_argument("--observe", action="store_true",
                    help="first run the paid observations a creative lacks: the final-video review (final_video_review "
                         "1.3+, for PQ-2, PQ-4 and PQ-10), the listening review (narration_review, N-11) and the "
                         "end-card claim check (R9-EC)")
    args = ap.parse_args(argv)

    from app.core import storage
    from app.core.db import SessionLocal

    any_fail = False
    reports: dict[int, dict] = {}
    releases: dict[int, dict] = {}
    with SessionLocal() as db:
        for cid in args.creative_ids:
            if args.observe:
                observe(db, cid)
            res = run_creative(db, cid, args.out, args.hook_clip)
            reports[cid] = res.pop("_report")
            rel = releases[cid] = res["release"]
            print(f"DELIVERABLE: {'yes' if rel['deliverable'] else 'no'}  c{cid}"
                  + ("" if rel["deliverable"] else f"  blocking {rel['blocking']}"))
            if rel.get("advisory"):
                print("  ADVISE (recommendation, never blocking; qa.json advisory): " + ", ".join(rel["advisory"]))
            if res.get("fragile"):
                print("  WARN fragile (P15: passed at the minimum votes; strengthen before the final): "
                      + "; ".join(f"{f['check']} {f['part']} {f['votes']}" for f in res["fragile"]))
            print(f"c{cid} plan {res['plan_id']} {res['format']} {res['duration']}s -> "
                  f"PASS {res['summary']['pass']} FAIL {res['summary']['fail']} N/A {res['summary']['na']}")
            for name, chk in res["checks"].items():
                v = "ADVS" if name in rel.get("advisory", []) and chk.get("pass") is False else verdict(chk)
                print(f"  {v:4} {name}: {short_details(chk)}")
            waived = [w["check"] + " by " + w["by"] for w in rel["waived"]]
            print(f"  {'DELIVERABLE' if rel['deliverable'] else 'NOT DELIVERABLE'} (N-12): blocking {rel['blocking']}"
                  + (f"; waived {waived}" if waived else ""))
            any_fail |= any(k not in rel.get("advisory", []) for k in res["summary"]["failed"]) \
                or not rel["deliverable"]
        if len(reports) > 1:
            from app.core.rules import load_settings
            from app.p5_render.set_qa import pq17_set, set_deliverable

            p14 = load_settings("qa").get("pq14_set")
            pq14 = pq14_set(reports, p14, narration_stamps(db, reports, p14["narration_restamp_reason"]))
            pq17 = pq17_set(db, reports)  # set variety (selection.json set_variety, Ç-92)
            rel_set = set_deliverable(releases, pq14, pq17, advisory_checks())
            out = {"creatives": sorted(reports), "checks": {"PQ-14": pq14, "PQ-17": pq17}, "release": rel_set}
            (storage.ensure_dir(args.out) / "set_qa.json").write_text(json.dumps(out, indent=1, default=str),
                                                                      encoding="utf-8")
            print(f"set {sorted(reports)}")
            print(f"  {verdict(pq14):4} PQ-14: {short_details(pq14, 400)}")
            if (rb := rebased_line(pq14)) is not None:
                print(f"  info PQ-14 rebased (planning rebase_versions, recheck clean): {rb}")
            if rs := ((pq14.get("parts") or {}).get("narration_settings") or {}).get("restamped"):
                print(f"  info PQ-14 narration re-stamped (planning restamp_narration, checks clean): {rs}")
            print(f"  {verdict(pq17):4} PQ-17: {short_details(pq17, 800)}")
            print(f"SET DELIVERABLE: {'yes' if rel_set['deliverable'] else 'no'}"
                  + ("" if rel_set["deliverable"] else f"  blocking {rel_set['blocking']}"))
            any_fail |= pq14["pass"] is False or not rel_set["deliverable"]
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
