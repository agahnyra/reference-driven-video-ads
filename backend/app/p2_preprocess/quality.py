"""Code-side technical measurements of the footage and the pre-LLM rejection of clearly
unusable stretches (§3.3.1, §3.3.2; R8). Code, not the model: deterministic OpenCV/numpy/FFmpeg measurements on
the 720p proxy. The model never sees a rejected stretch; every rejection carries the measurement, the threshold
and the source of the rule (footage_quality.json).

Measurements, per ``bin_sec`` bin of the media timeline (sampled at ``fps`` on a ``short_side`` frame):
- ``sharp``: focus of the sharpest part of the frame (tile_sharpness: variance of the Laplacian / variance of the
  luma per tile, mean of the sharpest tiles), median over the bin's frames; ``sharp_rel`` = sharp / median sharp
  of the media. Blur needs both a low ``sharp_rel`` and a low absolute ``sharp`` (a mixed video joins sources of
  different crispness; a uniformly soft video is not rejected as a whole).
- ``jitter``: camera shake = median |change of the global translation| between consecutive samples, as a share
  of the frame width (a steady pan moves at a constant speed and has a low jitter; a shaking camera does not).
  Pairs across a detected cut are skipped.
- ``luma``: mean luma (0..1); ``bright_p99``: 99th percentile luma (underexposure = even the brightest part of the
  frame is dark, so an intentionally dark scene with lit elements is not rejected); ``crushed`` / ``clipped``: share
  of pixels at or below ``crushed_luma`` / at or above ``clipped_luma`` (overexposure = clipped share).
FFmpeg detectors on the whole proxy: ``blackdetect`` (black stretches), ``freezedetect`` (frozen picture),
``silencedetect`` and ``ebur128`` (silence and short-term loudness per second).
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np

from app.core.rules import Settings, load_settings

SETTINGS = "footage_quality"
REASONS = ("black", "frozen", "blur", "shake", "underexposed", "overexposed")


# ----------------------------------------------------------------------------- pure frame statistics
def tile_sharpness(g: np.ndarray, grid: tuple[int, int], top: int, flat_var_min: float) -> float | None:
    """Focus of the sharpest part of the frame: per tile, variance of the Laplacian / variance of the luma; the
    mean of the ``top`` sharpest tiles. A frame with a sharp subject over an intentionally blurred background
    (depth of field, a dialog over a blurred game scene) stays sharp; a frame with nothing in focus does not.
    None when every tile is flat (black or single-colour frame: focus is undefined)."""
    import cv2

    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=1)
    rows, cols = grid
    h, w = g.shape
    vals = []
    for r in range(rows):
        for c in range(cols):
            ys, xs = slice(r * h // rows, (r + 1) * h // rows), slice(c * w // cols, (c + 1) * w // cols)
            var = float(g[ys, xs].var())
            if var > flat_var_min:
                vals.append(float(lap[ys, xs].var()) / var)
    if not vals:
        return None
    vals.sort(reverse=True)
    return float(np.mean(vals[:top]))


def frame_stats(g: np.ndarray, cfg: dict) -> dict:
    """Statistics of one luma frame (0..1)."""
    flat = g.ravel()[::4]
    lo, hi = np.percentile(flat, [1, 99])
    return {"luma": float(g.mean()),
            "sharp": tile_sharpness(g, tuple(cfg["sharp_grid"]), cfg["sharp_top_tiles"], cfg["flat_var_min"]),
            "bright_p99": float(hi), "dark_p01": float(lo),
            "crushed": float((g <= cfg["crushed_luma"]).mean()), "clipped": float((g >= cfg["clipped_luma"]).mean())}


def jitter_values(shifts: list[tuple[float, float] | None], width: int) -> list[float | None]:
    """|Δ translation| between consecutive sample pairs as a share of the frame width; None where a pair is
    missing (cut, unreliable phase correlation)."""
    out: list[float | None] = [None]
    for a, b in zip(shifts, shifts[1:], strict=False):
        if a is None or b is None:
            out.append(None)
        else:
            out.append(float(np.hypot(b[0] - a[0], b[1] - a[1]) / width))
    return out


def bin_series(samples: list[dict], duration: float, bin_sec: float) -> list[dict]:
    """Aggregate per-sample statistics into bins: medians for sharp/jitter, means for the exposure shares."""
    n = max(1, int(np.ceil(duration / bin_sec - 1e-9)))
    bins: list[dict] = []
    for i in range(n):
        a, b = i * bin_sec, min(duration, (i + 1) * bin_sec)
        xs = [s for s in samples if a <= s["t"] < b]
        sharp = [s["sharp"] for s in xs if s["sharp"] is not None]
        jit = [s["jitter"] for s in xs if s.get("jitter") is not None]
        bins.append({"t": round(a, 3), "end": round(b, 3), "n": len(xs),
                     "sharp": round(float(np.median(sharp)), 5) if sharp else None,
                     "jitter": round(float(np.median(jit)), 5) if jit else None,
                     "luma": round(float(np.mean([s["luma"] for s in xs])), 4) if xs else None,
                     "bright_p99": round(float(np.median([s["bright_p99"] for s in xs])), 4) if xs else None,
                     "crushed": round(float(np.mean([s["crushed"] for s in xs])), 4) if xs else None,
                     "clipped": round(float(np.mean([s["clipped"] for s in xs])), 4) if xs else None})
    return bins


def add_relative_sharpness(bins: list[dict], skip: list[tuple[float, float]]) -> float | None:
    """sharp_rel = sharp / median sharp of the media's bins outside black/frozen stretches; returns the median."""
    def skipped(b: dict) -> bool:
        return any(min(b["end"], e) - max(b["t"], s) > 0.5 * (b["end"] - b["t"]) for s, e in skip)

    ref = [b["sharp"] for b in bins if b["sharp"] is not None and not skipped(b)]
    med = float(np.median(ref)) if ref else None
    for b in bins:
        b["sharp_rel"] = round(b["sharp"] / med, 4) if (med and b["sharp"] is not None) else None
    return med


# ----------------------------------------------------------------------------- FFmpeg detector output (pure)
_BLACK = re.compile(r"black_start:\s*([\d.]+)\s+black_end:\s*([\d.]+)")
_FREEZE_S = re.compile(r"freeze_start:\s*([\d.]+)")
_FREEZE_E = re.compile(r"freeze_end:\s*([\d.]+)")
_SIL_S = re.compile(r"silence_start:\s*(-?[\d.]+)")
_SIL_E = re.compile(r"silence_end:\s*([\d.]+)")
_EBU = re.compile(r"t:\s*([\d.]+)\s+TARGET:.*?M:\s*(-?[\d.]+|-inf)\s+S:\s*(-?[\d.]+|-inf)")


def _pairs(starts: list[float], ends: list[float], duration: float) -> list[tuple[float, float]]:
    out = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else duration  # an open stretch runs to the end of the media
        out.append((round(max(0.0, s), 3), round(min(duration, e), 3)))
    return out


def parse_video_detectors(stderr: str, duration: float) -> dict:
    black = [(round(float(a), 3), round(float(b), 3)) for a, b in _BLACK.findall(stderr)]
    frozen = _pairs([float(x) for x in _FREEZE_S.findall(stderr)], [float(x) for x in _FREEZE_E.findall(stderr)],
                    duration)
    return {"black": black, "frozen": frozen}


def parse_audio_detectors(stderr: str, duration: float) -> dict:
    silence = _pairs([float(x) for x in _SIL_S.findall(stderr)], [float(x) for x in _SIL_E.findall(stderr)],
                     duration)
    per_sec: dict[int, float] = {}
    for t, _m, s in _EBU.findall(stderr):
        sec = int(float(t) - 1e-6)
        if s != "-inf":
            per_sec[sec] = float(s)  # the last short-term value (3 s window) of each second
    n = int(np.ceil(duration))
    loud = [round(per_sec[i], 1) if i in per_sec else None for i in range(n)]
    return {"silence": silence, "loudness_short_term": loud}


# ----------------------------------------------------------------------------- rejection (pure)
def _merge(intervals: list[tuple[float, float]], gap: float = 1e-6) -> list[list[float]]:
    out: list[list[float]] = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def reject_intervals(meas: dict, cfg: Settings | None = None) -> list[dict]:
    """Stretches the model never sees, with reason, measurement, threshold and source (R8). A bin test must hold
    for at least ``min_reject_sec`` in a row; detector stretches (black, frozen) must last ``min_sec``. Overlapping
    stretches keep the first reason in REASONS order; the rest are listed as ``also``."""
    cfg = cfg or load_settings(SETTINGS)
    r = cfg.get("reject")
    src = cfg.source("reject")
    found: list[dict] = []
    black_p99 = cfg.get("measure")["crushed_luma"]
    for kind in ("black", "frozen"):
        for s, e in meas.get(kind, []):
            if e - s < r[kind]["min_sec"]:
                continue
            reason = kind
            p99 = [b["bright_p99"] for b in meas.get("bins", [])
                   if b.get("bright_p99") is not None and b["t"] >= s - 1e-6 and b["end"] <= e + 1e-6]
            if kind == "black" and p99 and float(np.median(p99)) > black_p99:
                reason = "underexposed"  # blackdetect's 10% pixel level also catches a picture that is only very dark
            found.append({"start": s, "end": e, "reason": reason, "measure": "ffmpeg " + (
                "blackdetect" if kind == "black" else "freezedetect"), "value": round(e - s, 2),
                "threshold": r[kind]["min_sec"], "rule": f"lasts >= {r[kind]['min_sec']} s",
                **({"bright_p99": round(float(np.median(p99)), 4)} if kind == "black" and p99 else {})})
    tests = {
        "blur": ("sharp_rel", None, r["blur"]["sharp_rel_max"], "<"),
        "shake": ("jitter", lambda v: v is not None and v >= r["shake"]["jitter_min"], r["shake"]["jitter_min"],
                  ">="),
        "underexposed": ("bright_p99", lambda v: v is not None and v <= r["underexposed"]["bright_p99_max"],
                         r["underexposed"]["bright_p99_max"], "<="),
        "overexposed": ("clipped", None, r["overexposed"]["clipped_min"], ">="),  # washed_out()
    }
    def blurred(b: dict) -> bool:  # much softer than the rest of the media AND little detail in absolute terms
        return (b.get("sharp_rel") is not None and b["sharp_rel"] < r["blur"]["sharp_rel_max"]
                and b["sharp"] < r["blur"]["sharp_abs_max"])

    def washed_out(b: dict) -> bool:  # a large blown-out share AND a bright frame on average
        o = r["overexposed"]
        return (b.get("clipped") is not None and b["clipped"] >= o["clipped_min"]
                and b.get("luma") is not None and b["luma"] >= o["luma_min"])

    bins = meas.get("bins", [])
    for reason, (key, bad, thr, op) in tests.items():
        run: list[dict] = []
        for b in bins + [None]:
            if b is not None and (blurred(b) if reason == "blur" else washed_out(b) if reason == "overexposed"
                                  else bad(b.get(key))):
                run.append(b)
                continue
            if run and run[-1]["end"] - run[0]["t"] >= r["min_reject_sec"] - 1e-6:
                vals = [x[key] for x in run]
                worst = min(vals) if op in ("<", "<=") else max(vals)
                rule = f"{key} {op} {thr} for >= {r['min_reject_sec']} s"
                extra = {}
                if reason == "blur":
                    rule = (f"sharp_rel < {thr} and sharp < {r['blur']['sharp_abs_max']} "
                            f"for >= {r['min_reject_sec']} s")
                    extra = {"sharp": round(float(np.median([x["sharp"] for x in run])), 4)}
                if reason == "overexposed":
                    rule = (f"clipped >= {thr} and luma >= {r['overexposed']['luma_min']} "
                            f"for >= {r['min_reject_sec']} s")
                    extra = {"luma": round(float(np.median([x["luma"] for x in run])), 4)}
                found.append({"start": run[0]["t"], "end": run[-1]["end"], "reason": reason, "measure": key,
                              "value": round(float(np.median(vals)), 4), "worst": round(float(worst), 4),
                              "threshold": thr, "rule": rule, **extra})
            run = []
    # one reason per stretch: earlier reasons in REASONS win; overlaps are trimmed and noted
    found.sort(key=lambda x: (REASONS.index(x["reason"]), x["start"]))
    final: list[dict] = []
    for f in found:
        pieces = [(f["start"], f["end"])]
        for k in final:
            nxt = []
            for s, e in pieces:
                if k["end"] <= s or k["start"] >= e:
                    nxt.append((s, e))
                    continue
                if f["reason"] != k["reason"] and f["reason"] not in k.get("also", []):  # never its own reason
                    k.setdefault("also", []).append(f["reason"])
                if s < k["start"]:
                    nxt.append((s, k["start"]))
                if e > k["end"]:
                    nxt.append((k["end"], e))
            pieces = nxt
        for s, e in pieces:
            if e - s >= r["min_reject_sec"] - 1e-6:
                final.append({**f, "start": round(s, 3), "end": round(e, 3), "source": src,
                              "settings": f"{SETTINGS}@{cfg.version}"})
    final.sort(key=lambda x: x["start"])
    return final


def inherit_short_tails(shots: list[tuple[float, float]], rejects: list[dict],
                        cfg: Settings | None = None) -> list[dict]:
    """A rejected stretch that stops (or starts) shortly before the edge of its shot passes its reason on to the rest
    of the shot when that rest is shorter than the detection minimum of the reason: the detector could not have
    confirmed the rest either way (otherwise a frozen part whose freezedetect stretch ends 1.67 s before the cut
    leaves a 1.67 s clip of the same frozen picture). The inherited piece is its own row of the report (R8)."""
    cfg = cfg or load_settings(SETTINGS)
    if not cfg.get("inherit_short_tails"):
        return rejects
    r = cfg.get("reject")
    minimum = {"black": r["black"]["min_sec"], "frozen": r["frozen"]["min_sec"]}
    rej = sorted(rejects, key=lambda x: x["start"])
    out = list(rej)

    def free(a: float, b: float) -> bool:
        return b - a > 1e-3 and not any(x["start"] < b - 1e-6 and x["end"] > a + 1e-6 for x in rej)

    for x in rej:
        lim = minimum.get(x["reason"], r["min_reject_sec"])
        for s, e in shots:
            pieces = ([(x["end"], e)] if s < x["end"] < e else []) + ([(s, x["start"])] if s < x["start"] < e else [])
            for a, b in pieces:  # the rest after the stretch / before it, inside the same shot
                if free(a, b) and b - a < lim - 1e-6:
                    out.append({**x, "start": round(a, 3), "end": round(b, 3), "value": round(b - a, 2),
                                "threshold": lim, "inherited": True,
                                "rule": (f"rest of the shot shorter than the {lim} s detection minimum next to a "
                                         f"{x['reason']} stretch ({x['start']:.2f}-{x['end']:.2f} s)"),
                                "source": cfg.source("inherit_short_tails")})
    out.sort(key=lambda x: x["start"])
    return out


def usable_spans(shots: list[tuple[float, float]], rejects: list[dict],
                 min_len: float) -> tuple[list[dict], list[dict]]:
    """Each shot minus the rejected stretches. Returns (spans, leftovers): spans are {shot, start, end} (shot =
    0-based index) of at least min_len seconds; leftovers are the shorter remainders, reported, never analysed."""
    rej = _merge([(x["start"], x["end"]) for x in rejects])
    spans, left = [], []
    for i, (s, e) in enumerate(shots):
        cur = s
        pieces = []
        for a, b in rej:
            if b <= cur or a >= e:
                continue
            if a > cur:
                pieces.append((cur, a))
            cur = max(cur, b)
        if cur < e:
            pieces.append((cur, e))
        for a, b in pieces:
            (spans if b - a >= min_len else left).append({"shot": i, "start": round(a, 3), "end": round(b, 3)})
    return spans, left


def window_quality(meas: dict, start: float, end: float, cfg: Settings | None = None) -> dict:
    """Summary of the bins of [start, end] (per-clip measurements; stored in CLIP.analysis_meta.measures)."""
    cfg = cfg or load_settings(SETTINGS)
    soft = cfg.get("soft_flags")
    bins = [b for b in meas.get("bins", []) if b["end"] > start + 1e-6 and b["t"] < end - 1e-6]

    def vals(k: str) -> list[float]:
        return [b[k] for b in bins if b.get(k) is not None]

    def overlap(iv: list) -> float:
        tot = sum(max(0.0, min(e, end) - max(s, start)) for s, e in iv)
        return round(tot / max(end - start, 1e-6), 3)

    sr, jt = vals("sharp_rel"), vals("jitter")
    q = {"sharp_rel_median": round(float(np.median(sr)), 3) if sr else None,
         "sharp_rel_min": round(float(min(sr)), 3) if sr else None,
         "jitter_median": round(float(np.median(jt)), 4) if jt else None,
         "jitter_max": round(float(max(jt)), 4) if jt else None,
         "luma_mean": round(float(np.mean(vals("luma"))), 3) if vals("luma") else None,
         "bright_p99_min": round(float(min(vals("bright_p99"))), 3) if vals("bright_p99") else None,
         "crushed_max": round(float(max(vals("crushed"))), 3) if vals("crushed") else None,
         "clipped_max": round(float(max(vals("clipped"))), 3) if vals("clipped") else None,
         "black_share": overlap(meas.get("black", [])), "frozen_share": overlap(meas.get("frozen", [])),
         "silent_share": overlap(meas.get("silence", []))}
    loud = [v for i, v in enumerate(meas.get("loudness_short_term") or []) if v is not None and start <= i + 1 and
            i < end]
    q["loudness_lufs_mean"] = round(float(np.mean(loud)), 1) if loud else None
    flags = []
    if q["sharp_rel_median"] is not None and q["sharp_rel_median"] < soft["sharp_rel_below"]:
        flags.append("soft_focus")
    if q["jitter_median"] is not None and q["jitter_median"] >= soft["jitter_at_least"]:
        flags.append("slight_shake")
    if q["bright_p99_min"] is not None and q["bright_p99_min"] <= soft["bright_p99_at_most"]:
        flags.append("dark_areas")
    if q["clipped_max"] is not None and q["clipped_max"] >= soft["clipped_at_least"]:
        flags.append("bright_areas")
    if q["silent_share"] >= soft["silent_share_at_least"]:
        flags.append("silent")
    q["flags"] = flags
    q["settings"] = f"{SETTINGS}@{cfg.version}"
    return q


def code_gate(q: dict, rejects: list[dict], start: float, end: float,
              cfg: Settings | None = None) -> tuple[bool, str | None]:
    """Code half of the combined quality gate: a clip whose stretch is covered by rejected stretches for more
    than ``max_rejected_share`` is excluded. (The model half is the T3.3 technical-quality gate, §3.3.2.)"""
    cfg = cfg or load_settings(SETTINGS)
    g = cfg.get("clip_gate")
    covered = sum(max(0.0, min(x["end"], end) - max(x["start"], start)) for x in rejects)
    share = covered / max(end - start, 1e-6)
    if share > g["max_rejected_share"]:
        why = sorted({x["reason"] for x in rejects if min(x["end"], end) > max(x["start"], start)})
        return False, (f"{share:.0%} of the clip lies in rejected footage ({', '.join(why)}) > "
                       f"{g['max_rejected_share']:.0%} (code quality gate, {cfg.source('clip_gate')})")
    return True, None


# ----------------------------------------------------------------------------- measurement (I/O)
def _run_stderr(cmd: list[str]) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {p.stderr[-800:]}")
    return p.stderr


def measure_media(proxy: Path, duration: float, width: int, height: int, has_audio: bool,
                  cuts: list[float], cfg: Settings | None = None) -> dict:
    """All measurements of one media (proxy). ``cuts``: detected shot starts (pairs across a cut are skipped)."""
    from app.p2_preprocess.clip_motion import frame_size, global_shift, read_luma

    cfg = cfg or load_settings(SETTINGS)
    m = cfg.get("measure")
    size = frame_size(width, height, m["short_side"])
    samples: list[dict] = []
    shifts: list[tuple[float, float] | None] = []
    prev = None
    cut_list = sorted(c for c in cuts if c > 0)
    for k, g in enumerate(read_luma(proxy, 0.0, duration, m["fps"], size)):
        t = k / m["fps"]
        st = frame_stats(g, m)
        st["t"] = round(t, 3)
        samples.append(st)
        if prev is None or any(t - 1.0 / m["fps"] < c <= t for c in cut_list):
            shifts.append(None)
        else:
            dx, dy = global_shift(prev, g, m["phase_min_response"])
            shifts.append((dx, dy) if (dx, dy) != (0.0, 0.0) else None)
        prev = g
    for st, j in zip(samples, jitter_values(shifts, size[0]), strict=True):
        st["jitter"] = j
    bins = bin_series(samples, duration, m["bin_sec"])
    d = cfg.get("detectors")
    vf = (f"blackdetect=d={d['black_min_sec']}:pic_th={d['black_pic_th']}:pix_th={d['black_pix_th']},"
          f"freezedetect=n={d['freeze_noise_db']}dB:d={d['freeze_min_sec']}")
    vdet = parse_video_detectors(_run_stderr(["ffmpeg", "-hide_banner", "-nostats", "-i", str(proxy), "-an",
                                              "-vf", vf, "-f", "null", "-"]), duration)
    adet = {"silence": [], "loudness_short_term": []}
    if has_audio:
        af = f"silencedetect=n={d['silence_noise_db']}dB:d={d['silence_min_sec']},ebur128=framelog=verbose"
        adet = parse_audio_detectors(_run_stderr(["ffmpeg", "-hide_banner", "-nostats", "-i", str(proxy), "-vn",
                                                  "-af", af, "-f", "null", "-"]), duration)
    med = add_relative_sharpness(bins, vdet["black"] + vdet["frozen"])
    return {"settings": f"{SETTINGS}@{cfg.version}", "duration": duration, "sample_fps": m["fps"],
            "frame_size": list(size), "sharp_media_median": med, "bins": bins, **vdet, **adet,
            "has_audio": has_audio}


def write_report(path: Path, meas: dict, rejects: list[dict], spans: list[dict], leftovers: list[dict]) -> dict:
    """quality.json next to preprocess.json: the measurements and the reject report (window -> reason ->
    measurement -> threshold -> source)."""
    rep = {"measurements": meas, "rejected": rejects, "usable_spans": spans, "leftovers": leftovers,
           "summary": summarize(meas["duration"], rejects, spans, leftovers)}
    path.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return rep


def summarize(duration: float, rejects: list[dict], spans: list[dict], leftovers: list[dict]) -> dict:
    by: dict[str, float] = {}
    for x in rejects:
        by[x["reason"]] = round(by.get(x["reason"], 0.0) + x["end"] - x["start"], 2)
    return {"duration": duration, "rejected_sec": round(sum(by.values()), 2), "rejected_by_reason": by,
            "usable_sec": round(sum(s["end"] - s["start"] for s in spans), 2),
            "leftover_sec": round(sum(s["end"] - s["start"] for s in leftovers), 2)}
