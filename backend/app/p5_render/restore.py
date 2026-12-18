"""Measured recovery of mildly flawed clips (spec: F3x design §21).

Code decides, from the code-side technical measurements of the clip (``CLIP.analysis_meta.measures``,
p2_preprocess.quality.window_quality), whether a clip that passed the quality gate is stabilised (vidstab, two
passes, bounded zoom so no border shows), denoised (hqdn3d, only in low light) or sharpened (contrast adaptive
sharpening, only when softer than the rest of its media). Nothing is applied without a measurement that calls for
it; every decision is written to the edit report with the measurement, the threshold and the source (R8).
"""
from __future__ import annotations

import hashlib
import math
import subprocess
from pathlib import Path

import numpy as np


def tech_measures(clip) -> dict | None:
    """The technical measurements of a clip (None when the clip was analysed before they were recorded)."""
    meta = getattr(clip, "analysis_meta", None) or {}
    m = meta.get("measures")
    return m if isinstance(m, dict) and m else None


def _lerp(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    """y0 at x0, y1 at x1, linear between, held outside (x1 may be below x0)."""
    if x1 == x0:
        return y1
    k = min(max((x - x0) / (x1 - x0), 0.0), 1.0)
    return y0 + k * (y1 - y0)


def noise_sigma(gray: np.ndarray) -> float:
    """Gaussian noise sigma (8-bit levels) of a luma frame, Immerkær's fast estimate: the frame convolved with the
    difference of two Laplacians cancels image structure up to second order; sigma = sqrt(pi/2) / (6 (W-2)(H-2))
    × sum |I * N|. Clean computer graphics read below 1, a low-light camera several levels."""
    import cv2

    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(gray.astype(np.float32), -1, k)[1:-1, 1:-1]
    h, w = gray.shape
    return float(math.sqrt(math.pi / 2) / (6 * (w - 2) * (h - 2)) * np.abs(r).sum())


def measure_noise(proxy: Path, t0: float, dur: float, frames: int) -> float | None:
    """Median noise sigma of `frames` luma frames of the proxy window (720p, unscaled: a downscale hides noise)."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(proxy)], capture_output=True, text=True)
    if probe.returncode != 0 or not probe.stdout.strip():
        return None
    w, h = (int(x) for x in probe.stdout.strip().split(",")[:2])
    vals = []
    for k in range(frames):
        t = t0 + (k + 0.5) * dur / frames
        p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(proxy), "-frames:v", "1", "-vf",
                            "format=gray", "-f", "rawvideo", "-"], capture_output=True)
        if p.returncode == 0 and len(p.stdout) >= w * h:
            vals.append(noise_sigma(np.frombuffer(p.stdout[: w * h], np.uint8).reshape(h, w)))
    return round(float(np.median(vals)), 3) if vals else None


def recovery_plan(meas: dict | None, cfg: dict, src_w: int, fps: float, noise: float | None = None) -> dict:
    """{stabilise, denoise, sharpen: params or None, why: [..]} for one clip. `noise`: measure_noise of the slot
    window (render-time; denoise needs both low light and measured noise)."""
    out: dict = {"stabilise": None, "denoise": None, "sharpen": None, "why": []}
    if not meas:
        out["why"].append("no WP-L1 measurements (clip analysed before F3x-5): nothing applied")
        return out
    st, dn, sh = cfg["stabilise"], cfg["denoise"], cfg["sharpen"]
    j = meas.get("jitter_median")
    if st["enabled"] and j is not None and j >= st["jitter_min"]:
        zoom = round(_lerp(j, st["jitter_min"], st["jitter_full"], st["zoom_min_pct"], st["zoom_max_pct"]), 2)
        out["stabilise"] = {
            "jitter_median": j, "zoom_pct": zoom,
            # the frame moves (and turns) at most into the zoom margin on each side, so no border is ever shown;
            # a turn by a moves a corner by about a × half the diagonal (0.57 of a 16:9 width)
            "maxshift_px": max(1, int(math.floor(src_w * (zoom / 200.0 - st["maxangle_rad"] * 0.57)))),
            "maxangle_rad": st["maxangle_rad"], "smoothing": max(1, int(round(st["smoothing_sec"] * fps))),
            "shakiness": st["shakiness"], "accuracy": st["accuracy"]}
        out["why"].append(f"jitter {j:.4f} of the width >= {st['jitter_min']}: stabilise, zoom {zoom}%")
    lum, p99 = meas.get("luma_mean"), meas.get("bright_p99_min")
    if dn["enabled"] and lum is not None and lum <= dn["luma_mean_max"]:
        if noise is None or noise < dn["noise_min"]:
            out["why"].append(f"mean luma {lum:.3f} <= {dn['luma_mean_max']} but noise "
                              f"{'not measured' if noise is None else f'{noise:.2f}'} < {dn['noise_min']}: no denoise")
        else:
            k = min(_lerp(lum, dn["luma_mean_max"], dn["luma_full"], 0.0, 1.0),
                    _lerp(noise, dn["noise_min"], dn["noise_full"], 0.0, 1.0))
            s = [round(a + k * (b - a), 2) for a, b in zip(dn["hqdn3d_min"], dn["hqdn3d_max"], strict=True)]
            out["denoise"] = {"luma_mean": lum, "bright_p99_min": p99, "noise_sigma": noise, "hqdn3d": s}
            out["why"].append(f"mean luma {lum:.3f} <= {dn['luma_mean_max']} and noise {noise:.2f} >= "
                              f"{dn['noise_min']}: denoise hqdn3d {s}")
    sr = meas.get("sharp_rel_median")
    if sh["enabled"] and sr is not None and sr < sh["sharp_rel_below"]:
        cas = round(_lerp(sr, sh["sharp_rel_below"], sh["sharp_rel_full"], sh["cas_min"], sh["cas_max"]), 3)
        out["sharpen"] = {"sharp_rel_median": sr, "cas": cas}
        out["why"].append(f"sharpness {sr:.3f} of the media median < {sh['sharp_rel_below']}: cas {cas}")
    return out


def trf_path(work: Path, src: Path, v_in: float, v_len: float, p: dict) -> Path:
    key = hashlib.sha1(f"{src}|{v_in:.3f}|{v_len:.3f}|{p['shakiness']}|{p['accuracy']}".encode()).hexdigest()[:16]
    return work / f"vidstab_{key}.trf"


def detect(src: Path, v_in: float, v_len: float, p: dict, work: Path) -> Path | None:
    """Pass 1 (vidstabdetect) over exactly the frames the segment reads (-ss v_in -t v_len), cached in the work
    folder. None when FFmpeg fails (the slot is then rendered without stabilisation and the report says so)."""
    trf = trf_path(work, src, v_in, v_len, p)
    if trf.is_file() and trf.stat().st_size > 0:
        return trf
    work.mkdir(parents=True, exist_ok=True)
    from app.p5_render.ffmpeg import capped

    r = subprocess.run(capped(["ffmpeg", "-v", "error", "-y", "-ss", f"{v_in:.3f}", "-t", f"{v_len:.3f}", "-i",
                               str(src), "-vf", f"vidstabdetect=shakiness={p['shakiness']}:accuracy={p['accuracy']}:"
                               f"result={trf.as_posix()}", "-f", "null", "-"]), capture_output=True)
    return trf if r.returncode == 0 and trf.is_file() else None


def source_chain(plan: dict, trf: Path | None) -> str:
    """Filters on the source frames before retiming and cropping ("" or ending with a comma)."""
    parts = []
    p = plan.get("stabilise")
    if p and trf is not None and p.get("applied", True):
        parts.append(transform_filter(trf, p, "black"))
    d = plan.get("denoise")
    if d:
        a, b, c, e = d["hqdn3d"]
        parts.append(f"hqdn3d={a}:{b}:{c}:{e}")
    return "".join(x + "," for x in parts)


def transform_filter(trf: Path, p: dict, crop: str) -> str:
    """vidstabtransform of the plan `p` (as source_chain builds it) with the given crop mode (black / keep)."""
    return (f"vidstabtransform=input={trf.as_posix()}:smoothing={p['smoothing']}:optzoom=0:zoom={p['zoom_pct']}:"
            f"maxshift={p['maxshift_px']}:maxangle={p['maxangle_rad']}:crop={crop}:interpol=bicubic")


def _gray_frames(src: Path, v_in: float, v_len: float, vf: str, w: int, h: int) -> np.ndarray | None:
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{v_in:.3f}", "-t", f"{v_len:.3f}", "-i", str(src), "-vf",
                        vf + ",format=gray", "-f", "rawvideo", "-"], capture_output=True)
    n = len(r.stdout) // (w * h) if r.returncode == 0 else 0
    return np.frombuffer(r.stdout[: n * w * h], np.uint8).reshape(n, h, w) if n else None


def stab_border(src: Path, trf: Path, p: dict, v_in: float, v_len: float, crop: tuple[int, int, int, int],
                cfg: dict) -> float | None:
    """The exact stabiliser border of a slot (PQ-16), measured rather than inferred from dark pixels.

    The segment's frames are transformed twice, once with crop=black and once with crop=keep (the uncovered area
    filled from earlier frames); the pixels that differ (> diff_levels) are exactly the border. Returns the largest
    share, over all frames, of an outer strip (border_share of the crop's short side) of the slot's crop that is
    border; None when FFmpeg fails. A dark scene edge (a black dashboard) is the same in both and reads 0."""
    x, y, w, h = crop
    sh = max(2, min(h, int(cfg["measure_height"])) // 2 * 2)
    sw = max(2, int(round(w * sh / h / 2)) * 2)
    tail = f",crop={w}:{h}:{x}:{y},scale={sw}:{sh}:flags=area"
    a = _gray_frames(src, v_in, v_len, transform_filter(trf, p, "black") + tail, sw, sh)
    b = _gray_frames(src, v_in, v_len, transform_filter(trf, p, "keep") + tail, sw, sh)
    if a is None or b is None:
        return None
    n = min(len(a), len(b))
    m = np.abs(a[:n].astype(np.int16) - b[:n].astype(np.int16)) > cfg["diff_levels"]
    k = max(1, int(round(min(sh, sw) * cfg["border_share"])))
    per = np.max(np.stack([m[:, :k].mean(axis=(1, 2)), m[:, -k:].mean(axis=(1, 2)),
                           m[:, :, :k].mean(axis=(1, 2)), m[:, :, -k:].mean(axis=(1, 2))]), axis=0)
    return round(float(per.max()), 4) if n else None


# ------------------------------------------------------------------ low-resolution sources
def upscale_plan(crop_w: int, out_w: int, cfg: dict) -> dict | None:
    """How far the slot's source crop is enlarged to the output width (a filled frame and a stacked foreground both
    span the output width) and what that calls for: lanczos (the output scaler) plus contrast adaptive sharpening
    growing with the enlargement, and the most extra zoom (punch-in, Ken Burns, pulses) the slot may add before the
    picture is enlarged beyond max_upscale.
    None below up_min (a 4K or 1080p source is not enlarged: nothing to do)."""
    if not cfg.get("enabled") or crop_w <= 0:
        return None
    up = round(out_w / crop_w, 3)
    if up < cfg["up_min"]:
        return None
    cas = round(_lerp(up, cfg["up_min"], cfg["up_full"], cfg["cas_min"], cfg["cas_max"]), 3)
    return {"upscale": up, "scaler": "lanczos", "cas": cas,
            "zoom_cap": round(max(0.0, cfg["max_upscale"] / up - 1.0), 3),
            "why": f"source crop {crop_w} px wide enlarged x{up} to {out_w} px (>= {cfg['up_min']}): "
                   f"cas {cas}, extra zoom at most {max(0.0, cfg['max_upscale'] / up - 1.0):.3f}"}


def cap_zoom(z, cap: float) -> dict | None:
    """Scale the slot's zoom tools so their peak extra zoom (Ken Burns + the largest punch + the largest pulse)
    stays within `cap`; returns {from, to, factor} when it had to, else None. `z`: effects.ZoomPlan or None."""
    if z is None:
        return None
    peak = z.kb_zoom + max([p[1] for p in z.punches] or [0.0]) + max([p[2] for p in z.pulses] or [0.0])
    if peak <= cap + 1e-6 or peak <= 0:
        return None
    f = cap / peak
    z.kb_zoom = round(z.kb_zoom * f, 4)
    z.punches = [(t, round(zm * f, 4), r) for t, zm, r in z.punches]
    z.pulses = [(a, b, round(zm * f, 4), r) for a, b, zm, r in z.pulses]
    return {"from": round(peak, 4), "to": round(cap, 4), "factor": round(f, 3)}
