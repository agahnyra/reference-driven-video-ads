"""Editor thinking in planning (DFD 4.0): measured attributes of a slot window, the labels the model sees, and
manual intro/outro pins from the project brand kit (F3x design §8.3, §9).

Measurements are deterministic code (measure.py on the 720p proxy), never model answers.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from sqlalchemy.orm import Session

from app.core import storage
from app.core.rules import load_settings
from app.models import Clip, Media, Shot

log = logging.getLogger(__name__)

MeasureFn = Callable[[int, float, float], dict | None]


def labels(m: dict | None, cfg: dict) -> dict:
    """Plain words for the prompt and the storyboard: motion, brightness, vertical fit, dark lead-in."""
    if not m:
        return {}
    from app.p4_planning.rules import is_static, mid_dark_share

    mo = m["motion"]
    motion = "static" if is_static(m, cfg) else ("fast" if mo >= cfg["fast_min"] else "moving")
    lu = m["luma_med"]
    bright = "dark" if lu < cfg["dark_max"] else ("bright" if lu >= cfg["bright_min"] else "normal")
    fit = "wide (needs the stacked layout)" if m.get("fit_9x16", 1.0) < cfg["fit_min"] else "fits a vertical crop"
    out = {"motion": motion, "brightness": bright, "vertical_fit": fit}
    if m.get("dark_lead_sec", 0) > 0:
        out["dark_lead_in"] = f"{m['dark_lead_sec']:.2f} s"
    dark = mid_dark_share(m)
    if "dark_share_max" in cfg and dark > cfg["dark_share_max"]:
        out["dark_frames"] = f"{dark:.0%}"
    if "max_hold_sec" in cfg and m.get("hold_sec", 0.0) > cfg["max_hold_sec"]:
        out["unchanged_screen"] = f"{m['hold_sec']:.2f} s"
    return out


def label_text(m: dict | None, cfg: dict) -> str:
    lb = labels(m, cfg)
    if not lb:
        return "measured: n/a"
    s = f"motion {lb['motion']} · {lb['brightness']} · {lb['vertical_fit']}"
    if "dark_lead_in" in lb:
        s += f" · fades in from dark ({lb['dark_lead_in']})"
    if "dark_frames" in lb:
        s += f" · black flash inside ({lb['dark_frames']} dark frames: screen transition)"
    if "unchanged_screen" in lb:
        s += f" · one unchanged screen for {lb['unchanged_screen']}"
    return s


def head_contrast(st, head_sec: float) -> dict:
    """Spatial contrast of the in-point against the rest of the window (selection.json weak_window): the median
    standard deviation of the 9×16 luma map of each sampled frame (measure.py luma_frames) over the first
    ``head_sec`` and over the frames after it. A window that opens in haze or fog has a low in-point contrast
    that rises once the camera move ends. Empty when the stats carry no per-frame maps."""
    import numpy as np

    if not st.luma_frames:
        return {}
    con = [float(np.std(f)) for f in st.luma_frame_maps()]
    n = max(1, int(round(head_sec * st.fps)))
    rest = con[n:] or con
    return {"contrast_head": round(float(np.median(con[:n])), 4), "contrast_rest": round(float(np.median(rest)), 4)}


def settled_still_share(st, static_max: float, lead_move_min: float) -> dict:
    """Share of still frame steps once a camera move that ends at the in-point has settled (selection.json
    weak_window): a first step of at least ``lead_move_min`` (measure.py motion units) is the tail of a move and is
    left out, so a window that shows the last quarter-second of a zoom and then holds still reads as still."""
    d = st.diffs
    if len(d) > 1 and d[0] >= lead_move_min:
        d = d[1:]
    if not d:
        return {}
    return {"static_share_settled": round(sum(x < static_max for x in d) / len(d), 3)}


def measurer(db: Session, project_id: int) -> MeasureFn:
    """Cached window measurement for clips of one project; failures return None (planning never stops on it)."""
    from app.p4_planning.screens import measure_screen
    from app.p5_render.measure import measure_window
    from app.p5_render.reframe import full_bleed_retained

    scfg = load_settings("style")
    mcfg, rcfg = scfg.get("measure"), scfg.get("reframe")
    sel = load_settings("selection")
    ml = sel.get("measure_labels")
    p5 = sel.get("rule_p5_same_screen") if "rule_p5_same_screen" in sel.items else None
    ww = sel.get("weak_window") if "weak_window" in sel.items else None
    head = ml["head_sec"]
    cache = storage.abspath(f"measure/{project_id}")
    media_cache: dict[int, tuple[Path, tuple[int, int]]] = {}

    def fn(clip_id: int, in_p: float, out_p: float) -> dict | None:
        try:
            clip = db.get(Clip, clip_id)
            if clip.shot_id not in media_cache:
                media = db.get(Media, db.get(Shot, clip.shot_id).media_id)
                src = storage.abspath(media.proxy_path or media.file_path)
                if not src.is_file():
                    src = storage.abspath(media.file_path)
                w, h = (int(x) for x in (media.resolution or "1920x1080").lower().split("x"))
                media_cache[clip.shot_id] = (src, (w, h))
            src, size = media_cache[clip.shot_id]
            st = measure_window(src, in_p, out_p - in_p, mcfg, cache, head)
            screen = measure_screen(src, in_p, out_p - in_p, mcfg, p5, cache) if p5 else {}
            settled = settled_still_share(st, ml["static_max"], ww["lead_move_min"]) if ww else {}
            return {**st.summary(static_max=ml["static_max"]), **screen, **head_contrast(st, head), **settled,
                    "window_sec": round(out_p - in_p, 3),
                    "fit_9x16": round(full_bleed_retained(st.energy_map(), (1080, 1920), size, 0.5, rcfg), 4)}
        except Exception as e:  # noqa: BLE001 - measurement is advisory
            log.warning("measurement of clip %s failed: %s", clip_id, e)
            return None

    return fn


def stored_motion(clip: Clip | None) -> tuple | None:
    """The stored preprocess motion_profile of a clip as (fps, raw, t0, local), or None (nothing is measured here)."""
    mp = (((clip.analysis_meta if clip is not None else None) or {}).get("measures") or {}).get("motion_profile") or {}
    if mp.get("raw") and mp.get("step_sec"):
        return (1.0 / float(mp["step_sec"]), [float(x) for x in mp["raw"]], float(mp.get("t0_sec", 0.0)),
                [float(x) for x in mp.get("local") or []])
    return None


def motion_profiler(db: Session, project_id: int) -> Callable[[int], tuple | None]:
    """Return a per-clip profiler of (fps, motion samples, t0, local samples) for closing_action.

    The stored preprocess motion_profile is used when present (CLIP.analysis_meta.measures: raw and camera-free
    local motion every step_sec from t0_sec, in measure.py units). Otherwise the frame differences at the measure
    fps are computed by measure.py and cached with the window measurements (t0 0, no local). None when the clip
    cannot be measured; planning never stops on it."""
    from app.p5_render.measure import measure_window

    mcfg = load_settings("style").get("measure")
    head = load_settings("selection").get("measure_labels")["head_sec"]
    cache = storage.abspath(f"measure/{project_id}")
    memo: dict[int, tuple[float, list[float]] | None] = {}

    def fn(clip_id: int) -> tuple[float, list[float]] | None:
        if clip_id in memo:
            return memo[clip_id]
        try:
            clip = db.get(Clip, clip_id)
            if (got := stored_motion(clip)) is not None:
                memo[clip_id] = got
                return got
            media = db.get(Media, db.get(Shot, clip.shot_id).media_id)
            src = storage.abspath(media.proxy_path or media.file_path)
            if not src.is_file():
                src = storage.abspath(media.file_path)
            st = measure_window(src, clip.start_time, clip.end_time - clip.start_time, mcfg, cache, head)
            memo[clip_id] = (float(st.fps), [float(x) for x in st.diffs], 0.0, []) if st.diffs else None
        except Exception as e:  # noqa: BLE001 - measurement is advisory
            log.warning("motion profile of clip %s failed: %s", clip_id, e)
            memo[clip_id] = None
        return memo[clip_id]

    return fn


def pin_slots(roles: list[str], kit: dict) -> dict[int, tuple[str, int]]:
    """Slot index → (pin name, clip id): intro on the first hook slot, outro on the last closing slot."""
    out: dict[int, tuple[str, int]] = {}
    if kit.get("intro_clip_id") and "hook" in roles:
        out[roles.index("hook")] = ("intro", int(kit["intro_clip_id"]))
    if kit.get("outro_clip_id") and "closing" in roles:
        out[len(roles) - 1 - roles[::-1].index("closing")] = ("outro", int(kit["outro_clip_id"]))
    return out
