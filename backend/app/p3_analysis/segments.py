"""What the model is asked about, as pure functions (F3x-5 design).

- Usable spans (p2_preprocess.quality.usable_spans) are the shots minus the rejected stretches; the model never
  sees a rejected stretch, so "every listed shot gets a candidate clip" (clip_analysis.md, clip_rules.json
  every_shot_covered) now means every USABLE shot without changing the instruction.
- Long-shot windows: a usable span longer than ``long_shot.window_sec`` is split into equal windows; each
  window is its own analysis request, listed as its shot with the window's bounds, so the model marks at least one
  candidate clip per window (several good clips from one long take). Keyframes follow the windows.
- Segments: consecutive windows are packed into one request while the request stays within the time, shot
  and output-token budgets; a request never spans a gap (rejected stretch or short leftover).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class ShotView:
    """A shot as one analysis request sees it: the shot's identity with the bounds of one usable window."""
    shot_id: int
    order_index: int
    start_time: float
    end_time: float
    window: dict = field(default_factory=dict)  # {"k", "of", "span_start", "span_end", "long"}


@dataclass
class Segment:
    index: int
    start: float
    end: float
    shots: list  # ShotView (planned) or Shot rows (legacy make_segments)


def windows_of(spans: list[dict], window_sec: float) -> list[dict]:
    """Split spans longer than window_sec into ceil(len / window_sec) equal windows."""
    out = []
    for sp in spans:
        length = sp["end"] - sp["start"]
        n = max(1, math.ceil(length / window_sec - 1e-9))
        for k in range(n):
            a = sp["start"] + length * k / n
            b = sp["start"] + length * (k + 1) / n
            out.append({"shot": sp["shot"], "start": round(a, 3), "end": round(b, 3), "k": k, "of": n,
                        "span_start": sp["start"], "span_end": sp["end"], "long": n > 1})
    return out


def est_clips(w: dict, budget: dict) -> int:
    """Expected candidate clips of a window: one, plus one per ``extra_clip_every_sec`` seconds."""
    return 1 + int((w["end"] - w["start"]) // budget["extra_clip_every_sec"])


def plan(windows: list[dict], max_sec: float, max_shots: int, max_tokens: int, budget: dict) -> list[list[dict]]:
    """Group consecutive windows into requests. A long-shot window is a request of its own; a request never spans
    a gap; it holds at most max_shots windows, lasts at most max_sec and its expected answer stays within
    ``budget_share`` of the output tokens (``tokens_per_clip`` per expected clip)."""
    cap = int(max_tokens * budget["budget_share"] // budget["tokens_per_clip"])
    groups: list[list[dict]] = []
    cur: list[dict] = []
    clips = 0
    for w in windows:
        n = est_clips(w, budget)
        if cur and (w["long"] or cur[-1]["long"] or abs(w["start"] - cur[-1]["end"]) > 1e-3
                    or w["end"] - cur[0]["start"] > max_sec or len(cur) >= max_shots or clips + n > cap):
            groups.append(cur)
            cur, clips = [], 0
        cur.append(w)
        clips += n
    if cur:
        groups.append(cur)
    return groups


def build(groups: list[list[dict]], shots_by_index: dict) -> list[Segment]:
    """Segments with ShotViews; ``shots_by_index``: order_index -> Shot row."""
    segs = []
    for i, g in enumerate(groups):
        views = [ShotView(shots_by_index[w["shot"]].shot_id, w["shot"], w["start"], w["end"],
                          {k: w[k] for k in ("k", "of", "span_start", "span_end", "long")}) for w in g]
        segs.append(Segment(i, g[0]["start"], g[-1]["end"], views))
    return segs


def keyframe_windows(windows: list[dict]) -> dict[int, list[tuple[float, float]]]:
    """order_index -> the windows whose keyframes are extracted (1-3 per window, preprocess.json keyframes)."""
    out: dict[int, list[tuple[float, float]]] = {}
    for w in windows:
        out.setdefault(w["shot"], []).append((w["start"], w["end"]))
    return out
