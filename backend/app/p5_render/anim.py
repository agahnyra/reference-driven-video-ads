"""Animation primitives (spec: F3x design §13.4): easing curves, frame-run timelines and image-sequence layers.

A layer is a list of (state, frames) runs. Equal consecutive states are merged, every distinct state is drawn once by
the caller's pure `draw(state) -> RGBA canvas`, cropped to the union of the drawn content and written as PNG; an
FFmpeg concat list ("ffconcat") gives each image its duration. FFmpeg then only overlays the sequence at (x, y), so
text and end-card animation is deterministic code, identical in every render and testable without FFmpeg.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


def clamp01(x: float) -> float:
    return 0.0 if x <= 0 else 1.0 if x >= 1 else x


def ease_out_cubic(x: float) -> float:
    x = clamp01(x)
    return 1 - (1 - x) ** 3


def ease_in_out(x: float) -> float:
    x = clamp01(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_out_back(x: float, overshoot: float = 1.70158) -> float:
    """0 → 1 with a short overshoot past 1 (a 'pop')."""
    x = clamp01(x)
    c3 = overshoot + 1
    return 1 + c3 * (x - 1) ** 3 + overshoot * (x - 1) ** 2


def frames_of(sec: float, fps: int) -> int:
    return max(0, int(round(sec * fps)))


def merge_runs(runs: list[tuple[Hashable, int]]) -> list[tuple[Hashable, int]]:
    out: list[list] = []
    for st, n in runs:
        if n <= 0:
            continue
        if out and out[-1][0] == st:
            out[-1][1] += n
        else:
            out.append([st, n])
    return [(st, n) for st, n in out]


@dataclass
class SeqLayer:
    """An animated overlay: ffconcat list of cropped PNGs placed at (x, y) from `start` to `end` (output seconds)."""
    list_path: Path
    x: int
    y: int
    w: int
    h: int
    start: float
    end: float
    images: int
    frames: int

    def as_dict(self) -> dict:
        return {"file": self.list_path.name, "box": [self.x, self.y, self.x + self.w, self.y + self.h],
                "start": round(self.start, 3), "end": round(self.end, 3), "images": self.images,
                "frames": self.frames}


def write_sequence(runs: list[tuple[Hashable, int]], draw: Callable[[Hashable], Image.Image], out_dir: Path,
                   name: str, fps: int, start: float) -> SeqLayer:
    """Two passes (union box of the content, then cropped PNGs) so memory stays at one canvas."""
    runs = merge_runs(runs)
    if not runs:
        raise ValueError("empty animation")
    box = None
    for st, _ in runs:
        b = draw(st).getchannel("A").getbbox()
        if b:
            box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
    if box is None:
        box = (0, 0, 2, 2)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["ffconcat version 1.0"]
    last = ""
    total = 0
    for k, (st, n) in enumerate(runs):
        fn = f"{name}_{k:03d}.png"
        draw(st).crop(box).save(out_dir / fn, compress_level=1)
        lines += [f"file {fn}", f"duration {n / fps:.6f}"]
        last = fn
        total += n
    lines.append(f"file {last}")  # the concat demuxer needs the last file twice to honour its duration
    lp = out_dir / f"{name}.ffconcat"
    lp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return SeqLayer(lp, box[0], box[1], box[2] - box[0], box[3] - box[1], start, start + total / fps, len(runs),
                    total)
