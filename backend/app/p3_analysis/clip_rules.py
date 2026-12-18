"""§3.3.1 candidate clip rules applied by code (pure functions, absolute media seconds)."""
from __future__ import annotations

from dataclasses import dataclass, field

from app.core.rules import Settings, load_settings


@dataclass
class Candidate:
    shot_number: int
    start: float
    end: float
    payload: dict = field(default_factory=dict)  # model answer for this clip
    notes: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


def apply_clip_rules(cands: list[Candidate], shots: dict[int, tuple[float, float]],
                     cfg: Settings | None = None) -> tuple[list[Candidate], list[tuple[Candidate, str]]]:
    """Clamp to the shot, snap to cuts within 0.5 s (if the clip stays <= max), drop < 1 s and > 8 s,
    drop clips overlapping an earlier clip of the same shot by more than 50% of the shorter clip."""
    cfg = cfg or load_settings("clip_rules")
    dur, snap, ov = cfg.get("duration"), cfg.get("snap_to_cut_sec"), cfg.get("max_overlap")
    kept: list[Candidate] = []
    dropped: list[tuple[Candidate, str]] = []
    for c in cands:
        s0, s1 = shots[c.shot_number]
        if c.start < s0 or c.end > s1:
            c.notes.append(f"clamped to shot {c.shot_number} ({s0:.2f}-{s1:.2f})")
            c.start, c.end = max(c.start, s0), min(c.end, s1)
        if 0 < c.start - s0 <= snap and c.end - s0 <= dur["max_sec"]:
            c.notes.append(f"start snapped {c.start:.2f} -> cut {s0:.2f}")
            c.start = s0
        if 0 < s1 - c.end <= snap and s1 - c.start <= dur["max_sec"]:
            c.notes.append(f"end snapped {c.end:.2f} -> cut {s1:.2f}")
            c.end = s1
        c.start, c.end = round(c.start, 3), round(c.end, 3)
        if c.duration < dur["min_sec"]:
            dropped.append((c, f"shorter than {dur['min_sec']} s ({c.duration:.2f} s)"))
        elif c.duration > dur["max_sec"] + 1e-6:
            dropped.append((c, f"longer than {dur['max_sec']} s ({c.duration:.2f} s)"))
        else:
            kept.append(c)
    kept.sort(key=lambda c: (c.shot_number, c.start, c.end))
    final: list[Candidate] = []
    for c in kept:
        clash = None
        for k in final:
            if k.shot_number != c.shot_number:
                continue
            overlap = min(k.end, c.end) - max(k.start, c.start)
            if overlap > 0 and overlap / min(k.duration, c.duration) > ov["ratio"] + 1e-9:
                clash = k
                break
        if clash:
            dropped.append((c, f"overlaps an earlier clip of shot {c.shot_number} "
                               f"({clash.start:.2f}-{clash.end:.2f}) by more than {int(ov['ratio'] * 100)}%"))
        else:
            final.append(c)
    return final, dropped
