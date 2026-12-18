"""F3x-4 (PQ-7): the cut grid. One tempo is chosen for the plan before any music exists; planning snaps the
slot cuts to its beats, the generated music is asked for that tempo, and the music bed is time-stretched and
phase-aligned onto it (music_edit), so the cuts land on the music's beats (F3x-4 §2 PQ-7: ≥ 70 % of the cuts on a
beat within ±1 frame). All functions here are pure except ``store_grid`` / ``grid_of`` (plan_meta)."""
from __future__ import annotations

import bisect
import statistics

from app.core.rules import load_settings
from app.p4_planning.audio import music_prompt

VERSION = "cut_grid@1.0"


def _cfg() -> dict:
    return load_settings("audio").get("cut_grid")


def tolerance_sec(cfg: dict | None = None) -> float:
    """PQ-7 tolerance: ``tolerance_frames`` frames of the output frame rate (render.json)."""
    c = cfg or _cfg()
    return round(c["tolerance_frames"] / load_settings("render").get("output")["fps"], 4)


def choose_grid(lengths: list[float], profile_bpm: float | None = None, cfg: dict | None = None,
                bpm_range: tuple[float, float] | list[float] | None = None) -> dict:
    """Tempo of the plan: the music_generation rule (approved reference tempo inside the range, else the tempo that
    puts the median slot on a whole number of beats, closest to the preferred tempo). Offset 0: beat 0 is the video
    start, so the first cut of a whole-beat slot is on the grid. ``bpm_range`` (set variety): a set ad's
    music lane band (``set_voice.pick_lane``) replaces the global range; None keeps it (RQ2)."""
    g = load_settings("audio").get("music_generation")
    c = cfg or _cfg()
    rng = tuple(bpm_range) if bpm_range else tuple(g["bpm_range"])
    bpm, how = music_prompt.target_bpm(lengths, rng, g["beats_per_cut"], g["bpm_preferred"], profile_bpm)
    return {"bpm": bpm, "beat_sec": round(60.0 / bpm, 6), "offset": 0.0, "beats_per_bar": c["beats_per_bar"],
            "bpm_source": how, "version": VERSION}


def beats(grid: dict, total: float) -> list[float]:
    step, off = grid["beat_sec"], grid.get("offset", 0.0)
    n = int((total - off) / step + 1e-9) + 1
    return [round(off + k * step, 4) for k in range(max(0, n))]


def snap_lengths(lengths: list[float], ranges: list[tuple[float, float]], max_len: list[float], grid: dict,
                 cfg: dict | None = None) -> tuple[list[float], dict]:
    """Every cut (slot end, the last excepted: the video length stays) moves to a grid beat. Left to right, each cut
    takes the beat nearest to where the slot's own length would put it, searched up to ``max_shift_beats`` away,
    such that the slot stays inside its range and clip room and the slots after it can still fill the rest of the
    video inside theirs. A cut with no such beat keeps its length (clamped to what stays feasible)."""
    c = cfg or _cfg()
    n = len(lengths)
    if n < 2:
        return list(lengths), {"cuts": 0, "on_beat": 0, "ratio": 1.0, "moved": [], "kept": []}
    total = sum(lengths)
    hi = [min(r[1], m) for r, m in zip(ranges, max_len, strict=True)]
    lo = [r[0] for r in ranges]
    step = grid["beat_sec"]
    off = grid.get("offset", 0.0)
    reach = c["max_shift_beats"] * step
    out: list[float] = []
    moved, kept = [], []
    prev = 0.0
    for i in range(n - 1):
        want = prev + lengths[i]
        rest_lo, rest_hi = sum(lo[i + 1:]), sum(hi[i + 1:])
        # feasible window for this cut
        a = max(prev + lo[i], total - rest_hi)
        b = min(prev + hi[i], total - rest_lo)
        k0 = round((want - off) / step)
        cands = sorted({k0 + d for d in range(-c["max_shift_beats"] - 1, c["max_shift_beats"] + 2)},
                       key=lambda k: abs(off + k * step - want))
        pick = next((off + k * step for k in cands
                     if a - 1e-6 <= off + k * step <= b + 1e-6 and abs(off + k * step - want) <= reach + 1e-6), None)
        if pick is None:
            cut = min(max(want, a), b) if a <= b else want
            kept.append({"cut": i + 1, "at": round(cut, 3), "reason": "no grid beat inside the slot ranges"})
        else:
            cut = pick
            if abs(pick - want) > 1e-3:
                moved.append({"cut": i + 1, "from": round(want, 3), "to": round(pick, 3)})
        cut = round(cut, 3)  # PQ-14: lengths are differences of ms cut times, so they sum to the exact total
        out.append(round(cut - prev, 3))
        prev = cut
    out.append(round(round(total, 3) - prev, 3))
    rep = on_beat(out, beats(grid, total + step), tolerance_sec(c))
    return out, {**rep, "moved": moved, "kept": kept}


def cut_times(lengths: list[float]) -> list[float]:
    t, out = 0.0, []
    for x in lengths[:-1]:
        t += x
        out.append(round(t, 4))
    return out


def on_beat(lengths: list[float], beat_times: list[float], tol: float) -> dict:
    """PQ-7 measure: share of cuts within ``tol`` of a beat."""
    cuts = cut_times(lengths)
    bs = sorted(beat_times)
    hits = 0
    for t in cuts:
        j = bisect.bisect_left(bs, t)
        near = bs[max(0, j - 1): j + 1]
        if near and min(abs(b - t) for b in near) <= tol + 1e-6:
            hits += 1
    return {"cuts": len(cuts), "on_beat": hits, "ratio": round(hits / len(cuts), 3) if cuts else 1.0}


def grow_on_grid(cut: float, need: float, grid: dict | None) -> float:
    """Voiceover fit: a cut that has to move later by ``need`` goes to the next grid beat at or after it."""
    if not grid:
        return cut + need
    step, off = grid["beat_sec"], grid.get("offset", 0.0)
    k = -(-((cut + need - off) - 1e-6) // step)
    return round(off + k * step, 4)


# ----------------------------------------------------------------------------- music conform (pure)
def track_bpm(beat_times: list[float], run_tol: float | None = None) -> float | None:
    """Tempo from the beat times by a least-squares line (more precise than the tracker's rounded estimate).

    With ``run_tol`` the line is fitted on the longest run of regular beats only (every interval within
    ``run_tol`` of the median interval): the fit counts beats by index, so one beat the tracker inserted or
    dropped tilts it: two short intervals in an outro can give 109.84 BPM for a 108.4 BPM track and stretch the
    bed the wrong way."""
    if len(beat_times) < 4:
        return None
    if run_tol is not None:
        ivl = [b - a for a, b in zip(beat_times, beat_times[1:], strict=False)]
        med = statistics.median(ivl)
        best, start = (0, 0), None
        for i, d in enumerate([*ivl, None]):
            if d is not None and abs(d - med) <= run_tol * med:
                start = i if start is None else start
            elif start is not None:
                best, start = max(best, (i - start, start)), None
        if best[0] >= 3:
            beat_times = beat_times[best[1]:best[1] + best[0] + 1]
    xs = list(range(len(beat_times)))
    mx, my = statistics.fmean(xs), statistics.fmean(beat_times)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, beat_times, strict=True)) / sxx
    return round(60.0 / slope, 3) if slope > 0 else None


def tempo_ratio(track: float | None, grid_bpm: float, max_stretch: float) -> tuple[float, str]:
    """Playback-speed ratio that brings the track onto the grid tempo (tempo octaves allowed); 1.0 with a reason
    when the needed stretch is larger than ``max_stretch`` (an audible change)."""
    if not track:
        return 1.0, "track tempo unknown"
    cands = [grid_bpm / track, grid_bpm / (2 * track), 2 * grid_bpm / track]
    r = min(cands, key=lambda x: abs(x - 1.0))
    if abs(r - 1.0) > max_stretch:
        return 1.0, f"track {track:.1f} BPM is more than {max_stretch:.0%} from the grid {grid_bpm:.1f} BPM"
    return round(r, 5), f"stretched {track:.2f} → {grid_bpm:.2f} BPM (×{r:.4f})"


# ----------------------------------------------------------------------------- plan_meta
def store_grid(plan, grid: dict, report: dict | None = None) -> None:
    m = dict(plan.plan_meta or {})
    m["audio"] = {**m.get("audio", {}), "cut_grid": {**grid, **({"snap": report} if report else {})}}
    plan.plan_meta = m


def grid_of(plan) -> dict | None:
    g = ((plan.plan_meta or {}).get("audio") or {}).get("cut_grid")
    return g if g and g.get("beat_sec") else None


# ----------------------------------------------------------------------------- phase (F3x-4 PQ-7)
def _nearest_grid(t: float, grid: dict) -> float:
    step, off = grid["beat_sec"], grid.get("offset", 0.0)
    return off + round((t - off) / step) * step


def phase_offset(beats: list[float], grid: dict, total: float) -> float:
    """Median signed distance of the bed's beats (output time) from their nearest grid beat: one number for the
    whole bed, so a single off-line beat at the in-point does not set the phase."""
    d = sorted(b - _nearest_grid(b, grid) for b in beats if 0 < b < total)
    if not d:
        return 0.0
    n = len(d)
    return round(d[n // 2] if n % 2 else (d[n // 2 - 1] + d[n // 2]) / 2, 4)


def bar_shift(downbeats: list[float], grid: dict, total: float, beats_per_bar: int,
              allowed: list[int] | None = None) -> int:
    """F3x-5: whole beats n to move the bed so its downbeats land on the plan's bars
    (grid beats 0, beats_per_bar, 2 x beats_per_bar ... from the grid offset; planning snaps the cuts into the
    climax and the closing to them). A downbeat at grid beat k moves to beat k - n. Returns the n (from
    ``allowed``, default every phase) that puts the most downbeats on a bar, the smallest |n| on a tie; 0 without
    downbeats."""
    step, off = grid["beat_sec"], grid.get("offset", 0.0)
    ks = [round((d - off) / step) for d in downbeats if 0 <= d <= total]
    if not ks:
        return 0
    half = beats_per_bar // 2
    cands = allowed if allowed is not None else list(range(-half, beats_per_bar - half))
    return max(cands, key=lambda n: (sum((k - n) % beats_per_bar == 0 for k in ks), -abs(n), n))
