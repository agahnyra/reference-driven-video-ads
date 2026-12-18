"""Cut alignment to beats (pure). Each cut (end of a slot) moves to the nearest beat within the tolerance when
the new slot length stays inside its template range and inside the clip; otherwise the cut stays."""
from __future__ import annotations

import bisect
import math


def align_cuts(lengths: list[float], ranges: list[tuple[float, float]], max_len: list[float], beats: list[float],
               tolerance: float) -> tuple[list[float], list[dict]]:
    """Returns the new slot lengths and one note per moved cut. The last slot's end (video end) is not moved."""
    beats = sorted(beats)
    out = list(lengths)
    notes: list[dict] = []
    t = 0.0
    for i in range(len(out) - 1):
        cut = t + out[i]
        j = bisect.bisect_left(beats, cut)
        near = [b for b in beats[max(0, j - 1): j + 1]]
        if near:
            b = min(near, key=lambda x: abs(x - cut))
            delta = b - cut
            new_i, new_next = out[i] + delta, out[i + 1] - delta
            lo_i, hi_i = ranges[i]
            lo_n, hi_n = ranges[i + 1]
            if (abs(delta) <= tolerance and lo_i <= new_i <= min(hi_i, max_len[i])
                    and lo_n <= new_next <= min(hi_n, max_len[i + 1]) and abs(delta) > 1e-3):
                out[i], out[i + 1] = round(new_i, 3), round(new_next, 3)
                notes.append({"cut": i + 1, "from": round(cut, 3), "to": round(b, 3)})
        t += out[i]
    return out, notes


def fit_to_speech(lengths: list[float], ranges: list[tuple[float, float]], max_len: list[float],
                  need: list[float], grid: dict | None = None,
                  bar_cuts: set[int] | frozenset[int] = frozenset()) -> tuple[list[float], list[dict]]:
    """A slot whose voiceover (lead-in + speech + tail) is longer than the slot grows towards ``need``, within its
    template range and its clip, by taking time from the next slot (which keeps its own minimum and its own need).
    The video length is unchanged; the last slot cannot grow. Returns new lengths and one note per moved cut.

    With the plan's cut grid (F3x-4 PQ-7) the moved cut lands on a grid beat: the first beat that covers the need,
    else the last beat inside the allowed growth (the line then fits as far as it can, still on the beat); with no
    beat inside the allowed growth the cut stays where it is (never off the grid; the line then overruns and
    ``place_lines`` shifts it, as any other overrun).

    ``bar_cuts`` (cut numbers, 1-based: cut k ends slot k) are the cuts planning put on a bar (the climax and the
    closing). Such a cut never moves by less than a bar, so a fit cannot pull the climax cut one beat off its bar.
    A slot that ends on one takes its room before it first: its start cut moves
    earlier, onto a beat, from the slot before (which keeps its range and its own need) when that cut is not a bar
    cut; whatever is still short moves the bar cut by whole bars when they fit, else the cut stays on its bar, the
    line overruns (``place_lines``) and a note says so."""
    from app.p4_planning.audio.grid import grow_on_grid

    out = list(lengths)
    notes: list[dict] = []
    t = 0.0
    for i in range(len(out) - 1):
        short = need[i] - out[i]
        if short > 1e-3 and grid and (i + 1) in bar_cuts:
            short, t = _fit_before_bar(out, ranges, max_len, need, grid, bar_cuts, notes, i, t, short)
            if short > 1e-3:
                cap = min(min(ranges[i][1], max_len[i]) - out[i], out[i + 1] - max(ranges[i + 1][0], need[i + 1]))
                bar = grid.get("beats_per_bar", 4) * grid["beat_sec"]
                k = math.ceil(short / bar - 1e-6)
                cut = round(t + out[i], 3)
                if k * bar <= cap + 1e-6:
                    out[i], out[i + 1] = round(out[i] + k * bar, 3), round(out[i + 1] - k * bar, 3)
                    notes.append({"cut": i + 1, "from": cut, "to": round(cut + k * bar, 3),
                                  "reason": f"voiceover (bar cut moved {k} whole bar(s))"})
                else:
                    notes.append({"cut": i + 1, "kept": cut, "short_sec": round(short, 3),
                                  "reason": "bar cut kept on its bar: the line overruns it"})
            t += out[i]
            continue
        if short > 1e-3:
            lo_n = max(ranges[i + 1][0], need[i + 1])
            cap = min(min(ranges[i][1], max_len[i]) - out[i], out[i + 1] - lo_n)
            grow = min(short, cap)
            if grid and grow > 1e-3:
                cut = t + out[i]
                up = grow_on_grid(cut, short, grid) - cut
                if up <= cap + 1e-6:
                    grow = up
                else:
                    step, off = grid["beat_sec"], grid.get("offset", 0.0)
                    down = off + ((cut + cap - off + 1e-6) // step) * step - cut  # last beat inside the cap
                    grow = down if down > 1e-3 else 0.0  # no beat inside the cap: the cut stays on its beat
            if grow > 1e-3:
                cut = t + out[i]
                out[i], out[i + 1] = round(out[i] + grow, 3), round(out[i + 1] - grow, 3)
                notes.append({"cut": i + 1, "from": round(cut, 3), "to": round(cut + grow, 3), "reason": "voiceover"})
        t += out[i]
    return out, notes


def _fit_before_bar(out: list[float], ranges: list[tuple[float, float]], max_len: list[float], need: list[float],
                    grid: dict, bar_cuts, notes: list[dict], i: int, t: float, short: float) -> tuple[float, float]:
    """Slot ``i`` ends on a bar cut: move its start cut (cut ``i``) earlier onto a beat, taking the time from slot
    ``i - 1``. Returns (still short, the slot's new start)."""
    if i == 0 or i in bar_cuts:
        return short, t
    cap = min(min(ranges[i][1], max_len[i]) - out[i], out[i - 1] - max(ranges[i - 1][0], need[i - 1]))
    if cap <= 1e-3:
        return short, t
    step, off = grid["beat_sec"], grid.get("offset", 0.0)
    at = off + math.floor((t - short - off) / step + 1e-6) * step       # the beat that covers the need
    if t - at > cap + 1e-6:
        at = off + math.ceil((t - cap - off) / step - 1e-6) * step      # else the earliest beat inside the cap
    back = round(t - at, 3)
    if back <= 1e-3:
        return short, t
    out[i - 1], out[i] = round(out[i - 1] - back, 3), round(out[i] + back, 3)
    notes.append({"cut": i, "from": round(t, 3), "to": round(t - back, 3),
                  "reason": "voiceover (room taken before a bar cut)"})
    return short - back, round(t - back, 4)


def _partial_reason(k: int, nxt: int, n: int, was: float, want: float, got: float, a: float, b: float,
                    own_lo: float, own_hi: float) -> str:
    """The change_log reason of a voice-led cut that could not reach its target: how far it moved of how far it was
    wanted, and the slot range that stopped it (slot k before the cut, or the slots after it up to the next fixed cut
    or the end; the slots are 1-based, cut k ends slot k)."""
    after = f"slot {k + 1}" if nxt == k + 1 else f"slots {k + 1}-{nxt}"
    if want < got:
        why = f"slot {k} min" if abs(a - own_lo) <= 1e-6 else f"{after} max"
    else:
        why = f"slot {k} max" if abs(b - own_hi) <= 1e-6 else f"{after} min"
    head = "partial shift" if abs(got - was) > 1e-3 else "voice-led cut kept"
    return f"{head}: {abs(got - was):.2f} of {abs(want - was):.2f} s, limited by {why}"


def cuts_to_voice(lengths: list[float], ranges: list[tuple[float, float]], max_len: list[float],
                  targets: dict[int, float], grid: dict | None, fixed: set[int] | frozenset[int],
                  snap_tol: float, on_beat: dict[int, tuple[float, float]] | None = None
                  ) -> tuple[list[float], list[dict]]:
    """Voice-led cuts (creative direction G3): cut k (1-based, it ends slot k) moves
    to ``targets[k]`` (a sentence's first word minus a small lead), onto the nearest grid beat when one is within
    ``snap_tol``. ``fixed`` cuts (the climax and closing bar cuts) never move. A cut without a target keeps the
    length of the slot before it, or shortens it (to its minimum at most) when the next voice-led cut in the stretch
    wants to come earlier (audio 1.98). Every slot stays inside its template range and its clip, and the slots up to
    the next fixed cut (or the end) keep room for their minimum and their maximum lengths; a target outside that moves
    as far as it can, noted "partial shift: X of Y s, limited by ..." (audio 1.98; before, the whole stretch kept its
    old lengths). If the slot before a fixed cut or the last slot would still leave its range (an invalid storyboard),
    that stretch keeps its old lengths. The video length is unchanged. Returns the lengths and one note per moved or
    clamped cut (pure).

    ``on_beat`` {cut: (lo, hi)} marks cuts that must also land on a beat, such as the voice-led cut into the climax:
    off the grid, QA's payoff_on_accent fails and the music's peak, locked to the grid, misses the cut. Such a cut
    goes to the grid beat nearest its target inside [lo, hi] (the window that keeps its sentence's first word in the
    anchor window) and its slot ranges; with no beat there it follows the voice (noted)."""
    n = len(lengths)
    total = round(sum(lengths), 3)
    old = [0.0]
    for ln in lengths:
        old.append(round(old[-1] + ln, 3))
    lo = [r[0] for r in ranges]
    hi = [min(r[1], m) for r, m in zip(ranges, max_len, strict=True)]
    cuts = list(old)
    notes: list[dict] = []
    for k in range(1, n):
        if k in fixed:
            continue
        nxt = next((j for j in range(k + 1, n) if j in fixed), n)
        end = old[nxt] if nxt < n else total
        room_min, room_max = sum(lo[k:nxt]), sum(hi[k:nxt])
        a = max(cuts[k - 1] + lo[k - 1], end - room_max)  # audio 1.98: the slots after it can hold the stretch
        b = min(cuts[k - 1] + hi[k - 1], end - room_min)
        if k in targets and on_beat and k in on_beat and grid:
            want = targets[k]
            wlo, whi = max(on_beat[k][0], a), min(on_beat[k][1], b)
            bs, off = grid["beat_sec"], grid.get("offset", 0.0)
            beats = [off + m * bs for m in range(math.ceil((wlo - off) / bs - 1e-9),
                                                 math.floor((whi - off) / bs + 1e-9) + 1)]
            if beats:
                want = round(min(beats, key=lambda x: (abs(x - want), x)), 3)
                notes.append({"cut": k, "on_beat": want, "voice": round(targets[k], 3),
                              "reason": "the cut into the payoff on the grid beat nearest the voice"})
            else:
                notes.append({"cut": k, "on_beat": None, "voice": round(targets[k], 3),
                              "reason": "no grid beat in the payoff cut's anchor window: it follows the voice"})
        elif k in targets:
            want = targets[k]
            if grid:
                beat = grid.get("offset", 0.0) + round((want - grid.get("offset", 0.0)) / grid["beat_sec"]) * grid[
                    "beat_sec"]
                if abs(beat - want) <= snap_tol + 1e-9:
                    want = beat
        else:
            want = cuts[k - 1] + (old[k] - old[k - 1])
            nt = next((j for j in sorted(targets) if k < j < nxt), None)
            if nt is not None:  # audio 1.98: room for the next voice-led cut that wants to come earlier
                want = min(want, targets[nt] - sum(lo[k:nt]))
        c = round(min(max(want, a), b), 3) if a <= b else old[k]
        if abs(c - old[k]) > 1e-3 or (k in targets and abs(c - want) > 1e-3):
            note = {"cut": k, "from": old[k], "to": c, "reason": "voice-led cut" if k in targets else "follows"}
            if k in targets and abs(c - want) > 1e-3:
                note["wanted"] = round(want, 3)
                note["reason"] = _partial_reason(k, nxt, n, old[k], want, c, a, b, cuts[k - 1] + lo[k - 1],
                                                 cuts[k - 1] + hi[k - 1])
            notes.append(note)
        cuts[k] = c
    # a stretch whose last slot (before a fixed cut, or the video end) leaves its range keeps its old lengths
    bounds = [0, *sorted(f for f in fixed if 0 < f < n), n]
    for s0, s1 in zip(bounds, bounds[1:], strict=False):
        last = (old[s1] if s1 < n else total) - cuts[s1 - 1]
        if s1 - 1 > s0 and not (lo[s1 - 1] - 1e-6 <= last <= hi[s1 - 1] + 1e-6):
            for k in range(s0 + 1, s1):
                cuts[k] = old[k]
            notes = [x for x in notes if not s0 < x["cut"] < s1] + [
                {"cut": s1 - 1, "kept": old[s1 - 1], "reason": "voice-led cuts kept: the slot before the next "
                                                               "fixed cut would leave its range"}]
    out = [round((cuts[k + 1] if k + 1 < n else total) - cuts[k], 3) for k in range(n)]
    return out, notes


def place_lines(anchors: list[float], durations: list[float], total: float, gap: float) -> tuple[list[float], bool]:
    """Voiceover line starts (in timeline order). Each line starts at its anchor (slot start + lead-in) unless the
    previous line has not finished plus ``gap``; then the lines are pulled back so the last one ends inside the
    video, never before 0. Returns the starts and whether all lines fit without overlap."""
    out: list[float] = []
    for a, _ in zip(anchors, durations, strict=True):
        s = a if not out else max(a, out[-1] + durations[len(out) - 1] + gap)
        out.append(s)
    limit = total
    for i in range(len(out) - 1, -1, -1):
        out[i] = max(0.0, min(out[i], limit - durations[i]))
        limit = out[i] - gap
    no_overlap = all(out[i] + durations[i] + gap <= out[i + 1] + 1e-6 for i in range(len(out) - 1))
    fits = no_overlap and (not out or out[-1] + durations[-1] <= total + 1e-6)
    return [round(x, 3) for x in out], fits


def beat_grid(bpm: float, duration: float, offset: float = 0.0) -> list[float]:
    if not bpm or bpm <= 0:
        return []
    step = 60.0 / bpm
    n = int((duration - offset) / step) + 1
    return [round(offset + k * step, 3) for k in range(max(0, n))]
