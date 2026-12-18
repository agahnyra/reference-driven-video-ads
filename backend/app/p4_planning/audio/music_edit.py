"""F5b music edit: code decides where the music starts, whether it loops, its fades, how the
track's peak meets the video's climax and how music and game audio duck under the voice. The result is a prepared
"music bed" (WAV, exact video length, normalised to ``music_edit.bed_lufs``) that the render mixes like any other
audio item. All decisions are pure functions; ``prepare_bed`` only executes them with FFmpeg."""
from __future__ import annotations

import bisect
import math
import statistics
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.core.rules import load_settings


@dataclass
class Segment:
    src_in: float
    src_out: float
    dst_start: float

    @property
    def length(self) -> float:
        return round(self.src_out - self.src_in, 3)


@dataclass
class MusicEdit:
    total: float
    in_point: float
    segments: list[Segment]
    fade_in: float
    fade_out: float
    crossfade: float
    peak_target: float | None          # video time the track's peak should land on
    peak_lands_at: float | None        # where it actually lands
    notes: list[str] = field(default_factory=list)
    # F3x-4 PQ-7: playback-speed ratio onto the plan's cut grid. Times in this edit (in-point, segments, the
    # track's beats) are in stretched time (track time / ratio); the bed trims at track time and stretches.
    tempo_ratio: float = 1.0
    fade_curve: str = "tri"  # FFmpeg afade curve of the fade-out (F3x-4: the ending over the end card)
    release_at: float | None = None  # G9: output time where the track's music ends (its release)
    hit_at: float | None = None  # G9: output time of the track's final hit (its last strong beat before the release)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["segments"] = [{**asdict(s), "length": s.length} for s in self.segments]
        d["loops"] = max(0, len(self.segments) - 1)
        return d


def _nearest(xs: list[float], t: float) -> float | None:
    if not xs:
        return None
    i = bisect.bisect_left(xs, t)
    near = xs[max(0, i - 1): i + 1]
    return min(near, key=lambda x: abs(x - t))


def beat_phase(t: float, beats: list[float], mode: str = "nearest") -> float:
    """The time nearest to (or at/before, ``mode='floor'``) ``t`` that is on the track's beat phase: the beat
    period from a least-squares line through the beats, extrapolated from the beat nearest to ``t`` (so an intro
    before the first detected beat is phase-locked too). Never below 0."""
    if len(beats) < 2:
        return t
    n = len(beats)
    mx, my = (n - 1) / 2, sum(beats) / n
    period = sum((i - mx) * (b - my) for i, b in enumerate(beats)) / sum((i - mx) ** 2 for i in range(n))
    if period <= 0:
        return t
    anchor = _nearest(beats, t)
    k = (t - anchor) / period
    k = math.floor(k + 1e-6) if mode == "floor" else round(k)
    out = anchor + k * period
    while out < 0:
        out += period
    return round(out, 3)


def plan_edit(track_dur: float, downbeats: list[float], total: float, peak_start: float | None,
              climax_start: float | None, intro_quiet: bool, cfg: dict, fade_out: float,
              onset: float | None = None, beats: list[float] | None = None,
              release: float | None = None, cut_at: float | None = None, hit_end: bool = False,
              final_hit: float | None = None, hit_lead: float = 0.0) -> MusicEdit:
    """In-point: the track's peak lands on the climax slot start (snapped to a downbeat so bars stay whole);
    without a peak/climax a quiet intro is skipped to the first downbeat. If the track (from the in-point) is too
    short, it loops on bar boundaries back to the in-point with a short crossfade.

    Music start: the bed is audible within ``max_onset_sec``. When the in-point lies in
    the track's leading silence (``onset``, the first audible moment) and the sound would start later than that:
      - one segment (the usual case: generated tracks are longer than the video): the silent lead is **filled**
        with the first bars after the onset, crossfaded into the track at the onset, so every later moment keeps
        its place and the peak still lands on the climax;
      - a looping bed: the in-point moves to the onset minus ``onset_pre_roll_sec`` (the loops then repeat sound,
        not silence).
    Either way the fade-in is only the anti-click fade.

    Cut grid (F3x-4 PQ-7, ``beats`` given: the track is already on the grid tempo): the in-point is on the track's
    beat phase (``beat_phase``; output t = 0 is a beat, so every beat lands on the grid; at most half a beat away),
    a trimmed or filled lead starts on the phase nearest the onset (audible within half a beat), and loops repeat
    whole bars (the crossfade runs past the bar line), so the phase never drifts.

    Release: a generated track can go silent seconds before its file ends and leave the CTA without music. When the
    track's music (``release``, its last audible moment) ends more
    than ``release_gap_sec`` before the video does, whole bars before its outro are played twice, so its natural
    ending lands at the video end (within half a bar; the end fade covers the rest). The repeated bars end one bar
    before the release (the final bar and its decay play once), both ends on downbeats, after the peak's landing,
    so the peak stays on the climax and the beat phase on the grid.

    Hit ending (creative direction G9, Ç-53; ``hit_end``): a track whose final hit
    (``final_hit``, else its release) would land later than ``hit_lead`` before the video end skips whole beats at
    ``cut_at`` (the end-card cut, else the last downbeat a bar before the end), so the hit lands at least
    ``hit_lead`` before the end, within one beat of it, and its natural decay plays out instead of being faded
    away. ``hit_at`` and ``release_at`` report where they land."""
    notes: list[str] = []
    db = sorted(d for d in downbeats if 0 <= d < track_dur)
    in_point = 0.0
    target = None
    if peak_start is not None and climax_start is not None:
        target = climax_start
        want = peak_start - climax_start
        if want < 0 and -want > cfg["max_peak_shift_sec"]:
            notes.append(f"track peak at {peak_start:.2f} s comes before the climax at {climax_start:.2f} s; "
                         "the track starts at 0 and the peak lands early")
            in_point = 0.0
        elif want < 0:
            in_point = 0.0  # peak within the allowed shift before the climax: no note
        else:
            snapped = _nearest(db, want) if db else want
            in_point = snapped if snapped is not None and abs(snapped - want) <= cfg["max_peak_shift_sec"] else want
    elif intro_quiet and db:
        in_point = db[0] if db[0] < track_dur / 3 else 0.0
        notes.append("quiet intro skipped to the first downbeat")
    in_point = round(max(0.0, min(in_point, max(0.0, track_dur - 1.0))), 3)
    bs = sorted(b for b in (beats or []) if 0 <= b < track_dur - 1.0)
    if bs:
        in_point = beat_phase(in_point, bs)
    xf = cfg["loop_crossfade_sec"]
    late = onset is not None and onset - in_point > cfg["max_onset_sec"]
    fill = late and track_dur - in_point >= total and onset + 2 * (onset - in_point) + xf <= track_dur
    trimmed = False
    if late and not fill:
        new = round(max(0.0, onset - cfg["onset_pre_roll_sec"]), 3)
        if bs:  # cut grid: start on the beat phase at the onset, the phase stays on the grid
            new = beat_phase(onset - cfg["onset_pre_roll_sec"], bs)
        notes.append(f"leading silence trimmed: the in-point moved from {in_point:.2f} s to {new:.2f} s "
                     f"(the track is audible from {onset:.2f} s)")
        in_point, trimmed = new, True
    segs: list[Segment] = []
    loop_end = max((d for d in db if d > in_point + 1.0), default=track_dur)
    region = loop_end - in_point
    if track_dur - in_point >= total or region <= 2 * xf:
        segs.append(Segment(in_point, round(min(track_dur, in_point + total), 3), 0.0))
        if track_dur - in_point < total:
            notes.append("track too short to loop; the end is padded with silence")
    else:
        # loop region: from the in-point to the last downbeat (whole bars). Joined with an acrossfade of xf, the
        # output length is sum(lengths) - xf × joins, so each full segment advances the timeline by region - xf.
        t = 0.0
        while True:
            remaining = total - t
            if region >= remaining:
                segs.append(Segment(in_point, round(in_point + max(remaining, xf), 3), round(t, 3)))
                break
            if bs and loop_end + xf <= track_dur:  # whole bars per loop: the crossfade runs past the bar line
                segs.append(Segment(in_point, round(loop_end + xf, 3), round(t, 3)))
                t += region
            else:
                segs.append(Segment(in_point, round(loop_end, 3), round(t, 3)))
                t += region - xf
        notes.append(f"track loops {len(segs) - 1}× on bars ({in_point:.2f}–{loop_end:.2f} s)")
    if release is not None and len(segs) == 1 and not fill and segs[0].dst_start == 0.0:
        segs = _repeat_before_outro(segs, release, total, db, peak_start, cfg, xf, notes)
        if hit_end and len(segs) == 1:
            if final_hit is not None:  # the hit lands hit_lead before the end, up to a beat earlier
                segs = _skip_to_release(segs, final_hit, total - hit_lead, bs or db, db, peak_start, cut_at, total,
                                        xf, notes, 1e-3, True)
            else:  # no beat strengths: the release lands at the end within half a beat (the card fade then applies)
                segs = _skip_to_release(segs, release, total, bs or db, db, peak_start, cut_at, total, xf, notes,
                                        cfg["release_gap_sec"], False)
    lands = None
    if peak_start is not None and target is not None and segs and segs[0].src_in <= peak_start < segs[0].src_out:
        lands = round(peak_start - in_point, 3)
    if fill:
        lead = round(onset - in_point, 3)
        main = segs[0]
        # output [0, lead) plays the track from just before the onset; at output time ``lead`` (after the
        # crossfade of xf) the track continues from the onset, i.e. output t <-> track in_point + t as before
        pre = round(max(0.0, onset - cfg["onset_pre_roll_sec"]), 3)
        if bs:  # cut grid: the filler plays on the same beat phase
            pre = beat_phase(onset - cfg["onset_pre_roll_sec"], bs)
        segs = [Segment(pre, round(pre + lead + xf, 3), 0.0), Segment(round(onset, 3), main.src_out, lead)]
        notes.append(f"leading silence filled: the first {lead:.2f} s play the bars after the onset "
                     f"({onset:.2f} s), crossfaded into the track; the timing and the peak stay")
    fade_in = cfg["fade_in_sec"] if in_point > 0 and not (trimmed or fill) else cfg["anti_click_sec"]
    return MusicEdit(round(total, 3), in_point, segs, fade_in, fade_out, xf if len(segs) > 1 else 0.0, target,
                     lands, notes, release_at=out_time(segs, release),
                     hit_at=out_time(segs, final_hit if final_hit is not None else release))


def out_time(segs: list[Segment], t: float | None) -> float | None:
    """Output time of track time ``t`` in the last segment that plays it; past the end of the last segment it is
    where ``t`` would fall if the track ran on (a decay tail beyond the video end)."""
    if t is None or not segs:
        return None
    for k, s in enumerate(reversed(segs)):
        if s.src_in - 1e-6 <= t <= s.src_out + 1e-6 or (k == 0 and t > s.src_in):
            return round(s.dst_start + t - s.src_in, 3)
    return None


def ending(total: float, end_card_start: float | None, min_fade: float, cfg: dict,
           release_at: float | None = None, hit_at: float | None = None,
           speech_end: float | None = None) -> tuple[float, str, str]:
    """F3x-4 PQ-11 ending (pure): with an end card the music keeps its beat for ``hold_sec`` after the end-card start
    (the end-card hit lands on full music) and then fades out over the rest of the end card with a decaying curve,
    never shorter than ``min_fade``: no abrupt stop. Returns (fade_out, curve, note).

    G9 hit ending (``mode`` "hit", Ç-53): the track's own composed ending resolves over the end card instead of
    stopping abruptly. When the final hit (``hit_at``) lands from
    ``hit_window_sec`` to ``min_hit_lead_sec`` before the video end, the music plays at full level with its natural
    decay; only when the decay (``release_at``) runs past the end does a ``tail_fade_sec`` fade close it, else
    the ``hit_fade_sec`` anti-click fade. Otherwise the fade above.

    N-6: the voice may read the CTA over the end card, and a card fade under those words would take the bed from
    about -17 to -54 dB. With ``speech_end`` (the last spoken word on the output) the hit must land after it, and a
    fade starts no earlier than it (at least ``tail_fade_sec`` long)."""
    if cfg.get("mode") == "hit" and hit_at is not None and \
            total - cfg["hit_window_sec"] - 1e-6 <= hit_at <= total - cfg["min_hit_lead_sec"] + 1e-6 and \
            (speech_end is None or hit_at >= speech_end - 1e-6):
        over = release_at is None or release_at > total + 1e-6
        fade = cfg["tail_fade_sec"] if over else cfg["hit_fade_sec"]
        return fade, "tri", (f"hit ending: the final hit at {hit_at:.2f} s, its tail "
                             + (f"runs past the end ({release_at if release_at is not None else 'unknown'}): "
                                f"{fade:.2f} s fade" if over else f"ends at {release_at:.2f} s")
                             + f" (video {total:.2f} s), no fade under the end card")
    if end_card_start is None or end_card_start >= total:
        return min_fade, "tri", "no end card: the standard fade-out"
    fade = max(min_fade, round(total - end_card_start - cfg["hold_sec"], 3))
    fade = min(fade, total)
    if speech_end is not None and total - fade < speech_end - 1e-6:  # N-6: never under the last words
        fade = round(max(cfg["tail_fade_sec"], total - speech_end), 3)
        return fade, cfg["curve"], (f"fades after the last word: {fade:.2f} s from {total - fade:.2f} s "
                                    f"(voice until {speech_end:.2f} s, end card at {end_card_start:.2f} s)")
    return fade, cfg["curve"], (f"fades over the end card: {fade:.2f} s from {total - fade:.2f} s "
                                f"(end card at {end_card_start:.2f} s)")


# ----------------------------------------------------------------------------- ducking (pure)
def speech_intervals(items: list[tuple[float, float]], merge_gap: float) -> list[tuple[float, float]]:
    xs = sorted((round(a, 3), round(b, 3)) for a, b in items if b > a)
    out: list[tuple[float, float]] = []
    for a, b in xs:
        if out and a - out[-1][1] <= merge_gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def duck_zones(intervals: list[tuple[float, float]], depth_db: float, zone: tuple[float, float] | None,
               zone_depth_db: float | None) -> tuple[list[tuple[float, float]], list[float]]:
    """Intervals split at the edges of ``zone`` (the narrated climax slot) with a depth each:
    inside the zone the duck is the shallower of the two depths, so the music lifts at the payoff (pure)."""
    if zone is None or zone_depth_db is None:
        return list(intervals), [depth_db] * len(intervals)
    za, zb = zone
    shallow = max(depth_db, zone_depth_db)
    iv, depths = [], []
    for a, b in intervals:
        for x, y, inside in ((a, min(b, za), False), (max(a, za), min(b, zb), True), (max(a, zb), b, False)):
            if y - x > 1e-6:
                iv.append((round(x, 3), round(y, 3)))
                depths.append(shallow if inside else depth_db)
    return iv, depths


def duck_gain_db(t: float, intervals: list[tuple[float, float]], depth_db: float | list[float], attack: float,
                 release: float) -> float:
    """Extra gain (≤ 0 dB) at time t: ramps down over ``attack`` before speech starts, stays at ``depth_db`` while
    speaking, ramps back over ``release`` after it ends. ``depth_db`` may be one depth per interval (the deepest
    weighted one wins). Reference implementation of ``duck_expr``."""
    depths = depth_db if isinstance(depth_db, list) else [depth_db] * len(intervals)
    g = 0.0
    for (a, b), d in zip(intervals, depths, strict=True):
        up = min(max((t - (a - attack)) / attack, 0.0), 1.0) if attack > 0 else float(t >= a)
        down = min(max(((b + release) - t) / release, 0.0), 1.0) if release > 0 else float(t <= b)
        g = min(g, d * min(up, down))
    return g


def duck_expr(intervals: list[tuple[float, float]], depth_db: float | list[float], attack: float,
              release: float) -> str | None:
    """FFmpeg ``volume`` expression (linear gain, eval=frame) equal to ``duck_gain_db``."""
    if isinstance(depth_db, list):
        if not intervals or not any(depth_db):
            return None
        if len(set(depth_db)) == 1:
            depth_db = depth_db[0]
        else:
            terms = [f"{d:.2f}*min(clip((t-{a - attack:.3f})/{attack:.3f},0,1),clip(({b + release:.3f}-t)/"
                     f"{release:.3f},0,1))" for (a, b), d in zip(intervals, depth_db, strict=True)]
            g = terms[0]
            for term in terms[1:]:
                g = f"min({g},{term})"
            return f"pow(10,min(0,{g})/20)"
    if not intervals or depth_db == 0:
        return None
    terms = []
    for a, b in intervals:
        up = f"clip((t-{a - attack:.3f})/{attack:.3f},0,1)"
        down = f"clip(({b + release:.3f}-t)/{release:.3f},0,1)"
        terms.append(f"min({up},{down})")
    w = terms[0]
    for term in terms[1:]:
        w = f"max({w},{term})"
    return f"pow(10,({depth_db:.2f}*{w})/20)"


# ----------------------------------------------------------------------------- FFmpeg execution
def _repeat_before_outro(segs: list[Segment], release: float, total: float, downbeats: list[float],
                         peak_start: float | None, cfg: dict, xf: float, notes: list[str]) -> list[Segment]:
    in_point = segs[0].src_in
    short = round(in_point + total - release, 3)
    if short <= cfg["release_gap_sec"] or len(downbeats) < 3:
        return segs
    bar = statistics.median(b - a for a, b in zip(downbeats, downbeats[1:], strict=False))
    k = max(1, round(short / bar))
    ends = [d for d in downbeats if d <= release - bar + 1e-6 and d - k * bar >= in_point - 1e-6
            and (peak_start is None or d > peak_start)]
    if not ends:
        notes.append(f"the track ends at {release:.2f} s, {short:.2f} s before the video, and has no whole bars to "
                     f"repeat before its outro; the end fade covers the rest")
        return segs
    b_end = ends[-1]
    a_start = min(downbeats, key=lambda d: abs(d - (b_end - k * bar)))
    first = round(b_end - in_point, 3)
    notes.append(f"the track ends at {release:.2f} s, {short:.2f} s before the video: {k} bar(s) before its outro "
                 f"({a_start:.2f}–{b_end:.2f} s) play twice, so its ending lands at the video end")
    return [Segment(in_point, round(b_end + xf, 3), 0.0),
            Segment(round(a_start, 3), round(a_start + total - first, 3), first)]


def _skip_to_release(segs: list[Segment], hit: float, target: float, beats: list[float],
                     downbeats: list[float], peak_start: float | None, cut_at: float | None, total: float, xf: float,
                     notes: list[str], tol: float, early: bool) -> list[Segment]:
    """G9 hit ending: the bed jumps forward by whole beats at one point (the end-card cut, else the last downbeat a
    bar before the end) so the track's final ``hit`` lands at ``target`` or up to one beat before it (``early``;
    else within half a beat of it; nothing moves when it is at most ``tol`` late). The jump
    comes after the peak's landing, so the peak stays on the climax; whole beats keep the grid phase."""
    in_point = segs[0].src_in
    excess = round(hit - in_point - target, 3)
    if excess <= tol or len(beats) < 4:
        return segs
    beat = statistics.median(b - a for a, b in zip(beats, beats[1:], strict=False))
    bar = statistics.median(b - a for a, b in zip(downbeats, downbeats[1:], strict=False)) if len(
        downbeats) > 2 else 4 * beat
    k = math.ceil(excess / beat - 1e-6) if early else round(excess / beat)
    if k < 1:
        return segs
    first_ok = (peak_start - in_point + bar) if peak_start is not None else bar
    if cut_at is not None and first_ok <= cut_at <= total - bar:
        j = round(cut_at, 3)
    else:
        cands = [d - in_point for d in downbeats if first_ok <= d - in_point <= total - bar]
        if not cands:
            notes.append(f"the final hit lands {excess:.2f} s too late; no room to skip to it, the ending fades")
            return segs
        j = round(cands[-1], 3)
    a, b = round(in_point + j, 3), round(in_point + j + k * beat, 3)
    notes.append(f"hit ending: {k} beat(s) skipped at {j:.2f} s ({a:.2f} -> {b:.2f} s in the track), so the "
                 f"track's final hit ({hit:.2f} s) lands at {hit - in_point - k * beat:.2f} s")
    return [Segment(in_point, round(a + xf, 3), 0.0), Segment(b, round(b + total - j, 3), j)]


def dropout_len(beat_sec: float | None, lo: float, hi: float) -> float:
    """G9: the drop-out before the climax cut lasts one beat or half a beat when that is within [lo, hi] (the one
    nearer the middle), else the middle of the range."""
    mid = round((lo + hi) / 2, 3)
    opts = [x for x in ((beat_sec or 0) / 2, beat_sec or 0) if lo - 1e-6 <= x <= hi + 1e-6]
    return round(min(opts, key=lambda x: abs(x - mid)), 3) if opts else mid


def dropout_gain(t: float, start: float, end: float, ramp: float, floor_db: float) -> float:
    """Linear gain of the drop-out (reference for ``dropout_expr``): down over ``ramp`` before ``start``, at
    ``floor_db`` until ``end - ramp``, back to full at ``end`` (the climax cut lands on full music)."""
    w = min(min(max((t - (start - ramp)) / ramp, 0.0), 1.0), min(max((end - t) / ramp, 0.0), 1.0))
    return 1.0 - w * (1.0 - 10 ** (floor_db / 20))


def dropout_expr(start: float, end: float, ramp: float, floor_db: float) -> str:
    w = f"min(clip((t-{start - ramp:.3f})/{ramp:.3f},0,1),clip(({end:.3f}-t)/{ramp:.3f},0,1))"
    return f"1-{1 - 10 ** (floor_db / 20):.5f}*{w}"


def bed_filter(edit: MusicEdit, sr: int) -> str:
    fc = []
    labels = []
    r = edit.tempo_ratio or 1.0
    # F3x-4: segment times are in stretched time; trim at track time, then stretch (pitch kept) onto the grid tempo
    stretch = f",rubberband=tempo={r:.5f}" if abs(r - 1.0) > 1e-5 else ""
    for i, s in enumerate(edit.segments):
        # a first segment with dst_start > 0 (the payoff phase's late start) enters after silence
        late = f",adelay={int(round(s.dst_start * 1000))}:all=1" if i == 0 and s.dst_start > 1e-6 else ""
        fc.append(f"[0:a]atrim={s.src_in * r:.4f}:{s.src_out * r:.4f},asetpts=PTS-STARTPTS{stretch},aresample={sr},"
                  f"aformat=sample_rates={sr}:channel_layouts=stereo{late}[s{i}]")
        labels.append(f"s{i}")
    cur = labels[0]
    for i in range(1, len(labels)):
        fc.append(f"[{cur}][{labels[i]}]acrossfade=d={edit.crossfade:.3f}:c1=qsin:c2=qsin[j{i}]")
        cur = f"j{i}"
    fo_st = max(0.0, edit.total - edit.fade_out)
    fc.append(f"[{cur}]atrim=0:{edit.total:.3f},apad=whole_dur={edit.total:.3f},"
              f"afade=t=in:d={edit.fade_in:.3f},afade=t=out:st={fo_st:.3f}:d={edit.fade_out:.3f}"
              f":curve={edit.fade_curve}[bed]")
    return ";".join(fc)


def prepare_bed(src: Path, edit: MusicEdit, dst: Path, duck: str | None = None,
                bed_lufs: float | None = None, dropout: str | None = None,
                speech: list[tuple[float, float]] | None = None,
                skip: list[tuple[float, float]] | None = None) -> dict:
    """Cut/loop/fade the track, normalise it to ``bed_lufs`` (default ``music_edit.bed_lufs``; F3x-5: the plan's
    music role may set another) with one static gain (measured first), then apply the ducking envelope. Returns
    the loudness info for the edit report."""
    from app.p5_render.ffmpeg import loudnorm_stats

    out = load_settings("render").get("output")
    ld = load_settings("render").get("loudness")
    me = load_settings("audio").get("music_edit")
    sr = out["sample_rate"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = dst.with_name(dst.stem + "_raw.wav")
    _raw_bed(src, edit, raw, sr)
    steady = _steady(raw, speech, skip, me.get("steady_bed"), sr)  # G9 / N-6: a steady bed under the voice
    stats = loudnorm_stats(raw, ld)
    measured = float(stats.get("input_i", -70.0))
    target = me["bed_lufs"] if bed_lufs is None else bed_lufs
    gain = 0.0 if measured <= -69.0 else round(target - measured, 2)
    af = f"volume={gain:.2f}dB"
    if duck:
        af += f",volume='{duck}':eval=frame"
    if dropout:  # G9: the bed falls silent just before the climax cut
        af += f",volume='{dropout}':eval=frame"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-af", af, "-c:a", "pcm_s24le", "-ar", str(sr),
                    str(dst)], check=True, capture_output=True)
    raw.unlink(missing_ok=True)
    return {"measured_lufs": measured, "gain_db": gain, "bed_lufs": target, "ducked": bool(duck),
            "steady": steady}


def ride(path: Path, speech: list[tuple[float, float]], skip: list[tuple[float, float]] | None,
         frame_sec: float, rc: dict, target_db: float) -> dict:
    """N-6 gain rider (in place): RMS level over ``frame_sec`` every ``rc['hop_sec']``; inside speech (outside
    ``skip`` and above ``rc['floor_db']``) the gain is ``target_db`` minus the level, clamped to
    [-``max_cut_db``, ``max_boost_db``], 0 elsewhere; moving-averaged over ``smooth_sec`` and interpolated per
    sample. Returns {target_dbfs, max_cut_db, max_boost_db} as applied."""
    import numpy as np
    import soundfile as sf

    y, sr = sf.read(str(path), always_2d=True)
    mono = y.mean(axis=1)
    win, hop = max(1, int(round(frame_sec * sr))), max(1, int(round(rc["hop_sec"] * sr)))
    c2 = np.concatenate([[0.0], np.cumsum(mono ** 2)])
    starts = np.arange(0, max(1, len(mono) - win + 1), hop)
    lv = 10 * np.log10(np.maximum((c2[starts + win] - c2[starts]) / win, 1e-12))
    t = (starts + win / 2) / sr
    half = frame_sec / 2
    inside = np.array([any(a - half <= x <= b + half for a, b in speech)
                       and not any(s0 - half < x < e0 + half for s0, e0 in (skip or [])) for x in t])
    g = np.where(inside & (lv > rc["floor_db"]), np.clip(target_db - lv, -rc["max_cut_db"], rc["max_boost_db"]), 0.0)
    k = max(1, int(round(rc["smooth_sec"] / rc["hop_sec"])))
    g = np.convolve(g, np.ones(k) / k, mode="same")
    gain = 10 ** (np.interp(np.arange(len(mono)) / sr, t, g) / 20)
    sf.write(str(path), y * gain[:, None], sr, subtype="PCM_24")
    return {"target_dbfs": round(float(target_db), 1), "max_cut_db": round(float(-g.min()), 1),
            "max_boost_db": round(float(g.max()), 1)}


def _raw_bed(src: Path, edit: MusicEdit, raw: Path, sr: int) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-filter_complex", bed_filter(edit, sr),
                    "-map", "[bed]", "-c:a", "pcm_s24le", "-ar", str(sr), str(raw)], check=True,
                   capture_output=True)


def measure_steady(src: Path, edit: MusicEdit, workdir: Path, speech: list[tuple[float, float]] | None,
                   skip: list[tuple[float, float]] | None = None) -> dict | None:
    """N-6 at the music pick: the same cut bed and steady step ``prepare_bed`` runs, without
    the loudness and ducking that follow it (they do not change the spread). None without speech."""
    if not speech:
        return None
    sr = load_settings("render").get("output")["sample_rate"]
    workdir.mkdir(parents=True, exist_ok=True)
    raw = workdir / "n6_bed_raw.wav"
    _raw_bed(src, edit, raw, sr)
    try:
        return _steady(raw, speech, skip, load_settings("audio").get("music_edit").get("steady_bed"), sr)
    finally:
        raw.unlink(missing_ok=True)


def _steady(raw: Path, speech: list[tuple[float, float]] | None, skip: list[tuple[float, float]] | None,
            cfg: dict | None, sr: int) -> dict | None:
    """G9 (creative direction): the bed under the voice moves less than ``max_spread_db``.
    The spread is measured per speech interval on the bed before ducking (the ducking is constant inside an
    interval); over the limit, a slow compressor with its threshold at the median speech-time level levels the
    whole bed (in place) and the spread is measured again. Still over it (a looped track can swing 12 dB under one
    long voiced stretch), a gain rider (``rider``, N-6) brings every speech-time frame toward
    that median, cutting at most ``max_cut_db`` and lifting at most ``max_boost_db``, smoothed over
    ``smooth_sec`` (the drop-out and silence are left alone). Returns the measures for the report (N-6)."""
    from app.p4_planning.audio import naturalness as nat

    if not cfg or not cfg.get("enabled") or not speech:
        return None

    def measure() -> tuple[dict, list[float]]:
        ts, lv = nat.levels_db(str(raw), cfg["frame_sec"], cfg["hop_sec"])
        res = nat.speech_spread(ts, lv, speech, cfg["frame_sec"], skip)
        half = cfg["frame_sec"] / 2
        inside = [v for t, v in zip(ts, lv, strict=True) if any(a <= t - half and t + half <= b for a, b in speech)
                  and v > -60.0]
        return res, inside

    before, inside = measure()
    out = {"before": before, "leveled": False, "max_spread_db": cfg["max_spread_db"]}
    if before["music_speech_spread_db"] is not None and before["music_speech_spread_db"] > cfg["max_spread_db"]:
        thr = round(statistics.median(inside), 1)
        lv = raw.with_name(raw.stem + "_lv.wav")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-af",
                        f"acompressor=threshold={thr:.1f}dB:ratio={cfg['ratio']}:attack={cfg['attack_ms']}"
                        f":release={cfg['release_ms']}:knee={cfg['knee_db']}", "-c:a", "pcm_s24le", "-ar", str(sr),
                        str(lv)], check=True, capture_output=True)
        lv.replace(raw)
        out.update(leveled=True, threshold_dbfs=thr)
        out["after"], inside = measure()
        rc = cfg.get("rider") or {}
        if rc.get("enabled") and out["after"]["music_speech_spread_db"] is not None and \
                out["after"]["music_speech_spread_db"] > cfg["max_spread_db"] and inside:
            out["rider"] = ride(raw, speech, skip, cfg["frame_sec"], rc, statistics.median(inside))
            out["after_rider"], _ = measure()
    final = out.get("after_rider") or out.get("after") or before
    out["music_speech_spread_db"] = final["music_speech_spread_db"]
    return out
