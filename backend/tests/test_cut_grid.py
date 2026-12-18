"""PQ-7: the cut grid. Cuts snap to the plan's beats, the voiceover fit keeps them there, and the music
bed is stretched and phase-locked so its beats land on the same grid (≥ 70 % of the cuts on a beat, ±1 frame)."""
import statistics
from types import SimpleNamespace as NS

import pytest

from app.core.rules import load_settings
from app.p4_planning.audio import grid as g
from app.p4_planning.audio.beats import fit_to_speech
from app.p4_planning.audio.music_edit import bed_filter, plan_edit
from app.p4_planning.audio.service import edit_beats

TOL = g.tolerance_sec()


def _grid(bpm=120.0):
    return {"bpm": bpm, "beat_sec": 60.0 / bpm, "offset": 0.0, "beats_per_bar": 4}


def test_settings_and_tolerance_one_frame():
    c = load_settings("audio").get("cut_grid")
    assert c["tolerance_frames"] == 1 and 0 < c["max_stretch"] <= 0.1
    assert TOL == pytest.approx(1 / load_settings("render").get("output")["fps"], abs=1e-4)


def test_choose_grid_follows_the_music_generation_rule():
    gr = g.choose_grid([2.0, 2.2, 1.8, 2.5, 3.0])
    assert gr["beat_sec"] == pytest.approx(60.0 / gr["bpm"], abs=1e-5) and gr["offset"] == 0.0
    lo, hi = load_settings("audio").get("music_generation")["bpm_range"]
    assert lo <= gr["bpm"] <= hi
    assert g.choose_grid([2.0, 2.0], profile_bpm=96.0)["bpm"] == 96.0  # approved reference tempo wins


def test_snap_puts_every_cut_on_a_beat_inside_the_ranges():
    lengths = [2.3, 1.7, 2.9, 3.1, 2.0]
    ranges = [(1.5, 3.0), (1.0, 2.5), (2.0, 3.5), (2.0, 4.0), (1.5, 3.0)]
    room = [5.0] * 5
    out, rep = g.snap_lengths(lengths, ranges, room, _grid(120))
    assert sum(out) == pytest.approx(sum(lengths), abs=1e-3)  # the video length stays
    assert all(lo - 1e-6 <= x <= hi + 1e-6 for x, (lo, hi) in zip(out, ranges, strict=True))
    assert rep["ratio"] == 1.0 and rep["cuts"] == 4 and rep["on_beat"] == 4
    for t in g.cut_times(out):
        assert abs(t / 0.5 - round(t / 0.5)) * 0.5 <= TOL


def test_snap_keeps_a_cut_that_has_no_beat_inside_its_range():
    # slot 1 must be 1.10–1.15 s: no 0.5 s beat in reach → kept, reported
    out, rep = g.snap_lengths([1.12, 2.0, 2.0], [(1.10, 1.15), (1.0, 3.0), (1.0, 3.0)], [9, 9, 9], _grid(120))
    assert out[0] == pytest.approx(1.12) and rep["kept"][0]["cut"] == 1
    assert rep["on_beat"] >= 1 and rep["ratio"] < 1.0


def test_track_tempo_ignores_a_beat_the_tracker_inserted():
    # a real track's beat intervals (3 of 9 cuts landed on the beat); the two 0.42 s ones in the outro are
    # an inserted beat. The index fit read 109.84 BPM and the stretch slowed a 108.4 BPM track down.
    ivl = [0.534, 0.552, 0.551, 0.557, 0.552, 0.557, 0.552, 0.557, 0.551, 0.552, 0.551, 0.558, 0.557, 0.551, 0.558,
           0.551, 0.557, 0.552, 0.551, 0.558, 0.551, 0.552, 0.557, 0.551, 0.558, 0.551, 0.551, 0.546, 0.424, 0.418,
           0.546, 0.551, 0.563, 0.557, 0.563, 0.558, 0.563, 0.563, 0.569, 0.563, 0.546, 0.545]
    beats = [0.058]
    for d in ivl:
        beats.append(round(beats[-1] + d, 3))
    tol = load_settings("audio").get("cut_grid")["tempo_run_tol"]
    assert g.track_bpm(beats) > 109.5                                    # the old fit
    bpm = g.track_bpm(beats, tol)
    assert bpm == pytest.approx(60 / statistics.fmean(ivl[1:28]), abs=0.3) and 108.0 < bpm < 108.9
    assert g.tempo_ratio(bpm, 109.1, 0.08)[0] > 1.0                       # sped up onto the grid, not slowed
    steady = [0.31 + k * 60 / 108 for k in range(40)]
    assert g.track_bpm(steady, tol) == pytest.approx(108.0, abs=0.01)    # a clean track is unchanged


def test_track_tempo_regression_and_stretch_ratio():
    beats = [0.31 + k * 60 / 108 for k in range(40)]
    assert g.track_bpm(beats) == pytest.approx(108.0, abs=0.01)
    r, why = g.tempo_ratio(108.0, 110.0, 0.08)
    assert r == pytest.approx(110 / 108, abs=1e-4) and "stretched" in why
    assert g.tempo_ratio(55.0, 110.0, 0.08)[0] == pytest.approx(1.0)  # half-time track: octave, no stretch
    assert g.tempo_ratio(95.0, 110.0, 0.08) == (1.0, "track 95.0 BPM is more than 8% from the grid 110.0 BPM")


def test_stretched_bed_beats_land_on_the_grid():
    """A 108 BPM track on a 110 BPM grid: stretched and started on a beat, every beat inside the video is within
    one frame of a grid beat."""
    cfg = load_settings("audio").get("music_edit")
    track = [0.31 + k * 60 / 108 for k in range(80)]
    downs = track[::4]
    r = 110 / 108
    ed = plan_edit(40.0 / r, [d / r for d in downs], 20.0, 12.0 / r, 9.0, False, cfg, 1.0, 0.2 / r,
                   [b / r for b in track])
    ed.tempo_ratio = r
    out, _ = edit_beats(ed, {"measurements": {"beats": track, "downbeats": downs}})
    step = 60 / 110
    assert len(out) > 30
    assert max(abs(t / step - round(t / step)) * step for t in out) <= TOL
    assert f"rubberband=tempo={r:.5f}" in bed_filter(ed, 48000)


def test_loops_repeat_whole_bars_on_the_grid():
    cfg = load_settings("audio").get("music_edit")
    track = [k * 0.5 for k in range(20)]  # 120 BPM, 10 s track
    ed = plan_edit(10.0, track[::4], 25.0, None, None, False, cfg, 1.0, 0.0, track)
    assert len(ed.segments) > 1
    starts = [s.dst_start for s in ed.segments]
    assert all(abs(x / 2.0 - round(x / 2.0)) < 1e-6 for x in starts)  # each loop starts on a bar line


def test_voiceover_fit_moves_the_cut_to_a_grid_beat():
    out, notes = fit_to_speech([2.0, 3.0, 2.0], [(1.0, 4.0)] * 3, [9] * 3, [2.3, 0, 0], _grid(120))
    assert out[0] == pytest.approx(2.5) and out[1] == pytest.approx(2.5) and notes[0]["to"] == pytest.approx(2.5)
    # without a grid the old behaviour: just the need
    assert fit_to_speech([2.0, 3.0, 2.0], [(1.0, 4.0)] * 3, [9] * 3, [2.3, 0, 0])[0][0] == pytest.approx(2.3)


def test_grid_is_stored_in_plan_meta():
    plan = NS(plan_meta={"audio": {"x": 1}})
    g.store_grid(plan, _grid(), {"ratio": 1.0})
    assert g.grid_of(plan)["bpm"] == 120 and plan.plan_meta["audio"]["x"] == 1
    assert g.grid_of(NS(plan_meta={})) is None


def test_phase_lock_with_a_late_first_beat():
    """The first detected beat of a real track is at 2.25 s (intro). The in-point is locked to the beat phase
    extrapolated back into the intro (0.07 s), not left at 0 (median beat error was 0.08 s, now one frame)."""
    from app.p4_planning.audio.music_edit import beat_phase

    p = 60 / 110
    beats = [2.252 + k * p for k in range(30)]
    assert beat_phase(0.0, beats) == pytest.approx(2.252 - 4 * p, abs=1e-3)
    assert beat_phase(1.0, beats, "floor") == pytest.approx(2.252 - 3 * p, abs=1e-3)
    cfg = load_settings("audio").get("music_edit")
    ed = plan_edit(30.0, beats[::4], 12.0, None, None, False, cfg, 1.0, None, beats)
    assert ed.in_point == pytest.approx(2.252 - 4 * p, abs=1e-3)


def test_voiceover_fit_never_moves_a_cut_off_the_grid():
    """At 104.3 BPM, no beat inside the growth cap used to fall back to the raw need, moving the
    cut off the grid (2.301 -> 2.345). Now the cut stays on its beat and the line overruns instead."""
    gr = _grid(104.3)
    b = gr["beat_sec"]
    out, notes = fit_to_speech([4 * b, 4 * b, 4 * b], [(1.0, 4 * b + 0.05)] * 3, [9] * 3, [4 * b + 0.2, 0, 0], gr)
    assert out[0] == pytest.approx(4 * b, abs=1e-3) and notes == []


def test_snap_keeps_the_exact_total():
    """PQ-14: lengths were rounded one by one, so a 20 s template at 90 BPM came out at
    19.997 s. Cuts are rounded first and the lengths are their differences: the total is exact."""
    from app.p4_planning import template as tpl

    t = tpl.from_goal("sharing", "punchy", 20)
    lengths = [s.duration for s in t.slots]
    out, _ = g.snap_lengths(lengths, [(s.min_sec, s.max_sec) for s in t.slots], [s.max_sec for s in t.slots],
                            {"bpm": 90.0, "beat_sec": 60.0 / 90.0, "offset": 0.0})
    assert round(sum(out), 6) == 20.0
    third = 1.0 / 3.0
    out, _ = g.snap_lengths([third * 3, third * 4, third * 5, 15.0 - 4.0], [(0.4, 10.0)] * 4, [10.0] * 4,
                            {"bpm": 90.0, "beat_sec": 60.0 / 90.0, "offset": 0.0})
    assert round(sum(out), 6) == 15.0 and all(round(x, 3) == x for x in out)


def test_voiceover_fit_keeps_bar_cuts_on_their_bars():
    """At 109.1 BPM the fit once moved the climax cut one beat off bar 5 (10.999 ->
    11.549) for a 1.46 s line in a 1.1 s slot. A bar cut now moves only by whole bars; the room is taken before it
    first; otherwise the cut stays on its bar and the line overruns."""
    gr = {**_grid(109.1), "beats_per_bar": 4}
    b = gr["beat_sec"]
    pts = [0.0] + [round(k * b, 3) for k in (4, 8, 12, 15, 18, 20, 25, 28)] + [17.8, 20.0]   # a real plan's cuts
    lengths = [round(y - x, 3) for x, y in zip(pts, pts[1:], strict=False)]
    need = [1.376, 1.926, 2.057, 1.455, 1.507, 1.455, 1.926, 1.402, 2.005, 1.821]
    rng = [(1.0, 3.0)] * 10
    out, notes = fit_to_speech(lengths, rng, [9] * 10, need, gr, {6, 8})
    cuts = g.cut_times(out)
    assert cuts[5] == pytest.approx(20 * b, abs=2e-3)                        # the climax cut stays on bar 5
    assert {"cut": 6, "kept": round(20 * b, 3), "short_sec": pytest.approx(1.455 - 2 * b, abs=2e-3),
            "reason": "bar cut kept on its bar: the line overruns it"} in notes
    assert round(sum(out), 6) == 20.0
    # room before the bar cut: the slot's start moves one beat earlier, the bar cut stays
    out, notes = fit_to_speech([6 * b, 2 * b, 6 * b], [(0.5, 9.0)] * 3, [9] * 3, [2 * b, 2 * b + 0.3, 0], gr, {2})
    assert g.cut_times(out) == [pytest.approx(5 * b, abs=2e-3), pytest.approx(8 * b, abs=2e-3)]
    assert notes == [{"cut": 1, "from": round(6 * b, 3), "to": round(5 * b, 3),
                      "reason": "voiceover (room taken before a bar cut)"}]
    # no room before (that cut is a bar cut too) but a whole bar fits after: the bar cut moves one bar
    out, notes = fit_to_speech([4 * b, 2 * b, 10 * b], [(0.5, 9.0)] * 3, [9] * 3, [0, 2 * b + 0.3, 0], gr, {1, 2})
    assert g.cut_times(out) == [pytest.approx(4 * b, abs=2e-3), pytest.approx(10 * b, abs=2e-3)]
    assert notes[0]["reason"] == "voiceover (bar cut moved 1 whole bar(s))"
    # without bar cuts nothing changes: the cut goes to the next beat
    out, _ = fit_to_speech([4 * b, 2 * b, 10 * b], [(0.5, 9.0)] * 3, [9] * 3, [0, 2 * b + 0.3, 0], gr)
    assert g.cut_times(out)[1] == pytest.approx(7 * b, abs=2e-3)
