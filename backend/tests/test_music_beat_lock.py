"""PQ-7: the music's beats must sit on the cut grid. Beats are tracked over the
whole track (no trim) on a fine onset envelope, old sidecars are refreshed (code only), and the stretched bed shifts
by the median beat offset so one off-line beat no longer sets the phase."""
import json

import numpy as np
import pytest
from scipy.io import wavfile

from app.core import storage
from app.core.rules import load_settings
from app.p4_planning.audio import grid as g
from app.p4_planning.audio import music_analysis as MA
from app.p4_planning.audio import service as svc
from app.p4_planning.audio.music_edit import MusicEdit, Segment

SR = 22050


def _clicks(path, bpm=120.0, dur=16.0, quiet_after=None):
    n = int(dur * SR)
    x = np.zeros(n, dtype=np.float32)
    for t in np.arange(0.25, dur, 60.0 / bpm):
        i = int(t * SR)
        amp = 0.03 if quiet_after is not None and t > quiet_after else 0.8
        x[i:i + 200] += amp * np.hanning(200)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), SR, x)


def test_phase_offset_is_the_median_beat_offset():
    grid = {"bpm": 120.0, "beat_sec": 0.5, "offset": 0.0}
    beats = [0.06 + 0.5 * k for k in range(20)] + [0.3]  # one off-line beat does not move the median
    assert g.phase_offset(beats, grid, 12.0) == pytest.approx(0.06, abs=1e-3)
    assert g.phase_offset([], grid, 12.0) == 0.0


def test_lock_to_grid_shifts_the_bed_so_the_beats_land_on_the_grid():
    grid = {"bpm": 120.0, "beat_sec": 0.5, "offset": 0.0}
    an = {"measurements": {"beats": [0.56 + 0.5 * k for k in range(40)], "downbeats": [], "duration": 22.0}}
    ed = MusicEdit(12.0, 0.5, [Segment(0.5, 12.5, 0.0)], 0.4, 1.0, 0.0, None, None)
    before, _ = svc.edit_beats(ed, an)
    assert all(abs(b - round(b / 0.5) * 0.5) > 1 / 30 for b in before[:5])
    svc._lock_to_grid(ed, an, grid)
    after, _ = svc.edit_beats(ed, an)
    tol = g.tolerance_sec()
    assert all(abs(b - round(b / 0.5) * 0.5) <= tol for b in after) and ed.in_point == pytest.approx(0.56)
    assert any("beat phase moved +60 ms" in n for n in ed.notes)


def test_beats_cover_a_track_with_a_quiet_second_half(tmp_path):
    """librosa's default trim once dropped every beat after 7.4 s of an 18 s generated track."""
    p = tmp_path / "t.wav"
    _clicks(p, quiet_after=7.0)
    m = MA.measure(p)
    assert m.beats[-1] > 15.0 and abs(m.tempo - 120) < 3


def test_an_old_sidecar_gets_its_beats_refreshed_on_load():
    rel = "audio_library/test_refresh.wav"
    _clicks(storage.abspath(rel), quiet_after=7.0)
    side = MA.analysis_path(rel)
    side.parent.mkdir(parents=True, exist_ok=True)
    side.write_text(json.dumps({"code_version": "music_analysis_code@1.2", "observation": {"keep": 1},
                                "measurements": {"tempo": 120.0, "beats": [0.25, 0.75], "downbeats": [0.25],
                                                 "duration": 16.0, "tempo_hint": 120.0}}), encoding="utf-8")
    doc = MA.load_analysis(rel)
    assert doc["code_version"] == MA.CODE_VERSION and doc["beats_refreshed_from"] == "music_analysis_code@1.2"
    assert doc["observation"] == {"keep": 1} and doc["measurements"]["beats"][-1] > 15.0
    assert json.loads(side.read_text(encoding="utf-8"))["code_version"] == MA.CODE_VERSION
    assert load_settings("audio").get("music_analysis")["beat_hop"] == 128


def test_bar_shift_puts_the_downbeats_on_the_bars():
    grid = {"bpm": 120.0, "beat_sec": 0.5, "offset": 0.0}
    downs = [0.5 + 2.0 * k for k in range(6)]                 # downbeats on grid beats 1, 5, 9 ...
    assert g.bar_shift(downs, grid, 12.0, 4) == 1               # one beat earlier: beats 0, 4, 8 ...
    assert g.bar_shift([1.5 + 2.0 * k for k in range(6)], grid, 12.0, 4) == -1
    assert g.bar_shift([2.0 * k for k in range(6)], grid, 12.0, 4) == 0
    assert g.bar_shift(downs, grid, 12.0, 4, [0, -1]) == 0      # the only phase that fits is not allowed
    assert g.bar_shift([], grid, 12.0, 4) == 0


def test_lock_to_grid_moves_the_downbeats_onto_the_bars():
    """With the beats on the grid, the bed moves by whole beats so its downbeats sit on the
    plan's bars (0, 4, 8 ... beats), where planning put the cuts into the climax and the closing."""
    grid = {"bpm": 120.0, "beat_sec": 0.5, "offset": 0.0}
    beats = [0.5 * k for k in range(50)]
    an = {"measurements": {"beats": beats, "downbeats": beats[1::4], "duration": 25.0}}   # track bars on beat 1
    ed = MusicEdit(12.0, 2.0, [Segment(2.0, 14.0, 0.0)], 0.4, 1.0, 0.0, None, None)
    svc._lock_to_grid(ed, an, grid)
    _, downs = svc.edit_beats(ed, an)
    assert downs[:3] == [0.0, 2.0, 4.0] and ed.in_point == pytest.approx(2.5)
    assert any("downbeats moved -1 beat(s)" in n for n in ed.notes)
    # a peak that would move further than max_peak_shift_sec from its target keeps the bed where it is
    ed2 = MusicEdit(12.0, 2.0, [Segment(2.0, 14.0, 0.0)], 0.4, 1.0, 0.0, 6.0, 6.0)
    svc._lock_to_grid(ed2, {"measurements": {"beats": beats, "downbeats": beats[2::4],
                                    "duration": 25.0}}, grid)
    assert ed2.in_point == 2.0 and ed2.peak_lands_at == 6.0                 # 2 beats = 1.0 s > 0.6 s
