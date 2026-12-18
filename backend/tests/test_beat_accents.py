"""Every beat carries its measured strength; the accents of the music (strong downbeats,
section starts, the landed peak) are given on the output timeline to planning and the render (speed ramps, hits)."""
import json

import numpy as np
import pytest
from scipy.io import wavfile

from app.core import storage
from app.core.rules import load_settings
from app.p4_planning.audio import music_analysis as MA
from app.p4_planning.audio import service as svc
from app.p4_planning.audio.music_edit import MusicEdit, Segment

SR = 22050


def _bars(path, bpm=120.0, dur=16.0):
    """Clicks at ``bpm``; every fourth one (the downbeat) four times louder."""
    x = np.zeros(int(dur * SR), dtype=np.float32)
    for k, t in enumerate(np.arange(0.25, dur, 60.0 / bpm)):
        i = int(t * SR)
        x[i:i + 200] += (0.8 if k % 4 == 0 else 0.2) * np.hanning(200)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), SR, x)


def test_beat_strengths_are_relative_to_the_tracks_strong_beats():
    assert MA.beat_strengths([1.0, 2.0, 4.0, 4.0, 100.0], 50) == [0.25, 0.5, 1.0, 1.0, 1.0]
    assert MA.beat_strengths([0.0, 0.0], 95) == [0.0, 0.0] and MA.beat_strengths([], 95) == []


def test_measured_strengths_mark_the_loud_downbeats(tmp_path):
    p = tmp_path / "bars.wav"
    _bars(p)
    m = MA.measure(p)
    assert MA.CODE_VERSION == "music_analysis_code@1.5" and len(m.beat_strength) == len(m.beats)
    strong = [b for b, s in zip(m.beats, m.beat_strength, strict=True) if s >= 0.8]
    assert strong and all(any(abs(b - d) < 0.03 for d in m.downbeats) for b in strong)
    weak = [s for b, s in zip(m.beats, m.beat_strength, strict=True) if all(abs(b - d) > 0.03 for d in m.downbeats)]
    assert weak and max(weak) < 0.8


def test_edit_grid_maps_strengths_and_accents_onto_the_timeline():
    cfg = load_settings("audio").get("beat_accents")
    assert cfg == {"min_strength": 0.8, "downbeats_only": True, "section_starts": True, "peak": True}
    beats = [0.5 * k for k in range(40)]                      # 120 BPM, 20 s
    strength = [1.0 if k % 4 == 0 else 0.3 for k in range(40)]
    strength[8] = 0.5                                          # a weak downbeat is not an accent
    an = {"code_version": MA.CODE_VERSION,
          "measurements": {"tempo": 120.0, "beats": beats, "downbeats": beats[::4], "beat_strength": strength,
                           "sections": [{"start": 0.0}, {"start": 8.0}, {"start": 16.0}], "duration": 20.0}}
    ed = MusicEdit(10.0, 2.0, [Segment(2.0, 12.0, 0.0)], 0.4, 1.0, 0.0, 7.0, 7.5)
    g = svc.edit_grid(ed, an)
    assert g["beats"][:3] == [0.0, 0.5, 1.0] and g["strengths"][:3] == [1.0, 0.3, 0.3]
    assert g["downbeats"] == [0.0, 2.0, 4.0, 6.0, 8.0]  # the segment end (track 12.0) is not inside it
    acc = [(x["t"], x["kind"]) for x in g["accents"]]
    # track 4.0 (beat 8, weak) -> 2.0 is no accent; the section at track 8.0 -> 6.0; the peak lands at 7.5
    assert acc == [(0.0, "downbeat"), (4.0, "downbeat"), (6.0, "downbeat"), (6.0, "section"), (7.5, "peak"),
                   (8.0, "downbeat")]
    assert g["bpm"] == 120.0 and g["beats_per_bar"] == 4 and g["code_version"] == MA.CODE_VERSION


def test_an_older_sidecar_is_refreshed_with_strengths(tmp_path):
    rel = "audio_library/test_strength_refresh.wav"
    _bars(storage.abspath(rel))
    side = MA.analysis_path(rel)
    side.write_text(json.dumps({"code_version": "music_analysis_code@1.4", "observation": {"keep": 1},
                                "measurements": {"tempo": 120.0, "beats": [0.25], "downbeats": [0.25],
                                                 "duration": 16.0}}), encoding="utf-8")
    doc = MA.load_analysis(rel)
    m = doc["measurements"]
    assert doc["code_version"] == MA.CODE_VERSION and doc["observation"] == {"keep": 1}
    assert len(m["beat_strength"]) == len(m["beats"]) > 20


def test_track_beats_of_a_file_without_a_sidecar(tmp_path):
    p = tmp_path / "user.wav"
    _bars(p)
    beats, downs, strength = MA.track_beats(p)
    assert beats[-1] > 15.0 and len(strength) == len(beats) and downs
    assert svc._beat_times(p) == beats
    assert np.median(np.diff(beats)) == pytest.approx(0.5, abs=0.01)


def test_grid_bpm_is_the_tempo_heard_in_the_video():
    """A bed stretched onto the plan's grid (tempo_ratio) plays at the grid's tempo,
    so the reported bpm is the track's tempo times the ratio; the beat times were already mapped."""
    an = {"measurements": {"tempo": 100.0, "beats": [0.6 * k for k in range(30)], "downbeats": [], "duration": 18.0}}
    ed = MusicEdit(10.0, 0.0, [Segment(0.0, 10.0, 0.0)], 0.1, 0.5, 0.0, None, None)
    ed.tempo_ratio = 1.2
    g = svc.edit_grid(ed, an)
    assert g["bpm"] == 120.0 and g["beats"][:3] == [0.0, 0.5, 1.0]
    ed.tempo_ratio = 1.0
    assert svc.edit_grid(ed, an)["bpm"] == 100.0
    assert svc.edit_grid(ed, {"measurements": {**an["measurements"], "tempo": None}})["bpm"] is None
