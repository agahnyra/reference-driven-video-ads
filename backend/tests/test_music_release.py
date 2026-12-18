"""A generated 23 s track once went silent at about 18.5 s, so the last 2.1 s of the
20 s video had no music under the CTA. The track's release (last audible moment) is measured, and whole bars
before its outro play twice so its natural ending lands at the video end; the peak stays on the climax."""
import numpy as np
import pytest

from app.core.rules import load_settings
from app.p4_planning.audio import music_analysis as MA
from app.p4_planning.audio.music_edit import plan_edit


def test_release_is_the_last_frame_near_the_loudest():
    rms = [0.0, 0.5, 1.0, 0.8, 0.5, 0.05, 0.01, 0.001, 0.0]   # -26 dB at 0.05, -40 dB at 0.01
    assert MA.trailing_silence(rms, 0.5, -30.0) == 3.0          # frames 0..5: ends at 6 × 0.5 s
    assert MA.trailing_silence(rms, 0.5, -20.0) == 2.5
    assert MA.trailing_silence([], 0.5, -30.0) is None and MA.trailing_silence([0, 0], 0.5, -30.0) is None
    assert load_settings("audio").get("music_analysis")["release_rel_db"] == -30.0


def _edit(release, peak=11.1, climax=10.999, total=20.0):
    cfg = load_settings("audio").get("music_edit")
    bar = 2.2
    downs = [round(0.2 + k * bar, 3) for k in range(11)]                 # 0.2, 2.4, ... 22.2
    beats = [round(0.2 + k * bar / 4, 3) for k in range(42)]
    return plan_edit(23.066, downs, total, peak, climax, False, cfg, 1.0, 0.0, beats, release), downs


def test_bars_before_the_outro_play_twice_so_the_ending_lands_at_the_video_end():
    ed, downs = _edit(release=18.3)
    a, b = ed.segments
    assert a.dst_start == 0.0 and b.dst_start == pytest.approx(a.src_out - ed.crossfade - a.src_in, abs=1e-3)
    assert a.src_out - ed.crossfade in downs and b.src_in in downs                  # whole bars, on downbeats
    assert a.src_out - ed.crossfade - b.src_in == pytest.approx(2.2, abs=1e-3)      # one bar repeated
    assert b.src_out <= 18.3 + 1e-6 and 18.3 - b.src_out <= 1.1 + 1e-6               # ending within half a bar
    assert b.dst_start + (b.src_out - b.src_in) == pytest.approx(20.0, abs=1e-3)    # the video length is kept
    assert ed.peak_lands_at == pytest.approx(11.1 - ed.in_point, abs=1e-3)          # the peak still lands
    assert any("play twice" in n for n in ed.notes)


def test_a_track_that_lasts_or_a_small_gap_is_unchanged():
    ed, _ = _edit(release=23.0)
    assert len(ed.segments) == 1
    ed, _ = _edit(release=None)
    assert len(ed.segments) == 1
    gap = load_settings("audio").get("music_edit")["release_gap_sec"]
    ed0, _ = _edit(release=23.0)
    ed, _ = _edit(release=ed0.in_point + 20.0 - gap + 0.1)                           # within the end fade
    assert len(ed.segments) == 1


def test_no_bars_after_the_peak_to_repeat():
    ed, _ = _edit(release=12.5, peak=11.1)                                            # outro right after the peak
    assert len(ed.segments) == 1 and any("no whole bars" in n for n in ed.notes)


def test_release_measured_on_audio(tmp_path):
    from scipy.io import wavfile

    sr = 22050
    t = np.arange(int(10 * sr)) / sr
    x = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    x[int(6 * sr):] *= 0.0005                                                         # -60 dB after 6 s
    p = tmp_path / "t.wav"
    wavfile.write(str(p), sr, x)
    import librosa

    y, _ = librosa.load(str(p), sr=sr, mono=True)
    rel = MA.trailing_silence(librosa.feature.rms(y=y, hop_length=512)[0], 512 / sr, -30.0)
    assert rel == pytest.approx(6.0, abs=0.1)
