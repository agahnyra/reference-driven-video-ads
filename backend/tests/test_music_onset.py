"""Music start: the bed is audible within
audio.json music_edit.max_onset_sec of t = 0. A track's leading silence (music_analysis onset_sec) moves the in-point
to the onset; the prepared bed is measured."""
import numpy as np
import pytest
import soundfile as sf

from app.core.rules import load_settings
from app.p4_planning.audio import music_analysis as ma
from app.p4_planning.audio import music_edit as me


def _cfg() -> dict:
    return load_settings("audio").get("music_edit")


def test_leading_silence_is_the_first_frame_near_the_loudest():
    rms = [0.0] * 30 + [0.05] * 10 + [1.0] * 60  # silence, a soft breath (−26 dB), then the music
    assert ma.leading_silence(rms, 0.05, -20.0) == pytest.approx(2.0)
    assert ma.leading_silence(rms, 0.05, -30.0) == pytest.approx(1.5)
    assert ma.leading_silence([], 0.05, -20.0) == 0.0 and ma.leading_silence([0.0, 0.0], 0.05, -20.0) == 0.0


def test_silent_lead_is_filled_and_the_peak_keeps_its_place():
    """A real track is audible from 1.65 s, its peak is aligned to the climax at 9.558 s.
    The lead is filled with the bars after the onset; output t maps to track t from the onset on."""
    cfg, xf = _cfg(), _cfg()["loop_crossfade_sec"]
    ed = me.plan_edit(18.0, [1.9, 3.8], 15.0, 9.334, 9.558, False, cfg, 1.0, onset=1.649)
    assert ed.in_point == 0.0 and ed.peak_lands_at == pytest.approx(9.334)  # unchanged by the fill
    assert any("leading silence filled" in n for n in ed.notes) and ed.fade_in == cfg["anti_click_sec"]
    fill, main = ed.segments
    assert fill.dst_start == 0.0 and fill.src_in == pytest.approx(1.649 - cfg["onset_pre_roll_sec"])
    assert main.src_in == pytest.approx(1.649) and main.dst_start == pytest.approx(1.649)
    assert ed.crossfade == xf
    out_len = fill.length + main.length - xf
    assert out_len == pytest.approx(15.0, abs=1e-3)
    assert fill.length - xf == pytest.approx(main.dst_start, abs=1e-3)  # the join lands at output t = onset


def test_looping_bed_trims_the_lead_instead():
    cfg = _cfg()
    ed = me.plan_edit(10.0, [2.0, 4.0, 6.0, 8.0], 15.0, None, None, False, cfg, 1.0, onset=1.8)
    assert ed.in_point == pytest.approx(1.8 - cfg["onset_pre_roll_sec"])
    assert ed.fade_in == cfg["anti_click_sec"] and any("leading silence trimmed" in n for n in ed.notes)
    # a short lead-in within the limit stays (the attack is part of the music)
    ed = me.plan_edit(30.0, [2.0, 4.0], 15.0, None, None, False, cfg, 1.0, onset=cfg["max_onset_sec"] - 0.1)
    assert ed.in_point == 0.0 and not any("trimmed" in n for n in ed.notes)
    # a peak-aligned in-point already past the onset is not touched
    ed = me.plan_edit(60.0, [i * 2.0 for i in range(30)], 15.0, 32.1, 9.915, False, cfg, 1.0, onset=1.8)
    assert ed.in_point == 22.0 and ed.fade_in == cfg["fade_in_sec"] and len(ed.segments) == 1


def _first_audible(path, rel_db: float) -> float:
    import librosa

    y, sr = librosa.load(str(path), sr=22050, mono=True)
    hop = 512
    return ma.leading_silence(librosa.feature.rms(y=y, hop_length=hop)[0], hop / sr, rel_db)


def test_prepared_bed_is_audible_within_the_limit(tmp_path):
    """Golden measurement: a track with 1.6 s of silence before the music → the bed starts sounding ≤ the limit."""
    sr = 44100
    t = np.arange(int(sr * 20.0)) / sr
    y = 0.5 * np.sin(2 * np.pi * 220 * t) * (t >= 1.6)
    src = tmp_path / "late.wav"
    sf.write(src, np.stack([y, y], axis=1), sr)
    rel = load_settings("audio").get("music_analysis")["onset_rel_db"]
    onset = _first_audible(src, rel)
    assert onset == pytest.approx(1.6, abs=0.05)
    cfg = _cfg()
    before = me.plan_edit(20.0, [2.0, 4.0, 6.0], 15.0, None, None, False, {**cfg, "max_onset_sec": 99}, 1.0,
                          onset=onset)
    after = me.plan_edit(20.0, [2.0, 4.0, 6.0], 15.0, None, None, False, cfg, 1.0, onset=onset)
    me.prepare_bed(src, before, tmp_path / "before.wav")
    me.prepare_bed(src, after, tmp_path / "after.wav")
    assert _first_audible(tmp_path / "before.wav", rel) > cfg["max_onset_sec"]
    assert _first_audible(tmp_path / "after.wav", rel) <= cfg["max_onset_sec"]
