"""PQ-11 music structure: the bed resolves over the end card (full level for the end-card hit, then a
decaying fade to the video end, no abrupt stop), and a grid-stretched bed keeps its beats on the grid after FFmpeg."""
import numpy as np
import pytest
from scipy.io import wavfile

from app.core.rules import load_settings
from app.p4_planning.audio.music_edit import bed_filter, ending, plan_edit, prepare_bed

SR = 48000


def _track(path, bpm=118.0, dur=30.0):
    t = np.arange(int(dur * SR)) / SR
    pad = 0.2 * (np.sin(2 * np.pi * 220 * t) + np.sin(2 * np.pi * 277.2 * t) + np.sin(2 * np.pi * 329.6 * t))
    clicks = np.zeros_like(t)
    for k in range(int(dur * bpm / 60)):
        i = int(k * 60 / bpm * SR)
        n = min(len(t) - i, 2400)
        clicks[i:i + n] += 0.8 * np.exp(-np.arange(n) / 300) * np.sin(2 * np.pi * 1000 * np.arange(n) / SR)
    x = (pad + clicks) * 0.5
    wavfile.write(str(path), SR, np.stack([x, x], axis=1).astype(np.float32))
    return [round(k * 60 / bpm, 4) for k in range(int(dur * bpm / 60))]


def _rms_db(x, a, b):
    seg = x[int(a * SR):int(b * SR)]
    return 20 * np.log10(np.sqrt(np.mean(seg.astype(float) ** 2)) + 1e-9)


def test_ending_rule():
    cfg = load_settings("audio").get("music_ending")
    fade, curve, _ = ending(20.0, 18.0, 1.0, cfg)
    assert fade == pytest.approx(max(1.0, 2.0 - cfg["hold_sec"])) and curve == cfg["curve"]
    assert ending(20.0, 19.5, 1.0, cfg)[0] == 1.0  # never shorter than the standard fade
    assert ending(20.0, None, 1.0, cfg) == (1.0, "tri", "no end card: the standard fade-out")


def test_bed_resolves_over_the_end_card(tmp_path):
    src = tmp_path / "t.wav"
    beats = _track(src)
    cfg = load_settings("audio").get("music_edit")
    ecfg = load_settings("audio").get("music_ending")
    total, ecs = 16.0, 13.5
    ed = plan_edit(30.0, beats[::4], total, None, None, False, cfg, 1.0, 0.0, beats)
    ed.fade_out, ed.fade_curve, _ = ending(total, ecs, 1.0, ecfg)
    assert f"curve={ecfg['curve']}" in bed_filter(ed, SR)
    dst = tmp_path / "bed.wav"
    prepare_bed(src, ed, dst)
    sr, y = wavfile.read(str(dst))
    y = y.astype(float).mean(axis=1) if y.ndim > 1 else y.astype(float)
    full = _rms_db(y, ecs - 1.0, ecs)
    assert _rms_db(y, ecs, ecs + ecfg["hold_sec"]) > full - 1.5  # the end-card hit lands on full music
    assert _rms_db(y, total - 0.15, total - 0.01) < full - 25  # resolved: near silence at the very end
    # no abrupt stop: 50 ms windows never drop more than 9 dB at once during the fade
    w = [_rms_db(y, t, t + 0.05) for t in np.arange(ecs, total - 0.3, 0.05)]
    assert max(a - b for a, b in zip(w, w[1:], strict=False)) < 9.0


def test_stretched_bed_keeps_its_beats_on_the_grid(tmp_path):
    """118 BPM track stretched onto a 120 BPM grid with rubberband: the detected onsets of the rendered bed sit on
    the 0.5 s grid within one frame."""
    import librosa

    src = tmp_path / "t.wav"
    beats = _track(src, bpm=118.0)
    cfg = load_settings("audio").get("music_edit")
    r = 120.0 / 118.0
    ed = plan_edit(30.0 / r, [b / r for b in beats[::4]], 12.0, None, None, False, cfg, 1.0, 0.0,
                   [b / r for b in beats])
    ed.tempo_ratio = r
    dst = tmp_path / "bed.wav"
    prepare_bed(src, ed, dst)
    y, sr = librosa.load(str(dst), sr=22050, mono=True)
    on = librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=False)
    on = [t for t in on if 0.2 < t < 11.0]
    assert len(on) >= 15
    tol = 1 / load_settings("render").get("output")["fps"]
    err = [abs(t / 0.5 - round(t / 0.5)) * 0.5 for t in on]
    assert sorted(err)[int(0.9 * len(err))] <= tol  # 90 % of the beats within one frame
