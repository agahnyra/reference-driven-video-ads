"""The clip's own sound on tactile beats, applied per slot by the render (G10).

The decision comes from app.p4_planning.audio.tactile. A muted slot with a tactile cue, no speech in its window and a
clean transient plays its own sound at the target level (voiceover level + under_voice_db). The reason is reported
either way."""
from types import SimpleNamespace

from app.core.rules import load_settings
from app.p4_planning.audio import tactile as tac
from app.p5_render.service import slot_speech, tactile_gain, tactile_slots

ECFG = load_settings("edit_tools")
TL = ECFG.get("tactile_level")


def _clip(desc, speech=None, start=0.0):
    return SimpleNamespace(description=desc, start_time=start, analysis_meta={"speech": speech or {}})


def _slot(desc, speech=None, has_audio=True):
    return {"clip": _clip(desc, speech), "src": "/x.mp4", "has_audio": has_audio}


def _t(a, b):
    return SimpleNamespace(in_point=a, out_point=b, length=round(b - a, 3))


def test_gain_brings_the_slot_to_the_target_within_the_limit():
    assert tactile_gain(7.0, TL) == 7.0
    assert tactile_gain(-15.0, TL) == -15.0
    assert tactile_gain(35.0, TL) == 24.0  # never lifted past the limit
    assert tactile_gain(-30.0, TL) == -24.0


def test_speech_in_the_window():
    assert not slot_speech(_clip("x", {"has_speech": False}), 0, 2)
    talk = {"has_speech": True, "sentences": [{"start": 10.0, "end": 12.0}]}
    assert slot_speech(_clip("x", talk), 11.0, 13.0)
    assert not slot_speech(_clip("x", talk), 0.0, 3.0)
    assert slot_speech(_clip("x", {"has_speech": True, "sentences": [{"text": "?"}]}), 0, 1)  # untimed: the flag


def test_tactile_slot_plays_its_own_sound(monkeypatch):
    monkeypatch.setattr(tac, "sound_check", lambda *a, **k: {"level_dbfs": -40.0, "lf_share": 0.2,
                                                             "transient_db": 18.0})
    info = [_slot("A person peels off the white protective film from the adhesive pad."),
            _slot("The holder sits on the dashboard."),
            _slot("A hand presses the holder onto the dash.", {"has_speech": True, "sentences": []}),
            _slot("A person peels the film.")]
    muted = [True, True, True, False]
    out = tactile_slots(info, [_t(0, 1.1)] * 4, muted, TL)
    target = tac.target_lufs(tac.cfg_of())
    assert out[0]["keep"] and out[0]["cue"] == "peel" and out[0]["gain_db"] == round(target + 40.0, 1)
    assert muted == [False, True, True, False]  # only the kept slot is unmuted
    assert out[1]["keep"] is False and out[1]["reason"] == "no tactile cue"
    assert out[2]["keep"] is False and "speech" in out[2]["reason"]
    assert out[3] is None  # not muted: its sound plays as before


def test_wind_stays_muted_with_the_reason(monkeypatch):
    monkeypatch.setattr(tac, "sound_check", lambda *a, **k: {"level_dbfs": -30.0, "lf_share": 0.8,
                                                             "transient_db": 20.0})
    muted = [True]
    out = tactile_slots([_slot("A person peels off the film.")], [_t(0, 1.0)], muted, TL)
    assert not out[0]["keep"] and "wind" in out[0]["reason"] and muted == [True]


def test_off_without_the_setting():
    muted = [True]
    assert tactile_slots([_slot("peels")], [_t(0, 1)], muted, {"enabled": False}) == [None] and muted == [True]
    assert tactile_slots([_slot("peels")], [_t(0, 1)], muted, None) == [None]


def test_gain_reads_the_momentary_loudness(monkeypatch):
    """A 50 ms click reads about 10 dB low as slot RMS, so the gain uses its momentary loudness."""
    monkeypatch.setattr(tac, "sound_check", lambda *a, **k: {"level_dbfs": -40.0, "loudness_lufs": -30.0,
                                                             "lf_share": 0.2, "transient_db": 18.0})
    muted = [True]
    out = tactile_slots([_slot("A person peels off the film.")], [_t(0, 1.0)], muted, TL)
    target = tac.target_lufs(tac.cfg_of())
    assert out[0]["gain_db"] == round(target + 30.0, 1) and out[0]["measured_on"] == "loudness_lufs"
