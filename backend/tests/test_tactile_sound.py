"""G10: the clip's own sound on tactile beats, under the voice."""

import subprocess

from app.p4_planning.audio import tactile as T


def _cfg():
    return T.cfg_of()


def test_cue_from_events_then_description():
    cfg = _cfg()
    assert T.cue_of("A hand holds the mount.", ["text_pop", "peel"], cfg) == ("peel", "render event peel")
    assert T.cue_of("The film is peeled off the pad.", [], cfg)[0] == "peel"
    assert T.cue_of("The phone clicks into the holder; it snaps shut.", [], cfg)[0] == "click"
    assert T.cue_of("A car drives along a road.", ["whip"], cfg) == (None, "")


def test_decide_keeps_only_a_clean_tactile_sound():
    cfg = _cfg()
    clean = {"level_dbfs": -30.0, "lf_share": 0.2, "transient_db": 18.0}
    assert T.decide("peel", "ev", False, clean, cfg)["keep"]
    assert not T.decide(None, "", False, clean, cfg)["keep"]
    assert "speech" in T.decide("peel", "ev", True, clean, cfg)["reason"]
    assert "wind" in T.decide("peel", "ev", False, {**clean, "lf_share": 0.8}, cfg)["reason"]
    assert "transient" in T.decide("peel", "ev", False, {**clean, "transient_db": 4.0}, cfg)["reason"]
    assert "no usable" in T.decide("peel", "ev", False, {"level_dbfs": None}, cfg)["reason"]
    assert T.target_lufs(cfg) == -35.0  # voiceover -16 LUFS, 19 dB under


def test_sound_check_tells_a_click_from_wind(tmp_path):
    cfg = _cfg()
    click = tmp_path / "click.wav"   # quiet hiss with one sharp tick at 0.5 s
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "aevalsrc=0.003*random(0)+if(between(t\,0.5\,0.505)\,0.8*sin(2*PI*3000*t)\,0):s=16000:d=1",
                    str(click)], check=True)
    wind = tmp_path / "wind.wav"     # loud low rumble
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "aevalsrc=0.3*sin(2*PI*40*t)+0.2*sin(2*PI*70*t):s=16000:d=1", str(wind)], check=True)
    c, w = T.sound_check(str(click), 0, 1, cfg), T.sound_check(str(wind), 0, 1, cfg)
    assert c["transient_db"] > 12 and c["lf_share"] < 0.5
    assert w["lf_share"] > 0.9 and w["transient_db"] < 12
    assert T.decide("click", "ev", False, c, cfg)["keep"] and not T.decide("click", "ev", False, w, cfg)["keep"]


def test_gain_follows_the_action_loudness_not_the_slot_average(tmp_path):
    cfg = _cfg()
    f = tmp_path / "tick.wav"   # a 50 ms burst in 2 s of near silence
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "aevalsrc=0.002*random(0)+if(between(t\\,0.8\\,0.85)\\,0.5*sin(2*PI*3000*t)\\,0):s=48000:d=2",
                    str(f)], check=True)
    c = T.sound_check(str(f), 0, 2, cfg)
    assert c["loudness_lufs"] is not None and c["loudness_lufs"] > c["level_dbfs"] + 6   # RMS dilutes the burst
    assert T.gain_db(c, cfg) == round(T.target_lufs(cfg) - c["loudness_lufs"], 1)
    assert T.gain_db({"level_dbfs": -40.0, "loudness_lufs": None}, cfg) == round(T.target_lufs(cfg) + 40.0, 1)
    assert T.gain_db(None, cfg) is None
