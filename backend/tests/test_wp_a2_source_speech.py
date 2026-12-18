"""WP-A2 A3 render side: the speaker's own sound on a source-audio slot is cleaned (audio.json
source_speech.filter), levelled to level_lufs by one measured static gain, kept out of the under-music drop and the
original-sound ducking, and its slot is never retimed."""
import shutil
import subprocess
from pathlib import Path

import pytest

from app.core.rules import load_settings
from app.p5_render.edit_apply import SlotIn, slot_plan
from app.p5_render.edit_tools import Treatment
from app.p5_render.ffmpeg import Segment, gain_outside, segment_audio, segment_lufs
from app.p5_render.service import speech_filter, speech_gain

CFG = {**load_settings("audio").get("source_speech"), **load_settings("render").get("source_speech_level")}
MOM = load_settings("edit_tools").get("moments")


def test_filter_comes_from_audio_settings_and_gain_is_bounded():
    f = CFG["filter"]
    assert speech_filter(CFG) == (f"highpass=f={f['highpass_hz']},lowpass=f={f['lowpass_hz']},"
                                  f"afftdn=nr={f['denoise_nr_db']}")
    assert speech_gain(-22.0, CFG) == CFG["level_lufs"] + 22.0
    assert speech_gain(-60.0, CFG) == CFG["max_gain_db"]  # a near-silent clip is not raised into noise
    assert speech_gain(10.0, CFG) == -CFG["max_cut_db"]
    assert speech_gain(None, CFG) == 0.0


def test_speaker_slot_is_never_retimed_but_keeps_its_zoom_tools():
    s = SlotIn(role="hook", length=3.0, out_start=0.0, in_point=0.0, room=10.0, anchors={}, evidence_features=[],
               focus=(0.5, 0.5), natural_speed=True)
    tr = [Treatment("speed", {"factor": 1.5}, "model"),
          Treatment("freeze", {"at": "middle", "sec": 0.4, "zoom": 0.0, "shape": "none", "label": ""}, "model"),
          Treatment("punch_in", {"at": "middle", "zoom": 0.1, "ramp_sec": 0.2}, "model")]
    o = slot_plan(tr, s, [], MOM)
    assert o.core == [] and o.consumed == 3.0 and len(o.punches) == 1
    assert [r.get("dropped") for r in o.applied] == [True, True, None]


def test_speaker_spans_are_exempt_from_the_music_drop_and_the_duck():
    assert gain_outside([], db=-12.0) == "volume=-12.0dB"
    v = gain_outside([(2.0, 5.5)], db=-12.0)
    assert "between(t,2.000,5.500)" in v and v.startswith("volume='if(") and "eval=frame" in v
    d = gain_outside([(2.0, 5.5), (9.0, 10.0)], expr="0.5+0.5*lt(t,3)")
    assert "between(t,9.000,10.000)" in d and "0.5+0.5*lt(t,3)" in d


def test_segment_sound_carries_the_cleanup_and_gain():
    s = Segment(src=Path("a.mp4"), v_in=0.0, v_len=1.0, a_in=0.0, a_len=1.0, length=1.0, has_audio=True,
                crop=(0, 0, 10, 10), speech={"filter": "highpass=f=80", "gain_db": 4.5})
    g = ";".join(segment_audio(0, s, 1, 48000))
    assert g.endswith("highpass=f=80,volume=4.5dB[a0]")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_segment_lufs_measures_sound_and_returns_none_for_silence(tmp_path: Path):
    tone, quiet = tmp_path / "tone.wav", tmp_path / "quiet.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=1000:duration=3",
                    "-af", "volume=-20dB", "-ac", "2", str(tone)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "3",
                    str(quiet)], check=True)
    v = segment_lufs(tone, 0.5, 2.0, speech_filter(CFG))
    assert v is not None and -46.0 < v < -36.0  # lavfi sine is 1/8 full scale (-18 dBFS peak), then -20 dB
    assert segment_lufs(quiet, 0.0, 2.0) is None
