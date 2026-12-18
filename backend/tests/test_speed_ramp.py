"""Speed ramps into climax cuts on the music's downbeats and accents."""
import shutil
import subprocess
from pathlib import Path

import pytest

from app.core.rules import load_settings
from app.p5_render.edit_apply import SlotOut, apply_ramp, ramp_targets
from app.p5_render.effects import ramp_pieces, video_pieces

RC = load_settings("edit_tools").get("speed_ramp")
ROLES = ["hook", "usage", "climax", "closing"]
LENS = [2.0, 2.5, 3.0, 2.5]  # the climax cut is at 4.5 s
STRONG = [(4.0, "downbeat"), (4.5, "peak")]


def test_ramp_pieces_keep_the_output_length_and_rise_into_the_cut():
    pieces, used = ramp_pieces(2.5, 0.5, [1.25, 1.6, 2.0])
    assert sum(p.out_len for p in pieces) == pytest.approx(2.5, abs=1e-3)
    assert [p.factor for p in pieces] == [1.0, 1.25, 1.6, 2.0]
    assert used == pytest.approx(2.0 + 0.5 / 3 * (1.25 + 1.6 + 2.0), abs=1e-3)
    assert max(p.factor for p in pieces) <= load_settings("edit_tools").get("tools")["speed"]["params"]["factor"][
        "max"]  # never faster than the speed tool allows


def test_target_is_the_slot_before_a_climax_cut_on_an_accent():
    t, trace = ramp_targets(ROLES, LENS, [False] * 4, [], STRONG, "punchy", 30, RC)
    assert list(t) == [1] and t[1]["accent"] == {"t": 4.5, "kind": "peak"} and trace[0]["ramp"]


@pytest.mark.parametrize("kw,why", [
    ({"strong": [(4.0, "downbeat")]}, "not on a downbeat"),
    ({"strong": []}, "no grid"),
    ({"speakers": [1]}, "speaker"),
    ({"statics": [False, True, False, False]}, "still"),
    ({"lens": [2.0, 1.0, 3.0, 2.5], "strong": [(3.0, "downbeat")]}, "<"),
    ({"profile": "calm"}, "does not ramp"),
])
def test_no_ramp_and_the_reason_is_recorded(kw, why):
    t, trace = ramp_targets(ROLES, kw.get("lens", LENS), kw.get("statics", [False] * 4), kw.get("speakers", []),
                            kw.get("strong", STRONG), kw.get("profile", "punchy"), 30, RC)
    assert t == {} and why in trace[0]["why"]


def test_apply_respects_other_retiming_and_the_clip_end():
    target = {"into": 2, "cut": 4.5, "accent": {"t": 4.5, "kind": "peak"}}
    o = SlotOut(consumed=2.5)
    row = apply_ramp(o, 2.5, 5.0, target, RC)
    assert not row.get("dropped") and o.core and o.consumed == pytest.approx(row["source_used_sec"], abs=1e-3)
    short = SlotOut(consumed=2.5)
    assert apply_ramp(short, 2.5, 2.6, target, RC)["dropped"] and not short.core  # rule 2
    busy = SlotOut(consumed=2.5)
    busy.core = ramp_pieces(2.5, 0.5, [1.5])[0]
    assert "already retimed" in apply_ramp(busy, 2.5, 5.0, target, RC)["notes"][0]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_ramped_graph_runs_and_keeps_the_frame_count(tmp_path: Path):
    pieces, used = ramp_pieces(1.0, 0.5, RC["steps"])
    g = ";".join(video_pieces("0:v", "out", pieces, 30, "r"))
    out = tmp_path / "r.mp4"
    src = f"testsrc=size=64x64:rate=30:duration={used + 0.2}"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", src, "-filter_complex", g, "-map", "[out]",
                    str(out)], check=True)
    n = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                        "stream=nb_read_frames", "-of", "csv=p=0", str(out)], capture_output=True, text=True).stdout
    assert abs(int(n.strip()) - 30) <= 1
