"""WP-A2 render side: the clips' own sound is muted in AI-audio mixes of purchase/visit projects,
except on the concept's source-audio roles; a muted segment plays silence, not the clip."""
from pathlib import Path

from app.core.rules import load_settings
from app.p5_render.ffmpeg import Join, RenderJob, Segment, build_command
from app.p5_render.service import muted_slots

ROLES = ["hook", "context", "usage", "climax", "closing"]


def test_keep_mode_and_no_rule_mute_nothing():
    assert muted_slots(ROLES, None) == [False] * 5
    assert muted_slots(ROLES, {"mode": "keep", "keep_roles": []}) == [False] * 5


def test_mute_mode_mutes_every_slot_but_the_keep_roles():
    assert muted_slots(ROLES, {"mode": "mute", "keep_roles": []}) == [True] * 5  # a single-product project
    assert muted_slots(ROLES, {"mode": "mute", "keep_roles": ["hook", "usage"]}) == [False, True, False, True, True]


def test_a_muted_segment_reads_no_clip_sound_and_plays_silence(tmp_path: Path):
    cfg = {k: v["value"] for k, v in load_settings("render").items.items()}
    seg = dict(v_in=0.0, v_len=1.0, a_in=0.0, a_len=1.0, length=1.0, crop=(0, 0, 320, 240))
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    job = RenderJob(segments=[Segment(src=a, has_audio=True, **seg), Segment(src=b, has_audio=False, **seg)],
                    out=tmp_path / "o.mp4", workdir=tmp_path, cfg=cfg, joins=[Join("cut", 0.0, 0.0)],
                    layout="full_bleed")
    cmd = build_command(job)
    assert cmd.count(str(b)) == 1 and cmd.count(str(a)) == 2  # b: picture only; a: picture and sound
    assert "anullsrc" in cmd[cmd.index("-filter_complex") + 1]
