"""Render rules: voiceover captions, the steady designed frame (PQ-9), close-ups measured on the shown window (PQ-12),
clean_box headline size, the filled CTA and the reward pop (PQ-10), and grading what each slot shows."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.core.rules import load_settings
from app.p4_planning.audio.subtitles import Word
from app.p5_render import qa
from app.p5_render.captions import _ts, ass_size, caption_ass, fit_em, phrases
from app.p5_render.endcard import button_sprite
from app.p5_render.ffmpeg import EndCard, Join, RenderJob, Segment, SeqLayer, build_command
from app.p5_render.grade import cap_saturation, shown_luma
from app.p5_render.layout import frame_overlay
from app.p5_render.pro_edit import motion_share
from app.p5_render.reframe import Window
from app.p5_render.style import resolve, text_style_spec
from app.p5_render.textstyle import layout_text

BRAND = {"primary_color": "#E8B33A", "secondary_color": "#15171C", "on_primary_color": "#1A1208"}
COLS = {"text": (255, 255, 255), "highlight": (232, 179, 58), "outline": (16, 16, 16), "shadow": (0, 0, 0)}


@pytest.fixture(scope="module")
def vcap():
    return load_settings("text_styles").get("voice_captions")


def _words(*spec: tuple[str, float, float]) -> list[Word]:
    return [Word(t, s, e) for t, s, e in spec]


# ------------------------------------------------------------------------------------------- captions
def test_caption_phrases_keep_word_timings_and_the_burn_rule(vcap):
    ws = _words(("Rewind", 2.70, 3.05), ("the", 3.11, 3.18), ("run.", 3.21, 3.52), ("Place", 4.0, 4.3),
                ("a", 4.35, 4.4), ("card.", 4.45, 4.9), ("Play", 13.0, 13.15), ("it", 13.18, 13.3))
    phs = phrases(ws, [(3.9, 5.0)], 13.197, vcap)  # a headline window and the end card
    assert [[w.text for w in p.words] for p in phs] == [["Rewind", "the", "run."], ["Play"]]
    assert phs[0].start == 2.70 and phs[0].words[1].start == 3.11  # every word keeps its own time
    assert phs[-1].end <= 13.197  # nothing reaches the end card


def test_caption_ass_lights_each_spoken_word_without_blank_frames(vcap):
    ws = _words(("Rewind", 2.70, 3.05), ("the", 3.105, 3.18), ("run.", 3.21, 3.52))
    script, rec = caption_ass(phrases(ws, [], None, vcap), (1080, 1920), (448, 1248), vcap, COLS, 86)
    ev = [ln for ln in script.splitlines() if ln.startswith("Dialogue:")]
    assert len(ev) == 3 and rec["events"] == 3 and rec["karaoke"]
    hi = "&H003AB3E8"  # brand gold as &HAABBGGRR
    assert f"{{\\c{hi}}}Rewind" in ev[0] and f"{{\\c{hi}}}the" in ev[1] and f"{{\\c{hi}}}run." in ev[2]
    times = [(ln.split(",")[1], ln.split(",")[2]) for ln in ev]
    assert times[0][1] == times[1][0] and times[1][1] == times[2][0]  # one boundary shared: no blank frame
    assert rec["font_px"] == int(vcap["font_size_share"] * 1080) and rec["font_px"] >= 80
    assert 448 < rec["center_px"][1] < 1248 and "\\an5\\pos(540," in ev[0]


def test_caption_times_round_inward_at_the_phrase_edges():
    assert _ts(13.197, False) == "0:00:13.19" and _ts(2.701, True) == "0:00:02.71" and _ts(3.105, None) in (
        "0:00:03.10", "0:00:03.11")


def test_caption_font_fits_and_converts_to_the_ass_size(vcap):
    assert ass_size(vcap["font"], 81) == round(81 * 1.219)  # Montserrat: ascender + descender = 1.219 em
    long = ["Antidisestablishmentarianism"]
    assert fit_em(long, vcap["font"], 81, 908, 71) == 71  # a line too wide shrinks, never below the floor
    assert fit_em(["Pick a card."], vcap["font"], 81, 908, 71) == 81


def _rep_with_captions(look: dict | None, burned: int = 3) -> dict:
    cap = {"burned": burned}
    if look is not None:
        cap["look"] = look
    return {"audio": {"mix": {"captions": cap}},
            "editing": {"frame_layout": {"text_safe_px": [412, 1248], "hud_px": [266, 374]}}}


def test_qa_caption_size_check():
    cfg = load_settings("qa").get("captions")
    good = {"font_px": 81, "ass_fontsize": 99, "center_px": [540, 980], "karaoke": True, "phrases": 4}
    assert qa.check_captions(_rep_with_captions(good), 1080, cfg)["pass"] is True
    small = {**good, "font_px": 44}
    assert qa.check_captions(_rep_with_captions(small), 1080, cfg)["parts"]["size"]["pass"] is False
    on_hud = {**good, "center_px": [540, 380]}
    r = qa.check_captions(_rep_with_captions(on_hud), 1080, cfg)
    assert r["pass"] is False and r["parts"]["hud_clear"]["pass"] is False
    assert qa.check_captions(_rep_with_captions(None), 1080, cfg)["pass"] is False  # no recorded look: fails
    assert qa.check_captions(_rep_with_captions(None, burned=0), 1080, cfg)["pass"] is None


# ------------------------------------------------------------------------------------------- PQ-9 steady frame
def test_frame_line_lies_in_the_band_and_shows_on_a_dark_picture():
    tools = load_settings("edit_tools")
    design = tools.get("layout")["designs"]["brand_card"]
    ov = frame_overlay((1080, 1920), (240, 1440), design, BRAND)
    a = np.asarray(ov)
    assert a[960, 540, 3] == 0 and a[241, 540, 3] == 0 and a[1679, 540, 3] == 0  # the picture rows untouched
    assert a[238, 540, 3] > 200 and a[1681, 540, 3] > 200  # the line just outside both edges
    base = Image.new("RGBA", (1080, 1920), (24, 24, 26, 255))  # a picture as dark as the band tone
    base.alpha_composite(ov)
    steps = qa.band_edge_steps(np.asarray(base.convert("RGB")), 240, 1440,
                               load_settings("qa").get("pq9_layout")["band_strip_rows"])
    assert min(steps.values()) >= load_settings("qa").get("pq9_layout")["min_band_step"]


def _job(tmp_path: Path) -> RenderJob:
    cfg = {k: v["value"] for k, v in load_settings("render").items.items()}
    segs = [Segment(src=Path(f"{n}.mp4"), v_in=0.0, v_len=2.0, a_in=0.0, a_len=2.0, length=2.0, has_audio=True,
                    crop=(0, 0, 2700, 2160)) for n in "ab"]
    job = RenderJob(segments=segs, out=tmp_path / "o.mp4", workdir=tmp_path, cfg=cfg, joins=[Join("cut", 0.0, 0.0)],
                    layout="full_bleed",
                    end_card=EndCard(3.2, 0.8, SeqLayer(tmp_path / "e.ffconcat", 0, 0, 1080, 1920, 3.2, 4.0, 2, 24),
                                     mode="reward", darken=0.55, reward={"flash_sec": 0.15, "flash_peak": 0.6},
                                     reward_zoom=1.3, reward_center=(0.5, 0.5)))
    job.post_filters = ["scale=w='1080*(1+0.0160)':h=-2:eval=frame,crop=1080:1920"]
    job.frame_png, job.frame_until = tmp_path / "frame.png", 3.2
    return job


def test_frame_is_overlaid_after_the_shake_and_switched_off_at_the_end_card(tmp_path):
    cmd = build_command(_job(tmp_path))
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert fc.index("[pf]") < fc.index("[frm]overlay")  # look, shake, flashes first; the frame stays steady
    assert "enable='lt(t,3.2000)'" in fc  # off by time at the end-card start
    assert fc.index("[fr]split=2[em][ee]") > 0  # the reward freeze reads the framed picture after the switch-off
    k = cmd.index(str(tmp_path / "frame.png"))
    assert float(cmd[k - 2]) > 3.2  # the still runs past the end-card start (no early last frame)


# ------------------------------------------------------------------------------------------- PQ-12 close-ups
def test_motion_share_is_measured_on_the_slot_window():
    g = np.zeros((10, 16))
    g[:, 6:10] = 1.0  # movement only in the middle quarter, which the 3:4 slot window shows
    g[:, 0:3] = 1.0  # and in the left edge the slot never shows
    slot = Window(0.3, 0.0, 0.42, 1.0, 1.0)
    cu = Window(0.36, 0.0, 0.26, 1.0, 1.0)
    assert motion_share(g.tolist(), cu) < 0.6  # against the whole source: the edge dilutes it
    assert motion_share(g.tolist(), cu, slot) == 1.0  # against what the viewer saw: all of it


def test_closeup_roles_include_climax():
    assert "climax" in load_settings("edit_tools").get("closeup")["roles"]


# ------------------------------------------------------------------------------------------- headline size
def test_clean_box_headlines_meet_the_90px_minimum_on_two_lines():
    tcfg = load_settings("text_styles")
    spec = text_style_spec("clean_box", tcfg)
    floor = load_settings("qa").get("headline")["min_font_share"] * 1080
    for txt in ("Three things you do in Hexlon", "Second, reshape the map", "Third, build your road out"):
        lay = layout_text(txt, spec, 1080, 1080 - 2 * int(0.06 * 1080), True, "Hexlon", tcfg, 0.058)
        assert lay.size >= floor - 0.5 and lay.n_lines == 2


# ------------------------------------------------------------------------------------------- PQ-10 CTA
@pytest.mark.parametrize("goal", ["conversion", "sharing", "awareness", "skippable"])
def test_every_goal_ends_on_the_filled_button(goal):
    assert resolve(goal, "instagram_reels", None, "9:16").end["cta_style"] == "button"


def test_long_cta_gives_up_padding_before_size():
    ec = load_settings("end_cards")
    c, st = ec.get("components")["cta"], ec.get("cta_styles")["button"]
    size = int(c["size_share"] * 1080 * 1.22 * 1.2)
    old = {k: v for k, v in c.items() if k != "min_pad_x_share"}
    a = button_sprite("Try the demo on Steam", old, st, (232, 179, 58, 255), (20, 20, 20, 255), size, 946)
    b = button_sprite("Try the demo on Steam", c, st, (232, 179, 58, 255), (20, 20, 20, 255), size, 946)
    assert b.height > a.height and b.width - 946 < a.width - 937 + 60  # a bigger button within the region


# ------------------------------------------------------------------------------------------- grade
def test_shown_luma_follows_the_window():
    lm = np.full((9, 16), 0.1)
    lm[:, 5:11] = 0.4  # lit middle, dark edges
    m = shown_luma(0.22, lm.tolist(), (0.3125, 0.0, 0.375, 1.0))
    assert m > 0.22 * 1.4  # the window is brighter than the frame median
    assert shown_luma(0.22, None, (0.3, 0, 0.4, 1)) == 0.22
    assert shown_luma(0.22, lm.tolist(), (0.0, 0.0, 0.1, 1.0), (0.5, 2.0)) == 0.11  # bounded at ×0.5


def test_matching_saturation_never_stacks_into_a_cast():
    tools = load_settings("edit_tools")
    pop = tools.get("looks")["vibrant_pop"]
    cap = tools.get("grade_shown")["saturation_total_max"]
    sat, rec = cap_saturation(1.2, pop, 0.45, cap)
    assert sat < 1.2 and sat * rec["look_saturation"] <= cap + 1e-3
    assert cap_saturation(0.9, pop, 0.45, cap) == (0.9, None)  # a reduction is never touched
    assert cap_saturation(1.2, None, 1.0, cap) == (1.2, None)


# ------------------------------------------------------------------------------------------- R8 in-point basis
def test_in_point_basis_tells_a_code_move_from_a_user_trim():
    from app.p5_render.service import in_point_basis

    anchors = {"emotion": 5.0}
    log = [{"action": "trim", "slot_id": 7, "after": [2.0, 3.5], "at": "t"}, {"action": "trim", "slot_id": 8,
                                                                            "after": [1.0, 2.0]}]
    assert in_point_basis(7, 2.0, 4.5, "emotion", anchors, log, None, None)["basis"].startswith("trimmed by the user")
    assert in_point_basis(9, 4.5, 4.5, "emotion", anchors, log, None, None) == {
        "basis": "evidence", "feature": "emotion", "at_sec": 5.0}
    assert in_point_basis(9, 0.0, 0.0, None, {}, log, None, None) == {"basis": "clip_start"}
    fit = {"peak_before_end_sec": 0.4, "still_tail_sec": 0.0}
    b = in_point_basis(9, 3.1, 4.5, "emotion", anchors, log, fit, None)
    assert b["basis"] == "closing_action" and b["fit"] == fit and b["evidence_in"] == 4.5
    st = {"still_sec_at_evidence_in": 1.0, "still_sec": 0.3}
    b = in_point_basis(9, 1.2, 0.0, None, {}, log, None, st)
    assert b["basis"] == "still_window" and b["still_sec"] == 0.3
    assert in_point_basis(8, 1.5, 0.0, None, {}, log, None, None)["basis"] == "moved by planning code"
