"""§3.3.1 candidate clip rules and the answer validation sent back to the model."""
import copy

from app.p3_analysis.clip_rules import Candidate, apply_clip_rules
from app.p3_analysis.schema import SegmentShot, validate_answer
from tests.test_scoring_golden import base_answers

SHOTS = {1: (0.0, 6.0), 2: (6.0, 16.0)}


def c(shot, s, e):
    return Candidate(shot, s, e, {})


def test_snap_to_cut_within_half_second():
    kept, _ = apply_clip_rules([c(1, 0.4, 5.6)], SHOTS)
    assert (kept[0].start, kept[0].end) == (0.0, 6.0)
    kept, _ = apply_clip_rules([c(1, 0.6, 5.0)], SHOTS)
    assert (kept[0].start, kept[0].end) == (0.6, 5.0)  # 0.6 s away: not snapped


def test_snap_never_makes_a_clip_longer_than_8s():
    kept, _ = apply_clip_rules([c(2, 6.4, 14.0)], SHOTS)  # snapping start would give 8.0 -> allowed
    assert kept[0].start == 6.0
    kept, _ = apply_clip_rules([c(2, 6.4, 14.3)], SHOTS)  # snapping would give 8.3 s -> keep 6.4
    assert kept[0].start == 6.4 and kept[0].duration <= 8.0


def test_clamped_to_shot():
    kept, _ = apply_clip_rules([c(2, 5.8, 9.0)], SHOTS)
    assert kept[0].start == 6.0 and kept[0].notes


def test_drop_shorter_than_1s_and_longer_than_8s():
    kept, dropped = apply_clip_rules([c(2, 7.0, 7.8), c(2, 6.0, 15.0)], SHOTS)
    assert not kept
    assert "shorter" in dropped[0][1] and "longer" in dropped[1][1]


def test_overlap_at_most_half_of_shorter_clip():
    kept, dropped = apply_clip_rules([c(2, 8.0, 12.0), c(2, 10.0, 14.0)], SHOTS)  # 2 s of 4 s = 50% -> ok
    assert len(kept) == 2 and not dropped
    kept, dropped = apply_clip_rules([c(2, 8.0, 12.0), c(2, 9.0, 13.0)], SHOTS)  # 75% -> later dropped
    assert [(k.start, k.end) for k in kept] == [(8.0, 12.0)]
    assert "overlaps" in dropped[0][1]


# ----------------------------------------------------------------- answer validation
def answer(**kw) -> dict:
    clip = {"shot": 1, "start_sec": 0.0, "end_sec": 3.0, "description": "A hand holds the phone.",
            "tags": {"scale": "close", "camera": "static", "direction": "none", "product_position": "center",
                     "product_part": "screen", "setting": "desk"},
            "indicators": base_answers(),
            "hook_types": {h: "no" for h in ["surprise", "face_or_reaction", "product_first", "sudden_motion",
                                             "curiosity_gap", "challenge", "near_miss", "humor"]},
            "rationales": {f: {"text": "Visible.", "at_sec": 1.0} for f in [
                "technical_quality", "aesthetics", "product_clarity", "brand_visibility", "attention", "emotion",
                "human_presence", "information_value"]}}
    clip.update(kw)
    return clip


SEG = [SegmentShot(1, 0.0, 6.0), SegmentShot(2, 6.0, 16.0)]


def test_valid_answer_passes():
    v = validate_answer({"clips": [answer(), answer(shot=2, start_sec=7.0, end_sec=12.0)]}, SEG)
    assert v.ok, v.errors


def test_schema_error_on_unknown_option():
    a = answer()
    a["indicators"] = {**a["indicators"], "blur": "very"}
    v = validate_answer({"clips": [a, answer(shot=2, start_sec=7, end_sec=9)]}, SEG)
    assert v.errors and v.errors[0].startswith("schema:")


def test_semantic_errors_are_reported_per_clip():
    bad_human = answer(shot=2, start_sec=7, end_sec=9)
    bad_human["indicators"] = {**bad_human["indicators"], "face_visible": "yes"}
    v = validate_answer({"clips": [answer(end_sec=9.0), answer(shot=3, start_sec=1, end_sec=2), bad_human]},
                        copy.deepcopy(SEG))
    text = " ".join(v.errors)
    assert "must lie inside shot 1" in text
    assert "shot 3 is not in this segment" in text
    assert "human_present" in text
    assert set(v.bad_clips) == {0, 1, 2}


def test_every_shot_needs_a_candidate():
    v = validate_answer({"clips": [answer()]}, SEG)
    assert any("shot 2" in e and "no candidate clip" in e for e in v.errors)


def test_clip_longer_than_8s_is_an_error():
    v = validate_answer({"clips": [answer(), answer(shot=2, start_sec=6.5, end_sec=15.5)]}, SEG)
    assert any("at most 8" in e for e in v.errors)
