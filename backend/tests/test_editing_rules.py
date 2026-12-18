"""Editor rules in planning (H1 hook motion, P1 static shots, P2 repetition), measured labels and brand-kit
intro/outro pins (Ç-21, Ç-22)."""
import pytest

from app.core.rules import load_settings
from app.p4_planning.editing import label_text, labels, pin_slots
from app.p4_planning.rules import PlannedSlot, check_plan, errors
from app.p4_planning.selection import ClipInfo, build_prompt, candidate_lists
from app.p4_planning.template import from_channel, with_fixed

MOVING = {"motion": 1.5, "motion_head": 1.4, "luma_med": 0.3, "sat_med": 0.4, "dark_lead_sec": 0.0, "fit_9x16": 0.8}
STATIC = {**MOVING, "motion": 0.1, "motion_head": 0.1}


def S(i, role="feature", length=2.0, measure=None, part=None, rs=4.0, pinned=None):
    return PlannedSlot(index=i, sequence_index=i, role=role, clip_id=100 + i, shot_id=200 + i, clip_start=0.0,
                       clip_end=10.0, in_point=0.0, out_point=length, min_sec=1.0, max_sec=8.0, role_score=rs,
                       tags={"product_part": part or f"part {i}", "setting": f"place {i}", "scale": "medium"},
                       measure=measure, pinned=pinned)


def rules(issues, name):
    return [i for i in issues if i.rule == name]


def test_hook_without_motion_or_with_dark_lead_warns():
    iss = check_plan([S(0, "hook", measure=STATIC), S(1, measure=MOVING)], 4.0)
    assert rules(iss, "editor_hook_motion") and not errors(iss)
    iss = check_plan([S(0, "hook", measure={**MOVING, "dark_lead_sec": 0.3}), S(1, measure=MOVING)], 4.0)
    assert rules(iss, "editor_hook_dark")
    assert not rules(check_plan([S(0, "hook", measure=MOVING), S(1, measure=MOVING)], 4.0), "editor_hook_motion")


def test_static_shots_short_and_not_back_to_back():
    iss = check_plan([S(0, measure=STATIC, length=3.0), S(1, measure=MOVING)], 5.0)
    assert rules(iss, "editor_static_length")
    iss = check_plan([S(0, measure=STATIC), S(1, measure=STATIC), S(2, measure=MOVING)], 6.0)
    pair = rules(iss, "editor_static_pair")
    assert len(pair) == 1 and pair[0].slots == [0, 1]
    assert not rules(check_plan([S(0, measure=STATIC), S(1, measure=MOVING), S(2, measure=STATIC)], 6.0),
                     "editor_static_pair")


def test_same_product_part_twice_warns_only_when_not_adjacent():
    iss = check_plan([S(0, part="archetype menu"), S(1), S(2, part="archetype menu")], 6.0)
    assert rules(iss, "editor_repetition")[0].slots == [0, 2]


def test_no_measure_no_editor_rules():
    iss = check_plan([S(0, "hook"), S(1)], 4.0)
    assert not [i for i in iss if i.rule.startswith("editor_")]


def test_pinned_slot_is_exempt_from_role_score_only():
    iss = check_plan([S(0, "hook", rs=1.0, pinned="intro"), S(1)], 4.0)
    assert not rules(iss, "check_role_score")
    assert rules(check_plan([S(0, "hook", rs=1.0), S(1)], 4.0), "check_role_score")


def test_labels():
    cfg = load_settings("selection").get("measure_labels")
    assert labels(STATIC, cfg)["motion"] == "static"
    assert labels({**MOVING, "motion": 3.0, "luma_med": 0.1, "fit_9x16": 0.5}, cfg) == {
        "motion": "fast", "brightness": "dark", "vertical_fit": "wide (needs the stacked layout)"}
    assert "fades in from dark" in label_text({**MOVING, "dark_lead_sec": 0.25}, cfg)
    assert label_text(None, cfg) == "measured: n/a"


def test_pin_slots_and_fixed_template():
    roles = ["hook", "feature", "usage", "closing"]
    assert pin_slots(roles, {"intro_clip_id": 5, "outro_clip_id": 9}) == {0: ("intro", 5), 3: ("outro", 9)}
    assert pin_slots(roles, {}) == {}
    t = from_channel("instagram_reels", 15)
    last = len(t.slots) - 1
    f = with_fixed(t, {last: 1.2})
    assert f.slots[last].duration == 1.2 and f.slots[last].min_sec <= 1.2
    assert f.total == pytest.approx(t.total, abs=0.02)
    assert all(s.duration <= s.max_sec + 1e-6 for s in f.slots)


def _clip(i, role_score=4.0, length=6.0):
    return ClipInfo(clip_id=i, shot_id=i, media_id=1, start=0.0, end=length, description=f"clip {i}", tags={},
                    role_scores={r: role_score for r in ("hook", "establishing", "feature", "usage", "climax",
                                                          "closing")},
                    feature_scores={}, valence=None, dominant_emotion=None)


def test_pinned_clip_is_the_only_candidate_and_not_offered_elsewhere():
    t = from_channel("instagram_reels", 15)
    clips = [_clip(i) for i in range(1, 12)]
    outro = _clip(50, role_score=1.0, length=2.0)  # below the role-score threshold: still the user's choice
    last = len(t.slots) - 1
    cands, _ = candidate_lists(t, clips, fixed={last: outro})
    assert [c.clip_id for c in cands[last]] == [50]
    assert all(50 not in [c.clip_id for c in cs] for cs in cands[:last])
    p = build_prompt(t, cands, {"product_name": "P", "brand_name": "B", "category": "game", "goal": "conversion",
                                "channel": "instagram_reels"}, {}, lambda *_: MOVING, {last: ("outro", 50)})
    assert "FIXED by the user (brand-kit outro): keep clip 50" in p and "motion moving" in p
