"""Table 3.5: template, candidate filtering, editing rules 1–6 (positive and negative cases), plan checks,
on-screen text checks (R9)."""
import pytest

from app.p4_planning.rules import PlannedSlot, check_plan, errors, retry_issues
from app.p4_planning.selection import ClipInfo, candidates_for, selection_schema, validate_selection
from app.p4_planning.template import SlotSpec, from_channel, from_profile


# ----------------------------------------------------------------------------- template
def test_channel_template_fills_target_within_ranges():
    t = from_channel("instagram_reels", 20)
    assert t.roles == ["hook", "establishing", "feature", "usage", "climax", "closing"]
    assert t.total == pytest.approx(20, abs=0.02)
    for s in t.slots:
        assert s.min_sec - 1e-6 <= s.duration <= s.max_sec + 1e-6
    hook = t.slots[0]
    assert hook.role == "hook" and 1.0 <= hook.duration <= 3.0  # hook in the first 2–3 s (§3.2)


def test_channel_template_adds_slots_to_extendable_roles_for_long_targets():
    t = from_channel("instagram_reels", 40)
    roles = [s.role for s in t.slots]
    assert roles.count("feature") >= 2 and roles.count("usage") >= 2
    assert t.total == pytest.approx(40, abs=0.05)


def test_channel_template_drops_roles_for_very_short_targets():
    t = from_channel("instagram_reels", 6)
    assert "hook" in t.roles and "closing" in t.roles and len(t.roles) < 6
    assert t.notes and t.total == pytest.approx(6, abs=0.05)


def test_profile_template_scales_medians_and_splits_by_cut_frequency():
    t = from_profile(7, ["hook", "feature", "closing"], [3, 4, 3], 3.0, 20)
    assert t.source == "profile:7"
    assert t.total == pytest.approx(20, abs=0.05)
    per_role = {r: [s for s in t.slots if s.role == r] for r in t.roles}
    # feature section 8 s at 3 cuts / 10 s -> 2 slots of 4 s; hook 6 s -> 2 slots of 3 s
    assert [s.duration for s in per_role["feature"]] == [4.0, 4.0]
    assert len(per_role["hook"]) == 2
    assert all(1.0 <= s.min_sec <= s.duration <= s.max_sec <= 8.0 for s in t.slots)


# ----------------------------------------------------------------------------- candidates
def _ci(i, shot, rs, length=4.0, **tags):
    return ClipInfo(i, shot, 1, 0.0, length, f"clip {i}", tags, {"hook": rs}, {}, "positive", "excitement")


def test_candidates_need_role_score_3_and_length_top5_one_per_shot():
    spec = SlotSpec(0, "hook", 0, 3.0, 1.0, 3.0)
    clips = [_ci(1, 1, 4.5), _ci(2, 1, 4.4), _ci(3, 2, 2.9), _ci(4, 3, 3.0), _ci(5, 4, 4.0, length=2.0),
             _ci(6, 5, 3.5), _ci(7, 6, 3.6), _ci(8, 7, 3.7), _ci(9, 8, 3.8)]
    out = [c.clip_id for c in candidates_for(spec, clips)]
    assert out == [1, 9, 8, 7, 6]  # 2 same shot as 1, 3 below 3.0, 5 too short, top 5
    assert 4 not in out


# ----------------------------------------------------------------------------- rules
def S(i, seq=0, role="feature", clip=None, shot=None, length=2.5, rs=4.0, text=None, valence="positive",
      emotion="excitement", lo=1.0, hi=8.0, **tags):
    tags.setdefault("scale", "medium")
    tags.setdefault("camera", "static")
    tags.setdefault("direction", "none")
    tags.setdefault("product_part", f"part {i}")
    tags.setdefault("setting", f"place {i}")
    return PlannedSlot(index=i, sequence_index=seq, role=role, clip_id=clip or 100 + i, shot_id=shot or 200 + i,
                       clip_start=10.0, clip_end=10.0 + max(length, 1.0) + 1, in_point=10.0, out_point=10.0 + length,
                       min_sec=lo, max_sec=hi, role_score=rs, tags=tags, valence=valence, dominant_emotion=emotion,
                       on_screen_text=text)


def rules_of(issues, rule):
    return [i for i in issues if i.rule == rule]


def test_clean_plan_has_no_issues():
    plan = [S(0, 0, "hook", scale="wide"), S(1, 1, "feature", scale="medium"), S(2, 2, "closing", scale="close")]
    assert check_plan(plan, 7.5) == []


def test_rule_1_valence_conflict_inside_sequence_is_warning():
    plan = [S(0, valence="positive"), S(1, valence="negative", product_part="part 0")]
    iss = rules_of(check_plan(plan, 5.0), "rule_1")
    assert len(iss) == 1 and iss[0].level == "warning"
    # different sequences: no conflict
    assert not rules_of(check_plan([S(0, 0, valence="positive"), S(1, 1, valence="negative")], 5.0), "rule_1")


def test_rule_2_in_out_outside_clip_is_error():
    s = S(0)
    s.out_point = s.clip_end + 0.5
    iss = rules_of(check_plan([s], s.length), "rule_2")
    assert iss and iss[0].level == "error"


def test_rule_3_same_source_shot_error_and_same_scale_movement_part_warning():
    iss = check_plan([S(0, shot=9), S(1, shot=9)], 5.0)
    assert [i.level for i in rules_of(iss, "rule_3")] == ["advisory_retry"]
    iss = check_plan([S(0, product_part="tower building"), S(1, product_part="building tower")], 5.0)
    assert [i.level for i in rules_of(iss, "rule_3")] == ["warning"]
    iss = check_plan([S(0, product_part="tower building"), S(1, product_part="building tower", camera="pan")], 5.0)
    assert not rules_of(iss, "rule_3")


def test_rule_4_scale_steps_back_at_most_once_and_climax_close():
    seq = [S(0, scale="wide"), S(1, scale="close"), S(2, scale="medium"), S(3, scale="close"), S(4, scale="wide")]
    assert rules_of(check_plan(seq, 12.5), "rule_4")[0].level == "warning"
    ok = [S(0, scale="wide"), S(1, scale="close"), S(2, scale="medium")]
    assert not rules_of(check_plan(ok, 7.5), "rule_4")
    assert rules_of(check_plan([S(0, role="climax", scale="wide")], 2.5), "rule_4")
    assert not rules_of(check_plan([S(0, role="climax", scale="detail")], 2.5), "rule_4")


def test_rule_5_opposite_directions_warning():
    assert rules_of(check_plan([S(0, direction="left"), S(1, direction="right")], 5.0), "rule_5")
    assert not rules_of(check_plan([S(0, direction="left"), S(1, direction="up")], 5.0), "rule_5")


def test_rule_6_short_consecutive_slots_must_share_something():
    a, b = S(0, length=1.5, emotion="awe"), S(1, length=1.5, emotion="warmth")
    assert rules_of(check_plan([a, b], 3.0), "rule_6")
    b2 = S(1, length=1.5, emotion="warmth", setting="place 0")
    assert not rules_of(check_plan([a, b2], 3.0), "rule_6")
    b3 = S(1, length=1.5, emotion="awe")
    assert not rules_of(check_plan([a, b3], 3.0), "rule_6")


def test_plan_checks_are_errors():
    iss = check_plan([S(0, length=2.5, lo=3.0, hi=4.0)], 2.5)
    assert rules_of(iss, "check_slot_range")[0].level == "error"
    assert rules_of(check_plan([S(0, rs=2.9)], 2.5), "check_role_score")
    assert rules_of(check_plan([S(0), S(1)], 10.0), "check_total")
    assert not rules_of(check_plan([S(0), S(1)], 5.4), "check_total")  # within ±10%
    iss = check_plan([S(0, clip=5), S(1, clip=5)], 5.0)
    assert rules_of(iss, "check_clip_twice") and retry_issues(iss) and not errors(iss)  # v1.80: retried, never blocks


def test_story_coherence_warning_for_sequences_without_shared_part_or_setting():
    seq = [S(0), S(1), S(2)]
    assert rules_of(check_plan(seq, 7.5), "priority_story_coherence")
    seq = [S(0, product_part="wolf attack"), S(1, product_part="wolf attack at night", camera="pan"), S(2)]
    assert not rules_of(check_plan(seq, 7.5), "priority_story_coherence")


def test_category_terms_are_ignored_when_matching_tags():
    a = S(0, product_part="building gameplay")
    b = S(1, product_part="farming gameplay")
    assert rules_of(check_plan([a, b], 5.0), "rule_3") == []  # words other than the category term differ
    assert rules_of(check_plan([S(0, product_part="gameplay"), S(1, product_part="gameplay")], 5.0,
                               ["gameplay"]), "rule_3")  # identical text still matches


def test_claim_terms_and_long_text_warn():
    iss = check_plan([S(0, text="The #1 strategy game, guaranteed fun")], 2.5)
    assert rules_of(iss, "r9_claim")[0].level == "warning"
    assert rules_of(check_plan([S(0, text="x" * 80)], 2.5), "headline_length")  # G6: error
    # a second, text-less slot: one headline on the whole video breaks text_coverage (PQ-13)
    assert not check_plan([S(0, text="Build your village"), S(1, seq=1, scale="wide")], 5.0)


# ----------------------------------------------------------------------------- model answer validation
def test_selection_answer_validation():
    t = from_channel("instagram_reels", 20)
    cands = [[_ci(10 + i, i, 4.0)] for i in range(len(t.slots))]
    good = {"story": "s", "slots": [{"slot": i + 1, "clip_id": 10 + i, "rationale": "fits", "on_screen_text": ""}
                                    for i in range(len(t.slots))]}
    assert validate_selection(good, t, cands, selection_schema()) == []
    bad = {**good, "slots": good["slots"][:-1] + [{"slot": len(t.slots), "clip_id": 999, "rationale": "x",
                                                   "on_screen_text": ""}]}
    assert any("not one of its candidates" in e for e in validate_selection(bad, t, cands, selection_schema()))
    missing = {**good, "slots": good["slots"][:2]}
    assert any("missing slots" in e for e in validate_selection(missing, t, cands, selection_schema()))


def test_in_point_follows_observed_evidence_inside_clip_bounds():
    from app.p4_planning.selection import anchors_of, choose_in_point

    cfg = {"mode": "evidence", "lead_sec": 0.5,
           "evidence_features": {"feature": ["information_value", "product_clarity"]}}
    anchors = anchors_of({"information_value": {"text": "popup appears", "at_sec": 12.6},
                          "product_clarity": {"text": "x", "at_sec": 9.5}, "emotion": {"text": "no time"}})
    assert anchors == {"information_value": 12.6, "product_clarity": 9.5}
    assert choose_in_point(9.0, 14.4, 3.0, "feature", anchors, cfg) == (11.4, "information_value")  # clamped: 12.1
    assert choose_in_point(9.0, 20.0, 3.0, "feature", anchors, cfg) == (12.1, "information_value")
    assert choose_in_point(12.5, 14.0, 1.5, "feature", {"information_value": 12.6}, cfg)[0] == 12.5  # ≥ clip start
    assert choose_in_point(9.0, 14.4, 3.0, "hook", anchors, cfg) == (9.0, None)  # no listed feature -> clip start
    assert choose_in_point(9.0, 14.4, 3.0, "feature", anchors, {"mode": "clip_start"}) == (9.0, None)
