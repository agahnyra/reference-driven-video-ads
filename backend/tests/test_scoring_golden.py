"""Golden and boundary tests for the scoring engine: every rule of Table 3.3 and Table 3.4 (report §3.3.2-3.3.3)."""
import pytest

from app.p3_analysis import scoring as S


def base_answers(**kw) -> dict:
    """A clip with no defects and nothing present; override indicators per test."""
    a = {
        "blur": "none", "shake": "none", "noise": "none", "flicker": "none", "exposure": "none",
        "composition": "no", "order": "no", "separation": "no", "lighting": "no", "color": "no",
        "product_visible": "no", "product_time_share": "under_40", "product_frame_share": "under_10",
        "product_recognizable": "no", "product_in_first_frame": "no", "product_in_focus": "no",
        "brand_present": "no", "brand_size": "under_3", "brand_time_share": "under_20",
        "brand_legibility": "not_legible",
        "movement": "no", "sudden_start": "no", "surprise": "no", "face_visible": "no", "clutter": "no",
        "valence": "neutral", "dominant_emotion": "neutral_or_negative", "fast_movement": "no",
        "high_saturation": "no", "clear_facial_expression": "no",
        "human_present": "no", "interacts_with_product": "no",
        "cue_performance": "no", "cue_components": "no", "cue_quality": "no", "cue_form_packaging": "no",
        "cue_safety": "no", "cue_new_idea": "no", "cue_taste_nutrition": "no", "function_understandable": "no",
    }
    a.update(kw)
    return a


def fs(**kw) -> dict[str, int]:
    return {f: r.score for f, r in S.feature_scores(base_answers(**kw)).items()}


# §3.3.3 worked example: technical 5, aesthetics 4, product clarity 4, no logo, attention 3, emotion 5
EXAMPLE = dict(
    composition="yes", order="yes", separation="yes", lighting="yes",
    product_visible="yes", product_time_share="80_plus", product_frame_share="30_plus",
    product_recognizable="fully",
    movement="yes", face_visible="yes", human_present="yes",
    valence="positive", dominant_emotion="excitement", fast_movement="yes", high_saturation="yes",
)


def test_golden_report_example_hook_score_50_over_12():
    s = fs(**EXAMPLE)
    assert (s["technical_quality"], s["aesthetics"], s["product_clarity"], s["brand_visibility"],
            s["attention"], s["emotion"]) == (5, 4, 4, 1, 3, 5)
    r = S.role_score("hook", s, scale="medium", goal="sharing")
    assert r.score == pytest.approx(50 / 12, abs=1e-4)  # report: 4.2 (= 4.17)
    assert sum(t["weight"] for t in r.terms) == 12
    brand = next(t for t in r.terms if t["feature"] == "brand_visibility")
    assert brand["value"] == 5 and brand["weight"] == 1  # 6 - brand score 1


# ---------------------------------------------------------------- technical quality (Wu et al., 2023)
def test_technical_sum_and_minimum():
    assert fs()["technical_quality"] == 5
    assert fs(noise="slight", flicker="slight")["technical_quality"] == 3
    assert fs(noise="clear", flicker="clear", exposure="small_area", blur="slight")["technical_quality"] == 1


@pytest.mark.parametrize("kw", [{"blur": "clear"}, {"shake": "clear"}, {"exposure": "main_subject"}])
def test_technical_cap_2_on_clear_blur_shake_or_main_subject_exposure(kw):
    assert fs(**kw)["technical_quality"] == 2  # 5 - 2 = 3, capped to 2


def test_quality_gate_excludes_at_or_below_2():
    ok, reason = S.quality_gate(fs(blur="clear"))
    assert not ok and "quality gate" in reason
    assert S.quality_gate(fs(noise="slight", flicker="slight"))[0] is True  # 3 -> included


# ---------------------------------------------------------------- aesthetics
def test_aesthetics_count_minimum_1():
    assert fs()["aesthetics"] == 1
    assert fs(composition="yes", color="yes")["aesthetics"] == 2
    assert fs(composition="yes", order="yes", separation="yes", lighting="yes", color="yes")["aesthetics"] == 5


# ---------------------------------------------------------------- product clarity
def test_product_not_visible_forces_all_values_zero():
    assert fs(product_visible="no", product_time_share="80_plus", product_frame_share="30_plus",
              product_recognizable="fully", product_in_first_frame="yes", product_in_focus="yes")[
        "product_clarity"] == 1


def test_product_clarity_floor_half_sum():
    full = dict(product_visible="yes", product_time_share="80_plus", product_frame_share="30_plus",
                product_recognizable="fully", product_in_first_frame="yes", product_in_focus="yes")
    assert fs(**full)["product_clarity"] == 5  # 1 + 8 // 2
    assert fs(**{**full, "product_in_focus": "no"})["product_clarity"] == 4  # 1 + 7 // 2
    assert fs(product_visible="yes", product_time_share="40_to_80")["product_clarity"] == 1  # 1 + 1 // 2


# ---------------------------------------------------------------- brand visibility
def test_brand_absent_is_1_and_present_formula():
    assert fs()["brand_visibility"] == 1
    assert fs(brand_present="yes", brand_size="10_plus", brand_time_share="60_plus",
              brand_legibility="clear")["brand_visibility"] == 5  # 2 + 6 // 2
    assert fs(brand_present="yes", brand_size="under_3", brand_time_share="under_20",
              brand_legibility="partial")["brand_visibility"] == 2  # 2 + 1 // 2


def test_brand_legibility_zero_caps_at_3():
    assert fs(brand_present="yes", brand_size="10_plus", brand_time_share="60_plus",
              brand_legibility="not_legible")["brand_visibility"] == 3  # 2 + 4 // 2 = 4 -> 3


# ---------------------------------------------------------------- attention
def test_attention_limits_and_clutter():
    assert fs(clutter="yes")["attention"] == 1  # 1 - 1 = 0 -> 1
    assert fs(movement="yes", sudden_start="yes", surprise="yes", face_visible="yes",
              human_present="yes")["attention"] == 5
    assert fs(movement="yes", sudden_start="yes", surprise="yes", face_visible="yes", clutter="yes",
              human_present="yes")["attention"] == 4


# ---------------------------------------------------------------- emotion
def test_emotion_negative_valence_at_most_2():
    s = fs(valence="negative", dominant_emotion="excitement", fast_movement="yes", high_saturation="yes")
    assert s["emotion"] == 2


def test_emotion_arousal_only_for_positive_valence_and_at_most_2():
    assert fs(valence="neutral", dominant_emotion="warmth", fast_movement="yes",
              high_saturation="yes")["emotion"] == 2  # 1 + 0 + 1 + 0
    assert fs(valence="positive", dominant_emotion="awe", fast_movement="yes", high_saturation="yes",
              clear_facial_expression="yes", human_present="yes", face_visible="yes")["emotion"] == 5
    assert fs(valence="positive", dominant_emotion="neutral_or_negative",
              fast_movement="yes")["emotion"] == 3  # 1 + 1 + 0 + 1


# ---------------------------------------------------------------- human presence
def test_human_presence():
    assert fs()["human_presence"] == 1
    assert fs(human_present="yes")["human_presence"] == 2
    assert fs(human_present="yes", face_visible="yes", interacts_with_product="yes",
              clear_facial_expression="yes")["human_presence"] == 5


# ---------------------------------------------------------------- information value
def test_information_value_cues_capped_at_3_plus_function():
    assert fs()["information_value"] == 1
    many = dict(cue_performance="yes", cue_components="yes", cue_quality="yes", cue_safety="yes",
                cue_new_idea="yes")
    assert fs(**many)["information_value"] == 4
    assert fs(**many, function_understandable="yes")["information_value"] == 5


def test_missing_or_invalid_answer_is_rejected():
    a = base_answers()
    del a["blur"]
    with pytest.raises(S.ScoringError, match="blur"):
        S.feature_scores(a)
    with pytest.raises(S.ScoringError, match="not in"):
        S.feature_scores(base_answers(blur="very"))


def test_every_feature_has_trace_and_source():
    for r in S.feature_scores(base_answers(**EXAMPLE)).values():
        assert r.steps and r.source and r.ref


# ---------------------------------------------------------------- role scores (T3.4)
def test_scale_fit_5_3_1():
    assert S.scale_fit("wide", "wide") == 5
    assert S.scale_fit("medium", "wide") == 3
    assert S.scale_fit("close", "wide") == 1
    assert S.scale_fit("detail", "close") == 3


def test_weights_match_table_3_4():
    from app.core.rules import load_settings
    w = load_settings("role_weights").get("weights")
    expected = {  # Table 3.4 columns, '-' omitted; brand handled by goal
        "hook": {"technical_quality": 2, "aesthetics": 1, "product_clarity": 3, "attention": 3, "emotion": 2},
        "establishing": {"technical_quality": 2, "aesthetics": 3, "human_presence": 1, "scale_fit": 3},
        "feature": {"technical_quality": 2, "aesthetics": 1, "product_clarity": 3, "information_value": 3,
                    "scale_fit": 2},
        "usage": {"technical_quality": 1, "aesthetics": 2, "product_clarity": 1, "emotion": 3,
                  "human_presence": 3, "information_value": 1},
        "climax": {"technical_quality": 2, "aesthetics": 3, "product_clarity": 2, "attention": 2, "emotion": 3,
                   "scale_fit": 2},
        "closing": {"technical_quality": 2, "aesthetics": 2, "product_clarity": 3, "scale_fit": 1},
    }
    assert w == expected


def _brand_term(role, goal, brand_score=4):
    s = fs(**EXAMPLE)
    s["brand_visibility"] = brand_score
    r = S.role_score(role, s, scale="close", goal=goal)
    return next((t for t in r.terms if t["feature"] == "brand_visibility"), None)


def test_brand_weight_by_goal():
    # sharing: hook 6 - brand (w1), closing 3, middle none (Tellis et al., 2019)
    assert _brand_term("hook", "sharing") == {"feature": "brand_visibility", "weight": 1, "value": 2,
                                              "note": "6 - brand 4 (sharing)"}
    assert _brand_term("feature", "sharing") is None
    assert _brand_term("closing", "sharing")["weight"] == 3
    # skippable: 1 in hook and middle roles, 3 in closing (Teixeira et al., 2010)
    for role in ("hook", "establishing", "feature", "usage", "climax"):
        t = _brand_term(role, "skippable")
        assert t["weight"] == 1 and t["value"] == 4
    assert _brand_term("closing", "skippable")["weight"] == 3
    # awareness: 2 in hook, 3 in closing (Elsen et al., 2016)
    assert _brand_term("hook", "awareness")["weight"] == 2
    assert _brand_term("usage", "awareness") is None
    assert _brand_term("closing", "awareness")["weight"] == 3


def test_establishing_role_with_scale_fit():
    s = fs(**EXAMPLE)
    r = S.role_score("establishing", s, scale="wide", goal="sharing")
    # (2*5 + 3*4 + 1*3 + 3*5) / 9
    assert r.score == pytest.approx((10 + 12 + 3 + 15) / 9, abs=1e-4)


def test_hook_profile_bonus_only_when_dominant_hook_matches():
    s = fs(**EXAMPLE)
    plain = S.role_score("hook", s, "medium", "sharing").score
    bonus = S.role_score("hook", s, "medium", "sharing", hook_types={"surprise": "yes"},
                         dominant_hook_type="surprise").score
    assert bonus == pytest.approx(plain + 0.5, abs=1e-4)
    assert S.role_score("hook", s, "medium", "sharing", hook_types={"surprise": "no"},
                        dominant_hook_type="surprise").score == plain
    top = {f: 5 for f in s}
    assert S.role_score("hook", top, "medium", "awareness", hook_types={"humor": "yes"},
                        dominant_hook_type="humor").score == 5  # max 5


def test_all_roles_scored_between_1_and_5():
    rs = S.all_role_scores(fs(**EXAMPLE), "close", "conversion")
    assert set(rs) == {"hook", "establishing", "feature", "usage", "climax", "closing"}
    assert all(1 <= r.score <= 5 for r in rs.values())
