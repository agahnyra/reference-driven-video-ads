"""Table 3.5: reference success score, own winners, reference profile; reference answer validation."""
from datetime import UTC, datetime, timedelta

import pytest

from app.core.rules import load_settings
from app.p7_references.analysis import (
    derive_structure,
    moment_errors,
    refine_long_shots,
    role_segments,
    validate_reference_answer,
)
from app.p7_references.scoring import (
    CloneInfo,
    OwnPost,
    ProfileInput,
    RefSignals,
    age_group,
    clone_groups,
    coarse_sequence,
    derive_profile_sequence,
    fingerprint_distance,
    identify_winners,
    independent_members,
    mid_rank_percentile,
    profile_validity,
    reference_structure,
    same_creative,
    success_scores,
    suggest_profiles,
)

NOW = datetime(2026, 12, 1, tzinfo=UTC)


def test_mid_rank_percentile():
    assert mid_rank_percentile(5, [1, 2, 3, 4, 5]) == pytest.approx(0.9)
    assert mid_rank_percentile(1, [1, 1, 1, 1]) == pytest.approx(0.5)
    assert mid_rank_percentile(3, []) == 0.0


def test_age_groups():
    cfg = load_settings("references")
    assert age_group(NOW - timedelta(days=3), NOW, cfg) == "0-7d"
    assert age_group(NOW - timedelta(days=20), NOW, cfg) == "8-30d"
    assert age_group(NOW - timedelta(days=90), NOW, cfg) == "31d+"


def _x(i, v, ct="gameplay", days=3):
    return RefSignals(i, "x", ct, NOW - timedelta(days=days), NOW, {"engagement_vs_account_median": v})


def test_success_score_threshold_0_80_within_group():
    refs = [_x(i, v) for i, v in enumerate([0.5, 0.8, 1.0, 1.2, 3.0], start=1)]
    res = success_scores(refs)
    assert res[5]["score"] == pytest.approx(0.9) and res[5]["is_successful"]
    assert res[4]["score"] == pytest.approx(0.7) and not res[4]["is_successful"]
    assert res[5]["terms"][0]["group"] == {"platform": "x", "content_type": "gameplay", "age_group": "0-7d"}


def test_small_group_falls_back_to_platform():
    refs = [_x(i, v) for i, v in enumerate([0.5, 0.8, 1.0, 1.2], start=1)] + [_x(9, 2.0, ct="ugc")]
    res = success_scores(refs)
    assert res[9]["terms"][0]["group"] == {"platform": "x"} and res[9]["terms"][0]["group_size"] == 5


def test_reddit_weighted_sum_and_missing_signal_renormalised():
    refs = [RefSignals(i, "reddit", "gameplay", NOW, NOW,
                       {"score_growth_24h": g, "score_vs_subreddit_hour_median": m})
            for i, (g, m) in enumerate([(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)], start=1)]
    refs.append(RefSignals(6, "reddit", "gameplay", NOW, NOW, {"score_growth_24h": 10}))
    res = success_scores(refs)
    assert res[5]["score"] == pytest.approx(0.5 * (4.5 / 6) + 0.5 * 0.9, abs=1e-4)
    assert res[6]["terms"][1]["missing"] and res[6]["score"] == pytest.approx(5.5 / 6, abs=1e-4)


def test_meta_score_uses_days_active_only():
    refs = [RefSignals(i, "meta_ad_library", "", None, NOW, {"days_active": d, "same_creative_ads": 99})
            for i, d in enumerate([1, 5, 10, 20, 40], start=1)]
    res = success_scores(refs)
    assert [t["signal"] for t in res[5]["terms"]] == ["days_active"]


def test_days_active_ties_across_measurement_times():
    """references.json signal_resolution: Meta start dates are date-only, so two ads that started the same day tie
    on days_active even when they were measured about an hour apart."""
    from datetime import UTC, datetime

    from app.p7_references.scoring import resolve_signals

    a_at, b_at = datetime(2026, 12, 17, 22, 29, tzinfo=UTC), datetime(2026, 12, 17, 23, 34, tzinfo=UTC)
    start = datetime(2026, 12, 1, tzinfo=UTC)

    def days(at):
        return (at - start).total_seconds() / 86400

    assert resolve_signals({"days_active": days(a_at)}) == resolve_signals({"days_active": days(b_at)}) == {
        "days_active": 16.0}
    assert resolve_signals({"days_active": 3.0}) == {"days_active": 3.0}  # date-only stop: already whole days
    refs = [RefSignals(1, "meta_ad_library", "", None, a_at, {"days_active": days(a_at)}),
            RefSignals(2, "meta_ad_library", "", None, b_at, {"days_active": days(b_at)})]
    refs += [RefSignals(i, "meta_ad_library", "", None, b_at, {"days_active": d + 0.97})
             for i, d in enumerate([1, 5, 30, 40], start=3)]
    res = success_scores(refs)
    assert res[1]["score"] == res[2]["score"]
    assert res[1]["terms"][0]["value"] == 16.0 and res[1]["terms"][0]["ties"] == 2



# ----------------------------------------------------------------- clone collapse and ties
FP_A = ["ff00" * 16] * 5  # 16x16 = 256 bits per frame, 5 frames
FP_A2 = ["ff01" * 16] * 5  # 16 of 256 bits differ: a re-encode
FP_B = ["0ff0" * 16] * 5  # half the bits differ: another creative


def test_fingerprint_distance_and_same_creative():
    assert fingerprint_distance(FP_A, FP_A) == 0.0
    assert fingerprint_distance(FP_A, FP_A2) == pytest.approx(16 / 256)
    assert fingerprint_distance(FP_A, FP_B) == pytest.approx(0.5)
    assert fingerprint_distance(FP_A, FP_A[:3]) is None
    a, a2 = CloneInfo(1, "competitor:5", 59.967, FP_A), CloneInfo(2, "competitor:5", 59.9, FP_A2)
    assert same_creative(a, a2)
    assert not same_creative(a, CloneInfo(3, "competitor:5", 59.967, FP_B))  # different creatives
    assert not same_creative(a, CloneInfo(4, "competitor:6", 59.967, FP_A))  # another advertiser
    assert not same_creative(a, CloneInfo(5, "competitor:5", 30.0, FP_A))  # another length
    assert not same_creative(a, CloneInfo(6, "competitor:5", 59.967, None))  # no media: no visual evidence
    groups = clone_groups([a, a2, CloneInfo(3, "competitor:5", 59.967, FP_B), CloneInfo(7, "competitor:5", 59.95,
                                                                                         FP_A)])
    assert groups == [[1, 2, 7], [3]]


def _meta(i, days):
    return RefSignals(i, "meta_ad_library", "video", NOW - timedelta(days=3), NOW, {"days_active": days})


def test_copies_of_one_creative_are_one_population_entry():
    refs = [_meta(i, d) for i, d in enumerate([1, 2, 3, 4, 9, 9, 9], start=1)]
    plain = success_scores(refs)
    assert plain[5]["score"] == pytest.approx((4 + 1.5) / 7, abs=1e-4) and "clone_group" not in plain[5]
    res = success_scores(refs, clones=[[5, 6, 7]])
    assert res[5]["score"] == res[6]["score"] == res[7]["score"] == pytest.approx(0.9)  # 4 below + half of 1, of 5
    assert res[6]["clone_group"] == [5, 6, 7] and res[6]["terms"][0]["group_size"] == 5
    assert res[1]["score"] == pytest.approx(0.1) and "same creative as [5, 6, 7]" in res[7]["steps"][0]


def test_score_equal_to_the_threshold_through_ties_is_flagged():
    """Six equal days_active values in a group of 15 give exactly 0.80."""
    refs = [_meta(i, d) for i, d in enumerate([1, 1, 2, 2, 2, 3, 3, 3, 3], start=1)]
    refs += [_meta(i, 4) for i in range(10, 16)]
    res = success_scores(refs)
    assert res[10]["score"] == pytest.approx(0.8) and res[10]["is_successful"] and res[10]["tie_at_threshold"]
    assert "6 equal of 15" in res[10]["steps"][-1]
    assert not res[1]["tie_at_threshold"]

# ----------------------------------------------------------------- winners
def _org(i, rate, days_ago=1, fmt="reel", account="main"):
    return OwnPost(f"o{i}", "instagram", account, fmt, "organic", NOW - timedelta(days=days_ago),
                   impressions=1000, interactions=rate * 1000)


def test_organic_winner_top_10_percent_same_account_format_30_days():
    posts = [_org(i, i / 100) for i in range(1, 11)] + [_org(99, 0.9, days_ago=45)]
    rows = {r["post_id"]: r for r in identify_winners(posts, "install")}
    assert [p for p, r in rows.items() if r["is_winner"]] == ["o10"]
    assert not rows["o99"]["eligible"]  # outside the 30-day window of the account's latest post
    other = identify_winners([_org(1, 0.01, fmt="story")] + posts, "install")
    assert any(r["post_id"] == "o1" and r["is_winner"] and r["group"][-1] == "story" for r in other)


def test_ad_winner_needs_5000_impressions_and_uses_goal_metric():
    ads = [OwnPost(f"a{i}", "meta_ads", "acc", "reel", "ad", NOW, goal="conversion", impressions=10000,
                   conversions=i * 10) for i in range(1, 11)]
    ads.append(OwnPost("small", "meta_ads", "acc", "reel", "ad", NOW, goal="conversion", impressions=4000,
                       conversions=400))
    rows = {r["post_id"]: r for r in identify_winners(ads, "install")}
    assert rows["a10"]["is_winner"] and rows["a10"]["metric"] == "conversion_rate"
    assert rows["a10"]["value"] == pytest.approx(10.0)  # installs per 1000 impressions
    assert not rows["small"]["eligible"] and not rows["small"]["is_winner"]
    aw = [OwnPost(f"h{i}", "meta_ads", "acc", "reel", "ad", NOW, goal="awareness", impressions=6000,
                  plays_3s=i * 100) for i in range(1, 4)]
    rows = identify_winners(aw, "install")
    assert {r["metric"] for r in rows} == {"hook_rate"} and sum(r["is_winner"] for r in rows) == 1


def test_purchase_conversion_rate_is_per_click():
    ads = [OwnPost("p1", "meta_ads", "acc", "reel", "ad", NOW, goal="conversion", impressions=9000, clicks=100,
                   conversions=5)]
    assert identify_winners(ads, "purchase")[0]["value"] == pytest.approx(0.05)


# ----------------------------------------------------------------- profiles
def _shots(total, step=1.0):
    n = round(total / step)
    return [(k * step, (k + 1) * step) for k in range(n)]


def _p(i, seq=("hook", "feature", "closing"), hook="surprise", slots=(2, 5, 3), emo="excitement", cuts=4.0, bpm=120,
       source=None, shots=None, duration=None):
    """A successful reference with an editable structure (1 s shots) from its own competitor unless given."""
    total = float(sum(slots)) if duration is None else duration
    return ProfileInput(i, list(seq), list(slots), hook, emo, cuts, bpm, source=source or f"competitor:{i}",
                        duration=total, shots=_shots(total) if shots is None else shots)


def _single_take_member(i):
    """One advertiser's 59.967 s single-take screen recording, one of six re-uploads."""
    return _p(i, seq=("usage",), hook="product_first", slots=(59.97,), emo="neutral_or_negative", cuts=0.0, bpm=123.3,
              source="competitor:5", shots=[(0.0, 59.967)], duration=59.967)


def test_profile_needs_three_references_with_same_sequence_and_hook():
    assert suggest_profiles([_p(1), _p(2), _p(3, hook="humor")]) == []
    out = suggest_profiles([_p(1, slots=(1, 4, 3), bpm=100), _p(2, slots=(2, 6, 3), emo="awe"),
                            _p(3, slots=(3, 5, 2), cuts=6.0, bpm=140), _p(4, seq=("hook", "closing"))])
    assert len(out) == 1
    p = out[0]
    assert p["role_sequence"] == ["hook", "feature", "closing"] and p["reference_ids"] == [1, 2, 3]
    assert p["slot_durations"] == [2, 5, 3] and p["cut_frequency"] == 4.0 and p["music_tempo"] == 120
    assert p["dominant_emotion"] == "excitement"



# ----------------------------------------------------------------- profile validity
def test_reference_structure_flags_uncut_takes_and_long_shots():
    one_take = reference_structure([(0.0, 59.967)], 59.967, 8.0)
    assert not one_take["editable"] and one_take["longest_shot_share"] == 1.0 and len(one_take["reasons"]) == 2
    short_take = reference_structure([(0.0, 5.202)], 5.202, 8.0)  # under 8 s but one uncut take
    assert not short_take["editable"] and "uncut take" in short_take["reasons"][0]
    long_shot = reference_structure([(0, 2), (2, 11), (11, 13), (13, 25)], 25.0, 8.0)  # 9 s and 12 s shots
    assert not long_shot["editable"] and "longer than the 8 s clip maximum" in long_shot["reasons"][0]
    assert reference_structure([(0, 3.07), (3.07, 6.27), (6.27, 15.0)], 15.0, 8.0)["editable"] is False  # 58 %
    ok = reference_structure([(0, 1.5), (1.5, 5.6), (5.6, 8.0), (8.0, 12.0)], 12.0, 8.0)
    assert ok["editable"] and ok["reasons"] == [] and ok["longest_shot_sec"] == 4.1
    assert reference_structure(None, 10.0, 8.0)["reasons"] == ["no analysed shot list"]


def test_near_duplicates_of_one_source_count_once():
    same = [_single_take_member(i) for i in range(14, 20)]
    assert independent_members(same) == [[14, 15, 16, 17, 18, 19]]
    other_length = _p(20, seq=("usage",), source="competitor:5", shots=[(0.0, 30.0)], duration=30.0)
    other_source = _p(21, seq=("usage",), source="competitor:6", shots=[(0.0, 59.967)], duration=59.967)
    assert independent_members([*same[:2], other_length, other_source]) == [[14, 15], [20], [21]]


def test_single_take_reuploads_of_one_advertiser_are_invalid_golden():
    """Six re-uploads of one single-take ad: the medians and every reason the profile fails."""
    members = [_single_take_member(i) for i in range(14, 20)]
    v = profile_validity({"role_sequence": ["usage"], "cut_frequency": 0.0}, members, 8.0)
    assert not v["valid"] and v["distinct_sources"] == 1 and v["independent_members"] == [[14, 15, 16, 17, 18, 19]]
    assert len(v["reasons"]) == 5
    assert "no editable structure" in v["reasons"][0]
    assert "1 source(s); at least 2 distinct sources" in v["reasons"][1]
    assert "1 independent reference(s)" in v["reasons"][2] and "at least 3" in v["reasons"][2]
    assert "has no hook, closing role" in v["reasons"][3]
    assert "cut frequency is 0" in v["reasons"][4]
    assert v["warnings"] == []
    assert v["rules"].startswith("references@") and "design decision" in v["source"]
    # the rule now drops these references before grouping: no candidate at all
    assert suggest_profiles(members, clip_max=8.0) == []


def test_profile_needs_independent_sources_and_a_followable_cut_frequency():
    valid = suggest_profiles([_p(1), _p(2), _p(3)], clip_max=8.0)[0]["validity"]
    assert valid["valid"] and valid["reasons"] == [] and valid["warnings"] == [] and valid["distinct_sources"] == 3
    one_rival = suggest_profiles([_p(i, source="competitor:9") for i in (1, 2, 3)], clip_max=8.0)
    assert len(one_rival) == 1 and not one_rival[0]["validity"]["valid"]  # still listed, with its reasons
    assert any("1 source(s)" in r for r in one_rival[0]["validity"]["reasons"])
    two_rivals = [_p(1, source="competitor:9"), _p(2, source="competitor:9", duration=12.0), _p(3)]
    assert suggest_profiles(two_rivals, clip_max=8.0)[0]["validity"]["valid"]  # 2 sources, 3 independent
    slow = profile_validity({"role_sequence": ["hook", "usage", "closing"], "cut_frequency": 1.0},
                            [_p(1), _p(2), _p(3)], 8.0)
    assert not slow["valid"] and "10.0 s shots, longer than the 8 s clip maximum" in slow["reasons"][0]
    own = [_p(i, source="own:3") for i in (1, 2, 3)]  # the company's own winners of one project: one source
    assert not profile_validity({"role_sequence": ["hook"], "cut_frequency": 4.0}, own, 8.0)["valid"]


# ----------------------------------------------------------------- reference shot detection
def test_second_pass_cuts_only_split_shots_longer_than_the_clip_maximum():
    """The default detector sees one 59.97 s take; the long-shot pass adds the end-card transition."""
    shots, added = refine_long_shots([(0.0, 59.967)], [21.867, 22.767, 58.733], 8.0, 0.5)
    assert added == [21.867, 22.767, 58.733]
    assert shots == [(0.0, 21.867), (21.867, 22.767), (22.767, 58.733), (58.733, 59.967)]
    edited = [(0.0, 3.07), (3.07, 6.27), (6.27, 12.0), (12.0, 21.0)]  # only the 9 s shot may be split
    shots, added = refine_long_shots(edited, [1.5, 4.0, 8.0, 15.0, 20.8], 8.0, 0.5)
    assert added == [15.0] and shots == [(0.0, 3.07), (3.07, 6.27), (6.27, 12.0), (12.0, 15.0), (15.0, 21.0)]
    # cuts too close to an edge or to each other are dropped (flicker)
    assert refine_long_shots([(0.0, 20.0)], [0.2, 10.0, 10.3, 19.8], 8.0, 0.5)[1] == [10.0]


def test_reference_shot_detection_setting_keeps_the_own_footage_primary_pass():
    rule = load_settings("references").get("reference_shot_detection")
    assert rule["primary"] == {**load_settings("preprocess").get("shot_detection"), "detector": "content"}
    assert rule["long_shot_pass"]["threshold"] < rule["primary"]["threshold"]

# ----------------------------------------------------------------- reference analysis answer
HOOKS = ["surprise", "face_or_reaction", "product_first", "sudden_motion", "curiosity_gap", "challenge",
         "near_miss", "humor"]


def ref_answer(n=3, roles=None, dominant="surprise", yes=("surprise",)):
    roles = roles or ["hook", "feature", "closing"][:n]
    return {"shots": [{"shot": i + 1, "role": r} for i, r in enumerate(roles)],
            "hook_types": {h: "yes" if h in yes else "no" for h in HOOKS}, "dominant_hook_type": dominant,
            "dominant_emotion": "excitement", "summary": "Opens on a surprise, shows the feature, ends on the logo.",
            "rationales": {k: {"text": "visible", "at_sec": 1.0} for k in ("roles", "hook", "emotion")}}


def test_reference_answer_validation():
    assert validate_reference_answer(ref_answer(), 3) == []
    assert any("every shot" in e for e in validate_reference_answer(ref_answer(), 4))
    assert any("must be one of the 'yes'" in e for e in validate_reference_answer(ref_answer(dominant="humor"), 3))
    assert any("'none'" in e for e in validate_reference_answer(ref_answer(dominant="none"), 3))
    bad = ref_answer()
    bad["shots"][0]["role"] = "intro"
    assert validate_reference_answer(bad, 3)[0].startswith("schema:")


def test_derive_structure_merges_consecutive_roles():
    s = derive_structure([(0, 2), (2, 4), (4, 7), (7, 10)], ["hook", "feature", "feature", "closing"], 10.0)
    assert s == {"role_sequence": ["hook", "feature", "closing"], "slot_durations": [2, 5, 3], "cuts_per_10s": 3.0}


# ----------------------------------------------------------------- role moments in long shots
LONG_TAKE = [(0.0, 21.867), (21.867, 22.767), (22.767, 58.733), (58.733, 59.967)]  # after the long-shot pass
MOM = {"max_per_shot": 3, "min_segment_sec": 0.5}


def test_role_moments_split_long_shots_but_are_not_cuts():
    answer = [{"shot": 1, "role": "hook", "moments": [{"role": "usage", "at_sec": 4.0, "text": "hand leaves"}]},
              {"shot": 2, "role": "usage"},
              {"shot": 3, "role": "usage", "moments": [{"role": "closing", "at_sec": 57.0, "text": "logo appears"}]},
              {"shot": 4, "role": "closing"}]
    assert moment_errors(answer, LONG_TAKE, 8.0, MOM) == []
    segs = role_segments(answer, LONG_TAKE)
    assert [r for _, _, r in segs] == ["hook", "usage", "usage", "usage", "closing", "closing"]
    st = derive_structure([(a, b) for a, b, _ in segs], [r for _, _, r in segs], 59.967, n_cuts=3)
    assert st["role_sequence"] == ["hook", "usage", "closing"]
    assert st["slot_durations"] == [4.0, 53.0, 2.97] and st["cuts_per_10s"] == pytest.approx(30 / 59.967, abs=1e-3)


def test_role_moment_errors_go_back_to_the_model():
    def ans(shot2_moments, shot1_moments=None):
        return [{"shot": 1, "role": "hook", **({"moments": shot1_moments} if shot1_moments else {})},
                {"shot": 2, "role": "usage", "moments": shot2_moments}]
    shots = [(0.0, 3.0), (3.0, 30.0)]
    assert moment_errors(ans([{"role": "closing", "at_sec": 28.0, "text": "x"}]), shots, 8.0, MOM) == []
    short = moment_errors(ans([], [{"role": "usage", "at_sec": 1.5, "text": "x"}]), shots, 8.0, MOM)
    assert "only for shots longer than 8 s" in short[0]
    assert "must lie between" in moment_errors(ans([{"role": "closing", "at_sec": 29.8, "text": "x"}]), shots, 8.0,
                                               MOM)[0]
    assert "repeats the role 'usage'" in moment_errors(ans([{"role": "usage", "at_sec": 10.0, "text": "x"}]), shots,
                                                       8.0, MOM)[0]
    many = [{"role": r, "at_sec": t, "text": "x"} for r, t in (("climax", 6), ("usage", 9), ("climax", 12),
                                                                ("closing", 15))]
    assert "at most 3 role moments" in moment_errors(ans(many), shots, 8.0, MOM)[0]
    # through the answer validator: the shot list is needed for moments; the schema knows the field
    data = ref_answer(n=2, roles=["hook", "usage"])
    data["shots"][1]["moments"] = [{"role": "closing", "at_sec": 28.0, "text": "logo"}]
    assert validate_reference_answer(data, 2, shots=shots) == []
    assert validate_reference_answer(data, 2) == ["role moments need the shot list"]


# ----------------------------------------------------------------- coarse grouping
def test_coarse_sequence_merges_the_body_roles():
    assert coarse_sequence(["hook", "establishing", "usage", "climax"]) == ["hook", "body"]
    assert coarse_sequence(["hook", "establishing", "usage", "climax", "closing"]) == ["hook", "body", "closing"]
    assert coarse_sequence(["establishing"]) == ["body"]
    assert coarse_sequence(["hook", "usage", "hook", "closing"]) == ["hook", "body", "hook", "closing"]


def test_profile_from_different_exact_sequences_with_medians_per_actual_role():
    a = _p(1, seq=("hook", "establishing", "usage", "closing"), slots=(2, 3, 5, 2))
    b = _p(2, seq=("hook", "usage", "climax", "closing"), slots=(1, 6, 2, 2))
    c = _p(3, seq=("hook", "feature", "usage", "closing"), slots=(2, 2, 4, 3))
    assert derive_profile_sequence([a, b, c]) == (["hook", "usage", "closing"], [2, 5, 2])
    out = suggest_profiles([a, b, c, _p(4, seq=("hook", "usage"), slots=(2, 8))], clip_max=8.0)
    assert len(out) == 1
    p = out[0]
    assert p["role_sequence"] == ["hook", "usage", "closing"] and p["slot_durations"] == [2, 5, 2]
    assert p["grouping"]["coarse_sequence"] == ["hook", "body", "closing"] and p["reference_ids"] == [1, 2, 3]
    assert [m["role_sequence"] for m in p["grouping"]["members"]] == [list(a.role_sequence), list(b.role_sequence),
                                                                     list(c.role_sequence)]
    assert p["validity"]["valid"]


def test_clone_observation_conflicts_make_a_profile_invalid():
    """references.json clone_observation: two model runs on one video can label it differently; while clones
    disagree, a profile using them is invalid."""
    from app.p7_references.scoring import clone_observation_conflicts

    obs = {77: {"dominant_hook_type": "face_or_reaction", "role_sequence": ["hook", "usage", "closing"]},
           78: {"dominant_hook_type": "curiosity_gap", "role_sequence": ["hook", "usage", "closing"]},
           80: {"dominant_hook_type": "surprise", "role_sequence": ["hook", "closing"]},
           81: {"dominant_hook_type": "surprise", "role_sequence": ["hook", "closing"]}}
    assert clone_observation_conflicts([[77, 78], [80, 81], [90]], obs) == {77: [78], 78: [77]}
    members = [_p(1), _p(2), _p(3)]
    assert profile_validity({"role_sequence": ["hook", "feature", "closing"], "cut_frequency": 4.0},
                            members, 8.0)["valid"]
    members[2].clone_conflicts = [78]
    v = profile_validity({"role_sequence": ["hook", "feature", "closing"], "cut_frequency": 4.0}, members, 8.0)
    assert not v["valid"] and any("3 vs 78" in r and "dominant_hook_type/role_sequence" in r for r in v["reasons"])


def test_second_annotator_agreement_and_validity():
    """references.json cross_check: a member the second annotator observes with another coarse role sequence
    makes its profile invalid; the hook type and finer differences are only reported."""
    from app.p7_references.scoring import annotator_agreement

    prim = {"dominant_hook_type": "curiosity_gap", "role_sequence": ["hook", "feature", "usage", "closing"],
            "shot_roles": ["hook", "feature", "usage", "closing"],
            "hook_types": {"curiosity_gap": "yes", "humor": "no"}}
    same = {**prim, "role_sequence": ["hook", "usage", "closing"], "shot_roles": ["hook", "usage", "usage", "closing"],
            "hook_types": {"curiosity_gap": "yes", "humor": "yes"}}
    a = annotator_agreement(prim, same)
    assert a["agree"] and a["coarse_role_sequence"] and not a["role_sequence"]
    assert a["shot_role_share"] == 0.75 and a["hook_type_answer_share"] == 0.5 and a["disagree_on"] == []
    # the hook type is decided by hook_consensus; the cross-check requires the coarse sequence
    other = annotator_agreement(prim, {**prim, "dominant_hook_type": "face_or_reaction"})
    assert other["agree"] and not other["dominant_hook_type"] and other["disagree_on"] == []
    flat = annotator_agreement(prim, {**prim, "role_sequence": ["hook", "usage"]})
    assert not flat["agree"] and flat["disagree_on"] == ["coarse_role_sequence"]
    members = [_p(1), _p(2), _p(3)]
    members[1].cross_check_disagreements = flat["disagree_on"]
    v = profile_validity({"role_sequence": ["hook", "feature", "closing"], "cut_frequency": 4.0}, members, 8.0)
    assert not v["valid"] and any("2: coarse_role_sequence" in r for r in v["reasons"])


def test_hook_majority_of_three_annotators_decides_the_profile_hook():
    """references.json hook_consensus: two annotators and, where they disagree, a tiebreak annotator; a majority
    of 2 decides, three different hooks give none."""
    from app.p7_references.scoring import majority_hook

    assert majority_hook(["face_or_reaction", "curiosity_gap", "curiosity_gap"], 2) == "curiosity_gap"
    assert majority_hook(["face_or_reaction", "curiosity_gap", "product_first"], 2) is None
    assert majority_hook(["humor", "humor", None], 2) == "humor"
    assert majority_hook([None, None, None], 2) is None
    cand = {"role_sequence": ["hook", "feature", "closing"], "cut_frequency": 4.0, "dominant_hook_type": "surprise"}
    members = [_p(1), _p(2), _p(3)]
    for m in members:
        m.hook_consensus = {"status": "agreed", "majority": "surprise", "votes": {}}
    assert profile_validity(cand, members, 8.0)["valid"]
    members[0].hook_consensus = {"status": "majority", "majority": "humor", "votes": {}}
    members[2].hook_consensus = {"status": "tiebreak_pending", "majority": None, "votes": {}}
    v = profile_validity(cand, members, 8.0)
    assert not v["valid"] and any("1: majority humor" in r and "3: tiebreak_pending" in r for r in v["reasons"])


def test_profile_member_no_longer_successful_makes_it_invalid():
    """T3.5: a profile is built from successful references. After a re-score, a stored profile whose members are
    no longer successful is invalid, not a stale valid candidate."""
    members = [_p(1), _p(2), _p(3)]
    for m in members:
        m.successful = True
    cand = {"role_sequence": ["hook", "feature", "closing"], "cut_frequency": 4.0}
    assert profile_validity(cand, members, 8.0)["valid"]
    members[0].successful = members[1].successful = False
    v = profile_validity(cand, members, 8.0)
    assert not v["valid"] and any("[1, 2] are no longer successful" in r for r in v["reasons"])
