"""Goal-adaptive templates and pacing, the concept stage, edit decisions from the edit tool catalog
(validation, cleaning, per-video limits), the selection schema with edits and the P3 pattern-interrupt rule."""
import json
import math

import pytest

from app.core.llm.base import LLMResult
from app.core.llm.fake import FakeProvider
from app.p4_planning import concept as cpt
from app.p4_planning import template as tpl
from app.p4_planning.editing import label_text
from app.p4_planning.rules import PlannedSlot, check_plan, is_static, mid_dark_share
from app.p4_planning.selection import (
    ClipInfo,
    EditContext,
    build_prompt,
    choose_in_point,
    pinned_clip,
    select_clips,
    selection_schema,
)
from app.p4_planning.treatments import (
    Catalog,
    SlotCtx,
    clean_slot_edit,
    enforce_per_video,
    per_video_errors,
    tools_for,
    validate_slot_edit,
    validate_video_edit,
)

N = {"type": "number"}
CAT = Catalog(
    version="t1",
    tools={
        "punch_in": {"scope": "slot", "label": "Punch-in", "hint": "zoom", "roles": "any", "goals": "any",
                     "max_per_video": 2, "conflicts": ["ken_burns"],
                     "params": {"zoom": {**N, "min": 0.06, "max": 0.3, "default": 0.14},
                                "at": {"type": "enum", "values": ["start", "evidence"], "default": "evidence"}}},
        "ken_burns": {"scope": "slot", "label": "Ken Burns", "roles": "any", "goals": "any", "max_per_video": 6,
                      "conflicts": ["punch_in"], "params": {"zoom": {**N, "min": 0.03, "max": 0.15, "default": 0.07}}},
        "speed": {"scope": "slot", "label": "Speed", "roles": ["feature", "usage"], "goals": "any", "max_per_video": 2,
                  "conflicts": [], "params": {"factor": {**N, "min": 1.15, "max": 2.0, "default": 1.4}}},
        "callout": {"scope": "slot", "label": "Callout", "roles": ["feature"], "goals": "any", "max_per_video": 2,
                    "conflicts": [], "params": {"label": {"type": "text", "max_chars": 22, "default": ""}}},
        "headline": {"scope": "slot", "label": "Headline", "roles": "any", "goals": "any", "max_per_video": 6,
                     "conflicts": [], "params": {"style": {"type": "enum", "values": "$text_styles",
                                                           "default": "a"}}},
        "whip": {"scope": "boundary", "label": "Whip", "roles": "any", "goals": "any", "max_per_video": 1,
                 "conflicts": [], "params": {"sec": {**N, "min": 0.12, "max": 0.3, "default": 0.2}}},
        "glitch": {"scope": "boundary", "label": "Glitch", "roles": "any", "goals": ["sharing"], "max_per_video": 2,
                   "conflicts": [], "params": {}},
        "look": {"scope": "video", "label": "Look", "roles": "any", "goals": "any", "max_per_video": 1,
                 "conflicts": [], "params": {"name": {"type": "enum", "values": "$looks", "default": "pop"}}},
    },
    profiles={"calm": {"label": "Calm"}, "punchy": {"label": "Punchy"}},
    goal_profiles={"conversion": "punchy", "default": "calm"},
    max_per_slot=2,
    enums={"$text_styles": ["a", "b"], "$looks": ["pop", "warm"]},
)
TERMS = ["guaranteed", "#1"]


def ctx(n=2, role="feature", text=False, last=False):
    return SlotCtx(n, role, text, last)


# ----------------------------------------------------------------------------- templates
@pytest.mark.parametrize("goal,target,pacing,n", [
    ("sharing", 20, "build", 10), ("sharing", 20, "punchy", 11), ("sharing", 20, "steady", 9),
    ("conversion", 15, "punchy", 8), ("conversion", 15, "build", 7),
    ("awareness", 20, "steady", 8), ("skippable", 15, "punchy", 7),
])  # G3: the climax's last slot is the held payoff, 2-2.5 s
def test_goal_templates_golden(goal, target, pacing, n):
    t = tpl.from_goal(goal, pacing, target)
    assert len(t.slots) == n and t.source == f"goal:{goal}/{pacing}"
    assert t.total == pytest.approx(target, abs=0.001)
    shot = tpl.load_settings("templates").get("pacing_variants")[pacing]["max_shot_sec"]
    pay = max(i for i, s in enumerate(t.slots) if s.role == "climax")
    for i, s in enumerate(t.slots[:-1]):  # within its range, no longer than the variant allows (the payoff: 2.5 s)
        cap = 2.5 if i == pay else shot[s.role]
        assert s.min_sec <= s.duration <= s.max_sec and s.duration <= max(cap, shot[s.role]) + 0.002
    assert t.roles == tpl.goal_structure(goal)["role_sequence"]


def test_goal_order_and_default_pacing_first():
    assert tpl.pacing_options("conversion")[0] == "punchy"
    assert tpl.pacing_options("sharing")[0] == "build"
    assert tpl.pacing_options("unknown") == []
    assert tpl.from_goal("conversion", "punchy", 15).roles[:2] == ["hook", "feature"]  # product first
    with pytest.raises(ValueError):
        tpl.from_goal("conversion", "steady", 15)  # not allowed for the goal


def test_punchy_cuts_faster_than_steady():
    p, s = tpl.from_goal("sharing", "punchy", 20), tpl.from_goal("sharing", "steady", 20)
    assert len(p.slots) > len(s.slots)
    pay = max(i for i, x in enumerate(p.slots) if x.role == "climax")  # G3: the held payoff may last 2-2.5 s
    assert max(x.duration for i, x in enumerate(p.slots[:-1]) if i != pay) <= 2.0 + 0.002
    assert p.slots[pay].duration <= 2.5 + 0.002


def test_live_market_case_no_four_second_middle_slot():
    """The live 20 s sharing plan had one 4.0 s feature slot (Market screen); the goal templates cap it."""
    for pacing in tpl.pacing_options("sharing"):
        t = tpl.from_goal("sharing", pacing, 20)
        assert all(s.duration <= 3.0 for s in t.slots if s.role not in ("closing",))


# ----------------------------------------------------------------------------- catalog validation
def test_tools_for_filters_scope_role_goal():
    assert tools_for(CAT, "slot", "hook", "sharing") == ["headline", "ken_burns", "punch_in"]
    assert "speed" in tools_for(CAT, "slot", "usage", "sharing")
    assert tools_for(CAT, "boundary", None, "conversion") == ["whip"]  # glitch only for sharing


def test_valid_slot_edit_passes():
    e = {"treatments": [{"tool": "punch_in", "params": {"zoom": 0.2, "at": "start"}},
                        {"tool": "speed", "params": {"factor": 1.5}}],
         "transition_out": {"tool": "whip", "params": {"sec": 0.2}}}
    assert validate_slot_edit(CAT, e, ctx(), "conversion", TERMS) == []
    assert validate_slot_edit(CAT, None, ctx(), "conversion", TERMS) == []


@pytest.mark.parametrize("edit,needle", [
    ({"treatments": [{"tool": "nope"}]}, "not a slot treatment"),
    ({"treatments": [{"tool": "whip"}]}, "not a slot treatment"),  # boundary tool as a treatment
    ({"treatments": [{"tool": "speed", "params": {"factor": 3}}]}, "outside 1.15–2.0"),
    ({"treatments": [{"tool": "punch_in", "params": {"at": "end"}}]}, "not one of"),
    ({"treatments": [{"tool": "punch_in", "params": {"bogus": 1}}]}, "no parameter 'bogus'"),
    ({"treatments": [{"tool": "punch_in"}, {"tool": "ken_burns"}]}, "cannot be combined"),
    ({"treatments": [{"tool": "punch_in"}, {"tool": "punch_in"}]}, "used twice"),
    ({"treatments": [{"tool": "punch_in"}, {"tool": "speed"}, {"tool": "callout"}]}, "at most 2"),
    ({"treatments": [{"tool": "punch_in"}, {"tool": "speed"}, {"tool": "headline"}]}, "needs on-screen text"),
    ({"treatments": [{"tool": "headline", "params": {"style": "a"}}]}, "needs on-screen text"),
    ({"treatments": [{"tool": "callout", "params": {"label": "Guaranteed win"}}]}, "claim term"),
    ({"treatments": [{"tool": "callout", "params": {"label": "x" * 30}}]}, "at most 22"),
    ({"treatments": [], "transition_out": {"tool": "glitch"}}, "not allowed for goal"),
    ({"treatments": [], "transition_out": {"tool": "punch_in"}}, "not a transition"),
])
def test_invalid_slot_edits(edit, needle):
    errs = validate_slot_edit(CAT, edit, ctx(), "conversion", TERMS)
    assert any(needle in e for e in errs), errs


def test_uncounted_tools_follow_the_catalog_flag():
    """Framing and headline carry "counted": false and stay outside the per-slot limit."""
    from app.p4_planning.treatments import uncounted

    assert uncounted(CAT) == {"headline"}  # a catalog without the flag (older contract)
    tools = {**CAT.tools, "headline": {**CAT.tools["headline"], "counted": False},
             "framing": {"scope": "slot", "params": {"mode": {"type": "enum", "values": ["auto", "fill", "split"],
                                                              "default": "auto"}},
                         "roles": "any", "goals": "any", "counted": False}}
    cat = Catalog(**{**CAT.__dict__, "tools": tools})
    assert uncounted(cat) == {"framing", "headline"}
    edit = {"treatments": [{"tool": "framing", "params": {"mode": "split"}}, {"tool": "punch_in", "params": {}},
                           {"tool": "callout", "params": {"label": "Hex board"}}], "transition_out": None}
    errs = validate_slot_edit(cat, edit, SlotCtx(2, "feature", False, False), "conversion", [])
    assert not [e for e in errs if "at most" in e], errs


def test_role_and_last_slot_rules():
    assert validate_slot_edit(CAT, {"treatments": [{"tool": "speed"}]}, ctx(role="hook"), "sharing", TERMS)
    errs = validate_slot_edit(CAT, {"treatments": [], "transition_out": {"tool": "whip"}}, ctx(last=True),
                              "sharing", TERMS)
    assert any("last slot" in e for e in errs)


def test_headline_enum_resolves_text_styles():
    ok = {"treatments": [{"tool": "headline", "params": {"style": "b"}}]}
    assert validate_slot_edit(CAT, ok, ctx(text=True), "sharing", TERMS) == []
    bad = {"treatments": [{"tool": "headline", "params": {"style": "zzz"}}]}
    assert validate_slot_edit(CAT, bad, ctx(text=True), "sharing", TERMS)


def test_video_edit_and_per_video_limits():
    assert validate_video_edit(CAT, {"profile": "calm", "look": "warm"}, "sharing") == []
    assert validate_video_edit(CAT, {"profile": "loud"}, "sharing")
    assert validate_video_edit(CAT, {"look": "sepia"}, "sharing")
    assert validate_video_edit(CAT, {"progress_bar": True}, "sharing")  # not in this catalog
    edits = [{"treatments": [{"tool": "punch_in"}], "transition_out": {"tool": "whip"}},
             {"treatments": [{"tool": "punch_in"}], "transition_out": {"tool": "whip"}},
             {"treatments": [{"tool": "punch_in"}], "transition_out": None}]
    errs = per_video_errors(CAT, edits)
    assert any("'punch_in' is used 3 times" in e for e in errs) and any("'whip' is used 2 times" in e for e in errs)
    dropped = enforce_per_video(CAT, edits)
    assert len(dropped) == 2 and edits[2]["treatments"] == [] and edits[1]["transition_out"] is None


def test_one_headline_style_per_video():
    edits = [{"treatments": [{"tool": "headline", "params": {"style": "a", "entry": "x"}}]},
             {"treatments": [{"tool": "headline", "params": {"style": "b"}}]},
             {"treatments": [{"tool": "headline"}]}]
    assert any("headline styles differ" in e for e in per_video_errors(CAT, edits))
    dropped = enforce_per_video(CAT, edits)
    assert edits[1]["treatments"][0]["params"]["style"] == "a" and "one style per video" in dropped[0]
    assert not per_video_errors(CAT, edits)


def test_clean_keeps_valid_picks_only():
    e = {"treatments": [{"tool": "punch_in", "params": {"zoom": 0.1}}, {"tool": "ken_burns"}],
         "transition_out": {"tool": "glitch"}, "rationale": " beat "}
    kept, dropped = clean_slot_edit(CAT, e, ctx(), "conversion", TERMS)
    assert kept == {"treatments": [{"tool": "punch_in", "params": {"zoom": 0.1}}], "transition_out": None,
                    "rationale": "beat"}
    assert len(dropped) == 2


# ----------------------------------------------------------------------------- P3 rule
def S(i, role="feature", length=2.0, edit=None, measure=None):
    return PlannedSlot(index=i, sequence_index=i, role=role, clip_id=100 + i, shot_id=200 + i, clip_start=0.0,
                       clip_end=10.0, in_point=0.0, out_point=length, min_sec=1.0, max_sec=8.0, role_score=4.0,
                       tags={"product_part": f"part {i}", "setting": f"place {i}", "scale": "medium"}, edit=edit,
                       measure=measure)


def test_pattern_interrupt_rule():
    plain = {"treatments": [], "transition_out": None}
    iss = check_plan([S(0, "hook"), S(1, length=3.6, edit=plain), S(2, "closing", length=4.0, edit=plain)], 9.6)
    p3 = [i for i in iss if i.rule == "editor_pattern_interrupt"]
    assert len(p3) == 1 and p3[0].slots == [1] and p3[0].level == "warning"
    beat = {"treatments": [{"tool": "punch_in"}], "transition_out": None}
    iss = check_plan([S(0, "hook"), S(1, length=3.6, edit=beat)], 5.6)
    assert not [i for i in iss if i.rule == "editor_pattern_interrupt"]
    iss = check_plan([S(0, "hook"), S(1, length=3.6)], 5.6)  # no decision → recipe decides, not judged
    assert not [i for i in iss if i.rule == "editor_pattern_interrupt"]


def _m(motion=1.5, dark=0.0, lead=0.0, static=0.0, win=2.0):
    return {"motion": motion, "motion_head": motion, "luma_med": 0.3, "dark_lead_sec": lead, "dark_share": dark,
            "static_share": static, "window_sec": win}


def test_dark_frames_and_static_share_from_measure():
    """A real slot window (4.56–6.69 s) had 33 % dark frames, which showed as a black flash in the creative; clean
    windows measure 0.0."""
    ml = {"static_max": 0.45, "static_share_min": 0.75, "dark_share_max": 0.15, "fast_min": 2.0, "dark_max": 0.2,
          "bright_min": 0.45, "fit_min": 0.75}
    assert mid_dark_share(_m(dark=0.333, win=2.13)) == 0.333
    assert mid_dark_share(_m(dark=0.25, lead=0.5, win=2.0)) == 0.0  # only the lead-in is dark (H1 handles it)
    assert mid_dark_share({"motion": 1.0}) == 0.0  # old cached measurement without dark_share
    assert is_static(_m(motion=0.3), ml) and is_static(_m(motion=1.2, static=0.8), ml)
    assert not is_static(_m(motion=1.2, static=0.625), ml) and not is_static(None, ml)
    text = label_text(_m(motion=6.5, dark=0.333, static=0.625, win=2.13), ml)
    assert "motion fast" in text and "black flash inside (33% dark frames" in text
    assert "black flash" not in label_text(_m(), ml)
    iss = check_plan([S(0, "hook", measure=_m()), S(1, measure=_m(dark=0.333, win=2.0)),
                      S(2, "closing", length=4.0, measure=_m(dark=0.1, win=4.0))], 8.0)
    p4 = [i for i in iss if i.rule == "editor_dark_frames"]
    assert len(p4) == 1 and p4[0].slots == [1] and p4[0].level == "warning"


def test_screen_signature_hold_and_cut_distance():
    """P5 measurement: an unchanged screen holds for the whole window; a moving one does not."""
    import numpy as np

    from app.p4_planning.screens import frame_sigs, longest_hold, screen_summary

    still = np.full((8, 27, 48, 3), 200, np.uint8)  # 2 s at 4 fps of one parchment-like screen
    moving = np.stack([np.full((27, 48, 3), 20 + 25 * i, np.uint8) for i in range(8)])
    sig_still, sig_moving = frame_sigs(still, 8), frame_sigs(moving, 8)
    assert sig_still.shape == (8, 8, 8, 3)
    assert longest_hold(sig_still, 3.0, 4) == 2.0 and longest_hold(sig_moving, 3.0, 4) == 0.25
    sm = screen_summary(sig_still, 3.0, 4)
    assert sm["hold_sec"] == 2.0 and len(sm["sig_first"]) == len(sm["sig_last"]) == len(sm["sig_med"]) == 192


def _sm(hold=1.0, first=0.0, last=0.0, med=None):
    med = (first + last) / 2 if med is None else med
    return {**_m(), "hold_sec": hold, "sig_first": [first] * 192, "sig_last": [last] * 192, "sig_med": [med] * 192}


def test_same_screen_rule_across_cut_and_hold():
    """Live calibration: two clips of the same hex board met at 8.6 < 10 → error; the Market screen held 2.25 s
    unchanged → warning; the closing slot is exempt from the hold."""
    iss = check_plan([S(0, "hook", measure=_sm(last=100.0)), S(1, measure=_sm(first=108.6, last=50.0)),
                      S(2, measure=_sm(first=80.0, hold=2.25)),
                      S(3, "closing", length=4.0, measure=_sm(first=200.0, hold=3.0))], 10.0)
    same = [i for i in iss if i.rule == "editor_same_screen"]
    hold = [i for i in iss if i.rule == "editor_screen_hold"]
    assert len(same) == 1 and same[0].slots == [0, 1] and same[0].level == "advisory_retry" and "8.6" in same[0].message
    assert len(hold) == 1 and hold[0].slots == [2] and hold[0].level == "warning"
    # old measurements without signatures and pinned slots are not judged
    assert not [i for i in check_plan([S(0, "hook", measure=_m()), S(1, measure=_m())], 4.0)
                if i.rule.startswith("editor_s")]
    ml = {"static_max": 0.45, "fast_min": 2.0, "dark_max": 0.2, "bright_min": 0.45, "fit_min": 0.75,
          "max_hold_sec": 2.0}
    assert "one unchanged screen for 2.25 s" in label_text(_sm(hold=2.25), ml)
    assert "unchanged" not in label_text(_sm(hold=1.5), ml)


def test_same_screen_again_anywhere_in_the_video():
    """A real plan: the archetype menu in slot 2 and again in the closing slot (median distance 3.4 < 7) → error;
    different screens (archetype menu vs world map 8.2) pass."""
    slots = [S(0, "hook", measure=_sm(med=0.0, last=0.0)), S(1, measure=_sm(first=60.0, last=60.0, med=100.0)),
             S(2, measure=_sm(first=150.0, last=150.0, med=150.0)),
             S(3, "closing", length=4.0, measure=_sm(first=200.0, last=200.0, med=103.4))]
    again = [i for i in check_plan(slots, 10.0) if i.rule == "editor_same_screen_again"]
    assert len(again) == 1 and again[0].slots == [1, 3] and again[0].level == "advisory_retry"
    assert "3.4" in again[0].message
    slots[3] = S(3, "closing", length=4.0, measure=_sm(first=200.0, last=200.0, med=108.2))
    assert not [i for i in check_plan(slots, 10.0) if i.rule == "editor_same_screen_again"]


def test_same_place_from_rare_setting_words():
    """A real plan: the Market from two shots (a card-pack animation and a shop shelf) in slots 2 and 7;
    'market' is in 11 of 142 library settings, median distance 12.1 → error. A brand-kit pin stays compared."""
    from app.p4_planning.rules import distinct_setting_words

    lib = ([{"setting": "market interface during transaction animation"}, {"setting": "market stall menu"}]
           + [{"setting": "hexagonal game board"}] * 18)
    dw = distinct_setting_words(lib, {"during", "the"}, 0.1)
    assert "market" in dw and "hexagonal" not in dw and "during" not in dw

    def P(i, seq, setting, med, pinned=False):
        s = S(i, measure=_sm(first=10.0 * i, last=10.0 * i + 5, med=med))
        s.sequence_index, s.tags, s.pinned = seq, {**s.tags, "setting": setting}, pinned
        return s
    plan = [P(0, 0, "volcano", 0.0), P(1, 1, "market interface during transaction animation", 100.0),
            P(2, 1, "forest", 200.0), P(3, 2, "battlefield", 50.0), P(4, 3, "market stall menu", 112.1),
            P(5, 4, "game user interface", 160.0, pinned=True)]
    place = [i for i in check_plan(plan, 12.0, distinct_words=dw) if i.rule == "editor_same_place"]
    assert len(place) == 1 and place[0].slots == [1, 4] and place[0].level == "advisory_retry"
    assert "'market'" in place[0].message
    assert not [i for i in check_plan(plan, 12.0) if i.rule == "editor_same_place"]  # no library words: not judged
    plan[4] = P(4, 3, "market stall menu", 125.0)  # same word but a different look (distance 25 ≥ 20)
    assert not [i for i in check_plan(plan, 12.0, distinct_words=dw) if i.rule == "editor_same_place"]
    plan[3] = P(3, 2, "shop", 163.0)  # the pinned outro screen repeated (distance 3 < 7) → error on the pair
    again = [i for i in check_plan(plan, 12.0, distinct_words=dw) if i.rule == "editor_same_screen_again"]
    assert again and again[0].slots == [3, 5]


# ----------------------------------------------------------------------------- concept stage
def clips_lib():
    out = []
    for i in range(10):
        out.append(ClipInfo(clip_id=i + 1, shot_id=i + 1, media_id=1, start=0.0, end=6.0, description=f"clip {i}",
                            tags={"product_part": "map" if i % 2 else "battle", "scale": "wide"},
                            role_scores={r: 4.0 for r in ("hook", "feature", "usage", "climax", "closing",
                                                          "establishing")},
                            feature_scores={}, valence="positive", dominant_emotion="excitement",
                            hook_yes=["challenge"] if i < 3 else ["surprise"] if i < 8 else []))
    return out


BRIEF = {"product_name": "Hexlon", "brand_name": "Orba", "category": "Mobile game", "term_mapping": {},
         "goal": "conversion", "channel": "instagram_reels", "cta_text": "Play now"}


def test_concept_options_and_prompt():
    o = cpt.build_options("conversion", 15, clips_lib(), CAT)
    assert list(o.pacing) == ["punchy", "build"] and o.pacing["punchy"]["slots"] == 8  # held payoff
    assert o.default_profile == "punchy" and set(o.profiles) == {"calm", "punchy"}
    assert list(o.hook_types) == ["challenge", "surprise"]  # goal-preferred type first
    text = cpt.build_prompt(o, BRIEF)
    assert "punchy" in text and "(goal default)" in text and "challenge: 3" in text
    locked = cpt.build_options("conversion", 15, clips_lib(), None, profile_locked="profile:4")
    assert locked.pacing == {} and "pacing" not in cpt.schema(locked)["properties"]


def test_concept_user_choices_fix_pacing_and_profile():
    # concept none: the plain stage alone (concepts: test_concepts)
    o = cpt.build_options("conversion", 15, clips_lib(), CAT,
                          requested={"pacing": "build", "edit_profile": "calm", "concept": "none"})
    assert o.user_pacing == o.default_pacing == "build" and o.user_profile == o.default_profile == "calm"
    props = cpt.schema(o)["properties"]
    assert "pacing" not in props and "edit_profile" not in props and "message" in props
    text = cpt.build_prompt(o, BRIEF)
    assert "Pacing: build" in text and "fixed by the user" in text and "Edit profile: calm" in text
    fake = FakeProvider({"plan_concept": lambda *a, **k: {"message": "Build and survive", "hook_approach": "any",
                                                          "arc": "a", "rationale": "r"}})
    r = cpt.choose(fake, "sys", o, BRIEF, 2000, 2)
    assert r.pacing == "build" and r.edit_profile == "calm" and not r.fallback
    assert r.options["user_pacing"] == "build"
    # an unknown choice is ignored here (the API rejects it with 422 before)
    o2 = cpt.build_options("conversion", 15, clips_lib(), CAT, requested={"pacing": "steady", "edit_profile": "x"})
    assert o2.user_pacing is None and o2.user_profile is None and "pacing" in cpt.schema(o2)["properties"]


def test_classic_profile_is_not_offered():
    cat = Catalog(**{**CAT.__dict__, "profiles": {**CAT.profiles, "classic": {"label": "Classic"}}})
    assert "classic" not in cpt.offered_profiles(cat)
    assert "classic" not in cpt.build_options("conversion", 15, clips_lib(), cat).profiles


def test_concept_choose_with_one_correction_and_fallback():
    o = cpt.build_options("conversion", 15, clips_lib(), CAT, requested={"concept": "none"})
    answers = iter([
        {"pacing": "steady", "edit_profile": "punchy", "message": "Build and survive", "hook_approach": "challenge",
         "arc": "a", "rationale": "r"},
        {"pacing": "build", "edit_profile": "punchy", "message": "Build and survive", "hook_approach": "challenge",
         "arc": "storm → build → win", "rationale": "action footage"},
    ])
    fake = FakeProvider({"plan_concept": lambda *a, **k: next(answers)})
    r = cpt.choose(fake, "sys", o, BRIEF, 2000, 2)
    assert r.pacing == "build" and r.rounds == 1 and not r.fallback
    assert "not one of" in fake.calls[1]["history"][0][1]
    bad = FakeProvider({"plan_concept": lambda *a, **k: {"pacing": "x", "edit_profile": "y", "message": "m",
                                                         "hook_approach": "z", "arc": "a", "rationale": "r"}})
    r = cpt.choose(bad, "sys", o, BRIEF, 2000, 2)
    assert r.fallback and r.pacing == "punchy" and r.edit_profile == "punchy" and r.rounds == 2


# ----------------------------------------------------------------------------- selection with edits
def test_selection_schema_and_prompt_with_edits():
    assert "edit" not in selection_schema()["properties"]["slots"]["items"]["properties"]
    ec = EditContext(CAT, "conversion", "punchy", {"message": "Build and survive", "hook_approach": "challenge"})
    sch = selection_schema(ec)
    assert "edit" in sch["properties"]["slots"]["items"]["required"] and "video_edit" in sch["required"]

    def objects(node):  # Anthropic structured output: every object closes its properties
        if isinstance(node, dict):
            if node.get("type") == "object":
                yield node
            for v in node.values():
                yield from objects(v)
        elif isinstance(node, list):
            for v in node:
                yield from objects(v)
    assert all(o.get("additionalProperties") is False for o in objects(sch))
    edit = sch["properties"]["slots"]["items"]["properties"]["edit"]["properties"]
    assert {a["properties"]["tool"]["const"] for a in edit["treatments"]["items"]["anyOf"]} == {
        "punch_in", "ken_burns", "speed", "callout", "headline"}
    assert [a["properties"]["tool"]["const"] for a in edit["transition_out"]["anyOf"][:-1]] == ["whip"]
    t = tpl.from_goal("conversion", "build", 15)
    lib = clips_lib()
    cands = [[c for c in lib if c.length >= s.duration] for s in t.slots]
    text = build_prompt(t, cands, BRIEF, {}, None, None, ec)
    assert "one message: Build and survive" in text and "treatments allowed: headline, ken_burns, punch_in" in text
    assert "last slot: transition_out must be null" in text and "- whip:" in text
    assert text.count("\nslot ") == len(t.slots)


def test_select_clips_sends_invalid_edits_back_then_drops():
    t = tpl.from_goal("conversion", "build", 15)
    lib = clips_lib()
    cands = [[c for c in lib if c.length >= s.duration] for s in t.slots]
    ec = EditContext(CAT, "conversion", "punchy", {}, TERMS)

    def answer(bad):
        slots, prev = [], None
        used = set()
        for i, cs in enumerate(cands):
            c = next(c for c in cs if c.clip_id not in used and c.shot_id != prev)
            used.add(c.clip_id)
            prev = c.shot_id
            tr = [{"tool": "punch_in", "params": {"zoom": 0.5 if bad else 0.2}}] if i == 0 else []
            slots.append({"slot": i + 1, "clip_id": c.clip_id, "rationale": "fits", "on_screen_text": "",
                          "edit": {"treatments": tr, "transition_out": None}})
        return {"story": "s", "slots": slots, "video_edit": {"look": "pop", "rationale": "r"}}

    calls = {"n": 0}

    def responder(*a, **k):
        calls["n"] += 1
        return answer(bad=calls["n"] < 3)

    fake = FakeProvider({"plan_selection": responder})
    res = select_clips(fake, "sys", t, cands, BRIEF, [], 2000, 2, {}, None, None, ec)
    assert res.rounds == 2 and "outside 0.06–0.3" in fake.calls[1]["history"][0][1]
    assert res.dropped_edits == [] and res.planned[0].edit["treatments"][0]["params"]["zoom"] == 0.2

    calls["n"] = -10  # always invalid → dropped after the last round, clips kept
    res = select_clips(FakeProvider({"plan_selection": responder}), "sys", t, cands, BRIEF, [], 2000, 2, {}, None,
                       None, ec)
    assert res.dropped_edits == ["slot 1: punch_in"] and len(res.planned) == len(t.slots)
    assert res.planned[0].edit["treatments"] == [] and not res.validation_errors
    assert res.answer["video_edit"] == {"look": "pop", "rationale": "r"}


def test_old_schema_still_works_without_catalog():
    t = tpl.from_goal("conversion", "build", 15)
    lib = clips_lib()
    cands = [[c for c in lib if c.length >= s.duration] for s in t.slots]
    slots = [{"slot": i + 1, "clip_id": cs[i % len(cs)].clip_id, "rationale": "r", "on_screen_text": ""}
             for i, cs in enumerate(cands)]
    fake = FakeProvider({"plan_selection": [{"story": "s", "slots": slots}]})
    res = select_clips(fake, "sys", t, cands, BRIEF, [], 2000, 0, {})
    assert len(res.planned) == len(t.slots) and all(p.edit is None for p in res.planned)
    assert json.dumps(res.answer)  # serialisable
    assert math.isclose(sum(p.length for p in res.planned), 15, abs_tol=0.01)
    assert isinstance(LLMResult, type)


def test_pinned_clip_plays_from_clip_start():
    """selection.json in_point.pinned: a brand-kit pin starts at its clip start, other clips keep evidence."""
    c = ClipInfo(clip_id=167, shot_id=16, media_id=9, start=5.0, end=11.0, description="eruption", tags={},
                 role_scores={"hook": 4.0}, feature_scores={}, valence="positive", dominant_emotion="excitement",
                 anchors={"attention": 8.0})
    cfg = tpl.load_settings("selection").get("in_point")
    assert cfg["pinned"] == "clip_start"
    assert choose_in_point(c.start, c.end, 2.0, "hook", c.anchors, cfg) == (7.5, "attention")
    p = pinned_clip(c, cfg)
    assert choose_in_point(p.start, p.end, 2.0, "hook", p.anchors, cfg) == (5.0, None)
    assert c.anchors == {"attention": 8.0}  # the library clip itself is unchanged
    assert pinned_clip(c, {**cfg, "pinned": "evidence"}) is c


def test_stale_edit_rationale_after_clip_swap():
    """R8: a model-written edit rationale for another clip is flagged until rewritten."""
    from dataclasses import replace
    from types import SimpleNamespace

    from app.p4_planning.service import _edit_changed, rationale_clip

    model = {"treatments": [{"tool": "punch_in"}], "transition_out": None, "rationale": "on the eruption",
             "source": "model", "for_clip": 101}
    rule = "edit_rationale_stale"
    same = check_plan([S(0, "hook"), replace(S(1, edit=model), rationale_for_clip=101)], 4.0)
    assert not [i for i in same if i.rule == rule]
    stale = check_plan([S(0, "hook"), replace(S(1, edit=model), rationale_for_clip=228)], 4.0)
    hit = [i for i in stale if i.rule == rule]
    assert len(hit) == 1 and hit[0].level == "warning" and hit[0].slots == [1] and "clip 228" in hit[0].message
    user = {**model, "source": "user"}
    assert not [i for i in check_plan([S(0, "hook"), replace(S(1, edit=user), rationale_for_clip=228)], 4.0)
                if i.rule == rule]
    # for_clip stamp wins; older plans fall back to the change log (clip before the first swap since the last edit)
    slot = SimpleNamespace(slot_id=7, edit={**model, "for_clip": None})
    log = [{"slot_id": 7, "action": "replace_clip", "before": 228, "after": 259},
           {"slot_id": 7, "action": "replace_clip", "before": 259, "after": 300},
           {"slot_id": 8, "action": "replace_clip", "before": 1, "after": 2}]
    assert rationale_clip(SimpleNamespace(plan_meta={"change_log": log}), slot) == 228
    assert rationale_clip(SimpleNamespace(plan_meta={"change_log": []}), slot) is None
    assert rationale_clip(SimpleNamespace(plan_meta={}), SimpleNamespace(slot_id=7, edit=model)) == 101
    # a rationale-only storyboard edit is a change only when the editor sent a different rationale
    new = {**model, "rationale": "on the lightning strike", "source": "user"}
    assert _edit_changed(new, model, {"treatments": [], "rationale": "on the lightning strike"})
    assert not _edit_changed({**model, "source": "user"}, model, {"treatments": []})


def test_replaced_rationale_keeps_the_model_text():
    """R8: SLOT.rationale after UC11 replacements, written by code; nested swaps keep the model's original text."""
    from app.p4_planning.service import model_rationale, replaced_rationale

    a = replaced_rationale("Rocks erupt.", 228, 259)
    assert a == "User replaced clip 228 with 259 (UC11). Model rationale for clip 228: Rocks erupt."
    b = replaced_rationale(a, 259, 300, "less dark")
    assert b == "User replaced clip 259 with 300 (UC11): less dark. Model rationale for clip 228: Rocks erupt."
    assert model_rationale(b, 300) == (228, "Rocks erupt.")
    assert replaced_rationale(b, 300, 228) == "Rocks erupt."  # back on the model's clip
    assert replaced_rationale(None, 1, 2) == "User replaced clip 1 with 2 (UC11). Model rationale for clip 1: "
