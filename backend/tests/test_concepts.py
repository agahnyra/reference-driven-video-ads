"""Concept library (templates.json concepts, beat_grid) and the plan checks of selection.json: hook
angles (PQ-2), concept beats (PQ-4), opaque reading time with entry animations and transitions (PQ-3, PQ-5), breath and
coverage (PQ-13), dark windows (PQ-13), action before the end card (PQ-8), the payoff_first callback, the concept
stage (plan_concept) and hook variants. Design:."""
import re

import pytest

from app.core.llm.fake import FakeProvider
from app.core.rules import load_settings
from app.p4_planning import concept as cpt
from app.p4_planning import template as tpl
from app.p4_planning.rules import (
    check_plan,
    closing_ok,
    closing_stats,
    entry_lead,
    pair_conflicts,
    text_windows,
)
from app.p4_planning.selection import (
    ClipInfo,
    EditContext,
    build_prompt,
    candidate_lists,
    closing_in_point,
    text_limit,
    to_planned,
)
from app.p4_planning.variants import hook_candidates
from tests.test_goal_planning import BRIEF, CAT
from tests.test_planning_rules import S

TCFG = load_settings("templates")
SEL = load_settings("selection")
TS = load_settings("text_styles")
RT = TS.get("reading_time")
SD = TS.get("style_defaults")
LEAD = entry_lead(SD, "x" * 27, False, TS)  # entry animation of a non-hook headline (render opaque_reading)
FADE = float(SD["animation"]["out_sec"])
ROLES = {"hook", "establishing", "feature", "usage", "climax", "closing"}


def _iss(slots, rule, **kw):
    return [i for i in check_plan(slots, sum(s.length for s in slots), **kw) if i.rule == rule]


# ----------------------------------------------------------------------------- config
def test_concept_library_is_consistent():
    concepts = TCFG.get("concepts")
    assert set(concepts) == {"challenge", "problem_solution", "payoff_first", "three_reasons", "pov_story",
                             "testimonial", "before_after", "demo_howto", "hype_montage", "comparison",
                             "product_reveal"}
    tools = set(load_settings("edit_tools").get("tools"))
    angles = set(SEL.get("hook_angles")["angles"])
    goals = set(TCFG.get("goal_structures"))
    for k, c in concepts.items():
        assert set(c["role_sequence"]) <= ROLES and c["role_sequence"][0] == "hook" and c["role_sequence"][-1] == \
            "closing", k
        assert sum(c["role_share"].values()) == pytest.approx(1.0) and set(c["role_share"]) == set(c["role_sequence"])
        assert set(c["goals"]) <= goals and len(c["hook_angles"]) == 2 and set(c["hook_angles"]) <= angles, k
        assert set(c["beats"]) == set(c["role_sequence"]), k
        for b in c["beats"].values():
            assert b["beat"] and b["text"] and b["vo"] and set(b["tools"]) <= tools, (k, b)
    assert concepts["pov_story"]["requires_voiceover"] and concepts["three_reasons"]["numbered"] == [
        "feature", "usage", "climax"]
    assert tuple(map(int, TCFG.version.split("."))) >= (2, 4) and SEL.version >= "1.36"  # "2.10" is after "2.4"
    assert "design decision" in TCFG.source("concepts") and "audio.json" in TCFG.source("beat_grid")


def test_voiceover_beats_complement_the_text():
    """With the voiceover on, every narrator says a line over on-screen text adds what the text
    leaves out in its own words; three_reasons speaks each number in the slot with the numbered text."""
    concepts = TCFG.get("concepts")
    for k, c in concepts.items():
        assert "own words, never the text read out" in c["voiceover"], k
    tr = concepts["three_reasons"]["beats"]
    for role, n in (("feature", "one"), ("usage", "two"), ("climax", "three")):
        assert "the slot with the numbered on-screen text says the number" in tr[role]["vo"] and n in tr[role]["vo"]
        assert "no number" in tr[role]["vo"]


# ----------------------------------------------------------------------------- templates
@pytest.mark.parametrize("goal,pacing,concept,target", [
    ("conversion", "punchy", "challenge", 15), ("conversion", "punchy", "problem_solution", 15),
    ("sharing", "build", "payoff_first", 20), ("sharing", "build", "pov_story", 20),
    ("awareness", "steady", "three_reasons", 20)])
def test_concept_templates(goal, pacing, concept, target):
    t = tpl.from_goal(goal, pacing, target, concept=concept)
    cd = TCFG.get("concepts")[concept]
    assert t.roles == cd["role_sequence"] and t.source == f"goal:{goal}/{pacing}/concept:{concept}"
    assert t.total == pytest.approx(target, abs=0.001)
    assert all(s.beat == cd["beats"][s.role]["beat"] for s in t.slots)
    if concept == "payoff_first":
        cb = [s for s in t.slots if s.callback_of is not None]
        assert len(cb) == 1 and cb[0].role == "climax" and cb[0].callback_of == 0
        assert t.slots[-2] is cb[0] or cb[0] is [s for s in t.slots if s.role == "climax"][-1]
        assert t.slots[0].rank_role == "climax" and t.slots[0].score_role == "climax"
    if concept == "three_reasons":
        assert {s.role: s.number for s in t.slots if s.number} == {"feature": 1, "usage": 2, "climax": 3}


def test_concept_must_fit_the_goal():
    with pytest.raises(ValueError, match="not made for goal"):
        tpl.from_goal("conversion", "punchy", 15, concept="pov_story")
    with pytest.raises(ValueError, match="unknown concept"):
        tpl.from_goal("conversion", "punchy", 15, concept="nope")


@pytest.mark.parametrize("goal,pacing,concept,target", [
    ("conversion", "punchy", "challenge", 15), ("sharing", "steady", "payoff_first", 20),
    ("awareness", "steady", "three_reasons", 20)])
def test_cuts_snap_to_the_audio_cut_grid(goal, pacing, concept, target):
    from app.p4_planning.audio import grid as ag
    from app.p4_planning.service import grid_template, store_cut_grid

    base = tpl.from_goal(goal, pacing, target, concept=concept)
    t = grid_template(base)
    g = t.grid
    assert g["bpm"] > 0 and g["beat_sec"] == pytest.approx(60 / g["bpm"], abs=1e-5)
    assert t.total == pytest.approx(target, abs=0.01) and "cut grid" in t.notes[-1]
    for s in t.slots:
        assert s.min_sec - 1e-6 <= s.duration <= s.max_sec + 1e-6
    rep = ag.on_beat([s.duration for s in t.slots], ag.beats(g, target + g["beat_sec"]), ag.tolerance_sec())
    assert rep["ratio"] >= 0.7 and rep == {k: g["template_snap"][k] for k in ("cuts", "on_beat", "ratio")}
    assert tpl.from_dict(t.as_dict()) == t  # the stored template (with its grid) comes back as it was

    class P:
        plan_meta = {"concept": {"concept": concept}}
    bg = store_cut_grid(P, t, [s.duration for s in t.slots])
    cg = P.plan_meta["audio"]["cut_grid"]
    assert cg["bpm"] == g["bpm"] and cg["snap"]["ratio"] == bg["ratio"] and "template_snap" not in cg
    assert P.plan_meta["concept"] == {"concept": concept}  # store_grid keeps the rest of plan_meta


def test_end_cut_on_the_last_closing_slot():
    t = tpl.with_end_cut(tpl.from_goal("conversion", "punchy", 15), lambda d: min(1.6, d - 0.8))
    assert t.slots[-1].end_cut == pytest.approx(min(1.6, t.slots[-1].duration - 0.8))
    assert all(s.end_cut is None for s in t.slots[:-1])


# ----------------------------------------------------------------------------- hook angle (PQ-2)
@pytest.mark.parametrize("angle,text,ok", [
    ("challenge", "Play cards, reshape the map", False),  # a feature line, not a dare
    ("challenge", "Can you clear the map in 3 turns?", True),
    ("challenge", "Beat the run before energy runs out", True),
    ("curiosity", "How did this map flip in one card?", True),
    ("curiosity", "Wait for the last card…", True),
    ("problem", "Stuck behind a wall of hexes", True),
    ("list", "3 ways to bend the map", True),
    ("list", "Ways to bend the map", False),
    ("pov", "POV: one card from the exit", True),
    ("pov", "One card from the exit", False),
])
def test_hook_angle_patterns(angle, text, ok):
    slots = [S(0, role="hook", length=2.5, text=text), S(1, seq=1, length=2.0)]
    iss = _iss(slots, "hook_angle", concept={"concept": "challenge", "hook_angle": angle})
    assert (not iss) == ok, iss


def test_definition_is_never_a_hook():
    slots = [S(0, role="hook", length=3.0, text="Hexlon, a hex-grid deckbuilder?"), S(1, seq=1)]
    (iss,) = _iss(slots, "hook_definition", concept={"concept": "challenge", "hook_angle": "challenge"})
    assert iss.level == "advisory_retry" and "defines the product" in iss.message  # v1.80: retried, never blocks
    slots[0].on_screen_text = None
    assert "needs a hook headline" in _iss(slots, "hook_angle", concept={"concept": "challenge",
                                                                         "hook_angle": "challenge"})[0].message
    assert not _iss(slots, "hook_angle")  # plans without a concept: no hook angle check (plain and RQ2 plans)


# ----------------------------------------------------------------------------- beats (PQ-4)
def test_numbered_beats_and_beat_text():
    t = tpl.from_goal("awareness", "steady", 20, concept="three_reasons")
    from app.p4_planning.selection import as_planned
    lib = [ClipInfo(i, i, 1, 0.0, 8.0, f"c{i}", {"product_part": f"p{i}", "setting": f"s{i}", "scale": "close"},
                    {r: 4.0 for r in ROLES}, {}, "positive", "joy") for i in range(len(t.slots))]
    planned = [as_planned(i, s, lib[i], None) for i, s in enumerate(t.slots)]
    con = {"concept": "three_reasons", "hook_angle": "list"}
    planned[0].on_screen_text = "3 ways"
    iss = [i for i in check_plan(planned, 20, concept=con) if i.rule in ("concept_numbered", "concept_beat_text")]
    assert {i.rule for i in iss} == {"concept_numbered", "concept_beat_text"}
    assert all(i.level == "advisory_retry" for i in iss if i.rule == "concept_numbered")
    first = {}
    for p in planned:
        first.setdefault(p.sequence_index, p)
    for p in first.values():  # G6: the number is a chip; the headline is only its keyword
        if p.number:
            p.on_screen_text = "Bend it"
    found = check_plan(planned, 20, concept=con)
    assert not [i for i in found if i.rule in ("concept_numbered", "headline_ordinal", "headline_counter")]
    words = {1: "One: watch", 2: "2. Bend", 3: "Üç: yolu kapat"}  # the old ordinal forms are now errors
    for p in first.values():
        if p.number:
            p.on_screen_text = words[p.number]
    bad = [i for i in check_plan(planned, 20, concept=con) if i.rule == "headline_ordinal"]
    assert len(bad) == 3 and all(i.level == "advisory_retry" for i in bad)
    planned[0].on_screen_text = "2 ways"  # the counter must equal the three numbered steps
    assert [i for i in check_plan(planned, 20, concept=con) if i.rule == "headline_counter"]


# ----------------------------------------------------------------------------- text windows (PQ-3, PQ-5, PQ-13)
def test_reading_time_counts_only_the_opaque_time():
    assert LEAD > 0 and entry_lead(SD, "x" * 27, True, TS) == 0.0  # the hook is fully shown on its first frame
    text = "x" * 27  # 1.80 s at 15 characters per second
    slots = [S(0, role="hook", length=1.0), S(1, seq=1, length=1.8, text=text), S(2, seq=2, length=2.0)]
    (iss,) = _iss(slots, "text_reading_time")
    n = int((1.8 - LEAD) * 15 + 1e-6)
    assert f"less {LEAD:.2f} s of entry animation" in iss.message and f"at most {n} characters" in iss.message
    slots[1].on_screen_text = "x" * n
    assert not _iss(slots, "text_reading_time")
    hook = [S(0, role="hook", length=1.8, text=text), S(1, seq=1, length=2.0)]
    assert not _iss(hook, "text_reading_time")  # no entry lead on the first frame
    slow = {**SD, "animation": {**SD["animation"], "in": "typewriter"}}  # the creative's style: a slow entry
    assert _iss(hook, "text_reading_time", text_spec=slow)
    hook[0].edit = {"treatments": [{"tool": "headline", "params": {"style": "bold_outline", "entry": "style"}}]}
    assert not _iss(hook, "text_reading_time", text_spec=slow)  # the slot's headline tool style wins


def test_a_transition_takes_half_its_length_from_the_text():
    text = "x" * 21  # 1.40 s (the hook has no entry lead)
    slots = [S(0, role="hook", length=1.5, text=text), S(1, seq=1, length=2.0)]
    assert not _iss(slots, "text_reading_time")
    slots[0].edit = {"treatments": [], "transition_out": {"tool": "whip", "params": {"sec": 0.3}}}
    (iss,) = _iss(slots, "text_reading_time")
    assert "shown 1.35 s" in iss.message
    (w,) = text_windows(slots, None, TS, SEL)
    assert w.end == pytest.approx(1.35)


def test_hold_reaches_reading_time_plus_entry_and_fade_follows():
    text = "x" * 30  # 2.0 s
    h, a, b = S(0, role="hook", length=1.0), S(1, seq=1, length=1.2, text=text), S(2, seq=1, length=2.0)
    (w,) = text_windows([h, a, b, S(3, seq=2)], None, TS, SEL)
    assert w.held and w.end == pytest.approx(1.0 + 2.0 + LEAD) and w.opaque == pytest.approx(2.0)
    assert w.fade == pytest.approx(FADE)  # the exit fade runs on after the window
    assert not _iss([h, a, b, S(3, seq=2)], "text_reading_time")
    c = S(3, seq=2, length=2.0, text="Go")
    (w, _) = text_windows([h, a, b, c], None, TS, SEL)
    assert w.fade == pytest.approx(FADE)  # the next text starts after the fade
    (w,) = text_windows([S(0, role="hook", length=1.0, text="Go now")], None, TS, SEL)
    assert w.fade == 0.0  # hard cut at the video end


def test_breath_between_headlines():
    """A hard cut between headlines on different slots is their breath; within one shot (a non-cut
    transition) the pause still applies."""
    slots = [S(0, role="hook", length=2.0, text="Can you win?"), S(1, seq=1, length=2.0, text="Pick a card"),
             S(2, seq=1, length=2.0)]
    assert not _iss(slots, "text_breath")  # a hard cut between slots 1 and 2
    slots[0].edit = {"transition_out": {"tool": "dissolve", "params": {"sec": 0.3}}}
    (iss,) = _iss(slots, "text_breath")
    assert iss.level == "advisory_retry" and iss.slots == [0, 1]
    slots[1].on_screen_text, slots[2].on_screen_text = None, "Pick a card"
    assert not _iss(slots, "text_breath")


def test_text_coverage():
    """The cap follows N-13 (0.9) and no stretch over max_untexted_sec without a headline."""
    slots = [S(i, seq=i, length=2.0, text="Go now" if i % 2 == 0 else None) for i in range(5)]
    assert not _iss(slots, "text_coverage")  # 6 / 10 s = 60 %, gaps of 2 s
    slots[1].on_screen_text = slots[3].on_screen_text = "Go"
    (iss,) = _iss(slots, "text_coverage")
    assert "100%" in iss.message and iss.level == "advisory_retry"
    slots = [S(i, seq=i, length=3.0, text="Go now" if i != 1 else None) for i in range(3)]
    (iss,) = _iss(slots, "text_coverage")
    assert "without text" in iss.message and iss.slots == [1]


def test_prompt_text_limit_per_slot():
    t = tpl.with_end_cut(tpl.from_goal("conversion", "punchy", 15), lambda d: 1.6)
    hook = t.slots[0]
    assert text_limit(hook, None, True) == min(int(hook.duration * 15 + 1e-6), SEL.get("text_max_chars"))
    last = t.slots[-1]
    lead = entry_lead(SD, "Sample headline of a few words", False, TS)
    assert text_limit(last) == int((last.duration - 1.6 - lead) * 15 + 1e-6)
    short = tpl.SlotSpec(0, "hook", 0, 0.8, 0.6, 1.0)
    assert text_limit(short) == 0


# ----------------------------------------------------------------------------- dark windows, closing action
def test_dark_window_is_flagged():
    s = S(0, role="feature")
    s.measure = {"luma_med": 0.1, "motion": 1.0, "motion_head": 1.0, "dark_lead_sec": 0.0, "dark_share": 0.0}
    (iss,) = _iss([s], "dark_clip")
    assert iss.level == SEL.get("dark_clip")["level"] and "brighter candidate" in iss.message
    s.pinned = "intro"
    assert not _iss([s], "dark_clip")


def test_closing_stats_and_in_point_search():
    fps = 4.0
    sm = SEL.get("measure_labels")["static_max"]
    ca = SEL.get("closing_action")
    # 8 s clip: action from 2 to 4 s (peak at 3.5 s), still afterwards
    diffs = [0.1] * 8 + [2.0, 2.5, 3.0, 4.0, 3.5, 2.0, 1.0, 0.8] + [0.1] * 15
    g = ca["edge_guard_sec"]
    st = closing_stats(diffs, fps, 0.0, 3.25, 1.4, sm, guard_sec=g)  # visible 3.25–4.65: ends still
    assert not closing_ok(st, ca, sm)
    c = ClipInfo(1, 1, 1, 0.0, 8.0, "c", {}, {"closing": 4.0}, {}, None, None, motion=diffs, motion_fps=fps)
    in_p, fit = closing_in_point(c, 3.0, 1.4, 3.25)
    assert fit["ok"] and in_p < 3.25
    st2 = closing_stats(diffs, fps, 0.0, in_p, 1.4, sm, guard_sec=g)
    assert st2["peak_before_end_sec"] <= ca["peak_before_end_sec"] and st2["still_tail_sec"] <= \
        ca["still_tail_max_sec"]
    flat = ClipInfo(2, 2, 1, 0.0, 8.0, "c", {}, {"closing": 4.0}, {}, None, None, motion=[0.1] * 31,
                    motion_fps=fps)
    in_f, fit_f = closing_in_point(flat, 3.0, 1.4, 1.0)
    assert in_f == 1.0 and fit_f["ok"] is False
    s = S(0, role="closing")
    s.fit = fit_f
    _closing_issue(s)


def test_closing_uses_the_wps_motion_profile():
    """preprocess motion_profile: raw and local motion every 0.1 s from the pair midpoint t0; the still tail is
    read from raw, the peak from both raw and the camera-free local motion."""
    from types import SimpleNamespace

    from app.p4_planning.editing import motion_profiler

    sm, ca, step, t0 = SEL.get("measure_labels")["static_max"], SEL.get("closing_action"), 0.1, 0.125
    ts = [t0 + i * step for i in range(79)]
    raw = [2.5 if abs(t - 4.0) < 0.06 else 1.0 if t < 4.5 else 0.2 for t in ts]  # busy until 4.5 s, then still
    local = [3.0 if abs(t - 4.0) < 0.06 else 0.6 for t in ts]  # the action peak at 4.0 s
    c = ClipInfo(1, 1, 1, 0.0, 8.0, "c", {}, {"closing": 4.0}, {}, None, None, motion=raw, motion_fps=1 / step,
                 motion_t0=t0, motion_peak=local)
    in_p, fit = closing_in_point(c, 3.0, 1.4, 3.0)  # visible 3.0–4.4: the peak 0.4 s before the end card
    assert in_p == 3.0 and fit["ok"] and fit["peak_motion"] == 2.5 and fit["still_tail_sec"] == 0.0
    in_p, fit = closing_in_point(c, 3.0, 1.4, 4.0)  # visible 4.0–5.4 would end on 0.9 s of stillness
    assert fit["ok"] and in_p < 4.0 and fit["peak_before_end_sec"] <= ca["peak_before_end_sec"]
    assert closing_stats(raw, 1 / step, 0.0, 4.0, 1.4, sm, t0, local)["still_tail_sec"] > ca["still_tail_max_sec"]
    clip = SimpleNamespace(analysis_meta={"measures": {"motion_profile": {
        "step_sec": 0.1, "t0_sec": 0.125, "lag_sec": 0.25, "raw": [1, 2], "local": [0.5, 1]}}})
    prof = motion_profiler(SimpleNamespace(get=lambda model, i: clip), 3)
    assert prof(7) == (10.0, [1.0, 2.0], 0.125, [0.5, 1.0])  # stored measures: no video read


def _closing_issue(s):
    (iss,) = _iss([s], "closing_action")
    assert "right before the end card" in iss.message
    assert iss.level == "advisory_retry"  # v1.80: retried; render QA PQ-8 is advisory since qa 1.37


# ----------------------------------------------------------------------------- payoff_first callback
def _lib(n=8, length=6.0):
    return [ClipInfo(i, i, 1, 0.0, length, f"clip {i}", {"product_part": f"part {i}", "setting": f"place {i}",
                                                         "scale": "close"},
                     {r: 4.0 + 0.01 * i for r in ROLES}, {}, "positive", "joy") for i in range(1, n + 1)]


def test_callback_repeats_the_hook_clip():
    t = tpl.from_goal("sharing", "build", 20, concept="payoff_first")
    lib = _lib(len(t.slots) + 2)
    cands, _ = candidate_lists(t, lib, SEL)
    cb = next(i for i, s in enumerate(t.slots) if s.callback_of is not None)
    assert [c.clip_id for c in cands[cb]] == [c.clip_id for c in cands[0]]
    ans = {"slots": [{"slot": i + 1, "clip_id": cands[i][min(i, len(cands[i]) - 1)].clip_id} for i in
                     range(len(t.slots))]}
    planned = to_planned(t, ans, {c.clip_id: c for c in lib})
    assert planned[cb].clip_id == planned[0].clip_id and planned[cb].callback_of == 0
    issues = check_plan(planned, 20)
    assert not [i for i in issues if i.rule in ("check_clip_twice", "editor_repetition") and 0 in i.slots
                and cb in i.slots]
    assert pair_conflicts(planned[0], planned[cb]) == []
    other = planned[1]
    other.clip_id = planned[0].clip_id
    assert "check_clip_twice" in pair_conflicts(planned[0], other)  # only the callback pair is exempt


def test_prompt_shows_concept_beats_angle_and_limits():
    t = tpl.with_end_cut(tpl.from_goal("sharing", "build", 20, concept="payoff_first"), lambda d: 1.2)
    lib = _lib(len(t.slots) + 2)
    cands, _ = candidate_lists(t, lib, SEL)
    ec = EditContext(CAT, "sharing", "calm", {"concept": "payoff_first", "hook_angle": "curiosity",
                                              "message": "m", "arc": "a"}, [], tpl.concept_def("payoff_first"))
    p = build_prompt(t, cands, {**BRIEF, "goal": "sharing"}, {}, None, None, ec)
    assert "- concept: payoff_first" in p and "hook angle: curiosity" in p and "payoff_tease" in p
    assert "CALLBACK of slot 1" in p and re.search(r"on-screen text: at most \d+ characters", p)
    assert "the end card covers its last 1.20 s" in p and "never on two neighbouring slots" in p


# ----------------------------------------------------------------------------- concept stage (plan_concept 2.0)
def _hooky(n=8):
    lib = _lib(n)
    for c in lib:
        c.hook_yes = ["challenge", "near_miss"]
    return lib


def test_concepts_offered_by_goal_and_needs():
    o = cpt.build_options("conversion", 15, _hooky(), CAT)
    # demo_howto, comparison and three_reasons are conversion concepts too
    assert list(o.concepts) == ["challenge", "problem_solution", "three_reasons", "demo_howto", "comparison"]
    assert o.ask_concept and o.ask_angle
    o = cpt.build_options("conversion", 15, _lib(), CAT)  # no hook types: challenge needs 2 hook clips
    assert "challenge" in o.not_offered and "problem_solution" in o.not_offered
    o = cpt.build_options("sharing", 20, _hooky(), CAT)
    assert "pov_story" in o.not_offered and "voiceover" in o.not_offered["pov_story"]
    o = cpt.build_options("sharing", 20, _hooky(), CAT, has_voiceover=True)
    assert "pov_story" in o.concepts
    lib = _lib(4)
    for c in lib:
        c.tags["product_part"] = "board"
    o = cpt.build_options("awareness", 20, lib, CAT)
    assert "three_reasons" in o.not_offered and "distinct product parts" in o.not_offered["three_reasons"]


def test_requested_concept_is_fixed_even_when_not_offered():
    o = cpt.build_options("sharing", 20, _hooky(), CAT, requested={"concept": "pov_story", "hook_angle": "pov"})
    assert o.user_concept == "pov_story" and o.user_angle == "pov" and not o.ask_concept and not o.ask_angle
    assert "voiceover" in o.not_offered["pov_story"]  # the reason stays on record
    s = cpt.schema(o)
    assert "concept" not in s["properties"] and "hook_angle" not in s["properties"]


def test_concept_choice_validated_and_corrected():
    o = cpt.build_options("conversion", 15, _hooky(), CAT)
    calls = {"n": 0}

    def answer(system, parts, schema):
        calls["n"] += 1
        assert "Concepts (choose one" in parts[-1].text and "Hook angles" in parts[-1].text
        return {"message": "Clear the map", "hook_approach": "challenge", "arc": "a → b", "rationale": "r",
                "pacing": "punchy", "edit_profile": "punchy", "concept": "challenge",
                "hook_angle": "pov" if calls["n"] == 1 else "challenge"}
    r = cpt.choose(FakeProvider({"plan_concept": answer}), "sys", o, BRIEF, 2000, 2)
    assert r.rounds == 1 and r.concept == "challenge" and r.hook_angle == "challenge"
    assert r.as_dict()["concept"] == "challenge"


def test_fallback_takes_the_first_offered_concept():
    o = cpt.build_options("conversion", 15, _hooky(), CAT)
    r = cpt.defaults(o, ["x"], [], 2)
    assert r.concept == "challenge" and r.hook_angle == "challenge"


# ----------------------------------------------------------------------------- hook variants
def test_hook_variant_candidates_stay_legal_with_the_body():
    t = tpl.from_goal("conversion", "punchy", 15, concept="challenge")
    lib = _lib(len(t.slots) + 3)
    from app.p4_planning.selection import as_planned
    body = [as_planned(i, s, lib[i], None) for i, s in enumerate(t.slots)]
    by_id = {c.clip_id: c for c in lib}
    ids = [body[0].clip_id, body[1].clip_id, lib[-1].clip_id]
    got = [c.clip_id for c in hook_candidates(t, body, ids, by_id, None, SEL)]
    assert body[1].clip_id not in got and body[0].clip_id in got and lib[-1].clip_id in got
    pf = tpl.from_goal("sharing", "build", 20, concept="payoff_first")
    lib2 = _lib(len(pf.slots) + 3)
    body2 = [as_planned(i, s, lib2[i], None) for i, s in enumerate(pf.slots)]
    got2 = hook_candidates(pf, body2, [c.clip_id for c in lib2], {c.clip_id: c for c in lib2}, None, SEL)
    assert [c.clip_id for c in got2] == [body2[0].clip_id]  # payoff_first keeps the hook clip (its callback)


def test_the_default_profile_follows_the_content_rule():
    """edit_tools goal_content_profiles: conversion + product_demo defaults to production, as the render
    resolves it; other content keeps the goal default."""
    from app.p4_planning.treatments import load_catalog
    from app.p5_render.edit_tools import default_profile

    cat = load_catalog()
    o = cpt.build_options("conversion", 15, _hooky(), cat, content_types=["product_demo"])
    assert o.default_profile == default_profile("conversion", None, ["product_demo"]) == "production"
    assert cpt.build_options("conversion", 15, _hooky(), cat).default_profile == default_profile("conversion")
