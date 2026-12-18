"""Six added concepts
(testimonial, before_after, demo_howto, hype_montage, comparison, product_reveal), their new fields (role_filters,
pacing_variants, text_roles, voiceover_roles, source_audio_roles, music, pairs), the library inventory and the
concept_rules plan checks."""
import re
from types import SimpleNamespace as NS

import pytest

from app.core.rules import load_settings
from app.p4_planning import concept as cpt
from app.p4_planning import template as tpl
from app.p4_planning.rules import check_plan, part_key, role_filter_ok
from app.p4_planning.selection import candidate_lists
from app.p4_planning.service import speech_of
from tests.test_concepts import _lib
from tests.test_planning_rules import S

TCFG = load_settings("templates")
SEL = load_settings("selection")
NEW = ("testimonial", "before_after", "demo_howto", "hype_montage", "comparison", "product_reveal")
MIN_RS = SEL.get("candidates")["min_role_score"]


# ----------------------------------------------------------------------------- config
def test_new_concepts_and_their_fields_are_consistent():
    concepts, variants = TCFG.get("concepts"), TCFG.get("pacing_variants")
    angles = SEL.get("hook_angles")["angles"]
    spoken = SEL.get("voiceover_lines")["hook_angle"]
    assert set(NEW) <= set(concepts) and {"montage", "talk"} <= set(variants)
    for k in NEW:
        c = concepts[k]
        roles = set(c["role_sequence"])
        assert len(roles) == len(c["role_sequence"]), k
        assert set(c.get("pacing_variants", [])) <= set(variants), k
        for f in ("role_filters",):
            assert set(c.get(f, {})) <= roles, (k, f)
        for f in ("text_roles", "voiceover_roles", "source_audio_roles"):
            assert set(c.get(f, [])) <= roles, (k, f)
        for p in (c.get("pairs") or {}).values():
            assert {p[r] for r in ("before", "after") if r in p} | set(p.get("roles", [])) <= roles, k
        assert set(c["hook_angles"]) <= set(angles) and set(c["hook_angles"]) <= set(spoken), k
        assert "own words, never the text read out" in c["voiceover"], k
    assert concepts["hype_montage"]["music"] == "lead" and concepts["hype_montage"]["pacing_variants"] == ["montage"]
    assert concepts["testimonial"]["source_audio_roles"] == ["hook", "usage"]
    assert "another brand" in concepts["comparison"]["voiceover"]  # R9
    for a in ("quote", "transformation", "howto", "versus", "reveal"):
        for p in angles[a]["any"]:
            re.compile(p)
    cr = SEL.get("concept_rules")
    assert cr["pair_level"] == cr["steps_level"] == cr["options_level"] == cr["role_level"] == "advisory_retry"
    assert cr["text_roles_level"] == "warning" and SEL.source("concept_rules").startswith("design decision")
    assert "F3x-5" in TCFG.source("concepts") and "montage and talk" in TCFG.source("pacing_variants")


# ----------------------------------------------------------------------------- template
def test_a_concept_with_its_own_pacing():
    t = tpl.from_goal("sharing", "montage", 15, concept="hype_montage")
    assert tpl.concept_of(t) == "hype_montage" and t.total == pytest.approx(15.0)
    assert [s.role for s in t.slots][0] == "hook" and len(t.slots) >= 9
    assert all(s.duration <= 1.6 + 1e-6 for s in t.slots if s.role in ("usage", "climax"))
    with pytest.raises(ValueError, match="with concept 'hype_montage'"):
        tpl.from_goal("sharing", "build", 15, concept="hype_montage")
    with pytest.raises(ValueError):
        tpl.from_goal("sharing", "montage", 15)  # the goal itself does not offer montage
    assert tpl.pacing_for("sharing", "build", "hype_montage") == "montage"
    assert tpl.pacing_for("sharing", "punchy", None) == "punchy"
    assert tpl.pacing_for("sharing", "punchy", "pov_story") == "punchy"
    assert tpl.concept_of(tpl.from_goal("sharing", "build", 15)) is None
    talk = tpl.from_goal("conversion", "talk", 20, concept="testimonial")
    assert max(s.duration for s in talk.slots if s.role == "usage") > 3.0  # a sentence fits


# ----------------------------------------------------------------------------- inventory
def _cfit(k, lib, vo=True):
    return cpt.concept_fit(TCFG.get("concepts")[k], lib, MIN_RS, vo)


def test_testimonial_needs_speech_clips():
    lib = _lib(8)
    fit, why = _cfit("testimonial", lib)
    assert fit["speech_clips"] == 0 and "speech clip" in why
    for c in lib[:2]:
        c.speech = True
    fit, why = _cfit("testimonial", lib)
    assert fit["speech_clips"] == 2 and why is None


def test_before_after_needs_a_pair_of_the_same_footage():
    lib = _lib(6)  # all clips start at 0.0 of media 1: no later 'after'
    for c in lib:
        c.tags["setting"] = "car dashboard"
    fit, why = _cfit("before_after", lib)
    assert fit["before_after_pairs"] == 0 and "before/after" in why
    lib[3].start, lib[3].end = 10.0, 16.0
    assert _cfit("before_after", lib)[1] is None
    lib[3].tags["setting"] = "kitchen table"  # a later moment of another place is no pair
    assert _cfit("before_after", lib)[0]["before_after_pairs"] == 0
    lib[3].tags["setting"] = "car dashboard"
    lib[3].media_id = 2  # another footage: no pair
    assert _cfit("before_after", lib)[0]["before_after_pairs"] == 0


def test_product_reveal_needs_a_tease_hook_and_a_reveal():
    lib = _lib(6)
    for c in lib:
        c.hook_yes = ["product_first"]
    fit, why = _cfit("product_reveal", lib)
    assert fit["hook_clips"] == 0 and fit["climax_clips"] == 6 and "fit its filter" in why
    lib[0].hook_yes = ["curiosity_gap"]
    assert _cfit("product_reveal", lib)[1] is None


def test_comparison_and_demo_needs():
    lib = _lib(6)
    for c in lib:
        c.tags["product_part"] = " Fire  Deck"
    lib[0].tags["product_part"] = "fire deck"
    fit, why = _cfit("comparison", lib)
    assert fit["product_parts"] == 1 and "distinct product parts" in why
    lib[1].tags["product_part"] = "ice deck"
    assert _cfit("comparison", lib)[1] is None
    assert _cfit("demo_howto", _lib(3))[1] is None and "usage" in _cfit("demo_howto", _lib(1))[1]


def test_inventory_lists_every_concept_whatever_the_goal():
    inv = cpt.inventory(_lib(8), MIN_RS)
    assert set(inv) == set(TCFG.get("concepts"))
    assert inv["testimonial"]["supported"] is False and "speech" in inv["testimonial"]["why_not"]
    assert inv["hype_montage"]["pacing"] == ["montage"] and inv["hype_montage"]["goals"] == ["sharing", "awareness"]
    assert inv["demo_howto"]["supported"] and inv["demo_howto"]["why_not"] is None


def test_concept_stage_shows_the_concepts_own_pacing():
    o = cpt.build_options("sharing", 15, _lib(10), None, has_voiceover=True)
    assert o.concepts["hype_montage"]["pacing"] == ["montage"]
    assert any("its own pacing: montage" in line for line in cpt.concept_prompt(o))


def test_speech_flag_from_analysis():
    assert speech_of(NS(analysis_meta={"speech": {"has_speech": True, "speech_share": 0.6}})) is True
    assert speech_of(NS(analysis_meta={"speech": {"has_speech": False, "speech_share": 0.05}})) is False
    assert speech_of(NS(analysis_meta={"speech": {"speech_share": 0.6}})) is None  # no flag: unknown
    assert speech_of(NS(analysis_meta=None)) is None


# ----------------------------------------------------------------------------- candidate filters
def test_role_filter_predicates():
    assert role_filter_ok(None, [], None)
    assert role_filter_ok({"hook_types_any": ["product_first"]}, ["product_first"], None)
    assert not role_filter_ok({"hook_types_any": ["product_first"]}, ["surprise"], None)
    assert not role_filter_ok({"hook_types_none": ["product_first"]}, ["product_first"], None)
    assert role_filter_ok({"speech": True}, [], True) and not role_filter_ok({"speech": True}, [], None)
    flt = {"max_static_share": 0.3}
    assert role_filter_ok(flt, [], None)  # no window measure: not checked
    assert not role_filter_ok(flt, [], None, {"static_share": 0.5})
    assert role_filter_ok(flt, [], None, {"static_share": 0.2})
    assert part_key({"product_part": "  Fire   DECK "}) == "fire deck" and part_key({}) is None


def test_speech_roles_offer_only_speech_clips_or_keep_the_list_with_a_note():
    t = tpl.from_goal("conversion", "talk", 20, concept="testimonial")
    lib = _lib(len(t.slots) + 6)
    for c in lib[:3]:
        c.speech = True
    cands, notes = candidate_lists(t, lib, SEL)
    for i, s in enumerate(t.slots):
        if s.role in ("hook", "usage"):
            assert cands[i] and all(c.speech for c in cands[i]), (i, s.role)
    assert any("do not fit the concept's hook" in n and "(concept_rules)" in n for n in notes)
    plain = _lib(len(t.slots) + 6)
    cands, notes = candidate_lists(t, plain, SEL)
    assert all(cands) and any("no candidate fits the concept's hook" in n and "stay offered" in n for n in notes)


def test_montage_drops_still_windows_when_measured():
    t = tpl.from_goal("sharing", "montage", 15, concept="hype_montage")
    lib = _lib(len(t.slots) + 8)
    still = {c.clip_id for c in lib[:5]}
    m = lambda cid, a, b: {"static_share": 0.8 if cid in still else 0.1, "luma_med": 0.4}  # noqa: E731
    cfg = SEL
    cands, _ = candidate_lists(t, lib, cfg, {}, m)
    for i, s in enumerate(t.slots):
        if s.role in ("usage", "climax"):
            assert not still & {c.clip_id for c in cands[i]}, (i, s.role)


def test_before_after_offers_paired_candidates_first():
    t = tpl.from_goal("conversion", "punchy", 15, concept="before_after")
    lib = _lib(12)
    for c in lib:
        c.media_id = c.clip_id  # every clip its own footage: no pairs
    lib[0].media_id = lib[11].media_id = 99
    lib[11].start, lib[11].end = 20.0, 26.0  # clip 12 is clip 1's 'after'
    lib[11].role_scores = {r: 3.0 for r in lib[11].role_scores}  # ranked last on score
    lib[0].role_scores = {r: 3.0 for r in lib[0].role_scores}
    lib[0].tags["setting"] = lib[11].tags["setting"] = "harbour"
    cands, notes = candidate_lists(t, lib, SEL)
    roles = [s.role for s in t.slots]
    assert cands[roles.index("climax")][0].clip_id == 12
    assert cands[roles.index("establishing")][0].clip_id == 1
    assert any("1 before/after pair(s)" in n for n in notes)


# ----------------------------------------------------------------------------- plan checks
def _plan(roles, concept, **texts):
    slots = [S(i, seq=i, role=r, text=texts.get(r), setting="car dashboard") for i, r in enumerate(roles)]
    for s in slots:
        s.media_id = 1
    return slots


def _rule(slots, concept, rule, angle=None):
    return [i for i in check_plan(slots, sum(s.length for s in slots), concept={"concept": concept,
                                                                                "hook_angle": angle})
            if i.rule == rule]


def test_before_after_pair_rule():
    roles = ["hook", "establishing", "feature", "climax", "closing"]
    ok = _plan(roles, "before_after")
    ok[3].in_point, ok[3].out_point = 20.0, 22.5
    assert _rule(ok, "before_after", "concept_pair") == []
    early = _plan(roles, "before_after")  # after at the same moment as the before
    got = _rule(early, "before_after", "concept_pair")
    assert len(got) == 1 and got[0].level == "advisory_retry" and got[0].slots == [1, 3]
    other = _plan(roles, "before_after")
    other[3].in_point, other[3].out_point, other[3].media_id = 20.0, 22.5, 2
    assert _rule(other, "before_after", "concept_pair")
    elsewhere = _plan(roles, "before_after")  # same footage, later, but another place
    elsewhere[3].in_point, elsewhere[3].out_point = 20.0, 22.5
    elsewhere[3].tags["setting"] = "kitchen table"
    got = _rule(elsewhere, "before_after", "concept_pair")
    assert got and "same place" in got[0].message


def test_before_after_pair_is_exempt_from_the_repetition_rules_only_between_its_two_slots():
    """Ç-98: the pair shows the same place on purpose; concept_beats.pair_exempt lists the three
    repetition rules that do not apply between those two slots; any other slot, and every other rule, still counts."""
    from app.p4_planning.rules import callback_exempt, concept_pair, pair_conflicts, with_pair
    concepts = TCFG.get("concepts")
    roles = ["hook", "establishing", "feature", "climax", "closing"]
    assert concept_pair(roles, concepts["before_after"]) == (1, 3)
    assert concept_pair(roles, concepts["demo_howto"]) is None and concept_pair(["hook", "climax"], concepts[
        "before_after"]) is None
    p = _plan(roles, "before_after")
    marked = with_pair(p, (1, 3))
    assert [s.pair_of for s in marked] == [None, 3, None, 1, None] and all(s.pair_of is None for s in p)
    pe = set(SEL.get("concept_beats")["pair_exempt"])
    assert pe == {"editor_same_place", "editor_same_screen_again", "check_near_duplicate"}
    assert callback_exempt(marked[1], marked[3], SEL) == pe
    assert callback_exempt(marked[1], marked[2], SEL) == set() == callback_exempt(marked[0], marked[3], SEL)
    # one near-duplicate group: the pair alone passes, a third slot of the group is still an error
    dup = _plan(roles, "before_after")
    for s, cid in zip(dup, (11, 12, 13, 14, 15), strict=True):
        s.clip_id = cid
    dup[3].in_point, dup[3].out_point = 20.0, 22.5
    dup[1].dup_group = dup[3].dup_group = 7
    assert _rule(dup, "before_after", "check_near_duplicate") == []
    assert _rule(dup, "hype_montage", "check_near_duplicate")  # no pair in that concept: still an error
    dup[2].dup_group = 7
    got = _rule(dup, "before_after", "check_near_duplicate")
    assert got and got[0].slots == [1, 2, 3]
    # the candidate filter: the same pair, unmarked, conflicts; marked, the listed rules are exempt
    a, b = dup[1], dup[3]
    a.dup_group = b.dup_group = 7
    assert "check_near_duplicate" in pair_conflicts(a, b, SEL)
    ma, mb = with_pair([a, b], (1, 3))
    assert "check_near_duplicate" not in pair_conflicts(ma, mb, SEL)


def test_demo_steps_keep_the_footage_order():
    roles = ["hook", "feature", "usage", "climax", "closing"]
    p = _plan(roles, "demo_howto")
    for s, t0 in zip(p[1:4], (5.0, 12.0, 30.0), strict=True):
        s.in_point, s.out_point = t0, t0 + 2.5
    assert _rule(p, "demo_howto", "concept_steps") == []
    p[2].in_point, p[2].out_point = 1.0, 3.5  # step 2 happens before step 1
    got = _rule(p, "demo_howto", "concept_steps")
    assert got and got[0].slots == [1, 2] and "step 2 happens earlier" in got[0].message
    p[2].media_id = 7  # other footage: no order to keep
    assert _rule(p, "demo_howto", "concept_steps") == []


def test_comparison_options_differ():
    roles = ["hook", "feature", "usage", "climax", "closing"]
    p = _plan(roles, "comparison")
    assert _rule(p, "comparison", "concept_options") == []
    p[2].tags["product_part"] = "PART 1 "
    got = _rule(p, "comparison", "concept_options")
    assert got and got[0].slots == [1, 2]


def test_role_filter_and_text_roles_on_the_plan():
    roles = ["hook", "establishing", "usage", "climax", "closing"]
    p = _plan(roles, "testimonial")
    p[0].speech, p[2].speech = True, None
    got = _rule(p, "testimonial", "concept_role")
    assert [i.slots for i in got] == [[2]]
    hype = _plan(["hook", "usage", "climax", "closing"], "hype_montage", hook="Can you keep up?", usage="Big move")
    got = _rule(hype, "hype_montage", "concept_text_roles")
    assert got and got[0].level == "warning" and got[0].slots == [1]
    quiet = _plan(["hook", "usage", "climax", "closing"], "hype_montage", hook="Can you keep up?")
    assert _rule(quiet, "hype_montage", "concept_beat_text") == []  # montage beats need no headline


@pytest.mark.parametrize("angle,good,bad", [
    ("quote", "“It changed my mornings”", "It changed my mornings"),
    ("transformation", "From empty map to empire", "Build your empire today"),
    ("howto", "How to win in 3 steps", "Win the game today"),
    ("versus", "Fire deck or ice deck?", "Fire deck is strong"),
    ("reveal", "Wait for it…", "The new deck is strong"),
])
def test_new_hook_angles(angle, good, bad):
    hook = S(0, seq=0, role="hook", text=good)
    rest = [S(1, seq=1, role="closing")]
    assert _rule([hook, *rest], "testimonial", "hook_angle", angle) == []
    hook.on_screen_text = bad
    assert _rule([hook, *rest], "testimonial", "hook_angle", angle)


def test_the_selection_prompt_names_the_concepts_code_rules():
    from app.p4_planning.selection import EditContext, concept_lines
    for k, want in (("hype_montage", "headlines only on hook, closing"),
                     ("before_after", "same footage"), ("demo_howto", "order they happen"),
                     ("comparison", "different product parts"), ("testimonial", "speaker's own words")):
        t = tpl.from_goal(TCFG.get("concepts")[k]["goals"][0], (TCFG.get("concepts")[k].get("pacing_variants")
                          or tpl.pacing_options(TCFG.get("concepts")[k]["goals"][0]))[0], 20, concept=k)
        ec = EditContext(catalog=None, goal="x", profile=None, concept={"concept": k, "hook_angle": None},
                         concept_def=TCFG.get("concepts")[k])
        assert any(want in line for line in concept_lines(t, ec)), k


def test_an_angle_without_spoken_patterns_sets_no_hook_line_rule():
    from app.p4_planning.audio.script import voice_rules
    assert voice_rules({"hook_angle": "quote"})["angle"] is None
    assert voice_rules({"hook_angle": "versus"})["angle"] == "versus"



# ----------------------------------------------------------------------------- any product
def test_concepts_speak_of_any_product():
    import json
    concepts = TCFG.get("concepts")
    assert "player" not in json.dumps(concepts)
    assert "conversion" in concepts["three_reasons"]["goals"] and "conversion" in concepts["product_reveal"]["goals"]
    assert "unboxing" in concepts["product_reveal"]["label"].lower()
    angles = SEL.get("hook_angles")["angles"]
    assert "player" not in angles["problem"]["label"] and "player" not in angles["pov"]["hint"]
    vo = open("/app/config/instructions/audio_plan_voiceover_slots.md", encoding="utf-8").read()
    body = vo.split("---", 2)[2]
    assert "the user's experience" in body and "plain description of the product" in body
    num = lambda v: tuple(map(int, v.split(".")))  # noqa: E731 - "2.10" is after "2.4"
    assert num(TCFG.version) >= (2, 4) and num(SEL.version) >= (1, 36)


def test_problem_solution_needs_footage_that_shows_a_difficulty():
    lib = _lib(6)
    for c in lib:
        c.hook_yes = ["curiosity_gap", "surprise"]  # hook types that show no problem
    fit, why = _cfit("problem_solution", lib)
    assert fit["hook_clips"] == 0 and why
    lib[2].hook_yes = ["near_miss"]
    assert _cfit("problem_solution", lib)[1] is None


@pytest.mark.parametrize("angle,text", [
    ("howto", "Nasıl takılır?"), ("howto", "3 saniyede kurulum"), ("howto", "Install it in 3 seconds"),
    ("versus", "Dikey mi yatay mı?"), ("versus", "Dikey yoksa yatay"), ("versus", "Portrait or landscape?"),
    ("reveal", "Kutudan ne çıktı"), ("reveal", "What's inside"), ("transformation", "Önce dağınık, sonra düzenli"),
    ("list", "3 özellik"), ("problem", "Telefon düşüyor mu?"),
])
def test_turkish_and_physical_product_hooks(angle, text):
    pats = SEL.get("hook_angles")["angles"][angle]["any"]
    assert any(re.search(p, text, re.IGNORECASE) for p in pats), (angle, text)


def test_turkish_numbered_headlines_pass():
    p = _plan(["hook", "feature", "usage", "climax", "closing"], "demo_howto", hook="Nasıl takılır?",
              feature="Birinci: Torpidoya tak", usage="İkinci: Telefonu yerleştir", climax="Üçüncü: Çevir ve sür")
    for s, n in zip(p[1:4], (1, 2, 3), strict=True):
        s.number = n
        s.beat = "step"
    assert _rule(p, "demo_howto", "concept_numbered") == []


def test_a_named_concept_the_library_cannot_fill_is_refused(monkeypatch):
    """A concept named in the request must pass the inventory check; skipping it ended in a hook error no edit could
    fix. Such a request is refused with the reason (422)."""
    from app.p4_planning import service as svc

    lib = _lib(6)
    for c in lib:
        c.hook_yes = ["product_first"]
    monkeypatch.setattr(svc, "library_clips", lambda db, pid: lib)
    monkeypatch.setattr(svc, "profile_template", lambda db, brief: None)
    brief = NS(goal="conversion", project_id=4, voiceover={"lang": "tr"})
    with pytest.raises(svc.PlanningError, match="do not support concept 'product_reveal'.*fit its filter"):
        svc.check_plan_request(None, brief, None, None, "product_reveal")
    lib[0].hook_yes = ["curiosity_gap"]
    assert svc.check_plan_request(None, brief, None, None, "product_reveal") == {"concept": "product_reveal"}


def test_demo_howto_ends_on_a_callback_of_its_first_usage_slot():
    """After the steps every later
    slot shows the product in use; the last closing slot repeats the first usage slot's clip (a recorded callback,
    selection.json concept_beats.callback_exempt), so five in-use clips fill the six slots."""
    roles = ["hook", "hook", "feature", "feature", "feature", "usage", "usage", "usage", "climax", "closing", "closing"]
    slots = [tpl.SlotSpec(sequence_index=0, role=r, order_index=0, duration=1.5, min_sec=1.0, max_sec=2.0)
             for r in roles]
    out = tpl.with_beats(slots, tpl.concept_def("demo_howto"))
    assert [s.callback_of for s in out] == [None] * 10 + [5]
    assert out[5].rank_role == "usage" and [s.number for s in out[2:5]] == [1, 2, 3]
    assert out[-1].callback_distinct  # only_when_short
    assert tpl.with_beats(slots, tpl.concept_def("three_reasons"))[-1].callback_of is None


def _in_use(i, start=0.0, end=8.0, score=3.5):
    from app.p4_planning.selection import ClipInfo

    return ClipInfo(i, i, 1, start, end, "a hand shakes the phone mounted in the holder", {"phone_mounted": "yes"},
                    {r: score for r in ("hook", "feature", "usage", "climax", "closing")}, {}, None, None)


def test_the_callback_stays_only_when_fresh_clips_are_short():
    """Ç-58 (a): with enough in-use clips for the slots from the first usage slot on, the callback
    is dropped; with one too few it stays (here five for six)."""
    from app.p4_planning.selection import callback_if_short

    roles = ["hook", "hook", "feature", "feature", "feature", "usage", "usage", "usage", "climax", "closing", "closing"]
    slots = tpl.with_beats([tpl.SlotSpec(sequence_index=0, role=r, order_index=0, duration=1.5, min_sec=1.0,
                                         max_sec=2.0) for r in roles], tpl.concept_def("demo_howto"))
    t = tpl.Template(source="goal:conversion/concept:demo_howto", roles=roles, slots=slots, target_sec=20.0, notes=[])
    sel = load_settings("selection")
    assert callback_if_short(t, [_in_use(i) for i in range(5)], sel).slots[-1].callback_of == 5
    assert callback_if_short(t, [_in_use(i) for i in range(5)] + [_in_use(9, score=2.0)], sel).slots[-1].callback_of \
        == 5  # a clip under the minimum role score is not fresh
    assert callback_if_short(t, [_in_use(i) for i in range(6)], sel).slots[-1].callback_of is None


def test_a_callback_shows_another_part_of_its_clip():
    """Ç-58 (a): the callback of the same clip takes a window that does not overlap its source slot's; an overlap
    left by an edit is the callback_window error."""
    from dataclasses import replace

    from app.p4_planning.selection import distinct_window

    spec = tpl.SlotSpec(sequence_index=4, role="closing", order_index=1, duration=3.5, min_sec=2.0, max_sec=4.0,
                        callback_of=5, callback_distinct=True)
    c = _in_use(433, 456.3, 464.0)
    src = NS(clip_id=433, in_point=457.0, out_point=458.8)
    x = distinct_window(spec, c, 457.5, src)
    assert x >= 458.8 - 1e-6 and x + 3.5 <= 464.0 + 1e-6
    assert distinct_window(replace(spec, callback_distinct=False), c, 457.5, src) == 457.5
    from app.p4_planning.rules import PlannedSlot

    def ps(i, a, b, cb=None):
        return PlannedSlot(index=i, sequence_index=i, role="closing" if cb is not None else "usage", clip_id=433,
                           shot_id=1, clip_start=456.3, clip_end=464.0, in_point=a, out_point=b, min_sec=1.0,
                           max_sec=4.0, role_score=3.5, tags={}, valence=None, dominant_emotion=None, callback_of=cb,
                           callback_distinct=cb is not None)
    rules = [i.rule for i in check_plan([ps(0, 457.0, 458.8), ps(1, 458.0, 461.5, cb=0)], 5.3)]
    assert "callback_window" in rules and "check_clip_twice" not in rules
    assert "callback_window" not in [i.rule for i in check_plan([ps(0, 457.0, 458.8), ps(1, 459.0, 462.5, cb=0)], 5.5)]
