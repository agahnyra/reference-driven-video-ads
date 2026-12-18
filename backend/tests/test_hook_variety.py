"""selection.json hook_variety: within a set of plans built together no two open on the same clip or overlapping
footage; a hook variant opens on another clip than its parent where a legal one exists."""
import pytest

from app.core.rules import load_settings
from app.p4_planning import service as svc
from app.p4_planning.selection import Opening, candidate_lists, opens_like
from app.p4_planning.template import from_channel, from_goal, pacing_options
from app.p4_planning.variants import new_openings
from tests.test_weak_window import MOVING, _cfg, _clip

SEL = load_settings("selection")


def _c(cid, media=1, start=0.0, end=8.0, score=5.0):
    c = _clip(cid)
    c.media_id, c.start, c.end = media, start, end
    c.role_scores = {r: score for r in c.role_scores}
    return c


def test_opens_like():
    o = Opening(plan_id=127, clip_id=159, media_id=7, start=1.5, end=4.0)
    assert opens_like(_c(159, media=7), o)  # the same clip, any window
    assert opens_like(_c(300, media=7, start=3.0, end=6.0), o)  # another clip over the same footage
    assert not opens_like(_c(300, media=7, start=3.0, end=6.0), o, overlap=False)
    assert not opens_like(_c(301, media=7, start=4.0, end=9.0), o)  # touching, not overlapping
    assert not opens_like(_c(302, media=8, start=1.5, end=4.0), o)  # other footage


def test_the_opening_slot_avoids_the_other_plans_of_the_set():
    t = from_channel("instagram_reels", 15)
    clips = [_c(159, score=9.0)] + [_c(i, media=i, score=5.0 - i / 100) for i in range(30, 45)]
    o = [Opening(127, 159, 1, 1.5, 4.0)]
    cands, notes = candidate_lists(t, clips, _cfg(), {}, lambda cid, a, b: MOVING, openings=o)
    assert 159 not in [c.clip_id for c in cands[0]]
    assert "slot 1: not offered, already opening another plan of the set: clip 159 (plan 127) (hook_variety)" in notes
    assert any(159 in [c.clip_id for c in cs] for cs in cands[1:])  # the body may still use it
    plain, _ = candidate_lists(t, clips, _cfg(), {}, lambda cid, a, b: MOVING)
    assert plain[0][0].clip_id == 159


def test_no_set_or_no_rule_changes_nothing():
    t = from_channel("instagram_reels", 15)
    clips = [_c(159, score=9.0)] + [_c(i, media=i) for i in range(30, 45)]
    cfg = _cfg()
    del cfg.items["hook_variety"]
    cands, _ = candidate_lists(t, clips, cfg, {}, lambda cid, a, b: MOVING, openings=[Opening(127, 159, 1, 0, 2)])
    assert cands[0][0].clip_id == 159


def test_a_pinned_intro_is_exempt_and_an_empty_slot_keeps_its_list():
    from app.p4_planning.selection import hook_variety
    a, b = _c(159), _c(160, media=2)
    o = [Opening(127, 159, 1, 0, 2), Opening(128, 160, 2, 0, 2)]
    ranked = [[a, b]]
    notes = hook_variety(ranked, o, _cfg(), {})
    assert ranked == [[a, b]] and "they stay offered (hook_variety)" in notes[0]
    ranked = [[a, b]]
    assert hook_variety(ranked, o, _cfg(), {0: a}) == [] and ranked == [[a, b]]


def test_payoff_first_opens_on_another_climax_clip_and_its_callback_follows():
    goal = "sharing"
    t = from_goal(goal, pacing_options(goal)[0], 20, concept="payoff_first")
    cb = next(i for i, s in enumerate(t.slots) if s.callback_of == 0)
    clips = [_c(159, score=9.0)] + [_c(i, media=i, score=5.0 - i / 100) for i in range(30, 50)]
    cands, _ = candidate_lists(t, clips, _cfg(), {}, lambda cid, a, b: MOVING, openings=[Opening(127, 159, 1, 0, 2)])
    assert 159 not in [c.clip_id for c in cands[0]]
    assert [c.clip_id for c in cands[cb]] == [c.clip_id for c in cands[0]]


def test_a_variant_prefers_a_new_opening():
    t = from_channel("instagram_reels", 15)
    parent = Opening(129, 159, 1, 1.5, 3.2)
    cands = [_c(159), _c(268, media=3), _c(156, media=4)]
    got, note = new_openings(t, cands, [parent], SEL)
    assert [c.clip_id for c in got] == [268, 156] and "clips [159]" in note
    got, note = new_openings(t, [_c(159)], [parent], SEL)  # no other legal candidate: the parent's clip stays
    assert [c.clip_id for c in got] == [159] and "no other legal hook candidate" in note
    assert new_openings(t, cands, [], SEL) == (cands, None)


def test_a_payoff_first_variant_keeps_the_callback_clip():
    """The clip stays; its window changes (hook_strength.variant_payoff_window, test_hook_strength)."""
    goal = "sharing"
    t = from_goal(goal, pacing_options(goal)[0], 20, concept="payoff_first")
    got, note = new_openings(t, [_c(159)], [Opening(132, 159, 1, 3.5, 6.0)], SEL)
    assert [c.clip_id for c in got] == [159] and note is None


def test_the_request_label():
    assert svc.check_plan_request(None, None, None, None, hook_set=" v7f ") == {"hook_set": "v7f"}
    for bad in ("", "  ", "x" * 65):
        with pytest.raises(svc.PlanningError):
            svc.check_plan_request(None, None, None, None, hook_set=bad)
    assert svc.hook_set_of({"requested": {"hook_set": "v7f"}}) == "v7f"
    assert svc.hook_set_of({"variant": {"of": 1, "hook_set": "v7f"}}) == "v7f"
    assert svc.hook_set_of({}) is None and svc.set_openings(None, 3, None) == []


def test_a_payoff_first_opening_must_pass_the_climax_gates():
    """The callback slot is a climax: a camera move without a product action (weak_window action_roles) is weak there,
    so it is weak as the opening too (in a dry run, with the better hooks taken, a zoom clip opened)."""
    from app.p4_planning.selection import callback_weak
    goal = "sharing"
    t = from_goal(goal, pacing_options(goal)[0], 20, concept="payoff_first")
    cb = next(i for i, s in enumerate(t.slots) if s.callback_of == 0)
    a, b, z = _c(159), _c(160, media=2), _c(292, media=3)
    ranked = [[] for _ in t.slots]
    ranked[0] = [z, a, b]
    ranked[cb] = [z, a, b]
    weak = [set() for _ in t.slots]
    weak[cb] = {292}
    callback_weak(t, {}, ranked, weak)
    assert [c.clip_id for c in ranked[0]] == [159, 160, 292] == [c.clip_id for c in ranked[cb]]
    assert weak[0] == weak[cb] == {292}
