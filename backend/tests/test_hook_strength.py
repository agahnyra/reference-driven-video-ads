"""selection.json hook_strength: in a real library every hook candidate scored 3.08, so the opening order fell
back to clip id. A deterministic tie-breaker only: the
opening slot's exact role-score ties are ordered by the measured stop-the-scroll strength (motion in the first 0.5 s,
in-point contrast, saturation); the T3.4 role scores are unchanged and the order is kept as slot evidence (R8).
variant_payoff_window: a payoff_first hook variant opens on another gated window of the callback clip, or keeps the
parent's window with a warning."""
from types import SimpleNamespace as NS

from app.core.rules import load_settings
from app.p4_planning.selection import ClipInfo, candidate_lists, hook_strength, hook_ties
from app.p4_planning.template import from_channel, from_goal, pacing_options
from app.p4_planning.variants import new_openings, payoff_window, window_slot
from tests.test_hook_variety import _c
from tests.test_weak_window import MOVING, _cfg

SEL = load_settings("selection")
HS = SEL.get("hook_strength")


def test_hook_strength_weights_sum_to_one_and_each_has_a_ref():
    assert abs(sum(HS["weights"].values()) - 1.0) < 1e-9
    assert set(HS["weights"]) == set(HS["refs"])


def _moving(cid, samples, fps=4.0, t0=0.0, start=0.0, end=8.0) -> ClipInfo:
    c = _c(cid, start=start, end=end)
    c.motion, c.motion_fps, c.motion_t0 = samples, fps, t0
    return c


def test_golden_strength():
    """Samples at 0.25 s steps; the window 0.25-0.75 s holds samples 1-3 (mean 10, capped at ref 5 → 1.0):
    0.5 x 1 + 0.25 x (0.1 / 0.2) + 0.25 x min(1, 0.6 / 0.5) = 0.875."""
    c = _moving(1, [0.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0])
    h = hook_strength(c, 0.25, {"contrast_head": 0.1, "sat_med": 0.6}, HS)
    assert h == {"score": 0.875, "motion": 10.0, "contrast": 0.1, "saturation": 0.6}
    # samples count from the clip's start + motion_t0: at 1.25 s the window holds samples 5-6 (0) of this clip,
    # samples 1-3 of the same profile on a clip that starts at 1.0 s, or at 0.0 s with motion_t0 1.0
    assert hook_strength(c, 1.25, None, HS) == {"score": 0.0, "motion": 0.0}
    assert hook_strength(_moving(1, c.motion, start=1.0), 1.25, None, HS)["score"] == 0.5
    assert hook_strength(_moving(1, c.motion, t0=1.0), 1.25, None, HS)["score"] == 0.5


def test_missing_parts_count_zero():
    assert hook_strength(_c(1), 0.0, None, HS) == {"score": 0.0}
    assert hook_strength(_c(1), 0.0, {"sat_med": 0.25}, HS) == {"score": 0.125, "saturation": 0.25}


def _strength_measure(sat: dict[int, float]):
    return lambda cid, a, b: {**MOVING, "sat_med": sat.get(cid, 0.4)}


def test_ties_follow_strength_and_other_orders_stay():
    t = from_channel("instagram_reels", 15)
    top = _c(9, score=6.0)
    tied = [_c(i, media=i, score=5.0) for i in (30, 31, 32)]
    low = _c(40, media=40, score=4.0)
    ranked = [[top, *tied, low]]
    notes = hook_ties(t, ranked, _cfg(), {}, _strength_measure({30: 0.2, 31: 0.5, 32: 0.35}))
    assert [c.clip_id for c in ranked[0]] == [9, 31, 32, 30, 40]
    assert all(c.role_scores["hook"] == 5.0 for c in tied)  # T3.4 scores unchanged
    assert top.hook_strength is None and low.hook_strength is None  # only ties are measured
    assert tied[1].hook_strength["saturation"] == 0.5
    assert len(notes) == 1 and notes[0].startswith("slot 1: role-score ties ordered by measured hook strength")
    assert "5: 31 (0.44), 32 (0.36), 30 (0.29)" in notes[0]


def test_equal_strength_falls_back_to_clip_id():
    t = from_channel("instagram_reels", 15)
    ranked = [[_c(i, media=i) for i in (33, 31, 32)]]
    hook_ties(t, ranked, _cfg(), {}, lambda cid, a, b: MOVING)
    assert [c.clip_id for c in ranked[0]] == [31, 32, 33]


def test_no_ties_no_measure_or_a_pinned_opening_change_nothing():
    t = from_channel("instagram_reels", 15)
    m = _strength_measure({31: 0.9})
    ranked = [[_c(30, score=6.0), _c(31, media=2, score=5.0)]]
    assert hook_ties(t, ranked, _cfg(), {}, m) == [] and [c.clip_id for c in ranked[0]] == [30, 31]
    tied = [[_c(30), _c(31, media=2)]]
    assert hook_ties(t, tied, _cfg(), {}, None) == []
    assert hook_ties(t, tied, _cfg(), {0: tied[0][0]}, m) == [] and [c.clip_id for c in tied[0]] == [30, 31]
    cfg = _cfg()
    del cfg.items["hook_strength"]
    assert hook_ties(t, tied, cfg, {}, m) == [] and [c.clip_id for c in tied[0]] == [30, 31]


def test_candidate_lists_offer_the_strongest_tie_first_with_the_evidence():
    t = from_channel("instagram_reels", 15)
    clips = [_c(i, media=i, score=5.0) for i in range(30, 45)]
    cands, notes = candidate_lists(t, clips, _cfg(), {}, _strength_measure({42: 0.6, 37: 0.45}))
    assert [c.clip_id for c in cands[0][:2]] == [42, 37]
    assert cands[0][0].hook_strength["score"] > cands[0][1].hook_strength["score"]
    assert any(n.startswith("slot 1: role-score ties ordered by measured hook strength") for n in notes)


def _payoff():
    goal = "sharing"
    t = from_goal(goal, pacing_options(goal)[0], 20, concept="payoff_first")
    cb = next(i for i, s in enumerate(t.slots) if s.callback_of == 0)
    return t, cb


def _body(t, cb, win):
    return [NS(in_point=win[0], out_point=win[1]) if j in (0, cb) else NS(in_point=0.0, out_point=0.0)
            for j in range(len(t.slots))]


def test_a_payoff_first_variant_opens_on_another_window_of_the_callback_clip():
    t, cb = _payoff()
    dur = t.slots[0].duration
    c = _c(159, start=0.0, end=12.0)
    parent = (1.0, round(1.0 + dur, 3))
    sat = lambda cid, a, b: {**MOVING, "sat_med": 0.5 if a >= 8.0 else 0.4}  # noqa: E731
    win, note = payoff_window(t, c, _body(t, cb, parent), SEL, sat)
    assert win is not None and win[0] >= 8.0 and abs((win[1] - win[0]) - dur) < 1e-3
    assert win[0] >= parent[1] - 1e-6  # no overlap with the parent's opening and climax
    assert note.startswith(f"payoff_first: opens on another window of the callback clip 159, {win[0]:.2f}")
    ps = window_slot(t.slots[0], c, win, sat)
    assert (ps.in_point, ps.out_point, ps.clip_id, ps.measure["sat_med"]) == (win[0], win[1], 159, 0.5)


def test_without_a_gated_window_the_variant_keeps_the_parents_with_a_warning(caplog):
    t, cb = _payoff()
    dur = t.slots[0].duration
    short = _c(159, start=0.0, end=round(dur + 0.5, 3))  # no room for a second window
    win, note = payoff_window(t, short, _body(t, cb, (0.0, dur)), SEL, lambda cid, a, b: MOVING)
    assert win is None and "keeps the parent's window" in note
    assert "no other gated window of clip 159" in caplog.text
    long = _c(159, start=0.0, end=12.0)
    dark = lambda cid, a, b: {**MOVING, "luma_med": 0.3 if a < 1.0 else 0.1}  # noqa: E731
    win, note = payoff_window(t, long, _body(t, cb, (0.0, dur)), SEL, dark)  # every other window is dark
    assert win is None and "passes the opening gates" in note


def test_other_concepts_and_the_rule_off_are_untouched():
    t = from_channel("instagram_reels", 15)
    c = _c(159, end=12.0)
    assert payoff_window(t, c, _body(t, 99, (0.0, 2.0)), SEL, lambda *a: MOVING) == (None, None)
    tp, cb = _payoff()
    cfg = _cfg()
    cfg.items["hook_strength"]["value"]["variant_payoff_window"] = False
    assert payoff_window(tp, c, _body(tp, cb, (0.0, 2.0)), cfg, lambda *a: MOVING) == (None, None)
    # new_openings leaves the payoff_first clip as it is: the window, not the clip, changes
    from app.p4_planning.selection import Opening
    assert new_openings(tp, [c], [Opening(132, 159, 1, 0.0, 2.0)], SEL) == ([c], None)
