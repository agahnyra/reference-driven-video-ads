"""The climax shows a payoff, and a tooltip named in the observed description makes a clip a UI panel.

weak_window action_roles demote a camera move without a product action in the climax."""
from app.core.rules import load_settings
from app.p4_planning.rules import is_ui_panel, no_action_reason
from app.p4_planning.selection import candidate_lists
from app.p4_planning.template import from_goal
from tests.test_weak_window import MOVING, _cfg, _clip, ww

SEL = load_settings("selection")
# observed camera tags and cue_performance answers of real climax candidates (CLIP.tags / indicator_responses)
CLIMAX = {177: ("zoom_in", "no"), 174: ("zoom_out", "no"), 184: ("zoom_in", "no"), 292: ("zoom_in", "no"),
          228: ("static", "yes"), 215: ("static", "yes"), 259: ("static", "yes"), 286: ("static", "yes"),
          261: ("tracking", "yes"), 256: ("pan", "yes")}


def test_camera_moves_are_not_a_payoff():
    weak = {cid for cid, (cam, perf) in CLIMAX.items()
            if no_action_reason({"camera": cam}, {"cue_performance": perf}, ww())}
    assert weak == {174, 177, 184, 292}


def test_a_camera_move_with_the_top_score_leaves_the_climax_candidates():
    """A zoom onto a still landscape with the top score leaves the climax candidates."""
    t = from_goal("awareness", "steady", 20, concept="three_reasons")
    clim = [i for i, s in enumerate(t.slots) if s.role == "climax"]
    assert clim

    def clip(cid, score):
        cam, perf = CLIMAX[cid]
        c = _clip(cid, {"product_part": "hexagonal game board", "setting": f"place {cid}", "camera": cam})
        c.indicators = {"cue_performance": perf}
        c.role_scores = {r: score for r in c.role_scores}
        return c
    clips = [clip(177, 5.0)] + [clip(cid, 4.0) for cid in (228, 215, 259, 286, 261, 256)] + [
        _clip(i) for i in range(30, 45)]
    cands, notes = candidate_lists(t, clips, _cfg(), {}, lambda cid, a, b: MOVING)
    for i in clim:
        assert 177 not in [c.clip_id for c in cands[i]]
    assert any("(climax): clip 177 camera move without a product action" in n for n in notes)


def test_a_tooltip_in_the_description_is_a_panel():
    ui, ml = SEL.get("ui_panel"), SEL.get("measure_labels")
    board_tags = {"product_part": "hex grid gameplay", "setting": "green hex tiles"}
    tooltip_text = ("A new game starts on a green hexagonal grid with a character, cards appear at the bottom, and a "
                    "tile tooltip is displayed.")
    assert not is_ui_panel(board_tags, MOVING, ui, ml)
    assert is_ui_panel(board_tags, MOVING, ui, ml, tooltip_text)
    assert is_ui_panel({"product_part": "hex grid and tooltip", "setting": "3D fantasy game board"}, MOVING, ui, ml)
    assert not is_ui_panel(board_tags, MOVING, ui, ml, "A character moves across the hex tiles.")


def test_payoff_breaks_role_score_ties_in_the_climax():
    """Most library clips share the climax score 3.14; the payoff indicators, not the clip id, break the tie."""
    from app.p4_planning.selection import ranked_for
    t = from_goal("awareness", "steady", 20, concept="three_reasons")
    spec = next(s for s in t.slots if s.role == "climax")
    feat = next(s for s in t.slots if s.role == "feature")

    def clip(cid, perf, surprise, peak):
        c = _clip(cid)
        c.role_scores = {r: 3.14 for r in c.role_scores}
        c.indicators = {"cue_performance": perf, "surprise": surprise}
        c.motion_peak = [0.5, peak]
        return c
    clips = [clip(150, "no", "no", 9.0), clip(151, "yes", "no", 2.0), clip(152, "yes", "yes", 1.0),
             clip(153, "yes", "no", 4.0)]
    assert [c.clip_id for c in ranked_for(spec, clips, SEL)] == [152, 153, 151, 150]
    assert [c.clip_id for c in ranked_for(feat, clips, SEL)] == [150, 151, 152, 153]  # other roles: unchanged
    assert SEL.get("payoff_rank") == {"roles": ["climax"], "indicators": ["cue_performance", "surprise"]}


# ----------------------------------------------------------------------------- closing action and crisp openings
def test_a_fogged_hook_opening_is_soft():
    """A hook opening on a far shot under distance fog is soft (PQ-1).

    The plain hazy-ratio test passes it because the rest of the window is fogged too."""
    from app.p4_planning.rules import weak_window_reasons
    fog = {**MOVING, "contrast_head": 0.1058, "contrast_rest": 0.1258}
    assert weak_window_reasons(fog, ww()) == []
    assert weak_window_reasons(fog, ww(), crisp=True) == ["soft opening (in-point contrast 0.106 < 0.125)"]
    crisp = {**MOVING, "contrast_head": 0.1355, "contrast_rest": 0.1344}  # a crisp hook
    assert weak_window_reasons(crisp, ww(), crisp=True) == []


def _stats(raw, in_p, visible, local=None):
    from app.p4_planning.rules import closing_kwargs, closing_stats
    return closing_stats(raw, 10.0, 0.0, in_p, visible, SEL.get("measure_labels")["static_max"], 0.125, local,
                         **closing_kwargs(SEL.get("closing_action")))


def test_pairs_that_reach_the_end_card_do_not_count():
    """A closing clip at 0.2 s with 0.9 s visible: the motion pairs (lag 0.25 s) at 0.925 and 1.025 s reach
    the end card. Consecutive frames show 0.7 s of stillness before it."""
    raw = [0.12, 0.13, 0.13, 0.12, 0.06, 0.04, 0.04, 0.04, 1.31, 6.04, 6.0, 5.0, 4.0]
    st = _stats(raw, 0.2, 0.9)
    assert st["still_tail_sec"] >= 0.4
    from app.p4_planning.rules import closing_ok
    assert not closing_ok(st, SEL.get("closing_action"), SEL.get("measure_labels")["static_max"])


def test_a_camera_move_as_strong_as_the_action_is_the_peak():
    """A camera move at about 0.8 s measures 14.9 against 16.7 for the card effect at 2.1 s.

    On the render crop the camera move is the larger, so it is the peak, 1.1 s before the end card."""
    ts = [0.125 + 0.1 * i for i in range(40)]
    raw = [14.9 if abs(t - 0.825) < 0.06 else 16.7 if abs(t - 2.125) < 0.06 else 0.8 for t in ts]
    local = [4.7 if abs(t - 0.825) < 0.06 else 5.1 if abs(t - 2.125) < 0.06 else 0.6 for t in ts]
    st = _stats(raw, 0.0, 2.293, local)
    assert st["peak_before_end_sec"] > 1.0  # the earliest near-max peak, 0.825 s: 1.47 s before the end card
    calm = [0.8 if abs(t - 0.825) < 0.06 else x for t, x in zip(ts, raw, strict=True)]
    calm_local = [0.6 if abs(t - 0.825) < 0.06 else x for t, x in zip(ts, local, strict=True)]
    # the peak's lag pair is read at its earlier frame (midpoint - t0, as QA reads it)
    assert _stats(calm, 0.0, 2.293, calm_local)["peak_before_end_sec"] == round(2.293 - (2.125 - 0.125), 3)
