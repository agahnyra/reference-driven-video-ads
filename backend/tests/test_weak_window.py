"""weak_window: near-still and hazy-in-point candidates are moved below the others, with the reason in the
candidate notes."""
import copy

from app.core.rules import Settings, load_settings
from app.p4_planning.editing import head_contrast, settled_still_share
from app.p4_planning.rules import weak_window_reasons
from app.p4_planning.selection import ClipInfo, candidate_lists
from app.p4_planning.template import from_channel
from app.p5_render.measure import SegmentStats

MOVING = {"motion": 1.5, "motion_head": 1.4, "luma_med": 0.3, "sat_med": 0.4, "dark_lead_sec": 0.0, "fit_9x16": 0.8,
          "static_share": 0.1, "contrast_head": 0.15, "contrast_rest": 0.15}
NEAR_STILL = {**MOVING, "motion": 1.31, "static_share": 0.714}  # one move at the cut, then still
HAZY = {**MOVING, "motion": 3.88, "static_share": 0.143, "contrast_head": 0.102, "contrast_rest": 0.132}


def ww():
    return load_settings("selection").get("weak_window")


def test_config_has_source_and_version():
    sel = load_settings("selection")
    assert tuple(map(int, sel.version.split("."))) >= (1, 22)
    item = sel.items["weak_window"]
    assert "design decision" in item["source"] and "184" in item["source"] and "177" in item["source"]
    assert set(item["value"]) == {"near_still_share_min", "near_still_exempt_roles", "lead_move_min",
                                   "head_contrast_max", "head_contrast_ratio_max", "action_roles", "camera_only",
                                   "action_indicator", "crisp_open_roles"}


def test_reasons():
    assert weak_window_reasons(MOVING, ww()) == []
    assert weak_window_reasons(None, ww()) == []
    r = weak_window_reasons(NEAR_STILL, ww())
    assert len(r) == 1 and r[0].startswith("near-still (71%")
    assert weak_window_reasons({**NEAR_STILL, "static_share": 0.6}, ww())  # 3 of 5 steps: the short window
    assert weak_window_reasons(NEAR_STILL, ww(), still=False) == []  # a role that may hold
    r = weak_window_reasons(HAZY, ww(), still=False)
    assert len(r) == 1 and r[0].startswith("hazy in-point (contrast 0.102") and "77%" in r[0]
    # low but steady contrast (a dim board all through) is not a hazy opening; nor is a clearing contrasty shot
    assert weak_window_reasons({**HAZY, "contrast_rest": 0.11}, ww()) == []
    assert weak_window_reasons({**HAZY, "contrast_head": 0.2, "contrast_rest": 0.3}, ww()) == []
    # older measurements without the contrast keys are never judged hazy
    assert weak_window_reasons({k: v for k, v in HAZY.items() if not k.startswith("contrast")}, ww()) == []


def _stats(frames, fps=4.0):
    return SegmentStats(fps=fps, luma=[0.2] * len(frames), luma_med=0.2, sat_med=0.3, motion=1.0, motion_head=1.0,
                        dark_lead_sec=0.0, energy=[[1.0]], luma_frames=frames)


def test_head_contrast_from_luma_frames():
    flat = [[0.2] * 16 for _ in range(9)]
    sharp = [[0.0 if (r + c) % 2 else 0.4 for c in range(16)] for r in range(9)]
    out = head_contrast(_stats([flat] * 4 + [sharp] * 4), 1.0)
    assert out["contrast_head"] == 0.0 and out["contrast_rest"] == 0.2
    assert head_contrast(_stats([]), 1.0) == {}
    one = head_contrast(_stats([sharp]), 1.0)  # no frame after the head: the rest is the head
    assert one["contrast_head"] == one["contrast_rest"]


def _clip(i, tags=None):
    return ClipInfo(clip_id=i, shot_id=i, media_id=1, start=0.0, end=8.0, description=f"clip {i}",
                    tags=tags or {"product_part": f"board {i}", "setting": f"place {i}"},
                    role_scores={r: 5.0 - i / 100 for r in ("hook", "establishing", "feature", "usage", "climax",
                                                            "closing")},
                    feature_scores={}, valence=None, dominant_emotion=None)


def _cfg():
    sel = load_settings("selection")
    items = copy.deepcopy(sel.items)
    items["candidates"]["value"]["legal_pairs"] = False
    return Settings(name="selection", version=sel.version, items=items)


def test_weak_candidates_move_below_the_others_with_a_note():
    t = from_channel("instagram_reels", 15)
    roles = [s.role for s in t.slots]
    feat, close = roles.index("feature"), len(roles) - 1
    panel = _clip(3, {"product_part": "market shop interface", "setting": "market screen"})
    clips = [_clip(1), _clip(2), panel] + [_clip(i) for i in range(10, 20)]
    m = {1: NEAR_STILL, 2: HAZY, 3: {**NEAR_STILL, "motion": 0.3, "static_share": 1.0}}

    def measure(cid, a, b):
        return m.get(cid, MOVING)
    cands, notes = candidate_lists(t, clips, _cfg(), {}, measure)
    ids = [c.clip_id for c in cands[feat]]
    assert 1 not in ids and 2 not in ids  # demoted below the steady ones
    assert 3 not in ids  # a UI panel is kept out of every role (ui_panel.roles)
    old = copy.deepcopy(_cfg().items)
    old["ui_panel"]["value"]["roles"] = ["hook", "climax", "closing"]  # with panels allowed in a feature
    pc, _ = candidate_lists(t, clips, Settings("selection", "x", old), {}, measure)
    assert 3 in [c.clip_id for c in pc[feat]]  # where a panel is allowed it is not judged near-still
    close_ids = [c.clip_id for c in cands[close]]
    assert 1 not in close_ids and 2 not in close_ids  # the closing shows the product in play, no haze
    feat_note = next(n for n in notes if n.startswith(f"slot {feat + 1} (feature)") and "weak_window" in n)
    assert "clip 1 near-still" in feat_note and "clip 2 hazy in-point" in feat_note
    assert any(n.startswith(f"slot {close + 1} (closing): clip 1 near-still") and "clip 2 hazy" in n for n in notes)
    items = copy.deepcopy(_cfg().items)
    items["weak_window"]["value"]["near_still_exempt_roles"] = ["closing"]
    cands, _ = candidate_lists(t, clips, Settings("selection", "x", items), {}, measure)
    assert 1 in [c.clip_id for c in cands[close]]  # an exempt role keeps a near-still clip


def test_weak_candidates_still_offered_when_too_few_others():
    t = from_channel("instagram_reels", 15)
    clips = [_clip(1), _clip(2), _clip(10)]
    m = {1: NEAR_STILL, 2: HAZY}
    cands, notes = candidate_lists(t, clips, _cfg(), {}, lambda cid, a, b: m.get(cid, MOVING))
    feat = [s.role for s in t.slots].index("feature")
    assert [c.clip_id for c in cands[feat]][0] == 10
    assert any("still offered: too few others" in n for n in notes)


def test_without_measurer_nothing_changes():
    t = from_channel("instagram_reels", 15)
    clips = [_clip(1), _clip(2)] + [_clip(i) for i in range(10, 20)]
    cands, notes = candidate_lists(t, clips, _cfg(), {}, None)
    assert cands[[s.role for s in t.slots].index("feature")][0].clip_id == 1
    assert not [n for n in notes if "weak_window" in n]


# ----------------------------------------------------------------------------- legal_lists and the weak tail
def _legal_setup(looks):
    from tests.test_legal_candidates import _ci, _measure, _tpl
    return _tpl(2), _measure(looks), _ci


def test_legal_lists_do_not_reach_into_the_weak_tail():
    """A weak candidate is offered only when no steady one is legal.

    When most steady candidates conflict with other slots, the walk must not reach into the demoted tail."""
    from app.p4_planning.selection import legal_lists
    cfg = load_settings("selection")
    tpl, measure, ci = _legal_setup({1: 0.0, 2: 3.0, 3: 50.0, 9: 100.0})
    ranked = [[ci(1)], [ci(2), ci(3), ci(9)]]  # 2 conflicts with slot 1 (same screen), 3 is legal, 9 is weak
    lists, notes = legal_lists(tpl, ranked, 5, measure, cfg, weak=[set(), {9}])
    assert [c.clip_id for c in lists[1]] == [3]
    assert not [n for n in notes if "weak_window" in n]
    lists, _ = legal_lists(tpl, ranked, 5, measure, cfg)  # without the weak sets: the weak clip is offered
    assert [c.clip_id for c in lists[1]] == [3, 9]


def test_legal_lists_offer_the_weak_tail_when_no_steady_candidate_is_legal():
    from app.p4_planning.selection import legal_lists
    cfg = load_settings("selection")
    tpl, measure, ci = _legal_setup({1: 0.0, 2: 3.0, 9: 100.0})
    lists, notes = legal_lists(tpl, [[ci(1)], [ci(2), ci(9)]], 5, measure, cfg, weak=[set(), {9}])
    assert [c.clip_id for c in lists[1]] == [9]
    assert any(n == "slot 2 (closing): no steady candidate is legal next to the others; weak candidate(s) [9] "
                    "offered (weak_window)" for n in notes)


def test_no_legal_candidate_even_with_the_weak_tail_still_plans():
    """Every candidate, weak ones included, conflicts: the unfiltered best (steady first) are offered with the note,
    and the plan checks decide (check_plan runs and reports the pair error, nothing breaks)."""
    from app.p4_planning.rules import check_plan, retry_issues
    from app.p4_planning.selection import as_planned, legal_lists
    cfg = load_settings("selection")
    tpl, measure, ci = _legal_setup({1: 0.0, 2: 3.0, 9: 5.0})
    lists, notes = legal_lists(tpl, [[ci(1)], [ci(2), ci(9)]], 5, measure, cfg, weak=[set(), {9}])
    assert [c.clip_id for c in lists[1]] == [2, 9]
    assert any("slot 2 (closing): no candidate is legal" in n for n in notes)
    assert not [n for n in notes if "weak_window" in n]
    slots = [as_planned(i, tpl.slots[i], lst[0], measure) for i, lst in enumerate(lists)]
    assert [e.rule for e in retry_issues(check_plan(slots, tpl.total))] == ["editor_same_screen"]  # 1.80: retried


# ----------------------------------------------------------------------------- the move at the cut
# measured frame steps (measure.py, 4 fps) of real placed windows
STEPS_184 = [7.05, 1.26, 0.17, 0.21]  # 3.50-4.83 s: end of a zoom, then a still character
STEPS_233 = [2.32, 2.61, 0.58, 0.31, 0.26, 0.26]  # a card highlights tiles and builds a tower
STEPS_260 = [2.9, 2.67, 0.43, 0.44]  # a card is played onto the map


def _steps(d):
    st = _stats([])
    st.diffs = d
    return st


def test_settled_still_share_leaves_out_a_leading_camera_move():
    ml = load_settings("selection").get("measure_labels")
    lead = ww()["lead_move_min"]
    assert _steps(STEPS_184).static_share(ml["static_max"]) == 0.5  # the plain still share
    assert settled_still_share(_steps(STEPS_184), ml["static_max"], lead) == {"static_share_settled": 0.667}
    assert settled_still_share(_steps(STEPS_233), ml["static_max"], lead) == {"static_share_settled": 0.5}
    assert settled_still_share(_steps(STEPS_260), ml["static_max"], lead) == {"static_share_settled": 0.5}
    assert settled_still_share(_steps([]), ml["static_max"], lead) == {}


def test_clip_184_in_the_short_window_is_near_still():
    m = {**MOVING, "motion": 2.17, "static_share": 0.5, "static_share_settled": 0.667}
    r = weak_window_reasons(m, ww())
    assert len(r) == 1 and r[0].startswith("near-still after the move at the cut (67%")
    assert weak_window_reasons({**m, "static_share_settled": 0.5}, ww()) == []  # card plays 233 / 260 stay
    assert weak_window_reasons(m, ww(), still=False) == []


# ----------------------------------------------------------------------------- closing: product in play
# observed camera tags and cue_performance answers of the real closing candidates (CLIP.tags / indicator_responses)
CLOSINGS = {174: ("zoom_out", "no"), 177: ("zoom_in", "no"), 184: ("zoom_in", "no"), 292: ("zoom_in", "no"),
            169: ("tracking", "no"), 166: ("static", "yes"), 187: ("static", "yes"), 260: ("static", "yes"),
            275: ("static", "yes")}


def test_camera_only_closings_have_no_product_action():
    from app.p4_planning.rules import no_action_reason
    weak = {cid for cid, (cam, perf) in CLOSINGS.items()
            if no_action_reason({"camera": cam}, {"cue_performance": perf}, ww())}
    assert weak == {174, 177, 184, 292}  # the good closings 169, 166, 187, 260, 275 are not flagged
    assert no_action_reason({"camera": "zoom_out"}, {"cue_performance": "no"}, ww()) == (
        "camera move without a product action (camera zoom_out, cue_performance no)")
    assert no_action_reason({"camera": "zoom_out"}, {}, ww()) is None  # not answered: not judged
    assert no_action_reason({}, {"cue_performance": "no"}, ww()) is None


def test_closing_174_moves_below_the_closings_with_product_action():
    """A real zoom-out closing at 13.5-16.5 s reads as moving when measured (45% still, contrast 0.119 vs 0.126),
    so only the observed camera tag and cue_performance 'no' catch it."""
    t = from_channel("instagram_reels", 15)
    close = len(t.slots) - 1
    m174 = {**MOVING, "static_share": 0.455, "static_share_settled": 0.455, "contrast_head": 0.1189,
            "contrast_rest": 0.1257}

    def clip(cid, score):
        cam, perf = CLOSINGS[cid]
        c = _clip(cid, {"product_part": "hexagonal game board", "setting": f"place {cid}", "camera": cam})
        c.indicators = {"cue_performance": perf}
        c.role_scores = {r: score for r in c.role_scores}
        return c
    clips = [clip(174, 5.0)] + [clip(cid, 4.0) for cid in (169, 166, 187, 260, 275)] + [
        _clip(i) for i in range(30, 40)]
    assert weak_window_reasons(m174, ww()) == []
    cands, notes = candidate_lists(t, clips, _cfg(), {}, lambda cid, a, b: m174 if cid == 174 else MOVING)
    assert 174 not in [c.clip_id for c in cands[close]]
    assert any(n.startswith(f"slot {close + 1} (closing): clip 174 camera move without a product action")
               for n in notes)
    feat = [s.role for s in t.slots].index("feature")
    assert 174 in [c.clip_id for c in cands[feat]]  # only the action roles (closing) are judged
