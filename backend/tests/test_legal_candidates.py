"""T3.5 pairwise-legal candidate lists (selection.json candidates.legal_pairs): code removes candidates that would
break a pair rule (clip used twice, rule 3 same shot across a cut, same screen or place) with another slot's candidates
before the model chooses, so the model cannot pick a combination the plan checks reject."""
import itertools

from app.core.rules import load_settings
from app.p4_planning.rules import PlannedSlot, check_plan, pair_conflicts, retry_issues
from app.p4_planning.selection import ClipInfo, as_planned, candidate_lists, legal_lists
from app.p4_planning.template import SlotSpec, Template

PAIR_RULES = {"check_clip_twice", "rule_3", "editor_same_screen", "editor_same_screen_again", "editor_same_place"}
ROLES = ("hook", "feature", "usage", "climax", "closing")


def _sig(first, last=None, med=None):
    last = first if last is None else last
    med = (first + last) / 2 if med is None else med
    return {"motion": 1.5, "motion_head": 1.5, "luma_med": 0.3, "dark_lead_sec": 0.0, "dark_share": 0.0,
            "static_share": 0.0, "window_sec": 2.0, "hold_sec": 1.0,
            "sig_first": [first] * 192, "sig_last": [last] * 192, "sig_med": [med] * 192}


def P(i, clip, shot=None, seq=None, setting="place", pinned=None, **sig):
    return PlannedSlot(index=i, sequence_index=i if seq is None else seq, role="feature", clip_id=clip,
                       shot_id=clip if shot is None else shot, clip_start=0.0, clip_end=10.0, in_point=0.0,
                       out_point=2.0, min_sec=1.0, max_sec=8.0, role_score=4.0, tags={"setting": setting},
                       measure=_sig(**sig) if sig else None, pinned=pinned)


def _pair_errors(slots, target, dw=None):
    # pair_conflicts keeps out the retried levels (error and advisory_retry), as check_plan reports them
    return {(e.rule, tuple(e.slots)) for e in retry_issues(check_plan(slots, target, distinct_words=dw))
            if e.rule in PAIR_RULES}


# ----------------------------------------------------------------------------- pair_conflicts == check_plan
def test_pair_conflicts_match_check_plan():
    """Each pair rule fires in pair_conflicts exactly when check_plan reports it as an error on that pair."""
    cases = [
        ([P(0, 1, first=0.0, last=100.0), P(1, 2, first=108.6, last=50.0)], ["editor_same_screen"]),  # 8.6 < 10
        ([P(0, 1, first=0.0, last=100.0), P(1, 2, first=111.0)], []),  # 11 ≥ 10
        ([P(0, 1, first=0.0, last=100.0, pinned="intro"), P(1, 2, first=108.6)], []),  # pins skipped at the cut
        ([P(0, 7, first=0.0), P(1, 9, first=50.0), P(2, 7, first=100.0)], ["check_clip_twice"]),
        ([P(0, 1, shot=5, first=0.0), P(1, 2, shot=5, first=50.0)], ["rule_3"]),
        ([P(0, 1, med=100.0, first=0.0, last=0.0), P(1, 2, first=50.0), P(2, 3, med=103.4, first=200.0, last=200.0)],
         ["editor_same_screen_again"]),
        ([P(0, 1, med=100.0, first=0.0, last=0.0, pinned="intro"), P(1, 2, first=50.0),
          P(2, 3, med=103.4, first=200.0, last=200.0)], ["editor_same_screen_again"]),  # one pin stays compared
    ]
    for slots, want in cases:
        a, b = slots[0], slots[-1]
        got = pair_conflicts(a, b)
        assert got == want, (want, got)
        assert pair_conflicts(b, a) == got  # order of the arguments does not matter
        assert {r for r, s in _pair_errors(slots, 6.0) if s == (a.index, b.index)} == set(want)


def test_pair_conflicts_same_place():
    dw = {"market": 0.08}
    a = P(0, 1, seq=0, setting="market interface", med=100.0, first=0.0, last=0.0)
    mid = P(1, 2, seq=1, setting="forest", first=50.0)
    b = P(2, 3, seq=2, setting="market stall menu", med=112.1, first=200.0, last=200.0)
    assert pair_conflicts(a, b, distinct_words=dw) == ["editor_same_place"]
    assert ("editor_same_place", (0, 2)) in _pair_errors([a, mid, b], 6.0, dw)
    assert pair_conflicts(a, b) == []  # without library words the same-place rule is not judged
    b.sequence_index = 0
    assert pair_conflicts(a, b, distinct_words=dw) == []  # same sequence: allowed


# ----------------------------------------------------------------------------- legal_lists on synthetic clips
def _ci(cid, shot=None, score=4.0, setting="place"):
    return ClipInfo(clip_id=cid, shot_id=cid if shot is None else shot, media_id=1, start=0.0, end=6.0,
                    description=f"clip {cid}", tags={"setting": setting}, role_scores={r: score for r in ROLES},
                    feature_scores={}, valence="positive", dominant_emotion="excitement")


def _tpl(n):
    roles = ["hook"] + ["feature"] * (n - 2) + ["closing"]
    return Template("test", roles, [SlotSpec(i, r, 0, 2.0, 1.0, 4.0) for i, r in enumerate(roles)], 2.0 * n, [])


def _measure(looks):
    """One look per clip (a still screen): signature value ``looks[clip_id]``."""
    return lambda cid, t0, t1: _sig(looks[cid])


def _assert_pairwise_legal(tpl, lists, measure, cfg, dw=None, skip=()):
    planned = [[as_planned(i, tpl.slots[i], c, measure) for c in lst] for i, lst in enumerate(lists)]
    for i, j in itertools.combinations(range(len(lists)), 2):
        if i in skip or j in skip:
            continue
        for a in planned[i]:
            for b in planned[j]:
                assert not pair_conflicts(a, b, cfg, dw), (i, j, a.clip_id, b.clip_id)


def test_legal_lists_are_pairwise_legal_and_round_robin():
    """Slots 1 and 2 rank the same clips: round-robin shares them out instead of the first slot taking all. Clips 3
    and 4 show one screen (distance 2): both may be alternatives of slot 1, but slot 2 then never gets clip 4."""
    cfg = load_settings("selection")
    tpl = _tpl(3)
    looks = {1: 0.0, 2: 40.0, 3: 80.0, 4: 82.0, 5: 120.0, 6: 160.0, 7: 200.0, 8: 240.0}
    measure = _measure(looks)
    shared = [_ci(c) for c in (1, 2, 3, 4, 5, 6)]
    ranked = [shared, list(shared), [_ci(7), _ci(8)]]
    lists, notes = legal_lists(tpl, ranked, 5, measure, cfg)
    ids = [[c.clip_id for c in lst] for lst in lists]
    assert ids[2] == [7, 8]  # fewest eligible clips: chosen first, nothing else competes for them
    assert ids[0] == [1, 3, 4] and ids[1] == [2, 5, 6]  # round-robin in role-score order, clips never shared
    _assert_pairwise_legal(tpl, lists, measure, cfg)
    assert notes == ["slot 1: 3 candidate(s) skipped that would repeat a screen, place, shot or clip of another slot",
                     "slot 2: 3 candidate(s) skipped that would repeat a screen, place, shot or clip of another slot"]


def test_legal_lists_offer_fewer_and_fall_back_when_empty():
    """A slot whose every clip looks like a neighbour's gets the unfiltered best k with a note (check_plan decides)."""
    cfg = load_settings("selection")
    tpl = _tpl(2)
    measure = _measure({1: 0.0, 2: 3.0, 3: 5.0})
    lists, notes = legal_lists(tpl, [[_ci(1)], [_ci(2), _ci(3)]], 5, measure, cfg)
    assert [c.clip_id for c in lists[0]] == [1]
    assert [c.clip_id for c in lists[1]] == [2, 3]  # unfiltered fallback
    assert len(notes) == 1 and "slot 2 (closing): no candidate is legal" in notes[0]


def test_candidate_lists_keep_pins_and_use_the_switch():
    """Pins keep their single clip; without a measurer (or with legal_pairs off) the earlier top-k lists are used."""
    cfg = load_settings("selection")
    assert cfg.get("candidates")["legal_pairs"] is True
    tpl = _tpl(3)
    clips = [_ci(c, score=4.0 - c / 10) for c in range(1, 9)]
    looks = {c: 30.0 * c for c in range(1, 9)}
    looks[2] = looks[1] + 1.0  # clip 2 repeats the pinned intro screen of clip 1
    lists, _ = candidate_lists(tpl, clips, cfg, {0: clips[0]}, _measure(looks))
    assert [c.clip_id for c in lists[0]] == [1]
    # editor_same_screen_again keeps the pinned screen compared (slot 3); next to the pin (slot 2) editor_same_screen
    # skips it, as in check_plan
    assert 2 not in [c.clip_id for c in lists[2]] and 2 in [c.clip_id for c in lists[1]]
    plain, _ = candidate_lists(tpl, clips, cfg, {0: clips[0]})
    assert 2 in [c.clip_id for c in plain[2]]
