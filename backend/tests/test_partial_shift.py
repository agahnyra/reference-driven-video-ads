"""Voice-led cuts move part of the way (full / partial / none), an untargeted cut makes room for the next
voice-led cut, and early_absorb_sec is the landing's early-side reach from the settings."""
from app.p4_planning.audio import read_model as rm
from app.p4_planning.audio.beats import cuts_to_voice

# 8 slots without bar cuts, the closing at 2.733 of max 3.416
LENGTHS = [1.074, 2.879, 1.805, 1.633, 1.633, 1.633, 1.61, 2.733]
RANGES = [(1.0, 1.343), (2.159, 3.599), (1.354, 2.256), (1.225, 2.041), (1.225, 2.041), (1.225, 2.041),
          (1.208, 2.013), (2.05, 3.416)]
MAX_LEN = [2.5, 6.0, 6.0, 2.9, 3.933, 5.367, 3.633, 3.5]
TARGETS = {1: 1.576, 3: 4.056, 4: 6.287, 6: 8.36, 7: 11.34}     # the cut targets from the as-read take


def _cuts(out):
    return [round(sum(out[:k]), 3) for k in range(1, len(out))]


def _valid(out, ranges, max_len, total):
    assert round(sum(out), 3) == round(total, 3)
    assert all(lo - 1e-6 <= x <= min(hi, m) + 1e-6 for x, (lo, hi), m in zip(out, ranges, max_len, strict=True))


def test_cuts_move_part_of_the_way_when_the_full_shift_does_not_fit():
    out, notes = cuts_to_voice(LENGTHS, RANGES, MAX_LEN, TARGETS, None, set(), 0.0)
    _valid(out, RANGES, MAX_LEN, sum(LENGTHS))
    cuts = _cuts(out)
    assert not any("kept" in n for n in notes)
    assert cuts[2] == 4.856 and cuts[3] == 6.287 and cuts[5] == 9.571 and cuts[6] == 11.584
    assert out[-1] == 3.416                                   # the closing at its max, not past it
    assert out[1] == 2.159 and out[2] == 1.354                # slot 2 shortened for cut 3 (no sentence on cut 2)
    six = next(n for n in notes if n["cut"] == 6)
    assert six["reason"] == "partial shift: 1.09 of 2.30 s, limited by slots 7-8 max"
    assert next(n for n in notes if n["cut"] == 3)["reason"].endswith("limited by slot 3 min")


def test_a_target_in_reach_moves_fully():
    lengths, ranges = [2.0] * 5, [(1.0, 3.0)] * 5
    out, notes = cuts_to_voice(lengths, ranges, [9.0] * 5, {2: 3.6}, None, set(), 0.0)
    two = next(x for x in notes if x["cut"] == 2)
    assert _cuts(out)[1] == 3.6 and two["reason"] == "voice-led cut" and "wanted" not in two


def test_a_cut_with_no_room_is_kept_and_says_why():
    lengths, ranges = [2.0, 2.0, 2.0], [(1.0, 3.0), (1.0, 3.0), (1.9, 2.0)]   # the last slot cannot grow
    out, notes = cuts_to_voice(lengths, ranges, [9.0] * 3, {2: 3.0}, None, set(), 0.0)
    assert out == lengths
    assert notes == [{"cut": 2, "from": 4.0, "to": 4.0, "reason": "voice-led cut kept: 0.00 of 1.00 s, limited by "
                      "slot 3 max", "wanted": 3.0}]


def test_a_fixed_cut_never_moves():
    out, _ = cuts_to_voice(LENGTHS, RANGES, MAX_LEN, TARGETS, None, {6}, 0.0)
    assert _cuts(out)[5] == round(sum(LENGTHS[:6]), 3)
    _valid(out, RANGES, MAX_LEN, sum(LENGTHS))


def test_early_absorb_sec_from_the_settings():
    # en: 0.58 - 0.306 per '.' and 0.58 - 0.28 per '?', the 5 % stretch while above the 4.6 floor, + 0.1 relax
    got = rm.early_absorb_sec("en", ["Ready to pick a card?", "Plan your route."], 3.0, 6.0, 36)
    assert got == round(0.30 + 0.274 + 0.15 + 0.1, 4)
    # the floor is over the whole prefix: 28 syllables in 6.0 s = 4.67/s, 6.087 s at 4.6, so 0.087 s of slowing
    assert rm.early_absorb_sec("en", ["Plan your route."], 3.0, 6.0, 28) == round(0.274 + (28 / 4.6 - 6.0) + 0.1, 4)
    assert rm.early_absorb_sec("tr", ["Filmi soy.", "Sonra çevir"], 2.0, 4.0, 26) == round(0.24 + 0.1 + 0.1, 4)
    assert rm.early_absorb_sec("en", [], 0.0, 0.0, 0) == 0.1


def test_a_slot_never_outgrows_its_clip_when_the_room_after_a_cut_is_exactly_used_up():
    """Slot 4 follows a cut that moved as far as slots 4 and 5 allow, so its own earliest and latest end coincide."""
    lengths = [1.733, 3.015, 1.814, 1.876, 1.0, 2.062, 3.5]
    ranges = [(1.35, 2.25), (2.25, 3.75), (1.406, 2.344), (1.406, 2.344), (1.0, 1.25), (2.0, 2.5), (2.25, 3.75)]
    max_len = [2.9, 3.5, 2.0, 1.883, 3.6, 3.5, 3.5]
    out, _ = cuts_to_voice(lengths, ranges, max_len, {1: 1.574, 2: 4.386, 3: 6.234}, None, {5, 6}, 0.0)
    _valid(out, ranges, max_len, sum(lengths))
    assert _cuts(out)[2] == 6.305


def test_a_headline_slot_never_shrinks_below_its_reading_minimum(monkeypatch):
    """fit_plan_to_voice raises a text slot's lower bound to headline_min_sec, never above the slot's current length."""
    from types import SimpleNamespace

    from app.p4_planning import service as psvc
    from app.p4_planning.audio import service as svc

    slots = [SimpleNamespace(slot_id=i, in_point=0.0, out_point=2.0, clip_id=i) for i in (11, 12, 13)]
    plan = SimpleNamespace(plan_id=5, plan_meta={"template": {"slots": [{"min_sec": 1.0, "max_sec": 3.0}] * 3}})
    seen = {}

    def ctv(lengths, ranges, max_len, targets, g, fixed, snap, on_beat):
        seen["ranges"] = ranges
        return lengths, []

    db = SimpleNamespace(get=lambda m, i: SimpleNamespace(end_time=9.0))
    monkeypatch.setattr(svc, "plan_slots", lambda db_, plan_: [(None, s) for s in slots])
    monkeypatch.setattr(psvc, "headline_min_sec", lambda db_, plan_: {12: 1.6, 13: 2.4}, raising=False)
    monkeypatch.setattr(svc.beatmod, "cuts_to_voice", ctv)
    monkeypatch.setattr(svc, "_error_keys", lambda db_, plan_: set())
    assert svc.fit_plan_to_voice(db, plan, {1: 1.5}) == []
    assert seen["ranges"] == [(1.0, 3.0), (1.6, 3.0), (2.0, 3.0)]   # 2.4 needed, but the slot is 2.0
