"""The landing's anchors are verified on the realized take and a miss re-solves once from the as-read take.
Golden: a slot whose first word lands at 15.002 against a window ending at 15.0."""
from types import SimpleNamespace as N

from app.p4_planning.audio import service as svc

TC = {"anchor_late_sec": 0.6, "max_lead_sec": 0.3,
      "land": {"window_margin_sec": 0.005, "verify": {"retries": 1, "pad_sec": 0.002}}}


def _segs(*first_words):
    """Groups whose first word lands at the given times (t0 0, src_in = the time, onset 0)."""
    return [N(slot_id=i, src_in=t, onset=0.0) for i, t in enumerate(first_words)]


STARTS = {0: 0.0, 1: 2.675, 2: 14.4}


def test_landing_miss_golden_values():
    assert svc.landing_miss(_segs(0.15, 2.381, 15.002), 0.0, STARTS, TC) == 0.002
    assert svc.landing_miss(_segs(0.15, 2.381, 14.98), 0.0, STARTS, TC) == 0.0
    assert svc.landing_miss(_segs(0.15, 2.370, 14.98), 0.0, STARTS, TC) == 0.005        # early side
    assert svc.landing_miss(_segs(9.0, 2.381, 14.98), 0.0, STARTS, TC) == 0.0           # the first group is free


def _run(first, second=None, fin2=None, tc=TC):
    calls = []

    def resolve(tc2):
        calls.append(tc2["land"]["window_margin_sec"])
        return fin2 if fin2 is not None else {"adds": [0.1], "split": None, "stretches": []}

    def realize(f):
        return (None, second, 0.0)

    fin = {"adds": [0.1], "split": None, "stretches": []}
    out, kept = svc.verify_landing(fin, (None, first, 0.0), STARTS, tc, resolve, realize)
    return out, kept, calls


def test_a_miss_re_solves_once_with_the_wider_margin_and_keeps_the_better():
    first, second = _segs(0.15, 2.381, 15.002), _segs(0.15, 2.381, 14.99)
    out, kept, calls = _run(first, second)
    assert calls == [0.009] and kept[1] is second                    # 0.005 + 0.002 miss + 0.002 pad
    assert out["verify"] == {"first_miss_sec": 0.002, "margin_sec": 0.009, "second_miss_sec": 0.0, "kept": "second"}


def test_a_worse_second_realization_keeps_the_first():
    first, second = _segs(0.15, 2.381, 15.002), _segs(0.15, 2.381, 15.01)
    out, kept, _ = _run(first, second)
    assert kept[1] is first and out["verify"]["kept"] == "first" and out["verify"]["second_miss_sec"] == 0.01


def test_no_single_item_landing_keeps_the_first():
    first = _segs(0.15, 2.381, 15.002)
    out, kept, _ = _run(first, fin2={"adds": [0.1], "split": 3, "stretches": []})
    assert kept[1] is first and out["verify"]["kept"] == "first" and "why" in out["verify"]


def test_no_miss_off_or_split_change_nothing():
    inside = _segs(0.15, 2.381, 14.99)
    out, kept, calls = _run(inside)
    assert calls == [] and "verify" not in out and kept[1] is inside
    off = {**TC, "land": {**TC["land"], "verify": {"retries": 0, "pad_sec": 0.002}}}
    out, kept, calls = _run(_segs(0.15, 2.381, 15.002), tc=off)
    assert calls == [] and "verify" not in out
    fin = {"adds": [0.1], "split": 2, "stretches": []}
    out, kept = svc.verify_landing(fin, (None, _segs(0.15, 2.381, 15.002), 0.0), STARTS, TC,
                                   lambda tc2: 1 / 0, lambda f: 1 / 0)
    assert "verify" not in out
