"""selection.json closing_action: rules.closing_stats reads a motion-profile lag pair
(lag 0.25 s, sample at the pair midpoint t0 = 0.125 s) in QA's consecutive-frame convention: the still tail runs from
the earlier frame of the trailing run's first still pair to the end card, the peak distance from its pair's earlier
frame."""
from app.core.rules import load_settings
from app.p4_planning.rules import closing_kwargs, closing_ok, closing_stats

SEL = load_settings("selection")
SM = SEL.get("measure_labels")["static_max"]
CA = SEL.get("closing_action")

# a real 5 s clip's raw motion_profile from sample 17 (1.825 s); the samples before are not in the window
C258 = [0.1] * 17 + [0.091, 0.075, 0.11, 0.159, 0.338, 0.167, 0.142, 0.206, 0.164, 0.303, 0.452, 0.246, 0.136, 4.321,
                     6.496, 6.793, 5.78, 3.57, 1.823, 3.732, 1.162, 1.971, 1.151, 1.012, 6.178, 7.43, 7.583, 5.284,
                     2.927, 1.734, 2.051]


def _stats(raw, in_p, visible):
    return closing_stats(raw, 10.0, 0.0, in_p, visible, SM, 0.125, None, **closing_kwargs(CA))


def test_plan_127_closing_reads_the_tail_qa_measured():
    """A closing slot with the clip in at 2.4 s and the end card 0.9 s later. An earlier fit read a 0.2 s still tail
    and the peak 0.175 s before the card, while QA's frame scan measured a 0.4 s tail (max 0.3), a PQ-8 fail.
    The action starts on the card edge (the pair 3.0-3.25 s), which the frames before the card do not show."""
    st = _stats(C258, 2.4, 0.9)
    assert st["still_tail_sec"] >= 0.4  # QA: 0.4 s (the earlier frame of the first still pair, 2.8 s, to 3.3 s)
    assert st["still_tail_sec"] == 0.5 and st["peak_before_end_sec"] == 0.3
    assert not closing_ok(st, CA, SM)  # the in-point search moves on instead of accepting this window


def test_plan_108_tail_is_not_shorter_than_what_qa_measured():
    """QA found 0.7 s of stillness before the card; the estimate never reads less (QA's tail starts at the slot's
    first frame, pq8_closing)."""
    raw = [0.12, 0.13, 0.13, 0.12, 0.06, 0.04, 0.04, 0.04, 1.31, 6.04, 6.0, 5.0, 4.0]
    assert 0.7 <= _stats(raw, 0.2, 0.9)["still_tail_sec"] <= 0.9


def test_a_window_ending_on_motion_has_no_tail_and_measure_samples_are_unchanged():
    moving = [0.1] * 20 + [3.0] * 20
    assert _stats(moving, 2.0, 1.2)["still_tail_sec"] == 0.0
    diffs = [0.2, 0.24, 0.33, 0.32, 0.3, 0.22, 0.18, 0.95, 5.4, 7.1, 7.1]  # real measure.py frames (t0 = 0)
    assert closing_stats(diffs, 10.0, 0.0, 0.0, 0.8, SM, guard_sec=CA["edge_guard_sec"])["still_tail_sec"] == 0.7
