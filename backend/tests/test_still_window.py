"""selection.json still_window (PQ-7 no_still: no still run over max_still_sec in a slot's visible window; code moves
the in point first), closing_action edge_guard_sec (the QA frame scan does not count the step into the end card) and
ui_panel in every role."""
from app.core.rules import load_settings
from app.p4_planning.rules import closing_ok, closing_stats, still_run
from app.p4_planning.selection import ClipInfo, closing_in_point, window_in, window_still
from app.p4_planning.template import SlotSpec
from tests.test_concepts import _iss
from tests.test_planning_rules import S

SEL = load_settings("selection")
SM = SEL.get("measure_labels")["static_max"]
MAX = SEL.get("still_window")["max_still_sec"]


def test_same_limit_as_the_render_qa():
    assert MAX == load_settings("qa").get("pq7_rhythm")["max_still_sec"]
    assert SEL.get("still_window")["level"] == "advisory_retry" and "qa.json" in SEL.source("still_window")
    assert SEL.get("closing_action")["edge_guard_sec"] == 0.1


def test_still_run_measures_the_longest_still_stretch():
    fps = 10.0
    diffs = [0.1] * 11 + [3.0] * 10 + [0.2] * 5  # 1.1 s still, 1.0 s play, 0.5 s still
    assert still_run(diffs, fps, 0.0, 0.0, 2.6, SM) == 1.1
    assert still_run(diffs, fps, 0.0, 1.1, 1.5, SM) == 0.5
    assert still_run([], fps, 0.0, 0.0, 1.0, SM) is None


def _clip(diffs, fps=10.0, end=None):
    return ClipInfo(1, 1, 1, 0.0, end or len(diffs) / fps, "c", {}, {"usage": 4.0, "closing": 4.0}, {}, None, None,
                    motion=diffs, motion_fps=fps)


def _spec(role="usage", duration=1.5, end_cut=None):
    return SlotSpec(sequence_index=0, role=role, order_index=0, duration=duration, min_sec=1.0, max_sec=3.0,
                    end_cut=end_cut)


def test_in_point_moves_past_a_clip_that_opens_still():
    """A clip that opens with 1.1 s of stillness before the card is played."""
    diffs = [0.07] * 11 + [1.5, 4.0, 6.0, 5.0, 3.0, 2.0, 1.2, 0.9, 1.1, 1.3, 1.0, 0.9] * 3
    c = _clip(diffs)
    assert window_still(c, 0.0, 1.5) > MAX
    in_p, basis, _ = window_in(_spec(), c)
    assert basis == "still_window" and in_p > 0.0 and window_still(c, in_p, 1.5) <= MAX


def test_a_window_without_motion_data_is_not_judged():
    c = _clip([])
    assert window_still(c, 0.0, 1.5) is None
    assert window_in(_spec(), c)[1] != "still_window"


def test_check_flags_a_still_slot_and_spares_pins():
    s = S(0, role="usage")
    s.still_sec = 1.0
    (iss,) = _iss([s], "still_window")
    assert iss.level == "advisory_retry" and "holds still for 1.0 s" in iss.message
    s.still_sec = MAX
    assert not _iss([s], "still_window")
    s.still_sec, s.pinned = 1.0, "outro"
    assert not _iss([s], "still_window")


def test_closing_edge_guard_reads_motion_on_the_end_card_edge_as_still():
    """A closing clip that starts to move only on the end-card edge, which the QA frame scan counts as a still tail."""
    fps = 10.0
    diffs = [0.2, 0.24, 0.33, 0.32, 0.3, 0.22, 0.18, 0.95, 5.4, 7.1, 7.1]
    ca = SEL.get("closing_action")
    loose = closing_stats(diffs, fps, 0.0, 0.0, 0.8, SM)
    guarded = closing_stats(diffs, fps, 0.0, 0.0, 0.8, SM, guard_sec=ca["edge_guard_sec"])
    assert loose["still_tail_sec"] == 0.0 and guarded["still_tail_sec"] == 0.7
    assert not closing_ok(guarded, ca, SM)
    c = _clip(diffs + [6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.5, 0.3, 0.2, 0.1])
    in_p, fit = closing_in_point(c, 2.0, 0.8, 0.0)
    assert fit["ok"] and in_p > 0.0


def test_ui_panels_are_kept_out_of_every_role():
    roles = set(SEL.get("ui_panel")["roles"])
    assert roles == {"hook", "establishing", "feature", "usage", "climax", "closing"}
    assert "c202" in SEL.source("ui_panel")


def test_a_hook_variant_reads_the_motion_profiles(monkeypatch):
    """hook_library loads the motion profiles as the parent's selection did. Without them a hook variant's window
    would keep the still opening the parent had moved past."""
    from app.p4_planning import variants

    diffs = [0.07] * 11 + [1.5, 4.0, 6.0, 5.0, 3.0, 2.0, 1.2, 0.9, 1.1, 1.3, 1.0, 0.9] * 3
    bare = _clip([])
    bare.end = len(diffs) / 10.0
    calls = []

    def add_motion(db, project_id, clips, cfg):
        calls.append(project_id)
        for c in clips:
            c.motion, c.motion_fps = diffs, 10.0

    monkeypatch.setattr(variants.svc, "library_clips", lambda db, pid: [bare])
    monkeypatch.setattr(variants.svc, "add_motion", add_motion)
    (c,) = variants.hook_library(None, 7, SEL)
    assert calls == [7]
    in_p, basis, _ = window_in(_spec(role="hook"), c)
    assert basis == "still_window" and window_still(c, in_p, 1.5) <= MAX
