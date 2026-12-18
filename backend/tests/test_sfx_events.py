"""The production profile's sound hit points (creative direction G4). Every punch-in and every drawn callout is a
timeline event for the SFX layer, the text entries are pops (not slams), and a whoosh opens the ad on frame 0.
Other profiles keep their events."""
from types import SimpleNamespace

from app.core.rules import load_settings
from app.p5_render.edit_apply import SlotOut
from app.p5_render.service import edit_events

ECFG = load_settings("edit_tools")
KINDS = tuple(ECFG.get("profiles")["production"]["events"]["kinds"])


def _case():
    info = [{"out_start": 0.0, "out_end": 2.0}, {"out_start": 2.0, "out_end": 3.5}, {"out_start": 3.5, "out_end": 6.0}]
    outs = [SlotOut(), SlotOut(punches=[(0.6, 0.08, 0.06)]), SlotOut(punches=[(1.25, 0.1, 0.06)])]
    ep = SimpleNamespace(boundaries=[None, SimpleNamespace(tool="whip")])
    bounds = [SimpleNamespace(kind="cut"), SimpleNamespace(kind="cut")]
    calls = [{"slot": 3, "shape": "ring", "layer": {"start": 4.2}},
             {"slot": 3, "shape": "none", "layer": {"start": 5.0}}]
    return ep, info, bounds, outs, calls


def test_production_event_kinds():
    assert set(KINDS) == {"text_pop", "punch_in", "callout", "cold_open", "motion_peak"}
    assert "events" not in ECFG.get("profiles")["punchy"]


def test_punch_ins_and_drawn_callouts_become_events():
    ep, info, bounds, outs, calls = _case()
    ev = edit_events(ep, info, bounds, outs, 5.8, KINDS, calls, 30)
    assert {"t": 2.6, "kind": "punch_in"} in ev and {"t": 4.75, "kind": "punch_in"} in ev
    assert {"t": 4.2, "kind": "callout"} in ev
    assert not any(e["kind"] == "callout" and e["t"] == 5.0 for e in ev)  # a label without a shape: no sound
    assert [e["kind"] for e in ev if e["t"] in (2.0, 3.5)] == ["cut", "whip"]
    assert [e["t"] for e in ev] == sorted(e["t"] for e in ev)


def test_other_profiles_keep_their_events():
    ep, info, bounds, outs, calls = _case()
    ev = edit_events(ep, info, bounds, outs, 5.8)
    assert {e["kind"] for e in ev} == {"cut", "whip"}


def test_events_stop_before_the_end_card():
    ep, info, bounds, outs, calls = _case()
    ev = edit_events(ep, info, bounds, outs, 4.0, KINDS, calls, 30)
    assert all(e["t"] < 4.0 for e in ev)


# ----------------------------------------------------------------------------- tactile events (creative direction G4)
def test_tactile_event_on_the_action_frame():
    from app.p4_planning.audio import tactile as tac
    from app.p5_render.service import tactile_event

    kinds = ECFG.get("profiles")["production"]["events"]["tactile_kinds"]
    guard = ECFG.get("emphasis")
    tcfg = tac.cfg_of()
    e = tactile_event("A person peels off the white protective film.", 0.52, 6.05, 1.1, 30, guard, kinds, tcfg)
    assert e["kind"] == "peel" and e["cue"] == "peel" and e["t"] == round(round((6.05 + 0.52) * 30) / 30, 3)
    e = tactile_event("The number tile clicks into the slot.", 0.4, 4.95, 1.1, 30, guard, kinds, tcfg)
    assert e["kind"] == "tap"
    e = tactile_event("A hand presses the holder onto the dash.", 0.0, 2.0, 1.0, 30, guard, kinds, tcfg)
    assert e["kind"] == "press" and e["t"] >= 2.0 + guard["edge_guard_sec"] - 1 / 30  # kept inside the slot
    assert tactile_event("The holder on a dashboard.", 0.5, 0.0, 1.0, 30, guard, kinds, tcfg) is None  # no cue
    assert tactile_event("A person peels the film.", None, 0.0, 1.0, 30, guard, kinds, tcfg) is None  # no peak


def test_motion_peak_moments_give_audio_a_visible_moment_per_slot():
    """Each slot's measured motion peak is a visible event (kind motion_peak, no sound of its own), on a frame and
    not moved onto a beat, so a storyboard sound such as 'two soft taps' has a moment to land on. A slot without
    measured motion gets none."""
    from app.p5_render.pro_edit import motion_peak_moments

    cfg = ECFG.get("emphasis")
    assert "motion_peak" in ECFG.get("profiles")["production"]["events"]["kinds"]
    acts = {3: {"peak": 1.52, "source": "frame difference"}, 5: {"peak": 0.5, "source": "slot middle (no motion)"},
            6: {"peak": 0.0, "source": "analysis trace"}}
    starts, lengths = [0, 2.4, 5.3, 7.843, 11.2, 12.4, 13.437], [2.4, 2.9, 2.5, 3.374, 1.2, 1.0, 2.1]
    got = motion_peak_moments(acts, starts, lengths, 30, cfg)
    assert [m["slot"] for m in got] == [3, 6]
    assert got[0]["t"] == round(round((7.843 + 1.52) * 30) / 30, 3) and got[0]["peak"] == 9.363
    assert got[1]["t"] >= 13.437 + cfg["edge_guard_sec"] - 1 / 30  # clamped inside the slot's edge guard
