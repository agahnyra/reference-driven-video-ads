"""The end-of-take overrun tolerance is one output frame (render frame quantisation, 1/fps), so a take that overruns
by a few milliseconds is not rejected; it touches no other gate."""

from app.core.rules import load_settings
from app.p4_planning.audio.service import fit_rejection, overrun_tol

OK = {"checks": [{"gate": "N-2", "measure": "syllables_per_sec", "value": 4.68, "min": 4.6, "max": 6.3, "pass": True}]}


def test_the_tolerance_is_one_output_frame():
    fps = load_settings("render").get("output")["fps"]
    assert load_settings("audio").get("voiceover")["take"]["overrun_tol_frames"] == 1
    assert overrun_tol() == round(1 / fps, 4) == 0.0333
    assert overrun_tol({"overrun_tol_frames": 0}) == 0.0  # no tolerance configured: the old strict rule


def test_plan_163s_millisecond_overruns_pass_and_a_frame_more_is_rejected():
    assert fit_rejection({"overrun_sec": 0.004}, OK) is None  # a measured 4 ms overrun
    assert fit_rejection({"overrun_sec": 0.002}, OK) is None  # a measured 2 ms overrun
    r = fit_rejection({"overrun_sec": 0.034}, OK)
    assert r["status"].startswith("rejected (N-2)") and "tolerance 0.033 s" in r["reason"]
    # the take's own recorded tolerance wins (R8: what the build judged by)
    assert fit_rejection({"overrun_sec": 0.004, "overrun_tol_sec": 0.0}, OK)["gate"] == "N-2"


def test_the_tolerance_does_not_touch_n2():
    bad = {"checks": [{**OK["checks"][0], "value": 4.59, "pass": False}]}
    assert fit_rejection({"overrun_sec": 0.0}, bad)["status"].startswith("rejected (N-2)")
