"""PQ-14 narration_settings: one narration settings stamp per set; set QA re-stamps through
p4_planning restamp_narration (no model call) and fails only on a stale render, a refused re-stamp or a mismatch."""
from types import SimpleNamespace

from app.p5_render.qa import narration_stamp_part, narration_stamps, pq14_set

S1 = {"selection": "1.80", "qa": "1.38"}
S2 = {"selection": "1.81", "qa": "1.38"}


def rs(stamp, restamped=False, current=True, why=""):
    return {"plan_id": 1, "restamped": restamped, "current": current, "settings_versions": stamp, "why": why}


def test_equal_stamps_pass_and_restamps_are_listed():
    n = {1: {"voiced": True, "text_match": True, "restamp": rs(S1, restamped=True)},
         2: {"voiced": True, "text_match": True, "restamp": rs(S1)},
         3: {"voiced": False}}
    part = narration_stamp_part(n)
    assert part["pass"] is True and part["restamped"] == [1] and part["voiced"] == [1, 2]


def test_a_real_mismatch_a_refusal_or_a_stale_render_fails():
    mism = narration_stamp_part({1: {"voiced": True, "text_match": True, "restamp": rs(S1)},
                                 2: {"voiced": True, "text_match": True, "restamp": rs(S2)}})
    assert mism["pass"] is False and mism["differing"] == {"selection": {1: "1.80", 2: "1.81"}}
    ref = narration_stamp_part({1: {"voiced": True, "text_match": True,
                                    "restamp": rs(None, current=False, why="fails its checks (rebuild)")}})
    assert ref["pass"] is False and ref["refused"] == {1: "fails its checks (rebuild)"}
    stale = narration_stamp_part({1: {"voiced": True, "text_match": False, "restamp": None}})
    assert stale["pass"] is False and stale["stale_render"] == [1]


def test_no_voiced_creative_is_not_applicable():
    assert narration_stamp_part({1: {"voiced": False}})["pass"] is None


def test_pq14_adds_the_part_only_with_narration():
    b = {"code_fingerprint": "a", "settings_fingerprint": "b"}
    reps = {1: {"build": b, "settings_versions": S1}, 2: {"build": b, "settings_versions": S1}}
    assert "narration_settings" not in pq14_set(reps)["parts"]
    bad = {1: {"voiced": True, "text_match": True, "restamp": rs(S1)},
           2: {"voiced": True, "text_match": True, "restamp": rs(S2)}}
    res = pq14_set(reps, None, bad)
    assert res["pass"] is False and res["failed_parts"] == ["narration_settings"]


def test_io_restamps_matching_text_only():
    plans = {10: SimpleNamespace(plan_meta={"voiceover": {"text": "Play it on Steam."}}),
             11: SimpleNamespace(plan_meta={"voiceover": {"text": "A new line written after render."}}),
             12: SimpleNamespace(plan_meta={})}
    db = SimpleNamespace(get=lambda _m, pid: plans.get(pid))
    calls = []

    def fake(_db, pid, reason):
        calls.append((pid, reason))
        return rs(S1, restamped=True)

    reps = {1: {"plan_id": 10, "audio": {"voiceover_script": "  Play it on Steam. "}},
            2: {"plan_id": 11, "audio": {"voiceover_script": "Play it on Steam."}},
            3: {"plan_id": 12, "audio": {}}}
    out = narration_stamps(db, reps, "why", restamp=fake)
    assert calls == [(10, "why")]
    assert out[1]["text_match"] is True and out[2]["text_match"] is False and out[3] == {"voiced": False}
