"""A replaced clip (UC11) gets its own edit decisions from the
model (plan_slot_edit), checked against the catalog like the selection call (≤ 2 correction rounds, T3.5) and
logged (R6, R8); a swap back restores the decisions written for that clip; the editor's own decisions stay; a failed
call never blocks the swap."""
from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from app.core.rules import load_instruction
from app.p4_planning import edit_suggest
from tests.test_planning_e2e import _concept, _responder, av_video, library, queued  # noqa: F401


def test_the_slot_edit_call_shares_the_selection_edit_rules():
    system, versions = edit_suggest.system_text()
    sel = load_instruction("plan_selection")
    assert edit_suggest.rules_section(sel.text) in system and "For every slot return `edit`" in system
    assert "## Rationale" not in edit_suggest.rules_section(sel.text)
    assert versions == {"plan_slot_edit": load_instruction("plan_slot_edit").version, "plan_selection": sel.version}


def _build(client, h, brief_id, db, fake):
    from app.models import Plan
    from app.p4_planning.service import build_plan

    registry.set_override(lambda task, fb: fake)
    plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={"concept": "none"}).json()["plan_id"]
    build_plan(db, db.get(Plan, plan_id))
    p = client.get(f"/api/plans/{plan_id}", headers=h).json()
    assert p["edit"] is not None  # edit tool catalog installed
    return plan_id, [s for seq in p["sequences"] for s in seq["slots"]]


def _slot(p, slot_id):
    return next(s for seq in p["sequences"] for s in seq["slots"] if s["slot_id"] == slot_id)


def test_a_replaced_clip_gets_fresh_edit_decisions(client, library, queued, db):  # noqa: F811
    h, _, brief_id, _ = library
    why = "The new clip's own motion carries it."
    answers = [{"treatments": [{"tool": "no_such_tool"}], "transition_out": None, "rationale": "x"},  # → round 2
               {"treatments": [], "transition_out": None, "rationale": why}]
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept,
                         "plan_slot_edit": answers})
    try:
        plan_id, slots = _build(client, h, brief_id, db, fake)
        s2, old, new = slots[2], slots[2]["clip"]["clip_id"], slots[0]["clip"]["clip_id"]
        before = s2["edit"]
        p = client.patch(f"/api/slots/{s2['slot_id']}", headers=h, json={"clip_id": new}).json()
        calls = [c for c in fake.calls if c["task"] == "plan_slot_edit"]
        assert len(calls) == 2 and "schema:" in calls[1]["history"][0][1]
        prompt = calls[0]["parts"][-1].text
        assert "THIS SLOT: slot 3" in prompt and f"new clip: clip_id {new}" in prompt
        assert "## Edit decisions" in calls[0]["system"]
        e = _slot(p, s2["slot_id"])["edit"]
        assert e["source"] == "model" and e["for_clip"] == new and e["task"] == "plan_slot_edit"
        assert e["treatments"] == [] and e["rationale"] == why
        assert p["edit"]["slots"][str(s2["slot_id"])] == e  # what the render reads
        log = p["change_log"]
        assert [x["action"] for x in log[-2:]] == ["replace_clip", "edit_suggested"]
        assert log[-2]["edit_suggest"]["status"] == "stored"
        assert log[-1]["before"] == before and log[-1]["after"] == e and log[-1]["rounds"] == 1
        # back on the old clip: its decisions come back from the change log, no new call
        p = client.patch(f"/api/slots/{s2['slot_id']}", headers=h, json={"clip_id": old}).json()
        assert len([c for c in fake.calls if c["task"] == "plan_slot_edit"]) == 2
        assert _slot(p, s2["slot_id"])["edit"] == before and p["change_log"][-1]["restored"] is True
        # the editor's own decisions stay through a swap
        s3 = slots[3]
        client.patch(f"/api/slots/{s3['slot_id']}", headers=h, json={"edit": {
            "treatments": [], "transition_out": None, "rationale": "Editor: keep it clean."}})
        p = client.patch(f"/api/slots/{s3['slot_id']}", headers=h, json={"clip_id": new}).json()
        assert _slot(p, s3["slot_id"])["edit"]["source"] == "user"
        assert p["change_log"][-1]["edit_suggest"]["status"] == "kept"
        # the editor asks again for a slot (force): a new call, logged
        r = client.post(f"/api/slots/{s3['slot_id']}/suggest-edit", headers=h)
        assert r.status_code == 200 and r.json()["suggest"]["status"] == "stored"
        assert _slot(r.json(), s3["slot_id"])["edit"]["source"] == "model"
    finally:
        registry.set_override(None)


def test_a_failed_suggestion_never_blocks_the_swap(client, library, queued, db):  # noqa: F811
    h, _, brief_id, _ = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept})  # no plan_slot_edit
    try:
        plan_id, slots = _build(client, h, brief_id, db, fake)
        s2, old, new = slots[2], slots[2]["clip"]["clip_id"], slots[0]["clip"]["clip_id"]
        r = client.patch(f"/api/slots/{s2['slot_id']}", headers=h, json={"clip_id": new})
        assert r.status_code == 200
        p = r.json()
        e = _slot(p, s2["slot_id"])["edit"]
        assert _slot(p, s2["slot_id"])["clip"]["clip_id"] == new
        # G5 fallback: code moves the old decisions to the new clip, logged with the model's errors
        assert e["source"] == "code" and e["for_clip"] == new and e["retargeted_from"] == old
        assert e["treatments"] == s2["edit"]["treatments"]
        rep, ret = p["change_log"][-2], p["change_log"][-1]
        assert rep["action"] == "replace_clip" and rep["edit_suggest"]["status"] == "retargeted"
        assert ret["action"] == "edit_retargeted" and ret["before"] == s2["edit"] and ret["model_errors"]
        assert not [i for i in p["issues"] if "rewrite it for this clip" in i["message"]]
        # back on the old clip: the model's decisions for it come back
        p = client.patch(f"/api/slots/{s2['slot_id']}", headers=h, json={"clip_id": old}).json()
        assert _slot(p, s2["slot_id"])["edit"] == s2["edit"]
    finally:
        registry.set_override(None)


def test_retarget_drops_what_named_the_old_picture():
    from app.p4_planning.treatments import load_catalog

    cat = load_catalog()
    old = {"treatments": [{"tool": "freeze", "params": {"at": "evidence", "sec": 0.6, "label": "Park numaran"},
                           "purpose": "payoff"}, {"tool": "punch_in", "params": {"at": "evidence"}}],
           "transition_out": {"tool": "whip", "params": {"direction": "left"}, "purpose": "build"},
           "source": "model", "for_clip": 378, "rationale": "A freeze on the number."}
    e, notes = edit_suggest.retarget(cat, old, 378, 433, "right")
    assert [t["tool"] for t in e["treatments"]] == ["freeze", "punch_in"]
    assert "label" not in e["treatments"][0]["params"] and e["treatments"][0]["params"]["at"] == "evidence"
    assert e["transition_out"]["params"]["direction"] == "right" and e["for_clip"] == 433 and e["source"] == "code"
    assert [(n["tool"], n["param"]) for n in notes] == [("freeze", "label"), ("transition whip", "direction")]
    e, notes = edit_suggest.retarget(cat, old, 378, 433, "none")  # no whip direction tagged: the default
    assert "direction" not in e["transition_out"]["params"] and notes[-1]["param"] == "direction"
    assert edit_suggest.dropped_tools(old, {"treatments": [{"tool": "punch_in"}]}, "r") == [
        {"tool": "freeze", "reason": "r"}, {"tool": "transition whip", "reason": "r"}]


def test_edit_coverage_warns_below_the_n8_share():
    """N-8 (selection.json edit_coverage): at least 60% of the slots carry a treatment, a headline
    or a non-cut transition; layout (framing, ken_burns) and the recipe (no decision) do not count."""
    from app.p4_planning.rules import check_plan, covered, errors
    from tests.test_story_beats_planning import ROLES, _e, _slot

    nc = ["framing", "ken_burns"]
    assert covered(_slot(0, "hook", _e({"tool": "punch_in"})), nc)
    assert covered(_slot(0, "hook", _e(out={"tool": "whip"})), nc)
    assert not covered(_slot(0, "hook", _e({"tool": "framing"}, out={"tool": "cut"})), nc)
    assert not covered(_slot(0, "hook", None), nc)
    bare = [_slot(i, r, _e()) for i, r in enumerate(ROLES)]
    bare[0].edit = _e({"tool": "punch_in"})
    iss = [i for i in check_plan(bare, 2.5 * len(bare)) if i.rule == "edit_coverage"]
    assert len(iss) == 1 and iss[0].level == "warning" and not errors(iss) and iss[0].slots == [1, 2, 3, 4, 5]
    for s in bare[1:4]:
        s.on_screen_text = "Kur"
    assert not [i for i in check_plan(bare, 2.5 * len(bare)) if i.rule == "edit_coverage"]
    # no edit decisions at all (no catalog): not checked
    assert not [i for i in check_plan([_slot(i, r) for i, r in enumerate(ROLES)], 15.0) if i.rule == "edit_coverage"]
