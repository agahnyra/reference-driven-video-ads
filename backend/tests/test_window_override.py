"""Window override: the estimator's fixed-cut window prediction for one
sentence may be corrected by a logged record with take evidence; without a record (or with a retired one) the check
is exactly the estimator's; a record without evidence is refused; every other check stays."""
import pytest

from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from app.p4_planning import narration as nar
from tests.test_narration import CFG, GOOD, _ck, _script_for, _slots
from tests.test_planning_e2e import _concept, _responder, av_video, library, queued  # noqa: F401  (fixtures)

TEXTS = [x["text"] for x in GOOD]
SPREAD = float(CFG.get("read_spread", 0.0))


def _late_ck():
    """Slot 4's cut fixed 1.0 s before the 4%-slower estimate: the read reaches it 0.4 s past the window."""
    before = nar.est_sec(TEXTS[:3], "tr", 6.0, CFG)
    cut = round(0.15 + before * (1 + SPREAD) - 1.0, 2)
    slots = _slots()
    slots[3] = nar.SlotLine(4, 14, "closing", cut, 3.4, 3.0, 3.8, "phone on the mount", None, end_card=1.8)
    ck = _ck(slots)
    ck.fixed, ck.window = [4], (0.3, 0.6)
    return ck


def _evidence(**kw):
    return {"sentence": 4, "slot": 4, "take": {"built_at": "2026-12-12T23:05:25", "seed": 33},
            "measured_sec": 5.0, "predicted_sec": 5.5, "reason": "the take read faster than the estimate",
            "by": "manager", **kw}


def test_without_a_record_the_window_check_is_unchanged():
    ck = _late_ck()
    errs = nar.fixed_cut_errors(nar.groups_of(GOOD), TEXTS, ck)
    assert len(errs) == 1 and "slower take" in errs[0]
    assert nar.validate({"sentences": GOOD}, _ck()) == []  # the natural script still passes with no record


def test_a_record_with_evidence_corrects_only_its_sentence():
    ck = _late_ck()
    ck.window_overrides = [nar.window_override_record(_evidence(), GOOD)]
    assert nar.fixed_cut_errors(nar.groups_of(GOOD), TEXTS, ck) == []  # 0.5 s earlier: inside the window
    ck.window_overrides = [nar.window_override_record(_evidence(measured_sec=5.4), GOOD)]
    assert len(nar.fixed_cut_errors(nar.groups_of(GOOD), TEXTS, ck)) == 1  # 0.1 s is not enough: still late
    ck.window_overrides = [nar.window_override_record(_evidence(sentence=2, slot=2), GOOD)]
    assert len(nar.fixed_cut_errors(nar.groups_of(GOOD), TEXTS, ck)) == 1  # another sentence's record: no effect


def test_a_record_retires_when_the_text_before_it_changes():
    ck = _late_ck()
    ck.window_overrides = [nar.window_override_record(_evidence(), GOOD)]
    edited = [*TEXTS[:2], "Oldu, yerinde duruyor işte.", TEXTS[3]]
    assert nar.window_override_of(ck, 4, 4, edited) is None
    assert nar.window_override_of(ck, 4, 4, TEXTS) is not None


@pytest.mark.parametrize("drop", nar.WINDOW_OVERRIDE_FIELDS)
def test_a_record_without_evidence_is_refused(drop):
    with pytest.raises(ValueError, match="without evidence"):
        nar.window_override_record({k: v for k, v in _evidence().items() if k != drop}, GOOD)


def test_a_record_must_name_the_slot_its_sentence_starts_on():
    with pytest.raises(ValueError, match="does not start on slot"):
        nar.window_override_record(_evidence(slot=3), GOOD)
    with pytest.raises(ValueError, match="seconds"):
        nar.window_override_record(_evidence(measured_sec="soon"), GOOD)
    r = nar.window_override_record(_evidence(), GOOD)
    assert r["texts"] == [t.strip() for t in TEXTS] and r["measured_sec"] == 5.0


def test_edit_narration_stores_and_logs_a_record_and_refuses_one_without_evidence(client, library, queued, db):  # noqa: F811
    from app.models import Brief, Plan
    from app.p4_planning import service as svc

    h, _, brief_id, _ = library
    state = {"ck": None}
    fake = FakeProvider({"plan_selection": _responder({"n": 0}, words=False), "plan_concept": _concept,
                         "plan_narration": lambda system, parts, schema: {"sentences": _script_for(state["ck"])}})
    registry.set_override(lambda task, fb: fake)
    try:
        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={"concept": "none"}).json()["plan_id"]
        plan = db.get(Plan, plan_id)
        svc.build_plan(db, plan)
        db.get(Brief, brief_id).voiceover = {"lang": "en"}
        db.commit()
        state["ck"] = nar.context(db, plan)[3]
        v = nar.ensure_narration(db, plan)
    finally:
        registry.set_override(None)
    sents = [{"text": s["text"], "slot": (s["anchor"] or {}).get("slot"), "tags": []} for s in v["sentences"]]
    plain = nar.edit_narration(db, plan, sents, None, "same text")
    db.refresh(plan)
    assert plain["source"] == "user" and "window_overrides" not in plan.plan_meta  # no record: no key, as before
    assert not [i for i in svc.recheck(db, plan) if i["rule"] == "window_override"]
    k = next(i for i, s in enumerate(sents) if i > 0 and s["slot"])
    ev = {"sentence": k + 1, "slot": sents[k]["slot"], "take": {"seed": 33}, "measured_sec": 4.4,
          "predicted_sec": 4.45, "reason": "take evidence", "by": "manager"}
    with pytest.raises(svc.PlanningError, match="without evidence"):
        nar.edit_narration(db, plan, sents, None, "x", [{**ev, "take": {}}])
    nar.edit_narration(db, plan, sents, None, "with evidence", [ev])
    db.refresh(plan)
    rec = plan.plan_meta["window_overrides"]
    assert len(rec) == 1 and rec[0]["sentence"] == k + 1 and rec[0]["texts"] == [s["text"] for s in sents[:k + 1]]
    log = [e for e in plan.plan_meta["change_log"] if e["action"] == "window_override"]
    assert len(log) == 1 and log[0]["record"]["by"] == "manager" and log[0]["reason"] == "take evidence"
    rows = [i for i in svc.recheck(db, plan) if i["rule"] == "window_override"]
    assert len(rows) == 1 and rows[0]["level"] == "info" and "retired" not in rows[0]["message"]
    first = [{**sents[0], "text": sents[0]["text"].replace("go go", "so go", 1)}, *sents[1:]]
    if first[0]["text"] != sents[0]["text"]:  # a change before its sentence retires the stored record
        nar.edit_narration(db, plan, first, None, "warmer")
        db.refresh(plan)
        assert plan.plan_meta["window_overrides"] == []
