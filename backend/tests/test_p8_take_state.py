"""A rejected take is no current take, a punctuation edit makes a take stale, a shorter
replacement clip is refused unless allowed with a reason, window overrides have a logged cleanup path."""
import pytest

from app.p4_planning import service as svc
from tests.test_planning_e2e import _concept, _responder, av_video, library, queued  # noqa: F401  (fixtures)

SCRIPT = ["Dene bakalım, telefon düşer mi?", "Vexora’da düşmez."]
WORDS = [["Dene", 0.1, 0.3], ["bakalım,", 0.3, 0.8], ["telefon", 0.9, 1.3], ["düşer", 1.3, 1.6], ["mi?", 1.6, 1.9],
         ["Vexora’da", 2.0, 2.4], ["düşmez.", 2.4, 2.9]]


def _meta(words=WORDS, script=SCRIPT, **take):
    return {"audio": {"subtitle_source": "voiceover", "subtitles": {"words": words},
                      "voiceover": {"generated": True, "status": "generated", **take}},
            "voiceover": {"sentences": [{"text": t} for t in script]}}


def test_a_current_take_gives_its_words():
    assert svc.take_words(_meta()) == WORDS
    assert svc.take_words(_meta(script=["[curious] " + SCRIPT[0], SCRIPT[1]])) == WORDS  # tags are not spoken


def test_a_rejected_or_ungenerated_take_is_no_current_take():
    assert svc.take_words(_meta(rejected={"gate": "N-11", "status": "rejected (N-11)"})) is None
    assert svc.take_words(_meta(generated=False)) is None
    assert svc.take_words(_meta(rejected=None)) == WORDS  # audio writes rejected: None on a passing take


def test_the_reads_closing_mark_does_not_make_the_take_stale():
    assert svc.take_words(_meta(words=WORDS[:-1] + [["düşmez", 2.4, 2.9]])) is not None


@pytest.mark.parametrize("script", [
    ["Dene bakalım. Telefon düşer mi?", "Vexora’da düşmez."],  # a comma made a full stop
    ["Dene bakalım, telefon düşer mi", "Vexora’da düşmez."],  # a question mark dropped
    ["Dene bakalım, telefon düşer mi!", "Vexora’da düşmez."],
])
def test_a_punctuation_edit_makes_the_take_stale(script):
    assert svc.take_words(_meta(script=script)) is None


def test_a_mark_the_aligner_split_off_belongs_to_the_word_before():
    split = WORDS[:4] + [["mi", 1.6, 1.85], ["?", 1.85, 1.9]] + WORDS[5:]
    assert svc.take_words(_meta(words=split)) == split


def _built(client, library, db):  # noqa: F811
    from app.core.llm import registry
    from app.core.llm.fake import FakeProvider
    from app.models import Plan

    h, _, brief_id, _ = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}, words=False), "plan_concept": _concept})
    registry.set_override(lambda task, fb: fake)
    try:
        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={"concept": "none"}).json()["plan_id"]
        plan = db.get(Plan, plan_id)
        svc.build_plan(db, plan)
    finally:
        registry.set_override(None)
    return h, plan


def test_a_shorter_replacement_clip_is_refused_unless_allowed_with_a_reason(client, library, queued, db):  # noqa: F811
    from app.models import Clip

    h, plan = _built(client, library, db)
    slots = [s for _, s in svc.plan_slots(db, plan)]
    s0, s1 = slots[0], slots[1]
    length = s0.out_point - s0.in_point
    other = db.get(Clip, s1.clip_id)
    other.end_time = round(other.start_time + length - 0.4, 3)  # 0.4 s shorter than slot 1
    db.commit()
    bad = client.patch(f"/api/slots/{s0.slot_id}", headers=h, json={"clip_id": other.clip_id})
    assert bad.status_code == 409 and "0.400 s shorter than the slot" in bad.json()["detail"]
    no_reason = client.patch(f"/api/slots/{s0.slot_id}", headers=h, json={"clip_id": other.clip_id,
                                                                          "allow_shorter": True})
    assert no_reason.status_code == 409
    ok = client.patch(f"/api/slots/{s0.slot_id}", headers=h,
                      json={"clip_id": other.clip_id, "allow_shorter": True, "reason": "the only shot of the base"})
    assert ok.status_code == 200
    log = [e for e in ok.json()["change_log"] if e["action"] == "replace_clip"][-1]
    assert log["slot_shortened"] == {"from_sec": round(length, 3), "to_sec": round(length - 0.4, 3)}


def test_window_overrides_are_removed_with_a_reason_and_logged(client, library, queued, db):  # noqa: F811
    from app.p4_planning import narration as nar

    h, plan = _built(client, library, db)
    recs = [{"sentence": 2, "slot": 3, "reason": "take evidence"}, {"sentence": 4, "slot": 5, "reason": "x"}]
    plan.plan_meta = {**plan.plan_meta, "window_overrides": recs}
    db.commit()
    with pytest.raises(svc.PlanningError, match="reason is required"):
        nar.drop_window_overrides(db, plan, None, "  ")
    r = client.post(f"/api/plans/{plan.plan_id}/window-overrides/drop", headers=h,
                    json={"reason": "stale: a newer take", "sentences": [2]})
    assert r.status_code == 200 and r.json()["removed"] == [recs[0]]
    db.refresh(plan)
    assert plan.plan_meta["window_overrides"] == [recs[1]]
    log = [e for e in plan.plan_meta["change_log"] if e["action"] == "window_override_removed"]
    assert log[-1]["record"] == recs[0] and log[-1]["reason"] == "stale: a newer take"
    assert client.post(f"/api/plans/{plan.plan_id}/window-overrides/drop", headers=h,
                       json={"reason": "again", "sentences": [2]}).status_code == 409
