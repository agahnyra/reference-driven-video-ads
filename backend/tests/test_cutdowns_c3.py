"""Duration cutdowns are their own
plans (parent_plan_id, variation_axis duration), derived by code from a ready parent, total exactly the target; the
6 s bumper is hook -> climax -> closing, narrated on the closing only."""
from types import SimpleNamespace as NS

import pytest

from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from app.core.rules import load_settings
from app.p4_planning import cutdowns as cd
from app.p4_planning import template as tpl
from app.p4_planning.service import grid_template, target_sec_of
from tests.test_concepts import _lib
from tests.test_planning_e2e import _concept, _responder, av_video, library, queued  # noqa: F401

CFG = load_settings("templates").get("cutdowns")


def test_setting_has_a_source():
    t = load_settings("templates")
    assert tuple(map(int, t.version.split("."))) >= (2, 6) and CFG["targets"] == [6, 15, 20, 30, 60]
    assert t.source("cutdowns").startswith("platform practice")
    assert CFG["bumper"]["voiceover_roles"] == ["closing"] and CFG["bumper"]["closing_min_sec"] >= 2.2


def test_bumper_template_is_hook_climax_closing_on_the_parents_tempo():
    t = grid_template(tpl.bumper("conversion", 6, CFG["bumper"], "demo_howto"), 2.2, profile_bpm=120)
    assert [s.role for s in t.slots] == ["hook", "climax", "closing"] and t.total == pytest.approx(6.0, abs=1e-6)
    assert t.slots[-1].duration >= 2.2 and t.grid["bpm"] == 120
    assert tpl.concept_of(t) == "demo_howto" and all(s.min_sec <= s.duration <= s.max_sec for s in t.slots)
    assert not any(s.number or s.callback_of is not None for s in t.slots)


def test_the_bumper_closing_leaves_the_end_card_its_qa_minimum():
    """A 2.2 s closing gave a 1.4 s card (clean_bold 1.8 s, min_clip 0.8 s), under PQ-10."""
    from app.p4_planning.service import end_card_cut_len

    card = {"enabled": True, "sec": 1.8, "min_clip_sec": 0.8}
    need = load_settings("qa").get("pq_observed")["PQ-10"]["min_card_sec"]
    assert cd.card_room(card) == round(min(1.8, need) + 0.8, 3) and cd.card_room({"enabled": False}) == 0.0
    t = cd.cutdown_template(NS(goal="conversion", cta_text=None), {"audio": {"cut_grid": {"bpm": 120}}}, 6.0, CFG,
                            card)
    assert end_card_cut_len(t.slots[-1].duration, card) >= need - 1e-6 and t.total == pytest.approx(6.0, abs=1e-6)


def test_keep_slots_by_role():
    parent = [("hook", 4.0), ("feature", 4.1), ("feature", 4.6), ("feature", 4.2), ("climax", 4.0), ("climax", 4.9),
              ("closing", 4.0), ("closing", 4.3)]
    assert cd.keep_slots(["hook", "climax", "closing"], parent, CFG["keep"]) == [0, 5, 7]  # best climax, last close
    assert cd.keep_slots(["hook", "feature", "feature", "closing"], parent, CFG["keep"]) == [0, 2, 3, 7]
    longer = cd.keep_slots(["hook", "hook", "feature", "closing"], parent[:2] + parent[-1:], CFG["keep"])
    assert longer == [0, None, 1, 2]  # a role the parent has fewer of is filled from the library


def test_cut_window_keeps_the_parents_moment_inside_the_clip():
    c = _lib(1, length=6.0)[0]  # 0-6 s
    assert cd.cut_window(1.0, c, 2.0) == (1.0, 3.0)
    assert cd.cut_window(5.0, c, 2.0) == (4.0, 6.0)  # moved back to stay inside
    assert cd.cut_window(0.0, c, 6.5) is None


def test_a_cutdown_is_checked_against_its_own_length():
    brief = NS(target_sec=20)
    assert target_sec_of(NS(plan_meta={"cutdown": {"target_sec": 6.0}}), brief) == 6.0
    assert target_sec_of(NS(plan_meta={}), brief) == 20.0


def test_bumper_of_a_built_plan_end_to_end(client, library, queued, db):  # noqa: F811
    from app.models import Plan, Slot
    from app.p4_planning.service import build_plan, plan_slots

    h, pid, brief_id, clips = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept})
    registry.set_override(lambda task, fb: fake)
    try:
        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={"concept": "none"}).json()["plan_id"]
        build_plan(db, db.get(Plan, plan_id))
    finally:
        registry.set_override(None)
    calls = len(fake.calls)

    assert client.post(f"/api/plans/{plan_id}/cutdowns", headers=h, json={"targets": [7]}).status_code == 422
    r = client.post(f"/api/plans/{plan_id}/cutdowns", headers=h, json={"targets": [6]})
    assert r.status_code == 202 and queued[-1][0] == "app.p4_planning.cutdowns.cutdown_job"
    cid = r.json()[0]["plan_id"]
    assert client.post(f"/api/plans/{plan_id}/cutdowns", headers=h, json={"targets": [6]}).status_code == 422  # twice
    plan = db.get(Plan, cid)
    assert plan.parent_plan_id == plan_id and plan.variation_axis == "duration"
    cd.build_cutdown(db, plan)
    assert len(fake.calls) == calls  # no model call

    db.refresh(plan)
    meta = plan.plan_meta
    assert meta["status"] == "ready" and plan.total_sec == pytest.approx(6.0, abs=1e-6)
    rows = plan_slots(db, plan)
    assert [seq.role for seq, _ in rows] == ["hook", "climax", "closing"]
    parent_clips = {s.clip_id for _, s in plan_slots(db, db.get(Plan, plan_id))}
    assert {s.clip_id for _, s in rows} <= parent_clips  # a shorter cut keeps the parent's clips
    assert all(s.rationale.startswith(f"Cutdown of plan {plan_id}") for _, s in rows)
    assert all(s.on_screen_text is None for _, s in rows[1:])  # bumper: a headline on the hook only
    assert meta["concept"]["voiceover_roles"] == ["closing"] and meta["cutdown"]["bumper"] is True
    assert meta["cutdown"]["kept"][0] == 0 and meta["cutdown"]["rules"].startswith("templates@")
    assert meta["template"]["source"].startswith("goal:sharing/bumper")
    assert (meta["audio"]["cut_grid"]["bpm"] == db.get(Plan, plan_id).plan_meta["audio"]["cut_grid"]["bpm"])
    p = client.get(f"/api/plans/{cid}", headers=h).json()
    assert p["target_sec"] == 6.0 and p["cutdown"]["parent_plan_id"] == plan_id
    assert not [i for i in meta["issues"] if i["level"] == "error" and i["rule"] == "check_total"]
    assert not [i for i in meta["issues"] if i["level"] == "error"]  # warnings only (solid-colour test clips)
    assert db.query(Slot).count() > 0


def test_a_full_length_plan_leaves_the_end_card_its_qa_minimum(monkeypatch):
    """card_room sizes every plan's last closing slot, not only the cutdowns', so a 2.2 s closing no longer gives a
    1.4 s card under PQ-10."""
    from app.p4_planning import service as svc
    from app.p4_planning.service import end_card_cut_len

    monkeypatch.setattr(svc, "profile_template", lambda db, brief: None)
    brief = NS(goal="conversion", target_sec=20, profile_id=None, cta_text=None, voiceover=None)
    card = {"enabled": True, "sec": 1.8, "min_clip_sec": 0.8}
    need = load_settings("qa").get("pq_observed")["PQ-10"]["min_card_sec"]
    for concept in ("demo_howto", "three_reasons"):
        t = svc.build_template(None, brief, "instagram_reels", "build", concept, card)
        last = t.slots[-1]
        assert last.role == "closing" and last.duration >= svc.card_room(card) - 1e-6
        assert end_card_cut_len(last.duration, card) >= need - 1e-6 and t.total == pytest.approx(20.0, abs=1e-6)
    assert cd.card_room is svc.card_room and svc.card_room(None) == 0.0
