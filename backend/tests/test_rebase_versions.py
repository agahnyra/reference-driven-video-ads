"""PQ-14 rebase_versions: a plan's settings_versions are re-stamped at the current
settings only when it passes unchanged (recheck, the stored narration, the same template); the editor's storyboard is
never touched and nothing calls a model."""
import pytest

from app.models import Plan
from tests.test_planning_e2e import _concept, _responder, av_video, library, queued  # noqa: F401


@pytest.fixture
def built(client, library, queued, db):  # noqa: F811
    from app.core.llm import registry
    from app.core.llm.fake import FakeProvider
    from app.p4_planning import service as svc

    h, pid, brief_id, clips = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept})
    registry.set_override(lambda task, fb: fake)
    try:
        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={"concept": "none"}).json()["plan_id"]
        svc.build_plan(db, db.get(Plan, plan_id))
    finally:
        registry.set_override(None)
    plan = db.get(Plan, plan_id)
    stamps = {**plan.plan_meta["settings_versions"], "templates": "0.1"}  # as if built at an older templates.json
    plan.plan_meta = {**plan.plan_meta, "settings_versions": stamps}
    db.commit()
    return plan, fake


def _storyboard(db, plan):
    from app.p4_planning.service import plan_slots

    return [(s.clip_id, s.in_point, s.out_point, s.on_screen_text) for _, s in plan_slots(db, plan)]


def test_an_unchanged_plan_is_restamped_and_logged(built, db):
    from app.p4_planning import service as svc

    plan, fake = built
    calls, before = len(fake.calls), _storyboard(db, plan)
    assert svc.template_differences(db, plan) == {}  # the current settings give the stored template
    r = svc.rebase_versions(db, plan, None, "PQ-14: one settings state for the final set")
    assert r["stamped"] and r["errors"] == [] and r["changed"] == {"templates": ["0.1", r["to"]["templates"]]}
    db.refresh(plan)
    assert plan.plan_meta["settings_versions"] == svc.settings_versions()
    log = plan.plan_meta["change_log"][-1]
    assert log["action"] == "rebase_versions" and log["from"]["templates"] == "0.1"
    assert log["reason"] == "PQ-14: one settings state for the final set"
    assert log["gate"] is None and "take_built_at" not in log  # the gate is logged (no narration here)
    assert _storyboard(db, plan) == before and len(fake.calls) == calls  # storyboard untouched, no model call


def test_a_plan_the_current_settings_would_change_keeps_its_stamps(built, db):
    from app.p4_planning import service as svc

    plan, _ = built
    tmpl = plan.plan_meta["template"]
    slots = [{**tmpl["slots"][0], "max_sec": tmpl["slots"][0]["max_sec"] + 1.0}, *tmpl["slots"][1:]]
    plan.plan_meta = {**plan.plan_meta, "template": {**tmpl, "slots": slots}}  # built under other settings
    db.commit()
    r = svc.rebase_versions(db, plan, None, "PQ-14")
    assert not r["stamped"] and list(r["differs"]) == ["slot 1"] and "max_sec" in r["differs"]["slot 1"]
    db.refresh(plan)
    assert plan.plan_meta["settings_versions"]["templates"] == "0.1"
    assert not [e for e in plan.plan_meta.get("change_log", []) if e["action"] == "rebase_versions"]


def test_a_plan_with_an_error_keeps_its_stamps(built, db):
    from app.p4_planning import service as svc

    plan, _ = built
    first = svc.plan_slots(db, plan)[0][1]
    first.out_point = first.in_point  # rule_2_bounds: still critical in selection 1.80 (headline rules advise)
    r = svc.rebase_versions(db, plan, None, "PQ-14")
    assert not r["stamped"] and any(e.startswith("rule_2:") for e in r["errors"])
    db.refresh(plan)
    assert plan.plan_meta["settings_versions"]["templates"] == "0.1"


def test_an_approved_plan_is_restamped_in_place(built, db):
    """Stamp only: status, approval time and timing stay, no second approve logged."""
    from app.p4_planning import service as svc

    plan, _ = built
    plan.status = "approved"
    plan.plan_meta = {**plan.plan_meta, "timing": {**plan.plan_meta.get("timing", {}), "plan_approved": "T0"}}
    db.commit()
    actions = [e["action"] for e in plan.plan_meta.get("change_log", [])]
    r = svc.rebase_versions(db, plan, None, "PQ-14: one HEAD")
    assert r["stamped"] and r["errors"] == []
    db.refresh(plan)
    assert plan.status == "approved" and plan.plan_meta["timing"]["plan_approved"] == "T0"
    assert plan.plan_meta["settings_versions"] == svc.settings_versions()
    assert [e["action"] for e in plan.plan_meta["change_log"]] == [*actions, "rebase_versions"]


def test_an_approved_plan_with_an_error_stays_approved_and_unstamped(built, db):
    from app.p4_planning import service as svc

    plan, _ = built
    plan.status = "approved"
    first = svc.plan_slots(db, plan)[0][1]
    first.out_point = first.in_point  # rule_2_bounds: still critical in selection 1.80 (headline rules advise)
    r = svc.rebase_versions(db, plan, None, "PQ-14")
    assert not r["stamped"] and r["errors"]
    db.refresh(plan)
    assert plan.status == "approved" and plan.plan_meta["settings_versions"]["templates"] == "0.1"


@pytest.mark.parametrize("key", ["role_weights", "feature_scoring", "llm", "clip_rules"])
def test_a_plan_built_under_other_generation_settings_needs_a_rebuild(built, db, key):
    """Golden (PQ-14): clips were scored and chosen under these settings; no stamp, no write."""
    from app.p4_planning import service as svc

    plan, _ = built
    plan.plan_meta = {**plan.plan_meta, "settings_versions": {**plan.plan_meta["settings_versions"], key: "0.0"}}
    db.commit()
    log = list(plan.plan_meta.get("change_log", []))
    r = svc.rebase_versions(db, plan, None, "PQ-14")
    assert not r["stamped"] and r["rebuild"] == [key] and any(e.startswith("rebuild needed") for e in r["errors"])
    db.refresh(plan)
    assert plan.plan_meta["settings_versions"][key] == "0.0" and plan.plan_meta.get("change_log", []) == log


def test_a_rejected_plan_is_not_rebased(built, db):
    from app.p4_planning import service as svc

    plan, _ = built
    plan.status = "rejected"
    with pytest.raises(svc.PlanningError):
        svc.rebase_versions(db, plan, None, "PQ-14")


@pytest.mark.parametrize("source,tags_required", [("user", False), ("model", True)])
def test_the_stored_script_is_validated_as_it_was_accepted(built, db, monkeypatch, source, tags_required):
    """UC12: an editor's script carries no delivery tag (edit_narration validates it with require_tags off); the
    model's script must keep its tags. The rebase validates each the same way."""
    from types import SimpleNamespace as NS

    from app.p4_planning import narration as nar
    from app.p4_planning import service as svc

    plan, _ = built
    seen = []
    monkeypatch.setattr(nar, "stored", lambda p: {"source": source, "sentences": [{"text": "Play now."}]})
    monkeypatch.setattr(nar, "context", lambda d, p: (None, [], None, NS(require_tags=True), None))
    monkeypatch.setattr(nar, "_sentences_of", lambda v, slots: [])
    monkeypatch.setattr(nar, "critical", lambda ans, ck: seen.append(ck.require_tags) or [])
    assert svc.rebase_versions(db, plan, None, "PQ-14")["stamped"] and seen == [tags_required]


# With a current take the narration is judged on the take (recheck + the render N-13 say_show on the take words),
# not by the pre-take estimate it replaced.
ESTIMATE_ONLY = [
    "slots [6] need a sentence that starts on them (the hook, each headline slot, the call to action on the last slot)",
    "the script reads about 14.5 s (15.1 s at a 4% slower take) with its 5 sentence pauses; 14.7 s fit the 15 s video "
    "at 6.857 syllables per second: cut about 3 syllables",
]


def _script(monkeypatch, nar, estimate_error):
    monkeypatch.setattr(nar, "stored", lambda p: {"source": "user", "sentences": [{"text": "Play now."}]})
    monkeypatch.setattr(nar, "context", lambda d, p: (None, [], None, __import__("types").SimpleNamespace(
        require_tags=False), None))
    monkeypatch.setattr(nar, "_sentences_of", lambda v, slots: [])
    monkeypatch.setattr(nar, "critical", lambda ans, ck: [estimate_error])  # the rebase gate: critical only


@pytest.mark.parametrize("estimate_error", ESTIMATE_ONLY, ids=["mid_sentence_headline", "scaled_rate_script"])
def test_a_post_take_plan_is_judged_on_its_take_not_the_estimate(built, db, monkeypatch, estimate_error):
    """Golden: a headline on a word in mid-sentence ('Egilmezsin') and a script sized at a measured voice rate
    (x1.048, x1.0825) fail the pre-take estimate; with a current take that passes recheck and say_show the
    plan is stamped and the estimate is not consulted."""
    from app.p4_planning import narration as nar
    from app.p4_planning import service as svc

    plan, _ = built
    _script(monkeypatch, nar, estimate_error)
    monkeypatch.setattr(svc, "take_words", lambda meta: [["Play", 0.1, 0.4], ["now.", 0.45, 0.8]])
    seen = []
    monkeypatch.setattr(svc, "take_say_show_errors", lambda d, p, w: seen.append(w) or [])
    r = svc.rebase_versions(db, plan, None, "PQ-14: one HEAD")
    # recheck's render mirror runs the take's say_show too (say_show_take), on the same words
    assert r["stamped"] and r["gate"] == "take" and r["errors"] == [] and seen and all(
        w == [["Play", 0.1, 0.4], ["now.", 0.45, 0.8]] for w in seen)
    db.refresh(plan)
    assert plan.plan_meta["settings_versions"] == svc.settings_versions()


@pytest.mark.parametrize("estimate_error", ESTIMATE_ONLY, ids=["mid_sentence_headline", "scaled_rate_script"])
def test_without_a_current_take_the_estimate_still_decides(built, db, monkeypatch, estimate_error):
    from app.p4_planning import narration as nar
    from app.p4_planning import service as svc

    plan, _ = built
    _script(monkeypatch, nar, estimate_error)
    monkeypatch.setattr(svc, "take_words", lambda meta: None)  # no take, or a stale one (the script changed)
    r = svc.rebase_versions(db, plan, None, "PQ-14")
    assert not r["stamped"] and r["gate"] == "estimate" and r["errors"] == [f"narration: {estimate_error}"]
    db.refresh(plan)
    assert plan.plan_meta["settings_versions"]["templates"] == "0.1"


def test_a_take_that_fails_say_show_keeps_its_stamps(built, db, monkeypatch):
    """The take path calls the render qa.n13_say_show on the plan's output timeline up to the end card; a failed row
    refuses the stamp and is named."""
    from app.p4_planning import narration as nar
    from app.p4_planning import service as svc
    from app.p5_render import qa

    plan, _ = built
    _script(monkeypatch, nar, "never consulted")
    words = [["Play", 0.1, 0.4], ["now.", 0.45, 0.8]]
    monkeypatch.setattr(svc, "take_words", lambda meta: words)
    calls = []

    def fake(rep, w, card, facts, shows, overrides, cfg, marks=None):
        calls.append((rep, w, card))
        return {"pass": False, "rows": [{"sentence": 1, "fact": "Grip arms hold the phone.", "share": 0.37,
                                         "min_share": 0.7, "pass": False}]}

    monkeypatch.setattr(qa, "n13_say_show", fake)
    r = svc.rebase_versions(db, plan, None, "PQ-14")
    assert not r["stamped"] and r["gate"] == "take"
    assert r["errors"] == ["say_show (take): sentence 1: 'Grip arms hold the phone.' is shown 0.37 of its spoken time "
                           "(at least 0.7)"]
    rep, w, card = calls[0]
    planned = svc.planned_from_db(db, plan)
    assert w == words and len(rep["slots"]) == len(planned) and rep["slots"][0]["output_in"] == 0.0
    assert abs(rep["slots"][-1]["output_out"] - sum(p.length for p in planned)) < 1e-6
    assert card is None or 0.0 < card <= rep["slots"][-1]["output_out"]
    db.refresh(plan)
    assert plan.plan_meta["settings_versions"]["templates"] == "0.1"


def test_a_template_the_current_settings_cannot_build_is_a_difference(built, db, monkeypatch):
    """Golden: the stored concept is no longer made for the brief's goal; the rebase reports it and keeps
    the stamps instead of raising."""
    from app.p4_planning import service as svc

    plan, _ = built

    def boom(d, p):
        raise ValueError("concept 'payoff_first' is not made for goal 'awareness' (['sharing', 'skippable'])")

    monkeypatch.setattr(svc, "template_differences", boom)
    r = svc.rebase_versions(db, plan, None, "PQ-14")
    assert not r["stamped"] and list(r["differs"]) == ["template"]
    assert "payoff_first" in r["differs"]["template"][1]
    db.refresh(plan)
    assert plan.plan_meta["settings_versions"]["templates"] == "0.1"


def _concept_changed(plan, reason="Manager decision D 2026-12-14: steps order cannot hold on this footage"):
    con = plan.plan_meta.get("concept") or {}
    entry = {"action": "concept_change", "type": "concept_change", "at": "2026-12-14T00:32:33+00:00",
             "from": {"concept": "demo_howto", "hook_angle": "howto"},
             "to": {"concept": con.get("concept"), "hook_angle": con.get("hook_angle")}, "reason": reason}
    plan.plan_meta = {**plan.plan_meta, "change_log": [*(plan.plan_meta.get("change_log") or []), entry]}


def _no_template(monkeypatch, svc):
    def boom(d, p):
        raise ValueError("concept 'payoff_first' is not made for goal 'awareness' (['sharing', 'skippable'])")

    monkeypatch.setattr(svc, "template_differences", boom)


def test_a_logged_manual_concept_change_is_a_known_difference(built, db, monkeypatch):
    """Golden: the editor's logged concept_change explains why the current settings
    cannot rebuild the template; the versions are stamped and the difference is reported and logged."""
    from app.p4_planning import service as svc

    plan, _ = built
    _concept_changed(plan)
    db.commit()
    _no_template(monkeypatch, svc)
    r = svc.rebase_versions(db, plan, None, "PQ-14: one HEAD")
    assert r["stamped"] and r["differs"] == {} and "payoff_first" in r["known"]["template"][1]
    assert r["known"]["concept_change"]["from"] == {"concept": "demo_howto", "hook_angle": "howto"}
    db.refresh(plan)
    assert plan.plan_meta["settings_versions"] == svc.settings_versions()
    log = plan.plan_meta["change_log"][-1]
    assert log["action"] == "rebase_versions" and "template" in log["known_differences"]


@pytest.mark.parametrize("case", ["no_reason", "other_concept", "field_difference", "recheck_error"])
def test_a_concept_change_does_not_cover_anything_else(built, db, monkeypatch, case):
    from app.p4_planning import service as svc

    plan, _ = built
    _concept_changed(plan, reason="" if case == "no_reason" else "Manager decision D")
    if case == "other_concept":
        log = plan.plan_meta["change_log"]
        plan.plan_meta = {**plan.plan_meta, "change_log": [*log[:-1], {**log[-1], "to": {"concept": "testimonial"}}]}
    db.commit()
    if case == "field_difference":
        monkeypatch.setattr(svc, "template_differences", lambda d, p: {"slot 1": {"max_sec": [2.0, 3.0]}})
    else:
        _no_template(monkeypatch, svc)
    if case == "recheck_error":
        first = svc.plan_slots(db, plan)[0][1]
        first.out_point = first.in_point  # a critical recheck error (rule_2_bounds, selection 1.80)
    r = svc.rebase_versions(db, plan, None, "PQ-14")
    assert not r["stamped"]
    db.refresh(plan)
    assert plan.plan_meta["settings_versions"]["templates"] == "0.1"
