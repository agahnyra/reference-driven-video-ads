"""audio 1.97: an N-11 rejection naming narration_flow gets one model rewrite (planning) and one more build per job.
Another rejection, an editor's script or the setting off change nothing; a second rejection fails the job."""
from types import SimpleNamespace

import pytest

from app.core import rules
from app.p4_planning import narration
from app.p4_planning.audio import service as svc

N11 = {"gate": "N-11", "reason": "no take passed", "takes": [
    {"seed": 11, "failed": ["narration_flow"]}, {"seed": 22, "failed": ["narration_flow"]},
    {"seed": 33, "failed": ["delivery"]}]}


def test_flow_feedback_names_the_takes_and_the_placed_read():
    assert "2 of 3 takes" in svc.flow_feedback(N11)
    placed = {"gate": "N-11", "failed": ["narration_flow"], "verdicts": []}
    assert "placed on the timeline" in svc.flow_feedback(placed)
    assert svc.flow_feedback({"gate": "N-11", "takes": [{"failed": ["delivery"]}]}) is None
    assert svc.flow_feedback({"gate": "N-2"}) is None and svc.flow_feedback(None) is None


def test_final_rejection_keeps_the_failed_parts():
    rej = svc.final_rejection({"pass": False, "observed": True, "failed": ["narration_flow"], "file": "f",
                               "verdicts": []})
    assert rej["failed"] == ["narration_flow"] and svc.flow_feedback(rej)


class _DB:
    def __init__(self, plan):
        self.plan, self.commits = plan, 0

    def get(self, _m, _pid):
        return self.plan

    def commit(self):
        self.commits += 1

    def rollback(self):
        pass

    def close(self):
        pass


def _plan(source="model", rej=N11):
    return SimpleNamespace(plan_id=181, plan_meta={"voiceover": {"source": source, "text": "Bir. Iki."},
                                                   "audio": {"voiceover": {"rejected": rej}}})


@pytest.fixture
def env(monkeypatch):
    seen = {"rewrites": [], "builds": 0, "logs": []}

    def rewrite(db, plan, fb):
        seen["rewrites"].append(fb)
        plan.plan_meta["voiceover"] = {**plan.plan_meta["voiceover"], "text": "Bir ve iki."}
        return plan.plan_meta["voiceover"]

    monkeypatch.setattr(narration, "rewrite_for_listener", rewrite, raising=False)
    monkeypatch.setattr(svc, "_log", lambda plan, uid, kind, **kv: seen["logs"].append(kind))
    return seen


def test_a_flow_rejection_of_a_model_script_is_rewritten_once(env):
    plan = _plan()
    rec = svc.flow_rewrite(_DB(plan), plan)
    assert len(env["rewrites"]) == 1 and "2 of 3 takes" in env["rewrites"][0]
    assert env["logs"] == ["narration_flow_rewrite"] and rec["script_before"] != rec["script_after"]
    assert plan.plan_meta["audio"]["flow_rewrite"]["trigger"] == "N-11 narration_flow"


@pytest.mark.parametrize("plan", [_plan(source="user"),
                                  _plan(rej={"gate": "N-11", "takes": [{"failed": ["delivery"]}]}), _plan(rej=None)])
def test_no_rewrite_for_an_editor_script_or_another_rejection(env, plan):
    assert svc.flow_rewrite(_DB(plan), plan) is None and env["rewrites"] == [] and env["logs"] == []


def test_setting_off_changes_nothing(env, monkeypatch):
    real = rules.load_settings

    def off(name, *a, **k):
        s = real(name, *a, **k)
        if name != "audio":
            return s
        vd = s.get("voiceover_delivery")
        vd = {**vd, "listener": {**vd["listener"], "flow_rewrite": {"enabled": False}}}
        return SimpleNamespace(get=lambda key, *d: vd if key == "voiceover_delivery" else s.get(key, *d))

    monkeypatch.setattr(svc, "load_settings", off)
    plan = _plan()
    assert svc.flow_rewrite(_DB(plan), plan) is None and env["rewrites"] == []


@pytest.mark.parametrize("second, status", [(None, "ready"), (N11, "failed")])
def test_the_job_builds_once_more_and_a_second_rejection_fails(env, monkeypatch, second, status):
    plan = _plan()
    db = _DB(plan)
    builds = []

    def build(db_, plan_, sub):
        builds.append(1)
        plan_.plan_meta["audio"]["voiceover"] = {"rejected": N11 if len(builds) == 1 else second}

    monkeypatch.setattr(svc, "guard", lambda d: d, raising=False)
    monkeypatch.setattr("app.p4_planning.audio.meta_merge.guard", lambda d: d)
    monkeypatch.setattr(svc, "SessionLocal", lambda: db)
    monkeypatch.setattr(svc, "build_ai_audio", build)
    monkeypatch.setattr(svc, "after_take", lambda db_, plan_: None)
    svc.build_ai_audio_job(181)
    a = plan.plan_meta["audio"]
    assert len(builds) == 2 and len(env["rewrites"]) == 1 and a["status"] == status
    assert a["flow_rewrite"]["result"] == ("passed" if second is None else "rejected")


def test_a_rejection_without_flow_is_not_rebuilt(env, monkeypatch):
    plan = _plan()
    db = _DB(plan)
    builds = []

    def build(db_, plan_, sub):
        builds.append(1)
        plan_.plan_meta["audio"]["voiceover"] = {"rejected": {"gate": "N-11", "takes": [{"failed": ["delivery"]}],
                                                              "reason": "delivery"}}

    monkeypatch.setattr("app.p4_planning.audio.meta_merge.guard", lambda d: d)
    monkeypatch.setattr(svc, "SessionLocal", lambda: db)
    monkeypatch.setattr(svc, "build_ai_audio", build)
    svc.build_ai_audio_job(181)
    assert len(builds) == 1 and env["rewrites"] == [] and plan.plan_meta["audio"]["status"] == "failed"


def test_plan_errors_keep_the_blocking_levels_only(monkeypatch):
    """audio 1.97: plan_errors follows selection issue_levels.blocking (rules.blocks), not a literal 'error'."""
    from app.p4_planning import rules as prules

    issues = [{"rule": "a", "level": "error", "slots": [1], "message": "m"},
              {"rule": "b", "level": "advisory_retry", "slots": [2], "message": "n"},
              {"rule": "c", "level": "warning", "slots": [3], "message": "o"}]
    monkeypatch.setattr(svc, "recheck", lambda db, plan: issues)
    assert [e["rule"] for e in svc.plan_errors(None, None)] == ["a"]
    monkeypatch.setattr(prules, "issue_levels", lambda cfg=None: {"blocking": ["error", "warning"], "retried": []})
    assert [e["rule"] for e in svc.plan_errors(None, None)] == ["a", "c"]
