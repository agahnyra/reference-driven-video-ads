"""after_take runs the planning post_take_fit on an accepted take and keeps its result. A rejected take, a rate-probe
stop or the setting off never calls it, and an exception never fails the take."""
from types import SimpleNamespace

import pytest

from app.core import rules
from app.p4_planning import post_take
from app.p4_planning.audio import service as svc


class _DB:
    def __init__(self, plan):
        self.plan, self.commits, self.rollbacks = plan, 0, 0

    def get(self, _model, _pid):
        return self.plan

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _plan(vo):
    return SimpleNamespace(plan_id=7, plan_meta={"audio": {"voiceover": vo}})


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def fake(db, plan, user_id, reason):
        seen.append((plan.plan_id, user_id, reason))
        return {"fixed": [{"slot_id": 3, "position": "top", "before": "Panele bastır", "after": "Bastır"}],
                "residual": [], "applied": True, "at": "t", "take": "b"}

    monkeypatch.setattr(post_take, "post_take_fit", fake)
    monkeypatch.setattr(svc, "_set_meta", lambda plan, **kv: plan.plan_meta["audio"].update(kv))
    return seen


def test_an_accepted_take_is_fitted_and_the_result_kept(calls):
    plan = _plan({"generated": True})
    db = _DB(plan)
    r = svc.after_take(db, plan)
    assert len(calls) == 1 and calls[0][:2] == (7, None) and r["applied"] is True
    assert plan.plan_meta["audio"]["post_take_fit"]["fixed"][0]["after"] == "Bastır" and db.commits == 1


@pytest.mark.parametrize("vo", [{"generated": True, "rejected": {"gate": "N-11"}}, {"generated": False},
                                {"generated": False, "rate_probe": {"stop": True}}, {}])
def test_no_accepted_take_never_calls_it(calls, vo):
    plan = _plan(vo)
    assert svc.after_take(_DB(plan), plan) is None and calls == [] and "post_take_fit" not in plan.plan_meta["audio"]


def test_an_exception_is_recorded_and_never_fails_the_take(calls, monkeypatch):
    def boom(*a):
        raise RuntimeError("bug")

    monkeypatch.setattr(post_take, "post_take_fit", boom)
    plan = _plan({"generated": True})
    db = _DB(plan)
    r = svc.after_take(db, plan)
    assert r["applied"] is False and r["error"] == "bug" and db.rollbacks == 1
    assert plan.plan_meta["audio"]["post_take_fit"]["error"] == "bug"


def test_off_changes_nothing(calls, monkeypatch):
    real = rules.load_settings

    def fake_load(name):
        s = real(name)
        if name != "audio":
            return s
        vd = dict(s.get("voiceover_delivery"))
        vd["post_take_fit"] = {**vd["post_take_fit"], "enabled": False}
        return SimpleNamespace(get=lambda k: vd if k == "voiceover_delivery" else s.get(k))

    monkeypatch.setattr(svc, "load_settings", fake_load)
    plan = _plan({"generated": True})
    assert svc.after_take(_DB(plan), plan) is None and calls == []
