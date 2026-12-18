"""A rejected take leaves no fit behind: the voice-led cuts of a take that is then rejected (N-11 / N-2) go back to
the lengths before the take in a draft plan; an accepted take keeps its fit."""

from types import SimpleNamespace

from app.p4_planning.audio import service as svc


def _setup(monkeypatch, status, result):
    slots = [SimpleNamespace(slot_id=1, out_point=1.5), SimpleNamespace(slot_id=2, out_point=3.0)]
    log, checks = [], []

    def take(db, plan, a, tl, lines):
        slots[0].out_point, slots[1].out_point = 2.04, 3.2  # the take's voice-led fit
        return dict(result)

    monkeypatch.setattr(svc, "_voiceover_take", take)
    monkeypatch.setattr(svc, "_log", lambda plan, uid, action, **kv: log.append((action, kv)))
    monkeypatch.setattr(svc, "recheck", lambda db, plan: checks.append(plan))
    db = SimpleNamespace(flush=lambda: None)
    plan = SimpleNamespace(status=status)
    return db, plan, slots, log, checks, [{"slot": x} for x in slots]


def test_a_rejected_take_puts_the_fit_back(monkeypatch):
    rej = {"status": "rejected (N-11): no take passed the listener", "rejected": {"gate": "N-11"}}
    db, plan, slots, log, checks, tl = _setup(monkeypatch, "draft", rej)
    out = svc._voiceover(db, plan, None, tl, [])
    assert [s.out_point for s in slots] == [1.5, 3.0] and out["fit_reverted"] == [1, 2]
    assert log[0][0] == "voiceover_fit_reverted" and "rejected (N-11)" in log[0][1]["reason"] and checks


def test_an_accepted_take_or_an_approved_plan_keeps_it(monkeypatch):
    db, plan, slots, log, _, tl = _setup(monkeypatch, "draft", {"status": "generated"})
    assert "fit_reverted" not in svc._voiceover(db, plan, None, tl, []) and slots[0].out_point == 2.04 and not log
    rej = {"status": "rejected (N-2): the take does not fit the video", "rejected": {"gate": "N-2"}}
    db, plan, slots, log, _, tl = _setup(monkeypatch, "approved", rej)
    assert "fit_reverted" not in svc._voiceover(db, plan, None, tl, []) and slots[0].out_point == 2.04 and not log
