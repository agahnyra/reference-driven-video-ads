"""One render request produces the whole video: missing audio, approval, music, then the render (UC13)."""
from types import SimpleNamespace

import pytest

from app.p5_render import service as rsvc


@pytest.fixture()
def steps(monkeypatch):
    """Run produce_job against a stub plan and record the steps it starts."""
    ran: list[str] = []
    plan = SimpleNamespace(plan_id=1, brief_id=1, status="draft", plan_meta={"status": "ready"})
    brief = SimpleNamespace(brief_id=1, audio_mode="ai", voiceover={"lang": "en"})
    db = SimpleNamespace(get=lambda model, _id: plan if model is rsvc.Plan else brief, commit=lambda: None,
                         rollback=lambda: None, refresh=lambda _p: None, close=lambda: None, scalar=lambda _q: None)
    ctl = SimpleNamespace(ran=ran, plan=plan, audio={"status": "ready", "voiceover": {"status": "generated"}})

    def build(_plan_id):
        ran.append("audio" if plan.status == "draft" else "audio on an approved plan")
        plan.plan_meta = {**plan.plan_meta, "audio": ctl.audio}

    def set_status(name, status):
        def run(_db, p, _user):
            ran.append(name)
            p.status = status
        return run

    monkeypatch.setattr(rsvc, "SessionLocal", lambda: db)
    monkeypatch.setattr(rsvc, "_wait_for_audio_build", lambda _id: None)
    monkeypatch.setattr(rsvc, "enqueue", lambda path, *a, **k: ran.append(path.rsplit(".", 1)[-1]))
    monkeypatch.setattr("app.p4_planning.audio.service.build_ai_audio_job", build)
    monkeypatch.setattr("app.p4_planning.service.approve", set_status("approve", "approved"))
    monkeypatch.setattr("app.p4_planning.service.reopen", set_status("reopen", "draft"))
    monkeypatch.setattr("app.p4_planning.audio.auto_music.after_approval", lambda *_a: ran.append("music"))
    return ctl


def test_draft_without_audio_runs_every_step_in_order(steps):
    rsvc.produce_job(1, "9:16", {}, 7)
    assert steps.ran == ["audio", "approve", "music", "render_job"]


def test_approved_plan_without_audio_is_completed_not_refused(steps):
    steps.plan.status = "approved"
    rsvc.produce_job(1, "9:16", {}, 7)
    assert steps.ran == ["reopen", "audio", "approve", "music", "render_job"]


def test_finished_audio_and_music_are_not_produced_again(steps):
    steps.plan.status = "approved"
    steps.plan.plan_meta["audio"] = {**steps.audio, "auto_music": {"status": "done"}}
    rsvc.produce_job(1, "9:16", {}, 7)
    assert steps.ran == ["render_job"]


def test_rejected_voiceover_stops_before_the_render_with_its_reason(steps):
    steps.audio = {"status": "failed", "error": "no take passed"}
    rsvc.produce_job(1, "9:16", {}, 7)
    assert steps.ran == ["audio"]
    assert steps.plan.plan_meta["render"]["status"] == "failed"
    assert "no take passed" in steps.plan.plan_meta["render"]["error"]
