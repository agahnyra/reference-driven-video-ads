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
        return {"ok": ctl.audio["status"] == "ready", "attempts": 1, "error": ctl.audio.get("error")}

    def set_status(name, status):
        def run(_db, p, _user):
            ran.append(name)
            p.status = status
        return run

    monkeypatch.setattr(rsvc, "SessionLocal", lambda: db)
    monkeypatch.setattr(rsvc, "_wait_for_audio_build", lambda _id: None)
    monkeypatch.setattr(rsvc, "enqueue", lambda path, *a, **k: ran.append(path.rsplit(".", 1)[-1]))
    monkeypatch.setattr("app.p4_planning.audio.service.produce_audio", build)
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


@pytest.mark.parametrize(("source", "changed", "expected"), [
    ("model", True, ["reopen", "audio", "approve", "music", "render_job"]),
    ("model", False, ["render_job"]),
    ("user", True, ["render_job"]),  # the editor's words are kept
])
def test_changed_storyboard_gets_a_new_voiceover(steps, monkeypatch, source, changed, expected):
    from app.p4_planning import narration

    monkeypatch.setattr(narration, "context", lambda _db, _p: (SimpleNamespace(cta_text="Go"), [], [], None, None))
    current = narration.fingerprint([], [], "Go")
    steps.plan.status = "approved"
    steps.plan.plan_meta.update(
        audio={**steps.audio, "auto_music": {"status": "done"}},
        voiceover={"mode": narration.MODE, "source": source, "storyboard": "before the edit" if changed else current})
    rsvc.produce_job(1, "9:16", {}, 7)
    assert steps.ran == expected


def test_no_voice_at_all_stops_before_the_render_with_its_reason(steps):
    steps.audio = {"status": "failed", "error": "no provider"}
    rsvc.produce_job(1, "9:16", {}, 7)
    assert steps.ran == ["audio"]
    assert steps.plan.plan_meta["render"]["status"] == "failed"
    assert "no provider" in steps.plan.plan_meta["render"]["error"]


@pytest.fixture()
def builds(monkeypatch):
    """Run produce_audio over a scripted list of build results; ``rewrites`` records what the writer was told."""
    from app.p4_planning import narration
    from app.p4_planning.audio import service as asvc

    plan = SimpleNamespace(plan_id=1, status="draft", plan_meta={
        "voiceover": {"mode": narration.MODE, "source": "model", "sentences": [{"text": "Hi."}]}})
    db = SimpleNamespace(get=lambda *_a: plan, commit=lambda: None, rollback=lambda: None, close=lambda: None,
                         expire_all=lambda: None)
    ctl = SimpleNamespace(plan=plan, results=[], rewrites=[], run=lambda: asvc.produce_audio(1))

    def build(_plan_id, _source):
        plan.plan_meta = {**plan.plan_meta, "audio": ctl.results.pop(0)}

    monkeypatch.setattr(asvc, "SessionLocal", lambda: db)
    monkeypatch.setattr(asvc, "build_ai_audio_job", build)
    monkeypatch.setattr(asvc, "after_take", lambda *_a: None)
    monkeypatch.setattr(narration, "rewrite_for_listener",
                        lambda _db, _plan, text, trigger: ctl.rewrites.append(text))
    return ctl


GOOD = {"status": "ready", "voiceover": {"status": "generated", "generated": True}}
TOO_LONG = {"status": "failed", "error": "too long", "voiceover": {
    "status": "rejected (N-2)", "generated": True, "cap_usd": 1.0, "spent_usd": 0.1, "estimate_usd": 0.1,
    "rejected": {"gate": "N-2", "overrun_sec": 1.5, "reason": "too long"}}}


def test_rejected_read_is_rewritten_and_built_again(builds):
    builds.results = [TOO_LONG, GOOD]
    assert builds.run() == {"ok": True, "attempts": 2, "error": None}
    assert len(builds.rewrites) == 1 and "shorter" in builds.rewrites[0]


def test_provider_error_is_tried_again_without_a_new_script(builds):
    builds.results = [{"status": "failed", "error": "timeout"}, GOOD]
    assert builds.run()["ok"] and builds.rewrites == []


def test_last_take_is_used_with_its_finding_when_repairs_run_out(builds):
    builds.results = [TOO_LONG, TOO_LONG, TOO_LONG]
    assert builds.run()["ok"]
    audio = builds.plan.plan_meta["audio"]
    assert audio["status"] == "ready" and audio["voiceover"]["status"] == "generated"
    assert audio["voiceover"]["accepted_with"]["gate"] == "N-2" and "rejected" not in audio["voiceover"]


def test_many_short_sentences_are_sent_back_as_too_slow():
    from app.p4_planning import narration

    ck = SimpleNamespace(rate_floor=4.6, lang="en", cfg=narration.cfg_of())
    choppy = ["Look here.", "Pick a card.", "Lay a tile.", "Build a bridge.", "Cross it.", "Go on.", "Try it now."]
    assert "joining short sentences" in narration.slow_read_findings(choppy, ck)[0]
    assert narration.slow_read_findings(["Every single card you decide to carry changes the territory around you"],
                                        ck) == []
