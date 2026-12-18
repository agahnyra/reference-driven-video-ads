"""Music after approval (Off / Library / AI): choice resolution and API, code-only
library ranking, idempotence (same timing, user removal, user track, re-fit without new spend), the AI spend cap,
the render wait and the edit report (R8)."""
import json
import types

import pytest

from app.core import storage
from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from app.p4_planning.audio import auto_music as am
from tests.test_audio_e2e import _music_prompt_responder, _pulses
from tests.test_planning_e2e import _concept, _responder, av_video, library, queued  # noqa: F401  (fixtures)

LC = {"weights": {"tempo": 0.35, "length": 0.25, "shape": 0.15, "mood": 0.15, "source": 0.1},
      "tempo_tolerance_bpm": 20, "preferred_shapes": ["rising", "arc", "wave"], "short_track_factor": 0.7,
      "source_score": {"owned": 1.0, "library": 0.6, "generated": 0.4}}
OBS = [{"mood": "epic", "energy_shape": "rising", "has_vocals": "no", "intro": "medium", "ending": "sustained",
        "peak_section": "0", "rationale": "steady clicks"}]


@pytest.fixture(autouse=True)
def _on_grid_tempo(monkeypatch):
    """The synthetic pulse tracks are not made at the plans' grid tempo; the tempo rule (``tempo_check``) has its
    own tests below, so the other behaviours here run with every track on the grid tempo."""
    real = am.tempo_check
    monkeypatch.setattr(am, "tempo_check", lambda db_, plan, af_id: {"on_grid": True, "track_bpm": None,
                                                                     "grid_bpm": None, "why": "test"})
    return real


# ----------------------------------------------------------------------------- pure rules
def test_tempo_and_length_fit_and_score():
    assert am.tempo_fit(120, 120, 20) == 1.0
    assert am.tempo_fit(60, 120, 20) == 1.0            # half time is the same pulse
    assert am.tempo_fit(130, 120, 20) == 0.5
    assert am.tempo_fit(None, 120, 20) == 0.5          # unknown tempo: neutral
    assert am.length_fit(30, 20, 0.7) == 1.0
    assert am.length_fit(10, 20, 0.7) == 0.35          # loops: scaled down
    good = {"bpm": 112, "duration": 40, "shape": "rising", "mood": "epic", "origin": "owned"}
    s, parts = am.score_track(good, 112.6, 20.0, ["epic", "energetic"], LC)
    assert s == pytest.approx(0.35 * 0.97 + 0.25 + 0.15 + 0.15 + 0.1, abs=1e-3) and parts["mood"] == 1.0
    weak = {"bpm": 80, "duration": 12, "shape": "falling", "mood": "calm", "origin": "library"}
    assert am.score_track(weak, 112.6, 20.0, ["epic"], LC)[0] < s


def test_fingerprint_follows_timing_not_clips():
    tl = [{"role": "hook", "length": 2.0, "slot": 1}, {"role": "cta", "length": 3.0, "slot": 2}]
    same = [{"role": "hook", "length": 2.0, "slot": 9}, {"role": "cta", "length": 3.0, "slot": 8}]
    longer = [{"role": "hook", "length": 2.5, "slot": 1}, {"role": "cta", "length": 3.0, "slot": 2}]
    assert am.fingerprint(tl) == am.fingerprint(same) != am.fingerprint(longer)


# ----------------------------------------------------------------------------- helpers
def _approved_plan(client, h, db, brief_id):
    from app.models import Plan
    from app.p4_planning.service import build_plan

    plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={}).json()["plan_id"]
    build_plan(db, db.get(Plan, plan_id))
    assert client.post(f"/api/plans/{plan_id}/approve", headers=h).status_code == 200
    db.expire_all()
    return plan_id


def _sync_queue(monkeypatch):
    """after_approval enqueues the job; run it at once and count the runs."""
    runs = []

    def enqueue(path, *args, **kw):
        assert path == "app.p4_planning.audio.auto_music.auto_music_job"
        assert kw["job_timeout"] == am.cfg()["timeouts"]["job_sec"]  # RQ hard stop from the settings
        runs.append(args)
        am.auto_music_job(*args)
        return types.SimpleNamespace(id=f"job{len(runs)}")
    monkeypatch.setattr("app.core.queue.enqueue", enqueue)
    return runs


def _uid(db):
    from app.models import User

    return db.query(User).first().user_id


# ----------------------------------------------------------------------------- API + resolution
def test_choice_levels_and_default_ai(client, library, queued, db, monkeypatch):  # noqa: F811
    """The default is AI music, so every creative has music; the spend is bounded by max_usd_per_plan
    (no FAL key in tests: the job fails cleanly, nothing is paid)."""
    h, pid, brief_id, _ = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept})
    registry.set_override(lambda task, fb: fake)
    runs = _sync_queue(monkeypatch)
    try:
        plan_id = _approved_plan(client, h, db, brief_id)
        r = client.get(f"/api/plans/{plan_id}/audio/music-choice", headers=h).json()
        assert (r["choice"], r["source"]) == ("ai", "default") and am.cfg()["default_choice"] == "ai"
        n_default = len(runs)  # the approval queued the AI music job of the default
        assert client.put(f"/api/projects/{pid}/music-choice", headers=h, json={"choice": "library"}).json()[
            "source"] == "project"
        assert client.get(f"/api/briefs/{brief_id}/music-choice", headers=h).json()["choice"] == "library"
        b = client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "ai"}).json()
        assert (b["choice"], b["source"], b["own"]) == ("ai", "brief", "ai")
        # the plan override on an approved plan applies at once: off → no job
        p = client.put(f"/api/plans/{plan_id}/audio/music-choice", headers=h, json={"choice": "off"}).json()
        assert (p["choice"], p["source"], p["auto_music"]["status"]) == ("off", "plan", "off")
        assert len(runs) == n_default
        assert client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "loud"}).status_code \
            == 422
        cleared = client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": None}).json()
        assert (cleared["choice"], cleared["source"]) == ("library", "project")
        doc = json.loads(storage.abspath(am.REL_PATH).read_text(encoding="utf-8"))
        assert [e["scope"] for e in doc["history"]] == [f"project:{pid}", f"brief:{brief_id}", f"brief:{brief_id}"]
        am.set_choice("brief", brief_id, "ai", _uid(db), reason="restore after final-set driver reset")
        last = json.loads(storage.abspath(am.REL_PATH).read_text(encoding="utf-8"))["history"][-1]
        assert (last["old"], last["new"], last["reason"]) == (None, "ai", "restore after final-set driver reset")
        assert "reason" not in doc["history"][-1]  # only when given
        am.set_choice("brief", brief_id, None, _uid(db))
        audio = client.get(f"/api/plans/{plan_id}/audio", headers=h).json()
        assert audio["music_choice"] == {"choice": "off", "source": "plan"}
    finally:
        registry.set_override(None)


# ----------------------------------------------------------------------------- library route
def test_library_choice_picks_ranked_track_idempotent_and_respects_removal(client, library, queued, db,  # noqa: F811
                                                                          monkeypatch, tmp_path):
    from app.models import AudioFile, Plan
    from app.p4_planning.audio import service as asvc
    from app.p5_render.service import render_plan

    h, pid, brief_id, _ = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept,
                         "music_analysis": OBS * 10})
    registry.set_override(lambda task, fb: fake)
    runs = _sync_queue(monkeypatch)
    # an owned upload (100 BPM clicks, the plan grid's tempo, 30 s) and a short library result (8 s) that must lose
    owned = "audio_library/user_owned.wav"
    storage.abspath(owned).parent.mkdir(parents=True, exist_ok=True)
    _pulses(storage.abspath(owned), 30, 100)
    short_src = tmp_path / "short.wav"
    _pulses(short_src, 8, 90)
    db.add(AudioFile(type="music", source="user:upload", license="owned", attribution_text=None, file_path=owned))
    db.commit()
    cand = {"provider": "openverse", "external_id": "x1", "title": "Short", "license": "cc0", "license_url": None,
            "attribution_text": "", "download_url": "https://example.invalid/short.wav", "duration_sec": 8.0,
            "landing_url": None, "category": "music"}
    searches = []
    monkeypatch.setattr("app.p4_planning.audio.libraries.search_all",
                        lambda q, category="music", limit=None: searches.append(q) or
                        {"query": q, "status": {"openverse": "ok (1)"}, "candidates": [cand]})
    monkeypatch.setattr("app.p4_planning.audio.libraries.download",
                        lambda url, dst, client=None: (dst.parent.mkdir(parents=True, exist_ok=True),
                                                       dst.write_bytes(short_src.read_bytes())))
    try:
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "library"})
        plan_id = _approved_plan(client, h, db, brief_id)
        plan = db.get(Plan, plan_id)
        st = am.after_approval(db, plan, _uid(db))
        db.expire_all()
        st = am.state(db.get(Plan, plan_id))
        assert len(runs) == 1 and st["status"] == "done" and st["route"] == "library", st
        top = st["ranking"][0]
        assert top["origin"] == "owned" and st["audio_file_id"] == top["audio_file_id"]
        assert [r["origin"] for r in st["ranking"]] == ["owned", "library"] and searches
        plan = db.get(Plan, plan_id)
        music = [af for _, af in asvc.items_of(db, asvc._audio_plan(db, plan)) if af.type == "music"]
        assert [af.audio_file_id for af in music] == [st["audio_file_id"]]
        actions = [e["action"] for e in plan.plan_meta["change_log"]]
        assert "auto_music_queued" in actions and "audio_track" in actions and "auto_music" in actions

        # re-approval with the same timing: no new job
        am.after_approval(db, plan, _uid(db))
        assert len(runs) == 1

        # the render report carries the decision (R8)
        c = render_plan(db, db.get(Plan, plan_id))
        rep = json.loads(storage.abspath(c.edit_report_path).read_text(encoding="utf-8"))
        assert rep["audio"]["mix"]["auto_music"]["route"] == "library"

        # the user removes the music: never added back on approval, only on an explicit run
        plan = db.get(Plan, plan_id)
        item = next(it for it, af in asvc.items_of(db, asvc._audio_plan(db, plan)) if af.type == "music")
        asvc.remove_item(db, plan, item.audio_item_id, _uid(db))
        db.expire_all()
        st = am.after_approval(db, db.get(Plan, plan_id), _uid(db))
        assert st["status"] == "skipped" and "removed" in st["reason"] and len(runs) == 1
        r = client.post(f"/api/plans/{plan_id}/audio/music/auto", headers=h)
        assert r.status_code == 202 and len(runs) == 2
        db.expire_all()
        st = am.state(db.get(Plan, plan_id))
        assert st["status"] == "done" and "re-fitted" in st["reason"]
    finally:
        registry.set_override(None)


# ----------------------------------------------------------------------------- AI route
def test_ai_choice_generates_once_refits_on_new_timing_and_keeps_user_track(client, library, queued, db,  # noqa: F811
                                                                           monkeypatch, tmp_path):
    from app.core import fal as falmod
    from app.core.fal import FakeFal
    from app.core.llm.registry import resolve_task
    from app.models import AudioFile, Plan
    from app.p4_planning.audio import service as asvc
    from app.p4_planning.service import plan_slots

    h, pid, brief_id, _ = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept,
                         "music_prompt": _music_prompt_responder, "music_analysis": OBS * 10})
    registry.set_override(lambda task, fb: fake)
    model = resolve_task("music_generation").chain[0]["model"]
    gen = tmp_path / "gen.wav"
    _pulses(gen, 20)
    ff = FakeFal({model: {"audio_file": {"url": "https://fal.invalid/m.wav", "content_type": "audio/wav",
                                         "file_name": "m.wav"}}}, files={model: gen})
    falmod.set_fal_override(ff)
    runs = _sync_queue(monkeypatch)
    monkeypatch.setattr(am, "grid_fit", lambda db_, plan, af_id: {"share": 1.0, "cuts": 7})  # on the beat: no retry
    try:
        client.put(f"/api/projects/{pid}/music-choice", headers=h, json={"choice": "ai"})
        plan_id = _approved_plan(client, h, db, brief_id)
        am.after_approval(db, db.get(Plan, plan_id), _uid(db))
        db.expire_all()
        st = am.state(db.get(Plan, plan_id))
        assert st["status"] == "done" and st["route"] == "ai" and st["choice_source"] == "project", st
        assert st["spent_usd"] > 0 and st["spent_usd"] <= am.cfg()["max_usd_per_plan"]
        assert len([c for c in ff.calls if c["app_id"] == model]) == 1

        # the timing changes (a slot gets longer): the same track is re-fitted, no new generation
        plan = db.get(Plan, plan_id)
        _, s = plan_slots(db, plan)[0]
        s.out_point = round(s.out_point + 0.4, 3)
        db.commit()
        am.after_approval(db, db.get(Plan, plan_id), _uid(db))
        db.expire_all()
        st2 = am.state(db.get(Plan, plan_id))
        assert len(runs) == 2 and st2["status"] == "done" and "re-fitted" in st2["reason"]
        assert st2["audio_file_id"] == st["audio_file_id"] and st2["fingerprint"] != st["fingerprint"]
        assert len([c for c in ff.calls if c["app_id"] == model]) == 1 and st2["spent_usd"] == st["spent_usd"]

        # a track the user placed is kept
        plan = db.get(Plan, plan_id)
        own = AudioFile(type="music", source="user:upload", license="owned", file_path="audio_library/own.wav")
        _pulses(storage.abspath(own.file_path), 20)
        db.add(own)
        db.flush()
        asvc.use_track(db, plan, own, _uid(db), align=False)
        r = client.post(f"/api/plans/{plan_id}/audio/music/auto", headers=h)
        db.expire_all()
        st3 = am.state(db.get(Plan, plan_id))
        assert r.status_code == 202 and st3["status"] == "skipped" and "placed by the user" in st3["reason"]
    finally:
        registry.set_override(None)
        falmod.set_fal_override(None)


def test_ai_spend_cap_blocks_generation(client, library, queued, db, monkeypatch, tmp_path):  # noqa: F811
    from app.core import fal as falmod
    from app.core.fal import FakeFal
    from app.models import Plan

    h, pid, brief_id, _ = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept})
    registry.set_override(lambda task, fb: fake)
    ff = FakeFal({})
    falmod.set_fal_override(ff)
    _sync_queue(monkeypatch)
    real = am.cfg

    monkeypatch.setattr(am, "cfg", lambda: {**real(), "max_usd_per_plan": 0.1})
    try:
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "ai"})
        plan_id = _approved_plan(client, h, db, brief_id)
        am.after_approval(db, db.get(Plan, plan_id), _uid(db))
        db.expire_all()
        st = am.state(db.get(Plan, plan_id))
        assert st["status"] == "skipped" and "cap" in st["reason"] and st["estimate_usd"] > 0.1 and not ff.calls
    finally:
        registry.set_override(None)
        falmod.set_fal_override(None)


def test_render_waits_for_a_running_music_job(client, library, queued, db, monkeypatch):  # noqa: F811
    from app.models import Plan
    from app.p4_planning.audio import service as asvc

    h, pid, brief_id, _ = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept})
    registry.set_override(lambda task, fb: fake)
    real = am.cfg
    monkeypatch.setattr(am, "cfg", lambda: {**real(), "render_wait_sec": 0.3, "render_poll_sec": 0.1})
    try:
        plan_id = _approved_plan(client, h, db, brief_id)
        plan = db.get(Plan, plan_id)
        asvc._set_meta(plan, auto_music={"status": "running"})
        db.commit()
        w = am.wait_for_music(plan_id)
        assert w["timed_out"] and w["waited_sec"] >= 0.3 and w["status"] == "failed"
        db.expire_all()
        plan = db.get(Plan, plan_id)
        st = am.state(plan)
        assert st["status"] == "failed" and "stopped waiting" in st["reason"]
        warn = am.report_warnings(plan.plan_meta)
        assert len(warn) == 1 and warn[0]["level"] == "warning" and "stopped waiting" in warn[0]["message"]
        assert any(e.get("action") == "auto_music" and e.get("status") == "failed"
                   for e in plan.plan_meta["change_log"])
        asvc._set_meta(plan, auto_music={"status": "done"})
        db.commit()
        naps = []  # a finished job is not waited for: no poll (the wall-clock seconds vary on a loaded host)
        monkeypatch.setattr(am.time, "sleep", lambda s: naps.append(s))
        w = am.wait_for_music(plan_id)
        assert w["status"] == "done" and "timed_out" not in w and naps == [] and w["waited_sec"] < 0.3
        assert am.report_warnings(db.get(Plan, plan_id).plan_meta) == []
    finally:
        registry.set_override(None)


# ----------------------------------------------------------------------------- failures
def test_lost_reason_rules():
    c = am.cfg()
    t = c["timeouts"]
    run = {"status": "running"}
    assert am.lost_reason(run, "failed", 10, c) and am.lost_reason(run, "stopped", None, c)
    assert am.lost_reason(run, "started", t["job_sec"] + t["stale_grace_sec"] + 1, c)  # past its RQ timeout
    assert am.lost_reason(run, "started", t["job_sec"], c) is None
    assert am.lost_reason(run, None, 10, c) is None                                    # Redis down: no decision
    waiting = {"status": "queued"}
    assert am.lost_reason(waiting, "queued", 10 ** 6, c) is None                        # a busy queue is not lost
    assert am.lost_reason(waiting, "missing", t["stale_grace_sec"] + 1, c)
    assert am.lost_reason(waiting, "missing", 1, c) is None                             # enqueue in progress
    assert am.lost_reason({"status": "done"}, "failed", 10 ** 6, c) is None
    assert am._age_sec({"at": "2026-12-03T22:34:53Z"}, now=1796337293 + 7) == pytest.approx(7)


def test_timeouts_are_consistent_with_the_render_wait_and_fal():
    from app.core.fal import fal_settings

    c = am.cfg()
    t, f = c["timeouts"], fal_settings()["client"]
    assert c["render_wait_sec"] >= t["job_sec"]  # the render never gives up on a job that can still finish
    assert t["job_sec"] >= t["prompt_sec"] + t["analysis_sec"] + f["run_timeout_sec"] + f["download_timeout_sec"]


def test_with_deadline():
    import time

    assert am.with_deadline(lambda: 7, 1.0, "fast") == 7
    with pytest.raises(TimeoutError, match="slow did not finish within 0 s"):
        am.with_deadline(lambda: time.sleep(1.0), 0.1, "slow")


def test_lost_job_is_failed_at_once_and_a_paid_track_is_reused(client, library, queued, db, monkeypatch,  # noqa: F811
                                                                tmp_path):
    """The job stopped after the paid download, during analysis. The render does not wait for it, the next run
    reuses the paid track (no second Fal call) and counts its cost once."""
    from app.core import fal as falmod
    from app.core.fal import FakeFal
    from app.core.llm.registry import resolve_task
    from app.models import Plan
    from app.p4_planning.audio import service as asvc

    h, pid, brief_id, _ = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept,
                         "music_prompt": _music_prompt_responder, "music_analysis": OBS * 10})
    registry.set_override(lambda task, fb: fake)
    model = resolve_task("music_generation").chain[0]["model"]
    gen = tmp_path / "gen.wav"
    _pulses(gen, 20)
    ff = FakeFal({model: {"audio_file": {"url": "https://fal.invalid/m.wav", "content_type": "audio/wav",
                                         "file_name": "m.wav"}}}, files={model: gen})
    falmod.set_fal_override(ff)
    runs = _sync_queue(monkeypatch)
    monkeypatch.setattr(am, "grid_fit", lambda db_, plan, af_id: {"share": 1.0, "cuts": 7})  # on the beat: no retry
    real_an, calls = asvc.analyze_file, {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("music analysis did not finish within 420 s")
        return real_an(*a, **k)
    monkeypatch.setattr(asvc, "analyze_file", flaky)
    try:
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "ai"})
        plan_id = _approved_plan(client, h, db, brief_id)
        db.expire_all()
        plan = db.get(Plan, plan_id)
        st = am.state(plan)
        g = asvc._meta(plan)["music_generation"]
        assert st["status"] == "failed" and "TimeoutError" in st["error"] and len(runs) == 1
        assert g["status"] == "downloaded" and g["audio_file_id"] and g["fal"]["request_id"]
        assert asvc.paid_unfinished(db, plan)[0].audio_file_id == g["audio_file_id"]
        assert am.report_warnings(plan.plan_meta)[0]["message"].startswith("rendered without the ai music")

        # a job the worker lost (RQ: failed, e.g. the host slept) while the state still says running
        asvc._set_meta(plan, auto_music={**st, "status": "running", "job_id": "auto_music_lost",
                                         "at": "2026-12-03T22:34:53Z"})
        db.commit()
        monkeypatch.setattr(am, "_rq_status", lambda job_id: "failed")
        t0 = __import__("time").time()
        w = am.wait_for_music(plan_id)
        assert w["status"] == "failed" and "ended as failed" in w["reason"] and __import__("time").time() - t0 < 2

        # the next run (re-approval or "run now") reuses the paid track
        r = client.post(f"/api/plans/{plan_id}/audio/music/auto", headers=h)
        assert r.status_code == 202
        db.expire_all()
        plan = db.get(Plan, plan_id)
        st2 = am.state(plan)
        assert st2["status"] == "done" and "reused" in st2["reason"] and st2["audio_file_id"] == g["audio_file_id"]
        assert len([c for c in ff.calls if c["app_id"] == model]) == 1  # paid once
        assert st2["spent_usd"] == pytest.approx(g["fal"]["usage"]["est_cost_usd"])  # counted once
        assert asvc._meta(plan)["music_generation"]["reused"] is True and asvc.paid_unfinished(db, plan) is None
        assert any(e.get("action") == "music_reused" for e in plan.plan_meta["change_log"])
        assert am.report_warnings(plan.plan_meta) == []
    finally:
        registry.set_override(None)
        falmod.set_fal_override(None)


def test_paid_track_of_another_plan_is_reused_as_a_system_decision(client, library, queued, db, monkeypatch,  # noqa: F811
                                                                    tmp_path):
    """On a rebuild, a draft plan takes the track another plan of the project paid for. No Fal call, spend 0,
    no user on the log (R8: not a user choice), the reason in the state (edit report); the approval starts no job."""
    from app.core import fal as falmod
    from app.core.fal import FakeFal
    from app.core.llm.registry import resolve_task
    from app.models import AudioFile, Plan
    from app.p4_planning.audio import service as asvc
    from app.p4_planning.service import build_plan

    h, pid, brief_id, _ = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept,
                         "music_prompt": _music_prompt_responder, "music_analysis": OBS * 10})
    registry.set_override(lambda task, fb: fake)
    model = resolve_task("music_generation").chain[0]["model"]
    gen = tmp_path / "gen.wav"
    _pulses(gen, 20)
    ff = FakeFal({model: {"audio_file": {"url": "https://fal.invalid/m.wav", "content_type": "audio/wav",
                                         "file_name": "m.wav"}}}, files={model: gen})
    falmod.set_fal_override(ff)
    runs = _sync_queue(monkeypatch)
    try:
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "ai"})
        src_id = _approved_plan(client, h, db, brief_id)
        src = db.get(Plan, src_id)
        af = db.get(AudioFile, am.state(src)["audio_file_id"])
        assert am.state(src)["route"] == "ai" and len(runs) == 1
        paid = len([c for c in ff.calls if c["app_id"] == model])

        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={}).json()["plan_id"]
        build_plan(db, db.get(Plan, plan_id))
        plan = db.get(Plan, plan_id)
        why = f"reused paid track AudioFile {af.audio_file_id} from plan {src_id} (same configuration, cost saving)"
        with pytest.raises(asvc.AudioError, match="reason"):
            am.reuse_paid_track(db, plan, af, src_id, " ")
        with pytest.raises(asvc.AudioError, match="another plan"):
            am.reuse_paid_track(db, plan, af, plan_id, why)
        with pytest.raises(asvc.AudioError, match="draft"):
            am.reuse_paid_track(db, src, af, plan_id, why)
        st = am.reuse_paid_track(db, plan, af, src_id, why)
        assert (st["status"], st["route"], st["spent_usd"], st["reason"]) == ("done", "ai", 0.0, why)
        assert st["reused_from"]["plan_id"] == src_id and st["reused_from"]["audio_file_id"] == af.audio_file_id
        assert [f.audio_file_id for _, f in am._music_items(db, plan)] == [af.audio_file_id]
        log = [e for e in plan.plan_meta["change_log"] if e["action"] in ("audio_track", "music_choice",
                                                                         "music_reused", "auto_music")]
        assert log and all(e["user_id"] is None for e in log)
        reused = next(e for e in log if e["action"] == "music_reused")
        assert (reused["from_plan"], reused["reason"]) == (src_id, why)
        assert "music_generation" not in asvc._meta(plan)

        # the approval keeps the track: no job, no Fal call, no warning
        assert client.post(f"/api/plans/{plan_id}/approve", headers=h).status_code == 200
        db.expire_all()
        plan = db.get(Plan, plan_id)
        assert len(runs) == 1 and len([c for c in ff.calls if c["app_id"] == model]) == paid
        assert am.state(plan)["status"] == "done" and am.state(plan)["reason"] == why
        assert am.report_warnings(plan.plan_meta) == []
    finally:
        registry.set_override(None)
        falmod.set_fal_override(None)


# ----------------------------------------------------------------------------- PQ-7 beat fit
def _gen_setup(library, monkeypatch, tmp_path):  # noqa: F811
    from app.core import fal as falmod
    from app.core.fal import FakeFal
    from app.core.llm.registry import resolve_task

    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept,
                         "music_prompt": _music_prompt_responder, "music_analysis": OBS * 10})
    registry.set_override(lambda task, fb: fake)
    model = resolve_task("music_generation").chain[0]["model"]
    gen = tmp_path / "gen.wav"
    _pulses(gen, 20)
    ff = FakeFal({model: {"audio_file": {"url": "https://fal.invalid/m.wav", "content_type": "audio/wav",
                                         "file_name": "m.wav"}}}, files={model: gen})
    falmod.set_fal_override(ff)
    _sync_queue(monkeypatch)
    return ff, model


def test_a_track_whose_beats_miss_the_cuts_is_made_again_within_the_cap(client, library, queued, db,  # noqa: F811
                                                                        monkeypatch, tmp_path):
    """A generated track whose beats miss the plan's cuts (grid_fit share below the PQ-7 target) is
    generated once more inside max_usd_per_plan; the track with more cuts on its beats is kept."""
    from app.core import fal as falmod
    from app.models import Plan

    h, pid, brief_id, _ = library
    ff, model = _gen_setup(library, monkeypatch, tmp_path)
    shares = iter([0.286, 1.0])
    monkeypatch.setattr(am, "grid_fit", lambda db_, plan, af_id: {"share": next(shares), "cuts": 7})
    try:
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "ai"})
        plan_id = _approved_plan(client, h, db, brief_id)
        db.expire_all()
        st = am.state(db.get(Plan, plan_id))
        assert len([c for c in ff.calls if c["app_id"] == model]) == 2, st
        assert [t["share"] for t in st["tempo_tries"]] == [0.286, 1.0]
        assert st["audio_file_id"] == st["tempo_tries"][1]["audio_file_id"] and "tempo retries: 1" in st["reason"]
        assert st["spent_usd"] <= am.cfg()["max_usd_per_plan"] + 1e-9
    finally:
        registry.set_override(None)
        falmod.set_fal_override(None)


def test_no_tempo_retry_beyond_the_cap(client, library, queued, db, monkeypatch, tmp_path):  # noqa: F811
    from app.core import fal as falmod
    from app.models import Plan

    h, pid, brief_id, _ = library
    ff, model = _gen_setup(library, monkeypatch, tmp_path)
    real = am.cfg
    monkeypatch.setattr(am, "grid_fit", lambda db_, plan, af_id: {"share": 0.2, "cuts": 7})
    try:
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "off"})
        plan_id = _approved_plan(client, h, db, brief_id)
        one = am.estimate_ai_cost(db, db.get(Plan, plan_id), None)
        monkeypatch.setattr(am, "cfg", lambda: {**real(), "max_usd_per_plan": one * 1.5})
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "ai"})
        am.after_approval(db, db.get(Plan, plan_id), _uid(db), force=True)
        db.expire_all()
        st = am.state(db.get(Plan, plan_id))
        assert st["status"] == "done" and len([c for c in ff.calls if c["app_id"] == model]) == 1, st
        assert st["spent_usd"] <= one * 1.5 + 1e-9 and len(st["tempo_tries"]) == 1
    finally:
        registry.set_override(None)
        falmod.set_fal_override(None)


def test_a_hook_variant_plays_its_parents_track(client, library, queued, db, monkeypatch):  # noqa: F811
    """A hook variant with its parent's length and cut grid takes the parent's paid track instead of paying twice for
    the same body; another variant axis does not."""
    from app.models import AudioFile, Plan

    h, pid, brief_id, _ = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept})
    registry.set_override(lambda task, fb: fake)
    _sync_queue(monkeypatch)
    try:
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "off"})
        parent_id = _approved_plan(client, h, db, brief_id)
        child_id = _approved_plan(client, h, db, brief_id)
        af = AudioFile(type="music", source="fal:x:r1", license="generated", file_path="audio_library/gen_p.wav")
        storage.abspath(af.file_path).parent.mkdir(parents=True, exist_ok=True)
        _pulses(storage.abspath(af.file_path), 20)
        db.add(af)
        db.flush()
        am._set_state(db.get(Plan, parent_id), status="done", route="ai", audio_file_id=af.audio_file_id)
        child = db.get(Plan, child_id)
        child.plan_meta = {**(child.plan_meta or {}), "variant": {"of": parent_id, "axis": "hook"}}
        db.commit()
        got = am.variant_parent_track(db, db.get(Plan, child_id), wait=False)
        assert got is not None and got[0].audio_file_id == af.audio_file_id and got[1] == parent_id
        child = db.get(Plan, child_id)
        child.plan_meta = {**child.plan_meta, "variant": {"of": parent_id, "axis": "body"}}
        db.commit()
        assert am.variant_parent_track(db, db.get(Plan, child_id), wait=False) is None

        # a queued parent is not waited for (the wait would hold a worker the parent needs); a running one is
        child = db.get(Plan, child_id)
        child.plan_meta = {**child.plan_meta, "variant": {"of": parent_id, "axis": "hook"}}
        am._set_state(db.get(Plan, parent_id), status="queued", route="ai", audio_file_id=None)
        db.commit()
        naps = []
        monkeypatch.setattr(am.time, "sleep", lambda s: naps.append(s))
        assert am.variant_parent_track(db, db.get(Plan, child_id)) is None and naps == []

        def parent_finishes(s):
            naps.append(s)
            am._set_state(db.get(Plan, parent_id), status="done", route="ai", audio_file_id=af.audio_file_id)
            db.commit()
        am._set_state(db.get(Plan, parent_id), status="running")
        db.commit()
        monkeypatch.setattr(am.time, "sleep", parent_finishes)
        got = am.variant_parent_track(db, db.get(Plan, child_id))
        assert got is not None and got[0].audio_file_id == af.audio_file_id and len(naps) == 1
    finally:
        registry.set_override(None)


def test_a_cutdown_plays_its_parents_track(client, library, queued, db, monkeypatch):  # noqa: F811
    """A cutdown (parent_plan_id, variation_axis "duration") plays its parent's music
    track cut to its own length, whatever the route, and never generates or pays for a new one."""
    from app.models import AudioFile, Plan

    h, pid, brief_id, _ = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept})
    registry.set_override(lambda task, fb: fake)
    _sync_queue(monkeypatch)
    try:
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "off"})
        parent_id = _approved_plan(client, h, db, brief_id)
        child_id = _approved_plan(client, h, db, brief_id)
        af = AudioFile(type="music", source="fal:x:r1", license="generated", file_path="audio_library/gen_c.wav")
        storage.abspath(af.file_path).parent.mkdir(parents=True, exist_ok=True)
        _pulses(storage.abspath(af.file_path), 20)
        db.add(af)
        db.flush()
        am._svc().use_track(db, db.get(Plan, parent_id), af, _uid(db), align=False)
        db.commit()
        assert am.cutdown_parent_track(db, db.get(Plan, child_id)) is None          # not a cutdown
        child = db.get(Plan, child_id)
        child.parent_plan_id, child.variation_axis = parent_id, "hook"
        db.commit()
        assert am.cutdown_parent_track(db, db.get(Plan, child_id)) is None          # another axis
        child = db.get(Plan, child_id)
        child.variation_axis = "duration"
        db.commit()
        got = am.cutdown_parent_track(db, db.get(Plan, child_id))
        assert got is not None and got[0].audio_file_id == af.audio_file_id and got[1] == parent_id
        assert got[2].startswith(f"cutdown of plan {parent_id}")

        def no_spend(*a, **k):
            raise AssertionError("a cutdown never generates music")
        monkeypatch.setattr(am._svc(), "generate_music", no_spend)
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "ai"})
        st = am.run(db, db.get(Plan, child_id), _uid(db))
        assert st["status"] == "done" and st["estimate_usd"] == 0.0 and st["audio_file_id"] == af.audio_file_id
        assert st["reused_from"] == {"plan_id": parent_id, "audio_file_id": af.audio_file_id}
        assert [f.audio_file_id for _, f in am._music_items(db, db.get(Plan, child_id))] == [af.audio_file_id]
    finally:
        registry.set_override(None)


def _tempo(seq):
    it = iter(seq)
    return lambda db_, plan, af_id: {"on_grid": next(it), "track_bpm": 109.0, "grid_bpm": 81.8,
                                     "why": "track 109.0 BPM is more than 8% from the grid 81.8 BPM"}


def test_a_track_off_the_grid_tempo_is_made_again_and_never_kept(client, library, queued, db,  # noqa: F811
                                                                 monkeypatch, tmp_path):
    """A 109 BPM track on an 81.8 BPM grid was once kept because more cuts fell on its
    beats. A track off the grid tempo is generated again, and the one on the grid stays even with fewer cuts on
    its beats."""
    from app.core import fal as falmod
    from app.models import Plan

    h, pid, brief_id, _ = library
    ff, model = _gen_setup(library, monkeypatch, tmp_path)
    shares = iter([1.0, 0.86])     # the off-tempo track has every cut on a beat, the on-tempo one fewer
    monkeypatch.setattr(am, "grid_fit", lambda db_, plan, af_id: {"share": next(shares), "cuts": 7})
    monkeypatch.setattr(am, "tempo_check", _tempo([False, True, True]))   # the last: enforce on the kept track
    try:
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "ai"})
        plan_id = _approved_plan(client, h, db, brief_id)
        db.expire_all()
        st = am.state(db.get(Plan, plan_id))
        assert len([c for c in ff.calls if c["app_id"] == model]) == 2, st
        assert [t["on_grid"] for t in st["tempo_tries"]] == [False, True]
        assert st["status"] == "done" and st["audio_file_id"] == st["tempo_tries"][1]["audio_file_id"]
    finally:
        registry.set_override(None)
        falmod.set_fal_override(None)


def test_no_track_on_the_grid_tempo_fails_and_takes_it_out(client, library, queued, db,  # noqa: F811
                                                           monkeypatch, tmp_path):
    from app.core import fal as falmod
    from app.models import Plan

    h, pid, brief_id, _ = library
    ff, model = _gen_setup(library, monkeypatch, tmp_path)
    monkeypatch.setattr(am, "grid_fit", lambda db_, plan, af_id: {"share": 0.9, "cuts": 7})
    monkeypatch.setattr(am, "tempo_check", _tempo([False] * 5))
    try:
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "ai"})
        plan_id = _approved_plan(client, h, db, brief_id)
        db.expire_all()
        plan = db.get(Plan, plan_id)
        st = am.state(plan)
        assert st["status"] == "failed" and "more than 8% from the grid" in st["reason"], st
        assert "taken out" in st["reason"] and st["tempo"]["track_bpm"] == 109.0
        assert am._music_items(db, plan) == []                       # the off-tempo track is not in the plan
        assert len([c for c in ff.calls if c["app_id"] == model]) == 1 + am.cfg()["tempo_retries"]
    finally:
        registry.set_override(None)
        falmod.set_fal_override(None)


def test_tempo_check_uses_the_grid_rule(monkeypatch, _on_grid_tempo):
    """The real check: half or double time within cut_grid.max_stretch is on the grid; 4:3 (109 on 81.8 BPM) and an
    unmeasured tempo are not; without a grid there is no rule."""
    from app.p4_planning.audio import grid as gridmod

    plan = types.SimpleNamespace(plan_meta={"audio": {"cut_grid": {"bpm": 81.8, "beat_sec": 60 / 81.8}}})
    db = types.SimpleNamespace(get=lambda model, i: types.SimpleNamespace(file_path=f"t{i}.wav"))
    bpm = {1: 109.0, 2: 160.0, 3: 84.0, 4: None}
    monkeypatch.setattr(am.music_analysis, "load_analysis",
                        lambda path: {"measurements": {"beats": [] if bpm[int(path[1])] is None else [0.0, 1.0]}})
    monkeypatch.setattr(gridmod, "track_bpm", lambda beats, tol: bpm[4 if not beats else _cur[0]])
    _cur = [0]
    out = {}
    for k in (1, 2, 3, 4):
        _cur[0] = k
        out[k] = _on_grid_tempo(db, plan, k)
    assert [out[k]["on_grid"] for k in (1, 2, 3, 4)] == [False, True, True, False]
    assert "more than 8%" in out[1]["why"] and "unknown" in out[4]["why"]
    assert _on_grid_tempo(db, types.SimpleNamespace(plan_meta={}), 1)["on_grid"]


def test_a_slow_grid_is_asked_for_in_double_time_first():
    """Asked for 81.8 BPM, a model returned 109. A grid under
    music_generation.double_time_below_bpm is asked for in double time first, then at the grid tempo."""
    from app.p4_planning.audio.service import request_bpm

    tg = {"bpm": 81.8, "bpm_source": "plan cut grid"}
    assert request_bpm(tg, 0, 90) == (163.6, "plan cut grid, double time")
    assert request_bpm(tg, 1, 90) == (81.8, "plan cut grid (attempt 2)")
    assert request_bpm({"bpm": 120.0, "bpm_source": "plan cut grid"}, 0, 90)[0] == 120.0
    assert request_bpm({"bpm": 84.0, "bpm_source": "range"}, 0, 90)[0] == 84.0     # no grid: no rule


# ----------------------------------------------------------------------------- N-6 at the pick
def _n6(spread):
    return None if spread is None else {"spread_db": spread, "max_db": 3.0, "pass": spread <= 3.0}


def test_n6_ranks_the_pick_after_tempo_and_grid():
    """A stop-time groove never wins over a steady bed, whatever its cuts on the beat; not measured (no
    speech) never fails; among unsteady tracks the steadier wins; the allowance raises this plan's cap only."""
    steady = {"share": 0.7, "n6": _n6(2.1)}
    groove = {"share": 1.0, "n6": _n6(7.37)}
    near = {"share": 0.5, "n6": _n6(3.42)}
    assert max([groove, steady], key=am.pick_key) is steady
    assert max([groove, near], key=am.pick_key) is near
    assert not am.n6_fails(None) and am.n6_fails(_n6(3.01)) and not am.n6_fails(_n6(3.0))
    unmeasured = [{"share": 0.4, "n6": None}, {"share": 0.9, "n6": None}]
    assert max(unmeasured, key=am.pick_key) is unmeasured[1]          # voiceover off: by the cuts, as before
    c = {"max_usd_per_plan": 1.8}
    plan = types.SimpleNamespace(plan_meta={"audio": {}})
    assert am.cap_of(plan, c) == (1.8, None)
    al = {"usd": 1.2, "reason": "N-6: all three generations were stop-time grooves", "by": "manager", "at": "t"}
    plan.plan_meta["audio"]["music_cap_allowance"] = al
    cap, summ = am.cap_of(plan, c)          # read as one ledger entry
    assert cap == 3.0 and summ["usd"] == 1.2 and summ["entries"][0]["reason"] == al["reason"]
    assert c["max_usd_per_plan"] == 1.8


def test_a_stop_time_track_is_made_again_and_the_steady_one_is_kept(client, library, queued, db,  # noqa: F811
                                                                    monkeypatch, tmp_path):
    from app.core import fal as falmod
    from app.models import Plan

    h, pid, brief_id, _ = library
    ff, model = _gen_setup(library, monkeypatch, tmp_path)
    shares, spreads = iter([1.0, 0.8]), iter([7.37, 2.4])
    monkeypatch.setattr(am, "grid_fit", lambda db_, plan, af_id: {"share": next(shares), "cuts": 7})
    monkeypatch.setattr(am, "_n6_of", lambda db_, plan, af_id: _n6(next(spreads)))
    try:
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "ai"})
        plan_id = _approved_plan(client, h, db, brief_id)
        db.expire_all()
        st = am.state(db.get(Plan, plan_id))
        assert len([c for c in ff.calls if c["app_id"] == model]) == 2, st
        assert st["audio_file_id"] == st["tempo_tries"][1]["audio_file_id"] and st["n6"]["spread_db"] == 2.4
        assert "N-6" not in st["reason"]
    finally:
        registry.set_override(None)
        falmod.set_fal_override(None)


def test_an_unsteady_earlier_track_is_not_refitted_and_the_allowance_pays_a_new_one(client, library, queued, db,  # noqa: F811,E501
                                                                                   monkeypatch, tmp_path):
    from app.core import fal as falmod
    from app.models import Plan
    from app.p4_planning.audio import service as asvc
    from app.p4_planning.service import plan_slots

    h, pid, brief_id, _ = library
    ff, model = _gen_setup(library, monkeypatch, tmp_path)
    real = am.cfg
    monkeypatch.setattr(am, "grid_fit", lambda db_, plan, af_id: {"share": 1.0, "cuts": 7})
    seen: dict[int, int] = {}

    def n6_of(db_, plan, af_id):  # the first track is steady at first, not at the new timing; a new one is steady
        seen[af_id] = seen.get(af_id, 0) + 1
        return _n6(2.0 if seen[af_id] == 1 and len(seen) == 1 else 6.5 if len(seen) == 1 else 2.2)

    monkeypatch.setattr(am, "_n6_of", n6_of)
    try:
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "off"})
        plan_id = _approved_plan(client, h, db, brief_id)
        one = am.estimate_ai_cost(db, db.get(Plan, plan_id), None)
        monkeypatch.setattr(am, "cfg", lambda: {**real(), "max_usd_per_plan": one * 1.5})
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "ai"})
        am.after_approval(db, db.get(Plan, plan_id), _uid(db), force=True)
        db.expire_all()
        st = am.state(db.get(Plan, plan_id))
        assert st["status"] == "done" and st["n6"]["spread_db"] == 2.0
        plan = db.get(Plan, plan_id)
        _, s = plan_slots(db, plan)[0]
        s.out_point = round(s.out_point + 0.4, 3)
        db.commit()
        am.after_approval(db, db.get(Plan, plan_id), _uid(db))
        db.expire_all()
        st2 = am.state(db.get(Plan, plan_id))     # not re-fitted, and the cap stops a new one
        assert st2["status"] == "skipped" and "cap" in st2["reason"] and st2["n6"]["spread_db"] == 6.5
        assert len([c for c in ff.calls if c["app_id"] == model]) == 1
        plan = db.get(Plan, plan_id)
        asvc._set_meta(plan, music_cap_allowance={"usd": one, "reason": "N-6 test", "by": "manager", "at": "t"})
        db.commit()
        am.after_approval(db, db.get(Plan, plan_id), _uid(db), force=True)
        db.expire_all()
        st3 = am.state(db.get(Plan, plan_id))
        assert st3["status"] == "done" and len([c for c in ff.calls if c["app_id"] == model]) == 2, st3
        assert st3["n6"]["spread_db"] == 2.2 and st3["cap_allowance"]["usd"] == one
        assert st3["audio_file_id"] != st["audio_file_id"]
    finally:
        registry.set_override(None)
        falmod.set_fal_override(None)


def test_earlier_generations_are_ranked_again_before_any_new_spend(client, library, queued, db,  # noqa: F811
                                                                   monkeypatch, tmp_path):
    """Before a new generation the plan's own earlier tracks are ranked again on the
    current measures; one on the grid that is steady under the voice is placed with no new call."""
    from app.core import fal as falmod
    from app.models import Plan

    h, pid, brief_id, _ = library
    ff, model = _gen_setup(library, monkeypatch, tmp_path)
    real = am.cfg
    monkeypatch.setattr(am, "grid_fit", lambda db_, plan, af_id: {"share": 1.0, "cuts": 7})
    fixed = {"on": False}
    order: list[int] = []

    def n6_of(db_, plan, af_id):  # both fail at first; after the measure fix the first one is steady
        if af_id not in order:
            order.append(af_id)
        if not fixed["on"]:
            return _n6(6.5 if order.index(af_id) == 0 else 6.0)
        return _n6(2.1 if order.index(af_id) == 0 else 5.0)

    monkeypatch.setattr(am, "_n6_of", n6_of)
    try:
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "off"})
        plan_id = _approved_plan(client, h, db, brief_id)
        one = am.estimate_ai_cost(db, db.get(Plan, plan_id), None)
        monkeypatch.setattr(am, "cfg", lambda: {**real(), "max_usd_per_plan": one * 2.5})
        client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "ai"})
        am.after_approval(db, db.get(Plan, plan_id), _uid(db), force=True)
        db.expire_all()
        st = am.state(db.get(Plan, plan_id))
        assert len(order) == 2 and st["audio_file_id"] == order[1] and "N-6" in st["reason"]
        assert [af.audio_file_id for af in am.earlier_tracks(db, db.get(Plan, plan_id))] == order
        fixed["on"] = True
        am.after_approval(db, db.get(Plan, plan_id), _uid(db), force=True)
        db.expire_all()
        st2 = am.state(db.get(Plan, plan_id))
        assert st2["status"] == "done" and st2["audio_file_id"] == order[0] and st2["n6"]["spread_db"] == 2.1
        assert "earlier generation" in st2["reason"] and st2["spent_usd"] == st["spent_usd"]
        assert len([c for c in ff.calls if c["app_id"] == model]) == 2
    finally:
        registry.set_override(None)
        falmod.set_fal_override(None)


def test_merge_on_write_keeps_what_others_wrote():
    """The build must not drop a storyboard_sfx write that planning made during the job (it once wrote back its
    whole plan_meta copy)."""
    from app.p4_planning.audio.meta_merge import merge_diff

    old = {"audio": {"status": "building", "a": 1}, "change_log": [{"action": "x"}], "gone": 1}
    new = {"audio": {"status": "ready", "a": 1, "b": 2}, "change_log": [{"action": "x"}, {"action": "built"}]}
    db = {"audio": {"status": "building", "a": 1, "other": 9}, "change_log": [{"action": "x"}, {"action": "sfx"}],
          "gone": 1, "storyboard_sfx": {"1039": "click"}}
    got = merge_diff(db, old, new)
    assert got["storyboard_sfx"] == {"1039": "click"} and "gone" not in got
    assert got["audio"] == {"status": "ready", "a": 1, "b": 2, "other": 9}
    assert [e["action"] for e in got["change_log"]] == ["x", "sfx", "built"]
    assert merge_diff(db, old, old) == db


def test_a_concurrent_plan_meta_write_survives_an_audio_job(client, library, queued, db):  # noqa: F811
    from app.core.db import SessionLocal
    from app.models import Plan
    from app.p4_planning.audio import service as asvc
    from app.p4_planning.audio.meta_merge import guard
    from app.p4_planning.service import _log, build_plan

    h, pid, brief_id, _ = library
    plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={}).json()["plan_id"]
    build_plan(db, db.get(Plan, plan_id))
    db.commit()
    job = guard(SessionLocal())
    p = job.get(Plan, plan_id)
    assert p.plan_meta is not None   # loaded at the job's start
    other = SessionLocal()           # planning writes during the job
    q = other.get(Plan, plan_id)
    q.plan_meta = {**q.plan_meta, "storyboard_sfx": {"1039": "soft click on 'harita'"}}
    _log(q, None, "edit_sfx_intent")
    other.commit()
    other.close()
    asvc._set_meta(p, status="ready", probe=1)
    _log(p, None, "audio_built")
    job.commit()
    job.close()
    db.expire_all()
    m = db.get(Plan, plan_id).plan_meta
    assert m["storyboard_sfx"] == {"1039": "soft click on 'harita'"} and m["audio"]["probe"] == 1
    acts = [e["action"] for e in m["change_log"]]
    assert acts[-2:] == ["edit_sfx_intent", "audio_built"]


def test_placing_a_track_never_moves_voice_led_cuts(monkeypatch):
    """A music retry's beat_align must not move the closing cut once the voiceover has landed."""
    from types import SimpleNamespace

    from app.p4_planning.audio import service as svc

    calls = []
    plan = SimpleNamespace(status="draft", plan_meta={"audio": {"voiceover": {"take": {"file": "x"}}}})
    af = SimpleNamespace(type="music", file_path="m.mp3", audio_file_id=1, license="cc0")
    ed = SimpleNamespace(in_point=0.0)
    db = SimpleNamespace(commit=lambda: None, delete=lambda it: None)
    monkeypatch.setattr(svc, "require_license", lambda a: None)
    monkeypatch.setattr(svc, "_audio_plan", lambda d, p: SimpleNamespace(mode=None))
    monkeypatch.setattr(svc, "_timeline", lambda d, p: [{"length": 10.0}])
    monkeypatch.setattr(svc, "items_of", lambda d, a: [])
    monkeypatch.setattr(svc, "add_item", lambda *a: None)
    monkeypatch.setattr(svc.music_analysis, "load_analysis", lambda f: {"measurements": {"beats": [0.5, 1.0]}})
    monkeypatch.setattr(svc, "plan_music_edit", lambda *a, **k: ed)
    monkeypatch.setattr(svc, "_store_music_edit", lambda *a: None)
    monkeypatch.setattr(svc, "_log", lambda *a, **k: None)
    monkeypatch.setattr(svc, "align_plan_to_beats", lambda *a: calls.append(a) or [{"cut": 1}])
    assert svc.use_track(db, plan, af, None)["beat_align"] == [] and calls == []
    plan.plan_meta = {"audio": {}}   # no voiceover landed yet: the cuts may still follow the beat
    assert svc.use_track(db, plan, af, None)["beat_align"] == [{"cut": 1}] and len(calls) == 1


def test_the_music_cap_reads_the_payment_ledger(monkeypatch):
    """The cap is the sum of music_generated entries, never the state's spent_usd."""
    from types import SimpleNamespace

    monkeypatch.setattr(am, "estimate_ai_cost", lambda db, plan, model: 0.6)
    plan = SimpleNamespace(plan_meta={"audio": {"auto_music": {"spent_usd": 0.0}}, "change_log": [
        {"action": "music_generated", "audio_file_id": 1, "cost_usd": 0.5},
        {"action": "music_generated", "audio_file_id": 2},            # before the cost was logged: model price
        {"action": "music_reused", "audio_file_id": 2},               # not a payment
        {"action": "music_tempo_retry", "audio_file_id": 2}]})
    assert am.spent_ledger(None, plan) == 1.1
    am._set_state(plan, spent_usd=0.0)                                # a state write cannot change it
    assert am.spent_ledger(None, plan) == 1.1


def test_a_placed_track_survives_approval_and_spends_nothing(client, library, queued, db, monkeypatch):  # noqa: F811
    """A chosen track goes through place_track; the job after approval keeps it and
    spends $0, and a choice that disagrees with its route never falls through to a generation."""
    from app.models import AudioFile, Plan
    from app.p4_planning.audio import service as asvc
    from app.p4_planning.service import build_plan

    h, pid, brief_id, _ = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept})
    registry.set_override(lambda task, fb: fake)
    runs = _sync_queue(monkeypatch)
    gen = []
    monkeypatch.setattr(asvc, "generate_music", lambda *a, **k: gen.append(a) or pytest.fail("no generation"))
    monkeypatch.setattr(am, "_n6_of", lambda db_, plan, af_id: _n6(2.0))
    monkeypatch.setattr(am, "tempo_check", lambda db_, plan, af_id: {"on_grid": True, "why": "test"})
    try:
        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={}).json()["plan_id"]
        build_plan(db, db.get(Plan, plan_id))
        db.commit()
        cc0 = AudioFile(type="music", source="openverse:t1", license="cc0", file_path="audio_library/placed.wav")
        storage.abspath(cc0.file_path).parent.mkdir(parents=True, exist_ok=True)
        _pulses(storage.abspath(cc0.file_path), 30, 100)
        db.add(cc0)
        db.commit()
        with pytest.raises(asvc.AudioError):
            am.place_track(db, db.get(Plan, plan_id), cc0.audio_file_id, "library", " ", "manager")
        with pytest.raises(asvc.AudioError):
            am.place_track(db, db.get(Plan, plan_id), cc0.audio_file_id, "ai", "x", "manager")
        st = am.place_track(db, db.get(Plan, plan_id), cc0.audio_file_id, "library", "option (a)", "manager")
        assert (st["choice"], st["route"], st["placed_by"]) == ("library", "library", "manager")
        assert "spent_usd" not in st
        plan = db.get(Plan, plan_id)
        am._set_state(plan, fingerprint="older timing")    # the timing changed since the placement
        db.commit()
        assert client.post(f"/api/plans/{plan_id}/approve", headers=h).status_code == 200
        db.expire_all()
        st1 = am.state(db.get(Plan, plan_id))
        assert len(runs) == 0 and st1["status"] == "done" and "kept the placed track" in st1["reason"]
        assert st1["audio_file_id"] == cc0.audio_file_id and st1["spent_usd"] == 0.0
        am.after_approval(db, db.get(Plan, plan_id), _uid(db), force=True)   # a forced run keeps it too
        db.expire_all()
        st2 = am.state(db.get(Plan, plan_id))
        assert st2["status"] == "done" and st2["audio_file_id"] == cc0.audio_file_id and "re-fitted" in st2["reason"]
        assert not gen and float(st2.get("spent_usd") or 0.0) == 0.0
        # kept while it passes N-6; once it fails, a choice that disagrees with its route never generates
        monkeypatch.setattr(am, "_n6_of", lambda db_, plan, af_id: _n6(6.0))
        plan = db.get(Plan, plan_id)
        asvc._set_meta(plan, music_choice="ai")
        db.commit()
        am.after_approval(db, db.get(Plan, plan_id), _uid(db), force=True)
        db.expire_all()
        st3 = am.state(db.get(Plan, plan_id))
        assert st3["status"] == "skipped" and "disagrees" in st3["reason"] and not gen
        assert st3["audio_file_id"] == cc0.audio_file_id
        # the cap reads the payment ledger: a state that says $0 spent does not open it
        plan = db.get(Plan, plan_id)
        am.set_plan_choice(db, plan, "ai", _uid(db))       # the user's choice lifts the route hold
        monkeypatch.setattr(am, "estimate_ai_cost", lambda db_, plan, model: 0.6)
        cap = am.cfg()["max_usd_per_plan"]
        plan = db.get(Plan, plan_id)
        for i in range(int(cap / 0.6 + 0.999)):
            asvc._log(plan, None, "music_generated", audio_file_id=900 + i, model="m", cost_usd=0.6)
        am._set_state(plan, spent_usd=0.0)
        db.commit()
        am.after_approval(db, db.get(Plan, plan_id), _uid(db), force=True)
        db.expire_all()
        st4 = am.state(db.get(Plan, plan_id))
        assert st4["status"] == "skipped" and "over the per-plan cap" in st4["reason"] and not gen
    finally:
        registry.set_override(None)


def _voice_led_run(library, db, client, monkeypatch, tmp_path, hits):  # noqa: F811
    """A plan approved with music choice ai, a landed voiceover (voice_led) and 0.286 of the cuts on every track's
    beats; ``hits`` are (payoff_off_sec, payoff_hit) per generated track. Returns (generations, state)."""
    from app.models import Plan

    h, pid, brief_id, _ = library
    ff, model = _gen_setup(library, monkeypatch, tmp_path)
    monkeypatch.setattr(am, "grid_fit", lambda db_, plan, af_id: {"share": 0.286, "cuts": 7})
    monkeypatch.setattr(am, "voice_led", lambda plan: True)
    it = iter(hits)
    monkeypatch.setattr(am, "payoff_fit", lambda db_, plan, af_id: dict(
        zip(("payoff_off_sec", "payoff_hit"), next(it), strict=True), voice_led=True))
    client.put(f"/api/briefs/{brief_id}/music-choice", headers=h, json={"choice": "ai"})
    plan_id = _approved_plan(client, h, db, brief_id)
    db.expire_all()
    return len([c for c in ff.calls if c["app_id"] == model]), am.state(db.get(Plan, plan_id))


def test_a_voice_led_plan_stops_at_one_generation_when_it_hits_the_payoff(client, library, queued, db,  # noqa: F811
                                                                         monkeypatch, tmp_path):
    """Voice-led cuts are off the grid, so every track had 0.286 of the cuts on its beats; each run retried to the
    cap and kept the last of a tie, which could miss the payoff cut by 0.54 s.
    With a landed voiceover the payoff cut on a downbeat or accent stands in for the beat share: a hit stops
    at one generation. Without a voiceover the share rules as before
    (test_a_track_whose_beats_miss_the_cuts_is_made_again_within_the_cap)."""
    from app.core import fal as falmod

    try:
        n, st = _voice_led_run(library, db, client, monkeypatch, tmp_path, [(0.0, True)])
        assert n == 1 and st["status"] == "done", st                           # 0.286 on the beat, no retry
        assert st["tempo_tries"][0]["payoff_hit"] is True and st["spent_usd"] <= 0.6 + 1e-9
    finally:
        registry.set_override(None)
        falmod.set_fal_override(None)


def test_a_voice_led_track_that_misses_the_payoff_is_made_again_and_the_hit_kept(client, library, queued,  # noqa: F811
                                                                                db, monkeypatch, tmp_path):
    from app.core import fal as falmod

    try:
        n, st = _voice_led_run(library, db, client, monkeypatch, tmp_path, [(0.542, False), (0.0, True)])
        assert n == 2, st
        assert [t["payoff_hit"] for t in st["tempo_tries"]] == [False, True]
        assert st["audio_file_id"] == st["tempo_tries"][1]["audio_file_id"] and "voice-led" in st["reason"]
    finally:
        registry.set_override(None)
        falmod.set_fal_override(None)


def test_the_voice_led_pick_ranks_the_payoff_hit_after_n6():
    """Pure rule on three measured tracks, all 0.286 on the beat: 1022 (hit, 1.06 dB) wins over 1023 (miss,
    0.95 dB) and 1021 (hit, 2.29 dB); a track over the N-6 limit never wins over a steady one; without a voiceover
    pick_key is unchanged."""
    def t(i, hit, db_, ok=True):
        return {"audio_file_id": i, "share": 0.286, "voice_led": True, "payoff_hit": hit,
                "n6": {"pass": ok, "spread_db": db_}}
    a, b, c = t(1021, True, 2.29), t(1022, True, 1.06), t(1023, False, 0.95)
    assert max([a, b, c], key=am.pick_key) is b
    assert max([t(1, True, 3.2, ok=False), c], key=am.pick_key) is c
    assert am._beat_miss(c) and not am._beat_miss(b) and not am._beat_miss({**b, "payoff_hit": None})
    plain = [{"share": 0.286, "n6": None}, {"share": 0.857, "n6": None}]
    assert max(plain, key=am.pick_key) is plain[1] and am._beat_miss(plain[0])
