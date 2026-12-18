"""UC02-UC05 end to end with a fake model: upload, rights gate (UC03), preprocessing (DFD 2.0),
analysis with one correction round (DFD 3.0, T3.5), scoring, library report and score trace (R8)."""
import re
import subprocess

import pytest

from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from tests.test_clip_rules import answer
from tests.test_scoring_golden import EXAMPLE, base_answers


@pytest.fixture()
def video(tmp_path):
    """Three moving test-pattern shots (3 s, 4 s, 3 s) -> three detected cuts, no audio. Moving and sharp, so the
    footage-quality rules reject nothing (a solid colour would be frozen footage)."""
    out = tmp_path / "demo.mp4"
    parts = []
    for i, (look, d) in enumerate([("null", 3), ("negate", 4), ("hue=h=120", 3)]):
        p = tmp_path / f"p{i}.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=s=640x360:r=25:d={d}",
                        "-vf", look, "-pix_fmt", "yuv420p", str(p)], check=True)
        parts.append(p)
    lst = tmp_path / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(out)], check=True)
    return out


@pytest.fixture()
def queued(monkeypatch):
    """Never hand test media to the real worker (it reads the main database)."""
    calls = []
    monkeypatch.setattr("app.api.media_routes.enqueue", lambda *a, **k: calls.append(a))
    return calls


def _shots_from_context(parts) -> list[tuple[int, float, float]]:
    text = parts[-1].text
    return [(int(n), float(s), float(e)) for n, s, e in re.findall(r"shot (\d+): ([\d.]+)-([\d.]+) s", text)]


def make_responder():
    state = {"n": 0}

    def respond(system, parts, schema):
        state["n"] += 1
        shots = _shots_from_context(parts)
        clips = []
        for n, s, e in shots:
            if n == 1:   # the worked example of §3.3.3 (hook 50/12)
                clips.append(answer(shot=n, start_sec=s + 0.2, end_sec=e - 0.2, indicators=base_answers(**EXAMPLE)))
            elif n == 2:  # clearly blurred -> technical 2 -> excluded by the quality gate
                clips.append(answer(shot=n, start_sec=s, end_sec=e, indicators=base_answers(blur="clear")))
            elif state["n"] > 1:  # first reply forgets shot 3 -> one correction round
                clips.append(answer(shot=n, start_sec=s, end_sec=e))
        return {"clips": clips}

    return respond


def screen_responder(yes_shots=(), calls: list | None = None, map_shots=(), artifact_shots=()):
    """Screen-content check (third-party screen gate): 'yes' for clips of the given shot numbers, else 'no';
    screen_shows: a landscape navigation map for ``map_shots``, a video feed for ``yes_shots``, else no screen;
    recording_artifact: 'yes' for ``artifact_shots``."""
    def shows(n, s):
        if int(n) in map_shots:
            return {"value": "navigation_map", "orientation": "landscape", "at_sec": [float(s) + 0.2],
                    "reason": "the mounted phone shows a navigation map"}
        if int(n) in yes_shots:
            return {"value": "video_or_photo_feed", "orientation": "portrait", "at_sec": [float(s) + 0.1],
                    "reason": "a phone plays a short video"}
        return {"value": "no_screen_visible", "orientation": "n/a", "at_sec": [], "reason": "no screen"}

    def respond(system, parts, schema):
        if calls is not None:
            calls.append(parts)
        clips = re.findall(r"clip (\d+): shot (\d+), ([\d.]+)-([\d.]+) s", parts[-1].text)
        return {"clips": [{"index": int(k), "third_party_content": (
            {"value": "yes", "at_sec": [float(s) + 0.1], "reason": "a phone screen plays a video of a person"}
            if int(n) in yes_shots else {"value": "no", "at_sec": [], "reason": "no screen in view"}),
            "screen_shows": shows(n, s),
            "recording_artifact": (
                {"value": "yes", "at_sec": [float(s) + 0.1], "reason": "a smaller copy of the picture is inside it"}
                if int(n) in artifact_shots else {"value": "no", "at_sec": [], "reason": "clean picture"})}
            for k, n, s, _e in clips]}
    return respond


def test_rights_gate_blocks_analysis(client, auth, db, video, queued):
    h = auth("creative")
    cat = client.post("/api/categories", headers=h, json={"name": "Game", "conversion_type": "install"}).json()
    pid = client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"]}).json()[
        "project_id"]
    with video.open("rb") as f:
        r = client.post(f"/api/projects/{pid}/media", headers=h, files={"file": ("demo.mp4", f, "video/mp4")},
                        data={"type": "video", "rights_cleared": "false"})
    assert r.status_code == 201, r.text
    mid = r.json()["media_id"]
    assert not queued  # UC03: nothing is processed before rights are approved
    assert client.post(f"/api/media/{mid}/analyze", headers=h).status_code == 409
    from app.p3_analysis.pipeline import analyze_media
    with pytest.raises(PermissionError):
        analyze_media(db, mid)
    r = client.patch(f"/api/media/{mid}/rights", headers=h, json={"rights_cleared": True})
    assert r.json()["rights_cleared"] is True and len(queued) == 1
    assert client.post(f"/api/projects/{pid}/media", headers=h,
                       files={"file": ("x.exe", b"MZ", "application/octet-stream")},
                       data={"type": "video"}).status_code == 422


def test_pipeline_end_to_end_with_fake_model(client, auth, db, video, queued):
    fake = FakeProvider({"clip_analysis": make_responder(), "screen_content": screen_responder()}, video=True)
    registry.set_override(lambda task, fb: fake)
    try:
        h = auth("creative")
        cat = client.post("/api/categories", headers=h, json={"name": "Game", "term_mapping": {"product": "gameplay"},
                                                              "conversion_type": "install"}).json()
        pid = client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"]}).json()[
            "project_id"]
        with video.open("rb") as f:
            mid = client.post(f"/api/projects/{pid}/media", headers=h, files={"file": ("demo.mp4", f, "video/mp4")},
                              data={"type": "video", "rights_cleared": "true"}).json()["media_id"]
        assert len(queued) == 1

        from app.p2_preprocess.jobs import process_media
        process_media(mid)

        m = client.get(f"/api/media/{mid}", headers=h).json()
        assert m["processing_status"] == "ready", m["processing_error"]
        assert m["has_proxy"] and m["resolution"] == "640x360" and abs(m["duration_sec"] - 10) < 0.2
        assert len(m["shots"]) == 3
        seg = m["analysis_summary"]["segments"][0]
        assert seg["correction_rounds"] == 1 and seg["input_mode"] == "video"
        ca = [c for c in fake.calls if c["task"] == "clip_analysis"]
        assert len(ca) == 2 and ca[1]["history"]  # errors were sent back once

        lib = client.get(f"/api/projects/{pid}/library", headers=h).json()
        assert lib["goal"] == "sharing"  # no brief yet -> Table 3.4 default
        assert lib["summary"] == {"clips": 3, "included": 2, "excluded": 1,
                                  "excluded_by_reason": {"technical_quality score 2 <= 2": 1}, "media": 1}
        first = next(c for c in lib["clips"] if c["start_time"] == 0.0)
        assert first["role_scores"]["hook"] == pytest.approx(50 / 12, abs=1e-4)
        assert first["end_time"] == pytest.approx(3.0, abs=0.1)  # snapped to the cut

        d = client.get(f"/api/clips/{first['clip_id']}", headers=h).json()
        assert d["model_version"] == "fake-model-1"
        assert d["analysis_meta"]["instruction"].startswith("clip_analysis.md@")
        assert d["feature_trace"]["technical_quality"]["source"] == "Wu et al. (2023)"
        assert d["role_trace"]["hook"]["steps"] and not d["needs_rescore"]
        assert d["rationales"]["attention"]["at_sec"] <= d["end_time"]

        # a brief with another goal recomputes ROLE_SCORE (awareness: brand weight 2 in the hook)
        r = client.post(f"/api/projects/{pid}/briefs", headers=h, json={
            "product_name": "Space Miner", "brand_name": "Orba", "channels": ["instagram_reels"],
            "goal": "awareness", "target_sec": 20})
        assert r.status_code == 201
        lib = client.get(f"/api/projects/{pid}/library?role=hook", headers=h).json()
        assert lib["goal"] == "awareness"
        first = next(c for c in lib["clips"] if c["clip_id"] == first["clip_id"])
        assert first["role_scores"]["hook"] == pytest.approx((10 + 4 + 12 + 9 + 10 + 2 * 1) / 13, abs=1e-4)

        tok = client.get(f"/api/projects/{pid}/media-token", headers=h).json()["token"]
        assert client.get(f"/api/clips/{first['clip_id']}/thumb?t={tok}").status_code == 200
        assert client.get(f"/api/media/{mid}/file?t={tok}").status_code == 200
        assert client.get(f"/api/media/{mid}/file?t=bad").status_code == 401
        assert client.post(f"/api/projects/{pid}/library/rescore", headers=h).json() == {"rescored": 3}

        # re-analysis: clips used by a plan slot or the brand kit are kept for the trace but superseded;
        # the others are replaced
        from app.models import Clip, Plan, Project, Sequence, Slot
        from app.p3_analysis.pipeline import SUPERSEDED, analyze_media
        plan = Plan(brief_id=r.json()["brief_id"], channel="instagram_reels")
        db.add(plan)
        db.flush()
        seq = Sequence(plan_id=plan.plan_id, role="hook", order_index=0)
        db.add(seq)
        db.flush()
        db.add(Slot(sequence_id=seq.sequence_id, clip_id=first["clip_id"], order_index=0, in_point=0.0,
                    out_point=1.0))
        outro = next(c["clip_id"] for c in lib["clips"]
                     if c["library_status"] == "included" and c["clip_id"] != first["clip_id"])
        db.get(Project, pid).brand_kit = {"outro_clip_id": outro}
        # an RQ1 sample item that codes the excluded clip (its coders' answers refer to that clip)
        from app.evaluation.models import EvalSample, EvalSampleItem
        coded = next(c["clip_id"] for c in lib["clips"] if c["library_status"] == "excluded")
        sample = EvalSample(kind="rq1", name="s", status="open", seed=1, settings_version="t")
        db.add(sample)
        db.flush()
        db.add(EvalSampleItem(sample_id=sample.sample_id, uid="u1", item_type="clip", clip_id=coded,
                              category_name="Game", draw_index=0))
        db.commit()
        old_ids = {c["clip_id"] for c in lib["clips"]}
        analyze_media(db, mid)
        new = [c for c in db.query(Clip).all() if c.clip_id not in old_ids]
        assert len(new) == 3 and all(c.library_status == "excluded" for c in new)  # fail closed until the
        assert sum("check missing" in c.analysis_meta["exclusion_reason"] for c in new) == 2  # finish job's check
        from app.p3_analysis.screen_content import check_media_screens
        assert check_media_screens(db, mid)["checked"] == 3
        db.expire_all()
        kept = db.get(Clip, first["clip_id"])
        assert kept.library_status == "excluded" and kept.analysis_meta["exclusion_reason"] == SUPERSEDED
        assert kept.analysis_meta["superseded"]["previous_status"] == "included"
        assert db.get(Clip, outro).analysis_meta["exclusion_reason"] == SUPERSEDED  # brand kit pin kept
        assert db.get(Clip, coded).analysis_meta["superseded"]["previous_status"] == "excluded"  # RQ1 item kept
        assert db.query(EvalSampleItem).one().clip_id == coded
        assert all(db.get(Clip, i) is None for i in old_ids - {first["clip_id"], outro, coded})
        lib = client.get(f"/api/projects/{pid}/library", headers=h).json()
        assert lib["summary"]["included"] == 2 and lib["summary"]["excluded_by_reason"][SUPERSEDED] == 3
        assert client.post(f"/api/projects/{pid}/library/rescore", headers=h).json() == {"rescored": 6}
        db.expire_all()
        assert db.get(Clip, first["clip_id"]).library_status == "excluded"  # rescoring never revives it

        # a full re-run on an old library: preprocessing detects the shots again; referenced clips survive
        # on the new shot they overlap, unreferenced ones go with their shot (no RESTRICT error from the slot)
        from app.models import Media, Shot
        from app.p2_preprocess import jobs
        at = kept.analysis_meta["superseded"]["at"]
        before = db.get(Clip, first["clip_id"]).shot_id
        jobs.preprocess(db, db.get(Media, mid))
        db.commit()
        db.expire_all()
        shots = {s.shot_id for s in db.query(Shot).filter(Shot.media_id == mid)}
        kept = db.get(Clip, first["clip_id"])
        assert kept is not None and kept.shot_id in shots and before not in shots
        assert kept.analysis_meta["superseded"]["at"] == at  # the first supersession record stays
        assert kept.analysis_meta["superseded"]["shot_before"]["shot_id"] == before
        assert db.query(Slot).one().clip_id == first["clip_id"] and db.query(EvalSampleItem).one().clip_id == coded
        assert all(db.get(Clip, c.clip_id) is None for c in new if c.library_status == "included")
    finally:
        registry.set_override(None)


# ----------------------------------------------------------------------------- model ensemble
def _stage_b_responder(override: dict | None = None, calls: list | None = None):
    """Second opinion: answers every fixed clip with the stage-A answers of the fake, except `override`."""
    def respond(system, parts, schema):
        text = parts[-1].text
        assert "Candidate clips are already marked" in text and "index" in schema["properties"]["clips"]["items"][
            "properties"]
        if calls is not None:
            calls.append(text)
        fixed = re.findall(r"clip (\d+): shot (\d+), ([\d.]+)-([\d.]+) s", text)
        out = []
        for k, n, _, _ in fixed:
            ind = base_answers(**EXAMPLE) if n == "1" else base_answers(blur="clear") if n == "2" else base_answers()
            if n == "1":
                ind.update(override or {})
            out.append({"index": int(k), "indicators": ind,
                        "hook_types": {h: "no" for h in ["surprise", "face_or_reaction", "product_first",
                                                         "sudden_motion", "curiosity_gap", "challenge", "near_miss",
                                                         "humor"]}})
        return {"clips": out}
    return respond


def _ensemble_world(client, auth, video, monkeypatch, fakes: dict):
    from app.core.llm.base import LLMUnavailable

    def factory(cfg):
        if cfg["provider"] not in fakes:
            raise LLMUnavailable(f"{cfg['provider']}: no key", kind="missing_key")
        return fakes[cfg["provider"]]

    orig = registry.resolve_task

    def resolve(task, project_id=None):
        rt = orig(task, project_id)
        rt.mode = "ensemble"
        return rt
    monkeypatch.setattr(registry, "resolve_task", resolve)
    registry.set_factory(factory)
    h = auth("creative")
    cat = client.post("/api/categories", headers=h, json={"name": "Game", "term_mapping": {"product": "gameplay"},
                                                          "conversion_type": "install"}).json()
    pid = client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"]}).json()[
        "project_id"]
    with video.open("rb") as f:
        mid = client.post(f"/api/projects/{pid}/media", headers=h, files={"file": ("demo.mp4", f, "video/mp4")},
                          data={"type": "video", "rights_cleared": "true"}).json()["media_id"]
    from app.p2_preprocess.jobs import process_media
    process_media(mid)
    return h, pid, mid


class _Named(FakeProvider):
    def __init__(self, model, responders, video=True):
        super().__init__(responders, video=video)
        self._m = model

    def model_id(self):
        return self._m


def test_ensemble_merges_second_opinion_conservatively(client, auth, db, video, queued, monkeypatch):
    calls: list = []
    stage_a = make_responder()
    fakes = {"gemini": _Named("gem-1", {"clip_analysis": lambda s, p, sch: (
                 _stage_b_responder()(s, p, sch) if "index" in sch["properties"]["clips"]["items"]["properties"]
                 else stage_a(s, p, sch))}),
             # GLM sees no movement and no face in the worked-example clip -> disagreement on two questions
             "glm": _Named("glm-1", {"clip_analysis": _stage_b_responder({"movement": "no", "face_visible": "no"},
                                                                         calls)}, video=True)}
    try:
        h, pid, mid = _ensemble_world(client, auth, video, monkeypatch, fakes)
        m = client.get(f"/api/media/{mid}", headers=h).json()
        assert m["processing_status"] == "ready", m["processing_error"]
        assert calls and "clip 0: shot 1" in calls[0]
        seg = m["analysis_summary"]["segments"][0]
        assert seg["provider"] == "gemini" and seg["ensemble"]["degraded"] is True  # tiebreak (anthropic) has no key
        lib = client.get(f"/api/projects/{pid}/library", headers=h).json()
        first = next(c for c in lib["clips"] if c["start_time"] == 0.0)
        d = client.get(f"/api/clips/{first['clip_id']}", headers=h).json()
        assert "gem-1" in d["model_version"] and "glm-1" in d["model_version"]
        e = d["analysis_meta"]["ensemble"]
        assert sorted(e["disagreements"]) == ["face_visible", "movement"]
        assert e["answers"]["gemini"]["indicators"]["movement"] == "yes"
        assert e["answers"]["glm"]["indicators"]["movement"] == "no"
        # conservative merge: attention 3 -> 1 (no movement, no face); hook = (10+4+12+3+10+5)/12
        assert d["indicator_responses"]["movement"] == "no" and d["feature_scores"]["attention"] == 1
        assert first["role_scores"]["hook"] == pytest.approx((10 + 4 + 12 + 3 * 1 + 10 + 5) / 12, abs=1e-4)
    finally:
        registry.set_factory(None)


def test_ensemble_without_second_member_keeps_stage_a(client, auth, db, video, queued, monkeypatch):
    stage_a = make_responder()
    fakes = {"glm": _Named("glm-1", {"clip_analysis": lambda s, p, sch: (
        _stage_b_responder()(s, p, sch) if "index" in sch["properties"]["clips"]["items"]["properties"]
        else stage_a(s, p, sch))})}
    try:
        h, pid, mid = _ensemble_world(client, auth, video, monkeypatch, fakes)  # gemini and anthropic: no key
        m = client.get(f"/api/media/{mid}", headers=h).json()
        assert m["processing_status"] == "ready", m["processing_error"]
        seg = m["analysis_summary"]["segments"][0]
        assert seg["provider"] == "glm" and seg["ensemble"]["degraded"] is True
        lib = client.get(f"/api/projects/{pid}/library", headers=h).json()
        first = next(c for c in lib["clips"] if c["start_time"] == 0.0)
        assert first["role_scores"]["hook"] == pytest.approx(50 / 12, abs=1e-4)
    finally:
        registry.set_factory(None)
