"""Third-party content gate (KVKK 6698, report §3.4): the observation-only screen-content check (screen_content.md),
the library gates in code (p3_analysis.gates), the per-media exclusion spans (MEDIA.exclusions, an ERD deviation) and
the recording-artefact question."""
from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from app.core.rules import load_instruction, load_settings
from app.p3_analysis import gates
from app.p3_analysis.screen_content import clip_record, screen_schema, validate_screen
from tests.test_pipeline_f1 import make_responder, queued, screen_responder, video  # noqa: F401  (fixtures)


def _item(k, value, at=(), reason="r", shows=None, artifact=None):
    return {"index": k, "third_party_content": {"value": value, "at_sec": list(at), "reason": reason},
            "screen_shows": shows or {"value": "no_screen_visible", "orientation": "n/a", "at_sec": [], "reason": "-"},
            "recording_artifact": artifact or {"value": "no", "at_sec": [], "reason": "clean picture"}}


def _shows(value, orientation, at=()):
    return {"value": value, "orientation": orientation, "at_sec": list(at), "reason": "r"}


def test_screen_question_stays_out_of_rq1_and_its_schema_follows_the_options():
    cfg = load_settings("screen_content")
    ins = load_instruction("screen_content")
    assert ins.tag.startswith("screen_content.md@") and "third_party_content" in ins.text
    # RQ1 lock: the question is not in the clip-analysis protocol nor in the coders' item sets
    assert "third_party_content" not in load_instruction("clip_analysis").text
    assert "screen_content" not in str(load_settings("evaluation").get("rq1_item_sets"))
    enum = screen_schema(cfg)["properties"]["clips"]["items"]["properties"]["third_party_content"]
    assert enum["properties"]["value"]["enum"] == cfg.get("options")


def test_validation_errors_are_sent_back():
    w = [(0.0, 2.0), (2.0, 5.0)]
    assert validate_screen({"clips": [_item(0, "no"), _item(1, "yes", [3.0])]}, w) == []
    errs = validate_screen({"clips": [_item(0, "yes"), _item(1, "no", [3.0]), _item(1, "no"), _item(4, "no")]}, w)
    assert any("clip 0: third_party_content is 'yes' but no at_sec" in e for e in errs)
    assert any("clip 1: third_party_content is 'no' but at_sec" in e for e in errs)
    assert any("clip 1: answered 2 times" in e for e in errs) and any("clip 4: no such clip" in e for e in errs)
    errs = validate_screen({"clips": [_item(0, "yes", [9.0]), _item(1, "yes", [2.5, 3, 4, 4.5])]}, w)
    assert any("clip 0: third_party_content at_sec 9.0 lies outside" in e for e in errs)
    assert any("clip 1: third_party_content has 4 at_sec" in e for e in errs)
    assert clip_record(_item(1, "yes", [1.9, 3.0]), 2.0, 5.0)["at_sec"] == [0.0, 1.0]  # clamped, clip seconds


def test_screen_shows_is_validated_and_stored():
    """What the main device screen shows and its orientation, observation only."""
    cfg = load_settings("screen_content")
    w = [(0.0, 2.0), (2.0, 5.0)]
    ok = [_item(0, "no", shows=_shows("navigation_map", "landscape", [1.0])),
          _item(1, "no", shows=_shows("no_screen_visible", "n/a"))]
    assert validate_screen({"clips": ok}, w) == []
    bad = [_item(0, "no", shows=_shows("navigation_map", "n/a")),
           _item(1, "no", shows=_shows("no_screen_visible", "portrait", [3.0]))]
    errs = validate_screen({"clips": bad}, w)
    assert any("clip 0: screen_shows is 'navigation_map' but orientation is 'n/a'" in e for e in errs)
    assert any("clip 0: screen_shows is 'navigation_map' but no at_sec" in e for e in errs)
    assert any("clip 1: screen_shows is 'no_screen_visible' but orientation is 'portrait'" in e for e in errs)
    assert any("clip 1: screen_shows is 'no_screen_visible' but at_sec is given" in e for e in errs)
    errs = validate_screen({"clips": [_item(0, "no", shows=_shows("other_app_ui", "both", [7.0]))]}, w[:1])
    assert any("clip 0: screen_shows at_sec 7.0 lies outside the clip" in e for e in errs)
    rec = clip_record(_item(1, "no", shows=_shows("navigation_map", "landscape", [4.5])), 2.0, 5.0)
    assert rec["screen_shows"] == {"value": "navigation_map", "orientation": "landscape", "at_sec": [2.5],
                                   "reason": "r"}
    assert "screen_shows" in screen_schema(cfg)["properties"]["clips"]["items"]["required"]


def test_recording_artifact_is_validated_and_stored():
    """Is the picture a recording artefact (screen-in-screen, editor window, torn frame)."""
    cfg = load_settings("screen_content")
    assert "recording_artifact" in cfg.get("exclusion_reasons")  # the span reason the gate writes is a valid one
    ins = load_instruction("screen_content")
    assert "### `recording_artifact`" in ins.text and "recording_artifact" not in load_instruction("clip_analysis").text
    # a screen recording is itself the main screen for screen_shows; it must never be answered no_screen_visible
    shows = ins.text.split("### `screen_shows`")[1].split("### `recording_artifact`")[0]
    assert "screen recording" in shows and "never `no_screen_visible`" in shows
    assert "recording_artifact" in screen_schema(cfg)["properties"]["clips"]["items"]["required"]
    w = [(0.0, 2.0), (2.0, 5.0)]
    art = {"value": "yes", "at_sec": [3.0], "reason": "a smaller copy of the picture inside it"}
    assert validate_screen({"clips": [_item(0, "no"), _item(1, "no", artifact=art)]}, w) == []
    errs = validate_screen({"clips": [_item(0, "no", artifact={**art, "at_sec": []}),
                                      _item(1, "no", artifact={"value": "no", "at_sec": [3.0], "reason": "r"})]}, w)
    assert any("clip 0: recording_artifact is 'yes' but no at_sec" in e for e in errs)
    assert any("clip 1: recording_artifact is 'no' but at_sec is given" in e for e in errs)
    errs = validate_screen({"clips": [_item(0, "no", artifact=art)]}, w[:1])
    assert any("clip 0: recording_artifact at_sec 3.0 lies outside the clip" in e for e in errs)
    rec = clip_record(_item(1, "no", artifact=art), 2.0, 5.0)
    assert rec["recording_artifact"] == {"value": "yes", "at_sec": [1.0], "reason": art["reason"]}


def test_artifact_yes_excludes_and_an_older_answer_is_unchecked():
    """Golden: an artefact answer 'yes' excludes the clip (the gate runs after third-party content). An answer from
    rules older than the artefact question keeps the clip's status and marks it unchecked, so a version bump does not
    fail-close the whole library."""
    run = {"run_id": "r1", "screen_required": "screen_content@1.2", "quality_gate": {"code": None}}
    art = {"value": "yes", "at_sec": [0.4], "reason": "an editor window is visible next to the picture"}
    yes = {**run, "screen_content": {"value": "no", "reason": "no screen", "rules": "screen_content@1.2",
                                     "recording_artifact": art}}
    ok, why, meta = gates.decide(yes, None, 0, 3, None)
    assert not ok and why == ("recording_artifact: an editor window is visible next to the picture (screen-content "
                              "check, screen_content@1.2)")
    assert meta["quality_gate"]["recording_artifact_check"] == "checked" and meta["quality_gate"]["third_party"] is None
    both = {**yes, "screen_content": {**yes["screen_content"], "value": "yes", "reason": "a feed"}}
    assert gates.decide(both, None, 0, 3, None)[1].startswith("third_party_content")  # the first gate is shown
    clean = {**run, "screen_content": {**yes["screen_content"], "recording_artifact": {**art, "value": "no"}}}
    assert gates.decide(clean, None, 0, 3, None)[0]
    old = {**run, "screen_content": {"value": "no", "reason": "no screen", "rules": "screen_content@1.1"}}
    ok, why, meta = gates.decide(old, None, 0, 3, None)
    assert ok and why is None
    assert meta["quality_gate"]["recording_artifact_check"].startswith("unchecked (screen_content@1.1")
    from types import SimpleNamespace as NS

    from app.p3_analysis.screen_content import excluding, model_spans
    cfg = load_settings("screen_content")
    assert excluding(both["screen_content"], cfg) == [("third_party_content", "a feed"), ("recording_artifact",
                                                                                          art["reason"])]
    sp = model_spans(NS(exclusions=[{"start": 0, "end": 1, "reason": "other", "source": "user"}]),
                     [(7, 2.0, 4.0, "editor window", "recording_artifact"), (8, 5.0, 6.0, "a feed")], cfg)
    assert [(x["source"], x["reason"], x.get("clip_id")) for x in sp] == [
        ("user", "other", None), ("model", "recording_artifact", 7), ("model", "third_party_content", 8)]


def test_gates_decide_in_order_and_fail_closed():
    run = {"run_id": "r1", "screen_required": "screen_content@1.1", "quality_gate": {"code": None}}
    ok, why, meta = gates.decide(run, None, 0, 3, None)
    assert not ok and "check missing" in why  # clip of a run with the check, no answer: excluded (fail closed)
    assert meta["quality_gate"]["third_party_check"] == "required"
    ok, why, _ = gates.decide({}, None, 0, 3, None)
    assert ok and why is None  # clips analysed before the check existed are not touched by it
    yes = {**run, "screen_content": {"value": "yes", "reason": "a phone plays a video of a person"}}
    ok, why, meta = gates.decide(yes, None, 0, 3, None)
    assert not ok and why.startswith("third_party_content: a phone plays")
    assert meta["exclusion_reason"] == why and meta["quality_gate"]["third_party"] == why
    no = {**run, "screen_content": {"value": "no", "reason": "no screen"}}
    assert gates.decide(no, None, 0, 3, None)[0]
    spans = [{"start": 2.9, "end": 4.0, "reason": "third_party_content", "source": "user", "note": "TikTok on phone"}]
    ok, why, _ = gates.decide(no, None, 0, 3, spans)
    assert not ok and "overlaps the excluded span 2.90-4.00 s (user, TikTok on phone)" in why  # any overlap
    assert gates.decide(no, None, 0, 2.9, spans)[0]  # touching is not overlapping
    ok, why, _ = gates.decide(yes, "technical_quality score 2 <= 2", 0, 3, spans)
    assert why.startswith("technical_quality")  # the first failing gate is shown; all stay in quality_gate


def test_a_refresh_never_fail_closes_legacy_clips():
    """Media analysed before the check existed (a run_id but no screen_required stamp): a gate refresh keeps the
    status and marks the clip unchecked; once the check answers, the answer decides."""
    legacy = {"run_id": "r0", "quality_gate": {"code": None}}
    ok, why, meta = gates.decide(legacy, None, 0, 3, [])
    assert ok and why is None and meta["quality_gate"]["third_party_check"].startswith("unchecked (legacy")
    failed = {**legacy, "screen_content": {"value": None, "error": "provider down"}}
    assert gates.decide(failed, None, 0, 3, None)[0]  # a failed check on a legacy clip does not flip it either
    yes = {**legacy, "screen_content": {"value": "yes", "reason": "a phone plays a video of a person"}}
    ok, why, meta = gates.decide(yes, None, 0, 3, None)
    assert not ok and why.startswith("third_party_content") and meta["quality_gate"]["third_party_check"] == "checked"


def _project_media(client, auth, video):  # noqa: F811
    h = auth("creative")
    cat = client.post("/api/categories", headers=h, json={"name": "Game", "term_mapping": {"product": "gameplay"},
                                                          "conversion_type": "install"}).json()
    pid = client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"]}).json()[
        "project_id"]
    with video.open("rb") as f:
        mid = client.post(f"/api/projects/{pid}/media", headers=h, files={"file": ("demo.mp4", f, "video/mp4")},
                          data={"type": "video", "rights_cleared": "true"}).json()["media_id"]
    return h, pid, mid


def test_yes_answer_excludes_the_clip_and_records_the_span(client, auth, db, video, queued):  # noqa: F811
    from app.models import Clip, Media, Shot
    from app.p2_preprocess.jobs import process_media
    from tests.test_clip_state import state_responder

    calls: list = []
    fake = FakeProvider({"clip_analysis": make_responder(), "clip_state": state_responder(),
                         "screen_content": screen_responder({3}, calls, map_shots={1}, artifact_shots={2})},
                        video=True)
    registry.set_override(lambda task, fb: fake)
    try:
        h, pid, mid = _project_media(client, auth, video)
        process_media(mid)
        db.expire_all()
        media = db.get(Media, mid)
        assert media.processing_status == "ready" and len(calls) == 1
        assert media.processing_progress["screen_check"]["yes"] == 1 and media.processing_progress["message"] is None
        assert set(media.processing_progress["cost_by_pass"]) == {"analysis", "overlay", "screen_content",
                                                                  "clip_state"}
        assert media.processing_progress["clip_state"]["status"] == "done"
        clips = {c.clip_id: c for c in db.query(Clip).join(Shot).filter(Shot.media_id == mid)}
        shot3 = [c for c in clips.values() if c.start_time >= 6.9]
        assert len(shot3) == 1 and shot3[0].library_status == "excluded"
        meta = shot3[0].analysis_meta
        assert meta["exclusion_reason"].startswith("third_party_content")
        assert meta["screen_content"]["instruction"].startswith("screen_content.md@")
        assert meta["screen_content"]["model_version"] == "fake-model-1" and meta["screen_content"]["at_sec"]
        shot2 = sorted(clips.values(), key=lambda c: c.start_time)[1:-1]  # blurred: the model gate comes first
        assert len(shot2) == 1 and shot2[0].library_status == "excluded"
        g2 = shot2[0].analysis_meta["quality_gate"]
        assert g2["recording_artifact"].startswith("recording_artifact: a smaller copy")
        assert shot2[0].analysis_meta["exclusion_reason"].startswith("technical_quality")
        assert media.processing_progress["screen_check"]["yes"] == 1
        assert [(sp["source"], sp["reason"], sp["clip_id"]) for sp in media.exclusions] == [
            ("model", "recording_artifact", shot2[0].clip_id), ("model", "third_party_content", shot3[0].clip_id)]
        lib = client.get(f"/api/projects/{pid}/library", headers=h).json()["summary"]
        assert lib["included"] == 1 and lib["excluded_by_reason"]["third_party_content: a phone screen plays a video "
                                                                   "of a person"] == 1
        # re-scoring re-applies every gate: the clip stays out
        client.post(f"/api/projects/{pid}/library/rescore", headers=h)
        db.expire_all()
        assert db.get(Clip, shot3[0].clip_id).library_status == "excluded"
        rep = client.get(f"/api/media/{mid}/quality-report", headers=h).json()
        assert rep["exclusions"][0]["source"] == "model"
        first = min(clips.values(), key=lambda c: c.start_time)  # shot 1: the key use moment for planning
        shows = first.analysis_meta["screen_content"]["screen_shows"]
        assert (shows["value"], shows["orientation"]) == ("navigation_map", "landscape")
        current = f"screen_content@{load_settings('screen_content').version}"
        assert first.analysis_meta["screen_content"]["rules"] == current
        # an answer of older rules is asked again (version bump); current answers are not
        from app.p3_analysis.screen_content import check_media_screens
        old_sc = {**first.analysis_meta["screen_content"], "rules": "screen_content@1.1"}
        first.analysis_meta = {**first.analysis_meta, "screen_content": old_sc}
        db.commit()
        assert check_media_screens(db, mid)["checked"] == 1 and len(calls) == 2
        db.expire_all()
        assert [x["clip_id"] for x in db.get(Media, mid).exclusions] == [shot2[0].clip_id, shot3[0].clip_id]  # kept
    finally:
        registry.set_override(None)


def test_manual_spans_regate_clips_and_reach_preprocessing(client, auth, db, video, queued):  # noqa: F811
    from app.models import Clip, Media, Shot
    from app.p2_preprocess.jobs import process_media

    fake = FakeProvider({"clip_analysis": make_responder(), "screen_content": screen_responder()}, video=True)
    registry.set_override(lambda task, fb: fake)
    try:
        h, pid, mid = _project_media(client, auth, video)
        process_media(mid)
        first = client.get(f"/api/projects/{pid}/library", headers=h).json()["clips"]
        hook = next(c for c in first if c["start_time"] == 0.0)
        assert hook["library_status"] == "included"

        bad = client.put(f"/api/media/{mid}/exclusions", headers=h, json=[{"start": 1, "end": 2, "reason": "x"}])
        assert bad.status_code == 422
        assert client.put(f"/api/media/{mid}/exclusions", headers=h,
                          json=[{"start": 5, "end": 4, "reason": "personal_data"}]).status_code == 422
        r = client.put(f"/api/media/{mid}/exclusions", headers=h,
                       json=[{"start": 1.0, "end": 2.0, "reason": "third_party_content", "note": "screen"}])
        assert r.status_code == 200 and r.json()["exclusions"][0]["source"] == "user"
        db.expire_all()
        clip = db.get(Clip, hook["clip_id"])
        assert clip.library_status == "excluded" and "overlaps the excluded span 1.00-2.00 s" in \
            clip.analysis_meta["exclusion_reason"]
        assert client.put(f"/api/media/{mid}/exclusions", headers=h, json=[]).status_code == 200  # removed again
        db.expire_all()
        assert db.get(Clip, hook["clip_id"]).library_status == "included"

        # a span set before (re)processing is a rejection: the model never sees it, no clip overlaps it
        client.put(f"/api/media/{mid}/exclusions", headers=h,
                   json=[{"start": 3.5, "end": 6.5, "reason": "third_party_content"}])
        process_media(mid)
        db.expire_all()
        rep = client.get(f"/api/media/{mid}/quality-report", headers=h).json()
        rej = [x for x in rep["rejected"] if x["reason"] == "third_party_content"]
        assert rej and rej[0]["measure"] == "excluded span" and rej[0]["start"] == 3.5
        active = [c for c in db.query(Clip).join(Shot).filter(Shot.media_id == mid)
                  if c.library_status == "included"]
        assert active and all(c.end_time <= 3.5 or c.start_time >= 6.5 for c in active)
        assert db.get(Media, mid).exclusions[0]["source"] == "user"  # the user's span survives the check
    finally:
        registry.set_override(None)


def test_failed_check_keeps_clips_out_until_it_succeeds(client, auth, db, video, queued):  # noqa: F811
    from app.models import Clip, Media, Shot
    from app.p2_preprocess.jobs import process_media
    from app.p3_analysis.screen_content import check_media_screens

    fake = FakeProvider({"clip_analysis": make_responder()}, video=True)  # no screen-content answer at all
    registry.set_override(lambda task, fb: fake)
    try:
        h, pid, mid = _project_media(client, auth, video)
        process_media(mid)
        db.expire_all()
        media = db.get(Media, mid)
        assert media.processing_status == "ready" and "screen-content check incomplete" in \
            media.processing_progress["message"]
        clips = list(db.query(Clip).join(Shot).filter(Shot.media_id == mid))
        assert clips and all(c.library_status == "excluded" for c in clips)

        fake.responders["screen_content"] = screen_responder()
        out = check_media_screens(db, mid)
        assert out["checked"] == 3 and out["library"]["included"] == 2
        assert check_media_screens(db, mid)["segments"] == 0  # valid answers are not asked again
    finally:
        registry.set_override(None)
