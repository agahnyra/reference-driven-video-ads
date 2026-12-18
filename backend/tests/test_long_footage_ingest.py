"""Long mixed footage. Pure rules of analysis windows, request planning, speech snapping and near duplicates, and the
resumable run (idempotent requests, cost cap pause and resume) with a fake model."""
import numpy as np
import pytest

from app.core.llm import budget, registry
from app.core.llm.fake import FakeProvider
from app.core.rules import load_settings
from app.p3_analysis import dedup, segments, speech
from tests.test_analysis_pipeline_e2e import make_responder, queued, screen_responder, video  # noqa: F401  (fixtures)

BUDGET = {"tokens_per_clip": 1250, "extra_clip_every_sec": 10.0, "budget_share": 0.8}


# ----------------------------------------------------------------------------- windows and request planning
def test_long_span_is_split_into_equal_windows():
    w = segments.windows_of([{"shot": 0, "start": 0.0, "end": 8.0}, {"shot": 1, "start": 10.0, "end": 55.0}], 20.0)
    assert [(x["shot"], x["start"], x["end"], x["k"], x["of"], x["long"]) for x in w] == [
        (0, 0.0, 8.0, 0, 1, False), (1, 10.0, 25.0, 0, 3, True), (1, 25.0, 40.0, 1, 3, True),
        (1, 40.0, 55.0, 2, 3, True)]
    assert all(x["span_start"] == 10.0 and x["span_end"] == 55.0 for x in w[1:])


def test_plan_never_spans_a_gap_and_isolates_long_windows():
    spans = [{"shot": 0, "start": 0.0, "end": 4.0}, {"shot": 1, "start": 4.0, "end": 9.0},
             {"shot": 2, "start": 12.0, "end": 15.0},  # 9-12 rejected: a gap
             {"shot": 3, "start": 15.0, "end": 60.0}]  # long: three windows
    groups = segments.plan(segments.windows_of(spans, 20.0), 60.0, 25, 16000, BUDGET)
    assert [[(w["shot"], w["k"]) for w in g] for g in groups] == [
        [(0, 0), (1, 0)], [(2, 0)], [(3, 0)], [(3, 1)], [(3, 2)]]


def test_plan_respects_the_output_token_budget():
    # 4000 * 0.8 // 1250 = 2 expected clips per request; 9.5 s windows expect one clip each
    spans = [{"shot": i, "start": i * 9.5, "end": (i + 1) * 9.5} for i in range(5)]
    groups = segments.plan(segments.windows_of(spans, 20.0), 60.0, 25, 4000, BUDGET)
    assert [len(g) for g in groups] == [2, 2, 1]


# ----------------------------------------------------------------------------- speech
CFG = {"snap_max_sec": 1.0, "sentence_gap_sec": 0.3, "speech_share_min": 0.2, "unheard_min_sec": 0.5}
DUR = {"min_sec": 1.0, "max_sec": 15.0}


def _words(*items):
    return [{"text": t, "start": a, "end": b} for t, a, b in items]


WORDS = _words(("Build", 1.0, 1.4), ("your", 1.45, 1.7), ("city.", 1.75, 2.2),
               ("Then", 3.0, 3.3), ("defend", 3.35, 3.8), ("it.", 3.85, 4.3))


def test_sentences_and_cut_points():
    sents = speech.sentences(WORDS, 0.3)
    assert sents == [(1.0, 2.2), (3.0, 4.3)]
    assert speech.cut_points(sents, 0.3) == pytest.approx([0.85, 2.6, 4.45])


def test_edge_inside_a_sentence_moves_to_the_nearest_boundary():
    s, e, info = speech.snap_clip(0.5, 3.5, 0.0, 10.0, WORDS, CFG, DUR)
    assert (s, e) == (0.5, 2.6)  # "Then defend" would be cut: the end moves back to the pause
    assert info["snapped"] and info["cut_mid_sentence"] == {"start": False, "end": False}


def test_edge_stays_and_is_flagged_when_the_window_blocks_the_move():
    s, e, info = speech.snap_clip(0.5, 3.5, 0.0, 3.6, WORDS, {**CFG, "snap_max_sec": 0.5}, DUR)
    assert (s, e) == (0.5, 3.5) and info["cut_mid_sentence"]["end"]  # 2.6 is 0.9 s away, 4.45 outside


# voice activity without words (Whisper can miss Turkish lines): 6.0-8.0 s is speech nobody transcribed
VOICED = [(0.95, 2.25), (2.95, 4.35), (6.0, 8.0)]


def test_edge_in_speech_without_words_is_snapped_to_its_boundary():
    s, e, info = speech.snap_clip(4.6, 7.4, 0.0, 10.0, WORDS, CFG, DUR, VOICED)
    assert (s, e) == (4.6, 8.15) and info["snapped"]  # 8.0 + half a pause
    assert speech.speech_spans(WORDS, 0.3, VOICED, 0.5) == [(1.0, 2.2), (3.0, 4.3), (6.0, 8.0)]  # no pad slivers


def test_edge_in_speech_without_words_is_flagged_when_it_cannot_move():
    s, e, info = speech.snap_clip(4.6, 7.0, 0.0, 7.5, WORDS, CFG, DUR, VOICED)
    assert (s, e) == (4.6, 7.0) and info["cut_mid_sentence"]["end"]
    _, _, info = speech.snap_clip(4.6, 7.0, 0.0, 7.5, WORDS, CFG, DUR)  # without voice activity nothing is seen
    assert not info["cut_mid_sentence"]["end"]


def test_every_edge_inside_speech_is_snapped_or_flagged():
    spans = speech.speech_spans(WORDS, 0.3, VOICED, 0.5)
    for k in range(0, 100):
        a = k * 0.09
        for lo, hi in ((0.0, 10.0), (a - 0.2, a + 2.2)):  # free window / a window that blocks most moves
            s, e, info = speech.snap_clip(a, a + 1.9, lo, hi, WORDS, CFG, DUR, VOICED)
            for edge, t0, t1 in (("start", a, s), ("end", a + 1.9, e)):
                if speech.inside_sentence(t0, spans):
                    assert t1 != t0 or info["cut_mid_sentence"][edge], (a, edge, lo, hi)
                    assert info["cut_mid_sentence"][edge] or not speech.inside_sentence(t1, spans)


def test_speech_meta_marks_speech_clips():
    m = speech.speech_meta(0.8, 4.5, WORDS, CFG)
    assert m["has_speech"] and m["words"] == 6 and m["text"].startswith("Build your city.")
    assert [(x["start"], x["end"], x["text"]) for x in m["sentences"]] == [
        (0.2, 1.4, "Build your city."), (2.2, 3.5, "Then defend it.")]  # from the clip start
    assert m["sentences"][1]["words"][-1] == ["it.", 3.05, 3.5]  # clip seconds; word-timed subtitles from audio
    tr = speech.words_of([{"language": "tr", "words": _words(("Yolu", 1.0, 1.4), ("ilerlet.", 1.45, 2.0))},
                          {"language": "en", "words": _words(("Go.", 3.0, 3.3))}])
    assert [x["lang"] for x in speech.speech_meta(0.0, 4.0, tr, CFG)["sentences"]] == ["tr", "en"]
    assert not speech.speech_meta(5.0, 8.0, WORDS, CFG)["has_speech"]


def test_filter_segments_drops_hallucinated_lines():
    flt = {"no_speech_prob_max": 0.6, "avg_logprob_min": -1.0, "min_chars": 2}
    segs = [{"text": "Hello there", "no_speech_prob": 0.1, "avg_logprob": -0.3},
            {"text": "Thanks for watching", "no_speech_prob": 0.9, "avg_logprob": -0.3},
            {"text": "mm", "no_speech_prob": 0.1, "avg_logprob": -1.5}]
    assert [s["text"] for s in speech.filter_segments(segs, flt)] == ["Hello there"]


# ----------------------------------------------------------------------------- near duplicates
def test_dct_hash_separates_pictures():
    rng = np.random.default_rng(0)
    a = rng.random((90, 160)) * 0.5 + np.linspace(0, 0.5, 160)[None, :]
    b = np.clip(a * 1.05 + rng.normal(0, 0.01, a.shape), 0, 1)  # re-encoded, slightly brighter
    c = rng.random((90, 160))
    ha, hb, hc = (dedup.dct_hash(x) for x in (a, b, c))
    assert dedup.hamming(ha, hb) <= 10 < dedup.hamming(ha, hc)


def _seq(seed: int, n: int) -> list[str]:
    """n frame hashes of one piece of footage (each frame an independent picture)."""
    rng = np.random.default_rng(seed)
    return [format(dedup.dct_hash(rng.random((72, 128))), "016x") for _ in range(n)]


def test_same_footage_with_other_in_out_points_is_a_near_duplicate():
    """A copy of the footage cut 2 s later and 3 s longer still shares most of its frames."""
    cfg = load_settings("preprocess").get("near_duplicate")
    footage = _seq(1, 30)
    orig, copy, other = footage[2:16], footage[6:24], _seq(2, 14)
    assert dedup.shared_frames(orig, copy, cfg["max_hamming"]) == 10
    assert dedup.near_duplicate(orig, copy, cfg) and not dedup.near_duplicate(orig, other, cfg)
    assert not dedup.near_duplicate(footage[:2], footage[:2], cfg)  # under min_shared_frames (1.5 s)
    assert dedup.groups({1: orig, 2: copy, 3: other}, cfg) == {1: [1, 2], 2: [1, 2]}


def test_comma_pause_is_not_a_sentence_end():
    w = _words(("Build", 246.98, 247.58), ("paths,", 247.58, 248.18), ("then", 248.54, 248.6),
               ("escape.", 248.6, 248.9), ("Plan", 250.12, 250.4))
    assert speech.sentences(w, 0.3) == [(246.98, 248.9), (250.12, 250.4)]


# ----------------------------------------------------------------------------- resumable run
def _project_media(client, auth, video):  # noqa: F811
    h = auth("creative")
    cat = client.post("/api/categories", headers=h, json={"name": "Game", "conversion_type": "install"}).json()
    pid = client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"]}).json()[
        "project_id"]
    with video.open("rb") as f:
        mid = client.post(f"/api/projects/{pid}/media", headers=h, files={"file": ("demo.mp4", f, "video/mp4")},
                          data={"type": "video", "rights_cleared": "true"}).json()["media_id"]
    return h, pid, mid


def test_resumable_run_is_idempotent_and_pauses_at_the_cost_cap(client, auth, db, video, queued,  # noqa: F811
                                                                  monkeypatch, isolated_cost_ledger):
    from app.models import Clip, Media, Shot
    from app.p2_preprocess import jobs, progress
    from app.p3_analysis import pipeline

    fake = FakeProvider({"clip_analysis": make_responder()}, video=True)
    registry.set_override(lambda task, fb: fake)
    try:
        h, pid, mid = _project_media(client, auth, video)
        assert queued[-1] == ("app.p2_preprocess.jobs.process_media", mid, True)  # chained run
        media = db.get(Media, mid)
        jobs.preprocess(db, media)
        db.commit()
        run = progress.save(db, media, progress.new_run())["run_id"]
        segs = pipeline.start_analysis(db, mid, run)
        assert len(segs) == 1

        def active():
            db.expire_all()
            return [c for c in db.query(Clip).join(Shot).filter(Shot.media_id == mid) if not pipeline.is_superseded(c)]

        assert pipeline.analyze_next_segment(db, mid) is False
        first = sorted(c.clip_id for c in active())
        assert len(first) == 3 and all(c.analysis_meta["run_id"] == run for c in active())
        assert all(c.analysis_meta["source_window"]["of"] == 1 for c in active())
        m = active()[0].analysis_meta  # the render recovery reads the window measurements from "measures"
        assert {"jitter_median", "sharp_rel_median", "luma_mean", "bright_p99_min"} <= set(m["measures"])
        assert m["quality"]["source_resolution"] == "640x360" and m["quality_gate"]["code"] is None
        prog = db.get(Media, mid).processing_progress
        assert prog["done"] == prog["total"] == 1 and prog["cost_usd"] > 0
        assert prog["llm_cost"]["scope"] == budget.media_scope(mid)

        # the job died after its clips were written: the request runs again and replaces its own clips
        prog["segments"][0]["status"] = "running"
        progress.save(db, db.get(Media, mid), prog)
        assert pipeline.analyze_next_segment(db, mid) is False
        again = sorted(c.clip_id for c in active())
        assert len(again) == 3 and not set(again) & set(first)

        # the cap: the next call would pass it -> nothing is sent, the request stays pending, the run pauses
        prog = dict(db.get(Media, mid).processing_progress)
        prog["segments"][0]["status"] = "pending"
        progress.save(db, db.get(Media, mid), prog, cost_cap_usd=prog["cost_usd"] + 0.001)
        sent = len(fake.calls)
        with pytest.raises(pipeline.CostCapReached):
            pipeline.analyze_next_segment(db, mid)
        assert len(fake.calls) == sent
        prog = db.get(Media, mid).processing_progress
        assert prog["segments"][0]["status"] == "pending"
        assert active() == []  # a pending request holds no clips of the run; resume writes them again

        # resume: a new allowance from what was spent; the job continues the same run
        enq: list = []
        assert jobs.resume_media(db, db.get(Media, mid), enqueue_fn=lambda *a, **k: enq.append(a)) == \
            "analyze_segment_job"
        assert enq == [("app.p2_preprocess.jobs.analyze_segment_job", mid, run)]
        prog = db.get(Media, mid).processing_progress
        assert prog["cost_base_usd"] == pytest.approx(prog["cost_usd"]) and prog["cost_cap_usd"] > prog["cost_usd"]
        assert pipeline.analyze_next_segment(db, mid) is False
        assert len(active()) == 3
        assert pipeline.finish_analysis(db, mid)["segments"][0]["index"] == 0
    finally:
        registry.set_override(None)


def test_resume_and_quality_report_routes(client, auth, db, video, queued):  # noqa: F811
    from app.models import Media
    from app.p2_preprocess import jobs, progress

    h, pid, mid = _project_media(client, auth, video)
    assert client.get(f"/api/media/{mid}/quality-report", headers=h).status_code == 404  # not preprocessed
    media = db.get(Media, mid)
    jobs.preprocess(db, media)
    media.processing_status = "failed"
    progress.save(db, media, {**progress.new_run(), "segments": [
        {"index": 0, "start": 0.0, "end": 10.0, "status": "error", "clips": 0, "cost_usd": 0.0, "attempts": 1,
         "error": "gemini: timeout"}]})
    rep = client.get(f"/api/media/{mid}/quality-report", headers=h).json()
    assert rep["rejected"] == [] and [round(s["end"] - s["start"], 1) for s in rep["usable_spans"]] == [3.0, 4.0, 3.0]
    assert rep["settings"].startswith("footage_quality@")

    r = client.post(f"/api/media/{mid}/resume", headers=h)
    assert r.status_code == 202 and r.json()["processing_status"] == "processing"
    assert r.json()["processing_progress"]["segments"][0]["status"] == "pending"  # a model error is tried again
    assert queued[-1][:2] == ("app.p2_preprocess.jobs.analyze_segment_job", mid)
    assert client.post(f"/api/media/{mid}/resume", headers=h).status_code == 409  # already processing


def test_a_held_media_is_never_started(client, auth, db, video, queued):  # noqa: F811
    """A media on hold: resume, analyze and the processing job refuse it until it is released."""
    from app.models import Media
    from app.p2_preprocess import jobs, progress

    h, pid, mid = _project_media(client, auth, video)
    progress.hold(db, db.get(Media, mid), "third_party_content gate first")
    for route in ("resume", "analyze"):
        r = client.post(f"/api/media/{mid}/{route}", headers=h)
        assert r.status_code == 409 and r.json()["detail"].startswith("held: third_party_content gate first")
    jobs.process_media(mid)
    db.expire_all()
    m = db.get(Media, mid)
    assert m.processing_status == "uploaded" and m.processing_progress["stage"] == "held" and not m.proxy_path
    progress.release(db, m)
    assert client.post(f"/api/media/{mid}/analyze", headers=h).status_code == 202


def test_old_list_hashes_are_hashed_again(client, auth, db, video, queued):  # noqa: F811
    """Clips that stored a plain list of 3 hashes, not {step, frames}, are re-hashed instead of crashing."""
    from app.models import Clip, Shot
    from app.p2_preprocess.jobs import process_media
    from app.p3_analysis import dedup


    fake = FakeProvider({"clip_analysis": make_responder(), "screen_content": screen_responder()}, video=True)
    registry.set_override(lambda task, fb: fake)
    try:
        h, pid, mid = _project_media(client, auth, video)
        process_media(mid)
        c = db.query(Clip).join(Shot).filter(Shot.media_id == mid).first()
        c.analysis_meta = {**c.analysis_meta, "phash": ["0" * 16] * 3}
        db.commit()
        assert dedup.hash_media_clips(db, mid) == 1
        assert isinstance(db.get(Clip, c.clip_id).analysis_meta["phash"]["frames"], list)
        assert dedup.hash_media_clips(db, mid) == 0
    finally:
        registry.set_override(None)
