"""Supplementary clip observation: interface overlays and empty frame areas with time spans.
The model only answers fixed options with times (clip_overlay.md); code validates them (T3.5 correction rounds),
clamps them to the clip and computes the overlay share. clip_analysis.md and llm.json are untouched (RQ1 lock)."""
import re

import jsonschema
import pytest

from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from app.core.rules import load_settings
from app.p3_analysis import overlay as ov
from tests.test_analysis_pipeline_e2e import make_responder, queued, screen_responder, video  # noqa: F401  (fixtures)

CFG = load_settings("clip_overlay")
WINDOWS = [(0.2, 2.8), (3.0, 7.0)]


def item(k, ui="no", spans=(), ea="no", at=(), reason="none"):
    return {"index": k, "ui_overlay": {"value": ui, "spans": [{"start_sec": a, "end_sec": b} for a, b in spans],
                                       "reason": reason},
            "empty_area": {"value": ea, "at_sec": list(at), "reason": reason}}


# ----------------------------------------------------------------------------- pure
def test_schema_accepts_valid_and_rejects_free_values():
    schema = ov.overlay_schema(CFG)
    good = {"clips": [item(0), item(1, "brief", [(4.0, 5.0)], "yes", [6.0])]}
    jsonschema.validate(good, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"clips": [item(0, ui="sometimes")]}, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"clips": [{**item(0), "score": 3}]}, schema)  # no scores, no extra fields


def test_validation_golden():
    assert ov.validate_overlay({"clips": [item(0), item(1, "most", [(3.0, 6.5)])]}, WINDOWS, CFG) == []
    # tolerance 0.25 s around the clip is accepted
    assert ov.validate_overlay({"clips": [item(0, "brief", [(0.0, 1.0)]), item(1, "no", (), "yes", [7.2])]},
                               WINDOWS, CFG) == []
    errs = ov.validate_overlay({"clips": [item(0, "no", [(1.0, 2.0)], "yes", []),
                                          item(0), item(5)]}, WINDOWS, CFG)
    assert "clip 0: answered 2 times (answer every clip once)" in errs
    assert "clip 5: no such clip index (valid: 0-1)" in errs
    assert "clip 1: missing (answer every listed clip)" in errs
    assert "clip 0: ui_overlay is 'no' but spans are given (give an empty list)" in errs
    assert "clip 0: empty_area is 'yes' but no at_sec is given (give 1-3)" in errs
    errs = ov.validate_overlay({"clips": [item(0, "brief", []), item(1, "brief", [(5.0, 4.0), (2.0, 3.5)], "no",
                                                                                    [4.0])]}, WINDOWS, CFG)
    assert errs == ["clip 0: ui_overlay is 'brief' but no span is given (give at least one)",
                    "clip 1: ui_overlay span 5.0-4.0 ends before it starts",
                    "clip 1: ui_overlay span 2.0-3.5 lies outside the clip (3.00-7.00 s, segment seconds)",
                    "clip 1: empty_area is 'no' but at_sec is given (give an empty list)"]
    errs = ov.validate_overlay({"clips": [item(0), item(1, "no", (), "yes", [3.5, 4, 5, 6])]}, WINDOWS, CFG)
    assert errs == ["clip 1: empty_area has 4 at_sec (give at most 3)"]
    assert ov.bad_clip_indices(["clip 1: x", "clip 12: y", "other"]) == {1, 12}


def test_clip_record_is_in_clip_seconds_clamped_and_merged():
    """A tooltip over the board from 3.5 to 4.5 s of the clip, as seen in real footage."""
    ans = item(0, "brief", [(5.5, 6.5), (6.3, 6.9), (2.9, 3.1)], "yes", [7.1, 4.0, 4.0], reason="terrain tooltip")
    rec = ov.clip_record(ans, 2.0, 7.0)  # clip = segment 2.0-7.0 s, 5 s long
    assert rec["ui_overlay"] == {"value": "brief", "spans": [{"start": 0.9, "end": 1.1}, {"start": 3.5, "end": 4.9}],
                                 "share": 0.32, "reason": "terrain tooltip"}
    assert rec["empty_area"] == {"value": "yes", "at_sec": [2.0, 5.0], "reason": "terrain tooltip"}
    assert ov.merge_spans([(1, 2), (0, 1), (3, 4)]) == [(0, 2), (3, 4)]
    none = ov.clip_record(item(0), 2.0, 7.0)
    assert none["ui_overlay"]["spans"] == [] and none["ui_overlay"]["share"] == 0.0


def test_clips_text_lists_segment_times():
    t = ov.clips_text([(1, 0.2, 2.8, "a board"), (2, 3.0, 7.0, "a tooltip")])
    assert "clip 0: shot 1, 0.20-2.80 s: a board" in t and "clip 1: shot 2, 3.00-7.00 s: a tooltip" in t


# ----------------------------------------------------------------------------- end to end
def overlay_responder(calls: list):
    """First answer forgets the spans of a 'brief' clip -> one correction round; then a valid answer."""
    def respond(system, parts, schema):
        calls.append(parts)
        clips = [(int(k), float(s), float(e)) for k, s, e in
                 re.findall(r"clip (\d+): shot \d+, ([\d.]+)-([\d.]+) s", parts[-1].text)]
        out = []
        for k, s, _e in clips:
            if k == 0:
                spans = [] if len(calls) == 1 else [(s + 0.5, s + 1.0)]
                out.append(item(k, "brief", spans, "no", (), "a tooltip over the board"))
            else:
                out.append(item(k, "no", (), "yes", [s + 0.1], "flat dark lower half"))
        return {"clips": out}
    return respond


def test_overlay_observed_after_analysis_end_to_end(client, auth, db, video, queued):  # noqa: F811
    calls: list = []
    fake = FakeProvider({"clip_analysis": make_responder(), "clip_overlay": overlay_responder(calls),
                         "screen_content": screen_responder()}, video=True)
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
        from app.p2_preprocess.jobs import process_media
        process_media(mid)

        over = [c for c in fake.calls if c["task"] == "clip_overlay"]
        assert len(over) == 2 and over[1]["history"]  # one correction round (T3.5)
        assert "every listed clip" in over[0]["system"]
        assert type(over[0]["parts"][0]).__name__ == "VideoPart"

        from sqlalchemy import select

        from app.models import Clip, Shot
        clips = db.scalars(select(Clip).join(Shot).where(Shot.media_id == mid).order_by(Clip.start_time)).all()
        assert len(clips) == 3
        first = clips[0].analysis_meta["overlay"]
        assert first["instruction"] == "clip_overlay.md@1.2" and first["rules"] == "clip_overlay@1.0"
        assert first["model_version"] == "fake-model-1" and first["correction_rounds"] == 1
        assert first["route"]["task"] == "clip_analysis"
        assert first["ui_overlay"]["value"] == "brief"
        assert first["ui_overlay"]["spans"] == [{"start": 0.5, "end": 1.0}]  # clip seconds
        dur = clips[0].end_time - clips[0].start_time
        assert first["ui_overlay"]["share"] == pytest.approx(0.5 / dur, abs=1e-3)
        other = clips[1].analysis_meta["overlay"]
        assert other["empty_area"] == {"value": "yes", "at_sec": [0.1], "reason": "flat dark lower half"}
        assert clips[0].indicator_responses and "overlay" not in clips[0].indicator_responses  # T3.3 untouched

        # only_missing re-asks nothing; a full re-run replaces the record
        assert ov.observe_media_overlays(db, mid, only_missing=True)["observed"] == 0
        assert ov.observe_media_overlays(db, mid)["observed"] == 3
    finally:
        registry.set_override(None)


def test_overlay_failure_keeps_media_ready(client, auth, db, video, queued):  # noqa: F811
    fake = FakeProvider({"clip_analysis": make_responder(), "screen_content": screen_responder()},
                        video=True)  # no overlay answer at all
    registry.set_override(lambda task, fb: fake)
    try:
        h = auth("creative")
        cat = client.post("/api/categories", headers=h, json={"name": "Game", "conversion_type": "install"}).json()
        pid = client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"]}).json()[
            "project_id"]
        with video.open("rb") as f:
            mid = client.post(f"/api/projects/{pid}/media", headers=h, files={"file": ("demo.mp4", f, "video/mp4")},
                              data={"type": "video", "rights_cleared": "true"}).json()["media_id"]
        from app.p2_preprocess.jobs import process_media
        process_media(mid)
        m = client.get(f"/api/media/{mid}", headers=h).json()
        assert m["processing_status"] == "ready"
        from sqlalchemy import select

        from app.models import Clip, Shot
        clips = db.scalars(select(Clip).join(Shot).where(Shot.media_id == mid)).all()
        assert clips and all("overlay" not in c.analysis_meta for c in clips)  # unknown, not "no"
    finally:
        registry.set_override(None)
