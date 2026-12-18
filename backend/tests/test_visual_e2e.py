"""UC14 end to end with a fake model (DFD 8.0): candidate frames from library clips (dark frame dropped), frame
observations + headline (first answer has a claim term -> one correction round), frame chosen by code, one PNG per
format, visual report (R8), served as image/png, approved by the user."""
import json

from PIL import Image

from app.core import storage
from app.core.llm import registry
from app.core.llm.base import ImagePart
from app.core.llm.fake import FakeProvider
from app.core.rules import load_instruction
from tests.test_planning_e2e import av_video, library, queued  # noqa: F401  (fixtures)


def _responder(state):
    def r(system, parts, schema):
        head = json.loads(parts[0].text.split("\n", 1)[1])
        labels = [f["label"] for f in head["frames"]]
        state["labels"] = labels
        state["images"] = [p.label for p in parts if isinstance(p, ImagePart)]
        frames = []
        for i, lb in enumerate(labels):
            good = i == 1  # the second frame gets the best observations
            frames.append({"label": lb, "product_visible": "yes", "sharp": "yes",
                           "text_free_area": "bottom" if good else "none", "ui_clutter": "low" if good else "high",
                           "rationale": f"{lb}: plain coloured field"})
        state["n"] += 1
        headline = "The #1 proven village game" if state["n"] == 1 else "Build your village"
        return {"frames": frames, "headline": headline, "cta": "Download today"}
    return r


def test_visual_creatives_end_to_end(client, library, queued, db, monkeypatch):  # noqa: F811
    h, pid, brief_id, clips = library
    calls = []
    monkeypatch.setattr("app.api.visual_routes.enqueue", lambda *a, **k: calls.append(a))
    state = {"n": 0}
    fake = FakeProvider({"visual_frames": _responder(state)})
    registry.set_override(lambda task, fb: fake)
    try:
        assert client.post(f"/api/briefs/{brief_id}/visuals", headers=h,
                           json={"aspect_ratios": ["2:1"]}).status_code == 422
        r = client.post(f"/api/briefs/{brief_id}/visuals", headers=h, json={})
        assert r.status_code == 202 and r.json()["aspect_ratios"] == ["9:16", "4:5", "16:9"]
        assert calls[0][0] == "app.p8_visual.service.build_visuals_job"
        assert client.post(f"/api/briefs/{brief_id}/visuals", headers=h, json={}).status_code == 409  # queued

        from app.p8_visual.service import build_visuals_job
        build_visuals_job(brief_id, calls[0][2])
        v = client.get(f"/api/briefs/{brief_id}/visuals", headers=h).json()
        assert v["job"]["status"] == "done", v["job"]
        assert len(v["creatives"]) == 3 and {c["aspect_ratio"] for c in v["creatives"]} == {"9:16", "4:5", "16:9"}
        assert all(c["type"] == "visual" and c["plan_id"] is None and c["approval_status"] == "pending"
                   for c in v["creatives"])

        # top 5 clips by hook/closing role score: i = 5, 4, 3, 2, 1 -> orange, purple, yellow, green, blue;
        # the blue frame is darker than min_mean_luma and is not sent to the model
        assert len(fake.calls) == 2 and "claim terms" in fake.calls[1]["history"][0][1]
        assert state["labels"] == ["F1", "F2", "F3", "F4"] and state["images"] == state["labels"]

        portrait = next(c for c in v["creatives"] if c["aspect_ratio"] == "9:16")
        rep = client.get(f"/api/creatives/{portrait['creative_id']}", headers=h).json()["edit_report"]
        assert rep["chosen"]["label"] == "F2" and rep["chosen"]["clip_id"] == clips[4]
        assert rep["chosen"]["frame_score"]["total"] == 4.0 and rep["chosen"]["time_basis"]["basis"] == "clip_middle"
        assert rep["headline"] == "Build your village" and rep["model"]["correction_rounds"] == 1
        assert rep["cta"] == "Play now" and rep["cta_source"] == "brief" and rep["model_cta"] == "Download today"
        assert any("F5" in n and "mean luma" in n for n in rep["candidate_notes"])
        assert rep["output"]["layout"]["headline_placed"] == "bottom"
        assert rep["settings_versions"]["visual"] and rep["model"]["instruction"].startswith("visual_frames.md@")
        # no brief/project user text: byte-identical instruction, no tag, no fact check (RQ2 freeze)
        assert all(c["system"] == load_instruction("visual_frames").text for c in fake.calls)
        assert rep["model"]["instructions"] == {"visual_frames": rep["model"]["instruction"], "brief_context": None}
        assert rep["fact_check"] == {"applied": False, "fields": [], "warnings": []}

        sizes = {"9:16": (1080, 1920), "4:5": (1080, 1350), "16:9": (1920, 1080)}
        for c in v["creatives"]:
            cr = client.get(f"/api/creatives/{c['creative_id']}", headers=h).json()
            assert Image.open(storage.abspath(cr["edit_report"]["output"]["file"])).size == sizes[c["aspect_ratio"]]

        tok = client.get(f"/api/projects/{pid}/media-token", headers=h).json()["token"]
        f = client.get(f"/api/creatives/{portrait['creative_id']}/file?t={tok}")
        assert f.status_code == 200 and f.headers["content-type"] == "image/png"
        assert "Visual report" in client.get(f"/api/creatives/{portrait['creative_id']}/report.html?t={tok}").text

        a = client.patch(f"/api/creatives/{portrait['creative_id']}", headers=h, json={"approval_status": "approved"})
        assert a.status_code == 200 and a.json()["approval_status"] == "approved" and a.json()["production"] == {}
    finally:
        registry.set_override(None)


def _copy_responder(headlines):
    def r(system, parts, schema):
        labels = [f["label"] for f in json.loads(parts[0].text.split("\n", 1)[1])["frames"]]
        frames = [{"label": lb, "product_visible": "yes", "sharp": "yes", "text_free_area": "bottom",
                   "ui_clutter": "low", "rationale": "r"} for lb in labels]
        return {"frames": frames, "headline": headlines.pop(0) if len(headlines) > 1 else headlines[0],
                "cta": "Download today"}
    return r


def test_visual_copy_uses_brief_context_and_fact_check(client, library, queued, db):  # noqa: F811
    """With user brief/project text the brief_context.md block is appended and tagged (R8); an invented
    number goes back once as a correction (R9); a number left after the last round is a report warning."""
    h, pid, brief_id, _ = library
    assert client.patch(f"/api/projects/{pid}", headers=h, json={
        "description": "A volcano island strategy game", "facts": ["Over 10,000 players"]}).status_code == 200
    r = client.patch(f"/api/briefs/{brief_id}", headers=h, json={"purpose": "Show the card battles"})
    assert r.status_code == 200
    from app.models import Brief
    from app.p8_visual.service import build_visuals

    for headlines, calls, warn in ((["Join 50K players", "Join 10K players"], 2, []),
                                   (["Rated 5 stars"], 3, ["5"])):
        fake = FakeProvider({"visual_frames": _copy_responder(headlines)})
        registry.set_override(lambda task, fb, f=fake: f)
        try:
            out = build_visuals(db, db.get(Brief, brief_id), ["9:16"])
        finally:
            registry.set_override(None)
        assert len(fake.calls) == calls
        sysmsg = fake.calls[0]["system"]
        assert sysmsg.startswith(load_instruction("visual_frames").text + "\n\n## Brief context")
        assert "- Purpose of this ad (key message): Show the card battles" in sysmsg and "Over 10,000 players" in sysmsg
        assert "does not appear in the brief" in fake.calls[1]["history"][0][1]
        rep = json.loads(storage.abspath(out[0].edit_report_path).read_text(encoding="utf-8"))
        assert rep["model"]["instructions"]["brief_context"].startswith("brief_context.md@")
        assert rep["fact_check"]["applied"] and rep["fact_check"]["fields"] == ["headline"]  # the brief's CTA is used
        assert [w["token"] for w in rep["fact_check"]["warnings"]] == warn
        assert rep["headline"] == ("Join 10K players" if not warn else "Rated 5 stars")


def test_visuals_fail_cleanly_without_candidates(client, auth, db, monkeypatch):
    monkeypatch.setattr("app.api.visual_routes.enqueue", lambda *a, **k: None)
    h = auth("creative")
    cat = client.post("/api/categories", headers=h, json={"name": "G", "term_mapping": {},
                                                          "conversion_type": "install"}).json()
    pid = client.post("/api/projects", headers=h, json={"name": "E", "category_id": cat["category_id"]}).json()[
        "project_id"]
    b = client.post(f"/api/projects/{pid}/briefs", headers=h, json={
        "product_name": "X", "brand_name": "Y", "channels": ["instagram_reels"], "goal": "sharing",
        "target_sec": 15}).json()
    from app.p8_visual.service import build_visuals_job
    build_visuals_job(b["brief_id"])
    j = client.get(f"/api/briefs/{b['brief_id']}/visuals", headers=h).json()["job"]
    assert j["status"] == "failed" and "role score" in j["error"]
