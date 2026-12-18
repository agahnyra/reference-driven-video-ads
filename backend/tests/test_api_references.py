"""UC15-UC20 end to end: competitors, manual references (R9 acknowledgement), metrics CSV, success score,
own winners CSV, reference analysis with a fake model, profile suggestion and approval (UC18),
and the profile's +0.5 hook bonus reaching ROLE_SCORE."""
import re
from datetime import UTC, datetime, timedelta

import pytest

from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from tests.test_analysis_pipeline_e2e import video  # noqa: F401  (fixture)
from tests.test_reference_rules import ref_answer


@pytest.fixture()
def queued(monkeypatch):
    calls = []
    monkeypatch.setattr("app.api.reference_routes.enqueue", lambda *a, **k: calls.append(a))
    monkeypatch.setattr("app.api.media_routes.enqueue", lambda *a, **k: calls.append(a))
    return calls


@pytest.fixture()
def project(client, auth):
    h = auth("creative")
    cat = client.post("/api/categories", headers=h, json={"name": "Game", "term_mapping": {"product": "gameplay"},
                                                          "conversion_type": "install"}).json()
    pid = client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"]}).json()[
        "project_id"]
    return h, pid, cat["category_id"]


def test_competitor_crud_and_reference_rules(client, project, queued):
    h, pid, _ = project
    c = client.post(f"/api/projects/{pid}/competitors", headers=h,
                    json={"brand_name": "Rival", "subreddits": ["gaming"], "x_accounts": ["rivalgame"]})
    assert c.status_code == 201
    cid = c.json()["competitor_id"]
    assert client.patch(f"/api/competitors/{cid}", headers=h, json={"product_name": "Rival Run"}).json()[
        "product_name"] == "Rival Run"
    form = {"competitor_id": str(cid), "platform": "x", "content_type": "gameplay"}
    assert client.post(f"/api/projects/{pid}/references", headers=h, data=form).status_code == 422  # no R9 ack
    assert client.post(f"/api/projects/{pid}/references", headers=h,
                       data={**form, "platform": "tiktok", "internal_use_ack": "true"}).status_code == 422
    r = client.post(f"/api/projects/{pid}/references", headers=h, data={**form, "internal_use_ack": "true"})
    assert r.status_code == 201 and r.json()["source_type"] == "competitor" and not r.json()["has_media"]
    assert client.post(f"/api/references/{r.json()['reference_id']}/analyze", headers=h).status_code == 409


def test_success_scores_from_metrics_csv(client, project, queued):
    h, pid, _ = project
    cid = client.post(f"/api/projects/{pid}/competitors", headers=h, json={"brand_name": "Rival"}).json()[
        "competitor_id"]
    ids = []
    posted = (datetime.now(UTC) - timedelta(days=2)).isoformat()
    for _ in range(5):
        ids.append(client.post(f"/api/projects/{pid}/references", headers=h,
                               data={"competitor_id": str(cid), "platform": "x", "content_type": "gameplay",
                                     "posted_at": posted, "internal_use_ack": "true"}).json()["reference_id"])
    csv = "reference_id,signal,value,timestamp\n" + "".join(
        f"{rid},engagement_vs_account_median,{v},\n" for rid, v in zip(ids, [0.5, 0.8, 1.0, 1.2, 3.0], strict=True))
    r = client.post(f"/api/projects/{pid}/references/metrics-csv", headers=h, files={"file": ("m.csv", csv)})
    assert r.json() == {"imported": 5}
    bad = client.post(f"/api/projects/{pid}/references/metrics-csv", headers=h,
                      files={"file": ("m.csv", "reference_id,signal,value\n999,x,1\n")})
    assert bad.status_code == 422 and "line 2" in bad.json()["detail"]
    s = client.post("/api/references/score", headers=h).json()
    assert s == {"scored": 5, "successful": 1, "threshold": 0.8}
    top = client.get(f"/api/references/{ids[-1]}", headers=h).json()
    assert top["success_score"] == pytest.approx(0.9) and top["is_successful"]
    assert "Lakkaraju et al. (2013)" in top["success"]["source"] and len(top["metrics"]) == 1


def test_own_metrics_import_creates_winner_references(client, project, queued):
    h, pid, _ = project
    now = datetime.now(UTC)
    lines = ["post_id,platform,account,format,type,goal,posted_at,impressions,interactions,plays_3s,clicks,conversions"]
    for i in range(1, 11):
        lines.append(f"p{i},instagram,main,reel,organic,,{(now - timedelta(days=i)).isoformat()},1000,{i * 10},0,0,0")
    for i in range(1, 6):
        lines.append(f"ad{i},meta_ads,acc,reel,ad,conversion,{now.isoformat()},{4000 + i * 1000},0,0,0,{i * 10}")
    r = client.post(f"/api/projects/{pid}/own-metrics", headers=h, files={"file": ("own.csv", "\n".join(lines))})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["posts"] == 15 and body["winners"] == 2  # top organic (p10) + top eligible ad (ad5)
    winners = client.get(f"/api/projects/{pid}/references?source_type=winner", headers=h).json()
    assert {w["external_id"] for w in winners} == {"p10", "ad5"}
    assert all(w["is_successful"] and w["winner"]["reason"] for w in winners)
    missing = client.post(f"/api/projects/{pid}/own-metrics", headers=h, files={"file": ("x.csv", "post_id\n1\n")})
    assert missing.status_code == 422


def _ref_responder(system, parts, schema):
    n = len(re.findall(r"shot \d+:", parts[-1].text))
    return ref_answer(n=n, roles=["hook", "feature", "closing"][:n])


def test_reference_analysis_profile_and_hook_bonus(client, project, queued, db, video):  # noqa: F811
    h, pid, cat_id = project
    fake = FakeProvider({"reference_analysis": _ref_responder})
    registry.set_override(lambda task, fb: fake)
    try:
        from app.models import Reference
        from app.p7_references.analysis import analyze_reference

        def add_refs(brand, n):
            cid = client.post(f"/api/projects/{pid}/competitors", headers=h, json={"brand_name": brand}).json()[
                "competitor_id"]
            out = []
            for _ in range(n):
                with video.open("rb") as f:
                    r = client.post(f"/api/projects/{pid}/references", headers=h,
                                    data={"competitor_id": str(cid), "platform": "x", "internal_use_ack": "true"},
                                    files={"file": ("ad.mp4", f, "video/mp4")})
                rid = r.json()["reference_id"]
                out.append(rid)
                assert client.post(f"/api/references/{rid}/analyze", headers=h).status_code == 202
                ref = db.get(Reference, rid)
                analyze_reference(db, ref)
                ref.analysis_meta = {**ref.analysis_meta, "status": "ready"}  # as analyze_reference_job does
                ref.success_score = 0.95  # successful by T3.5 (scored from metrics in the other test)
                db.commit()
            return out

        ids = add_refs("Rival", 3)
        d = client.get(f"/api/references/{ids[0]}", headers=h).json()
        assert d["role_sequence"] == ["hook", "feature", "closing"] and d["cuts_per_10s"] == pytest.approx(2.0, 0.1)
        assert d["perceptual_summary"]["dominant_hook_type"] == "surprise" and d["model_version"] == "fake-model-1"
        assert d["analysis_meta"]["instruction"].startswith("reference_analysis.md@")
        # one video, one observation (clone_observation): the 2nd and 3rd upload of the same video copy
        # the first one's observation instead of a new model call
        assert "observation_copied_from" not in d["analysis_meta"]
        for rid in ids[1:]:
            assert db.get(Reference, rid).analysis_meta["observation_copied_from"]["reference_id"] == ids[0]
        # a new model call on the group (the others were analysed with an older instruction) is copied to them
        calls = len(fake.calls)
        for rid in ids[:2]:
            r = db.get(Reference, rid)
            r.analysis_meta = {**r.analysis_meta, "instruction": "reference_analysis.md@0.9"}
        db.commit()
        analyze_reference(db, db.get(Reference, ids[2]))
        assert len(fake.calls) == calls + 1
        db.expire_all()
        for rid in ids[:2]:
            meta = db.get(Reference, rid).analysis_meta
            assert meta["observation_copied_from"]["reference_id"] == ids[2]
            assert meta["instruction"] == db.get(Reference, ids[2]).analysis_meta["instruction"]
        # a second annotator (cross_check) is stored apart; the primary observation does not change
        from app.p7_references.analysis import cross_annotate
        before = db.get(Reference, ids[0]).perceptual_summary
        registry.set_factory(lambda cfg: fake)
        try:
            rec = cross_annotate(db, db.get(Reference, ids[0]), "gemini")
        finally:
            registry.set_factory(None)
        r0 = db.get(Reference, ids[0])
        assert r0.perceptual_summary == before and r0.analysis_meta["cross_check"]["gemini"] == rec
        assert rec["agreement"]["agree"] and rec["agreement"]["shot_role_share"] == 1.0
        assert rec["llm_settings"].startswith("llm@") and rec["primary_model_version"] == "fake-model-1"

        # three re-uploads of one rival's ad: a candidate with its reasons, which cannot be approved
        s = client.post(f"/api/projects/{pid}/profiles/suggest", headers=h).json()
        assert len(s["candidates"]) == 1 and s["excluded_references"] == [] and s["considered"] == 3
        weak = s["candidates"][0]
        assert not weak["validity"]["valid"] and "Not usable:" in weak["summary_sentence"]
        assert weak["validity"]["independent_members"] == [ids]
        no = client.patch(f"/api/profiles/{weak['profile_id']}", headers=h, json={"approval_status": "approved"})
        assert no.status_code == 422 and any("distinct sources" in r for r in no.json()["detail"]["reasons"])

        # two more rivals: three sources, three independent references -> usable
        ids += add_refs("Rival B", 1) + add_refs("Rival C", 1)
        # hook_consensus: a profile member needs a majority hook, here both annotators agree
        s = client.post(f"/api/projects/{pid}/profiles/suggest", headers=h).json()
        assert not s["candidates"][0]["validity"]["valid"]
        assert any("not_checked" in r for r in s["candidates"][0]["validity"]["reasons"])
        registry.set_factory(lambda cfg: fake)
        try:
            for rid in ids:
                cross_annotate(db, db.get(Reference, rid), "gemini")
        finally:
            registry.set_factory(None)
        s = client.post(f"/api/projects/{pid}/profiles/suggest", headers=h).json()
        assert len(s["candidates"]) == 1
        prof = s["candidates"][0]
        assert prof["profile_id"] == weak["profile_id"] and prof["validity"]["valid"]
        assert prof["validity"]["distinct_sources"] == 3 and len(prof["validity"]["independent_members"]) == 3
        assert prof["approval_status"] == "candidate" and prof["slot_durations"] == pytest.approx([3, 4, 3], abs=0.2)
        assert prof["dominant_hook_type"] == "surprise" and "5 successful Game references" in prof["summary_sentence"]

        # an unapproved profile cannot be attached to a brief (DFD 1.0 reads approved profiles)
        brief = {"product_name": "Space Miner", "brand_name": "Orba", "channels": ["instagram_reels"],
                 "goal": "sharing", "target_sec": 20, "profile_id": prof["profile_id"]}
        assert client.post(f"/api/projects/{pid}/briefs", headers=h, json=brief).status_code == 422
        ok = client.patch(f"/api/profiles/{prof['profile_id']}", headers=h, json={"approval_status": "approved"})
        assert ok.json()["approval_status"] == "approved" and len(ok.json()["references"]) == 5
        assert ok.json()["history"][-1]["to"] == "approved" and ok.json()["history"][-1]["by"].startswith("user:")
        assert client.post(f"/api/projects/{pid}/briefs", headers=h, json=brief).status_code == 201

        from app.models import Clip, Media, RoleScore, Shot
        from app.p3_analysis.roles import recompute_project_roles
        from tests.test_scoring_golden import EXAMPLE, base_answers
        m = Media(project_id=pid, type="video", file_path="x", rights_cleared=True)
        db.add(m)
        db.flush()
        sh = Shot(media_id=m.media_id, order_index=0, start_time=0, end_time=3)
        db.add(sh)
        db.flush()
        from app.p3_analysis.scoring import feature_scores
        ans = base_answers(**EXAMPLE)
        c = Clip(shot_id=sh.shot_id, start_time=0, end_time=3, tags={"scale": "medium"}, indicator_responses=ans,
                 hook_types={"surprise": "yes"}, feature_scores={f: r.score for f, r in feature_scores(ans).items()})
        db.add(c)
        db.commit()
        recompute_project_roles(db, pid)
        hook = db.get(RoleScore, (c.clip_id, "hook")).score
        assert hook == pytest.approx(50 / 12 + 0.5, abs=1e-4)  # T3.5 profile bonus
        lib = client.get(f"/api/projects/{pid}/library", headers=h).json()
        assert lib["dominant_hook_type"] == "surprise"
        # a reference that leaves the group is detached from the re-formed profile
        db.get(Reference, ids[1]).success_score = 0.1
        db.commit()
        s = client.post(f"/api/projects/{pid}/profiles/suggest", headers=h).json()
        assert s["candidates"][0]["profile_id"] == prof["profile_id"]
        db.expire_all()
        assert db.get(Reference, ids[1]).profile_id is None
        assert db.get(Reference, ids[0]).profile_id == prof["profile_id"]
    finally:
        registry.set_override(None)



def test_validate_revokes_an_invalid_approved_profile(client, project, db):
    """An approved profile of six single-take re-uploads of one advertiser: the validity check takes the approval
    back (logged), keeps the profile and its members, and the brief loses the hook bonus."""
    from app.models import Profile, Reference
    h, pid, cat_id = project
    cid = client.post(f"/api/projects/{pid}/competitors", headers=h, json={"brand_name": "Rival"}).json()[
        "competitor_id"]
    prof = Profile(category_id=cat_id, name="Game: product_first hook, usage", role_sequence=["usage"],
                   slot_durations=[59.97], cut_frequency=0.0, dominant_hook_type="product_first",
                   approval_status="approved")
    db.add(prof)
    db.flush()
    for _ in range(6):
        db.add(Reference(project_id=pid, competitor_id=cid, platform="meta_ad_library", source_type="competitor",
                         profile_id=prof.profile_id, role_sequence=["usage"], cuts_per_10s=0.0, success_score=0.8,
                         perceptual_summary={"dominant_hook_type": "product_first", "slot_durations": [59.97],
                                             "duration_sec": 59.967,
                                             "shots": [{"shot": 1, "start": 0.0, "end": 59.967, "role": "usage"}]}))
    db.commit()
    brief = {"product_name": "Space Miner", "brand_name": "Orba", "channels": ["instagram_reels"],
             "goal": "sharing", "target_sec": 15, "profile_id": prof.profile_id}
    assert client.post(f"/api/projects/{pid}/briefs", headers=h, json=brief).status_code == 201
    v = client.post(f"/api/profiles/{prof.profile_id}/validate", headers=h)
    assert v.status_code == 200, v.text
    out = v.json()
    assert out["approval_status"] == "candidate" and not out["validity"]["valid"] and len(out["references"]) == 6
    # the five structure and independence reasons plus hook_consensus: no member was cross-checked
    assert len(out["validity"]["reasons"]) == 6 and "Not usable:" in out["summary_sentence"]
    assert any("without a majority product_first hook" in r for r in out["validity"]["reasons"])
    assert out["history"][-1]["from"] == "approved" and out["history"][-1]["reason"].startswith("validity check")
    again = client.patch(f"/api/profiles/{prof.profile_id}", headers=h, json={"approval_status": "approved"})
    assert again.status_code == 422 and len(again.json()["detail"]["reasons"]) == 6
    # the references stay members (history, R6/R8) and the profile is not suggested again from them
    s = client.post(f"/api/projects/{pid}/profiles/suggest", headers=h).json()
    assert s["candidates"] == [] and len(s["excluded_references"]) == 6
    assert db.get(Profile, prof.profile_id) is not None

def test_collect_reports_disabled_platforms_and_stores_items(client, project, queued, db, monkeypatch):
    h, pid, _ = project
    cid = client.post(f"/api/projects/{pid}/competitors", headers=h, json={"brand_name": "Rival"}).json()[
        "competitor_id"]
    for k in ("REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "X_BEARER_TOKEN", "META_ACCESS_TOKEN",
              "META_ADLIB_ACCESS_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    r = client.post(f"/api/competitors/{cid}/collect", headers=h).json()
    assert {p: v["status"] for p, v in r["platforms"].items()} == {
        "reddit": "disabled", "x": "disabled", "meta_ad_library": "disabled"}

    from app.models import Competitor, ReferenceMetric
    from app.p7_references.collectors import CollectedItem
    from app.p7_references.service import sync_competitor

    class Stub:
        platform = "x"

        def enabled(self):
            return True

        def collect(self, spec, since=None):
            now = datetime.now(UTC)
            return [CollectedItem(platform="x", external_id="1789", posted_at=now - timedelta(days=1), measured_at=now,
                                  signals={"engagement_vs_account_median": 1.4}, labels={},
                                  raw_metrics={"like_count": 10.0}, source_url="https://x.com/i/web/status/1789",
                                  has_media=True, content_hint="video")]

    comp = db.get(Competitor, cid)
    assert sync_competitor(db, comp, [Stub()])["x"] == {"status": "ok", "created": 1, "updated": 0}
    assert sync_competitor(db, comp, [Stub()])["x"]["updated"] == 1
    refs = client.get(f"/api/projects/{pid}/references", headers=h).json()
    assert len(refs) == 1 and refs[0]["external_id"] == "1789" and refs[0]["content_type"] == "video"
    assert db.query(ReferenceMetric).filter_by(reference_id=refs[0]["reference_id"]).count() == 4
