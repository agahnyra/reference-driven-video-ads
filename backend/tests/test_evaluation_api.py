"""Evaluation end to end (T3.7, §3.6.2, §3.7): RQ1 sample -> blind coding by two pseudonymous coders -> consensus ->
kappa per indicator and category; RQ2 edits -> blind normalisation -> lock -> blind, seeded random-order ratings
-> ICC, non-inferiority test, median times; signed participant links; exports."""
from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime, timedelta

import pytest

from app.core import storage
from app.core.rules import load_instruction, load_settings
from app.evaluation import service
from app.evaluation.models import EvalEdit
from app.models import Brief, Category, Clip, Creative, Media, Project, Reference, Shot

MV = "fake-model-1"


def _answers(i: int) -> tuple[dict, dict]:
    ind = load_settings("feature_scoring").get("indicators")
    hooks = load_settings("clip_tags").get("hook_types")
    answers = {k: spec["options"][(i + n) % len(spec["options"])] for n, (k, spec) in enumerate(ind.items())}
    return answers, {h: ("yes" if (i + n) % 3 == 0 else "no") for n, h in enumerate(hooks)}


@pytest.fixture()
def world(db, make_user, isolated_storage):
    """Two categories; per category 4 media x 2 shots x 2 clips (16 clips -> 8 shots) and 3 references."""
    user = make_user("admin", email="owner@test.local")
    roles = load_settings("role_weights").get("roles")
    hooks = load_settings("clip_tags").get("hook_types")
    emotions = load_settings("feature_scoring").get("indicators")["dominant_emotion"]["options"]
    out = {"categories": [], "projects": []}
    n = 0
    for cname in ("Game", "Appliance"):
        cat = Category(name=cname, term_mapping={"product": "gameplay" if cname == "Game" else "product"},
                       conversion_type="install" if cname == "Game" else "purchase")
        db.add(cat)
        db.flush()
        proj = Project(user_id=user.user_id, category_id=cat.category_id, name=f"{cname} project")
        db.add(proj)
        db.flush()
        db.add(Brief(project_id=proj.project_id, product_name=f"{cname} X", brand_name="Brand", channels=["x"],
                     goal="sharing", target_sec=20))
        out["categories"].append(cat)
        out["projects"].append(proj)
        for _ in range(4):
            proxy = f"media/{proj.project_id}/m{n}/proxy.mp4"
            storage.abspath(proxy).parent.mkdir(parents=True, exist_ok=True)
            storage.abspath(proxy).write_bytes(b"\x00fake-mp4")
            m = Media(project_id=proj.project_id, type="video", file_path=proxy, proxy_path=proxy, duration_sec=20,
                      rights_cleared=True, processing_status="ready", original_filename="secret_name.mp4")
            db.add(m)
            db.flush()
            for s in range(2):
                shot = Shot(media_id=m.media_id, order_index=s, start_time=s * 10, end_time=s * 10 + 10)
                db.add(shot)
                db.flush()
                for c in range(2):
                    ind, hk = _answers(n)
                    db.add(Clip(shot_id=shot.shot_id, start_time=s * 10 + c * 4, end_time=s * 10 + c * 4 + 3,
                                indicator_responses=ind, hook_types=hk, model_version=MV,
                                analysis_meta={"instruction": load_instruction("clip_analysis").tag}))
                    n += 1
        for r in range(3):
            ref = Reference(project_id=proj.project_id, platform="x", source_type="competitor",
                            media_path=f"references/{proj.project_id}/src{r}.mp4", model_version=MV,
                            hook_types={h: ("yes" if k == r else "no") for k, h in enumerate(hooks)},
                            dominant_emotion=emotions[r], role_sequence=["hook", "closing"],
                            perceptual_summary={"dominant_hook_type": hooks[r], "duration_sec": 12,
                                                "shots": [{"shot": 1, "start": 0, "end": 5, "role": roles[0]},
                                                          {"shot": 2, "start": 5, "end": 12, "role": roles[-1]}]},
                            analysis_meta={"instruction": load_instruction("reference_analysis").tag,
                                           "status": "ready"})
            db.add(ref)
            db.flush()
            rp = storage.abspath(f"references/{proj.project_id}/{ref.reference_id}/proxy.mp4")
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_bytes(b"fake-mp4")
    db.commit()
    return out


def _consent(client, token):
    r = client.post(f"/api/eval/p/{token}/consent", json={"accept": True, "declaration": True})
    assert r.status_code == 200, r.text
    return r.json()


def _code_all(client, token, mutate=None) -> int:
    """Answer every item of the coder with the model's own answers (optionally mutated)."""
    from app.core.db import SessionLocal
    from app.evaluation.models import EvalSampleItem

    count = 0
    while True:
        nxt = client.get(f"/api/eval/p/{token}/next").json()
        if nxt["done"]:
            return count
        item = nxt["item"]
        s = SessionLocal()
        it = s.query(EvalSampleItem).filter_by(uid=item["uid"]).one()
        flat = service.flat_model_answers(it.item_type, it.model_answers)
        s.close()
        answers = {k: v for (k, u), v in flat.items() if u == 0}
        roles = {str(u): v for (k, u), v in flat.items() if k == "shot_role"}
        if mutate:
            mutate(item, answers, roles)
        r = client.put(f"/api/eval/p/{token}/codings/{item['uid']}", json={"answers": answers, "shot_roles": roles})
        assert r.status_code == 200, r.text
        count += 1


# =========================================================================== RQ1
def test_question_catalogue_mirrors_model_questions():
    cat = service.question_catalogue()
    ind = load_settings("feature_scoring").get("indicators")
    clip_q = {q["key"]: q for q in cat["questions"]["clip"]}
    for k, spec in ind.items():
        assert clip_q[k]["options"] == spec["options"]          # exactly the model's answer options
    assert clip_q["blur"]["text"].startswith("blur of the main subject")
    assert clip_q["blur"]["scale"] == "ordinal3" and clip_q["composition"]["scale"] == "binary"
    assert clip_q["dominant_emotion"]["scale"] == "nominal"
    assert all(f"hook.{h}" in clip_q for h in load_settings("clip_tags").get("hook_types"))
    ref_q = {q["key"]: q for q in cat["questions"]["reference"]}
    assert ref_q["shot_role"]["per_shot"] and ref_q["shot_role"]["options"] == load_settings("role_weights").get(
        "roles")
    assert "## Indicator questions" in cat["protocol"]["clip"] and "## Roles" in cat["protocol"]["reference"]
    assert cat["instructions"]["clip"].startswith("clip_analysis.md@")


def test_rq1_sampling_is_balanced_seeded_and_fixes_the_model_version(client, auth, world, db):
    h = auth("creative")
    elig = client.get("/api/evaluation/eligibility", headers=h).json()
    assert elig["clips"] == {"Game": {MV: 16}, "Appliance": {MV: 16}}
    assert elig["required"] == {"clips": 60, "references": 20}
    # the T3.7 sizes cannot be met by this tiny world: no silent rebalancing
    r = client.post("/api/evaluation/samples/rq1", headers=h, json={"name": "full"})
    assert r.status_code == 409 and "shortfall" in r.json()["detail"]
    body = {"name": "pilot", "seed": 42, "n_clips": 6, "n_references": 2}
    s1 = client.post("/api/evaluation/samples/rq1", headers=h, json=body)
    assert s1.status_code == 201, s1.text
    s1 = s1.json()
    s2 = client.post("/api/evaluation/samples/rq1", headers=h, json={**body, "name": "again"}).json()
    clips1 = sorted(i["clip_id"] for i in s1["items"] if i["clip_id"])
    assert clips1 == sorted(i["clip_id"] for i in s2["items"] if i["clip_id"])      # same seed, same draw
    by_cat = {}
    for i in s1["items"]:
        by_cat.setdefault((i["category"], i["item_type"]), []).append(i)
    assert {k: len(v) for k, v in by_cat.items()} == {("Game", "clip"): 3, ("Appliance", "clip"): 3,
                                                      ("Game", "reference"): 1, ("Appliance", "reference"): 1}
    shots = [db.get(Clip, c).shot_id for c in clips1]
    assert len(shots) == len(set(shots))                                         # one clip per source shot
    assert s1["config"]["deviates_from_settings"] is True and s1["seed"] == 42
    assert s1["config"]["model_versions"] == {"clip": MV, "reference": MV}
    # a second model version must be chosen explicitly (model version fixed, §3.7)
    c = db.query(Clip).first()
    c.model_version = "other-model"
    db.commit()
    r = client.post("/api/evaluation/samples/rq1", headers=h, json={**body, "seed": 1})
    assert r.status_code == 409 and r.json()["detail"]["versions"] == {MV: 31, "other-model": 1}
    r = client.post("/api/evaluation/samples/rq1", headers=h, json={**body, "seed": 1, "clip_model_version": MV})
    assert r.status_code == 201
    assert client.post("/api/evaluation/samples/rq1", headers=auth("media_buyer"), json=body).status_code == 403


def test_rq1_sample_is_locked_to_the_protocol_instruction_version(client, auth, world, db):
    """§3.7: coders see the current instruction; model answers from another version are left out."""
    h = auth("creative")
    clip_tag = load_instruction("clip_analysis").tag
    elig = client.get("/api/evaluation/eligibility", headers=h).json()
    assert elig["protocol_instructions"]["clip"] == clip_tag
    assert elig["instructions"]["clips"] == {"Game": {clip_tag: 16}, "Appliance": {clip_tag: 16}}
    old = db.query(Clip).order_by(Clip.clip_id).limit(4).all()
    for c in old:
        c.analysis_meta = {"instruction": "clip_analysis.md@0.9"}
    db.commit()
    body = {"name": "pilot", "seed": 3, "n_clips": 6, "n_references": 2}
    s = client.post("/api/evaluation/samples/rq1", headers=h, json=body)
    assert s.status_code == 201, s.text
    s = s.json()
    assert s["config"]["instruction_versions"]["clip"] == clip_tag
    assert s["config"]["left_out_other_instruction_versions"] == {"clips": 4, "references": 0}
    picked = {i["clip_id"] for i in s["items"] if i["clip_id"]}
    assert not picked & {c.clip_id for c in old}
    assert {i["instruction_version"] for i in s["items"] if i["clip_id"]} == {clip_tag}
    # a clip superseded by a re-analysis never counts, even with the protocol's instruction version
    sup = db.query(Clip).order_by(Clip.clip_id.desc()).first()
    sup.library_status = "excluded"
    sup.analysis_meta = {"instruction": clip_tag, "superseded": {"by_instruction": clip_tag}}
    db.commit()
    assert sup.clip_id not in {r["clip"].clip_id for r in service.eligible_clips(db)}
    # nothing analysed with the protocol's version: refused, re-analyse first
    for c in db.query(Clip).all():
        c.analysis_meta = {"instruction": "clip_analysis.md@0.9"}
    db.commit()
    r = client.post("/api/evaluation/samples/rq1", headers=h, json={**body, "seed": 4})
    assert r.status_code == 409
    d = r.json()["detail"]
    assert d["protocol"] == clip_tag and d["instruction_versions"] == {"clip_analysis.md@0.9": 32}


def test_rq1_blind_coding_consensus_and_kappa(client, auth, world, db, tmp_path):
    h = auth("admin")
    s = client.post("/api/evaluation/samples/rq1", headers=h,
                    json={"name": "pilot", "seed": 7, "n_clips": 4, "n_references": 2}).json()
    sid = s["sample_id"]
    links = client.post(f"/api/evaluation/samples/{sid}/participants", headers=h, json={"count": 2}).json()
    assert [x["code"] for x in links] == ["C01", "C02"]
    assert client.post(f"/api/evaluation/samples/{sid}/participants", headers=h,
                       json={"count": 1}).status_code == 409                    # T3.7: two coders
    ta, tb = links[0]["token"], links[1]["token"]

    # consent first (§3.7)
    assert client.get(f"/api/eval/p/{ta}/next").status_code == 403
    assert client.post(f"/api/eval/p/{ta}/consent", json={"accept": True, "declaration": False}).status_code == 422
    info = _consent(client, ta)
    assert info["role"] == "coder" and info["progress"] == {"done": 0, "total": 6}
    _consent(client, tb)

    # blind payload: no model answers, no ids, no file names
    item = client.get(f"/api/eval/p/{ta}/next").json()["item"]
    raw = json.dumps(item)
    for leak in ("model", "clip_id", "reference_id", "secret_name", "proxy.mp4", "rationale"):
        assert leak not in raw, leak
    assert item["questions"] and item["media"]["path"] == f"/api/eval/media/{item['uid']}"
    media = client.get(item["media"]["path"], params={"t": ta})
    assert media.status_code == 200 and "content-disposition" not in media.headers
    assert client.get(item["media"]["path"], params={"t": "forged"}).status_code == 401
    # incomplete coding is rejected
    r = client.put(f"/api/eval/p/{ta}/codings/{item['uid']}", json={"answers": {"blur": "none"}})
    assert r.status_code == 422
    # coders get different, seeded orders
    order_b = client.get(f"/api/eval/p/{tb}/items").json()
    assert {x["uid"] for x in order_b} == {x["uid"] for x in client.get(f"/api/eval/p/{ta}/items").json()}

    def flip(item, answers, roles):  # coder B disagrees on "shake" for clips and on shot 1 role
        if "shake" in answers:
            answers["shake"] = "clear" if answers["shake"] != "clear" else "none"
        if roles:
            roles["1"] = "usage" if roles["1"] != "usage" else "feature"

    assert _code_all(client, ta) == 6
    assert _code_all(client, tb, flip) == 6

    cons = client.get(f"/api/evaluation/samples/{sid}/consensus", headers=h).json()
    assert cons["coders"] == ["C01", "C02"] and cons["summary"]["disagreements"] == 6
    assert "model" not in json.dumps(cons["items"])
    for it in cons["items"]:
        for d in it["disagreements"]:
            r = client.put(f"/api/evaluation/samples/{sid}/consensus", headers=h,
                           json={"uid": it["uid"], "indicator": d["indicator"], "unit": d["unit"],
                                 "answer": d["answers"]["C01"], "note": "discussed"})
            assert r.status_code == 200, r.text
    assert client.get(f"/api/evaluation/samples/{sid}/consensus", headers=h).json()["summary"]["resolved"] == 6

    res = client.get(f"/api/evaluation/samples/{sid}/analysis", headers=h).json()
    assert res["pending_consensus_units"] == 0 and res["coding_progress"] == {"C01": 6, "C02": 6}
    rows = {(r["category"], r["item_type"], r["indicator"]): r for r in res["rows"]}
    shake = rows[("all", "clip", "shake")]
    assert shake["measure"] == "weighted_kappa_linear" and shake["n_intercoder"] == 4
    assert shake["agreement_intercoder"] == 0.0 and shake["agreement_model"] == 1.0
    # kappa-paradox columns (evaluation.json rq1_paradox_measures): PABAK = (k p_o - 1)/(k - 1), k = 3 options
    assert shake["pabak_model"] == pytest.approx(1.0) and shake["pabak_intercoder"] == pytest.approx(-0.5)
    assert shake["majority_option"] in load_settings("feature_scoring").get("indicators")["shake"]["options"]
    assert 0 < shake["prevalence_consensus"] <= 1 and shake["prevalence_model"] == shake["prevalence_consensus"]
    assert rows[("all", "clip", "composition")]["measure"] == "cohen_kappa"
    role = rows[("all", "reference", "shot_role")]
    assert role["n_model"] == 4 and role["agreement_model"] == 1.0
    defined = [r for r in res["rows"] if r["kappa_model"] is not None]
    assert defined and all(r["kappa_model"] == pytest.approx(1.0) and r["meets_target"] for r in defined)
    assert {x["category"] for x in res["summary"]} == {"Game", "Appliance", "all"}
    assert res["meta"]["model_versions"] == {"clip": {MV: 4}, "reference": {MV: 2}}

    csv = client.get(f"/api/evaluation/samples/{sid}/export/results.csv", headers=h)
    assert csv.status_code == 200 and csv.text.startswith("category,item_type,indicator")
    assert "prevalence_consensus" in csv.text.splitlines()[0] and "pabak_model" in csv.text.splitlines()[0]
    codings = client.get(f"/api/evaluation/samples/{sid}/export/codings.csv", headers=h).text
    assert "C02" in codings and "C01" in codings
    assert client.get(f"/api/evaluation/samples/{sid}/export/nope.csv", headers=h).status_code == 404

    # reproducible tables for the final report
    from app.evaluation import report

    meta = report.build(db, tmp_path / "out", rq1_id=sid, with_ci=False)
    assert f"rq1_sample{sid}.md" in meta["files"] and meta["rq1"]["seed"] == 7
    md = (tmp_path / "out" / f"rq1_sample{sid}.md").read_text(encoding="utf-8")
    assert "## Category: Game" in md and "## Category: Appliance" in md

    # revoking a coder invalidates the old link (nonce rotation)
    pid = links[0]["participant_id"]
    assert client.post(f"/api/evaluation/participants/{pid}/active", headers=h,
                       json={"active": False}).status_code == 200
    assert client.get(f"/api/eval/p/{ta}").status_code == 401


def test_participant_token_is_not_an_access_or_media_token(client, auth, world):
    from app.core.security import create_media_token

    h = auth("admin")
    sid = client.post("/api/evaluation/samples/rq1", headers=h,
                      json={"name": "p", "seed": 1, "n_clips": 2, "n_references": 0}).json()["sample_id"]
    tok = client.post(f"/api/evaluation/samples/{sid}/participants", headers=h, json={"count": 1}).json()[0]["token"]
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok}"}).status_code == 401
    assert client.get(f"/api/eval/p/{create_media_token(1)}").status_code == 401
    assert client.get(f"/api/eval/p/{h['Authorization'][7:]}").status_code == 401
    admin_tok = client.get(f"/api/evaluation/samples/{sid}/media-token", headers=h).json()["token"]
    assert client.get(f"/api/eval/p/{admin_tok}").status_code == 401        # admin media token is not a session


# =========================================================================== RQ2
@pytest.fixture()
def tiny_video(tmp_path):
    out = tmp_path / "tiny.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=320x240:r=10:d=1",
                    "-metadata", "title=AUTOMATIC EDIT", "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def test_blind_normalisation_strips_metadata_and_unifies_format(db, world, tiny_video, monkeypatch):
    from app.p2_preprocess import media_io

    monkeypatch.setattr(service, "enqueue", lambda *a, **k: None)
    brief = db.query(Brief).first()
    rel = "renders/c1.mp4"
    storage.abspath(rel).parent.mkdir(parents=True, exist_ok=True)
    storage.abspath(rel).write_bytes(tiny_video.read_bytes())
    cr = Creative(brief_id=brief.brief_id, type="video", file_path=rel, approval_status="approved")
    db.add(cr)
    db.commit()
    sample = service.create_rq2_sample(db, name="s", user_id=None, seed=3)
    edit = service.add_auto_edit(db, sample, brief_id=brief.brief_id, creative_id=cr.creative_id,
                                 production_seconds=600)
    service.prepare_blind_file_job(edit.edit_id)
    db.refresh(edit)
    assert edit.blind_status == "ready" and edit.blind_path.endswith(f"{edit.uid}.mp4")
    info = media_io.probe(storage.abspath(edit.blind_path))
    bm = load_settings("evaluation").get("blind_media")
    assert info["resolution"] == f"{bm['width']}x{bm['height']}"
    tags = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json",
                           str(storage.abspath(edit.blind_path))], capture_output=True, text=True).stdout
    assert "AUTOMATIC" not in tags


def _rq2_world(db, world, n_briefs: int):
    """n briefs per category, each with an approved creative (rendered file) and uploaded footage."""
    out = []
    for proj in world["projects"]:
        for _ in range(n_briefs):
            b = Brief(project_id=proj.project_id, product_name="P", brand_name="B", channels=["x"], goal="sharing",
                      target_sec=15)
            db.add(b)
            db.flush()
            rel = f"renders/{b.brief_id}.mp4"
            storage.abspath(rel).parent.mkdir(parents=True, exist_ok=True)
            storage.abspath(rel).write_bytes(b"\x00video")
            c = Creative(brief_id=b.brief_id, type="video", file_path=rel, approval_status="approved")
            db.add(c)
            db.flush()
            out.append((b, c))
    db.commit()
    return out


def test_rq2_edits_lock_blind_ratings_and_analysis(client, auth, world, db, monkeypatch, tmp_path):
    jobs = []
    monkeypatch.setattr(service, "enqueue", lambda *a, **k: jobs.append(a))
    h = auth("creative")
    pairs = _rq2_world(db, world, 2)
    # make the footage 20 minutes older than the approval for the automatic timing (upload -> approved video)
    for m in db.query(Media).all():
        m.created_at = datetime.now(UTC) - timedelta(minutes=20)
    db.commit()
    s = client.post("/api/evaluation/samples/rq2", headers=h, json={"name": "RQ2", "seed": 11}).json()
    sid = s["sample_id"]
    assert s["status"] == "draft"
    unapproved = Creative(brief_id=pairs[0][0].brief_id, type="video", file_path=pairs[0][1].file_path,
                          approval_status="pending")
    db.add(unapproved)
    db.commit()
    r = client.post(f"/api/evaluation/samples/{sid}/edits/auto", headers=h,
                    json={"brief_id": pairs[0][0].brief_id, "creative_id": unapproved.creative_id})
    assert r.status_code == 409                                          # only approved videos (§3.6.2)
    manual_seconds = [5400, 3600, 7200, 4800]
    for k, (b, c) in enumerate(pairs):
        r = client.post(f"/api/evaluation/samples/{sid}/edits/auto", headers=h,
                        json={"brief_id": b.brief_id, "creative_id": c.creative_id})
        assert r.status_code == 201, r.text
        assert r.json()["timing_meta"]["method"] == "project_media"
        assert 19 * 60 < r.json()["production_seconds"] < 21 * 60
        r = client.post(f"/api/evaluation/samples/{sid}/edits/manual", headers=h,
                        data={"brief_id": str(b.brief_id), "production_seconds": str(manual_seconds[k]),
                              "editor_code": "E01"},
                        files={"file": ("my_manual_cut_final.mov", b"\x00manual", "video/quicktime")})
        assert r.status_code == 201, r.text
    assert len(jobs) == 8 and jobs[0][0] == "app.evaluation.service.prepare_blind_file_job"
    r = client.post(f"/api/evaluation/samples/{sid}/edits/manual", headers=h,
                    data={"brief_id": str(pairs[0][0].brief_id), "production_seconds": "100", "editor_code": "Ayse"},
                    files={"file": ("x.mp4", b"\x00", "video/mp4")})
    assert r.status_code == 422                                          # pseudonymous editor codes only
    detail = client.get(f"/api/evaluation/samples/{sid}", headers=h).json()
    manual = [e for e in detail["edits"] if e["kind"] == "manual"]
    assert all("my_manual_cut" not in json.dumps(e) for e in manual)

    assert client.post(f"/api/evaluation/samples/{sid}/lock", headers=h, json={}).status_code == 409  # not ready
    for e in db.query(EvalEdit).all():   # stand-in for the worker (normalisation is tested separately)
        e.blind_status, e.blind_path = "ready", service.edit_source_path(db, e)
    db.commit()
    r = client.post(f"/api/evaluation/samples/{sid}/lock", headers=h, json={})
    assert r.status_code == 409 and "15" in r.json()["detail"]           # T3.7 asks for 15 briefs
    r = client.post(f"/api/evaluation/samples/{sid}/lock", headers=h, json={"accept_size_deviation": True})
    assert r.status_code == 200 and r.json()["status"] == "open"
    assert r.json()["config"]["deviates_from_settings"] is True

    links = client.post(f"/api/evaluation/samples/{sid}/participants", headers=h, json={"count": 3}).json()
    assert [x["code"] for x in links] == ["R01", "R02", "R03"]
    edits = {e.uid: e for e in db.query(EvalEdit).all()}
    orders = []
    # true quality: auto edits rated about as well as manual ones
    base = {b.brief_id: 3 + (n % 2) for n, (b, _) in enumerate(pairs)}
    for k, link in enumerate(links):
        t = link["token"]
        info = _consent(client, t)
        assert info["role"] == "rater" and info["scale"]["max"] == 5
        order = []
        while True:
            nxt = client.get(f"/api/eval/p/{t}/next").json()
            if nxt["done"]:
                break
            item = nxt["item"]
            raw = json.dumps(item)
            assert "auto" not in raw and "manual" not in raw and "brief" not in raw
            assert client.get(item["media"]["path"], params={"t": t}).status_code == 200
            if not order:  # out-of-order and out-of-range ratings are refused
                other = next(u for u in edits if u != item["uid"])
                assert client.post(f"/api/eval/p/{t}/ratings", json={"uid": other, "score": 3}).status_code == 409
                assert client.post(f"/api/eval/p/{t}/ratings",
                                   json={"uid": item["uid"], "score": 6}).status_code == 422
            e = edits[item["uid"]]
            score = base[e.brief_id] + (k % 2 if e.kind == "auto" else (k + 1) % 2)
            assert client.post(f"/api/eval/p/{t}/ratings", json={"uid": item["uid"], "score": score}).status_code == 200
            order.append(item["uid"])
        assert len(order) == 8
        assert all(edits[a].brief_id != edits[b].brief_id for a, b in zip(order, order[1:], strict=False))
        orders.append(order)
    assert len({tuple(o) for o in orders}) > 1                           # each rater has an own random order

    res = client.get(f"/api/evaluation/samples/{sid}/analysis", headers=h).json()
    assert res["rating_progress"] == {"R01": 8, "R02": 8, "R03": 8}
    allr = next(r for r in res["results"] if r["category"] == "all")
    assert allr["primary"] and allr["briefs"] == 4
    ni = allr["noninferiority"]
    assert ni["n"] == 4 and ni["df"] == 3 and ni["verdict"] in ("non_inferior", "inconclusive")
    assert (ni["p"] < 0.05) == (ni["verdict"] == "non_inferior")
    assert allr["median_manual_seconds"] == 5100 and 19 * 60 < allr["median_auto_seconds"] < 21 * 60
    assert {r["category"] for r in res["results"]} == {"Game", "Appliance", "all"}
    assert res["icc"]["form"] == "ICC(2,k)" and res["icc"]["raters_complete"] == 3
    assert set(res["icc"]["values"]) == {"ICC(2,k)", "ICC(2,1)", "ICC(3,k)"}
    ratings_csv = client.get(f"/api/evaluation/samples/{sid}/export/ratings.csv", headers=h).text
    assert ratings_csv.count("\n") == 1 + 24
    results_csv = client.get(f"/api/evaluation/samples/{sid}/export/results.csv", headers=h).text
    assert "ni_verdict" in results_csv.splitlines()[0]
    from app.evaluation import report

    meta = report.build(db, tmp_path / "out", rq2_id=sid)
    assert {f"rq2_sample{sid}_pairs.csv", f"rq2_sample{sid}_results.csv", f"rq2_sample{sid}.md"} <= set(meta["files"])
    assert "(primary)" in (tmp_path / "out" / f"rq2_sample{sid}.md").read_text(encoding="utf-8")
    assert client.delete(f"/api/evaluation/samples/{sid}", headers=h).status_code == 403   # admin only


def test_seeded_order_is_reproducible_and_avoids_same_brief_neighbours():
    uids = [f"u{i}" for i in range(30)]
    group = {u: i // 2 for i, u in enumerate(uids)}
    o1 = service.seeded_order(uids, "5:R01", group)
    assert o1 == service.seeded_order(uids, "5:R01", group)
    assert o1 != service.seeded_order(uids, "5:R02", group)
    assert sorted(o1) == sorted(uids)
    assert all(group[a] != group[b] for a, b in zip(o1, o1[1:], strict=False))


def test_allocation_equal_quota_random_remainder():
    import random

    q = service.allocate(20, ["A", "B", "C"], random.Random(1))
    assert sum(q.values()) == 20 and sorted(q.values()) == [6, 7, 7]
    assert service.allocate(60, ["Game", "Appliance"], random.Random(1)) == {"Appliance": 30, "Game": 30}
