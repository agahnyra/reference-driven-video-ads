"""UC06 → UC10–UC13 end to end with a fake model: plan (one correction round), storyboard changes recorded as
FEEDBACK + change log (R6), approval blocked by errors, render checked with ffprobe (R7: 1080×1920, length,
loudness), edit report traces every slot (R8), R10 production time on approval."""
import json
import re
import subprocess

import pytest

from app.core import storage
from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from app.p3_analysis.scoring import feature_scores
from tests.test_scoring_golden import EXAMPLE, base_answers

COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]
SHOT = 3.0


@pytest.fixture()
def av_video(tmp_path):
    """Six 3 s colour shots with a 440 Hz tone (so loudness normalisation has signal)."""
    parts = []
    for i, c in enumerate(COLORS):
        p = tmp_path / f"s{i}.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c={c}:s=640x360:r=25:d={SHOT}",
                        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={SHOT}",
                        "-af", "volume=-20dB", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p)], check=True)
        parts.append(p)
    lst = tmp_path / "l.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    out = tmp_path / "av.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(out)], check=True)
    return out


@pytest.fixture()
def queued(monkeypatch):
    calls = []
    monkeypatch.setattr("app.api.planning_routes.enqueue", lambda *a, **k: calls.append(a))
    return calls


ANS = {**base_answers(**EXAMPLE), "valence": "positive", "dominant_emotion": "excitement"}


@pytest.fixture()
def library(client, auth, db, av_video, monkeypatch):
    from app.core.rules import load_settings
    from app.models import Clip, Media, RoleScore, Shot

    # the synthetic clips are solid colours, still by construction: selection.json still_window (PQ-7) would flag
    # every slot; the rule has its own tests (test_still_window.py)
    monkeypatch.delitem(load_settings("selection").items, "still_window", raising=False)
    # closing_action blocks approval (render PQ-8); a still colour closing has no action peak by
    # construction, so this library keeps it a warning; the gate has its own tests (test_concepts.py)
    ca = load_settings("selection").items.get("closing_action")
    if ca:
        monkeypatch.setitem(ca, "value", {**ca["value"], "level": "warning"})

    h = auth("creative")
    cat = client.post("/api/categories", headers=h, json={"name": "Game", "term_mapping": {"product": "gameplay"},
                                                          "conversion_type": "install"}).json()
    pid = client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"]}).json()[
        "project_id"]
    brief = client.post(f"/api/projects/{pid}/briefs", headers=h, json={
        "product_name": "Hexlon", "brand_name": "Orba", "channels": ["instagram_reels"], "goal": "sharing",
        "target_sec": 10, "cta_text": "Play now"}).json()
    rel = f"media/{pid}/1/original.mp4"
    storage.abspath(rel).parent.mkdir(parents=True, exist_ok=True)
    storage.abspath(rel).write_bytes(av_video.read_bytes())
    m = Media(project_id=pid, type="video", file_path=rel, rights_cleared=True, processing_status="ready",
              original_filename="av.mp4")
    db.add(m)
    db.flush()
    scales = ["wide", "wide", "medium", "medium", "close", "close"]
    clips = []
    for i in range(6):
        sh = Shot(media_id=m.media_id, order_index=i, start_time=i * SHOT, end_time=(i + 1) * SHOT)
        db.add(sh)
        db.flush()
        c = Clip(shot_id=sh.shot_id, start_time=i * SHOT, end_time=(i + 1) * SHOT, description=f"{COLORS[i]} scene",
                 tags={"scale": scales[i], "camera": "static", "direction": "none", "product_part": "village",
                       "setting": f"{COLORS[i]} field", "product_position": "center"},
                 indicator_responses=ANS, feature_scores={f: r.score for f, r in feature_scores(ANS).items()},
                 model_version="fake")
        db.add(c)
        db.flush()
        for r in ["hook", "establishing", "feature", "usage", "climax", "closing"]:
            db.add(RoleScore(clip_id=c.clip_id, role=r, score=4.0 + 0.05 * i))
        clips.append(c.clip_id)
    db.commit()
    return h, pid, brief["brief_id"], clips


# a hook headline per hook angle (selection.json hook_angles), short enough for a 1 s hook
# curiosity: not "Wait for it…", which the render N-13 prompt_pattern fails (render_mirror)
HOOK_TEXT = {"challenge": "Can you win?", "curiosity": "How does it end?", "problem": "Stuck again?",
             "list": "3 ways to win", "pov": "POV: you win", None: "Grow a village"}


def hook_text(text: str, block: str) -> str:
    """The fake's hook headline: the plan's hook angle, within the slot's character limit (PQ-2, PQ-5)."""
    m = re.search(r"- hook angle: (\w+)", text)
    t = HOOK_TEXT[m.group(1) if m else None]
    lim = re.search(r"on-screen text: at most (\d+) characters", block)
    return t if lim is None or len(t) <= int(lim.group(1)) else ""


WORDS = ["Grow fast", "Build walls", "Trade wood", "Raise towers", "Defend home", "Win today", "Join friends",
         "Plan ahead", "Scout land"]  # a headline on every slot (no stretch over 2.5 s without one)


def _responder(state, words: bool = True):
    def r(system, parts, schema):
        text = parts[-1].text
        slots = re.findall(r"slot (\d+) · sequence (\d+) · role (\w+)", text)
        blocks = re.split(r"\nslot \d+ · ", text)[1:]
        used, prev_shot, out = set(), None, []
        for (n, _, role), block in zip(slots, blocks, strict=True):
            cands = [(int(c), int(s)) for c, s in re.findall(r"clip_id (\d+) · source shot (\d+)", block)]
            cb = re.search(r"CALLBACK of slot (\d+)", block)  # payoff_first: the hook's clip again
            pick = out[int(cb.group(1)) - 1]["clip_id"] if cb else next(
                c for c, s in cands if c not in used and s != prev_shot)
            used.add(pick)
            prev_shot = dict(cands).get(pick)
            item = {"slot": int(n), "clip_id": pick, "rationale": f"{role}: fits", "on_screen_text":
                    hook_text(text, block) if role == "hook" else
                    WORDS[int(n) % len(WORDS)] if words and int(n) % 2 else ""}  # N-13 gaps, coverage <= 90 %
            if "edit" in schema["properties"]["slots"]["items"]["properties"]:  # edit catalog installed
                allowed = re.search(r"treatments allowed: ([^\n·]*)", block).group(1).strip().split(", ")
                tools = [t for t in allowed if t not in ("none", "headline")][:1] if role == "hook" else []
                item["edit"] = {"treatments": [{"tool": t} for t in tools], "transition_out": None}
            out.append(item)
        state["n"] += 1
        if state["n"] == 1:  # first answer uses a clip twice -> plan-check error -> correction round
            out[1]["clip_id"] = out[0]["clip_id"]
        ans = {"story": "A village grows.", "slots": out}
        if "video_edit" in schema["properties"]:
            ans["video_edit"] = {"rationale": "profile as is"}
        return ans
    return r


def _concept(system, parts, schema):
    """Concept stage: the steady pacing gives six slots for the six test clips; the first concept listed and its
    first hook angle."""
    ans = {"message": "Grow your village", "hook_approach": "any", "arc": "start, grow, win",
           "rationale": "calm test footage"}
    if "concept" in schema["properties"]:
        m = re.search(r"Concepts \(choose one[^\n]*\n- (\w+):[^\n]*hook angles (\w+)", parts[-1].text)
        ans["concept"] = m.group(1)
        if "hook_angle" in schema["properties"]:
            ans["hook_angle"] = m.group(2)
    elif "hook_angle" in schema["properties"]:
        ans["hook_angle"] = re.search(r"Hook angles[^\n]*\n- (\w+):", parts[-1].text).group(1)
    if "pacing" in schema["properties"]:
        ans["pacing"] = "steady"
    if "edit_profile" in schema["properties"]:
        ans["edit_profile"] = re.search(r"Edit profiles[^\n]*\n- (\w+)", parts[-1].text).group(1)
    return ans


def test_plan_storyboard_render_end_to_end(client, library, queued, db):
    h, pid, brief_id, clips = library
    state = {"n": 0}
    fake = FakeProvider({"plan_selection": _responder(state), "plan_concept": _concept})
    registry.set_override(lambda task, fb: fake)
    try:
        # concept none: the plain goal structure, six slots for the six clips
        r = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={"concept": "none"})
        assert r.status_code == 202 and queued[0][0] == "app.p4_planning.service.build_plan_job"
        plan_id = r.json()["plan_id"]
        from app.models import Plan
        from app.p4_planning.service import build_plan
        build_plan(db, db.get(Plan, plan_id))

        p = client.get(f"/api/plans/{plan_id}", headers=h).json()
        assert p["planning_status"] == "ready" and p["selection"]["correction_rounds"] == 1
        sel = [c for c in fake.calls if c["task"] == "plan_selection"]
        assert len(sel) == 2 and "used 2 times" in sel[1]["history"][0][1]
        assert p["template_source"] == "goal:sharing/steady" and p["errors"] == 0
        assert p["concept"]["pacing"] == "steady" and p["concept"]["message"] == "Grow your village"
        assert "one message: Grow your village" in sel[0]["parts"][-1].text or p["edit"] is None
        slots = [s for seq in p["sequences"] for s in seq["slots"]]
        assert len(slots) == 6 and all(s["rationale"] for s in slots)
        assert p["total_sec"] == pytest.approx(10, abs=0.05)
        assert p["timing"]["storyboard_opened"] and p["audio_plan"]["source_audio"] == "original"
        # six slots but the five best of every slot are the same five clips -> lists extended to 6
        assert all(len(s["alternatives"]) == 6 for s in slots)
        # ... while the model is offered pairwise-legal lists (selection.json legal_pairs): no clip in two slots
        offered = [c["clip_id"] for cs in db.get(Plan, plan_id).plan_meta["candidates"].values() for c in cs]
        assert len(offered) == len(set(offered)) == 6

        # UC11 replace a clip with one that makes a jump cut -> a recommendation since selection 1.80 (advisory_retry:
        # sent back to the model in a build, never blocking approval; user decision)
        s0, s1 = slots[0], slots[1]
        bad = client.patch(f"/api/slots/{s1['slot_id']}", headers=h,
                           json={"clip_id": s0["clip"]["clip_id"], "reason": "brighter shot"})
        assert bad.status_code == 200 and bad.json()["errors"] == 0 and bad.json()["warnings"] >= 1
        # R8: code rewrites the slot rationale (who, what, the editor's reason, the model's rationale kept)
        by_id = {x["slot_id"]: x for q in bad.json()["sequences"] for x in q["slots"]}
        r1 = by_id[s1["slot_id"]]["rationale"]
        assert r1 == (f"User replaced clip {s1['clip']['clip_id']} with {s0['clip']['clip_id']} (UC11): brighter shot. "
                      f"Model rationale for clip {s1['clip']['clip_id']}: {s1['rationale']}")
        swap = [e for e in bad.json()["change_log"] if e["action"] == "replace_clip"][-1]
        assert swap["reason"] == "brighter shot"
        # undo (back on the model's clip: its rationale is restored), then UC12 edit text and trim
        undo = client.patch(f"/api/slots/{s1['slot_id']}", headers=h, json={"clip_id": s1["clip"]["clip_id"]})
        undone = {x["slot_id"]: x for q in undo.json()["sequences"] for x in q["slots"]}
        assert undone[s1["slot_id"]]["rationale"] == s1["rationale"]
        txt = client.patch(f"/api/slots/{s0['slot_id']}", headers=h,
                           json={"on_screen_text": "Village awaits", "reason": "shorter hook line"})
        # R6/R8: a text edit keeps the editor's reason on its change-log entry, as a clip replacement does
        assert [e for e in txt.json()["change_log"] if e["action"] == "edit_text"][-1]["reason"] == "shorter hook line"
        actions = ["replace_clip", "replace_clip", "edit_text"]
        if p["edit"] is not None:  # edit decisions in the storyboard (catalog validation, FEEDBACK)
            # rule G5 (no plan_slot_edit answer here): code moves the edit to the new clip, the
            # swap back restores the model's edit for the old one
            actions = ["replace_clip", "edit_retargeted", "replace_clip", "edit_suggested", "edit_text"]
            assert slots[0]["edit"]["source"] == "model"
            opts = client.get(f"/api/plans/{plan_id}/edit-options", headers=h).json()
            assert opts["slots"][-1]["transitions"] == [] and opts["slots"][0]["treatments"]
            bad = client.patch(f"/api/slots/{s0['slot_id']}", headers=h,
                               json={"edit": {"treatments": [{"tool": "no_such_tool"}]}})
            assert bad.status_code == 409 and "not a slot treatment" in bad.json()["detail"]
            good = client.patch(f"/api/slots/{s0['slot_id']}", headers=h,
                                json={"edit": {"treatments": [], "transition_out": None}})
            assert good.status_code == 200
            assert good.json()["sequences"][0]["slots"][0]["edit"]["source"] == "user"
            mirror = good.json()["edit"]["slots"][str(s0["slot_id"])]  # what the render reads
            assert mirror["source"] == "user" and mirror["treatments"] == []
            actions.append("edit_treatment")
            # R8: the editor may rewrite only the rationale; it is kept and stamped with the slot's clip
            note = {"treatments": [], "transition_out": None, "rationale": "Clean slot: the clip carries the motion."}
            r = client.patch(f"/api/slots/{s0['slot_id']}", headers=h, json={"edit": note}).json()
            e0 = r["sequences"][0]["slots"][0]["edit"]
            assert e0["rationale"] == note["rationale"] and e0["for_clip"] == s0["clip"]["clip_id"]
            client.patch(f"/api/slots/{s0['slot_id']}", headers=h, json={"edit": note})  # unchanged: not logged
            actions.append("edit_treatment")
        p = client.get(f"/api/plans/{plan_id}", headers=h).json()
        assert p["errors"] == 0 and [e["action"] for e in p["change_log"]] == actions
        ok = client.post(f"/api/plans/{plan_id}/approve", headers=h)
        assert ok.status_code == 200 and ok.json()["status"] == "approved"
        fb = client.get(f"/api/plans/{plan_id}/feedback", headers=h).json()
        assert [f["type"] for f in fb].count("accepted") == 4 and {"replace_clip", "edit_text"} <= {
            f["type"] for f in fb}
        # C4: reopen + approve again does not record the same acceptances twice
        assert client.post(f"/api/plans/{plan_id}/reopen", headers=h).status_code == 200
        assert client.post(f"/api/plans/{plan_id}/approve", headers=h).status_code == 200
        fb = client.get(f"/api/plans/{plan_id}/feedback", headers=h).json()
        assert [f["type"] for f in fb].count("accepted") == 4
        assert client.patch(f"/api/slots/{s0['slot_id']}", headers=h, json={"on_screen_text": "x"}).status_code == 409

        # UC13 render
        assert client.post(f"/api/plans/{plan_id}/render", headers=h).status_code == 202
        from app.p5_render.service import render_plan
        c = render_plan(db, db.get(Plan, plan_id))
        out = storage.abspath(c.file_path)
        info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json",
                                          str(out)], capture_output=True, text=True, check=True).stdout)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        assert (v["width"], v["height"]) == (1080, 1920)
        assert float(info["format"]["duration"]) == pytest.approx(10, abs=0.15)
        rep = client.get(f"/api/creatives/{c.creative_id}", headers=h).json()["edit_report"]
        assert abs(rep["output"]["loudness"]["integrated_lufs"] - (-14.0)) <= 1.5
        assert len(rep["slots"]) == 6 and rep["slots"][0]["on_screen_text"] == "Village awaits"
        assert rep["slots"][0]["role_score"]["sources"] and rep["slots"][0]["rationale"]
        assert rep["slots"][-1]["role"] == "closing" and rep["slots"][-1]["output_out"] == pytest.approx(10, abs=0.05)
        tok = client.get(f"/api/projects/{pid}/media-token", headers=h).json()["token"]
        assert client.get(f"/api/creatives/{c.creative_id}/report.html?t={tok}").status_code == 200
        assert client.get(f"/api/creatives/{c.creative_id}/file?t={tok}").status_code == 200

        # C3: the same approved plan on 4:5 and 16:9 canvases (ffprobe), aspect ratio recorded
        # 1:1 is a render format too; an unknown ratio is still rejected
        assert client.post(f"/api/plans/{plan_id}/render", headers=h, json={"aspect_ratio": "2:3"}).status_code == 422
        assert client.post(f"/api/plans/{plan_id}/render", headers=h, json={"aspect_ratio": "1:1"}).status_code == 202
        assert queued[-1][-1] == "1:1"
        assert client.post(f"/api/plans/{plan_id}/render", headers=h, json={"aspect_ratio": "4:5"}).status_code == 202
        assert queued[-1][-1] == "4:5"
        # text style and end-card variant for one render only
        assert client.post(f"/api/plans/{plan_id}/render", headers=h,
                           json={"text_style": "nope"}).status_code == 422
        assert client.post(f"/api/plans/{plan_id}/render", headers=h,
                           json={"end_card_variant": "nope"}).status_code == 422
        assert client.post(f"/api/plans/{plan_id}/render", headers=h,
                           json={"text_style": "kinetic_words", "end_card_variant": "split_frame"}).status_code == 202
        assert queued[-1][-1] == {"text_style": "kinetic_words", "end_card_variant": "split_frame"}
        # edit profile and colour look for one render only (classic = the earlier before/after look)
        for body in ({"edit_profile": "nope"}, {"look": "nope"}):
            r = client.post(f"/api/plans/{plan_id}/render", headers=h, json=body)
            assert r.status_code == 422 and "unknown" in r.json()["detail"]
        assert client.post(f"/api/plans/{plan_id}/render", headers=h,
                           json={"edit_profile": "classic", "look": "natural"}).status_code == 202
        assert queued[-1][-1] == {"edit_profile": "classic", "look": "natural"}
        for ratio, size in (("4:5", (1080, 1350)), ("16:9", (1920, 1080))):
            cf = render_plan(db, db.get(Plan, plan_id), ratio)
            pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json",
                                            str(storage.abspath(cf.file_path))], capture_output=True, text=True,
                                           check=True).stdout)
            vs = next(s for s in pr["streams"] if s["codec_type"] == "video")
            assert (vs["width"], vs["height"]) == size and cf.aspect_ratio == ratio
            assert float(pr["format"]["duration"]) == pytest.approx(10, abs=0.15)
            rp = client.get(f"/api/creatives/{cf.creative_id}", headers=h).json()["edit_report"]
            assert rp["aspect_ratio"] == ratio and abs(rp["output"]["loudness"]["integrated_lufs"] + 14.0) <= 1.5
            assert rp["output"]["loudness"]["normalization"]["mode"] == "two_pass"

        appr = client.patch(f"/api/creatives/{c.creative_id}", headers=h, json={"approval_status": "approved"}).json()
        assert appr["approval_status"] == "approved" and appr["production"]["production_seconds"] >= 0
        assert appr["production"]["storyboard_review_seconds"] is not None
    finally:
        registry.set_override(None)


def test_plan_options_and_user_choices_at_creation(client, library, queued, db):
    """The panel lists the goal's pacing variants and edit profiles; the user's choices are validated,
    recorded in plan_meta.requested and fixed in the concept stage (the model chooses only the rest)."""
    h, pid, brief_id, clips = library
    o = client.get(f"/api/briefs/{brief_id}/plan-options", headers=h).json()
    assert o["goal"] == "sharing" and o["template_source"] == "goal:sharing" and o["profile_locked"] is None
    ids = [v["id"] for v in o["pacing"]]
    assert ids[0] == "build" and o["pacing"][0]["default"] and "steady" in ids
    steady = next(v for v in o["pacing"] if v["id"] == "steady")
    assert steady["slots"] == len(steady["slots_preview"]) == 6
    assert sum(s["duration"] for s in steady["slots_preview"]) == pytest.approx(10, abs=0.05)
    profiles = [e["id"] for e in o["edit_profiles"]]
    assert "classic" not in profiles and "calm" in profiles and o["structure"]["role_sequence"][0] == "hook"

    assert "payoff_first" in [c["id"] for c in o["concepts"]] and "pov_story" in o["concepts_not_offered"]
    for body, needle in (({"pacing": "warp"}, "pacing must be one of"),
                         ({"edit_profile": "classic"}, "edit_profile must be one of"),
                         ({"concept": "problem_solution"}, "concept must be one of"),
                         ({"concept": "payoff_first", "hook_angle": "pov"}, "hook_angle must be one of"),
                         ({"hook_angle": "pov"}, "hook_angle needs a concept")):
        r = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json=body)
        assert r.status_code == 422 and needle in r.json()["detail"]
    assert queued == []

    state = {"n": 0}
    fake = FakeProvider({"plan_selection": _responder(state), "plan_concept": _concept})
    registry.set_override(lambda task, fb: fake)
    try:
        r = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={
            "pacing": "steady", "edit_profile": "calm", "concept": "payoff_first", "hook_angle": "curiosity"})
        assert r.status_code == 202
        plan_id = r.json()["plan_id"]
        from app.models import Plan
        from app.p4_planning.service import build_plan
        build_plan(db, db.get(Plan, plan_id))
        p = client.get(f"/api/plans/{plan_id}", headers=h).json()
        assert p["requested"]["pacing"] == "steady" and p["requested"]["edit_profile"] == "calm"
        assert p["template_source"] == "goal:sharing/steady/concept:payoff_first" and p["concept"][
            "pacing"] == "steady"
        assert p["concept"]["concept"] == "payoff_first" and p["concept"]["hook_angle"] == "curiosity"
        assert p["concept"]["definition"]["beats"]["hook"]["beat"] == "payoff_tease" and p["beat_grid"]["bpm"] > 0
        slots = [{**s, "role": seq["role"]} for seq in p["sequences"] for s in seq["slots"]]
        assert p["errors"] == 0 and slots[0]["on_screen_text"] == "How does it end?"
        cb = [s for s in slots if s["role"] == "climax"][-1]
        assert cb["clip"]["clip_id"] == slots[0]["clip"]["clip_id"]  # payoff_first callback: the hook's reward again
        assert p["concept"]["options"]["user_profile"] == "calm"
        assert p["edit"]["video"]["profile"] == "calm" and p["edit"]["video"]["profile_source"] == "user"
        concept_call = next(c for c in fake.calls if c["task"] == "plan_concept")
        text = concept_call["parts"][-1].text
        assert "Pacing: steady" in text and "Edit profile: calm" in text and "Edit profiles (choose" not in text
        assert "Concept: payoff_first" in text and "Hook angle: curiosity" in text
        assert "Concepts (choose" not in text
    finally:
        registry.set_override(None)


def test_plan_fails_cleanly_without_candidates(client, auth, db, queued):
    h = auth("creative")
    cat = client.post("/api/categories", headers=h, json={"name": "G", "term_mapping": {}, "conversion_type":
                                                          "install"}).json()
    pid = client.post("/api/projects", headers=h, json={"name": "E", "category_id": cat["category_id"]}).json()[
        "project_id"]
    b = client.post(f"/api/projects/{pid}/briefs", headers=h, json={
        "product_name": "X", "brand_name": "Y", "channels": ["instagram_reels"], "goal": "sharing",
        "target_sec": 15}).json()
    plan_id = client.post(f"/api/briefs/{b['brief_id']}/plans", headers=h, json={}).json()["plan_id"]
    from app.p4_planning.service import build_plan_job
    build_plan_job(plan_id)
    p = client.get(f"/api/plans/{plan_id}", headers=h).json()
    assert p["planning_status"] == "failed" and "no candidate clip" in p["error"]
