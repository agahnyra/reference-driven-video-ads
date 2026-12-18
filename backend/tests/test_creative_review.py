"""Final-video quality review (design §3): windows, T3.3/T3.4 reuse on the opening and closing windows,
output checks, the weak flag, ensemble merge through the provider router (tiebreak, degradation),
storage next to the edit report (R8), API."""
import json
import subprocess

import pytest

from app.core import storage
from app.core.llm import registry
from app.core.llm.base import LLMUnavailable
from app.core.llm.fake import FakeProvider
from app.core.rules import load_instruction, load_settings
from app.models import Brief, Category, Creative, Project
from app.p3_analysis import creative_review as cr
from tests.test_scoring_golden import EXAMPLE, base_answers

REP = {"goal": "sharing", "target_sec": 6,
       "slots": [{"role": "hook", "output_in": 0.0, "output_out": 2.0},
                 {"role": "feature", "output_in": 2.0, "output_out": 4.0},
                 {"role": "closing", "output_in": 4.0, "output_out": 6.0}],
       "editing": {"end_card": {"start": 5.0}},
       "output": {"loudness": {"integrated_lufs": -14.2}, "loudness_target": -14.0}}


# a clean answer to the structure questions (PQ-2, PQ-4, PQ-10 observation side)
STRUCTURE_OK = {"hook_text_visible": "yes", "hook_question": "yes", "hook_challenge": "no",
                "hook_curiosity_gap": "no", "hook_problem": "no", "hook_pov": "no", "hook_numbered_list": "no",
                "hook_definition": "no", "beat_setup": "yes", "beat_turn": "yes", "beat_payoff": "yes",
                "beat_cta": "yes", "beats_order": "in_order", "one_message": "yes", "ec_present": "yes",
                "ec_logo_or_name": "yes", "ec_value_props": "one", "ec_cta_size": "large", "ec_platform": "yes",
                # N-13: the cold-viewer answers
                "cold_in_use_2s": "yes", "cold_kind_3s": "yes", "cold_what_it_does": "yes", "cold_hero_last": "yes",
                "cold_front_last": "facing",
                # PQ-18: the frame-integrity answer
                "recording_artifact": "no"}


def valid_answer(opening: dict | None = None, whole: dict | None = None, scale: str = "close",
                 structure: dict | None = None) -> dict:
    """A schema-valid review answer: the §3.3.3 worked example in the opening, everything clean."""
    qs = cr.question_sets()
    full = base_answers(**EXAMPLE)
    o_ind = {k: full[k] for k in qs["opening"] if k != "scale" and not k.startswith("hook.")}
    o_ind.update(opening or {})
    c_ind = {k: full[k] for k in qs["closing"] if k != "scale"}
    c_ind.update(brand_present="yes", brand_size="10_plus", brand_time_share="60_plus", brand_legibility="clear")
    w_ind = {k: full[k] for k in qs["whole"] if k in full}
    w_ind.update(text_present="yes", text_legibility="clear", text_obstructed="no", text_cut_off="no",
                 cta_visible="yes", cta_legibility="clear", brand_at_end="yes", static_stretch="no",
                 repeated_moment="no", cut_mid_action="no", dark_or_blank="no")
    w_ind.update(whole or {})
    hooks = {k[5:]: "no" for k in qs["opening"] if k.startswith("hook.")}
    hooks["sudden_motion"] = "yes"
    st = dict(STRUCTURE_OK)
    st.update(structure or {})
    return {"opening": {"scale": scale, "indicators": o_ind, "hook_types": hooks},
            "closing": {"scale": "medium", "indicators": c_ind},
            "whole": {"indicators": w_ind},
            "structure": {"indicators": st},
            "rationales": {g: {"text": f"{g} visible", "at_sec": 1.0} for g in cr.GROUPS}}


# ----------------------------------------------------------------------------- pure
def test_windows_use_closing_slot_and_fallback():
    assert cr.windows(REP, 6.0) == {"opening": [0.0, 3.0], "closing": [4.0, 6.0], "whole": [0.0, 6.0],
                                    "end_card": [5.0, 6.0]}  # the end card window (PQ-10)
    assert cr.windows({}, 10.0)["closing"] == [7.0, 10.0]  # no closing slot -> last closing_fallback_sec
    assert cr.windows({}, 2.0)["opening"] == [0.0, 2.0]
    assert cr.cut_times(REP, 6.0) == [2.0, 4.0, 5.0]  # slot cuts + end card


def test_schema_accepts_valid_answer_and_questions_follow_t34_roles():
    import jsonschema
    jsonschema.validate(valid_answer(), cr.review_schema())
    qs = cr.question_sets()
    assert "information_value" not in cr.role_features("hook")  # T3.4: no weight for the hook
    assert "attention" not in cr.role_features("closing")
    assert "cue_performance" not in qs["opening"] and "face_visible" in qs["opening"]
    assert "brand_legibility" in qs["closing"] and "movement" not in qs["closing"]


def test_opening_hook_score_is_the_worked_example():
    """§3.3.3: technical 5, aesthetics 4, product 4, no logo, attention 3, emotion 5 -> hook 50/12 (sharing)."""
    s = cr.score_review(cr.flatten(valid_answer()), "sharing")
    f = {k: v["score"] for k, v in s["features"]["opening"].items()}
    assert f == {"technical_quality": 5, "aesthetics": 4, "product_clarity": 4, "brand_visibility": 1,
                 "attention": 3, "emotion": 5}
    assert s["role_scores"]["hook"]["score"] == pytest.approx(50 / 12, abs=1e-4)
    assert s["quality_gate"]["passed"] is True
    # closing: technical 2, aesthetics 2, product 3, scale fit 1 (medium is preferred), brand 3 (sharing)
    assert s["role_scores"]["closing"]["score"] == pytest.approx((2 * 5 + 2 * 4 + 3 * 4 + 1 * 5 + 3 * 5) / 11,
                                                                 abs=1e-4)


def _checks(answer, measures=None):
    flat = cr.flatten(answer)
    scores = cr.score_review(flat, "sharing")
    m = {"duration_sec": 6.0, "target_sec": 6, "has_audio": True, "integrated_lufs": -14.2,
         "loudness_target": -14.0, "dark_lead_sec": 0.0, **(measures or {})}
    checks = cr.run_checks(flat, scores, m, {"a": flat}, answer["rationales"])
    return {c["id"]: c for c in checks}, checks


def test_clean_video_has_no_warnings():
    by_id, checks = _checks(valid_answer())
    assert {c["level"] for c in checks} == {"ok"}, [c for c in checks if c["level"] != "ok"]
    assert not cr.is_weak(checks)
    assert set(by_id) == set(load_settings(cr.SETTINGS).get("checks"))


def test_output_checks_warn_and_flag_weak():
    ans = valid_answer(whole={"cta_visible": "no", "cta_legibility": "not_legible", "static_stretch": "yes"})
    by_id, checks = _checks(ans, {"has_audio": False, "integrated_lufs": None, "duration_sec": 7.5})
    assert by_id["cta_visible"]["level"] == "warning"
    assert by_id["no_static_stretch"]["level"] == "warning"
    assert by_id["audio_present"]["level"] == "warning"
    assert by_id["loudness_on_target"]["value"] == "not applicable"
    assert by_id["duration_on_target"]["level"] == "warning"  # 7.5 s vs 6 s > 10 % (T3.5)
    assert by_id["cta_visible"]["evidence"]["rationale"]["text"] == "cta visible"
    assert cr.is_weak(checks)


def test_text_checks_not_applicable_without_text_and_measured_dark_lead():
    ans = valid_answer(whole={"text_present": "no", "text_legibility": "clear"})
    by_id, _ = _checks(ans, {"dark_lead_sec": 0.4})
    assert by_id["text_legible"]["value"] == "not applicable" and by_id["text_legible"]["level"] == "ok"
    assert by_id["no_dark_frames"]["level"] == "warning"


def test_low_hook_score_and_no_hook_type_warn():
    ans = valid_answer(opening={"movement": "no", "face_visible": "no", "valence": "neutral",
                                "dominant_emotion": "neutral_or_negative", "product_visible": "no",
                                "product_time_share": "under_40", "product_frame_share": "under_10",
                                "product_recognizable": "no", "product_in_first_frame": "no",
                                "product_in_focus": "no"})
    ans["opening"]["hook_types"]["sudden_motion"] = "no"
    by_id, checks = _checks(ans)
    assert by_id["hook_role_score"]["level"] == "warning" and by_id["hook_role_score"]["value"] < 3.0
    assert by_id["hook_type_present"]["level"] == "warning"
    assert cr.is_weak(checks)


def test_semantic_validation():
    a = valid_answer(whole={"text_present": "no", "text_obstructed": "yes"})
    a["rationales"]["cta"]["at_sec"] = 99
    assert len(cr.validate_review(a, 6.0)) == 2


def test_conservative_orders_put_least_credit_or_warning_first():
    o = cr.conservative_orders()
    assert o["opening.clutter"][0] == "yes"          # clutter subtracts attention (T3.3)
    assert o["opening.blur"][0] == "clear" and o["opening.exposure"][0] == "main_subject"
    assert o["opening.product_visible"][0] == "no"   # presence gate
    assert o["opening.movement"][0] == "no" and o["opening.valence"][-1] == "positive"
    assert o["whole.static_stretch"][0] == "yes" and o["whole.cta_visible"][0] == "no"
    assert o["whole.text_legibility"][-1] == "clear"
    assert o["opening.hook.humor"] == ["no", "yes"]


# ----------------------------------------------------------------------------- end to end
class NamedFake(FakeProvider):
    def __init__(self, model: str, responder, video: bool = True):
        super().__init__({cr.TASK: responder}, video=video)
        self._model = model
        self.name = model

    def model_id(self) -> str:
        return self._model


@pytest.fixture()
def tiny_creative(db, tmp_path, make_user):
    src = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=25:d=6",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=6", "-shortest", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", str(src)], check=True)
    cat = Category(name="Game", term_mapping={"product": "gameplay"}, conversion_type="install")
    db.add(cat)
    db.flush()
    proj = Project(user_id=make_user("admin").user_id, category_id=cat.category_id, name="p")
    db.add(proj)
    db.flush()
    brief = Brief(project_id=proj.project_id, product_name="Game X", brand_name="Brand", channels=["x"],
                  goal="sharing", target_sec=6)
    db.add(brief)
    db.flush()
    c = Creative(brief_id=brief.brief_id, type="video", file_path="pending")
    db.add(c)
    db.flush()
    c.file_path = f"creatives/0/{c.creative_id}/video.mp4"
    c.edit_report_path = f"creatives/0/{c.creative_id}/edit_report.json"
    storage.abspath(c.file_path).parent.mkdir(parents=True, exist_ok=True)
    storage.abspath(c.file_path).write_bytes(src.read_bytes())
    storage.abspath(c.edit_report_path).write_text(json.dumps(REP), encoding="utf-8")
    db.commit()
    return c


@pytest.fixture()
def providers(monkeypatch):
    """Per-provider fakes through the router; a provider without a fake behaves like a missing key."""
    fakes: dict = {}

    def factory(cfg):
        if cfg["provider"] not in fakes:
            raise LLMUnavailable(f"{cfg['provider']}: no key", kind="missing_key")
        return fakes[cfg["provider"]]

    def use(mode="single", **kw):
        fakes.clear()
        fakes.update(kw)
        orig = registry.resolve_task

        def resolve(task, project_id=None):
            rt = orig(task, project_id)
            rt.mode = mode
            return rt
        monkeypatch.setattr(registry, "resolve_task", resolve)

    registry.set_factory(factory)
    yield use
    registry.set_factory(None)


def test_ensemble_review_end_to_end(db, tiny_creative, providers):
    seen = {}

    def a(system, parts, schema):
        seen["gemini"] = [type(p).__name__ for p in parts]
        return valid_answer()

    def b(system, parts, schema):
        seen["glm"] = [type(p).__name__ for p in parts]
        assert "Closing window: 4.00-6.00 s" in parts[-1].text and "Cuts at: 2.00, 4.00, 5.00 s" in parts[-1].text
        return valid_answer(whole={"cta_visible": "no", "cta_legibility": "not_legible"})

    providers("ensemble", gemini=NamedFake("model-g", a), glm=NamedFake("model-a", b, video=False))
    rep = cr.review_creative(db, tiny_creative.creative_id)
    assert seen["gemini"] == ["VideoPart", "TextPart"]
    assert seen["glm"].count("ImagePart") >= 6 and seen["glm"][-1] == "TextPart"
    assert rep["status"] == "done" and rep["mode"] == "ensemble"
    assert "model-g" in rep["model_version"] and "model-a" in rep["model_version"]
    # the members disagree on the CTA; the tiebreak provider has no key -> conservative answer (warning)
    assert "whole.cta_visible" in rep["merge"]["disagreements"] and rep["answers"]["whole.cta_visible"] == "no"
    assert {c["id"]: c["level"] for c in rep["checks"]}["cta_visible"] == "warning" and rep["weak"] is True
    assert rep["member_answers"]["glm"]["whole.cta_visible"] == "no"
    assert rep["versions"]["instruction"] == load_instruction(cr.TASK).tag
    assert rep["measures"]["has_audio"] is True and rep["measures"]["integrated_lufs"] == -14.2
    assert rep["scores"]["role_scores"]["hook"]["score"] == pytest.approx(50 / 12, abs=1e-4)
    stored = cr.read_review(tiny_creative)
    assert stored["status"] == "done" and stored["checks"] == json.loads(json.dumps(rep["checks"]))


def test_tiebreak_majority_resolves_disagreement(db, tiny_creative, providers):
    providers("ensemble", gemini=NamedFake("g", lambda *a: valid_answer()),
              glm=NamedFake("m", lambda *a: valid_answer(whole={"cta_visible": "no",
                                                                "cta_legibility": "not_legible"})),
              anthropic=NamedFake("c", lambda *a: valid_answer(), video=False))
    rep = cr.review_creative(db, tiny_creative.creative_id)
    assert rep["answers"]["whole.cta_visible"] == "yes"  # 2 of 3 after the tiebreak (llm.json ensemble_rule)
    assert rep["merge"]["basis"]["whole.cta_visible"] == "majority"


def test_unreachable_member_degrades_but_does_not_fail(db, tiny_creative, providers):
    providers("ensemble", glm=NamedFake("model-a", lambda *a: valid_answer()))  # gemini: no key
    rep = cr.review_creative(db, tiny_creative.creative_id)
    assert rep["status"] == "done" and rep["degraded"] is True and rep["model_version"].endswith("model-a")
    assert any(a["provider"] == "gemini" and a["status"] == "skipped" for a in rep["route"]["attempts"])


def test_single_mode_falls_back_and_uses_correction_round(db, tiny_creative, providers):
    calls = {"n": 0}

    def flaky(system, parts, schema):
        calls["n"] += 1
        bad = valid_answer()
        bad["rationales"]["text"]["at_sec"] = 50  # outside the video -> returned once for correction
        return bad if calls["n"] == 1 else valid_answer()

    providers("single", glm=NamedFake("model-a", flaky),
              anthropic=NamedFake("model-c", lambda *a: pytest.fail("chain must stop at the first answer")))
    rep = cr.review_creative(db, tiny_creative.creative_id)  # gemini (first in the chain) has no key
    assert rep["members"][0]["provider"] == "glm" and rep["members"][0]["correction_rounds"] == 1
    assert rep["degraded"] is True


def test_all_providers_down_fails_with_reason(db, tiny_creative, providers):
    from app.core.llm.router import NoProviderAvailable

    providers("single")
    with pytest.raises(NoProviderAvailable):
        cr.review_creative(db, tiny_creative.creative_id)


def test_api_queue_and_read(client, auth, db, tiny_creative, monkeypatch):
    jobs = []
    monkeypatch.setattr("app.api.creative_review_routes.enqueue", lambda *a, **k: jobs.append(a))
    cid = tiny_creative.creative_id
    assert client.get(f"/api/creatives/{cid}/review", headers=auth("media_buyer")).json() == {"status": "none"}
    h = auth("creative")
    r = client.post(f"/api/creatives/{cid}/review", headers=h)
    assert r.status_code == 202 and r.json() == {"status": "queued"} and len(jobs) == 1
    assert client.post(f"/api/creatives/{cid}/review", headers=h).json() == {"status": "queued"}
    assert len(jobs) == 1  # already queued: not enqueued twice
    assert client.get(f"/api/creatives/{cid}/review", headers=h).json()["status"] == "queued"
    cr.write_status(tiny_creative, "running")  # a job lost in a worker restart leaves a stale status
    p = storage.abspath(cr.review_path(tiny_creative))
    stale = json.loads(p.read_text(encoding="utf-8"))
    stale["updated_at"] -= load_settings(cr.SETTINGS).get("job_timeout_sec") + 1
    p.write_text(json.dumps(stale), encoding="utf-8")
    assert client.post(f"/api/creatives/{cid}/review", headers=h).json() == {"status": "queued"}
    assert len(jobs) == 2  # stale status: enqueued again
    assert client.post("/api/creatives/99999/review", headers=h).status_code == 404
    tiny_creative.type = "visual"
    db.commit()
    assert client.post(f"/api/creatives/{cid}/review", headers=h).status_code == 409


def test_keyframe_member_abstains_on_temporal_questions():
    from app.p3_analysis.members import abstain_keyframe_votes

    flats = {"gemini": {"opening.movement": "yes", "whole.static_stretch": "no", "whole.cta_visible": "yes"},
             "anthropic": {"opening.movement": "no", "whole.static_stretch": "yes", "whole.cta_visible": "no"}}
    out = abstain_keyframe_votes(flats, {"gemini": "video", "anthropic": "keyframes"},
                                 {"movement", "static_stretch"})
    assert out["anthropic"] == {"whole.cta_visible": "no"} and out["gemini"] == flats["gemini"]
    # no video member: keyframe answers are kept
    assert abstain_keyframe_votes({"a": {"x.movement": "no"}}, {"a": "keyframes"}, {"movement"}) == {
        "a": {"x.movement": "no"}}


# ----------------------------------------------------------------------------- structure questions
def test_structure_questions_in_schema_flat_and_instruction():
    import jsonschema
    assert load_settings(cr.SETTINGS).version == "1.7" and load_instruction(cr.TASK).version == "1.7"
    jsonschema.validate(valid_answer(), cr.review_schema())
    flat = cr.flatten(valid_answer())
    assert flat["structure.hook_question"] == "yes" and flat["structure.ec_value_props"] == "one"
    assert {"hook_angle", "beats", "end_card", "integrity"} <= set(cr.GROUPS)
    assert cr.conservative_orders()["structure.recording_artifact"] == ["yes", "no"]  # an unsure member holds
    assert "the edit's own layout does not count" in load_instruction(cr.TASK).text  # framing modes
    text = load_instruction(cr.TASK).text
    for q in load_settings(cr.SETTINGS).get("structure_questions"):
        assert f"`{q}`" in text, q  # every question is explained to the model
    bad = valid_answer(structure={"beats_order": "mostly"})
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, cr.review_schema())


def test_structure_semantic_validation_and_conservative_order():
    a = valid_answer(structure={"hook_text_visible": "no"})  # a hook angle without a visible hook headline
    assert any("hook_text_visible" in e for e in cr.validate_review(a, 6.0))
    a = valid_answer(structure={"ec_present": "no"})  # end card answers without an end card
    assert any("ec_present" in e for e in cr.validate_review(a, 6.0))
    o = cr.conservative_orders()
    assert o["structure.hook_definition"][0] == "yes" and o["structure.beats_order"][0] == "out_of_order"
    assert o["structure.ec_cta_size"][0] == "none"


def test_context_names_the_end_card_window():
    cat = Category(name="Game", term_mapping={})
    txt = cr.context_text(None, cat, cr.windows(REP, 6.0), [2.0], 6.0, "video")
    assert "End card: 5.00-6.00 s" in txt
    assert "End card: (none marked" in cr.context_text(None, cat, cr.windows({}, 6.0), [], 6.0, "video")


def test_structure_disagreement_merges_to_the_failing_answer():
    """llm.json ensemble_rule: a disagreement never raises a pass (two members, no tiebreak)."""
    from app.core.llm.ensemble import merge_answers

    a = cr.flatten(valid_answer())
    b = cr.flatten(valid_answer(structure={"ec_value_props": "two_or_more", "beats_order": "partly",
                                           "hook_definition": "yes"}))
    res = merge_answers({"g": a, "z": b}, cr.flat_options(), conservative=cr.conservative_orders())
    assert res.merged["structure.ec_value_props"] == "two_or_more"
    assert res.merged["structure.beats_order"] == "partly"
    assert res.merged["structure.hook_definition"] == "yes"
    assert res.merged["structure.ec_platform"] == "yes" and res.agreed["structure.ec_platform"]
