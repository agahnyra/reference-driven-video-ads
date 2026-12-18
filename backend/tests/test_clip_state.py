"""Product-state observation (naturalness check N-10): the observation-only state and indicator questions
(clip_state.md, questions in clip_state.json), including the product unit, the per-moment hand and facing questions
and the angle question; the validation sent back to the model; the tags code writes on CLIP.tags (the state keys
read by transition_vocabulary.state_tags and G7, product_in_use, the indicators, features_visible); and the ingest
run of the pass within its cost estimate and cap (preprocess.json clip_state_pass)."""
import re

import pytest

from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from app.core.rules import load_instruction, load_settings
from app.p3_analysis.clip_state import (
    apply_tags,
    clip_record,
    estimate_usd,
    question_set,
    request_text,
    sample_moments,
    state_schema,
    state_tag,
    validate_states,
)
from tests.test_pipeline_f1 import make_responder, queued, screen_responder, video  # noqa: F401  (fixtures)

PH = question_set(4)[1]
FACTS = ["360° dönen tabanı sayesinde telefon istenen açıya çevrilebilir.",
         "Telefon hem yatay hem dikey kullanılabilir.", "Türkiye'nin her yerine ücretsiz kargo."]


def _a(start, end=None, at=(), reason="r"):
    return {"at_start": start, "at_end": end or start, "at_sec": list(at), "reason": reason}


def _ind(ident="partly", hand=("no", "no"), at=None, angle="front", facing=None):
    ts = [at] if at is not None else []
    facing = list(facing) if facing is not None else ["yes"] * len(hand)  # facing is asked at the same moments
    return {"product_identifiable": {"value": ident, "at_sec": ts, "reason": "r"},
            "hand_occludes_product": {"moments": list(hand), "reason": "r"},
            "view_angle": {"value": angle, "at_sec": ts, "reason": "r"},
            "product_facing_viewer": {"moments": facing, "reason": "r"}}


def _item(k, ind=None, feats=None, **states):
    default = _ind(hand=["no"] * (2 if k == 0 else 3), at=0.5 if k == 0 else 2.5)
    it = {"index": k, "states": states, "indicators": ind if ind is not None else default}
    if feats is not None:
        it["features_visible"] = feats
    return it


def test_question_tags_match_their_readers_and_stay_out_of_rq1():
    cfg = load_settings("clip_state")
    assert [(i["tag"], i["options"]) for i in cfg.get("indicators")] == [
        ("product_identifiable", ["yes", "partly", "no"]), ("hand_occludes_product", ["yes", "no"]),
        ("view_angle", ["front", "side", "top", "back", "mixed", "not_in_view"]),
        ("product_facing_viewer", ["yes", "partly", "no"])]
    assert cfg.get("in_use_tag")["phone_holder"] == "phone_mounted"
    ins = load_instruction("clip_state")
    assert "at_start" in ins.text and "score" in ins.text
    assert "features_visible" in ins.text and "hand_occludes_product" in ins.text
    # RQ1 lock (Ç-33): the questions are not in the clip-analysis protocol nor in the coders' item sets
    for word in ("phone_mounted", "product_identifiable", "hand_occludes_product", "features_visible"):
        assert word not in load_instruction("clip_analysis").text
    assert "clip_state" not in str(load_settings("evaluation").get("rq1_item_sets"))
    # the tags render and planning (G7 story_state, which QA N-10 reads) use are the ones this pass writes
    assert "phone_mounted" in load_settings("edit_tools").get("transition_vocabulary")["state_tags"]
    read = {t["tag"] for t in load_settings("selection").get("story_continuity")["state"]["from_tags"]}
    assert read <= {q["tag"] for q in PH} | {"product_in_use"}


def test_question_set_per_project_and_schema():
    name, qs = question_set(4)
    assert name == "phone_holder" and [q["tag"] for q in qs] == ["phone_mounted", "holder_attached", "tape_on"]
    assert question_set(99) == ("default", [{"tag": "product_in_use",
                                             "question": "Is the product shown in use (installed, worn or applied)?"}])
    props = state_schema(PH)["properties"]["clips"]["items"]["properties"]
    assert props["states"]["required"] == ["phone_mounted", "holder_attached", "tape_on"]
    assert props["states"]["properties"]["phone_mounted"]["properties"]["at_start"]["enum"] == ["yes", "no", "unclear"]
    assert props["indicators"]["properties"]["product_identifiable"]["properties"]["value"]["enum"] == [
        "yes", "partly", "no"]
    assert "features_visible" not in props  # no facts, no question
    assert "features_visible" in state_schema(PH, facts=FACTS)["properties"]["clips"]["items"]["required"]
    txt = request_text(PH, [(3, 1.0, 2.5, "a hand holds the holder")], facts=FACTS)
    assert "phone_mounted: Is a phone mounted in the holder?" in txt and "clip 0: shot 3, 1.00-2.50 s" in txt
    assert "hand_occludes_product (yes / no):" in txt and "  2. Telefon hem yatay hem dikey" in txt
    # the hand question names the product unit and is asked at listed moments (N-13)
    assert "The product here is the advertised product, together with what it holds" in txt
    ph = request_text(PH, [(3, 1.0, 2.5, "a palm over the holder")], set_name="phone_holder")
    assert "The product here is the holder, together with the phone when a phone is mounted in it." in ph
    assert "At each listed moment" in ph and "{unit}" not in ph
    assert "    moments for hand_occludes_product, product_facing_viewer: 1.38, 2.12" in ph
    # the angle questions name the product's front
    assert "its front is the side a mounted phone's screen faces, where the number ring's digits read" in ph
    assert "view_angle (front / side / top / back / mixed / not_in_view):" in ph and "{front}" not in ph
    assert "product_facing_viewer (yes / partly / no): At each listed moment" in ph
    assert "counts by what it hides" in " ".join(load_instruction("clip_state").text.split())


def test_validation_errors_are_sent_back():
    w = [(0.0, 2.0), (2.0, 5.0)]
    ok = [_item(0, phone_mounted=_a("no", at=[1.0]), holder_attached=_a("unclear"), tape_on=_a("yes", at=[0.5])),
          _item(1, phone_mounted=_a("no", "yes", at=[2.5, 4.0]), holder_attached=_a("yes", at=[3.0]),
                tape_on=_a("unclear"))]
    assert validate_states({"clips": ok}, w, PH) == []
    bad = [_item(0, phone_mounted=_a("no"), holder_attached=_a("unclear", at=[1.0]), tape_on=_a("yes", at=[9.0])),
           _item(1, phone_mounted=_a("no", "yes", at=[3.0]), holder_attached=_a("yes", at=[2.1, 3, 4])),
           _item(1, phone_mounted=_a("no", at=[3.0]), holder_attached=_a("no", at=[3.0]), tape_on=_a("no", at=[3.0])),
           _item(5, phone_mounted=_a("no", at=[3.0]), holder_attached=_a("no", at=[3.0]), tape_on=_a("no", at=[3.0]))]
    errs = validate_states({"clips": bad}, w, PH)
    assert any(e.startswith("clip 0: phone_mounted has no at_sec") for e in errs)
    assert any(e.startswith("clip 0: holder_attached is 'unclear' at start and end but at_sec") for e in errs)
    assert any(e.startswith("clip 0: tape_on at_sec 9.0 lies outside") for e in errs)
    assert any(e.startswith("clip 1: phone_mounted changes from 'no' to 'yes' but has 1 at_sec") for e in errs)
    assert any(e.startswith("clip 1: holder_attached has 3 at_sec") for e in errs)
    assert any(e.startswith("clip 1: tape_on is missing") for e in errs)
    assert any(e.startswith("clip 1: answered 2 times") for e in errs) and any("clip 5: no such" in e for e in errs)


def test_indicators_and_features_are_validated():
    w = [(0.0, 2.0), (2.0, 5.0)]
    st = {"phone_mounted": _a("unclear"), "holder_attached": _a("unclear"), "tape_on": _a("unclear")}
    f_ok = {"facts": [1], "at_sec": [1.0], "reason": "the base turns"}
    none = {"facts": [], "at_sec": [], "reason": "nothing shown"}
    ok = [_item(0, feats=f_ok, **st), _item(1, feats=none, **st)]
    assert validate_states({"clips": ok}, w, PH, facts=FACTS) == []
    bad = [_item(0, ind=_ind(), feats={"facts": [1, 1, 4], "at_sec": [], "reason": "r"}, **st),
           _item(1, ind={"product_identifiable": _ind(at=9.0)["product_identifiable"]},
                 feats={"facts": [], "at_sec": [3.0], "reason": "r"}, **st)]
    bad[0]["indicators"]["hand_occludes_product"]["moments"] = ["no", "no", "yes"]
    errs = validate_states({"clips": bad}, w, PH, facts=FACTS)
    assert any(e.startswith("clip 0: hand_occludes_product has 3 moment answers (give exactly 2") for e in errs)
    bad[0]["indicators"]["product_facing_viewer"]["moments"] = ["yes"]
    assert any(e.startswith("clip 0: product_facing_viewer has 1 moment answers (give exactly 2")
               for e in validate_states({"clips": bad}, w, PH, facts=FACTS))
    assert any(e.startswith("clip 0: product_identifiable has 0 at_sec") for e in errs)
    assert any(e.startswith("clip 0: features_visible has no such fact number [4]") for e in errs)
    assert any(e.startswith("clip 0: features_visible lists a fact twice") for e in errs)
    assert any(e.startswith("clip 0: features_visible has 0 at_sec") for e in errs)
    assert any(e.startswith("clip 1: product_identifiable at_sec 9.0 lies outside") for e in errs)
    assert any(e.startswith("clip 1: hand_occludes_product is missing") for e in errs)
    assert any(e.startswith("clip 1: features_visible lists no fact but at_sec") for e in errs)
    assert any(e.startswith("clip 0: features_visible is missing") for e in validate_states(
        {"clips": [_item(0, **st), _item(1, feats=none, **st)]}, w, PH, facts=FACTS))


def test_hand_moments_are_sampled():
    assert sample_moments(0.0, 1.5) == [0.38, 1.12] and len(sample_moments(0.0, 8.0)) == 8
    assert len(sample_moments(10.0, 30.0)) == load_settings("clip_state").get("hand_max_samples")
    assert sample_moments(2.0, 5.0) == [2.5, 3.5, 4.5]


def test_answers_map_to_tags():
    assert state_tag("yes", "yes") == "yes" and state_tag("no", "no") == "no"
    assert state_tag("yes", "no") == "yes_to_no"  # change_value: the backing peeled off inside the clip
    assert state_tag("unclear", "yes") is None and state_tag("no", "unclear") is None
    ans = _item(1, ind=_ind("no", ("yes", "yes", "no"), at=3.0),
                feats={"facts": [3, 1], "at_sec": [2.5], "reason": "r"},
                phone_mounted=_a("no", at=[2.5]), holder_attached=_a("no", "yes", at=[1.9, 4.0]),
                tape_on=_a("unclear"))
    rec = clip_record(ans, 2.0, 5.0, PH, set_name="phone_holder", facts=FACTS)
    assert rec["state_tags"] == {"phone_mounted": "no", "holder_attached": "no_to_yes", "product_in_use": "no",
                                 "product_identifiable": "no", "hand_occludes_product": "yes",
                                 "view_angle": "front", "product_facing_viewer": "yes",
                                 "features_visible": [FACTS[0], FACTS[2]]}
    assert rec["states"]["holder_attached"]["at_sec"] == [0.0, 2.0]  # clip seconds, clamped
    assert rec["states"]["tape_on"] == {"at_start": "unclear", "at_end": "unclear", "at_sec": [], "reason": "r"}
    hand = rec["indicators"]["hand_occludes_product"]  # moments 2.5, 3.5, 4.5 s; 2 of 3 yes >= 0.5
    assert (hand["value"], hand["share"], hand["at_sec"]) == ("yes", 0.667, [0.5, 1.5])
    assert [m["t"] for m in hand["moments"]] == [0.5, 1.5, 2.5]
    ans["indicators"]["hand_occludes_product"]["moments"] = ["yes", "no", "no"]
    assert clip_record(ans, 2.0, 5.0, PH, set_name="phone_holder")["state_tags"]["hand_occludes_product"] == "no"
    # facing per moment; the clip tag is the last moment, i.e. the facing at the clip's end
    ans["indicators"]["product_facing_viewer"]["moments"] = ["yes", "no", "partly"]
    face = clip_record(ans, 2.0, 5.0, PH, set_name="phone_holder")["indicators"]["product_facing_viewer"]
    assert (face["value"], face["share"], face["at_sec"]) == ("partly", 0.333, [0.5])
    assert [m["value"] for m in face["moments"]] == ["yes", "no", "partly"] and face["rule"].endswith("last moment")
    assert rec["features_visible"]["fact_numbers"] == [1, 3] and rec["features_visible"]["at_sec"] == [0.5]
    # an unclear in-use state gives no product_in_use either
    ans["states"]["phone_mounted"] = _a("unclear")
    assert "product_in_use" not in clip_record(ans, 2.0, 5.0, PH, set_name="phone_holder", facts=FACTS)["state_tags"]
    # the pass's keys are replaced, an unclear tag drops an earlier value, the analysis tags stay
    old = {"scale": "close", "setting": "car interior", "phone_mounted": "yes", "tape_on": "yes",
           "product_in_use": "yes", "features_visible": ["x"]}
    assert apply_tags(old, PH, {"phone_mounted": "no"}) == {"scale": "close", "setting": "car interior",
                                                            "phone_mounted": "no"}


def state_responder(in_use_shots=(), calls: list | None = None):
    """Default set: product_in_use yes for clips of the given shot numbers, else no; indicators follow it."""
    def respond(system, parts, schema):
        if calls is not None:
            calls.append(parts)
        clips = re.findall(r"clip (\d+): shot (\d+), ([\d.]+)-([\d.]+) s", parts[-1].text)
        moments = dict(zip([k for k, *_ in clips],
                           re.findall(r"moments for [\w, ]+?: ([\d., ]+)", parts[-1].text), strict=True))
        moments = {k: v.split(", ") for k, v in moments.items()}
        out = []
        for k, n, s, _e in clips:
            use = int(n) in in_use_shots
            out.append({"index": int(k),
                        "states": {"product_in_use": _a("yes" if use else "no", at=[float(s) + 0.1],
                                                        reason="observed")},
                        "indicators": _ind("yes" if use else "no", ["no"] * len(moments[k]), at=float(s) + 0.1)})
        return {"clips": out}
    return respond


def test_observation_writes_tags_and_trace(client, auth, db, video, queued):  # noqa: F811
    from app.models import Clip, Media, Shot
    from app.p2_preprocess.jobs import observe_states_safely, process_media
    from app.p3_analysis.clip_state import observe_media_states
    from tests.test_screen_content import _project_media

    calls: list = []
    fake = FakeProvider({"clip_analysis": make_responder(), "screen_content": screen_responder(),
                         "clip_state": state_responder({1}, calls)}, video=True)
    registry.set_override(lambda task, fb: fake)
    try:
        h, pid, mid = _project_media(client, auth, video)
        process_media(mid)  # the ingest runs the pass after the clip analysis (preprocess.json clip_state_pass)
        db.expire_all()
        prog = db.get(Media, mid).processing_progress
        st = prog["clip_state"]
        assert st["status"] == "done" and st["observed"] >= 2 and st["requests"] == len(calls) == 1
        assert st["rules"] == f"clip_state@{load_settings('clip_state').version}"
        assert 0 < st["estimate_usd"] <= st["cap_usd"] and prog["message"] is None
        assert prog["cost_by_pass"]["clip_state"] > 0 and prog["cost_usd"] == pytest.approx(
            sum(prog["cost_by_pass"].values()), abs=1e-3)
        out = observe_media_states(db, mid)
        assert out["question_set"] == "default" and out["facts"] == 0 and out["segments"] == 0
        db.expire_all()
        clips = sorted(db.query(Clip).join(Shot).filter(Shot.media_id == mid), key=lambda c: c.start_time)
        first, last = clips[0], clips[-1]
        assert first.tags["product_in_use"] == "yes" and last.tags["product_in_use"] == "no"
        assert first.tags["product_identifiable"] == "yes" and last.tags["hand_occludes_product"] == "no"
        assert "scale" in first.tags and "features_visible" not in first.tags  # analysis tags stay; no facts
        cs = first.analysis_meta["clip_state"]
        assert cs["instruction"] == load_instruction("clip_state").tag
        assert cs["rules"] == f"clip_state@{load_settings('clip_state').version}"
        assert cs["model_version"] == "fake-model-1" and cs["question_set"] == "default"
        assert cs["states"]["product_in_use"]["at_sec"] and cs["indicators"]["product_identifiable"]["value"] == "yes"
        # current answers are not asked again (a resumed finish neither); an answer of older rules is
        assert observe_states_safely(db, mid)["status"] == "current" and len(calls) == 1
        first.analysis_meta = {**first.analysis_meta, "clip_state": {**cs, "rules": "clip_state@1.0"}}
        db.commit()
        assert observe_media_states(db, mid)["observed"] == 1 and len(calls) == 2
        # a targeted re-answer asks only the named clips; the others keep their answer
        kept = db.get(Clip, last.clip_id).analysis_meta["clip_state"]["llm_logs"]
        assert observe_media_states(db, mid, clip_ids=[first.clip_id])["observed"] == 1 and len(calls) == 3
        assert len(re.findall(r"clip \d+: shot", calls[-1][-1].text)) == 1
        db.expire_all()
        assert db.get(Clip, last.clip_id).analysis_meta["clip_state"]["llm_logs"] == kept
    finally:
        registry.set_override(None)


def test_pass_estimate_covers_the_measured_cost():
    v = load_settings("preprocess").get("clip_state_pass")
    # measured: 17 requests sending 443.4 s cost 0.6687 USD -> 0.090 USD/min, estimated at 0.1
    assert estimate_usd(443.416, v["usd_per_source_minute"]) == 0.739 >= 0.6687
    assert estimate_usd(0.0, 0.1) == 0.0


def test_ingest_pass_stops_visibly_over_its_cap(client, auth, db, video, queued, monkeypatch):  # noqa: F811
    from app.core.rules import load_settings as real_settings
    from app.models import Clip, Media, Shot
    from app.p2_preprocess import jobs, progress
    from app.p3_analysis import clip_state
    from tests.test_screen_content import _project_media

    class Pass:  # preprocess.json with another clip_state_pass value
        def __init__(self, **v):
            self.inner = real_settings("preprocess")
            self.v, self.version = {**self.inner.get("clip_state_pass"), **v}, self.inner.version

        def get(self, key):
            return self.v if key == "clip_state_pass" else self.inner.get(key)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    def with_pass(**v):
        monkeypatch.setattr(jobs, "load_settings", lambda n: Pass(**v) if n == "preprocess" else real_settings(n))

    calls: list = []
    fake = FakeProvider({"clip_analysis": make_responder(), "screen_content": screen_responder(),
                         "clip_state": state_responder({1}, calls)}, video=True)
    registry.set_override(lambda task, fb: fake)
    try:
        h, pid, mid = _project_media(client, auth, video)

        def tagged():
            db.expire_all()
            return [c for c in db.query(Clip).join(Shot).filter(Shot.media_id == mid)
                    if clip_state.is_current(c.analysis_meta or {}, real_settings("clip_state"))]

        # the estimate is over the cap: nothing is sent, the media is ready and says why
        with_pass(max_usd=0.0001)
        jobs.process_media(mid)
        db.expire_all()
        media = db.get(Media, mid)
        st = media.processing_progress["clip_state"]
        assert media.processing_status == "ready" and st["status"] == "over_cap" and calls == [] and tagged() == []
        assert st["clips"] >= 2 and st["estimate_usd"] > st["cap_usd"] == 0.0001
        assert "clip-state observation not run" in media.processing_progress["message"]
        assert media.processing_progress["cost_by_pass"]["clip_state"] == 0.0

        # within the estimate but the ledger reaches the cap: the next call is not sent, the status says so
        monkeypatch.setattr(clip_state, "estimate_usd", lambda sec, rate: 0.0)
        assert jobs.observe_states_safely(db, mid)["status"] == "cap_reached" and calls == [] and tagged() == []

        # usage rights withdrawn (UC03): the pass does not run
        with_pass()
        media.rights_cleared = False
        db.commit()
        assert jobs.observe_states_safely(db, mid)["status"] == "skipped" and calls == []

        # a resumed finish runs it; a second finish asks nothing again
        media = db.get(Media, mid)
        media.rights_cleared = True
        db.commit()
        jobs.finish_media(db, mid)
        db.expire_all()
        prog = db.get(Media, mid).processing_progress
        assert prog["clip_state"]["status"] == "done" and len(calls) == 1 and len(tagged()) >= 2
        assert prog["message"] is None and prog["cost_by_pass"]["clip_state"] > 0
        assert progress.spent(mid) == pytest.approx(prog["cost_usd"], abs=1e-3)
        jobs.finish_media(db, mid)
        db.expire_all()
        assert db.get(Media, mid).processing_progress["clip_state"]["status"] == "current" and len(calls) == 1
    finally:
        registry.set_override(None)
