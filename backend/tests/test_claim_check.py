"""Claims beyond the verified facts (selection.json claim_check): the model
observes (yes / no / unclear + the quoted span), code decides the level by who wrote the line (the model's copy
blocks, the editor's warns)."""
from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from app.core.rules import load_instruction, load_settings
from app.p4_planning import claim_check as cc
from app.p4_planning import narration as nar
from tests.test_narration import GOOD, _ck

CFG = load_settings("selection").get("claim_check")
LINES = [cc.Line("voiceover", 1, "Kollar da kavrar, sallasan bile düşmez."),
         cc.Line("voiceover", 2, "Tabanı tam tur döner."), cc.Line("headline", 4, "Kollar kavrar")]
FACTS = ("Brief context:\n- Product facts:\n  - 360° döner taban\n"
         "  - Kavrama kolları telefonu sabit tutmaya yardımcı olur")


def _answer(*_):
    return {"lines": [{"index": 0, "answer": "yes", "span": "sallasan bile düşmez",
                       "reason": "no fact says it never falls when shaken"},
                      {"index": 1, "answer": "no", "span": "", "reason": "the 360° base fact"},
                      {"index": 2, "answer": "no", "span": "", "reason": "the grip arms fact"}]}


def test_the_instruction_observes_only_and_the_answer_is_validated():
    ins = load_instruction(cc.TASK)
    flat = " ".join(ins.text.split())
    assert "You are an observer, not a judge" in flat and "You never give scores" in flat
    assert CFG["levels"] == {"model": {"yes": "error", "unclear": "warning"},
                             "editor": {"yes": "warning", "unclear": "warning"},
                             "brand_kit": {"yes": "error", "unclear": "warning"}}  # the end card blocks
    ok = _answer()
    assert cc.validate(ok, LINES, CFG) == []
    bad = {"lines": [{**ok["lines"][0], "span": "asla düşmez"}, ok["lines"][1]]}
    errs = cc.validate(bad, LINES, CFG)
    assert any("is not in the line" in e for e in errs) and any("line 2: missing" in e for e in errs)


def test_the_model_s_claim_blocks_and_the_editor_s_warns():
    fake = FakeProvider({"plan_claim_check": _answer})
    registry.set_override(lambda task, fb: fake)
    try:
        check = cc.ClaimCheck(None, FACTS, ["Kapıda ödeme"], "Hemen sipariş ver")
        (m,) = check.check(LINES, "model")
        assert m["level"] == "error" and m["ref"] == 1 and "'sallasan bile düşmez' claims more" in m["message"]
        (e,) = check.check(LINES, "editor")
        assert e["level"] == "warning"
        assert len([c for c in fake.calls if c["task"] == cc.TASK]) == 1  # cached by text: asked once
        prompt = [c for c in fake.calls if c["task"] == cc.TASK][0]["parts"][-1].text
        assert "Kavrama kolları" in prompt and "Hemen sipariş ver" in prompt and "on-screen headline" in prompt
        rec = check.record(LINES, "model")
        assert rec["author"] == "model" and rec["lines"][0]["model_version"] and rec["lines"][0]["instruction"]
    finally:
        registry.set_override(None)


def test_recheck_reads_stored_headline_answers_at_their_author_s_level():
    a = {"text": "Asla düşmez", "answer": "yes", "span": "Asla düşmez", "reason": "no fact", "author": "model"}
    rec = {"headlines": {"11": a, "12": {**a, "author": "editor"}}}
    issues = cc.claim_issues(rec, [(11, 0, "Asla düşmez"), (12, 1, "Asla düşmez"), (13, 2, "Kollar kavrar")])
    assert [(i["rule"], i["level"], i["slots"]) for i in issues] == [("claim_check", "error", [0]),
                                                                    ("claim_check", "warning", [1])]
    assert cc.claim_issues(rec, [(11, 0, "Kollar kavrar")]) == []  # the text changed: the old answer is void


def test_a_narration_claim_goes_back_to_the_model_and_stays_a_remaining_error():
    fake = FakeProvider({"plan_narration": lambda *a: {"sentences": GOOD}})
    seen = []

    def claims(sents):
        seen.append(1)
        return ["sentence 3: 'yerinde duruyor' claims more than the verified facts state"] if len(seen) == 1 else []

    res = nar.write(fake, "system", "prompt", _ck(), 2, 1000, claims=claims)
    assert res.errors == [] and res.rounds == 1 and "yerinde duruyor" in fake.calls[-1]["history"][-1][1]
    stuck = nar.write(fake, "system", "prompt", _ck(), 1, 1000, claims=lambda s: ["sentence 3: claims more"])
    assert stuck.errors == ["sentence 3: claims more"]  # -> remaining_errors -> NarrationUnusable


COPY = {"tagline": "Navigasyon göz hizanda.", "offers": ["Ücretsiz kargo", "Kapıda ödeme"], "cta": "Hemen sipariş ver",
        "platforms": ["vexora.co"]}
EC_FACTS = FACTS + ("\n  - Navigasyonu göz hizasına yakın bir açıda görmeyi kolaylaştırır"
                    "\n  - Türkiye'nin her yerine ücretsiz kargo\n  - Kapıda ödeme seçeneği var")


def _ec_answer(*_):
    return {"lines": [{"index": 0, "answer": "yes", "span": "göz hizanda",
                       "reason": "the fact says close to eye level and easier to see, not at eye level"},
                      {"index": 1, "answer": "no", "span": "", "reason": "the free shipping fact"},
                      {"index": 2, "answer": "no", "span": "", "reason": "the cash on delivery fact"}]}


def test_the_end_card_lines_are_the_tagline_and_the_offer_chips():
    ec = CFG["end_card"]
    assert {k: ec[k] for k in ("author", "fields", "only_from")} == {
        "author": "brand_kit", "fields": ["tagline", "offers", "cta"], "only_from": {"cta": "brand_kit"}}
    lines = cc.end_card_lines({**COPY, "cta_source": "brief"}, ec["fields"], ec["only_from"])
    assert [(ln.kind, ln.ref, ln.field, ln.text) for ln in lines] == [
        ("end_card", 1, "tagline", "Navigasyon göz hizanda."), ("end_card", 2, "offers", "Ücretsiz kargo"),
        ("end_card", 3, "offers", "Kapıda ödeme")]  # the CTA (brief) and the address are not asked
    kit = cc.end_card_lines({**COPY, "cta_source": "brand_kit"}, ec["fields"], ec["only_from"])
    assert [(ln.field, ln.text) for ln in kit][-1] == ("cta", "Hemen sipariş ver")  # the brand kit's CTA
    assert cc.end_card_lines({"tagline": " ", "offers": []}, ec["fields"], ec["only_from"]) == []


def test_the_brand_kit_tagline_claim_blocks_and_render_qa_re_derives_it(monkeypatch, tmp_path):
    fake = FakeProvider({"plan_claim_check": _ec_answer})
    registry.set_override(lambda task, fb: fake)
    seen = {}
    monkeypatch.setattr(cc, "_vote_path", lambda key, ec: tmp_path / f"{key}.json")  # vote cache

    def for_brief(db, brief, offers=None, keys=None):
        seen["offers"] = offers
        return cc.ClaimCheck(None, EC_FACTS, list(offers or []), "Hemen sipariş ver")

    monkeypatch.setattr(cc, "for_brief", for_brief)
    try:
        rec = cc.end_card_record(None, None, COPY)
    finally:
        registry.set_override(None)
    assert seen["offers"] is None  # the chips are checked against the facts, not allowed in advance
    calls = [c for c in fake.calls if c["task"] == cc.TASK]
    assert len(calls) == CFG["end_card"]["repeats"]  # a 5-call majority
    prompt = calls[0]["parts"][-1].text
    assert "end-card text" in prompt and "Navigasyon göz hizanda." in prompt
    assert rec["author"] == "brand_kit" and [r["field"] for r in rec["lines"]] == ["tagline", "offers", "offers"]
    (f,) = rec["findings"]
    assert f["level"] == "error" and "end-card tagline: 'göz hizanda' claims more" in f["message"]
    assert rec["lines"][0]["model_version"] and rec["lines"][0]["instruction"].startswith("plan_claim_check@")
    out = cc.end_card_check(rec, COPY)
    assert [(i["rule"], i["level"], i["slots"]) for i in out["issues"]] == [("claim_check", "error", [])]
    assert out["unobserved"] == []
    fixed = cc.end_card_check(rec, {**COPY, "tagline": "Navigasyon göz hizana yakın."})
    assert fixed == {"issues": [], "unobserved": ["Navigasyon göz hizana yakın."]}  # a new text is not observed yet
    assert cc.end_card_record(None, None, {"cta": "Hemen sipariş ver"}) == {}
