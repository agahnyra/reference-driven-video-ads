"""R9-EC: render stores the planning claim check (claim_check.end_card) of the drawn end-card copy;
render QA fails a brand-kit claim, holds an unobserved text and passes a checked one."""
from __future__ import annotations

import json

from app.core.rules import load_settings
from app.p4_planning import claim_check as cc
from app.p5_render import qa
from app.p5_render import service as render_service

DRAWN = {"cta": "Hemen sipariş ver", "tagline": "Harita göz hizana yakın.", "platforms": ["vexora.co"],
         "offers": ["Ücretsiz kargo", "Kapıda ödeme"]}  # editing.end_card.copy
COPY = {**DRAWN, "cta_source": "brief"}  # qa.drawn_copy: with editing.end_card.cta_source


def _row(field: str, text: str, answer: str, span: str = "") -> dict:
    return {"kind": "end_card", "ref": 1, "field": field, "text": text, "answer": answer, "span": span,
            "reason": "observed", "model_version": "fake", "instruction": "plan_claim_check@1.1",
            "rules": "selection@1.68", "correction_rounds": 0}


def _record(tagline_answer: str = "no", tagline: str = COPY["tagline"], span: str = "") -> dict:
    return {"author": "brand_kit", "failed": [], "findings": [],
            "lines": [_row("tagline", tagline, tagline_answer, span), _row("offers", "Ücretsiz kargo", "no"),
                      _row("offers", "Kapıda ödeme", "no")]}


def test_r9_ec_passes_a_checked_copy_and_lists_the_drawn_texts():
    res = qa.r9_end_card(_record(), COPY, True)
    assert res["pass"] is True and res["warnings"] == [] and res["unobserved"] == []
    assert res["texts"] == ["Harita göz hizana yakın.", "Ücretsiz kargo", "Kapıda ödeme"]  # brief CTA, address: no
    assert res["author"] == "brand_kit" and res["observed_by"] == "render"


def test_r9_ec_fails_a_brand_kit_claim_and_blocks_release():
    res = qa.r9_end_card(_record("yes", "Navigasyon göz hizanda.", "göz hizanda"),
                         {**COPY, "tagline": "Navigasyon göz hizanda."}, True)
    assert res["pass"] is False and "'göz hizanda' claims more" in res["why"]
    gate = qa.release_gate({"R9-EC": res}, 267, [], load_settings("qa").get("naturalness")["release"])
    assert gate["deliverable"] is False and gate["blocking"] == ["R9-EC"]


def test_r9_ec_unclear_warns_but_passes():
    res = qa.r9_end_card(_record("unclear", span="yakın"), COPY, True)
    assert res["pass"] is True and len(res["warnings"]) == 1 and "may claim" in res["warnings"][0]


def test_r9_ec_holds_a_text_with_no_stored_answer():
    """The brand kit changed after the record (a tagline fix) or the observation failed: missing, blocks."""
    stale = qa.r9_end_card(_record(tagline="Navigasyon göz hizanda."), COPY, True)
    assert stale["pass"] is None and stale["missing"] is True and stale["unobserved"] == ["Harita göz hizana yakın."]
    failed = qa.r9_end_card({"author": None, "lines": [], "findings": [], "failed": ["provider down"]}, COPY, True)
    assert failed["pass"] is None and failed["missing"] and "observation failed: provider down" in failed["why"]
    none = qa.r9_end_card(None, COPY, True)
    assert none["pass"] is None and none["missing"] and len(none["unobserved"]) == 3
    gate = qa.release_gate({"R9-EC": stale}, 267, [], load_settings("qa").get("naturalness")["release"])
    assert gate["blocking"] == ["R9-EC"]


def test_r9_ec_not_applicable_without_a_card_or_a_checked_text():
    assert qa.r9_end_card(None, COPY, False)["pass"] is None
    res = qa.r9_end_card(None, {"cta": "Hemen sipariş ver", "cta_source": "brief", "platforms": ["vexora.co"]}, True)
    assert res["pass"] is None and not res.get("missing")


def test_a_brand_kit_cta_is_asked_and_a_brief_cta_is_not():
    kit = {**COPY, "cta_source": "brand_kit", "cta": "En iyi tutucu"}
    res = qa.r9_end_card(_record(), kit, True)
    assert res["pass"] is None and res["unobserved"] == ["En iyi tutucu"]
    rec = _record()
    rec["lines"].append(_row("cta", "En iyi tutucu", "yes", "En iyi"))
    assert qa.r9_end_card(rec, kit, True)["pass"] is False
    assert qa.r9_end_card(rec, COPY, True)["pass"] is True  # the brief's CTA is verified: not asked


def test_the_record_comes_from_the_report_else_qa_observe_for_the_same_copy(tmp_path):
    rep = {"editing": {"end_card": {"copy": DRAWN, "cta_source": "brief", "claim_check": _record()}}}
    assert qa.drawn_copy(rep) == COPY
    assert qa.end_card_record_of(rep, tmp_path)["author"] == "brand_kit"
    old = {"editing": {"end_card": {"copy": DRAWN, "cta_source": "brief"}}}
    assert qa.end_card_record_of(old, tmp_path) is None
    (tmp_path / qa.END_CARD_CLAIMS).write_text(json.dumps({"copy": COPY, "record": _record()}), encoding="utf-8")
    got = qa.end_card_record_of(old, tmp_path)
    assert got["observed_by"] == "qa --observe" and qa.r9_end_card(got, COPY, True)["pass"] is True
    other = {"editing": {"end_card": {"copy": {**DRAWN, "tagline": "Başka bir cümle."}, "cta_source": "brief"}}}
    assert qa.end_card_record_of(other, tmp_path) is None  # observed for another copy: not used


def test_render_records_the_drawn_copy_and_survives_a_failed_check(monkeypatch):
    seen = {}

    def fake(db, brief, copy):
        seen["copy"] = copy
        return _record()

    monkeypatch.setattr(cc, "end_card_record", fake)
    assert render_service.end_card_claims(None, None, COPY)["author"] == "brand_kit"
    assert seen["copy"] == COPY  # the drawn copy with cta_source; claim_check.end_card.fields picks the texts

    def boom(db, brief, copy):
        raise RuntimeError("no provider")

    monkeypatch.setattr(cc, "end_card_record", boom)
    rec = render_service.end_card_claims(None, None, COPY)
    assert rec["lines"] == [] and rec["failed"] == ["no provider"]
    assert qa.r9_end_card(rec, COPY, True)["missing"] is True


def test_r9_ec_is_a_release_block_when_missing():
    assert "R9-EC" in load_settings("qa").get("naturalness")["release"]["missing_blocks"]
