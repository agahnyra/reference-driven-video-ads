"""R9-EC end-card majority: a single unpinned call per render once answered the identical tagline "no" on two
renders and "yes" on a third. The copy is observed
end_card.repeats times, a line takes the answer of at least min_answer_votes calls (else unclear), and the verdict is
stored once per question so every render of a set reads the same answers."""
from types import SimpleNamespace as NS

import pytest

from app.core.rules import load_settings
from app.p4_planning import claim_check as cc

CFG = load_settings("selection").get("claim_check")
EC = CFG["end_card"]
COPY = {"tagline": "Navigasyon göz hizana yakın.", "offers": ["Ücretsiz kargo"], "cta": "Hemen sipariş ver",
        "cta_source": "brief"}
FACTS = "Brief context:\n- Verified product facts:\n  - Navigasyonu göz hizasına yakın bir açıda görmeyi kolaylaştırır."


def _a(answer, why="r"):
    return {"text": "", "answer": answer, "span": "göz hizana" if answer == "yes" else "", "reason": why,
            "model_version": "m", "instruction": "plan_claim_check@x", "rules": "selection@x", "correction_rounds": 0}


@pytest.fixture
def run(monkeypatch, tmp_path):
    """end_card_record with scripted calls: script = one list of per-line answers (or None: a failed call) per call."""
    monkeypatch.setattr(cc, "_vote_path", lambda key, ec: tmp_path / f"{key}.json")
    monkeypatch.setattr(cc, "_may_call", lambda: True)
    state = {"calls": 0, "seen": {}}

    def for_brief(db, brief, offers=None, keys=None):
        state["seen"] = {"offers": offers, "keys": keys}
        return cc.ClaimCheck(7, FACTS, list(offers or []), "Hemen sipariş ver")

    monkeypatch.setattr(cc, "for_brief", for_brief)

    def go(script, copy=COPY):
        start = state["calls"]

        def observe(self, lines):
            row = script[state["calls"] - start]
            state["calls"] += 1
            if row is None:
                self.failed.append("provider down")
                return
            for ln, ans in zip(lines, row, strict=True):
                self.answers[ln.key] = {**_a(ans), "text": ln.text}

        monkeypatch.setattr(cc.ClaimCheck, "observe", observe)
        return cc.end_card_record(None, None, copy)

    return go, state, tmp_path


def test_the_majority_decides_each_line_and_a_lone_yes_does_not_block(run):
    go, state, _ = run
    rec = go([["no", "no"], ["yes", "no"], ["no", "no"], ["yes", "no"], ["no", "no"]])  # a real three-render split
    assert state["calls"] == 5 and state["seen"] == {"offers": None, "keys": EC["context_keys"]}
    tag = rec["lines"][0]
    assert (tag["field"], tag["answer"], tag["votes"], tag["repeats"]) == (
        "tagline", "no", {"yes": 2, "no": 3, "unclear": 0}, 5)
    assert rec["findings"] == [] and rec["vote"]["calls_ok"] == 5 and rec["vote"]["cached"] is False
    assert cc.end_card_check(rec, COPY) == {"issues": [], "unobserved": []}


def test_three_yes_votes_block_as_before(run):
    go, _, _ = run
    rec = go([["yes", "no"]] * 3 + [["no", "no"]] * 2)
    (f,) = rec["findings"]
    assert f["level"] == "error" and f["answer"] == "yes" and "end-card tagline" in f["message"]
    assert [i["level"] for i in cc.end_card_check(rec, COPY)["issues"]] == ["error"]


def test_no_answer_with_three_votes_is_unclear_and_warns(run):
    go, _, _ = run
    rec = go([["yes", "no"], ["yes", "no"], ["no", "no"], ["no", "no"], ["unclear", "no"]])
    tag = rec["lines"][0]
    assert tag["answer"] == "unclear" and tag["span"] == ""
    assert tag["reason"] == "no answer reached 3 of 5 calls (yes 2, no 2, unclear 1)"
    assert [x["level"] for x in rec["findings"]] == ["warning"]


def test_the_stored_verdict_is_reused_by_every_later_render(run):
    go, state, tmp = run
    first = go([["no", "no"]] * 5)
    (stored,) = list(tmp.glob("*.json"))
    again = go([])  # no call is made: the script is empty
    assert state["calls"] == 5 and again["vote"]["cached"] is True and again["vote"]["key"] == first["vote"]["key"]
    assert [r["answer"] for r in again["lines"]] == [r["answer"] for r in first["lines"]]
    other = go([["no", "no"]] * 5, {**COPY, "tagline": "Navigasyon göz hizanda."})  # a new text is a new question
    assert state["calls"] == 10 and other["vote"]["key"] != first["vote"]["key"] and len(list(tmp.glob("*.json"))) == 2
    assert stored.exists()


def test_failed_calls_below_the_vote_floor_leave_the_line_unobserved_and_nothing_stored(run):
    go, _, tmp = run
    rec = go([None, None, None, ["no", "no"], ["no", "no"]])
    assert rec["lines"] == [] and rec["vote"]["calls_ok"] == 2 and rec["failed"]
    assert cc.end_card_check(rec, COPY)["unobserved"] == ["Navigasyon göz hizana yakın.", "Ücretsiz kargo"]
    assert list(tmp.glob("*.json")) == []  # a later render asks again


def test_tally_is_pure():
    v = [_a("no"), _a("no"), _a("unclear"), _a("no")]
    assert cc.tally(v, CFG, EC)["answer"] == "no" and cc.tally(v, CFG, EC)["votes"]["no"] == 3
    split = cc.tally(v[:3], CFG, EC)  # 2 of 3 is not 3 votes: unclear, with the counts
    assert split["answer"] == "unclear" and "no answer reached 3 of 3 calls" in split["reason"]
    assert cc.tally(v[:2], CFG, EC) is None  # fewer answers than the vote floor: unobserved


def test_for_brief_keeps_only_the_project_level_context(monkeypatch):
    import app.p1_brief.context as ctxmod

    proj = NS(project_id=4, description="Tutucu", facts=["360° döner"])
    brief = NS(project_id=4, language="tr", product_name="Vexora", brand_name="Vexora", purpose="Siparişe yönlendir",
               target_audience="Sürücüler", avoid="Fiyat yok", cta_text="Hemen sipariş ver")
    db = NS(get=lambda model, pk: proj)
    full = cc.for_brief(db, brief).verified
    kit = cc.for_brief(db, brief, keys=EC["context_keys"]).verified
    assert "Siparişe yönlendir" in full and "Sürücüler" in full
    assert "Siparişe yönlendir" not in kit and "Sürücüler" not in kit and "Fiyat yok" not in kit
    assert "360° döner" in kit and "Vexora" in kit and ctxmod.render_context
