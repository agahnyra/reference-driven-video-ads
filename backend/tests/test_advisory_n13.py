"""N-13 is a recommendation: it is measured and listed but never blocks release."""
from app.core.rules import load_settings
from app.p5_render.qa import advisory_checks, release_gate

QA = load_settings("qa")
REL = QA.get("naturalness")["release"]


def test_n13_is_advisory_and_not_blocking_when_unmeasured():
    assert "N-13" in advisory_checks() and advisory_checks() == advisory_checks(QA)
    assert "N-13" not in REL["missing_blocks"]


def test_a_failed_or_unmeasured_n13_is_listed_not_blocking():
    adv = advisory_checks()
    failed = {"N-13": {"pass": False, "why": "brand_by: the brand by 5 s"}, "PQ-2": {"pass": True}}
    g = release_gate(failed, 325, [], REL, adv)
    assert g["deliverable"] is True and g["blocking"] == [] and g["advisory"] == ["N-13"]
    missing = release_gate({"N-13": {"pass": None, "missing": True}}, 325, [], REL, adv)
    assert missing["deliverable"] is True and missing["advisory"] == ["N-13"]
    passed = release_gate({"N-13": {"pass": True}}, 325, [], REL, adv)
    assert passed["advisory"] == []


def test_critical_checks_still_block_next_to_an_advisory_one():
    adv = advisory_checks()
    g = release_gate({"N-13": {"pass": False}, "PQ-18": {"pass": False}}, 1, [], REL, adv)
    assert g["deliverable"] is False and g["blocking"] == ["PQ-18"] and g["advisory"] == ["N-13"]
    r9 = release_gate({"R9-EC": {"pass": None, "missing": True}}, 1, [], REL, adv)
    assert r9["blocking"] == ["R9-EC"]


def test_without_the_advisory_set_the_gate_is_unchanged():
    """Callers that pass no advisory set (older scripts, other gates) keep the strict rule."""
    g = release_gate({"N-13": {"pass": False}}, 1, [], REL)
    assert g["deliverable"] is False and g["blocking"] == ["N-13"] and g["advisory"] == []
