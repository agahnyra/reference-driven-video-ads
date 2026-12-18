"""Only critical checks block release; craft and naturalness checks are recommendations.

N-11 listening, slots_as_planned, layout integrity, PQ-16, EC-1, PQ-18, PQ-14 and R9-EC block; every craft and
naturalness check is a recommendation; PQ-13 no_dark and loudness true_peak still block inside their checks."""
from app.core.rules import load_settings
from app.p5_render import qa
from app.p5_render.qa import advisory_checks, critical_parts, release_gate
from app.p5_render.set_qa import set_deliverable

QA = load_settings("qa")
REL = QA.get("naturalness")["release"]
ADV = advisory_checks()
CRIT = critical_parts()

CRITICAL = ["N-11", "slots_as_planned", "one_rect", "PQ-9", "text_clear_of_bar", "PQ-16", "EC-1", "PQ-18", "R9-EC"]
ADVISED = ["N-1", "N-2", "N-3", "N-4", "N-5", "N-6", "N-7", "N-8", "N-9", "N-10", "N-13", "PQ-1", "PQ-2", "PQ-3",
           "PQ-4", "PQ-5", "PQ-6", "PQ-7", "PQ-8", "PQ-10", "PQ-11", "PQ-12", "PQ-15", "bar", "caption_size",
           "closing_clip", "hook_clip", "music_onset", "no_hyphen_break", "reading_time_hold", "scrim_contrast",
           "text_size"]


def test_no_check_is_both_advised_and_critical():
    assert set(ADVISED) <= ADV and not ADV & set(CRITICAL)


def test_every_advised_check_is_listed_never_blocking():
    checks = {k: {"pass": False} for k in ADVISED}
    g = release_gate(checks, 1, [], REL, ADV, CRIT)
    assert g["deliverable"] is True and g["blocking"] == [] and sorted(g["advisory"]) == sorted(ADVISED)


def test_critical_checks_still_block_failed_or_unmeasured():
    for k in CRITICAL:
        g = release_gate({k: {"pass": False}, "N-7": {"pass": False}}, 1, [], REL, ADV, CRIT)
        assert g["blocking"] == [k] and g["advisory"] == ["N-7"], k
    miss = release_gate({"N-11": {"pass": None, "missing": True}}, 1, [], REL, ADV, CRIT)
    assert miss["blocking"] == ["N-11"]


def test_pq13_blocks_only_on_dark_slots():
    blur = qa.combine({"no_dark": {"pass": True}, "no_blur": {"pass": False}, "text_coverage": {"pass": True}})
    dark = qa.combine({"no_dark": {"pass": False}, "no_blur": {"pass": True}, "text_coverage": {"pass": True}})
    assert release_gate({"PQ-13": blur}, 1, [], REL, ADV, CRIT)["advisory"] == ["PQ-13"]
    g = release_gate({"PQ-13": dark}, 1, [], REL, ADV, CRIT)
    assert g["blocking"] == ["PQ-13"] and g["advisory"] == []


def test_loudness_blocks_only_on_clipping():
    cfg = QA.get("pq11_audio")
    quiet = qa.check_loudness(-17.0, -2.0, cfg)  # LUFS off target, no clipping
    clip = qa.check_loudness(-14.0, -0.3, cfg)  # on target, true peak above -1 dBTP
    assert quiet["pass"] is False and quiet["failed_parts"] == ["lufs"]
    assert clip["failed_parts"] == ["true_peak"]
    assert release_gate({"loudness": quiet}, 1, [], REL, ADV, CRIT)["deliverable"] is True
    assert release_gate({"loudness": clip}, 1, [], REL, ADV, CRIT)["blocking"] == ["loudness"]


def test_set_gate_lists_pq17_and_keeps_pq14():
    rel = {1: {"deliverable": True}}
    g = set_deliverable(rel, {"pass": True}, {"pass": False}, ADV)
    assert g == {"deliverable": True, "blocking": [], "advisory": ["PQ-17"]}
    assert set_deliverable(rel, {"pass": False}, {"pass": True}, ADV)["blocking"] == ["PQ-14"]
    assert set_deliverable(rel, {"pass": True}, {"pass": False})["blocking"] == ["PQ-17"]  # no set: unchanged
