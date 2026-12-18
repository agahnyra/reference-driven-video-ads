"""selection.json excluded_spans (R9, report §3.4): a span of a media listed in MEDIA.exclusions (manual spans and
third_party_content rejections, e.g. another person's TikTok video on a phone screen) never reaches a plan, even if
a clip of it reaches the library."""
from types import SimpleNamespace as NS

from app.core.rules import load_settings
from app.p4_planning import template as tpl
from app.p4_planning.rules import check_plan, overlaps_excluded, pair_conflicts
from app.p4_planning.selection import ranked_for
from app.p4_planning.service import exclusions_of
from tests.test_concepts import _lib
from tests.test_planning_rules import S, rules_of

SEL = load_settings("selection")
SPAN = [(408.0, 441.0)]


def test_setting_is_an_error_with_a_source():
    assert SEL.get("excluded_spans")["level"] == "error" and "R9" in SEL.source("excluded_spans")
    assert SEL.version >= "1.38"


def test_exclusions_read_from_the_media_row():
    m = NS(exclusions=[{"start": 408.0, "end": 441.0, "reason": "third_party_content", "source": "user"},
                       {"start": "x", "end": 3}])
    assert exclusions_of(m) == SPAN
    assert exclusions_of(NS(exclusions=None)) == [] and exclusions_of(NS()) == [] and exclusions_of(None) == []


def test_overlap_is_strict_at_the_edges():
    assert overlaps_excluded(400.0, 408.0, SPAN) is None and overlaps_excluded(441.0, 445.0, SPAN) is None
    assert overlaps_excluded(405.0, 409.0, SPAN) == SPAN[0] and overlaps_excluded(420.0, 422.0, SPAN) == SPAN[0]
    assert overlaps_excluded(420.0, 422.0, None) is None


def test_a_clip_touching_the_span_is_never_a_candidate():
    spec = tpl.from_goal("conversion", "punchy", 20).slots[1]
    lib = _lib(4, length=8.0)
    for i, c in enumerate(lib):
        c.start, c.end, c.excluded = 395.0 + 12 * i, 403.0 + 12 * i, list(SPAN)  # 395-403, 407-415, 419-427, 431-439
    ids = [c.clip_id for c in ranked_for(spec, lib, SEL)]
    assert ids == [lib[0].clip_id]
    lib[3].start, lib[3].end = 441.0, 449.0  # the portrait/landscape demo after the span
    assert lib[3].clip_id in [c.clip_id for c in ranked_for(spec, lib, SEL)]


def test_a_slot_in_the_span_goes_back_to_the_model():
    plan = [S(0, 0, "hook", scale="wide"), S(1, 1, "usage", scale="medium"), S(2, 2, "closing", scale="close")]
    plan[1].in_point, plan[1].out_point, plan[1].clip_start, plan[1].clip_end = 438.0, 440.5, 436.0, 442.0
    plan[1].excluded = list(SPAN)
    got = rules_of(check_plan(plan, 7.5), "check_excluded_span")
    assert len(got) == 1 and got[0].level == "error" and got[0].slots == [1] and "408.00-441.00" in got[0].message
    plan[1].in_point, plan[1].out_point = 441.0, 443.5
    assert not rules_of(check_plan(plan, 7.5), "check_excluded_span")
    plan[1].in_point, plan[1].out_point, plan[1].excluded = 438.0, 440.5, None
    assert not rules_of(check_plan(plan, 7.5), "check_excluded_span")
    assert pair_conflicts(plan[0], plan[1], SEL) == []  # a per-slot rule, not a pair rule
