"""templates.json profile_validity: an approved profile gives the structure only when it can make an ad. Otherwise the
goal or channel template builds it and its source names the rejected profile (T3.5: code builds the template)."""
from dataclasses import replace
from types import SimpleNamespace as NS

from app.core.rules import load_settings
from app.p4_planning import service as svc
from app.p4_planning import template as tpl

T = load_settings("templates")
SINGLE_TAKE = (["usage"], [59.97], 0.0)  # a profile of single-take 60 s recordings


def test_a_single_take_profile_is_rejected():
    why = tpl.profile_problem(*SINGLE_TAKE, 15.0)
    assert why and "single take" in why
    assert "no hook or closing role" in tpl.profile_problem(["usage"], [59.97], 4.0, 15.0)
    assert tpl.profile_problem(["usage"], [59.97], None, 15.0)


def test_too_few_slots_or_a_missing_closing_is_rejected():
    assert "no closing role" in tpl.profile_problem(["hook", "usage"], [2.0, 13.0], 6.0, 15.0)
    assert tpl.profile_problem(["hook", "feature", "closing"], [3.0, 9.0, 3.0], 6.0, 15.0) is None


def test_a_profile_section_is_cut_to_its_role_maximum_as_the_channel_template():
    """The cap: a 9 s usage section at a low cut frequency becomes two slots of at most 5 s (default_slot_range_sec
    usage), not one 8 s slot cut only by the clip limit."""
    t = tpl.from_profile(7, ["hook", "usage", "closing"], [2.0, 9.0, 4.0], 1.0, 15.0)
    usage = [s for s in t.slots if s.role == "usage"]
    hi = T.get("default_slot_range_sec")["usage"][1]
    assert len(usage) == 2 and all(s.duration <= hi and s.max_sec <= hi for s in usage)
    assert t.source == "profile:7" and abs(t.total - 15.0) < 0.01


class _DB:
    def __init__(self, prof):
        self.prof = prof

    def get(self, model, pk):
        return self.prof if pk == self.prof.profile_id else None


def _prof(roles, secs, cf, status="approved"):
    return NS(profile_id=1, approval_status=status, role_sequence=roles, slot_durations=secs, cut_frequency=cf)


def test_a_rejected_profile_falls_back_to_a_multi_slot_template_with_hook_and_closing(monkeypatch):
    db = _DB(_prof(*SINGLE_TAKE))
    brief = NS(profile_id=1, goal="conversion", target_sec=15.0)
    assert svc.profile_template(db, brief) is None
    assert svc.profile_rejection(db, brief)[0] == 1
    monkeypatch.setattr(svc, "cta_room_sec", lambda b: None)
    monkeypatch.setattr(svc, "voice_on", lambda b: False)
    t = svc.build_template(db, brief, "instagram_reels")
    roles = [s.role for s in t.slots]
    assert len(t.slots) >= 4 and roles[0] == "hook" and roles[-1] == "closing"
    assert max(s.duration for s in t.slots) <= max(r[1] for r in T.get("default_slot_range_sec").values())
    assert t.source.startswith("goal:conversion") and "(profile:1 structure rejected: cut frequency" in t.source
    assert any("reference profile 1 structure rejected" in n for n in t.notes)
    assert tpl.concept_of(t) == tpl.concept_of(replace(t, source=t.source.split(" (", 1)[0]))


def test_without_a_goal_structure_the_channel_template_builds_it(monkeypatch):
    db = _DB(_prof(*SINGLE_TAKE))
    brief = NS(profile_id=1, goal="none", target_sec=15.0)
    monkeypatch.setattr(svc.tpl, "pacing_options", lambda g: [])
    t = svc.build_template(db, brief, "instagram_reels")
    assert t.source.startswith("channel:instagram_reels (profile:1 structure rejected")
    assert [s.role for s in t.slots][0] == "hook" and [s.role for s in t.slots][-1] == "closing"


def test_a_valid_profile_still_wins():
    db = _DB(_prof(["hook", "feature", "usage", "closing"], [2.0, 5.0, 5.0, 3.0], 6.0))
    t = svc.profile_template(db, NS(profile_id=1, goal="conversion", target_sec=15.0))
    assert t is not None and t.source == "profile:1"
