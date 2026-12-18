"""Concept feasibility repair and set pre-planning: read-only scans before a set of ads starts."""
from dataclasses import dataclass, field

from app.core.rules import load_settings
from app.p4_planning import feasibility as fz
from app.p4_planning import set_preplan as sp
from tests.test_planning_e2e import av_video, library, queued  # noqa: F401  (fixtures)


@dataclass
class E:
    rule: str
    slots: list[int] = field(default_factory=list)


def test_p10_repair_swaps_a_slot_an_error_names_until_no_error_is_left():
    bad = {(0, 0): E("same_shot", [0, 1])}

    def errs(p):  # slots 0 and 1 conflict at their first candidates; slot 1's second candidate is free
        return [bad[(p[0], p[1])]] if (p[0], p[1]) in bad else []

    picks, left = fz.repair(3, [2, 2, 1], errs, 4)
    assert left == [] and picks in ([1, 0, 0], [0, 1, 0])


def test_p10_repair_tries_both_slots_of_a_pair_rule_together():
    # a before/after concept: the after slot must show the before slot's place; only one combination of the two works
    def errs(p):
        return [] if (p[0], p[2]) == (2, 1) else [E("concept_pair", [0, 2])]

    picks, left = fz.repair(3, [3, 1, 3], errs, 4)
    assert left == [] and (picks[0], picks[2]) == (2, 1)


def test_p10_repair_reports_the_blocking_rule_when_no_swap_helps():
    picks, left = fz.repair(2, [3, 3], lambda p: [E("before_after_pair", [0, 1])], 4)
    assert picks == [0, 0] and [e.rule for e in left] == ["before_after_pair"]  # a rule conflict, not a pick


def test_p6_openings_go_one_scene_per_ad_and_the_narrowest_ad_chooses_first():
    opts = [[(10, 1, 4.5), (11, 2, 4.0)],  # ad 1: two scenes
            [(12, 1, 4.6)]]  # ad 2: only scene 1
    alloc, short = sp.allocate_openings(opts)
    assert alloc == [11, 12] and short == []
    alloc, short = sp.allocate_openings([[(10, 1, 4.5)], [(12, 1, 4.6)]])
    assert alloc == [10, None] and short == [1]
    assert sp.allocate_openings([[(10, None, 4.5)], [(12, None, 4.6)]])[0] == [10, 12]  # no key: its own scene


def test_p6_lead_facts_are_verified_and_unique_and_the_free_ones_offered():
    facts = ["Turn-based strategy", "Deckbuilding", "Hex map"]
    rows = sp.lead_fact_rows(["Deckbuilding", "Deckbuilding", "Free to play", None], facts)
    by = {(r["ad"], r["level"]) for r in rows}
    assert (1, "error") in by and (2, "error") in by and (3, "note") in by
    assert any(r["ad"] is None and "Turn-based strategy" in r["message"] for r in rows)


def test_p6_hot_groups_are_the_near_dup_groups_among_a_roles_best():
    @dataclass
    class C:
        clip_id: int
        dup_group: int | None

    ranked = {"hook": [C(1, 7), C(2, None)], "climax": [C(3, 7), C(4, 9), C(5, 8)]}
    assert sp.hot_groups(ranked, 2) == [{"group": 7, "roles": ["climax", "hook"]}, {"group": 9, "roles": ["climax"]}]


def test_p10_route_scans_every_concept_of_the_goal(client, library):  # noqa: F811
    h, _, brief_id, _ = library
    r = client.get(f"/api/briefs/{brief_id}/concept-feasibility", headers=h)
    assert r.status_code == 200
    body = r.json()
    made = [k for k, v in load_settings("templates").get("concepts").items() if body["goal"] in v["goals"]]
    assert sorted(body["concepts"]) == sorted(made)
    for v in body["concepts"].values():
        assert "feasible" in v and (v["feasible"] or v.get("why") or v.get("blocking"))
    assert set(body["feasible"]) == {k for k, v in body["concepts"].items() if v["feasible"]}


def test_p6_route_lays_out_a_set(client, library, db):  # noqa: F811
    from app.models import Brief, Project

    h, _, brief_id, _ = library
    pid = db.get(Brief, brief_id).project_id
    facts = list(db.get(Project, pid).facts or [])
    ads = [{"brief_id": brief_id, "lead_fact": facts[0] if facts else None}, {"brief_id": brief_id}]
    r = client.post(f"/api/projects/{pid}/set-preplan", headers=h, json={"ads": ads})
    assert r.status_code == 200
    body = r.json()
    assert [a["ad"] for a in body["ads"]] == [1, 2]
    got = [a["opening"] for a in body["ads"] if a["opening"] is not None]
    assert len(got) == len(set(got))  # never the same opening twice
    assert all(a["voice"] for a in body["ads"]) or any(r["level"] == "error" for r in body["rows"])
    assert body["ads"][1]["reserved_openings"] == [c for c in got[:1] if body["ads"][0]["opening"] == c]
    bad = client.post("/api/projects/999999/set-preplan", headers=h, json={"ads": ads})
    assert bad.status_code == 422
