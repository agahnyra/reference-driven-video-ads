"""render_mirror: the render QA checks mirrored in the planning recheck. The render functions themselves are called;
these tests pin the planning side with golden cases from real plans."""
from dataclasses import dataclass

import pytest

from app.core.rules import load_settings
from app.p4_planning import render_mirror as rm
from tests.test_planning_e2e import _concept, _responder, av_video, library, queued  # noqa: F401  (fixtures)

SEL = load_settings("selection")
CFG = SEL.get("render_mirror")
N13 = load_settings("qa").get("naturalness")["n13"]
STOP = {w.lower() for w in SEL.get("script_copy")["stopwords"]["en"]}


def test_every_mirror_has_a_level():
    for k in ("content_free", "closeup_room", "say_show", "recording_artifact", "headline_unseen"):
        assert k in CFG


@pytest.mark.parametrize("text, bare", [
    ("3 reasons to replay", True),  # the render QA rejected it
    ("One step ahead", False),  # a count idiom, not a count
    ("Bir adım önde", False),
    ("Hexlon in 3 reasons", False),  # a fact keyword (the brand) makes the count content
])
def test_p13_headlines_are_judged_by_renders_n13_rule(text, bare):
    from app.p5_render.qa import n13_fact_keys

    keys = n13_fact_keys(["Hexlon"], N13)
    got = rm.content_free([(0, text)], keys, N13)
    assert bool(got) is bare


@dataclass
class P:
    role: str
    length: float
    on_screen_text: str | None = None
    panel: bool = False


CU = {"roles": ["feature", "usage", "climax"], "min_slot_sec": 1.0, "skip_text_slots": True}
EM = {"enabled": True, "roles": ["climax"]}


def test_p12a_close_up_room_follows_renders_skip_rule():
    plan = [P("hook", 1.5), P("usage", 1.2, "Play cards"), P("usage", 0.9), P("climax", 1.4), P("climax", 1.3, "Win"),
            P("closing", 2.0)]
    # usage 0.9 s is short, climax 1 is the emphasis slot, the others carry headlines: no room
    assert rm.closeup_open(plan, CU, EM, lambda s: s.panel) == []
    plan[4] = P("climax", 1.3)
    assert rm.closeup_open(plan, CU, EM, lambda s: s.panel) == [4]
    assert rm.closeup_open(plan, CU, EM, lambda s: s is plan[4]) == []  # a UI panel is no close-up
    assert rm.closeup_open(plan, {**CU, "skip_text_slots": False}, EM, lambda s: False) == [1, 4]


@pytest.mark.parametrize("text, observed, unseen", [
    ("Bridges", "A character walks across a grass field and plays a card.", True),  # a slot before its clip swap
    ("Bridges", "The character crosses the wooden bridge onto a new island.", False),
    ("Cross new land", "The character crosses the wooden bridge onto a new island.", False),  # stem both ways
    ("Know when to stop?", "The character moves across the tiles.", False),  # a prompt is not judged
    ("Made it across", "The character crosses the wooden bridge.", False),  # no content word left
    ("Hexlon deckbuilder", "Cards are played on a hex board.", False),  # brand and product words are exempt
])
def test_p5_a_headline_names_something_its_clip_shows(text, observed, unseen):
    got = rm.headline_unseen(text, observed, {"hexlon", "deckbuilder"}, STOP, CFG["headline_unseen"])
    assert bool(got) is unseen


def test_p5_observations_read_description_tags_rationales_and_clip_state():
    @dataclass
    class C:
        description: str = "A hand holds the phone."
        tags: dict = None
        rationales: dict = None
        analysis_meta: dict = None

    c = C(tags={"product_part": "adhesive pad"}, rationales={"emotion": {"text": "calm"}},
          analysis_meta={"clip_state": {"phone_mounted": {"value": "yes"}}})
    obs = rm.observations(c)
    assert all(w in obs for w in ("hand", "adhesive", "calm", "phone_mounted"))
    assert rm.observations(None) == ""


def _built(client, library, db):  # noqa: F811
    from app.core.llm import registry
    from app.core.llm.fake import FakeProvider
    from app.models import Plan
    from app.p4_planning import service as svc

    h, _, brief_id, _ = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept})
    registry.set_override(lambda task, fb: fake)
    try:
        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={}).json()["plan_id"]
        plan = db.get(Plan, plan_id)
        svc.build_plan(db, plan)
    finally:
        registry.set_override(None)
    return plan


def test_recheck_carries_the_mirror_rows(client, library, queued, db):  # noqa: F811
    from app.p4_planning import service as svc

    plan = _built(client, library, db)
    _, slot = svc.plan_slots(db, plan)[1]
    svc.update_slot(db, plan, slot, 1, on_screen_text="3 reasons to replay")
    rows = [i for i in svc.recheck(db, plan) if i["rule"] == "n13_content_free" and i["slots"] == [1]]
    assert rows and rows[0]["level"] == "warning"  # v1.80: render N-13 is advisory (qa 1.36)
    assert "a bare count" in rows[0]["message"] and rows[0]["source"] == SEL.source("render_mirror")


def test_rebase_and_post_take_do_not_count_the_take_say_show_twice(monkeypatch, client, library, queued, db):  # noqa: F811
    from app.p4_planning import post_take as pt
    from app.p4_planning import service as svc

    plan = _built(client, library, db)
    fake = {"rule": "say_show_take", "level": "error", "slots": [], "message": "m", "source": "s", "ref": "r"}
    real = svc.recheck
    monkeypatch.setattr(svc, "recheck", lambda d, p: real(d, p) + [fake])
    monkeypatch.setattr(svc, "take_say_show_errors", lambda d, p, w: ["once"])
    assert [m for _, m in pt._gate(db, plan, [["w", 0.0, 0.1]])].count("say_show (take): once") == 1
    assert not [m for r, m in pt._gate(db, plan, [["w", 0.0, 0.1]]) if r == "say_show_take"]


def test_p13_every_hook_angle_hint_example_passes_renders_n13():
    """The hints the model is shown ('the slot 1 headline must be ...') never
    suggest a headline the render N-13 check calls content-free ('wait for it', 'look what's coming', '3 things' were);
    <product> stands for the brief's product name, a fact keyword."""
    import re

    from app.p5_render.qa import n13_fact_keys

    keys = n13_fact_keys(["Hexlon"], N13)
    seen = 0
    for name, a in SEL.get("hook_angles")["angles"].items():
        m = re.search(r"\(([^()]*)\)\s*$", a["hint"])
        for ex in (x.strip(" …") for x in m.group(1).split(",")) if m else []:
            ex = ex.replace("<product>", "Hexlon")
            seen += 1
            assert not rm.content_free([(0, ex)], keys, N13), (name, ex)
    assert seen >= 20
