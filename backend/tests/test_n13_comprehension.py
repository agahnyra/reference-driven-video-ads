"""Planning's n13_comprehension check: render QA's N-13 category_by and brand_by, checked at draft time from the same
source as render (qa.json naturalness.n13, qa.category_noun, qa._says). It is a recommendation (warning), never an
approval block."""
import pytest

from app.core.rules import load_settings
from app.p4_planning.rules import PlannedSlot, _Ctx, check_plan, comprehension_issues, text_windows
from app.p5_render.qa import category_noun
from tests.test_planning_e2e import _concept, _responder, av_video, library, queued  # noqa: F401

SEL = load_settings("selection")
TS = load_settings("text_styles")
N13 = load_settings("qa").get("naturalness")["n13"]


def _ps(i: int, text: str | None, length: float = 2.0) -> PlannedSlot:
    return PlannedSlot(index=i, sequence_index=i, role="hook" if i == 0 else "feature", clip_id=i + 1, shot_id=i + 1,
                       clip_start=0.0, clip_end=6.0, in_point=0.0, out_point=length, min_sec=1.0, max_sec=6.0,
                       role_score=4.0, tags={}, valence=None, dominant_emotion=None, on_screen_text=text)


def _comp(words=None, estimated=False, brand="Vexora", product="Vexora 360 Telefon Tutucu", kit=None):
    return {"category": category_noun(kit or {}, product, N13), "brand": brand, "words": words, "estimated": estimated}


def _rules(slots, comp):
    c = _Ctx(SEL, [])
    comprehension_issues(c, slots, text_windows(slots, None, TS, SEL), comp)
    return c.issues


def test_one_source_with_render_qa():
    assert SEL.get("n13_comprehension") == {"level": "warning", "label": "recommendation"}  # 1.79: never blocks
    assert (N13["category_by_sec"], N13["brand_by_sec"], N13["prefix_letters"], N13["name_tail_words"]) == \
        (3.0, 5.0, 5, 2)
    assert category_noun({}, "Vexora 360 Telefon Tutucu", N13) == {
        "phrase": "Telefon Tutucu", "source": "BRIEF.product_name, last 2 words"}
    kit = {"category_noun": "deckbuilder"}  # a game's brand kit names its genre
    assert category_noun(kit, "Hexlon", N13) == {"phrase": "deckbuilder", "source": "brand_kit.category_noun"}


def test_the_category_headline_must_start_by_3_s():
    spoken = [["Vexora", 0.4, 0.8]]
    # Turkish suffixes match by the first 5 letters (qa._says): "Telefonunu tutucuya" names the category
    assert _rules([_ps(0, "Telefonunu tutucuya tak"), _ps(1, None), _ps(2, "Yolda sabit")], _comp(spoken)) == []
    slots = [_ps(0, "Yola bak"), _ps(1, None, 1.0), _ps(2, "Telefon tutucu")]  # the category headline at 3.0 s
    assert _rules(slots, _comp(spoken)) == []
    slots[1].out_point = 1.05  # ... at 3.05 s: too late
    (iss,) = _rules(slots, _comp(spoken))
    assert iss.rule == "n13_category_by" and iss.level == "warning" and iss.slots == [0, 1]  # start by 3 s
    assert "'Telefon Tutucu'" in iss.message and "starts at 3.05 s" in iss.message
    slots[2].on_screen_text = "Yolda sabit"
    (iss,) = _rules(slots, _comp(spoken))
    assert "no headline names it" in iss.message


def test_the_brand_is_spoken_or_shown_by_5_s():
    slots = [_ps(0, "Telefon tutucu"), _ps(1, None), _ps(2, None, 3.0)]
    assert _rules(slots, _comp([["Vexora'yı", 4.9, 5.3]])) == []  # spoken by its first word, suffix and all
    (iss,) = _rules(slots, _comp([["Vexora", 5.2, 5.6]]))
    assert iss.rule == "n13_brand_by" and "spoken at 5.20 s" in iss.message and iss.slots == [0, 1, 2]
    (iss,) = _rules(slots, _comp(None))
    assert "neither" in iss.message
    slots[1].on_screen_text = "Vexora ile yolda"  # shown in a headline at 2.0 s
    assert _rules(slots, _comp(None)) == []


def test_without_a_category_or_brand_nothing_is_checked():
    slots = [_ps(0, "Yola bak"), _ps(1, None, 4.0)]
    assert _rules(slots, _comp(None, brand=None, product=None)) == []
    assert not [i for i in check_plan(slots, 6.0) if i.rule.startswith("n13_")]  # no comprehension input


def test_before_the_take_the_estimate_times_the_headline_on_its_word():
    """check_plan: with the narration estimate (estimated=True) the headline is timed on its estimated keyword like
    render does on the take (on-word start), so a category headline whose word comes late fails at draft."""
    from app.p4_planning.service import with_text_system

    spec = with_text_system({**TS.get("style_defaults"), "lang": "tr", "keep_case": []}, "production")
    slots = [_ps(0, None, 1.0), _ps(1, "Telefon tutucu", 3.0), _ps(2, None, 3.0)]
    words = [["Vexora", 0.3, 0.7], ["telefon", 3.4, 3.8], ["tutucu", 3.8, 4.2]]
    kw = {"text_spec": spec, "tcfg": TS}
    late = [i.rule for i in check_plan(slots, 7.0, comprehension=_comp(words, True), **kw) if i.rule.startswith("n13")]
    assert late == ["n13_category_by"]
    words[1:] = [["telefon", 1.2, 1.6], ["tutucu", 1.6, 2.0]]
    assert not [i for i in check_plan(slots, 7.0, comprehension=_comp(words, True), **kw) if i.rule.startswith("n13")]


@pytest.mark.n13
def test_recheck_of_a_built_plan_reads_the_brief_and_brand_kit(client, library, queued, db):  # noqa: F811
    """service.comprehension_of on a stored plan: category from the product-name tail,
    brand from BRIEF.brand_name; a headline naming both on the first slot clears both errors."""
    from app.core.llm import registry
    from app.core.llm.fake import FakeProvider
    from app.models import Plan
    from app.p4_planning import service as svc

    h, pid, brief_id, clips = library
    fake = FakeProvider({"plan_selection": _responder({"n": 0}), "plan_concept": _concept})
    registry.set_override(lambda task, fb: fake)
    try:
        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={"concept": "none"}).json()["plan_id"]
        svc.build_plan(db, db.get(Plan, plan_id))
    finally:
        registry.set_override(None)
    plan = db.get(Plan, plan_id)
    for _, s in svc.plan_slots(db, plan):
        s.on_screen_text = None
    rules = {i["rule"]: i["message"] for i in svc.recheck(db, plan) if i["rule"].startswith("n13_")}
    assert set(rules) == {"n13_category_by", "n13_brand_by"}
    assert "'Hexlon' (BRIEF.product_name, last 2 words)" in rules["n13_category_by"]
    assert "'Orba'" in rules["n13_brand_by"]
    levels = {i["level"] for i in svc.recheck(db, plan) if i["rule"].startswith("n13_")}
    assert levels == {"warning"}  # 1.79: a recommendation, never an approval block
    svc.plan_slots(db, plan)[0][1].on_screen_text = "Hexlon by Orba"
    assert not [i for i in svc.recheck(db, plan) if i["rule"].startswith("n13_")]


def test_the_goal_lives_in_the_instructions_not_in_a_keyword():
    """Comprehension is a planning goal in the plan_selection and narration instructions; neither asks for a forced
    category word."""
    from app.core.rules import load_instruction

    for name, version in (("plan_selection", "3.11"), ("audio_plan_voiceover", "3.5")):
        ins = load_instruction(name)
        assert tuple(map(int, ins.version.split("."))) >= tuple(map(int, version.split(".")))
        assert "3–5 s" in ins.text and "force" in ins.text and "recommendation only" in ins.text
