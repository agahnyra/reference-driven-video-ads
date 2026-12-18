"""The post-take headline fit (selection.json post_take_fit). Golden cases are headlines that were shortened by hand;
the search is pure, edits headlines only, and writes nothing unless the gate ends clean."""
from dataclasses import dataclass

import pytest

from app.core.rules import load_settings
from app.p4_planning import post_take as pt
from tests.test_planning_e2e import _concept, _responder, av_video, library, queued  # noqa: F401  (fixtures)

CFG = load_settings("selection").get("post_take_fit")
STOP = {w.lower() for w in load_settings("selection").get("script_copy")["stopwords"]["en"]} | {"the", "your", "you"}


@pytest.mark.parametrize("headline, lang, first", [
    ("Panele bastır", "tr", "Bastır"),  # Turkish keeps its last word, the verb
    ("Stay or exit?", "en", "Stay or exit"),  # the closing mark goes first
    ("Telefon tutucu 360°", "tr", "Telefon tutucu"),  # a run ends on a content word
    ("Lightning strikes", "en", "Lightning"),  # English keeps its first word
])
def test_a_shorter_headline_keeps_the_most_of_it_and_its_head_word(headline, lang, first):
    assert pt.shorter(headline, lang, STOP)[0] == first


def test_one_word_alone_is_only_the_head_word():
    assert pt.shorter("Open new ground", "en", STOP) == ["Open"]  # never 'Ground'
    assert "Panele" not in pt.shorter("Panele bastır", "tr", set())


def test_a_fill_is_the_voices_words_inside_one_clause_without_a_joining_word():
    runs = pt.spoken_runs("Choose a traveler and play your cards to find your path, then build roads.", "en", STOP,
                          CFG)
    assert "Play your cards" in runs and "Build roads" in runs
    assert not [r for r in runs if " and " in f" {r.lower()} " or len(r.split()) < CFG["fill_min_words"]]
    assert "Path then build" not in runs and "Find your path" in runs  # no run crosses the comma


@dataclass(frozen=True)
class S:
    on_screen_text: str | None


@dataclass
class Iss:
    rule: str
    slots: list
    level: str = "error"


def _check(limit: int):
    """Fake rule check: a headline longer than ``limit`` characters cannot be read (text_reading_time)."""
    return lambda ps: [Iss("text_reading_time", [k]) for k, p in enumerate(ps)
                       if p.on_screen_text and len(p.on_screen_text) > limit]


def test_the_search_fixes_with_the_least_change_and_only_where_a_sentence_starts():
    planned = [S("Telefon tutucu 360°"), S(None), S("Panele bastır")]
    anchors = {0: "Vexora telefon tutucunun tabanı döner", 2: "Panele iyice bastır"}
    issues, edits = pt.search(planned, _check(14), anchors, "tr", lambda t, k: True, set(), CFG)
    assert edits == {0: "Telefon tutucu"} and issues == []  # 'Panele bastır' (13) already reads


def test_the_search_stops_on_an_error_it_may_not_fix():
    planned = [S("Telefon tutucu 360°")]
    check = lambda ps: _check(14)(ps) + [Iss("closing_action", [0])]  # noqa: E731
    issues, edits = pt.search(planned, check, {0: "telefon tutucu"}, "tr", lambda t, k: True, set(), CFG)
    assert edits == {} and {i.rule for i in issues} == {"text_reading_time", "closing_action"}


def test_a_headline_that_does_not_say_its_keyword_is_never_used():
    planned = [S("Telefon tutucu 360°")]
    issues, edits = pt.search(planned, _check(14), {0: "x"}, "tr", lambda t, k: False, set(), CFG)
    assert edits == {0: None} and issues == []  # only 'no headline' is left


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


def test_without_a_current_take_nothing_is_written(client, library, queued, db):  # noqa: F811
    plan = _built(client, library, db)
    log = len(plan.plan_meta.get("change_log", []))
    r = pt.post_take_fit(db, plan, None, "post-take fit (P7)")
    assert r["applied"] is False and r["fixed"] == [] and r["residual"] == ["no current take of the stored script"]
    assert len(plan.plan_meta.get("change_log", [])) == log


def test_the_fingerprint_follows_the_headlines_with_the_script_unchanged(client, library, queued, db):  # noqa: F811
    from app.models import Brief
    from app.p4_planning import narration as nar

    plan = _built(client, library, db)
    db.get(Brief, plan.brief_id).voiceover = {"lang": "en"}
    sents = [{"text": "Grow your village.", "anchor": None}]
    plan.plan_meta = {**plan.plan_meta, "voiceover": {"mode": nar.MODE, "storyboard": "old", "sentences": sents}}
    db.commit()
    fp = pt.refresh_fingerprint(db, plan, None, "post-take fit (P7)")
    db.refresh(plan)
    v = plan.plan_meta["voiceover"]
    assert v["storyboard"] == fp != "old" and v["sentences"] == sents
    log = plan.plan_meta["change_log"][-1]
    assert log["action"] == "narration_fingerprint_refreshed" and log["before"] == "old" and log["after"] == fp
    assert pt.refresh_fingerprint(db, plan, None, "again") == fp
    db.refresh(plan)
    assert plan.plan_meta["change_log"][-1] == log  # unchanged: not logged again
