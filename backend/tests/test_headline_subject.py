"""G7 headline subject (N-9, selection.json headline_subject): the model
observes per headline slot whether its window shows the keyword (yes / no / unclear); code turns no into an error
sent back to the selection rounds."""
from types import SimpleNamespace

from app.core.rules import load_instruction, load_settings
from app.p4_planning import headline_subject as hs
from app.p4_planning.rules import PlannedSlot

SEL = load_settings("selection")
CFG = SEL.get("headline_subject")
HR = SEL.get("headline_rules")


def _ps(i, text, role="feature", start=10.0, end=11.2, clip=None):
    return PlannedSlot(index=i, sequence_index=i, role=role, clip_id=clip or 400 + i, shot_id=i, clip_start=start,
                       clip_end=end + 1, in_point=start, out_point=end, min_sec=1.0, max_sec=2.0, role_score=4.0,
                       on_screen_text=text, media_id=51, description=f"clip {i}")


def test_keywords_and_items():
    assert hs.keyword_of("Birinci: yapışkan taban", HR) == "yapışkan taban"
    assert hs.keyword_of("  360° döner! ", HR) == "360° döner" and hs.keyword_of(None, HR) == ""
    plan = [_ps(0, "Yapışkan taban", "hook"), _ps(1, None), _ps(2, "360° döner"), _ps(3, "Hemen sipariş ver",
                                                                                     "closing")]
    assert [(it.slot, it.keyword) for it in hs.items_of(plan, CFG, HR)] == [(0, "Yapışkan taban"), (2, "360° döner")]
    assert hs.frame_times(10.0, 11.2, 3) == [10.2, 10.6, 11.0]


def test_the_instruction_observes_only():
    ins = load_instruction(hs.TASK)
    low = " ".join(ins.text.lower().split())
    assert ins.version == "1.0" and "you are an observer, not a judge" in low and "never give scores" in low


def test_answers_are_validated():
    items = hs.items_of([_ps(0, "Yapışkan taban"), _ps(1, "360° döner")], CFG, HR)
    ok = {"slots": [{"index": 0, "answer": "yes", "at_sec": [0.4], "reason": "the pad is peeled"},
                    {"index": 1, "answer": "unclear", "at_sec": [], "reason": "the holder is out of frame"}]}
    assert hs.validate(ok, items, CFG) == []
    bad = {"slots": [{"index": 0, "answer": "no", "at_sec": [3.0], "reason": ""},
                     {"index": 0, "answer": "yes", "at_sec": [], "reason": "x"}]}
    errs = hs.validate(bad, items, CFG)
    assert any("answered 2 times" in e for e in errs) and any("slot 1: missing" in e for e in errs)
    assert any("outside the part" in e for e in errs) and any("short reason" in e for e in errs)
    assert any("give the second" in e for e in errs)


def test_a_no_is_an_error_for_the_selection_rounds(monkeypatch):
    from app.core.llm import router

    calls = []

    def fake_run(task, attempt, project_id=None):
        calls.append(task)
        data = {"slots": [{"index": 0, "answer": "no", "at_sec": [0.5], "reason": "the phone is on the dashboard"},
                          {"index": 1, "answer": "yes", "at_sec": [0.2], "reason": "the holder turns"}]}
        return SimpleNamespace(result=(data, [], 0, "fake-model"))

    monkeypatch.setattr(router, "run_task", fake_run)
    monkeypatch.setattr(hs.SubjectCheck, "parts", lambda self, items: [])
    chk = hs.SubjectCheck(None, 4, HR)
    plan = [_ps(0, "Yapışkan taban"), _ps(1, "360° döner"), _ps(2, "Hemen sipariş ver", "closing")]
    got = chk(plan)
    assert [(i.rule, i.level, i.slots) for i in got] == [("headline_subject", "advisory_retry", [0])]
    assert "does not show 'Yapışkan taban'" in got[0].message and "the phone is on the dashboard" in got[0].message
    assert calls == [CFG["route_task"]]
    assert chk(plan) and calls == [CFG["route_task"]]  # the same windows are not asked again
    rec = chk.record(plan, [11, 12, 13])
    assert set(rec["slots"]) == {"11", "12"} and rec["slots"]["11"]["at_sec"] == [10.5]
    assert rec["slots"]["11"]["instruction"] == f"{hs.TASK}@1.0" and rec["slots"]["11"]["model_version"] == "fake-model"


def test_a_failed_observation_adds_nothing(monkeypatch):
    from app.core.llm import router

    def boom(task, attempt, project_id=None):
        raise router.NoProviderAvailable("all providers down")

    monkeypatch.setattr(router, "run_task", boom)
    monkeypatch.setattr(hs.SubjectCheck, "parts", lambda self, items: [])
    chk = hs.SubjectCheck(None, 4, HR)
    assert chk([_ps(0, "Yapışkan taban")]) == [] and chk.failed
