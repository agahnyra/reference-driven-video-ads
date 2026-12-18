"""Brief and project context (Ç-34) in the audio copy-writing calls: the voiceover script and the music
description. Empty context -> byte-identical prompts, no tag, no extra correction rounds (RQ2 freeze); filled
context -> the brief_context.md block and its tag (R8); numbers in voiceover lines that the context does not
support are fact-check warnings and go back in the correction rounds only when the block was sent (R9)."""
from types import SimpleNamespace as NS

from app.core.llm.fake import FakeProvider
from app.core.rules import load_instruction, load_settings
from app.models import Brief, Profile, Project
from app.p1_brief.context import context_block
from app.p4_planning.audio import music_prompt
from app.p4_planning.audio.script import SlotBrief, build_prompt, voiceover_fact_warnings, write_script
from tests.test_audio_e2e import _music_prompt_responder

TAG = f"brief_context.md@{load_instruction('brief_context').version}"
SLOTS = [SlotBrief(1, "hook", 4.0, "a hero charges", None, True), SlotBrief(2, "cta", 2.0, "logo", None, False)]
CTX = {"product_name": "Hexlon", "brand_name": "Orba", "goal": "conversion", "voiceover": {}, "cta_text": "Play now"}


def _brief(**kw):
    base = {"product_name": "Hexlon", "brand_name": "Orba", "purpose": None, "target_audience": None, "avoid": None,
            "cta_text": "Play now", "goal": "conversion", "profile_id": None, "project_id": 1}
    return NS(**(base | kw))


def _project(**kw):
    return NS(**({"description": None, "facts": None} | kw))


def _answer(line: str) -> dict:
    return {"lines": [{"slot": 1, "text": line}, {"slot": 2, "text": ""}], "music_query": "epic orchestral",
            "tempo_bpm": [100, 120], "sfx": []}


def _write(fake, brief_row, project):
    return write_script(fake, "SYSTEM", SLOTS, CTX, None, 4000, load_settings("llm").get("max_correction_rounds"),
                        brief_row=brief_row, project=project)


def _base_prompt() -> str:
    vo = load_settings("audio").get("voiceover")
    return build_prompt(SLOTS, CTX, None, vo["words_per_second_max"], vo["lead_in_sec"])


# ----------------------------------------------------------------------------- voiceover script
def test_voiceover_empty_context_keeps_prompt_and_rounds():
    """RQ2 freeze: no user text -> the prompt is the old prompt byte for byte, no tag, and an unsupported number
    does not cause an extra round (it stays a warning)."""
    fake = FakeProvider({"audio_plan": [_answer("Join 50 heroes")]})
    res = _write(fake, _brief(purpose="  "), _project(facts=["", " "]))
    assert len(fake.calls) == 1 and res.rounds == 0 and res.errors == []
    assert fake.calls[0]["parts"][0].text.encode() == _base_prompt().encode()
    assert res.brief_context is None
    assert [(w["rule"], w["token"], w["slot"]) for w in res.fact_warnings] == [("fact_check", "50", 1)]
    # the call without any brief row (older callers) builds the same prompt
    legacy = FakeProvider({"audio_plan": [_answer("Join the heroes")]})
    write_script(legacy, "SYSTEM", SLOTS, CTX, None, 4000, 2)
    assert legacy.calls[0]["parts"][0].text == fake.calls[0]["parts"][0].text


def test_voiceover_filled_context_appends_block_and_corrects_invented_number():
    brief = _brief(purpose="Grow the player base", target_audience="Strategy fans")
    project = _project(facts=["Over 10,000 players"])
    fake = FakeProvider({"audio_plan": [_answer("Join 50 heroes"), _answer("Join 10,000 heroes")]})
    res = _write(fake, brief, project)
    block, tag = context_block(brief, project)
    assert tag == TAG and res.brief_context == TAG
    assert fake.calls[0]["parts"][0].text == f"{_base_prompt()}\n\n{block}"
    # the invented number went back in the correction loop; the fixed line uses the verified fact
    assert len(fake.calls) == 2 and res.rounds == 1 and res.fact_warnings == []
    fix = fake.calls[1]["history"][-1][1]
    assert "'50' is not in the brief or the verified product facts" in fix


def test_voiceover_invented_number_left_after_rounds_is_a_warning():
    rounds = load_settings("llm").get("max_correction_rounds")
    fake = FakeProvider({"audio_plan": [_answer("Rated 1 of 99 games")]})
    res = _write(fake, _brief(purpose="Grow the player base"), _project(facts=["2-4 players"]))
    assert len(fake.calls) == rounds + 1 and res.errors == []  # never a blocking error
    w = res.fact_warnings
    assert [x["token"] for x in w] == ["1", "99"]
    assert {(x["rule"], x["level"], x["check"]) for x in w} == {("fact_check", "warning", "unsupported_number")}
    assert w[0]["source"] and w[0]["ref"] == "F1b §4 fact_check" and w[0]["message"].startswith("voiceover slot 1:")


def test_voiceover_fact_warnings_sources():
    brief, project = _brief(product_name="Hexlon 2", cta_text="Play season 3", avoid="Never say 99"), _project(
        description="A strategy game for 2-4 players.")
    lines = [{"slot": 1, "text": "Hexlon 2: battles for 2-4 players, season 3"}, {"slot": 2, "text": ""},
             {"slot": 3, "text": "99 maps"}]
    assert [(w["slot"], w["token"]) for w in voiceover_fact_warnings(lines, brief, project)] == [(3, "99")]
    assert voiceover_fact_warnings([], brief, project) == []


# ----------------------------------------------------------------------------- music description
class _DB:
    def __init__(self, brief, project):
        self.rows = {Brief: brief, Project: project, Profile: None}

    def get(self, model, _id):
        return self.rows[model]


def _music(monkeypatch, brief, project):
    fake = FakeProvider({"music_prompt": _music_prompt_responder})
    monkeypatch.setattr("app.core.llm.router.run_task",
                        lambda task, attempt, combine=None, project_id=None:
                        NS(result=attempt(fake, {}), trace=lambda: {"provider": "fake"}))
    from app.p4_planning.audio.service import write_music_prompt

    secs = [music_prompt.Section("intro", 0.0, 3.0, ["hook"]), music_prompt.Section("peak", 3.0, 10.0, ["climax"])]
    tg = {"sections": secs, "bpm": 120.0, "duration": 10.0, "timeline": []}
    plan = NS(plan_id=1, brief_id=1, plan_meta={"story": "A hero rises", "style": {"profile": "punchy"}})
    answer, trace = write_music_prompt(_DB(brief, project), plan, tg)
    base = music_prompt.build_prompt({k: getattr(brief, k) for k in ("product_name", "brand_name", "goal",
                                                                      "cta_text")},
                                     secs, 120.0, 10.0, {"story": "A hero rises", "slots": []}, None, "punchy")
    return fake.calls[0]["parts"][0].text, base, trace, answer


def test_music_prompt_empty_context_is_byte_identical(monkeypatch):
    text, base, trace, answer = _music(monkeypatch, _brief(), _project())
    assert text.encode() == base.encode() and trace["brief_context"] is None
    assert [s["name"] for s in answer["sections"]] == ["intro", "peak"]


def test_music_prompt_filled_context_appends_block_and_tag(monkeypatch):
    brief = _brief(purpose="Show the calm co-op mode", target_audience="Families", avoid="Aggressive tone")
    project = _project(description="A cosy hex-tile strategy game.")
    text, base, trace, _ = _music(monkeypatch, brief, project)
    block, tag = context_block(brief, project)
    assert text == f"{base}\n\n{block}" and "- Must not say or show: Aggressive tone" in text
    assert trace["brief_context"] == tag == TAG and trace["instruction"].startswith("music_prompt")
