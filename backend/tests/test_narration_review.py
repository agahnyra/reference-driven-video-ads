"""N-11 listening observation (app.p3_analysis.narration_review): schema, answer checks, the code verdict and the
model call through the router with fake providers; no network."""
import jsonschema
import pytest

from app.core.llm import registry
from app.core.llm.base import AudioPart, VideoPart
from app.core.llm.fake import FakeGemini, FakeProvider
from app.core.rules import load_settings
from app.p3_analysis import narration_review as nr

ROBOTIC = {"narration_flow": "separate_fragments", "voice_accent": "foreign_accent", "delivery": "monotone_robotic",
           "tone_variation": "no_monotone", "delivery_fits_line": "no", "unnatural_pauses": "many", "sfx_audible": "no",
           "music_level_jumps_during_speech": "yes",
           "speech_intelligible_over_music": "yes", "voice_text_compete": "no"}
NATURAL = {"narration_flow": "one_continuous_read", "voice_accent": "native", "delivery": "natural_conversational",
           "tone_variation": "yes", "delivery_fits_line": "yes", "unnatural_pauses": "none", "sfx_audible": "yes",
           "music_level_jumps_during_speech": "no",
           "speech_intelligible_over_music": "yes", "voice_text_compete": "no"}
SILENT = {q: "no_narration" for q in NATURAL} | {"sfx_audible": "no"}


def answer(ans: dict, at: float = 1.0) -> dict:
    return {"answers": dict(ans), "rationales": {q: {"text": "heard it", "at_sec": at} for q in ans}}


def test_questions_match_the_instruction_and_the_schema_accepts_a_full_answer():
    text = nr.load_instruction(nr.TASK).text
    for q, opts in nr.questions().items():
        assert f"`{q}`" in text, q
        assert all(f"`{o}`" in text for o in opts), q
    jsonschema.validate(answer(NATURAL), nr.review_schema())
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(answer(NATURAL | {"delivery": "good"}), nr.review_schema())


def test_answers_are_checked_for_time_and_no_narration_consistency():
    assert nr.validate_review(answer(NATURAL), 20.0) == []
    assert nr.validate_review(answer(SILENT), 20.0) == []
    errs = nr.validate_review(answer(NATURAL, at=31.0), 20.0)
    assert errs and all("outside the video" in e for e in errs)
    mixed = nr.validate_review(answer(NATURAL | {"delivery": "no_narration"}), 20.0)
    assert mixed == ["answers.delivery must be 'no_narration' exactly when answers.narration_flow is 'no_narration'"]
    assert len(nr.validate_review(answer(SILENT | {"voice_accent": "native"}), 20.0)) == 1


def test_verdict_fails_every_robotic_sign_and_passes_a_natural_read():
    bad = nr.verdict(ROBOTIC, {"voiceover", "music", "sfx"})
    assert bad["pass"] is False
    assert set(bad["failed"]) == {"narration_flow", "voice_accent", "delivery", "tone_variation", "delivery_fits_line",
                                  "unnatural_pauses", "music_level_jumps_during_speech", "sfx_audible"}
    good = nr.verdict(NATURAL, {"voiceover", "music", "sfx"})
    assert good["pass"] is True and good["failed"] == [] and good["warnings"] == []
    some = nr.verdict(NATURAL | {"unnatural_pauses": "some"}, {"voiceover"})
    assert some["pass"] is True and some["warnings"] == ["unnatural_pauses=some"]


def test_a_monotone_partly_varied_or_meaning_deaf_read_fails():
    flat = nr.verdict(NATURAL | {"tone_variation": "no_monotone"}, {"voiceover"})
    assert flat["pass"] is False and flat["failed"] == ["tone_variation"]
    deaf = nr.verdict(NATURAL | {"delivery_fits_line": "no"}, {"voiceover"})
    assert deaf["failed"] == ["delivery_fits_line"]
    part = nr.verdict(NATURAL | {"tone_variation": "partly", "delivery_fits_line": "partly"}, {"voiceover"})
    assert part["pass"] is False and part["failed"] == ["tone_variation", "delivery_fits_line"]  # calm = monotone


def test_a_sound_file_answers_no_picture_and_it_is_not_judged():
    sample = NATURAL | {"voice_text_compete": "no_picture"}
    assert nr.validate_review(answer(sample), 20.0, picture=False) == []
    assert len(nr.validate_review(answer(NATURAL), 20.0, picture=False)) == 1  # no picture, but answered no
    assert len(nr.validate_review(answer(sample), 20.0, picture=True)) == 1
    silent = SILENT | {"voice_text_compete": "no_picture"}
    assert nr.validate_review(answer(silent), 20.0, picture=False) == []
    v = nr.verdict(sample, set())
    assert v["pass"] is True and v["parts"]["voice_text_compete"]["pass"] is None


def test_planned_but_not_heard_fails_and_unplanned_silence_is_not_applicable():
    no_sfx = NATURAL | {"sfx_audible": "no"}
    assert nr.verdict(no_sfx, {"voiceover", "sfx"})["failed"] == ["sfx_audible"]
    unplanned = nr.verdict(no_sfx, {"voiceover"})
    assert unplanned["pass"] is True and unplanned["parts"]["sfx_audible"]["pass"] is None
    assert nr.verdict(SILENT, {"voiceover"})["failed"] == ["narration_flow"]  # narration planned, none heard
    assert nr.verdict(SILENT, {"music"})["pass"] is True  # a music-only ad has nothing to judge here
    assert nr.verdict(None, set())["pass"] is None


def test_planned_audio_reads_the_edit_report_items():
    rep = {"audio": {"items": [{"type": "music"}, {"type": "voiceover"}, {"type": "voiceover"}]}}
    assert nr.planned_audio(rep) == {"music", "voiceover"}
    assert nr.planned_audio({}) == set()


@pytest.fixture
def video(tmp_path):
    p = tmp_path / "video.mp4"
    p.write_bytes(b"\0" * 1024)
    return p


def test_listen_sends_the_video_with_sound_and_corrects_once(video):
    calls = [answer(NATURAL | {"delivery": "no_narration"}), answer(NATURAL)]
    fake = FakeGemini({nr.TASK: calls})
    registry.set_factory(lambda cfg: fake)
    try:
        res = nr.listen(video, 20.0, {"code": "tr", "prompt_name": "Turkish"})
    finally:
        registry.set_factory(None)
    assert res["answers"] == NATURAL and res["member"]["correction_rounds"] == 1
    first = fake.calls[0]
    assert first["task"] == nr.TASK and isinstance(first["parts"][0], VideoPart)
    assert first["parts"][0].path == video  # the rendered file itself (under the size limit), with its sound
    assert "Turkish" in first["parts"][1].text
    assert len(fake.calls[1]["history"]) == 1
    assert res["versions"]["instruction"] == nr.load_instruction(nr.TASK).tag
    assert res["versions"][nr.SETTINGS] == load_settings(nr.SETTINGS).version


def test_a_sound_file_is_sent_as_audio(tmp_path):
    mp3 = tmp_path / "sample.mp3"
    mp3.write_bytes(b"\0" * 512)
    fake = FakeGemini({nr.TASK: [answer(NATURAL | {"voice_text_compete": "no_picture"})]})
    registry.set_factory(lambda cfg: fake)
    try:
        res = nr.listen(mp3, 20.0, {"code": "tr", "prompt_name": "Turkish"})
    finally:
        registry.set_factory(None)
    assert isinstance(fake.calls[0]["parts"][0], AudioPart) and res["member"]["input_mode"] == "audio"
    assert "no picture" in fake.calls[0]["parts"][1].text


def test_a_provider_that_cannot_hear_is_skipped(video):
    deaf = FakeProvider({nr.TASK: [answer(NATURAL)]}, name="gemini", audio=False)
    registry.set_factory(lambda cfg: deaf)
    try:
        with pytest.raises(Exception) as e:
            nr.listen(video, 20.0, {"code": "en", "prompt_name": "English"})
    finally:
        registry.set_factory(None)
    assert deaf.calls == [] and "NoProviderAvailable" in type(e.value).__name__


def test_the_task_is_pinned_to_a_listening_model():
    spec = load_settings("llm").get(nr.TASK)
    assert spec["chain"] == ["gemini"] and {"video", "audio"} <= set(spec["needs"])
    assert spec["providers"]["gemini"]["model"] == "gemini-4-hydrogen"
    est = nr.estimate_usd(20.0)
    assert est is not None and 0 < est < 0.1


def test_the_all_pass_rule_needs_every_call_to_pass():
    good, bad = nr.verdict(NATURAL, {"voiceover"}), nr.verdict(NATURAL | {"narration_flow": "separate_fragments"},
                                                                 {"voiceover"})
    both = nr.combine_calls([good, good])
    assert both["pass"] is True and both["call_passes"] == [True, True]
    split = nr.combine_calls([good, bad])  # opposite verdicts on near-identical audio
    assert split["pass"] is False and split["failed"] == ["narration_flow"]
    assert split["parts"]["narration_flow"]["answers"] == ["one_continuous_read", "separate_fragments"]
    assert nr.combine_calls([good, nr.verdict(None, set())])["pass"] is None
    with pytest.raises(ValueError):
        nr.combine_calls([good], "any_pass")


def test_the_delivery_gate_is_a_majority_of_five():
    """The same file can get opposite answers across calls, so each question is decided by the majority of its
    per-call pass values; N-11 passes when no question fails and >= 3 of 5 calls pass. A robotic read still fails;
    one call that cannot hear leaves N-11 not observed."""
    gate = load_settings(nr.SETTINGS).get("gate")
    assert gate == {"repeats": 5, "rule": "majority", "min_call_passes": 3, "min_answer_votes": 3}
    v = lambda a: nr.verdict(a, {"voiceover"})  # noqa: E731
    frag, partly = NATURAL | {"narration_flow": "separate_fragments"}, NATURAL | {"tone_variation": "partly"}
    some = NATURAL | {"unnatural_pauses": "some"}
    ok = nr.combine_calls([v(NATURAL), v(frag), v(NATURAL), v(partly), v(NATURAL)], "majority", gate)
    assert ok["pass"] is True and ok["call_passes"] == [True, False, True, False, True]
    nf = ok["parts"]["narration_flow"]
    assert nf["pass"] is True and nf["answer"] == "one_continuous_read" and nf["votes"] == 4 and len(nf["answers"]) == 5
    # two passing answers count together (majority over the pass value, not the raw answer)
    mixed = nr.combine_calls([v(NATURAL), v(some), v(NATURAL), v(some), v(NATURAL | {"unnatural_pauses": "many"})],
                             "majority", gate)
    up = mixed["parts"]["unnatural_pauses"]
    assert mixed["pass"] is True and up["pass"] is True and up["answer"] is None and up["votes"] == 2
    bad = nr.combine_calls([v(frag), v(frag), v(frag), v(NATURAL), v(NATURAL)], "majority", gate)
    assert bad["pass"] is False and bad["failed"] == ["narration_flow"]
    rob = nr.combine_calls([v(ROBOTIC)] * 4 + [v(NATURAL)], "majority", gate)
    assert rob["pass"] is False and {"narration_flow", "delivery", "voice_accent"} <= set(rob["failed"])
    # every question passes by majority but only 2 calls pass as a whole: N-11 fails
    spread = [v(frag), v(partly), v(NATURAL | {"delivery_fits_line": "partly"}), v(NATURAL), v(NATURAL)]
    assert nr.combine_calls(spread, "majority", gate)["pass"] is False
    assert nr.combine_calls([v(NATURAL)] * 4 + [nr.verdict(None, set())], "majority", gate)["pass"] is None


def test_n11_check_rejudges_every_stored_call_and_needs_the_gate_count(monkeypatch):
    tag = nr.load_instruction(nr.TASK).tag
    call = lambda a: {"answers": a, "rationales": answer(a)["rationales"]}  # noqa: E731
    rev = {"versions": {"instruction": tag}, "model_version": "m", "planned_audio": ["voiceover"],
           "rationales": answer(NATURAL)["rationales"], "gate": load_settings(nr.SETTINGS).get("gate"),
           "calls": [call(NATURAL)] + [call(NATURAL | {"tone_variation": "partly"})] * 3 + [call(NATURAL)]}
    monkeypatch.setattr(nr, "read_review", lambda c: rev)
    chk = nr.n11_check(object())
    assert chk["pass"] is False and chk["failed"] == ["tone_variation"] and chk["observed_by"]["calls"] == 5
    assert chk["parts"]["tone_variation"]["answer"] == "partly" and chk["parts"]["tone_variation"]["votes"] == 3
    rev["calls"] = rev["calls"][:2]  # a two-call review (before the majority gate) is not current: listen again
    assert nr.current(rev) is False and nr.n11_check(object())["pass"] is None
