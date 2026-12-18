"""A concept (templates.json) may name the roles its narrator speaks on
(voiceover_roles), the roles whose source audio plays (source_audio_roles: never a voiceover line) and the
music's role (music: lead | bed)."""
from types import SimpleNamespace as NS

import pytest

from app.core.rules import load_settings
from app.p4_planning.audio import service as svc

BRIEF = NS(voiceover={"lang": "en"}, language="en")


def _story(concept):
    return svc.voiceover_story(NS(plan_meta={"concept": {"concept": concept}}), BRIEF)


def test_concept_fields_reach_the_story():
    lib = load_settings("templates").get("concepts")
    hype = _story("hype_montage")
    assert hype["voiceover_roles"] == lib["hype_montage"]["voiceover_roles"] and hype["music"] == "lead"
    tm = _story("testimonial")
    assert tm["source_audio_roles"] == lib["testimonial"]["source_audio_roles"] and tm["music"] == "bed"
    ch = _story("challenge")
    assert ch["voiceover_roles"] is None and ch["source_audio_roles"] == [] and ch["music"] == "bed"


def test_voiced_roles_follow_the_concept():
    base = set(load_settings("audio").get("voiceover_roles"))
    assert svc.voiced_roles_of(None) == base
    assert svc.voiced_roles_of({"beats": {"establishing": "x"}}) == base | {"establishing"}
    assert svc.voiced_roles_of({"beats": {"usage": "x"}, "voiceover_roles": ["hook", "closing"]}) == {"hook",
                                                                                                       "closing"}
    # the speaker's own voice plays on the source-audio roles: never a line there
    assert svc.voiced_roles_of({"beats": {}, "voiceover_roles": ["hook", "climax", "closing"],
                                "source_audio_roles": ["hook", "usage"]}) == {"climax", "closing"}
    assert svc.voiced_roles_of({"beats": {"hook": "x"}, "source_audio_roles": ["hook"]}) == base - {"hook"}
    assert svc.voiced_roles_of(_story("hype_montage")) == {"hook", "closing"}


def test_music_role_sets_the_bed_mix():
    roles = load_settings("audio").get("music_roles")
    lead = svc.music_role(NS(plan_meta={"concept": {"concept": "hype_montage"}}))
    assert lead == {"role": "lead", **roles["lead"]}
    assert lead["bed_lufs"] > roles["bed"]["bed_lufs"] and lead["music_depth_db"] > roles["bed"]["music_depth_db"]
    assert roles["bed"]["bed_lufs"] == load_settings("audio").get("music_edit")["bed_lufs"]
    assert roles["bed"]["music_depth_db"] == load_settings("audio").get("ducking")["music_depth_db"]
    for meta in ({"concept": {"concept": "challenge"}}, {}, None):
        assert svc.music_role(NS(plan_meta=meta))["role"] == "bed"


def test_prepare_bed_takes_the_roles_loudness(tmp_path):
    import subprocess

    from app.p4_planning.audio.music_edit import MusicEdit, Segment, prepare_bed
    from app.p5_render.ffmpeg import measure_loudness

    src = tmp_path / "t.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=d=8:c=pink:a=0.3", "-ac", "2",
                    str(src)], check=True)
    ed = MusicEdit(6.0, 0.0, [Segment(0.0, 6.0, 0.0)], 0.1, 0.5, 0.0, None, None)
    a = prepare_bed(src, ed, tmp_path / "bed.wav")
    b = prepare_bed(src, ed, tmp_path / "lead.wav", bed_lufs=-15.0)
    assert b["bed_lufs"] == -15.0 and b["gain_db"] - a["gain_db"] == pytest.approx(3.0, abs=0.05)
    la = measure_loudness(tmp_path / "bed.wav")["integrated_lufs"]
    lb = measure_loudness(tmp_path / "lead.wav")["integrated_lufs"]
    assert lb - la == pytest.approx(3.0, abs=0.5)


class _DB:
    def __init__(self, conv):
        self.objs = {"Brief": NS(project_id=4, voiceover={"lang": "tr"}, language="tr"),
                     "Project": NS(category=NS(conversion_type=conv) if conv else None)}

    def get(self, model, _id):
        return self.objs.get(model.__name__)


def test_original_sound_follows_the_conversion_type():
    """A phone-filmed product's own sound (car and room noise) is not mixed; a game's own
    sound stays; the testimonial speaker's roles always keep theirs."""
    rule = load_settings("audio").get("original_sound")
    plan = NS(brief_id=1, plan_meta={"concept": {"concept": "challenge"}})
    assert svc.original_sound(_DB("purchase"), plan)["mode"] == rule["by_conversion"]["purchase"] == "mute"
    assert svc.original_sound(_DB("install"), plan)["mode"] == "keep"
    assert svc.original_sound(_DB(None), plan)["mode"] == rule["default"]
    tm = svc.original_sound(_DB("purchase"), NS(brief_id=1, plan_meta={"concept": {"concept": "testimonial"}}))
    lib = load_settings("templates").get("concepts")
    assert tm["keep_roles"] == sorted(lib["testimonial"]["source_audio_roles"]) and "kept on" in tm["reason"]


def test_source_speech_windows_on_the_output_timeline(monkeypatch):
    """The speaker's sentences (seconds from the clip start) on a source-audio slot, mapped
    through the slot's in-point and clamped to the slot; a slot whose clip has no speech, or whose role is
    narrated, gives none."""
    clips = {7: NS(clip_id=7, start_time=10.0, analysis_meta={"speech": {"has_speech": True, "sentences": [
                 {"start": 0.5, "end": 2.0, "text": "Bunu her gün kullanıyorum."},
                 {"start": 2.4, "end": 6.0, "text": "Telefon hiç düşmüyor."}]}}),
             8: NS(clip_id=8, start_time=0.0, analysis_meta={"speech": {"has_speech": False, "sentences": [
                 {"start": 0.0, "end": 1.0, "text": "x"}]}})}
    tl = [{"number": 1, "role": "hook", "start": 0.0, "length": 3.0, "slot": NS(clip_id=7, in_point=10.0)},
          {"number": 2, "role": "usage", "start": 3.0, "length": 2.0, "slot": NS(clip_id=8, in_point=0.0)},
          {"number": 3, "role": "climax", "start": 5.0, "length": 2.0, "slot": NS(clip_id=7, in_point=12.0)}]

    class DB:
        def get(self, model, k):
            return clips.get(k)

    monkeypatch.setattr(svc, "_timeline", lambda db, plan: tl)
    w = svc.source_speech(DB(), NS(), ["hook", "usage"])
    assert [(x["slot"], x["start"], x["end"]) for x in w] == [(1, 0.5, 2.0), (1, 2.4, 3.0)]
    assert w[0]["text"] == "Bunu her gün kullanıyorum." and w[0]["clip_id"] == 7
    assert svc.source_speech(DB(), NS(), []) == []
    climax = svc.source_speech(DB(), NS(), ["climax"])
    assert [(x["slot"], x["start"], x["end"], x["text"]) for x in climax] == [(3, 5.4, 7.0, "Telefon hiç düşmüyor.")]
    # a clip analysed before sentence words: the sentence's time spread over its words, cut at the slot end
    assert climax[0]["lang"] is None and climax[0]["words"] == [["Telefon", 5.4, 6.6]]   # "hiç" centres past 7.0


def test_source_words_and_language(monkeypatch):
    """The speaker's word times on the output timeline join the subtitles;
    a long enough sentence in another language than the brief's is reported, a short one is not judged."""
    clips = {7: NS(clip_id=7, start_time=10.0, analysis_meta={"speech": {"has_speech": True, "sentences": [
        {"start": 0.5, "end": 2.0, "text": "Bunu her gün kullanıyorum.", "lang": "tr",
         "words": [["Bunu", 0.5, 0.8], ["her", 0.8, 1.0], ["gün", 1.0, 1.3], ["kullanıyorum.", 1.3, 2.0]]},
        {"start": 2.2, "end": 2.9, "text": "Harika.", "lang": "cs", "words": [["Harika.", 2.2, 2.9]]},
        {"start": 3.0, "end": 5.0, "text": "I love it.", "lang": "en",
         "words": [["I", 3.0, 3.2], ["love", 3.2, 3.8], ["it.", 3.8, 5.0]]}]}})}
    tl = [{"number": 1, "role": "hook", "start": 1.0, "length": 5.0, "slot": NS(clip_id=7, in_point=10.0)}]

    class DB:
        def get(self, model, k):
            return clips.get(k)

    monkeypatch.setattr(svc, "_timeline", lambda db, plan: tl)
    w = svc.source_speech(DB(), NS(), ["hook"])
    assert w[0]["words"][0] == ["Bunu", 1.5, 1.8] and w[0]["lang"] == "tr"
    assert w[2]["words"] == [["I", 4.0, 4.2], ["love", 4.2, 4.8], ["it.", 4.8, 6.0]]
    warn = svc.source_speech_language(w, "tr")
    assert [(x["slot"], x["lang"], x["expected"]) for x in warn] == [(1, "en", "tr")]   # "cs" 0.7 s: not judged
    assert svc.source_speech_language(w, None) == []


def test_plan_level_voiceover_roles_override_the_concept():
    """A 6 s bumper narrates only its closing (the spoken CTA), whatever its concept; the concept's
    source-audio roles and music role stay; without the plan key the concept decides as before."""
    def story(concept, **pc):
        return svc.voiceover_story(NS(plan_meta={"concept": {"concept": concept, **pc}}), BRIEF)

    assert svc.voiced_roles_of(story("challenge", voiceover_roles=["closing"])) == {"closing"}
    assert svc.voiced_roles_of(story("hype_montage", voiceover_roles=["closing"])) == {"closing"}
    tm = story("testimonial", voiceover_roles=["closing"])
    assert tm["source_audio_roles"] == load_settings("templates").get("concepts")["testimonial"]["source_audio_roles"]
    assert svc.voiced_roles_of(story(None, voiceover_roles=["closing"])) == {"closing"}
    assert story("challenge")["voiceover_roles"] is None and story("hype_montage")["voiceover_roles"] == ["hook",
                                                                                                         "closing"]
