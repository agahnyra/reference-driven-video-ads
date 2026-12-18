"""G1 hook: build_ai_audio takes the planned narration; the audio_plan call then plans music and SFX only, and the
slot lines are the narration's anchor groups."""

from types import SimpleNamespace

from app.core.rules import load_instruction
from app.p4_planning.audio import service as svc


def _tl():
    return [{"slot": SimpleNamespace(slot_id=sid), "number": n} for n, sid in ((1, 11), (2, 12), (3, 14))]


def test_narration_lines_follow_the_anchor_groups():
    narr = {"sentences": [
        {"text": "[curious] Navigasyon kayıyor mu?", "anchor": {"slot_id": 11, "kind": "start"}},
        {"text": "Bir daha asla.", "anchor": None},
        {"text": "Vexora ile tek elle tak.", "anchor": {"slot_id": 14, "kind": "start"}},
        {"text": "", "anchor": {"slot_id": 12}}]}
    assert svc.narration_lines(narr, _tl()) == [
        {"slot_id": 11, "slot": 1, "text": "Navigasyon kayıyor mu? Bir daha asla."},
        {"slot_id": 14, "slot": 3, "text": "Vexora ile tek elle tak."}]


def test_narrated_script_call_has_no_voiceover_addendum():
    brief = SimpleNamespace(voiceover={"enabled": True})
    base = load_instruction(svc.TASK)
    text, tags = svc.script_instruction(brief, narrated=True)
    assert text == base.text and tags == [base.tag]
    assert svc.VO_ADDENDUM == "audio_plan_voiceover_slots"


def test_turkish_curiosity_questions_speak_the_angle():
    """'ne', 'hangi', 'kaç' questions and yes/no questions with the mi particle are curiosity questions; a statement
    is not."""
    from app.p4_planning.audio.script import speaks_angle, voice_rules

    pats = voice_rules({"hook_angle": "curiosity"})["patterns"]
    for line in ("Bu rakamlar ne için... hiç merak ettin mi?", "Bu rakamlar ne için?", "Hangi numara senin?",
                 "Telefonu nereye koyuyorsun?"):
        assert speaks_angle(line, pats), line
    for line in ("Numaranı diz, park edince görünsün.", "Ne güzel bir gün."):
        assert not speaks_angle(line, pats), line
