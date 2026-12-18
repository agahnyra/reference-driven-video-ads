"""Voiceover activation: on/off per brief, preset voices only, per-plan cost cap before any call, line cache (a cached
line costs nothing), per-line timeout and retries, the AI-voice disclosure for the edit report, and the last line ends
before the video (end card) ends. No network: a fake TTS."""
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from app.core.rules import load_settings
from app.p4_planning.audio import voiceover as vomod
from app.p4_planning.audio.subtitles import Word
from app.p4_planning.audio.tts import Speech

MODEL = "fal-ai/elevenlabs/tts/multilingual-v2"


class _TTS:
    name = "fal"

    def __init__(self, fail_first: int = 0, cost: float = 0.003):
        self.calls, self.fail_first, self.cost = [], fail_first, cost
        self.cfg = load_settings("audio").get("fal_tts")

    def model(self):
        return MODEL

    def enabled(self):
        return True

    def estimate_usd(self, text):
        return vomod.estimate_usd(MODEL, text)

    def synthesize(self, text, dst, voice=None, lang=None):
        self.calls.append((text, voice, lang))
        if len(self.calls) <= self.fail_first:
            raise RuntimeError("queue timeout")
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"ID3fake")
        words = [Word(w, i * 0.4, i * 0.4 + 0.35) for i, w in enumerate(text.split())]
        return Speech(dst, 0.4 * len(words), words, voice or "Brian", MODEL, "provider", self.cost)


def _dst(tmp):
    return lambda sid: tmp / f"vo_slot{sid}.mp3"


LINES = [{"slot_id": 1, "text": "Build your hex kingdom"}, {"slot_id": 2, "text": ""},
         {"slot_id": 3, "text": "Play Hexlon now"}]


def test_on_off_follows_brief_voiceover():
    assert vomod.enabled_for(NS(voiceover={"lang": "tr"})) and not vomod.enabled_for(NS(voiceover=None))


def test_preset_voices_only():
    assert vomod.choose_voice("Aria", "en", MODEL) == ("Aria", [])
    voice, warn = vomod.choose_voice("my-cloned-voice", "tr", MODEL)
    ft = load_settings("audio").get("fal_tts")  # the configured voice id comes first
    assert voice == (ft.get("default_voice_ids") or {}).get("tr", ft["default_voices"]["tr"])
    assert [w["check"] for w in warn] == ["unknown_voice"]
    # N-4: an English preset asked for Turkish gives way to the native Turkish default
    voice, warn = vomod.choose_voice("George", "tr", MODEL)
    assert voice == ft["default_voice_ids"]["tr"] and [w["check"] for w in warn] == ["voice_not_native"]
    assert vomod.choose_voice("George", "en", MODEL) == ("George", [])
    assert vomod.choose_voice("Brian", "tr", MODEL)[0] == ft["default_voice_ids"]["tr"]
    assert vomod.is_native("Q5n6GDIjpN0pLOlycRFT", "tr") and vomod.is_native("Eric", "en")
    assert vomod.is_native("Brian", "tr") is False and vomod.is_native("nobody", "tr") is None
    assert "fal-ai/elevenlabs/tts/turbo-v2.5" not in load_settings("audio").get("fal_tts")["models"]
    assert "elevenlabs/tts/eleven-v4-turbo" in load_settings("audio").get("fal_tts")["models"]


def test_cache_makes_a_repeat_free_and_cap_blocks_before_any_call(tmp_path):
    tts = _TTS()
    first = vomod.synthesize(tts, LINES, "Brian", "en", 0.0, _dst(tmp_path / "a"))
    assert first.status == "generated" and len(tts.calls) == 2 and first.paid_usd == pytest.approx(0.006)
    again = vomod.synthesize(tts, LINES, "Brian", "en", first.paid_usd, _dst(tmp_path / "b"))
    assert len(tts.calls) == 2 and sorted(again.cached) == [1, 3] and again.paid_usd == 0.0
    assert (tmp_path / "b" / "vo_slot1.mp3").exists()
    # another voice is another line; the plan has spent its cap: nothing is called
    cap = load_settings("audio").get("voiceover")["max_usd_per_plan"]
    blocked = vomod.synthesize(tts, LINES, "Aria", "en", cap, _dst(tmp_path / "c"))
    assert blocked.status == "over_cap" and "script only" in blocked.reason and len(tts.calls) == 2
    # a one-time per-plan allowance raises this plan's cap only
    more = vomod.synthesize(tts, LINES, "Aria", "en", cap, _dst(tmp_path / "d"), allowance_usd=0.15)
    assert more.status == "generated" and len(tts.calls) == 4


def test_retry_after_a_failed_attempt(tmp_path):
    tts = _TTS(fail_first=1)
    res = vomod.synthesize(tts, [{"slot_id": 9, "text": "Retry me please"}], None, "en", 0.0, _dst(tmp_path))
    assert res.status == "generated" and len(tts.calls) == 2
    tts = _TTS(fail_first=99)
    res = vomod.synthesize(tts, [{"slot_id": 8, "text": "Never works here"}], None, "en", 0.0, _dst(tmp_path))
    retries = load_settings("audio").get("voiceover")["retries"]
    assert res.status == "failed" and len(tts.calls) == retries + 1 and "queue timeout" in res.failed[8]


def test_estimate_uses_fal_pricing():
    est = vomod.estimate_usd(MODEL, "x" * 1000)
    price = load_settings("fal").get("pricing")[MODEL]["usd"]
    assert est == pytest.approx(price)


def test_disclosure_names_model_voice_and_cost():
    from app.p4_planning.audio.service import voiceover_disclosure

    plan = NS(plan_meta={"audio": {"voiceover": {"provider": "fal", "language": "tr", "cost_usd": 0.012,
                                                   "spent_usd": 0.012}}})
    files = [NS(source=f"fal:Brian:{MODEL}", attribution_text=f"Voice generated with {MODEL} via fal.ai")]
    d = voiceover_disclosure(plan, files)
    assert d["synthetic"] is True and d["voices"] == ["Brian"] and d["models"] == [MODEL]
    assert d["disclosure"].startswith("AI-generated voiceover") and d["cost_usd"] == 0.012
    assert voiceover_disclosure(plan, []) is None


def test_voiceover_fit_never_adds_a_blocking_plan_error(monkeypatch):
    """A slot lengthened for its line that shows the same screen across the cut moves that cut back.

    The plan stays approvable. The revert gives both slots of the cut their time back, so the video length is
    unchanged; a per-slot revert would leave a 20 s video at 20.50 s or 19.42 s."""
    from app.p4_planning.audio import service

    lengths = [2.0, 2.0, 2.0]
    # the fit moved cut 1 by +0.2 (2.2 / 1.8) and cut 2 by +0.3 (2.1 / 1.7)
    rows = [(None, NS(slot_id=10, in_point=0.0, out_point=2.2)),
            (None, NS(slot_id=11, in_point=5.0, out_point=7.1)),
            (None, NS(slot_id=12, in_point=1.0, out_point=2.7))]
    fit = [{"cut": 1, "from": 2.0, "to": 2.2, "reason": "voiceover"},
           {"cut": 2, "from": 4.0, "to": 4.3, "reason": "voiceover"}]

    def ln(k):
        return rows[k][1].out_point - rows[k][1].in_point
    # the second slot breaks the rule when longer than planned (only cut 2 makes it longer)
    monkeypatch.setattr(service, "_error_keys", lambda db, plan: (
        {("editor_same_screen", (2, 3))} if ln(1) > 2.0 + 1e-9 else set()))
    notes = service._keep_plan_valid(None, None, rows, lengths, set(), fit)
    assert [round(ln(k), 3) for k in range(3)] == [2.2, 1.8, 2.0]  # cut 2 moved back, cut 1 kept
    assert sum(ln(k) for k in range(3)) == pytest.approx(sum(lengths))
    assert notes[-1] == {"cut": 2, "kept": 4.0, "slot_ids": [11, 12],
                         "reason": "voiceover fit reverted: the moved cut breaks a blocking plan rule"}
    # a revert that does not remove the error is undone; nothing added: nothing reverted
    monkeypatch.setattr(service, "_error_keys", lambda db, plan: {("x", (1,))} if ln(0) > 2.0 + 1e-9 else set())
    rows[1][1].out_point, rows[2][1].out_point = 7.1, 2.7
    assert service._keep_plan_valid(None, None, rows, lengths, {("x", (1,))}, fit) == fit
    assert [round(ln(k), 3) for k in range(3)] == [2.2, 2.1, 1.7]
    monkeypatch.setattr(service, "_error_keys", lambda db, plan: {("y", (1,))})
    assert service._keep_plan_valid(None, None, rows, lengths, set(), fit) == fit
    assert [round(ln(k), 3) for k in range(3)] == [2.2, 2.1, 1.7]
