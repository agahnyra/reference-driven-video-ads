"""The one-seed rate probe before best-of-N. Golden values are measured takes: Yunus at 6.43 against the estimate
5.824 (10.4 % fast, stop) and Warm Turkish Female at 5.77 against 5.752 (pass)."""
from types import SimpleNamespace

import pytest

from app.p4_planning.audio import naturalness as nat
from app.p4_planning.audio import service as svc
from app.p4_planning.audio import set_voice
from app.p4_planning.audio import voiceover as vomod

CFG = {"enabled": True, "max_mismatch": 0.03}


def test_a_fast_take_stops_and_a_matching_take_passes():
    r = svc.rate_probe_check(6.43, 5.824, 1.0, CFG)
    assert r["expected"] == 5.824 and r["ratio"] == 1.1041 and r["pass"] is False and r["direction"] == "fast"
    r = svc.rate_probe_check(5.77, 5.752, 1.0, CFG)
    assert r["ratio"] == 1.0031 and r["pass"] is True
    assert svc.rate_probe_check(4.41, 4.795, 1.0, CFG)["pass"] is False      # Eric: 8 % slow


def test_the_voice_pace_scales_the_expected_rate():
    assert svc.rate_probe_check(4.66, 4.8, 0.96, CFG)["expected"] == 4.608    # Brian at 0.96
    assert set_voice.voice_pace("en", "Brian") == 0.96 == set_voice.voice_pace("en", "Brian")
    assert set_voice.voice_pace("tr", "Q5n6GDIjpN0pLOlycRFT") == 1.0 == set_voice.voice_pace("tr", "Yunus")
    assert set_voice.voice_pace("tr", "nobody") == 1.0 == set_voice.voice_pace("tr", None)


def test_nothing_is_judged_without_the_numbers_or_with_it_off():
    assert svc.rate_probe_check(None, 5.8, 1.0, CFG) is None
    assert svc.rate_probe_check(6.0, None, 1.0, CFG) is None                  # no set ledger (RQ2)
    assert svc.rate_probe_check(6.0, 5.8, 1.0, {**CFG, "enabled": False}) is None


class _Syn(SimpleNamespace):
    pass


@pytest.fixture
def probe_env(monkeypatch):
    box = {"rate": 6.43, "cached": set(), "calls": 0, "meta": {}}

    def fake_synth(tts, lines, voice, lang, spent, dst_of, allow=0.0):
        box["calls"] += 1
        ln = lines[0]
        c = ln["seed"] in box["cached"]
        return _Syn(status="generated", speech={ln["slot_id"]: SimpleNamespace(words=[vomod.Word("a", 0.0, 1.0)])},
                    cached=[ln["slot_id"]] if c else [], paid_usd=0.0 if c else 0.022)

    monkeypatch.setattr(vomod, "synthesize", fake_synth)
    monkeypatch.setattr(vomod, "is_cached", lambda tts, ln, voice, lang: ln["seed"] in box["cached"])
    monkeypatch.setattr(nat, "speech_measures", lambda w, lang: {"syllables_per_sec": box["rate"]})
    monkeypatch.setattr(svc, "_meta", lambda plan: box["meta"])
    monkeypatch.setattr(svc, "_log", lambda *a, **k: None)
    return box


PLAN = SimpleNamespace(plan_meta={"set_ledger": {"est_read_rate": 5.824}})
LINES = [{"slot_id": k, "text": "x", "seed": sd} for k, sd in enumerate([11, 22, 33])]
DCFG = {"enabled": True, "rate_probe": CFG}
SPEND = {"spent_usd": 0.1, "calls": 4}


def test_the_probe_stops_before_the_other_seeds_and_counts_its_cost(probe_env):
    r = svc._rate_probe(PLAN, None, LINES, "Q5n6GDIjpN0pLOlycRFT", "tr", SPEND, None, DCFG)
    assert r["stop"] is True and r["status"].startswith("rate probe: seed 11 read 6.43")
    assert {k: r["spend"][k] for k in ("spent_usd", "calls")} == {"spent_usd": 0.122, "calls": 5}
    assert list(r["spend"]["scripts"].values()) == [0.022] and probe_env["calls"] == 1    # spend per script


def test_a_matching_probe_goes_on(probe_env):
    probe_env["rate"] = 5.9
    r = svc._rate_probe(PLAN, None, LINES, "Q5n6GDIjpN0pLOlycRFT", "tr", SPEND, None, DCFG)
    assert r["pass"] is True and r["stop"] is False and r["note"] is None


def test_a_cached_rebuild_and_an_override_never_stop(probe_env):
    probe_env["cached"] = {11, 22, 33}
    r = svc._rate_probe(PLAN, None, LINES, "Q5n6GDIjpN0pLOlycRFT", "tr", SPEND, None, DCFG)
    assert r["pass"] is False and r["stop"] is False and r["cost_usd"] == 0.0 and "cached" in r["note"]
    probe_env["cached"] = set()
    probe_env["meta"] = {"rate_probe_override": {"reason": "accepted", "by": "operator"}}
    r = svc._rate_probe(PLAN, None, LINES, "Q5n6GDIjpN0pLOlycRFT", "tr", SPEND, None, DCFG)
    assert r["stop"] is False and r["note"] == "override by operator: accepted"


def test_every_judged_probe_is_logged_with_its_copy(probe_env, monkeypatch, tmp_path):
    import json

    from app.core import storage

    monkeypatch.setattr(storage, "abspath", lambda rel: tmp_path / rel)
    probe_env["rate"] = 5.9
    plan = SimpleNamespace(plan_id=999, plan_meta={"set_ledger": {"est_read_rate": 5.824}})
    lines = [{**ln, "text": "[energetic] Ekranın açısı değişmiyor mu? Hemen al."} for ln in LINES]
    dcfg = {"enabled": True, "rate_probe": {**CFG, "log_file": "review/calibration/log.jsonl"}}
    r = svc._rate_probe(plan, None, lines, "Q5n6GDIjpN0pLOlycRFT", "tr", SPEND, None, dcfg)
    assert r["pass"] is True and r["copy"]["questions"] == 1 and r["copy"]["words"] == 6
    probe_env["rate"] = 6.43
    svc._rate_probe(plan, None, lines, "Q5n6GDIjpN0pLOlycRFT", "tr", SPEND, None, dcfg)
    rows = [json.loads(x) for x in (tmp_path / "review/calibration/log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["pass"] for x in rows] == [True, False] and rows[1]["stop"] is True
    assert rows[0]["plan_id"] == 999 and rows[0]["voice"] == "Q5n6GDIjpN0pLOlycRFT" and "copy" in rows[0]


def test_no_set_ledger_or_probe_off_changes_nothing(probe_env):
    assert svc._rate_probe(SimpleNamespace(plan_meta={}), None, LINES, None, "tr", SPEND, None, DCFG) is None
    assert svc._rate_probe(PLAN, None, LINES, None, "tr", SPEND, None, {"enabled": True}) is None
    assert probe_env["calls"] == 0
