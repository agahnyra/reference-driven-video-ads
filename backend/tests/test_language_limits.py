"""Per-language N-2 window and tempo fit: with Turkish-calibrated limits an English take read 20 s for a 15 s
video and the build still said ready."""

from app.core.rules import load_settings
from app.p4_planning.audio import delivery as dl
from app.p4_planning.audio import naturalness as nat
from app.p4_planning.audio.service import fit_rejection

LIMITS = {"syllables_per_sec": {"min": 5.5, "max": 7.0, "gate": "N-2", "by_lang": {"en": {"min": 4.95, "max": 6.3}}},
          "max_word_gap_sec": {"max": 0.6, "gate": "N-1"}}


def test_limits_for_overrides_only_the_language_with_an_entry():
    tr = nat.limits_for(LIMITS, "tr")
    assert tr["syllables_per_sec"] == {"min": 5.5, "max": 7.0, "gate": "N-2"}
    en = nat.limits_for(LIMITS, "en-US")
    assert en["syllables_per_sec"] == {"min": 4.95, "max": 6.3, "gate": "N-2", "lang": "en"}
    assert en["max_word_gap_sec"] == tr["max_word_gap_sec"] == {"max": 0.6, "gate": "N-1"}
    assert nat.limits_for(LIMITS, None)["syllables_per_sec"]["min"] == 5.5


def test_gate_rows_carry_the_window_they_were_judged_against():
    m = {"syllables_per_sec": 5.0, "max_word_gap_sec": 0.3}
    en = {r["measure"]: r for r in nat.gate(m, nat.limits_for(LIMITS, "en"))}
    tr = {r["measure"]: r for r in nat.gate(m, nat.limits_for(LIMITS, "tr"))}
    assert en["syllables_per_sec"] == {"gate": "N-2", "measure": "syllables_per_sec", "value": 5.0, "min": 4.95,
                                       "max": 6.3, "pass": True, "lang": "en"}
    assert tr["syllables_per_sec"]["pass"] is False and "lang" not in tr["syllables_per_sec"]


def test_a_turkish_read_gates_exactly_as_before():
    # golden: the configured limits resolved for Turkish give the same rows as the earlier flat limits
    cfg = load_settings("audio").get("naturalness")["limits"]
    flat = {k: {x: y for x, y in v.items() if x != "by_lang"} for k, v in cfg.items()}
    for rate in (5.2, 5.5, 5.6, 7.0, 7.3):
        m = {"vo_items": 1, "max_word_gap_sec": 0.4, "syllables_per_sec": rate, "native_voice": True,
             "sentence_pitch_range_st": 9.5, "f0_std_st": 4.0}
        assert nat.gate(m, nat.limits_for(cfg, "tr")) == nat.gate(m, flat)
    assert nat.limits_for(cfg, "tr")["syllables_per_sec"]["min"] == 5.5
    assert nat.limits_for(cfg, "tr")["syllables_per_sec"]["max"] == 7.0


def test_tempo_fit_for_overrides_by_language():
    dcfg = {"tempo_fit": {"enabled": True, "models": ["m"], "below_syllables_per_sec": 5.5,
                          "target_syllables_per_sec": 5.6, "max_ratio": 1.05,
                          "by_lang": {"en": {"below_syllables_per_sec": 4.95, "target_syllables_per_sec": 5.05,
                                             "max_ratio": 1.08}}}}
    assert dl.tempo_fit_for(dcfg, "tr") == {"enabled": True, "models": ["m"], "below_syllables_per_sec": 5.5,
                                            "target_syllables_per_sec": 5.6, "max_ratio": 1.05}
    en = dl.tempo_fit_for(dcfg, "en")
    assert (en["below_syllables_per_sec"], en["target_syllables_per_sec"], en["max_ratio"]) == (4.95, 5.05, 1.08)
    assert "by_lang" not in en and dl.tempo_fit_for({}, "en") == {}
    real = load_settings("audio").get("voiceover_delivery")
    tr = dl.tempo_fit_for(real, "tr")
    assert (tr["below_syllables_per_sec"], tr["target_syllables_per_sec"], tr["max_ratio"]) == (5.5, 5.6, 1.05)


def test_a_take_that_overruns_or_fails_n2_is_rejected():
    ok = {"checks": [{"gate": "N-2", "measure": "syllables_per_sec", "value": 5.6, "min": 5.5, "max": 7.0,
                      "pass": True}]}
    assert fit_rejection({"overrun_sec": 0.0}, ok) is None
    assert fit_rejection(None, {"checks": [{**ok["checks"][0], "pass": False}]}) is None    # per-slot lines
    r = fit_rejection({"overrun_sec": 5.306}, ok)
    assert r["gate"] == "N-2" and r["status"].startswith("rejected (N-2)") and "5.31 s past" in r["reason"]
    bad = {"checks": [{"gate": "N-2", "measure": "syllables_per_sec", "value": 3.65, "min": 4.95, "max": 6.3,
                       "pass": False}]}
    r = fit_rejection({"overrun_sec": 0.0}, bad)
    assert r["status"].startswith("rejected (N-2)") and "3.65 outside 4.95-6.3" in r["reason"]
