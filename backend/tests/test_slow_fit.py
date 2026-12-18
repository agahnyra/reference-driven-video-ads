"""The bounded downward tempo fit (slow fit), shipped as an option that is off by default. When enabled, a take that
reads faster than the plan's estimate and is short for its fixed cuts is slowed toward the estimate (at least x0.95)
before the landing grows its pauses; otherwise nothing changes (RQ2)."""
from types import SimpleNamespace

import pytest

from app.p4_planning.audio import naturalness as nat
from app.p4_planning.audio import service as svc
from app.p4_planning.audio import voiceover as vomod

MODEL = "elevenlabs/tts/eleven-v4"
DCFG = {"enabled": True, "tempo_fit": {"enabled": True, "models": [MODEL], "below_syllables_per_sec": 5.5,
                                       "target_syllables_per_sec": 5.6, "max_ratio": 1.05,
                                       "slow_fit": {"enabled": True, "min_ratio": 0.95}}}
TAKE = SimpleNamespace(model_id=MODEL, words=[vomod.Word("a", 0.0, 1.0)])
SHORT = lambda: {"adds": [0.2, 0.5, 0.0]}  # noqa: E731  the landing on the fixed cuts has to add time
FITS = lambda: {"adds": [0.0, 0.0, 0.0]}  # noqa: E731


@pytest.fixture
def rate(monkeypatch):
    box = {"r": 6.43}
    monkeypatch.setattr(nat, "speech_measures", lambda words, lang: {"syllables_per_sec": box["r"]})
    return box


def test_plan_168_golden_the_fast_short_read_is_slowed_at_most_to_0_95(rate):
    r = svc.slow_fit(TAKE, DCFG, "tr", 5.824, SHORT)  # a real take: read at 6.43 against an estimate of 5.824
    assert r["ratio"] == 0.95 and r["direction"] == "slow" and r["target"] == 5.824 and r["rate_before"] == 6.43
    rate["r"] = 6.0
    assert svc.slow_fit(TAKE, DCFG, "tr", 5.824, SHORT)["ratio"] == round(5.824 / 6.0, 4)   # 0.9707: toward est


def test_nothing_changes_without_both_conditions(rate):
    assert svc.slow_fit(TAKE, DCFG, "tr", 5.824, FITS) is None          # lands without added time
    assert svc.slow_fit(TAKE, DCFG, "tr", None, SHORT) is None          # no estimate (RQ2)
    rate["r"] = 5.80
    assert svc.slow_fit(TAKE, DCFG, "tr", 5.824, SHORT) is None         # at or under the estimate
    rate["r"] = 6.43
    off = {**DCFG, "tempo_fit": {**DCFG["tempo_fit"], "slow_fit": {"enabled": False, "min_ratio": 0.95}}}
    assert svc.slow_fit(TAKE, off, "tr", 5.824, SHORT) is None
    assert svc.slow_fit(SimpleNamespace(model_id="other", words=TAKE.words), DCFG, "tr", 5.824, SHORT) is None


def test_realize_slows_before_the_pauses_grow():
    st = [vomod.Stretch(0.0, 4.0, [(1.0, 0.3)])]
    ratios, pauses = vomod.realize(st, [0.5], 0.002, 1 / 0.95 - 1)
    assert ratios == [pytest.approx(1.0526, abs=1e-4)] and pauses == [(1.0, pytest.approx(0.289, abs=1e-3))]
    ratios0, pauses0 = vomod.realize(st, [0.5], 0.002)                    # without the slow fit: as before
    assert ratios0 == [pytest.approx(1.05)] and pauses0 == [(1.0, 0.3)]
