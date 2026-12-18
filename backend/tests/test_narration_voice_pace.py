"""The size check reads at the voice the take will use (read_model.voice_pace), and every estimate adds the as-read
density cost (read_model.text_extra_sec). est_read_rate stays at the control voice: the set_voice read floor and the
rate probe scale it themselves."""
import pytest

from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from app.p4_planning import narration as nar
from tests.test_narration import CFG, _script_for
from tests.test_planning_e2e import _concept, _responder, av_video, library, queued  # noqa: F401  (fixtures)

RM = "app.p4_planning.audio.read_model"


class _P:
    def __init__(self, meta):
        self.plan_meta = meta


@pytest.fixture
def pace(monkeypatch):
    table = {"Yunus": 1.08, "Q5n6GDIjpN0pLOlycRFT": 1.08}
    monkeypatch.setattr(f"{RM}.voice_pace", lambda lang, voice: table.get(voice, 1.0))
    return table


def test_rate_of_reads_at_the_voice_and_names_it(pace):
    base, src = nar.rate_of("tr", CFG)
    assert nar.rate_of("tr", CFG, None) == (base, src)
    rate, vsrc = nar.rate_of("tr", CFG, "Yunus")
    assert rate == pytest.approx(round(base * 1.08, 3)) and "voice pace 1.08 (Yunus" in vsrc
    assert nar.rate_of("tr", CFG, "Unknown voice") == (base, src)  # pace 1.0: unchanged, no claim in the source


@pytest.mark.parametrize("ledger, want", [
    ({"voice_used": "Yunus", "voice_hint": "Warm Turkish Female"}, "Yunus"),
    ({"voice_hint": "Warm Turkish Female"}, "Warm Turkish Female"),
    ({"voice_hint": "Somebody not in the pool"}, None),
    ({}, None),
    (None, None),
])
def test_the_plan_voice_is_the_used_one_then_a_pool_hint_then_the_control(ledger, want):
    meta = {} if ledger is None else {"set_ledger": ledger}
    assert nar.plan_voice(_P(meta), "tr") == want


def test_the_estimates_add_the_density_cost(monkeypatch):
    monkeypatch.setattr(f"{RM}.text_extra_sec", lambda text, lang: 0.1 * len(text.split()))
    monkeypatch.setattr(nar, "pause_model", lambda lang: None)
    texts = ["Hex by hex you play cards.", "Lightning bolts strike."]
    syl = [nar.syllables(t, "en", CFG) for t in texts]
    assert nar.est_sec(texts, "en", 5.0, CFG) == pytest.approx(sum(s / 5.0 for s in syl) + 0.9
                                                              + CFG["pause_sec"] * 2)
    d, gap = nar.sentence_times(texts[1], "en", 5.0, CFG)
    assert d == pytest.approx(syl[1] / 5.0 + 0.3) and gap == CFG["pause_sec"]
    assert nar.word_sec("bolts", "en", 5.0, CFG) == pytest.approx(nar.syllables("bolts", "en", CFG) / 5.0 + 0.1)


def test_with_measured_pauses_the_fit_shortens_the_density_cost_like_a_pause(monkeypatch):
    monkeypatch.setattr(f"{RM}.text_extra_sec", lambda text, lang: 0.2)
    marks, fit = nar.pause_model("en")
    t = "Lightning bolts strike."
    plain = nar.syllables(t, "en", CFG) / 5.0 + nar.mark_pauses(t, marks, False) / fit
    assert nar.est_sec([t], "en", 5.0, CFG, final=True) == pytest.approx(plain + 0.2 / fit)


def test_est_read_rate_stays_the_control_voice_and_counts_the_density_cost(monkeypatch, pace):
    texts = ["Telefonun açısı değişmiyor mu?", "Vexora tutucunun tabanı tam tur döner."]
    r0, ev0 = nar.est_read_rate(texts, "tr", CFG)
    monkeypatch.setattr(f"{RM}.text_extra_sec", lambda text, lang: 0.25)
    r1, ev1 = nar.est_read_rate(texts, "tr", CFG)
    assert ev1["rate"] == ev0["rate"] == nar.rate_of("tr", CFG)[0]  # never the voice's
    assert ev1["sec"] == pytest.approx(ev0["sec"] + 0.5) and r1 < r0


def test_the_size_check_of_a_plan_reads_at_its_voice(client, library, queued, db, monkeypatch, pace):  # noqa: F811
    """Golden wiring: with set_ledger.voice_used the context's budget rate is the voice's; without it, the control
    voice's, so a faster voice no longer needs its rate scaled by hand."""
    from app.models import Plan
    from app.p4_planning import service as svc

    h, _, brief_id, _ = library
    state = {"ck": None}
    fake = FakeProvider({"plan_selection": _responder({"n": 0}, words=False), "plan_concept": _concept,
                         "plan_narration": lambda system, parts, schema: {"sentences": _script_for(state["ck"])}})
    registry.set_override(lambda task, fb: fake)
    try:
        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={"concept": "none"}).json()["plan_id"]
        plan = db.get(Plan, plan_id)
        svc.build_plan(db, plan)
    finally:
        registry.set_override(None)
    control = nar.context(db, plan)[3].budget.rate
    led = {**(plan.plan_meta.get("set_ledger") or {}), "voice_used": "Yunus"}
    plan.plan_meta = {**plan.plan_meta, "set_ledger": led}
    db.commit()
    voiced = nar.context(db, plan)[3]
    assert voiced.budget.rate == pytest.approx(round(control * 1.08, 3), abs=0.005)
    assert "Yunus" in voiced.budget.rate_source


def _probe_plan(pass_, ratio=1.06, voice="Q5n6GDIjpN0pLOlycRFT"):
    return _P({"audio": {"voiceover": {"voice": voice, "rate_probe": {
        "rate": 6.9, "expected": 6.51, "ratio": ratio, "pass": pass_, "direction": "fast", "seed": 7}}}})


def test_a_stopped_rate_probe_sizes_the_revision_at_the_measured_ratio():
    """A stopped rate probe of the same voice sizes the revision at its logged ratio instead of a hand-picked one."""
    rate, src = nar.probe_rate(_probe_plan(False), "tr", "Yunus", 6.53, "base")
    assert rate == pytest.approx(round(6.53 * 1.06, 3)) and "rate probe ratio 1.06" in src and "seed 7" in src


@pytest.mark.parametrize("plan, voice", [
    (_probe_plan(True), "Yunus"),  # a passing probe: the estimate held
    (_probe_plan(False, voice="4XsbOSxQHw4NUVaEeo2o"), "Yunus"),  # another voice's probe
    (_probe_plan(False, ratio=None), "Yunus"),
    (_P({}), "Yunus"),
])
def test_no_stopped_probe_of_this_voice_leaves_the_rate(plan, voice):
    assert nar.probe_rate(plan, "tr", voice, 6.53, "base") == (6.53, "base")


def test_the_english_estimate_reads_at_the_calibrated_rate():
    """The control voice's English estimate rate after the tempo fit is narration.estimate_rate.en.

    Other voices and rate probes keep their factors; Turkish has no calibrated rate."""
    from app.core.rules import load_settings

    cfg = load_settings("selection").get("narration")
    assert cfg["estimate_rate"] == {"en": 5.1}
    fit = nar.pause_model("en")[1]
    base = round(nar.rate_of("en", cfg)[0] * fit, 3)
    assert base == pytest.approx(5.4)  # as-read 5.0 x tempo_fit max_ratio 1.08, uncalibrated
    rate, src = nar.calibrated_rate("en", base, "s", cfg, fit)
    assert rate == 5.1 and "estimate_rate 5.1 / 5.4" in src and src.startswith("s x ")
    paced, _ = nar.calibrated_rate("en", round(base * 1.1, 3), "s", cfg, fit)  # a faster voice keeps its factor
    assert paced == pytest.approx(5.61, abs=0.002)
    assert nar.calibrated_rate("tr", 7.05, "s", cfg, 1.08) == (7.05, "s")
    assert nar.calibrated_rate("en", base, "s", {k: v for k, v in cfg.items() if k != "estimate_rate"}, fit) == (
        base, "s")
