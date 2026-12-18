"""Per-media LLM cost cap (app.core.llm.budget): no network, fake providers only."""
import math

import pytest

from app.core.llm import budget, registry
from app.core.llm.base import LLMInvalidOutput, LLMResult, LLMUnavailable, TextPart, VideoPart
from app.core.llm.budget import LLMBudgetExceeded, MemoryLedger, cost_cap
from app.core.llm.fake import FakeProvider
from app.core.llm.router import NoProviderAvailable, reset_cooldowns, run_task

GEMINI = {"input": 1.5, "output": 7.5}  # llm.json models catalog, gemini-4-hydrogen


class UsageFake(FakeProvider):
    """Returns Gemini-style usage counts with every answer."""

    def __init__(self, usage=None, **kw):
        super().__init__({"t": [{"ok": True}]}, **kw)
        self.usage = usage if usage is not None else {"prompt_token_count": 10_000, "candidates_token_count": 3_000,
                                                      "thoughts_token_count": 1_000}

    def complete_json(self, **kw):
        res = super().complete_json(**kw)
        return LLMResult(data=res.data, raw_text=res.raw_text, model_version=res.model_version, usage=dict(self.usage))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(budget, "media_seconds", lambda path: 60.0)
    reset_cooldowns()
    yield
    registry.set_override(None)
    registry.set_factory(None)
    reset_cooldowns()


def _video(tmp_path):
    p = tmp_path / "seg.mp4"
    p.write_bytes(b"\x00")
    return VideoPart(p)


def test_media_cap_scales_with_minutes_and_is_clamped():
    c = budget.cap_settings()
    assert budget.media_cap_usd(8 * 60) == pytest.approx(min(c["max_usd"], 8 * c["usd_per_source_minute"]))
    assert budget.media_cap_usd(5) == c["min_usd"]
    assert budget.media_cap_usd(10 * 3600) == c["max_usd"]
    assert budget.media_cap_usd(None) == c["min_usd"]


def test_every_llm_in_the_catalog_has_a_price():
    models = budget.load_settings("llm").get("models")
    for prov in ("gemini", "glm", "anthropic"):
        for model in models[prov]:
            assert budget.price_per_mtok(prov, model) is not None, f"{prov}/{model} has no usd_per_mtok"


def test_price_lookup_accepts_suffixed_model_ids():
    assert budget.price_per_mtok("glm", "glm-4.5v-0723") == budget.price_per_mtok("glm", "glm-4.5v")
    assert budget.price_per_mtok("gemini", "no-such-model") is None


def test_usage_tokens_normalises_three_providers():
    gemini = {"prompt_token_count": 5, "candidates_token_count": 2, "thoughts_token_count": 3}
    assert budget.usage_tokens(gemini) == (5, 5)
    assert budget.usage_tokens({"prompt_tokens": 7, "completion_tokens": 1}) == (7, 1)
    assert budget.usage_tokens({"input_tokens": 4, "output_tokens": 9}) == (4, 9)
    assert budget.usage_tokens({}) is None


def test_estimate_follows_measured_rates(tmp_path):
    pc = budget.estimate_settings()["providers"]["gemini"]
    tin, tout = budget.estimate_tokens("gemini", [_video(tmp_path), TextPart("x" * 400)], system="y" * 400)
    assert tin == pytest.approx(60 * pc["video_tokens_per_sec"] + 800 / 4, abs=1)
    assert tout == pytest.approx(pc["output_tokens_base"] + 60 * pc["output_tokens_per_video_sec"], abs=1)


def test_calls_are_counted_from_usage_and_recorded(tmp_path):
    led = MemoryLedger()
    with cost_cap("media:1", 1.0, led) as b:
        p = budget.wrap(UsageFake(name="gemini", model="gemini-4-hydrogen"))
        res = p.complete_json(system="s", parts=[_video(tmp_path)], schema={}, task="t")
    want = 10_000 * 1.5 / 1e6 + 4_000 * 7.5 / 1e6
    assert led.spent("media:1") == pytest.approx(want)
    assert res.usage["cost_usd"] == pytest.approx(want, abs=1e-6)
    snap = b.snapshot()
    assert snap["calls"] == 1 and snap["entries"][0]["estimated"] is False
    assert snap["entries"][0]["in_tok"] == 10_000 and snap["entries"][0]["out_tok"] == 4_000


def test_call_that_would_pass_the_cap_is_not_sent(tmp_path):
    led = MemoryLedger()
    led.add("media:2", 0.99)
    inner = UsageFake(name="gemini", model="gemini-4-hydrogen")
    with cost_cap("media:2", 1.0, led) as b, pytest.raises(LLMBudgetExceeded) as ei:
        budget.wrap(inner).complete_json(system="s", parts=[_video(tmp_path)], schema={}, task="t")
    assert inner.calls == []  # nothing was sent
    assert ei.value.cap_usd == 1.0 and ei.value.spent_usd == pytest.approx(0.99)
    assert b.refused == 1


def test_failed_call_after_sending_is_charged_at_its_estimate(tmp_path):
    led = MemoryLedger()
    inner = UsageFake(name="gemini", model="gemini-4-hydrogen", fail=LLMInvalidOutput("truncated"))
    with cost_cap("media:3", 1.0, led) as b, pytest.raises(LLMInvalidOutput):
        budget.wrap(inner).complete_json(system="s", parts=[_video(tmp_path)], schema={}, task="t")
    assert led.spent("media:3") > 0 and b.entries[0]["estimated"] is True


def test_unreachable_provider_is_not_charged(tmp_path):
    led = MemoryLedger()
    inner = UsageFake(name="gemini", model="gemini-4-hydrogen", fail=LLMUnavailable("down", kind="unreachable"))
    with cost_cap("media:4", 1.0, led), pytest.raises(LLMUnavailable):
        budget.wrap(inner).complete_json(system="s", parts=[_video(tmp_path)], schema={}, task="t")
    assert led.spent("media:4") == 0


def test_unpriced_model_is_skipped_by_the_router(tmp_path):
    fakes = {0: UsageFake(name="gemini", model="unpriced-model"), 1: UsageFake(name="glm", model="glm-4.5v",
                                                                              usage={"prompt_tokens": 1000,
                                                                                     "completion_tokens": 100})}
    registry.set_override(lambda task, idx: fakes[min(int(idx), 1)])
    cfgs = iter([{"provider": "gemini", "model": "unpriced-model"}, {"provider": "glm", "model": "glm-4.5v"}])

    def attempt(p, cfg):
        return p.complete_json(system="s", parts=[TextPart("hi")], schema={}, task="t")

    rt = registry.ResolvedTask(task="t", kind="llm", mode="single", chain=list(cfgs))
    from app.core.llm import router

    with cost_cap("media:5", 1.0, MemoryLedger()) as b:
        out = router._run_chain(rt, rt.chain, attempt, "chain")
    assert out.provider == "glm"
    assert out.attempts[0].kind == "unpriced"
    assert [e["provider"] for e in b.entries] == ["glm"]


def test_router_stops_on_the_cap_instead_of_skipping(tmp_path):
    seen = []

    def factory(task, idx):
        p = UsageFake(name=["gemini", "glm", "anthropic"][min(int(idx), 2)], model="m")
        seen.append(idx)
        return p

    registry.set_override(factory)
    led = MemoryLedger()
    led.add("media:6", 5.0)

    def attempt(p, cfg):
        return p.complete_json(system="s", parts=[_video(tmp_path)], schema={}, task="clip_analysis")

    with cost_cap("media:6", 5.0, led), pytest.raises(LLMBudgetExceeded):
        run_task("clip_analysis", attempt)
    assert len(seen) == 1  # the chain was not walked: no second provider was tried


def test_no_scope_means_no_wrapping():
    p = FakeProvider(name="gemini")
    assert budget.wrap(p) is p


def test_budget_exceeded_is_not_a_no_provider_error():
    assert not issubclass(LLMBudgetExceeded, NoProviderAvailable)


def test_usage_cost_counts_thinking_and_returns_none_when_unpriced():
    u = {"prompt_token_count": 1_000_000, "candidates_token_count": 500_000, "thoughts_token_count": 500_000}
    assert budget.usage_cost_usd("gemini", "gemini-4-hydrogen", u) == pytest.approx(1.5 + 7.5)
    assert budget.usage_cost_usd("gemini", "no-such-model", u) is None
    assert budget.usage_cost_usd("gemini", "gemini-4-hydrogen", {}) is None


def test_overlay_estimate_is_scaled_down(tmp_path):
    _, a = budget.estimate_tokens("gemini", [_video(tmp_path)], task="clip_analysis")
    _, o = budget.estimate_tokens("gemini", [_video(tmp_path)], task="clip_overlay")
    assert o == pytest.approx(a * budget.estimate_settings()["output_scale_by_task"]["clip_overlay"], abs=1)


def test_media_estimate_counts_segments_and_ensemble(monkeypatch):
    from app.core.llm import registry as reg

    single = reg.ResolvedTask(task="clip_analysis", kind="llm", mode="single",
                              chain=[{"provider": "gemini", "model": "gemini-4-hydrogen", "input_mode": "video"}])
    ens = reg.ResolvedTask(task="clip_analysis", kind="llm", mode="ensemble", chain=single.chain,
                           members=[single.chain[0], {"provider": "glm", "model": "glm-4.5v", "input_mode": "video"}],
                           tiebreak={"provider": "anthropic", "model": "claude-opus-5-5", "input_mode": "keyframes"})
    monkeypatch.setattr(reg, "resolve_task", lambda task, pid=None: single)
    ce = budget.estimate_settings()
    one = budget.estimate_media_analysis_usd(494)  # a real video: $1.22 measured for analysis + overlay
    assert one["segments"] == math.ceil(494 * ce["sent_fraction"] / ce["typical_request_sec"])
    present = [p["task"] for p in ce["media_passes"] if p["task"] not in one["basis"]["passes_skipped"]]
    if present == ["clip_analysis", "clip_overlay"]:
        assert one["estimate_usd"] == pytest.approx(1.22, rel=0.15)
    planned = budget.estimate_media_analysis_usd(494, requests=12, sent_sec=418)
    assert planned["segments"] == 12 and planned["basis"]["segments_from"] == "run plan"
    monkeypatch.setattr(reg, "resolve_task", lambda task, pid=None: ens)
    both = budget.estimate_media_analysis_usd(494)
    assert both["estimate_usd"] > one["estimate_usd"] and len(both["basis"]["calls_per_segment"]) == len(present) + 2
    assert budget.estimate_media_analysis_usd(0)["estimate_usd"] == 0


def test_a_pass_without_its_instruction_file_is_skipped(monkeypatch):
    ce = dict(budget.estimate_settings())
    ce["media_passes"] = ce["media_passes"] + [{"task": "not_a_pass", "instruction": "no_such_instruction_file"}]
    monkeypatch.setattr(budget, "estimate_settings", lambda: ce)
    est = budget.estimate_media_analysis_usd(120)
    assert "not_a_pass" in est["basis"]["passes_skipped"]
    assert all(not c.endswith(":not_a_pass") for c in est["basis"]["calls_per_segment"])


def test_media_cost_reads_ledger_then_stored_snapshot_else_unknown(monkeypatch):
    monkeypatch.setattr(budget, "estimate_media_analysis_usd",
                        lambda d, p=None, requests=None: {"estimate_usd": 0.6, "segments": 2,
                                                                        "basis": {"mode": "single", "passes": [
                                                                            "clip_analysis", "screen_content"]}})
    led = MemoryLedger()
    unknown = budget.media_cost(9, 120, ledger=led)
    assert unknown["spent_usd"] is None and unknown["calls"] is None and unknown["estimate_usd"] == 0.6
    stored = budget.media_cost(9, 120, stored={"spent_usd": 0.3, "calls": 4}, ledger=led)
    assert stored["spent_usd"] == 0.3 and stored["calls"] == 4
    led.add(budget.media_scope(9), 0.1)
    led.add(budget.media_scope(9), 0.2)
    live = budget.media_cost(9, 120, stored={"spent_usd": 0.3, "calls": 4}, ledger=led)
    assert live["spent_usd"] == pytest.approx(0.3) and live["calls"] == 2
    assert live["cap_usd"] == budget.media_cap_usd(120)
    assert live["basis"].endswith("passes: clip_analysis, screen_content")  # the panel shows what the estimate counts


def test_redis_ledger_uses_incrbyfloat_and_ttl():
    class R:
        def __init__(self):
            self.v, self.ttl = {}, {}

        def get(self, k):
            return self.v.get(k)

        def incrbyfloat(self, k, a):
            self.v[k] = float(self.v.get(k, 0)) + a
            return self.v[k]

        def incr(self, k):
            self.v[k] = int(self.v.get(k, 0)) + 1
            return self.v[k]

        def expire(self, k, t):
            self.ttl[k] = t

        def delete(self, k):
            self.v.pop(k, None)

    r = R()
    led = budget.RedisLedger(r, 600)
    led.add("media:7", 0.25)
    led.add("media:7", 0.5)
    assert led.spent("media:7") == pytest.approx(0.75) and r.ttl["llm_cost:media:7"] == 600
    assert led.calls("media:7") == 2 and r.ttl["llm_cost:calls:media:7"] == 600
    led.reset("media:7")
    assert led.spent("media:7") == 0 and led.calls("media:7") == 0
