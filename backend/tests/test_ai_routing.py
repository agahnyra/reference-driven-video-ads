"""AI provider layer: routing (single chain, skip + record), ensemble rule (golden cases), model
selection overrides and the legacy two-step interface. Fakes only, no network, no cost."""
import pytest

from app.core.llm import registry, router, selection
from app.core.llm.base import LLMInvalidOutput, LLMUnavailable, TextPart
from app.core.llm.ensemble import combine_choice, conservative_order_from_points, merge_answers
from app.core.llm.fake import FakeGemini, FakeProvider

RULE = {"rule": "unanimous_else_majority_else_conservative", "majority_min_voters": 3, "min_members": 2,
        "conservative_default": "last_option"}


@pytest.fixture()
def fakes():
    """provider name -> fake; the registry builds providers from these."""
    pool: dict[str, FakeProvider] = {}
    registry.set_factory(lambda cfg: pool[cfg["provider"]])
    yield pool
    registry.set_factory(None)


def _ask(provider, cfg):
    return provider.complete_json(system="s", parts=[TextPart("x")], schema={}, task="clip_analysis")


# --------------------------------------------------------------------------- single mode
def test_single_skips_missing_key_and_records_it(fakes):
    fakes["gemini"] = FakeGemini(fail=LLMUnavailable("GEMINI_API_KEY is not set", kind="missing_key"))
    fakes["glm"] = FakeProvider({"clip_analysis": [{"clips": []}]}, name="glm", model="glm-4.5v")
    fakes["anthropic"] = FakeProvider({"clip_analysis": [{"clips": ["never"]}]}, name="anthropic")
    out = router.run_task("clip_analysis", _ask)
    assert out.provider == "glm" and out.model_version == "glm-4.5v" and out.result.data == {"clips": []}
    t = out.trace()
    assert [(a["provider"], a["status"]) for a in t["attempts"]] == [("gemini", "skipped"), ("glm", "ok")]
    assert t["attempts"][0]["kind"] == "missing_key" and t["degraded"] is True
    assert fakes["anthropic"].calls == []  # the chain stops at the first success


def test_single_skips_rate_limit_and_invalid_output_then_fails_when_none_left(fakes):
    fakes["gemini"] = FakeGemini(fail=LLMUnavailable("429", kind="rate_limited"))
    fakes["glm"] = FakeProvider(name="glm", fail=LLMInvalidOutput("still invalid after 2 corrections"))
    fakes["anthropic"] = FakeProvider(name="anthropic", fail=LLMUnavailable("down", kind="unreachable"))
    with pytest.raises(router.NoProviderAvailable) as ei:
        router.run_task("clip_analysis", _ask)
    assert [a.kind for a in ei.value.attempts] == ["rate_limited", "invalid_output", "unreachable"]


def test_audio_part_is_unsupported_input_for_non_gemini(tmp_path):
    from app.core.llm.base import AudioPart, LLMUnsupportedInput

    a = tmp_path / "m.mp3"
    a.write_bytes(b"x")
    glm = FakeProvider({"music_analysis": [{}]}, name="glm")
    with pytest.raises(LLMUnsupportedInput):
        glm.complete_json(system="s", parts=[AudioPart(a)], schema={}, task="music_analysis")
    assert FakeGemini({"music_analysis": [{"ok": 1}]}).complete_json(
        system="s", parts=[AudioPart(a)], schema={}, task="music_analysis").data == {"ok": 1}


# --------------------------------------------------------------------------- ensemble rule (golden)
def test_combine_choice_golden_cases():
    order = ["clear", "slight", "none"]  # least credit first (blur: "clear" lowers technical quality)
    assert combine_choice({"glm": "none", "gemini": "none"}, order, RULE).as_dict() == {
        "value": "none", "how": "unanimous", "votes": {"glm": "none", "gemini": "none"}}
    assert combine_choice({"glm": "none", "gemini": "slight"}, order, RULE).value == "slight"
    assert combine_choice({"glm": "none", "gemini": "slight"}, order, RULE).how == "conservative"
    # with a tiebreak vote a strict majority decides
    d = combine_choice({"glm": "none", "gemini": "slight", "anthropic": "none"}, order, RULE)
    assert (d.value, d.how) == ("none", "majority")
    # three different answers: no majority -> conservative
    d = combine_choice({"glm": "none", "gemini": "slight", "anthropic": "clear"}, order, RULE)
    assert (d.value, d.how) == ("clear", "conservative")


def test_conservative_order_from_points_and_merge_answers():
    assert conservative_order_from_points({"yes": 1, "no": 0}) == ["no", "yes"]
    assert conservative_order_from_points({"none": 0, "slight": 1, "clear": 2}, higher_is_better=False) == [
        "clear", "slight", "none"]
    answers = {"gemini": {"composition": "yes", "blur": "none", "clutter": "no"},
               "glm": {"composition": "no", "blur": "none", "clutter": "yes"}}
    options = {"composition": ["yes", "no"], "blur": ["none", "slight", "clear"], "clutter": ["yes", "no"]}
    m = merge_answers(answers, options, RULE, conservative={"clutter": ["yes", "no"]})  # clutter yes = -1 point
    assert m.merged == {"composition": "no", "blur": "none", "clutter": "yes"}
    assert m.disagreements == ["composition", "clutter"] and m.basis["blur"] == "unanimous"
    assert m.votes["composition"] == {"gemini": "yes", "glm": "no"}


def _combine(answers):
    merged = merge_answers({p: r.data for p, r in answers.items()}, {"q": ["yes", "no"]}, RULE)
    return merged.merged, {"disagreements": len(merged.disagreements), **merged.as_dict()}


def _ensemble_on():
    selection.set_override("clip_analysis", {"mode": "ensemble"}, project_id=None, user_id=1)


def test_ensemble_agreement_and_tiebreak(fakes):
    _ensemble_on()
    fakes["gemini"] = FakeGemini({"clip_analysis": [{"q": "yes"}]}, model="gemini-4-hydrogen")
    fakes["glm"] = FakeProvider({"clip_analysis": [{"q": "yes"}]}, name="glm", model="glm-4.5v")
    fakes["anthropic"] = FakeProvider({"clip_analysis": [{"q": "no"}]}, name="anthropic")
    out = router.run_task("clip_analysis", _ask, combine=_combine)
    assert out.mode == "ensemble" and out.result == {"q": "yes"} and fakes["anthropic"].calls == []
    assert out.model_version == "gemini:gemini-4-hydrogen+glm:glm-4.5v"
    assert set(out.members) == {"gemini", "glm"} and out.trace()["combination"]["basis"] == {"q": "unanimous"}

    # disagreement -> the tiebreak provider is asked once, majority decides
    fakes["gemini"].responders["clip_analysis"] = [{"q": "yes"}]
    fakes["glm"].responders["clip_analysis"] = [{"q": "no"}]
    fakes["anthropic"].responders["clip_analysis"] = [{"q": "yes"}]
    out = router.run_task("clip_analysis", _ask, combine=_combine)
    assert out.result == {"q": "yes"} and out.combination["basis"] == {"q": "majority"}
    assert [a.role for a in out.attempts] == ["member", "member", "tiebreak"]


def test_ensemble_disagreement_without_tiebreak_is_conservative(fakes):
    selection.set_override("clip_analysis", {"mode": "ensemble", "ensemble": {"tiebreak": None}}, project_id=None,
                           user_id=1)
    fakes["gemini"] = FakeGemini({"clip_analysis": [{"q": "yes"}]})
    fakes["glm"] = FakeProvider({"clip_analysis": [{"q": "no"}]}, name="glm")
    out = router.run_task("clip_analysis", _ask, combine=_combine)
    assert out.result == {"q": "no"} and out.combination["basis"] == {"q": "conservative"}


def test_ensemble_member_loss_degrades_and_total_loss_uses_chain(fakes):
    _ensemble_on()
    fakes["gemini"] = FakeGemini(fail=LLMUnavailable("no key", kind="missing_key"))
    fakes["glm"] = FakeProvider({"clip_analysis": [{"q": "yes"}]}, name="glm")
    fakes["anthropic"] = FakeProvider({"clip_analysis": [{"q": "no"}]}, name="anthropic")
    out = router.run_task("clip_analysis", _ask, combine=_combine)
    assert out.degraded and out.provider == "glm" and out.result.data == {"q": "yes"}
    assert out.trace()["attempts"][0] == {"provider": "gemini", "model": "gemini-4-hydrogen", "role": "member",
                                          "status": "skipped", "elapsed_s": 0.0, "kind": "missing_key",
                                          "reason": "no key"}
    fakes["glm"].fail = LLMUnavailable("down", kind="unreachable")
    out = router.run_task("clip_analysis", _ask, combine=_combine)
    assert out.degraded and out.provider == "anthropic"
    # callers that cannot combine always get single mode
    fakes["glm"].fail = None
    assert router.run_task("clip_analysis", _ask).mode == "single"


# --------------------------------------------------------------------------- selection
def test_override_validation():
    bad = [({"chain": [{"provider": "openai"}]}, "not allowed"),
           ({"chain": [{"provider": "glm", "model": "gemini-4-hydrogen"}]}, "not allowed for glm"),
           ({"chain": [{"provider": "glm"}, {"provider": "glm"}]}, "only once"),
           ({"chain": []}, "must not be empty"),
           ({"mode": "fast"}, "mode must be"),
           ({"ensemble": {"members": [{"provider": "glm"}]}}, "at least two"),
           ({"temperature": 2}, "unknown field")]
    for ov, msg in bad:
        with pytest.raises(selection.SelectionError, match=msg):
            selection.validate_override("clip_analysis", ov)
    with pytest.raises(selection.SelectionError, match="only offered"):
        selection.validate_override("plan_selection", {"mode": "ensemble"})
    # music analysis: Gemini listens, GLM gets a spectrogram image; Claude is not a provider of the task
    assert set(selection.allowed_models("music_analysis")) == {"gemini", "glm"}
    assert "anthropic" not in selection.allowed_models("clip_analysis") or \
        "claude-opus-5-5" in selection.allowed_models("clip_analysis")["anthropic"]


def test_overrides_layer_project_over_global_and_keep_history():
    selection.set_override("plan_selection", {"chain": [{"provider": "gemini", "model": "gemini-4-carbon"}]},
                           project_id=None, user_id=1)
    rt = registry.resolve_task("plan_selection")
    assert rt.selection_source == "global" and rt.chain[0]["model"] == "gemini-4-carbon"
    assert rt.chain[0]["max_tokens"] == 16000  # per-task parameters of the provider are kept
    selection.set_override("plan_selection", {"chain": ["glm", "anthropic"]}, project_id=7, user_id=2)
    assert [c["provider"] for c in registry.resolve_task("plan_selection", 7).chain] == ["glm", "anthropic"]
    assert registry.resolve_task("plan_selection", 8).selection_source == "global"
    with registry.llm_scope(7):
        assert registry.resolve_task("plan_selection").selection_source == "project"
    selection.set_override("plan_selection", None, project_id=7, user_id=2)
    assert registry.resolve_task("plan_selection", 7).selection_source == "global"
    hist = selection.load_doc()["history"]
    assert [h["scope"] for h in hist] == ["global", "project:7", "project:7"] and hist[-1]["new"] is None


def test_stale_override_is_ignored(monkeypatch):
    doc = {"revision": 1, "global": {"plan_selection": {"chain": [{"provider": "gemini", "model": "gemini-0-old"}]}},
           "projects": {}, "history": []}
    selection._save(doc)
    rt = registry.resolve_task("plan_selection")
    assert rt.selection_source == "default" and rt.chain[0]["provider"] == "anthropic"


def test_legacy_chain_leaves_out_providers_without_key(monkeypatch):
    keys = {"glm": "x", "anthropic": "y", "gemini": ""}
    monkeypatch.setattr(registry, "key_for", lambda p: keys.get(p, ""))
    assert registry.task_config("clip_analysis")["provider"] == "glm"
    assert registry.task_config("clip_analysis", True)["provider"] == "anthropic"
    keys["gemini"] = "z"
    assert registry.task_config("clip_analysis")["provider"] == "gemini"
    assert registry.task_config("clip_analysis", True)["provider"] == "glm"
    with pytest.raises(LLMUnavailable, match="GEMINI_API_KEY"):
        keys["gemini"] = ""
        from app.core.llm.gemini import GeminiProvider

        GeminiProvider("", "gemini-4-hydrogen")


def test_providers_for_skips_unbuildable(monkeypatch):
    pool = {"glm": FakeProvider(name="glm")}

    def factory(cfg):
        if cfg["provider"] not in pool:
            raise LLMUnavailable(f"{cfg['provider']} key empty", kind="missing_key")
        return pool[cfg["provider"]]

    registry.set_factory(factory)
    try:
        _ensemble_on()
        skipped: list = []
        slots = registry.providers_for("clip_analysis", skipped=skipped, include_tiebreak=True)
        assert [(s.name, s.role) for s in slots] == [("glm", "member")]
        assert [(s.provider, s.kind) for s in skipped] == [("gemini", "missing_key"), ("anthropic", "missing_key")]
    finally:
        registry.set_factory(None)


def test_settings_are_valid_and_every_task_resolves():
    from app.core.rules import load_settings

    s = load_settings("llm")
    assert s.version.startswith("2.") and load_settings("fal").get("client")["max_retries"] >= 0
    for t in registry.task_names():
        rt = registry.resolve_task(t)
        assert rt.chain, t
        allowed = selection.allowed_models(t)
        for c in rt.chain + rt.members:
            assert c["model"] in allowed[c["provider"]], (t, c)


def test_quota_exhaustion_puts_provider_on_cooldown(fakes):
    router.reset_cooldowns()
    fakes["gemini"] = FakeGemini(fail=LLMUnavailable("quota", kind="rate_limited", retry_after=64760))
    fakes["glm"] = FakeProvider({"clip_analysis": [{"ok": 1}]}, name="glm")
    try:
        assert router.run_task("clip_analysis", _ask).provider == "glm"
        assert len(fakes["gemini"].calls) == 1
        out = router.run_task("clip_analysis", _ask)
        assert out.attempts[0].kind == "cooling_down" and len(fakes["gemini"].calls) == 1
        # a short rate-limit wait does not cool the provider down
        router.reset_cooldowns()
        fakes["gemini"].fail = LLMUnavailable("busy", kind="rate_limited", retry_after=5)
        router.run_task("clip_analysis", _ask)
        router.run_task("clip_analysis", _ask)
        assert len(fakes["gemini"].calls) == 3
    finally:
        router.reset_cooldowns()
