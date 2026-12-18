"""Task -> provider resolution.

config/settings/llm.json holds, per AI task, the default mode (``single`` or ``ensemble``), the ordered
provider chain and per-provider parameters (model id fixed per task, report §3.7). User choices from the
model-selection API (``app.core.llm.selection``) are layered on top: project override > global override >
settings default. The model id actually used is still recorded on every output (R8).

Legacy callers use ``task_config(task, fallback)`` / ``get_provider(task, fallback)`` with ``fallback`` in
(False, True); ``fallback`` may also be an int index into the chain. New callers use
``app.core.llm.router.run_task``, which walks the whole chain or runs the ensemble.
"""
from __future__ import annotations

import contextvars
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from app.core.config import get_env
from app.core.llm.base import LLMProvider, LLMUnavailable
from app.core.rules import load_settings

log = logging.getLogger(__name__)

_override: Callable[[str, int], LLMProvider] | None = None
_factory: Callable[[dict], LLMProvider] | None = None
_scope_project: contextvars.ContextVar[int | None] = contextvars.ContextVar("llm_scope_project", default=None)

LLM_PROVIDERS = ("glm", "anthropic", "gemini")


def set_override(factory: Callable[[str, int], LLMProvider] | None) -> None:
    """Tests inject a FakeProvider here: ``factory(task, chain_index)`` (index 0 = primary, 1 = first
    fallback; ``True``/``False`` compare equal to 1/0, so older lambdas keep working)."""
    global _override
    _override = factory


def set_factory(factory: Callable[[dict], LLMProvider] | None) -> None:
    """Tests inject per-provider fakes here: ``factory(resolved_cfg)`` (``cfg["provider"]`` names it)."""
    global _factory
    _factory = factory


@contextmanager
def llm_scope(project_id: int | None) -> Iterator[None]:
    """Jobs wrap their work in ``with llm_scope(project_id):`` so project-level model choices apply
    without threading ``project_id`` through every call."""
    token = _scope_project.set(project_id)
    try:
        yield
    finally:
        _scope_project.reset(token)


def current_project() -> int | None:
    return _scope_project.get()


# --------------------------------------------------------------------------- resolution
@dataclass
class ResolvedTask:
    task: str
    kind: str                       # "llm" | "fal"
    mode: str                       # "single" | "ensemble"
    chain: list[dict]               # ordered provider configs (each has "provider" and "model")
    members: list[dict] = field(default_factory=list)   # ensemble members
    tiebreak: dict | None = None    # ensemble tiebreaker (called only on disagreement)
    selection_source: str = "default"   # default | global | project
    settings_version: str = ""

    def as_dict(self) -> dict:
        return {"task": self.task, "kind": self.kind, "mode": self.mode, "chain": self.chain,
                "members": self.members, "tiebreak": self.tiebreak, "selection_source": self.selection_source,
                "settings_version": self.settings_version}


def task_names() -> list[str]:
    """AI tasks are the llm.json items whose value has a provider ``chain``."""
    s = load_settings("llm")
    return [k for k, item in s.items.items() if isinstance(item["value"], dict) and "chain" in item["value"]]


def task_spec(task: str) -> dict:
    s = load_settings("llm")
    spec = s.get(task) if task in s.items else None
    if not isinstance(spec, dict) or "chain" not in spec:
        raise KeyError(f"unknown AI task '{task}'")
    return spec


def provider_cfg(task: str, provider: str, model: str | None = None) -> dict:
    """Per-task parameters of ``provider`` with an optional model replacement."""
    spec = task_spec(task)
    if provider not in spec["providers"]:
        raise KeyError(f"provider '{provider}' is not allowed for task '{task}'")
    cfg = {"provider": provider, **spec["providers"][provider]}
    if model:
        cfg["model"] = model
    return cfg


def _ref_cfg(task: str, ref: str | dict) -> dict:
    if isinstance(ref, str):
        return provider_cfg(task, ref)
    return provider_cfg(task, ref["provider"], ref.get("model"))


def resolve_task(task: str, project_id: int | None = None) -> ResolvedTask:
    """Settings default, then global and project overrides (each may set mode, chain, ensemble)."""
    from app.core.llm import selection

    spec = task_spec(task)
    pid = project_id if project_id is not None else current_project()
    eff = {"mode": spec.get("mode", "single"), "chain": list(spec["chain"]),
           "ensemble": dict(spec.get("ensemble") or {})}
    source = "default"
    for scope, raw in selection.overrides_for(task, pid):
        try:  # an override made stale by a settings change is ignored, never half-applied
            ov = selection.validate_override(task, raw)
        except selection.SelectionError as e:
            log.warning("ignoring stale %s model override for %s: %s", scope, task, e)
            continue
        if "mode" in ov:
            eff["mode"] = ov["mode"]
        if "chain" in ov:
            eff["chain"] = ov["chain"]
        if "ensemble" in ov:
            eff["ensemble"] = {**eff["ensemble"], **ov["ensemble"]}
        source = scope
    if eff["mode"] == "ensemble" and not spec.get("ensemble_capable"):
        eff["mode"] = "single"
    ens = eff["ensemble"]
    return ResolvedTask(
        task=task, kind=spec.get("kind", "llm"), mode=eff["mode"],
        chain=[_ref_cfg(task, r) for r in eff["chain"]],
        members=[_ref_cfg(task, r) for r in ens.get("members", [])],
        tiebreak=_ref_cfg(task, ens["tiebreak"]) if ens.get("tiebreak") else None,
        selection_source=source, settings_version=load_settings("llm").version)


def _legacy_chain(task: str, project_id: int | None) -> list[dict]:
    """Chain for the legacy two-step callers: entries whose key is empty are left out (they would only be
    skipped), so ``fallback=False/True`` still reach two usable providers. Tests with injected fakes and a
    chain without any key keep the full chain, so the missing-key error still surfaces."""
    chain = resolve_task(task, project_id).chain
    if _override is not None or _factory is not None:
        return chain
    usable = [c for c in chain if key_for(c["provider"])]
    return usable or chain


def task_config(task: str, fallback: bool | int = False, project_id: int | None = None) -> dict:
    """Config of usable chain entry ``fallback`` (False/0 = primary). Past the end of the chain the last
    entry is returned, so the legacy ``for fb in (False, True)`` loop works with a one-provider chain."""
    chain = _legacy_chain(task, project_id)
    return chain[min(int(fallback), len(chain) - 1)]


def get_provider(task: str, fallback: bool | int = False, project_id: int | None = None) -> LLMProvider:
    from app.core.llm import budget

    idx = int(fallback)
    if _override is not None and _factory is None:
        return budget.wrap(_override(task, idx))
    return build_provider(task_config(task, idx, project_id))


# --------------------------------------------------------------------------- construction
def key_for(provider: str) -> str:
    env = get_env()
    return {"glm": env.glm_api_key, "anthropic": env.anthropic_api_key, "gemini": env.gemini_api_key,
            "fal": getattr(env, "fal_key", "")}.get(provider, "") or ""


def build_provider(cfg: dict) -> LLMProvider:
    """Construct the provider of ``cfg``. Inside an active cost scope (``app.core.llm.budget.cost_cap``) it is
    wrapped so every call is checked against the cap and counted."""
    from app.core.llm import budget

    return budget.wrap(_build_raw(cfg), cfg)


def _build_raw(cfg: dict) -> LLMProvider:
    if _factory is not None:
        return _factory(cfg)
    name = cfg["provider"]
    pcfg = load_settings("llm").get("providers").get(name, {})
    if name == "glm":
        from app.core.llm.glm import GLMProvider

        return GLMProvider(key_for("glm"), cfg["model"], pcfg["endpoint"], cfg.get("temperature", 0.1),
                           cfg.get("thinking", True), json_mode=cfg.get("json_mode", True),
                           timeout=pcfg.get("timeout_sec", 600.0), max_retries=pcfg.get("max_retries", 2),
                           retry_backoff_sec=pcfg.get("retry_backoff_sec", 3.0))
    if name == "anthropic":
        from app.core.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(key_for("anthropic"), cfg["model"], cfg.get("effort", "medium"))
    if name == "gemini":
        from app.core.llm.gemini import GeminiProvider

        return GeminiProvider(key_for("gemini"), cfg["model"], temperature=cfg.get("temperature"),
                              thinking_level=cfg.get("thinking_level"),
                              thinking_budget=cfg.get("thinking_budget"),
                              inline_max_mb=pcfg.get("inline_max_mb", 20),
                              timeout_sec=pcfg.get("timeout_sec", 600), max_retries=pcfg.get("max_retries", 2),
                              media_resolution=cfg.get("media_resolution"), store=pcfg.get("store", False),
                              retry_backoff_sec=pcfg.get("retry_backoff_sec", 3.0))
    if name == "fal":
        raise LLMUnavailable("fal is not an LLM provider; use app.core.fal", kind="unsupported")
    raise ValueError(f"unknown provider {name}")


# --------------------------------------------------------------------------- usable providers (ensemble callers)
@dataclass
class ProviderSlot:
    name: str              # provider name (glm, gemini, anthropic)
    provider: LLMProvider
    cfg: dict
    role: str = "chain"    # chain | member | tiebreak


@dataclass
class Skip:
    provider: str
    model: str
    kind: str
    reason: str

    def as_dict(self) -> dict:
        return {"provider": self.provider, "model": self.model, "status": "skipped", "kind": self.kind,
                "reason": self.reason[:500]}


def providers_for(task: str, project_id: int | None = None, skipped: list[Skip] | None = None,
                  include_tiebreak: bool = False) -> list[ProviderSlot]:
    """Constructible providers of ``task`` in priority order: the ensemble members in ensemble mode, the
    chain in single mode. Providers that cannot be built (missing key, ...) are left out and appended to
    ``skipped`` (R8). Callers that need answers from several members use this; ``router.run_task`` is the
    simpler entry point for one answer."""
    from app.core.llm.base import LLMError

    rt = resolve_task(task, project_id)
    if rt.mode == "ensemble" and rt.members:
        cfgs = [(c, "member") for c in rt.members]
    else:
        cfgs = [(c, "chain") for c in rt.chain]
    if include_tiebreak and rt.mode == "ensemble" and rt.tiebreak:
        cfgs.append((rt.tiebreak, "tiebreak"))
    out: list[ProviderSlot] = []
    for i, (cfg, role) in enumerate(cfgs):
        try:
            if _factory is None and _override is not None:
                from app.core.llm import budget

                prov = budget.wrap(_override(task, i), cfg)
            else:
                prov = build_provider(cfg)
        except LLMError as e:
            if skipped is not None:
                skipped.append(Skip(cfg["provider"], cfg.get("model", ""), getattr(e, "kind", "error"), str(e)))
            continue
        out.append(ProviderSlot(cfg["provider"], prov, cfg, role))
    return out
