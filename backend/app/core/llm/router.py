"""Multi-provider routing per task.

``run_task(task, attempt)`` resolves the task (settings + user overrides) and

* **single** mode: tries the chain in order; a provider whose key is missing, that is unreachable,
  rate-limited, rejects the input type or still returns invalid output after the caller's correction
  rounds is *skipped* and the skip is recorded; the first success wins.
* **ensemble** mode: every member answers the same fixed-choice questions; ``combine`` (deterministic
  code, see ``combine_choice`` / ``combine_answer_sets``) merges the answers. On disagreement an optional
  tiebreak provider is asked once and the answers are combined again. A member that fails is skipped;
  with one member left its answer is used as is and the outcome is marked ``degraded``.

Only when no provider is left does the call fail (``NoProviderAvailable``). Inside a cost scope
(``app.core.llm.budget.cost_cap``) a call that would pass the cap raises ``LLMBudgetExceeded``; it is not a
skip and propagates to the caller. The returned
``RouteOutcome.trace()`` holds every attempt and, for an ensemble, every member's answer (R8).

The model observes; the code decides: the combination rule never asks a model.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from app.core.llm import budget, registry
from app.core.llm.base import LLMError, LLMProvider
from app.core.llm.budget import LLMBudgetExceeded
from app.core.llm.ensemble import (  # noqa: F401  (re-exported for callers)
    ChoiceDecision,
    combine_answer_sets,
    combine_choice,
    conservative_order_from_points,
    ensemble_rule,
    merge_answers,
)
from app.core.rules import load_settings

T = TypeVar("T")
Attempt = Callable[[LLMProvider, dict], T]


class NoProviderAvailable(LLMError):
    kind = "no_provider"

    def __init__(self, message: str, attempts: list[AttemptRecord]):
        super().__init__(message)
        self.attempts = attempts


@dataclass
class AttemptRecord:
    provider: str
    model: str
    role: str                 # chain | member | tiebreak
    status: str               # ok | skipped
    # missing_key | auth | unreachable | rate_limited | unsupported_input | invalid_output | error
    kind: str = ""
    reason: str = ""
    elapsed_s: float = 0.0
    model_version: str = ""

    def as_dict(self) -> dict:
        d = {"provider": self.provider, "model": self.model, "role": self.role, "status": self.status,
             "elapsed_s": round(self.elapsed_s, 2)}
        if self.status == "ok":
            d["model_version"] = self.model_version
        else:
            d.update(kind=self.kind, reason=self.reason[:500])
        return d


@dataclass
class RouteOutcome(Generic[T]):
    task: str
    mode: str
    result: T
    provider: str                       # provider whose answer is used ("ensemble" when combined)
    model_version: str                  # actual model id(s) used, "+"-joined for an ensemble
    attempts: list[AttemptRecord] = field(default_factory=list)
    members: dict[str, Any] = field(default_factory=dict)   # ensemble: provider -> its own answer
    combination: dict = field(default_factory=dict)          # ensemble: rule + per-question detail
    degraded: bool = False
    selection_source: str = "default"
    settings_version: str = ""

    def trace(self) -> dict:
        d = {"task": self.task, "mode": self.mode, "provider": self.provider, "model_version": self.model_version,
             "selection_source": self.selection_source, "llm_settings_version": self.settings_version,
             "attempts": [a.as_dict() for a in self.attempts], "degraded": self.degraded}
        if self.mode == "ensemble":
            d["combination"] = self.combination
        return d


def _model_version(provider: LLMProvider, result: Any) -> str:
    mv = getattr(result, "model_version", None)
    if isinstance(result, tuple):
        mv = next((getattr(x, "model_version", None) for x in result if hasattr(x, "model_version")), mv)
    return mv or provider.model_id()


_cooldown: dict[tuple[str, str], float] = {}  # (provider, model) -> wall time until which it is skipped


def _cooldown_cfg() -> dict:
    return load_settings("llm").get("routing")


def reset_cooldowns() -> None:
    _cooldown.clear()


def _try(task: str, cfg: dict, role: str, attempt: Attempt, idx: int) -> tuple[AttemptRecord, Any, LLMProvider | None]:
    t0 = time.monotonic()
    rec = AttemptRecord(provider=cfg["provider"], model=cfg.get("model", ""), role=role, status="skipped")
    until = _cooldown.get((rec.provider, rec.model))
    if until is not None and time.time() < until:
        rec.kind = "cooling_down"
        stamp = time.strftime("%H:%M:%S", time.localtime(until))
        rec.reason = f"quota/rate limit reported earlier; skipped until {stamp}"
        return rec, None, None
    try:
        if registry._factory is None and registry._override is not None:
            provider = budget.wrap(registry._override(task, idx), cfg)
        else:
            provider = registry.build_provider(cfg)
        result = attempt(provider, cfg)
    except LLMBudgetExceeded:
        raise  # the cap is media-wide: the next provider would be refused too; the caller stops the media
    except LLMError as e:
        rec.kind, rec.reason = getattr(e, "kind", "error"), str(e)
        rec.elapsed_s = time.monotonic() - t0
        wait = getattr(e, "retry_after", None)
        rc = _cooldown_cfg()
        if wait is not None and wait >= rc["cooldown_min_retry_after_sec"]:
            _cooldown[(rec.provider, rec.model)] = time.time() + min(wait, rc["cooldown_max_sec"])
        return rec, None, None
    rec.status, rec.elapsed_s = "ok", time.monotonic() - t0
    rec.model_version = _model_version(provider, result)
    return rec, result, provider


def run_single(task: str, attempt: Attempt, project_id: int | None = None) -> RouteOutcome:
    rt = registry.resolve_task(task, project_id)
    return _run_chain(rt, rt.chain, attempt, "chain")


def _run_chain(rt: registry.ResolvedTask, chain: list[dict], attempt: Attempt, role: str,
               prior: list[AttemptRecord] | None = None) -> RouteOutcome:
    attempts = list(prior or [])
    for i, cfg in enumerate(chain):
        rec, result, _ = _try(rt.task, cfg, role, attempt, i)
        attempts.append(rec)
        if rec.status == "ok":
            return RouteOutcome(task=rt.task, mode="single", result=result, provider=rec.provider,
                                model_version=rec.model_version, attempts=attempts,
                                degraded=any(a.status == "skipped" for a in attempts),
                                selection_source=rt.selection_source, settings_version=rt.settings_version)
    raise NoProviderAvailable(f"{rt.task}: no provider left; " + "; ".join(
        f"{a.provider}/{a.model}: {a.kind}: {a.reason[:200]}" for a in attempts), attempts)


Combine = Callable[[dict[str, Any]], tuple[Any, dict]]


def run_ensemble(task: str, attempt: Attempt, combine: Combine, project_id: int | None = None) -> RouteOutcome:
    rt = registry.resolve_task(task, project_id)
    return _run_ensemble(rt, attempt, combine)


def _run_ensemble(rt: registry.ResolvedTask, attempt: Attempt, combine: Combine) -> RouteOutcome:
    rule = ensemble_rule()
    attempts: list[AttemptRecord] = []
    answers: dict[str, Any] = {}
    versions: dict[str, str] = {}
    for i, cfg in enumerate(rt.members):
        rec, result, _ = _try(rt.task, cfg, "member", attempt, i)
        attempts.append(rec)
        if rec.status == "ok":
            answers[rec.provider] = result
            versions[rec.provider] = rec.model_version
    if not answers:
        # every member failed: walk the single-mode chain so the task still completes (degraded)
        out = _run_chain(rt, [c for c in rt.chain if c["provider"] not in {m["provider"] for m in rt.members}]
                         or rt.chain, attempt, "chain", attempts)
        out.mode, out.degraded = "ensemble", True
        out.combination = {"rule": rule["rule"], "note": "all ensemble members failed; single-mode chain used"}
        return out
    if len(answers) < rule["min_members"]:
        name = next(iter(answers))
        return RouteOutcome(task=rt.task, mode="ensemble", result=answers[name], provider=name,
                            model_version=versions[name], attempts=attempts, members=answers,
                            combination={"rule": rule["rule"], "note": "one member left; its answer used as is"},
                            degraded=True, selection_source=rt.selection_source,
                            settings_version=rt.settings_version)
    combined, info = combine(answers)
    if info.get("disagreements") and rt.tiebreak and rt.tiebreak["provider"] not in answers:
        rec, result, _ = _try(rt.task, rt.tiebreak, "tiebreak", attempt, len(rt.members))
        attempts.append(rec)
        if rec.status == "ok":
            answers[rec.provider] = result
            versions[rec.provider] = rec.model_version
            combined, info = combine(answers)
    return RouteOutcome(task=rt.task, mode="ensemble", result=combined, provider="ensemble",
                        model_version="+".join(f"{p}:{v}" for p, v in versions.items()), attempts=attempts,
                        members=answers, combination={"rule": rule["rule"], **info},
                        degraded=any(a.status == "skipped" for a in attempts),
                        selection_source=rt.selection_source, settings_version=rt.settings_version)


def run_task(task: str, attempt: Attempt, combine: Combine | None = None,
             project_id: int | None = None) -> RouteOutcome:
    """Dispatch on the resolved mode. Callers that cannot combine answers (``combine`` is None) always run
    in single mode, even if the user chose ensemble for the task."""
    rt = registry.resolve_task(task, project_id)
    if rt.mode == "ensemble" and combine is not None and rt.members:
        return _run_ensemble(rt, attempt, combine)
    return _run_chain(rt, rt.chain, attempt, "chain")
