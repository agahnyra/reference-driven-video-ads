"""Per-media LLM cost cap.

A job wraps the model calls for one media in ``with cost_cap(scope, cap_usd) as b:``. Inside the scope
every LLM provider the registry builds is wrapped, so every ``complete_json`` call is checked: stage A,
stage B ensemble members, the tiebreak, the overlay pass and every correction round.

* **Before the call** the cost is estimated from the request parts (video/audio seconds, images, text)
  and the measured mean output of the provider (``llm.json`` ``cost_estimate``). If the money already
  spent in this scope plus the estimate would pass the cap, ``LLMBudgetExceeded`` is raised and no
  request is sent.
* **After the call** the real cost is added from the reply's token usage and the price in the
  ``llm.json`` model catalog. A call that fails after it was sent is charged at its estimate.

The spend lives in a ledger keyed by ``scope``. The Redis ledger is shared by every worker and survives a
restart, so per-segment jobs and a resumed job keep counting against one total. The router does not skip
to the next provider on ``LLMBudgetExceeded``: the cap is media-wide, so the caller stops the media, keeps
the finished segments and records the stop (R8).

A model without a price cannot be counted. With ``unpriced: "skip"`` it is skipped like an unavailable
provider (``LLMUnavailable`` kind ``unpriced``), so the chain moves on to a priced provider.

Overshoot bound: the cap can be passed by at most one call's difference from its estimate, plus at most
one call already in flight per other worker sharing the scope.
"""
from __future__ import annotations

import contextvars
import json
import logging
import math
import shutil
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from app.core.llm.base import (
    AudioPart,
    ImagePart,
    LLMError,
    LLMResult,
    LLMUnavailable,
    Part,
    TextPart,
    VideoPart,
)
from app.core.rules import load_settings

log = logging.getLogger(__name__)


class LLMBudgetExceeded(LLMError):
    """The next call would pass the scope's cost cap; it was not sent."""

    kind = "budget_exceeded"

    def __init__(self, scope: str, cap_usd: float, spent_usd: float, estimate_usd: float):
        super().__init__(f"cost cap reached for {scope}: spent ${spent_usd:.4f} + next call ~${estimate_usd:.4f} "
                         f"> cap ${cap_usd:.4f}")
        self.scope, self.cap_usd, self.spent_usd, self.estimate_usd = scope, cap_usd, spent_usd, estimate_usd


# --------------------------------------------------------------------------- settings
def cap_settings() -> dict:
    return load_settings("llm").get("media_cost_cap")


def estimate_settings() -> dict:
    return load_settings("llm").get("cost_estimate")


def media_cap_usd(duration_sec: float | None) -> float:
    """Cap for one media: ``usd_per_source_minute`` x minutes, clamped to [min_usd, max_usd]."""
    c = cap_settings()
    minutes = max(0.0, float(duration_sec or 0.0)) / 60.0
    return round(min(c["max_usd"], max(c["min_usd"], c["usd_per_source_minute"] * minutes)), 4)


def price_per_mtok(provider: str, model: str) -> dict | None:
    """``{"input": usd, "output": usd}`` per million tokens from the model catalog, or None if unpriced."""
    cat = load_settings("llm").get("models").get(provider, {})
    info = cat.get(model)
    if info is None:  # a dated or suffixed id the API reports, e.g. "glm-4.5v-0723"
        info = next((v for k, v in cat.items() if model.startswith(k)), None)
    p = (info or {}).get("usd_per_mtok")
    return p if isinstance(p, dict) and "input" in p and "output" in p else None


# --------------------------------------------------------------------------- estimation
@lru_cache(maxsize=1024)
def _probe_seconds(path: str, mtime: float) -> float | None:
    exe = shutil.which("ffprobe")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        return float(json.loads(out)["format"]["duration"])
    except (subprocess.SubprocessError, OSError, KeyError, ValueError):
        return None


def media_seconds(path: Path) -> float:
    """Duration of a video or audio part (ffprobe); ``default_media_sec`` when it cannot be read."""
    try:
        sec = _probe_seconds(str(path), path.stat().st_mtime)
    except OSError:
        sec = None
    return sec if sec is not None else float(estimate_settings()["default_media_sec"])


def _output_scale(task: str) -> float:
    return float(estimate_settings().get("output_scale_by_task", {}).get(task, 1.0))


def estimate_tokens(provider: str, parts: list[Part], history: list[tuple[str, str]] | None = None,
                    system: str = "", task: str = "") -> tuple[int, int]:
    """(input, output) tokens expected for one call. Output covers thinking tokens (billed as output); the
    rates are fitted on clip_analysis and scaled per task by ``output_scale_by_task``."""
    cfg = estimate_settings()
    pc = cfg["providers"].get(provider) or cfg["providers"]["default"]
    cpt = cfg["chars_per_token"]
    chars = len(system) + sum(len(a) + len(b) for a, b in (history or []))
    tin, video_sec = 0.0, 0.0
    for p in parts:
        if isinstance(p, TextPart):
            chars += len(p.text)
        elif isinstance(p, VideoPart):
            s = media_seconds(p.path)
            video_sec += s
            tin += s * pc["video_tokens_per_sec"]
        elif isinstance(p, AudioPart):
            tin += media_seconds(p.path) * pc["audio_tokens_per_sec"]
        elif isinstance(p, ImagePart):
            tin += pc["image_tokens"]
    tin += chars / cpt
    tout = (pc["output_tokens_base"] + pc["output_tokens_per_video_sec"] * video_sec) * _output_scale(task)
    return math.ceil(tin), math.ceil(tout)


def usd(price: dict, tin: float, tout: float) -> float:
    return tin * price["input"] / 1e6 + tout * price["output"] / 1e6


def usage_tokens(usage: dict) -> tuple[int, int] | None:
    """(input, output incl. thinking) from a provider's usage dict; None when it carries no counts."""
    if not usage:
        return None
    if "prompt_token_count" in usage:  # Gemini
        return (usage.get("prompt_token_count") or 0,
                (usage.get("candidates_token_count") or 0) + (usage.get("thoughts_token_count") or 0))
    if "prompt_tokens" in usage:  # GLM (OpenAI-style)
        return usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
    if "input_tokens" in usage:  # Anthropic
        return usage.get("input_tokens") or 0, usage.get("output_tokens") or 0
    return None


def usage_cost_usd(provider: str, model: str, usage: dict) -> float | None:
    """Cost of one logged call from its usage dict (thinking counted as output). None when the model has no
    price or the usage carries no token counts: record that as unpriced/unknown, never as 0."""
    price = price_per_mtok(provider, model)
    toks = usage_tokens(usage or {})
    if price is None or toks is None:
        return None
    return usd(price, *toks)


def estimate_video_call_usd(provider: str, model: str, video_sec: float, text_chars: int = 0,
                            images: int = 0, task: str = "", audio_sec: float = 0.0) -> float | None:
    """Expected cost of one call on a ``video_sec`` segment (cost forecasts, panel indicator). For a
    keyframe-mode provider pass ``images`` and ``video_sec=0``; ``audio_sec`` counts a sound track sent with
    the video (or alone) at the provider's audio rate."""
    price = price_per_mtok(provider, model)
    if price is None:
        return None
    cfg = estimate_settings()
    pc = cfg["providers"].get(provider) or cfg["providers"]["default"]
    tin = (video_sec * pc["video_tokens_per_sec"] + audio_sec * pc["audio_tokens_per_sec"]
           + images * pc["image_tokens"] + text_chars / cfg["chars_per_token"])
    tout = (pc["output_tokens_base"] + pc["output_tokens_per_video_sec"] * video_sec) * _output_scale(task)
    return usd(price, tin, tout)


def estimate_media_analysis_usd(duration_sec: float | None, project_id: int | None = None,
                                requests: int | None = None, sent_sec: float | None = None) -> dict:
    """Pre-run estimate for analysing one media.

    Every pass of ``cost_estimate.media_passes`` (clip analysis, overlay, ...) makes one request per analysis
    segment on the chain's first provider. In ensemble mode the clip-analysis pass adds every other member's
    stage B and the tiebreak on every segment (upper side). A pass whose instruction file does not exist yet is
    left out and named in ``basis["passes_skipped"]``.

    Segments: ``requests`` (the run's planned request count, when known) over ``sent_sec`` (seconds sent to
    the model after the L2 pre-filter); otherwise ``duration x sent_fraction`` split into requests of
    ``typical_request_sec`` (measured on the Gate 1 synthetic run). Returns ``{"estimate_usd", "segments", "basis"}``;
    ``estimate_usd`` is None when a model has no price."""
    from app.core.llm import registry
    from app.core.rules import instructions_dir, load_instruction

    ce = estimate_settings()
    dur = max(0.0, float(duration_sec or 0.0))
    sent = float(sent_sec) if sent_sec is not None else dur * ce["sent_fraction"]
    if requests:
        n = int(requests)
    else:
        n = max(1, math.ceil(sent / ce["typical_request_sec"])) if sent > 0 else 0
    seg = sent / n if n else 0.0
    kf = load_settings("preprocess").get("keyframes")
    passes, skipped, chars = [], [], {}
    for p in ce["media_passes"]:
        if not (instructions_dir() / f"{p['instruction']}.md").is_file():
            skipped.append(p["task"])
            continue
        passes.append(p["task"])
        chars[p["task"]] = len(load_instruction(p["instruction"]).text) + ce["context_chars"]
    rt = registry.resolve_task("clip_analysis", project_id)

    def call(cfg: dict, task: str) -> float | None:
        if cfg.get("input_mode") == "keyframes":
            images = math.ceil(seg / kf["sec_per_keyframe"])
            return estimate_video_call_usd(cfg["provider"], cfg["model"], 0.0, chars[task], images, task)
        return estimate_video_call_usd(cfg["provider"], cfg["model"], seg, chars[task], 0, task)

    first = rt.chain[0]
    calls = [(first, t) for t in passes]
    if rt.mode == "ensemble" and rt.members and "clip_analysis" in passes:
        calls += [(m, "clip_analysis") for m in rt.members if m["provider"] != first["provider"]]
        if rt.tiebreak:
            calls.append((rt.tiebreak, "clip_analysis"))
    per_seg = [call(c, t) for c, t in calls]
    est = None if any(v is None for v in per_seg) else round(n * sum(per_seg), 4)
    return {"estimate_usd": est, "segments": n, "basis": {
        "mode": rt.mode, "calls_per_segment": [f"{c['provider']}/{c['model']}:{t}" for c, t in calls],
        "passes": passes, "passes_skipped": skipped, "sent_sec": round(sent, 1),
        "segments_from": "run plan" if requests else "typical_request_sec",
        "llm_settings_version": load_settings("llm").version}}


# --------------------------------------------------------------------------- ledgers
class Ledger(Protocol):
    kind: str

    def spent(self, scope: str) -> float: ...

    def calls(self, scope: str) -> int: ...

    def add(self, scope: str, amount: float) -> float: ...

    def reset(self, scope: str) -> None: ...


class MemoryLedger:
    """Process-local ledger (tests, or when Redis cannot be reached)."""

    kind = "memory"

    def __init__(self) -> None:
        self._spent: dict[str, float] = {}
        self._calls: dict[str, int] = {}

    def spent(self, scope: str) -> float:
        return self._spent.get(scope, 0.0)

    def calls(self, scope: str) -> int:
        return self._calls.get(scope, 0)

    def add(self, scope: str, amount: float) -> float:
        self._spent[scope] = self.spent(scope) + amount
        self._calls[scope] = self.calls(scope) + 1
        return self._spent[scope]

    def reset(self, scope: str) -> None:
        self._spent.pop(scope, None)
        self._calls.pop(scope, None)


class RedisLedger:
    """Ledger shared by every worker (atomic INCRBYFLOAT); the key expires after ``ledger_ttl_sec``."""

    kind = "redis"

    def __init__(self, conn: Any, ttl_sec: int, prefix: str = "llm_cost:"):
        self._r, self._ttl, self._prefix = conn, ttl_sec, prefix

    def spent(self, scope: str) -> float:
        v = self._r.get(self._prefix + scope)
        return float(v) if v is not None else 0.0

    def calls(self, scope: str) -> int:
        v = self._r.get(self._prefix + "calls:" + scope)
        return int(v) if v is not None else 0

    def add(self, scope: str, amount: float) -> float:
        key, ckey = self._prefix + scope, self._prefix + "calls:" + scope
        total = float(self._r.incrbyfloat(key, amount))
        self._r.incr(ckey)
        self._r.expire(key, self._ttl)
        self._r.expire(ckey, self._ttl)
        return total

    def reset(self, scope: str) -> None:
        self._r.delete(self._prefix + scope)
        self._r.delete(self._prefix + "calls:" + scope)


_fallback_ledger = MemoryLedger()


def default_ledger() -> Ledger:
    c = cap_settings()
    if c.get("ledger") == "redis":
        try:
            from app.core.queue import redis_conn

            conn = redis_conn()
            conn.ping()
            return RedisLedger(conn, int(c["ledger_ttl_sec"]))
        except Exception as e:  # noqa: BLE001 - any Redis failure falls back to a process-local count
            log.warning("cost ledger: Redis unavailable (%s); counting in process memory", e)
    return _fallback_ledger


# --------------------------------------------------------------------------- scope
@dataclass
class Budget:
    scope: str
    cap_usd: float
    ledger: Ledger
    entries: list[dict] = field(default_factory=list)
    refused: int = 0

    def spent(self) -> float:
        return self.ledger.spent(self.scope)

    def remaining(self) -> float:
        return max(0.0, self.cap_usd - self.spent())

    def snapshot(self) -> dict:
        """Trace for the media summary (R8) and the panel cost indicator."""
        return {"scope": self.scope, "cap_usd": self.cap_usd, "spent_usd": round(self.spent(), 6),
                "job_spent_usd": round(sum(e["usd"] for e in self.entries), 6), "calls": len(self.entries),
                "scope_calls": self.ledger.calls(self.scope),
                "refused_calls": self.refused, "ledger": self.ledger.kind,
                "llm_settings_version": load_settings("llm").version, "entries": list(self.entries)}


_active: contextvars.ContextVar[Budget | None] = contextvars.ContextVar("llm_cost_budget", default=None)


@contextmanager
def cost_cap(scope: str, cap_usd: float, ledger: Ledger | None = None) -> Iterator[Budget]:
    b = Budget(scope=scope, cap_usd=float(cap_usd), ledger=ledger or default_ledger())
    token = _active.set(b)
    try:
        yield b
    finally:
        _active.reset(token)


def active() -> Budget | None:
    return _active.get()


def media_scope(media_id: int) -> str:
    """The one scope name for analysing a media: analysis-scoring opens it, the panel reads it."""
    return f"media:{media_id}:analysis"


def media_cost(media_id: int, duration_sec: float | None, project_id: int | None = None,
               stored: dict | None = None, ledger: Ledger | None = None, requests: int | None = None) -> dict:
    """Panel cost field (``MediaOut.cost``): ``{spent_usd, estimate_usd, cap_usd, calls, basis}``.

    ``spent_usd`` and ``calls`` come from the live ledger of ``media_scope(media_id)``. When it holds nothing
    (no counted run yet, or the key expired) they come from ``stored``, the ``Budget.snapshot()`` the
    analysis job saved. Both are None when neither knows (the run predates the cap or never happened), so
    the panel shows "unknown", not $0."""
    led = ledger or default_ledger()
    scope = media_scope(media_id)
    calls = led.calls(scope)
    if calls:
        spent, src = round(led.spent(scope), 4), f"ledger:{led.kind}"
    elif stored and stored.get("calls") is not None:
        spent, calls, src = stored.get("spent_usd"), stored.get("calls"), "stored snapshot"
    else:
        spent, calls, src = None, None, "not counted"
    est = estimate_media_analysis_usd(duration_sec, project_id, requests=requests)
    return {"spent_usd": spent, "estimate_usd": est["estimate_usd"], "cap_usd": media_cap_usd(duration_sec),
            "calls": calls,
            "basis": f"llm.json {load_settings('llm').version} price table; spent from {src}; "
                     f"estimate {est['segments']} segment(s), {est['basis']['mode']} mode, "
                     f"passes: {', '.join(est['basis']['passes'])}"}


def reset_scope(scope: str, ledger: Ledger | None = None) -> None:
    """Forget the spend of ``scope`` (a deliberate re-run by the user starts from zero)."""
    (ledger or default_ledger()).reset(scope)


# --------------------------------------------------------------------------- provider wrapper
class BudgetedProvider:
    """Checks and records the cost of every call of ``inner`` against the active budget."""

    def __init__(self, inner: Any, budget: Budget, provider: str, model: str):
        self._inner, self._budget = inner, budget
        self._provider, self._model = provider, model
        self.name = getattr(inner, "name", provider)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)

    def model_id(self) -> str:
        return self._inner.model_id()

    def supports_video(self) -> bool:
        return self._inner.supports_video()

    def supports_audio(self) -> bool:
        fn = getattr(self._inner, "supports_audio", None)
        return bool(fn()) if callable(fn) else False

    def complete_json(self, *, system: str, parts: list[Part], schema: dict, max_tokens: int = 8000,
                      task: str = "", history: list[tuple[str, str]] | None = None) -> LLMResult:
        b = self._budget
        price = price_per_mtok(self._provider, self._model)
        if price is None:
            if cap_settings().get("unpriced", "skip") == "skip":
                raise LLMUnavailable(f"{self._provider}/{self._model} has no price in the llm.json model catalog; "
                                     f"it cannot be counted against the cost cap of {b.scope}", kind="unpriced")
            price = {"input": 0.0, "output": 0.0}
        est_in, est_out = estimate_tokens(self._provider, parts, history, system, task)
        est = usd(price, est_in, est_out)
        spent = b.spent()
        if spent + est > b.cap_usd:
            b.refused += 1
            raise LLMBudgetExceeded(b.scope, b.cap_usd, spent, est)
        entry = {"task": task, "provider": self._provider, "model": self._model, "ts": round(time.time(), 3),
                 "est_usd": round(est, 6)}
        try:
            result = self._inner.complete_json(system=system, parts=parts, schema=schema, max_tokens=max_tokens,
                                               task=task, history=history)
        except LLMError as e:
            # a refused or unreachable provider is not billed; anything after the request was sent is
            if getattr(e, "kind", "") not in ("missing_key", "auth", "unreachable", "rate_limited",
                                               "cooling_down", "unsupported_input", "unsupported"):
                entry.update(usd=round(est, 6), in_tok=est_in, out_tok=est_out, estimated=True,
                             error=getattr(e, "kind", "error"))
                b.entries.append(entry)
                b.ledger.add(b.scope, est)
            raise
        toks = usage_tokens(result.usage)
        if toks is None:
            cost, (tin, tout), estimated = est, (est_in, est_out), True
        else:
            (tin, tout), estimated = toks, False
            cost = usd(price, tin, tout)
        entry.update(usd=round(cost, 6), in_tok=tin, out_tok=tout, estimated=estimated, log_path=result.log_path)
        b.entries.append(entry)
        b.ledger.add(b.scope, cost)
        result.usage = {**(result.usage or {}), "cost_usd": round(cost, 6)}
        return result


def wrap(provider: Any, cfg: dict | None = None) -> Any:
    """Wrap ``provider`` when a cost scope is active; otherwise return it unchanged."""
    b = _active.get()
    if b is None or isinstance(provider, BudgetedProvider):
        return provider
    name = (cfg or {}).get("provider") or getattr(provider, "name", "")
    model = (cfg or {}).get("model") or provider.model_id()
    return BudgetedProvider(provider, b, name, model)
