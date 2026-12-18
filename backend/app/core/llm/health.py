"""Provider availability: key set/empty and, on request, a free reachability/key check.

Key values are never returned, logged or compared beyond "set"/"empty". Live checks use
metadata endpoints that do not generate anything (Gemini models.get, Anthropic models.list, fal pricing
lookup); GLM has no documented metadata endpoint, so only the host is probed. Results are cached in-process
for ``llm.json → health.cache_sec``.
"""
from __future__ import annotations

import time
from typing import Any

import httpx

from app.core.llm.registry import key_for, task_names, task_spec
from app.core.rules import load_settings

_cache: dict[str, tuple[float, dict]] = {}


def _default_model(provider: str) -> str | None:
    for t in task_names():
        spec = task_spec(t)
        if provider in spec["providers"]:
            return spec["providers"][provider].get("model")
    return None


def _probe(provider: str, timeout: float) -> dict[str, Any]:
    key = key_for(provider)
    model = _default_model(provider)
    if provider == "gemini":
        from google import genai
        from google.genai import errors, types

        client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(timeout * 1000)))
        try:
            m = client.models.get(model=model)
            return {"reachable": True, "key_valid": True, "detail": f"model {getattr(m, 'name', model)} available"}
        except errors.APIError as e:
            code = getattr(e, "code", 0) or 0
            if code in (400, 401, 403) and "key" in str(e).lower():
                return {"reachable": True, "key_valid": False, "detail": f"key rejected (HTTP {code})"}
            if code == 404:
                return {"reachable": True, "key_valid": True, "detail": f"model {model} not found"}
            return {"reachable": code < 500, "key_valid": None, "detail": f"HTTP {code}"}
    if provider == "anthropic":
        import anthropic

        try:
            anthropic.Anthropic(api_key=key, timeout=timeout).models.list(limit=1)
            return {"reachable": True, "key_valid": True, "detail": "models.list ok"}
        except anthropic.AuthenticationError:
            return {"reachable": True, "key_valid": False, "detail": "key rejected"}
        except anthropic.APIConnectionError as e:
            return {"reachable": False, "key_valid": None, "detail": type(e).__name__}
    if provider == "glm":
        endpoint = load_settings("llm").get("providers")["glm"]["endpoint"]
        r = httpx.get(endpoint.rsplit("/", 2)[0] + "/models", timeout=timeout,
                      headers={"Authorization": f"Bearer {key}"})
        if r.status_code in (401, 403):
            return {"reachable": True, "key_valid": False, "detail": f"key rejected (HTTP {r.status_code})"}
        return {"reachable": r.status_code < 500, "key_valid": True if r.status_code == 200 else None,
                "detail": f"HTTP {r.status_code}"}
    if provider == "fal":
        # status of a non-existent request: 401 = key rejected, 404 = authenticated (free, nothing runs)
        app = "/".join((model or "").split("/")[:2])  # queue routes use owner/app, not the sub-path
        r = httpx.get(f"https://queue.fal.run/{app}/requests/00000000-0000-0000-0000-000000000000/status",
                      timeout=timeout, headers={"Authorization": f"Key {key}"})
        if r.status_code in (401, 403):
            return {"reachable": True, "key_valid": False, "detail": f"key rejected (HTTP {r.status_code})"}
        return {"reachable": r.status_code < 500, "key_valid": True if r.status_code in (200, 404) else None,
                "detail": f"HTTP {r.status_code}"}
    return {"reachable": None, "key_valid": None, "detail": "no check for this provider"}


def provider_status(live: bool = False) -> list[dict]:
    cfg = load_settings("llm").get("health")
    providers = load_settings("llm").get("providers")
    out = []
    for name, pcfg in providers.items():
        key_set = bool(key_for(name))
        row: dict[str, Any] = {"provider": name, "key_env": pcfg.get("key_env"), "key": "set" if key_set else "empty",
                               "reachable": None, "key_valid": None, "detail": "", "checked_at": None,
                               "tasks": [t for t in task_names() if name in task_spec(t)["providers"]]}
        if not key_set:
            row["detail"] = "key is empty; tasks skip this provider"
        elif live:
            hit = _cache.get(name)
            if hit and time.time() - hit[0] < cfg["cache_sec"]:
                row.update(hit[1])
            else:
                t0 = time.monotonic()
                try:
                    res = _probe(name, cfg["timeout_sec"])
                except Exception as e:  # network errors: unreachable, never the key
                    res = {"reachable": False, "key_valid": None, "detail": type(e).__name__}
                res["latency_ms"] = round((time.monotonic() - t0) * 1000)
                res["checked_at"] = time.time()
                _cache[name] = (time.time(), res)
                row.update(res)
        out.append(row)
    return out


def clear_cache() -> None:
    _cache.clear()
