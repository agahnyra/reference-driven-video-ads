"""User model choices per AI task.

Defaults live in config/settings/llm.json (versioned, sourced). User overrides are a runtime layer of D8
(Settings and Instructions), stored as one JSON document in the storage volume:

    storage/settings/model_selection.json
    {"revision": 7,
     "global":   {"clip_analysis": {"mode": "ensemble", ...}},
     "projects": {"3": {"plan_selection": {"chain": [{"provider": "gemini", "model": "..."}]}}},
     "history":  [{"ts": ..., "user_id": 1, "scope": "project:3", "task": "...", "old": {...}, "new": {...}}]}

No ERD table or field is added (D8 is not a DB table, ERD note). Every change is appended to ``history``
(R8), and the model id actually used is still stored on each output record.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

from app.core import storage
from app.core.rules import load_settings

REL_PATH = "settings/model_selection.json"
_lock = threading.Lock()


class SelectionError(ValueError):
    pass


def _path():
    return storage.abspath(REL_PATH)


def load_doc() -> dict:
    p = _path()
    if not p.is_file():
        return {"revision": 0, "global": {}, "projects": {}, "history": []}
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc.setdefault("revision", 0)
    doc.setdefault("global", {})
    doc.setdefault("projects", {})
    doc.setdefault("history", [])
    return doc


def _save(doc: dict) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def overrides_for(task: str, project_id: int | None) -> list[tuple[str, dict]]:
    """[(scope, override)] in application order: global first, then project."""
    doc = load_doc()
    out: list[tuple[str, dict]] = []
    if task in doc["global"]:
        out.append(("global", doc["global"][task]))
    if project_id is not None:
        ov = doc["projects"].get(str(project_id), {}).get(task)
        if ov:
            out.append(("project", ov))
    return out


# --------------------------------------------------------------------------- catalog
def model_catalog() -> dict:
    return load_settings("llm").get("models")


def allowed_models(task: str) -> dict[str, list[str]]:
    """provider -> model ids allowed for ``task``: the task's providers, and of their catalog models those
    whose inputs cover the task's needs (deterministic, from settings)."""
    from app.core.llm.registry import task_spec

    spec = task_spec(task)
    needs = set(spec.get("needs", []))
    cat = model_catalog()
    out: dict[str, list[str]] = {}
    for prov in spec["providers"]:
        models = [m for m, info in cat.get(prov, {}).items()
                  if needs <= set(info.get("inputs", [])) and spec.get("kind", "llm") == info.get("kind", "llm")
                  and not info.get("retired")]
        if models:
            out[prov] = models
    return out


def _norm_ref(task: str, ref: Any, allowed: dict[str, list[str]]) -> dict:
    if isinstance(ref, str):
        ref = {"provider": ref}
    if not isinstance(ref, dict) or "provider" not in ref:
        raise SelectionError(f"{task}: each entry needs a 'provider'")
    prov = ref["provider"]
    if prov not in allowed:
        raise SelectionError(f"{task}: provider '{prov}' is not allowed (allowed: {sorted(allowed)})")
    model = ref.get("model")
    if model is not None and model not in allowed[prov]:
        raise SelectionError(f"{task}: model '{model}' is not allowed for {prov} (allowed: {allowed[prov]})")
    return {"provider": prov, **({"model": model} if model else {})}


def validate_override(task: str, ov: dict) -> dict:
    """Return the normalised override or raise SelectionError. Unknown keys are rejected."""
    from app.core.llm.registry import task_spec

    spec = task_spec(task)
    if not isinstance(ov, dict):
        raise SelectionError(f"{task}: override must be an object")
    extra = set(ov) - {"mode", "chain", "ensemble"}
    if extra:
        raise SelectionError(f"{task}: unknown field(s) {sorted(extra)}")
    allowed = allowed_models(task)
    out: dict = {}
    if "mode" in ov:
        if ov["mode"] not in ("single", "ensemble"):
            raise SelectionError(f"{task}: mode must be 'single' or 'ensemble'")
        if ov["mode"] == "ensemble" and not spec.get("ensemble_capable"):
            raise SelectionError(f"{task}: ensemble is only offered for fixed-choice indicator tasks")
        out["mode"] = ov["mode"]
    if "chain" in ov:
        chain = [_norm_ref(task, r, allowed) for r in ov["chain"] or []]
        if not chain:
            raise SelectionError(f"{task}: chain must not be empty")
        if len({c["provider"] for c in chain}) != len(chain):
            raise SelectionError(f"{task}: a provider may appear only once in the chain")
        out["chain"] = chain
    if "ensemble" in ov:
        if not spec.get("ensemble_capable"):
            raise SelectionError(f"{task}: ensemble is only offered for fixed-choice indicator tasks")
        ens = ov["ensemble"] or {}
        extra = set(ens) - {"members", "tiebreak"}
        if extra:
            raise SelectionError(f"{task}: unknown ensemble field(s) {sorted(extra)}")
        e: dict = {}
        if "members" in ens:
            members = [_norm_ref(task, r, allowed) for r in ens["members"] or []]
            if len(members) < 2 or len({m["provider"] for m in members}) != len(members):
                raise SelectionError(f"{task}: an ensemble needs at least two different providers")
            e["members"] = members
        if "tiebreak" in ens:
            e["tiebreak"] = _norm_ref(task, ens["tiebreak"], allowed) if ens["tiebreak"] else None
        out["ensemble"] = e
    return out


def set_override(task: str, override: dict | None, *, project_id: int | None, user_id: int | None) -> dict:
    """Store (or with ``None`` clear) the override for ``task`` at global or project scope."""
    from app.core.llm.registry import task_spec

    task_spec(task)
    norm = validate_override(task, override) if override else None
    with _lock:
        doc = load_doc()
        bucket = doc["global"] if project_id is None else doc["projects"].setdefault(str(project_id), {})
        old = bucket.get(task)
        if norm:
            bucket[task] = norm
        else:
            bucket.pop(task, None)
        if project_id is not None and not bucket:
            doc["projects"].pop(str(project_id), None)
        doc["revision"] += 1
        doc["history"].append({"ts": time.time(), "revision": doc["revision"], "user_id": user_id,
                               "scope": "global" if project_id is None else f"project:{project_id}",
                               "task": task, "old": old, "new": norm,
                               "llm_settings_version": load_settings("llm").version})
        _save(doc)
    return {"revision": doc["revision"], "override": norm}
