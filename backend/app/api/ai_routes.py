"""AI task catalog, per-task model selection and provider health.

Defaults come from config/settings/llm.json; overrides are stored globally (admin) or per project (editor)
in the D8 runtime layer (``app.core.llm.selection``). Key values are never returned.
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.deps import current_user, editor, get_project_or_404
from app.core.db import get_db
from app.core.llm import health, registry, selection
from app.core.rules import load_settings
from app.models import User

router = APIRouter(prefix="/api/ai")


class ModelRef(BaseModel):
    provider: str
    model: str | None = None


class EnsembleIn(BaseModel):
    members: list[ModelRef] | None = None
    tiebreak: ModelRef | None = None


class SelectionIn(BaseModel):
    project_id: int | None = None           # None = global (admin only)
    mode: Literal["single", "ensemble"] | None = None
    chain: list[ModelRef] | None = None
    ensemble: EnsembleIn | None = None


def _model_info(provider: str, model: str) -> dict:
    info = selection.model_catalog().get(provider, {}).get(model, {})
    return {"provider": provider, "model": model, "label": info.get("label", model),
            "inputs": info.get("inputs", []), "usd_per_mtok": info.get("usd_per_mtok"), "price": info.get("price")}


def _ref(cfg: dict | None) -> dict | None:
    return None if cfg is None else {"provider": cfg["provider"], "model": cfg.get("model")}


def _task_out(task: str, project_id: int | None, keys: dict[str, str]) -> dict:
    spec = registry.task_spec(task)
    rt = registry.resolve_task(task, project_id)
    doc = selection.load_doc()
    ens = spec.get("ensemble") or {}
    default = {"mode": spec.get("mode", "single"),
               "chain": [_ref(registry.provider_cfg(task, p)) for p in spec["chain"]],
               "ensemble": ({"members": [_ref(registry.provider_cfg(task, p)) for p in ens.get("members", [])],
                             "tiebreak": _ref(registry.provider_cfg(task, ens["tiebreak"])) if ens.get("tiebreak")
                             else None} if spec.get("ensemble_capable") else None)}
    return {
        "task": task, "label": spec.get("label", task), "kind": spec.get("kind", "llm"),
        "needs": spec.get("needs", []), "ensemble_capable": bool(spec.get("ensemble_capable")),
        "allowed": {p: [_model_info(p, m) for m in models] for p, models in selection.allowed_models(task).items()},
        "default": default,
        "global_override": doc["global"].get(task),
        "project_override": doc["projects"].get(str(project_id), {}).get(task) if project_id is not None else None,
        "effective": {"mode": rt.mode, "chain": [_ref(c) for c in rt.chain],
                      "ensemble": {"members": [_ref(c) for c in rt.members], "tiebreak": _ref(rt.tiebreak)}
                      if spec.get("ensemble_capable") else None,
                      "selection_source": rt.selection_source,
                      "unavailable": sorted({c["provider"] for c in rt.chain + rt.members
                                             if keys.get(c["provider"]) == "empty"})},
    }


def _keys() -> dict[str, str]:
    return {r["provider"]: r["key"] for r in health.provider_status(live=False)}


@router.get("/tasks")
def list_tasks(project_id: int | None = None, db: Session = Depends(get_db), _: User = Depends(current_user)):
    """Every AI task with allowed models, default, overrides and the effective choice."""
    if project_id is not None:
        get_project_or_404(db, project_id)
    keys = _keys()
    return {"settings_version": load_settings("llm").version, "revision": selection.load_doc()["revision"],
            "providers": keys, "tasks": [_task_out(t, project_id, keys) for t in registry.task_names()]}


@router.get("/tasks/{task}")
def get_task(task: str, project_id: int | None = None, db: Session = Depends(get_db),
             _: User = Depends(current_user)):
    if task not in registry.task_names():
        raise HTTPException(404, f"unknown AI task '{task}'")
    if project_id is not None:
        get_project_or_404(db, project_id)
    return _task_out(task, project_id, _keys())


@router.put("/tasks/{task}/selection")
def put_selection(task: str, body: SelectionIn, db: Session = Depends(get_db), user: User = Depends(editor)):
    """Set the user's choice for ``task``. Omitted fields keep the lower layer (project > global > default).
    Global choices need the admin role."""
    if task not in registry.task_names():
        raise HTTPException(404, f"unknown AI task '{task}'")
    if body.project_id is None and user.role != "admin":
        raise HTTPException(403, "global model selection requires role: admin")
    if body.project_id is not None:
        get_project_or_404(db, body.project_id)
    ov = body.model_dump(exclude_none=True, exclude={"project_id"})
    if "ensemble" in ov and body.ensemble is not None:
        ov["ensemble"] = body.ensemble.model_dump(exclude_unset=True)
    if not ov:
        raise HTTPException(422, "nothing to set; use DELETE to clear the override")
    try:
        res = selection.set_override(task, ov, project_id=body.project_id, user_id=user.user_id)
    except selection.SelectionError as e:
        raise HTTPException(422, str(e)) from e
    return {"revision": res["revision"], **_task_out(task, body.project_id, _keys())}


@router.delete("/tasks/{task}/selection")
def delete_selection(task: str, project_id: int | None = None, db: Session = Depends(get_db),
                     user: User = Depends(editor)):
    if task not in registry.task_names():
        raise HTTPException(404, f"unknown AI task '{task}'")
    if project_id is None and user.role != "admin":
        raise HTTPException(403, "global model selection requires role: admin")
    if project_id is not None:
        get_project_or_404(db, project_id)
    res = selection.set_override(task, None, project_id=project_id, user_id=user.user_id)
    return {"revision": res["revision"], **_task_out(task, project_id, _keys())}


@router.get("/selection/history")
def selection_history(project_id: int | None = None, limit: int = Query(50, ge=1, le=500),
                      _: User = Depends(current_user)):
    hist = selection.load_doc()["history"]
    if project_id is not None:
        hist = [h for h in hist if h["scope"] == f"project:{project_id}"]
    return list(reversed(hist[-limit:]))


@router.get("/providers/health")
def providers_health(live: bool = False, _: User = Depends(current_user)):
    """Key set/empty per provider; with ``live=true`` also a free reachability/key check (cached)."""
    return {"providers": health.provider_status(live=live)}
