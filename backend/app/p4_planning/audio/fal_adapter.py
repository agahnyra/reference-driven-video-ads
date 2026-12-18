"""Thin bridge to the shared Fal.AI client ``app.core.fal`` (auth, queue, download into storage, cost estimate and
call archive). Audio code calls only these helpers, so the client can change without touching the audio features.
Tests use ``app.core.fal.set_fal_override(FakeFal(...))``."""
from __future__ import annotations

from typing import Any


class FalUnavailable(RuntimeError):
    pass


def enabled() -> bool:
    from app.core import fal

    return fal._override is not None or bool(fal.fal_key())


def run(model: str, arguments: dict, task: str, download_dir: str):
    """Submit through the queue, wait, download every result file under ``download_dir`` (storage-relative).
    Returns ``app.core.fal.FalResult`` (data, files[].local_path, request_id, usage with the cost estimate)."""
    from app.core.fal import get_fal

    if not enabled():
        raise FalUnavailable("FAL_KEY is not set")
    return get_fal().run(model, arguments, task=task, download_dir=download_dir)


def audio_file(res: Any, keys: tuple[str, ...] = ("audio", "audio_file")) -> str | None:
    """Storage-relative path of the downloaded audio file of a Fal result (first file under one of ``keys``)."""
    files = list(getattr(res, "files", []) or [])
    for k in keys:
        for f in files:
            if f.local_path and (f.key or "").split(".")[0].split("[")[0] == k:
                return f.local_path
    return next((f.local_path for f in files if f.local_path), None)


def model_for(task: str, project_id: int | None = None) -> str:
    """The Fal model chosen for a Fal task in llm.json, including user overrides."""
    return selection_for(task, project_id)["model"]


def selection_for(task: str, project_id: int | None = None) -> dict:
    """{"model", "selection_source" (default | global | project), "llm_settings_version"} for the audio meta (R8)."""
    from app.core.llm.registry import resolve_task

    rt = resolve_task(task, project_id)
    if not rt.chain:
        raise FalUnavailable(f"no model configured for {task}")
    return {"model": rt.chain[0]["model"], "selection_source": rt.selection_source,
            "llm_settings_version": rt.settings_version}
