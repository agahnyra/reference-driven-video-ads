"""File storage abstraction (local volume). Paths stored in the DB are relative to STORAGE_ROOT."""
from __future__ import annotations

import shutil
from pathlib import Path

from app.core.config import get_env


def root() -> Path:
    r = Path(get_env().storage_root)
    r.mkdir(parents=True, exist_ok=True)
    return r


def abspath(rel: str | Path) -> Path:
    p = (root() / rel).resolve()
    if root().resolve() not in p.parents and p != root().resolve():
        raise ValueError("path escapes storage root")
    return p


def ensure_dir(rel: str | Path) -> Path:
    p = abspath(rel)
    p.mkdir(parents=True, exist_ok=True)
    return p


def relpath(p: Path) -> str:
    return p.resolve().relative_to(root().resolve()).as_posix()


def save_stream(rel: str, stream, chunk: int = 1 << 20) -> Path:
    dest = abspath(rel)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as f:
        shutil.copyfileobj(stream, f, chunk)
    return dest
