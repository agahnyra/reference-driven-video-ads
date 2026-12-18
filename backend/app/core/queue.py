"""Background jobs (RQ on Redis)."""
from __future__ import annotations

from functools import lru_cache

from redis import Redis
from rq import Queue

from app.core.config import get_env


@lru_cache
def redis_conn() -> Redis:
    return Redis.from_url(get_env().redis_url)


def queue(name: str = "default") -> Queue:
    return Queue(name, connection=redis_conn(), default_timeout=3600)


def enqueue(func_path: str, *args, **kwargs):
    """Enqueue by dotted path so the API process does not import heavy media libraries."""
    return queue().enqueue(func_path, *args, **kwargs)
