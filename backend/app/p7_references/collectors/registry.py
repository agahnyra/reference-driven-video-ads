"""Collector registry: every competitor-content collector, and which of them have their API keys."""
from __future__ import annotations

from .base import Collector
from .meta_ad_library import MetaAdLibraryCollector
from .reddit import RedditCollector
from .x import XCollector


def get_collectors(max_pages: dict[str, int] | None = None) -> list[Collector]:
    """All collectors (enabled or not), in a fixed order.

    ``max_pages`` (platform -> page cap per run, ``config/settings/collection.json``) overrides each collector's
    built-in operational default; it is used by the periodic sampler.
    """
    caps = max_pages or {}

    def kw(platform: str) -> dict[str, int]:
        return {"max_pages": int(caps[platform])} if caps.get(platform) else {}

    return [RedditCollector(**kw("reddit")), XCollector(**kw("x")), MetaAdLibraryCollector(**kw("meta_ad_library"))]


def enabled_platforms() -> list[str]:
    """Platforms whose collector has its keys configured (live API access is opt-in via env)."""
    return [c.platform for c in get_collectors() if c.enabled()]
