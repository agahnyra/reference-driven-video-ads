"""Competitor-content collectors (DFD 7.0, Table 3.5 reference success signals). Official APIs only."""
from .base import CollectedItem, Collector, CollectorDisabled, CollectorError, CompetitorSpec
from .meta_ad_library import MetaAdLibraryCollector
from .reddit import RedditCollector
from .registry import enabled_platforms, get_collectors
from .x import XCollector

__all__ = [
    "CollectedItem",
    "Collector",
    "CollectorDisabled",
    "CollectorError",
    "CompetitorSpec",
    "MetaAdLibraryCollector",
    "RedditCollector",
    "XCollector",
    "enabled_platforms",
    "get_collectors",
]
