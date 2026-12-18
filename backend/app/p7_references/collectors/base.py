"""Shared types for the competitor-content collectors (DFD 7.0, UC on reference collection, Table 3.5).

Rules that apply to every collector (report §3.4, R9):
- Official APIs only, no scraping.
- Returned items never carry the user name of the person who posted the content (no ``author`` /
  ``username`` fields); the item id, timestamps, metrics and a permalink are enough.
- Secrets are read from the environment at call time and never logged, printed or put into errors.
- A collector without its keys stays disabled: ``enabled()`` is False and ``collect`` raises
  :class:`CollectorDisabled`.

Collectors return *signals* (inputs of the Table 3.5 reference success score) and raw metrics. Percentiles,
the weighted score and persistence are computed elsewhere (``app.p7_references.scoring``).
"""
from __future__ import annotations

import os
import statistics
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from app.core.rules import load_settings

# Operational HTTP timeout in seconds (not a scoring rule).
HTTP_TIMEOUT_S = 30.0

# Smallest comparison population for the "relative to the median" signals of Table 3.5
# (Reddit subreddit-hour median, X account median). Design decision: a median of fewer than three
# posts is too unstable to normalise against, so the signal is left out instead.
MIN_MEDIAN_POPULATION: int = load_settings("references").get("median_min_population")  # T3.5, design decision

# Query parameters that may carry a secret and must never leave this module in a URL or error.
_SECRET_PARAMS = {"access_token", "client_secret", "token"}


@dataclass
class CompetitorSpec:
    """The ERD COMPETITOR fields the collectors need."""

    brand_name: str
    product_name: str | None
    meta_page_ids: list[str] = field(default_factory=list)
    subreddits: list[str] = field(default_factory=list)
    x_accounts: list[str] = field(default_factory=list)


@dataclass
class CollectedItem:
    platform: str  # "reddit" | "x" | "meta_ad_library"
    external_id: str  # post / tweet / ad archive id (NOT a user name)
    posted_at: datetime | None  # timezone-aware UTC
    measured_at: datetime  # when the metrics were read
    signals: dict[str, float]  # success-score signals (Table 3.5 names); may be partial
    labels: dict[str, float]  # separate labels (meta: same_creative_ads)
    raw_metrics: dict[str, float]
    source_url: str | None  # permalink / ad_snapshot_url (secrets stripped)
    has_media: bool  # whether the post itself carries video (meta: always False -> manual)
    content_hint: str | None  # e.g. "video" / "image" / reddit link flair; may be None


@runtime_checkable
class Collector(Protocol):
    platform: str

    def enabled(self) -> bool: ...

    def collect(self, spec: CompetitorSpec, since: datetime | None = None) -> list[CollectedItem]: ...


class CollectorDisabled(RuntimeError):
    """Raised by ``collect`` when the collector's API keys are not configured."""


class CollectorError(RuntimeError):
    """An API call failed. The message never contains secrets (no tokens, no query strings)."""


# --------------------------------------------------------------------------- helpers
def env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def utcnow() -> datetime:
    return datetime.now(UTC)


def as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def strip_secrets(url: str) -> str:
    """Remove secret query parameters (e.g. ``access_token``) from a URL."""
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k not in _SECRET_PARAMS]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def split_url(url: str) -> tuple[str, dict[str, str]]:
    """URL -> (URL without query, query params without secrets).

    httpx >= 0.28 *replaces* a URL's query string when ``params`` is passed, so a paging URL returned by
    an API is split and its parameters re-sent explicitly.
    """
    parts = urlsplit(url)
    params = {k: v for k, v in parse_qsl(parts.query, keep_blank_values=True) if k not in _SECRET_PARAMS}
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", "")), params


def _safe_where(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.netloc}{parts.path}"


def _check(resp: httpx.Response, url: str) -> Any:
    if resp.status_code >= 400:
        # Only host + path: the query string or the body could echo a token.
        raise CollectorError(f"HTTP {resp.status_code} from {_safe_where(url)}")
    try:
        return resp.json()
    except ValueError as exc:
        raise CollectorError(f"invalid JSON from {_safe_where(url)}") from exc


def http_get_json(url: str, *, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> Any:
    try:
        resp = httpx.get(url, params=params, headers=headers, timeout=HTTP_TIMEOUT_S)
    except httpx.HTTPError as exc:
        raise CollectorError(f"request to {_safe_where(url)} failed: {type(exc).__name__}") from None
    return _check(resp, url)


def http_post_json(url: str, *, data: dict[str, Any] | None = None, headers: dict[str, str] | None = None,
                   auth: tuple[str, str] | None = None) -> Any:
    try:
        resp = httpx.post(url, data=data, headers=headers, auth=auth, timeout=HTTP_TIMEOUT_S)
    except httpx.HTTPError as exc:
        raise CollectorError(f"request to {_safe_where(url)} failed: {type(exc).__name__}") from None
    return _check(resp, url)


def median_or_none(values: Iterable[float], min_n: int = MIN_MEDIAN_POPULATION) -> float | None:
    vals = list(values)
    if len(vals) < min_n:
        return None
    return float(statistics.median(vals))


def ratio_to_median(value: float, median: float | None) -> float | None:
    """value / median; None when there is no median or it is not positive (ratio undefined)."""
    if median is None or median <= 0:
        return None
    return float(value) / median
