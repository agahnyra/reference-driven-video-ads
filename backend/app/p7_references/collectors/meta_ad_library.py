"""Meta Ad Library collector: official Graph API ``ads_archive`` endpoint (no scraping).

``GET https://graph.facebook.com/{version}/ads_archive`` with ``search_page_ids`` (the competitor's
``meta_page_ids``, at most 10 per request), ``ad_reached_countries``, ``ad_type=ALL`` (marked required in the
reference), ``ad_active_status=ALL`` and ``fields=id,ad_delivery_start_time,ad_delivery_stop_time,
ad_snapshot_url,ad_creative_bodies,ad_creative_link_titles,page_id``. Pages are followed through ``paging.next``.
Parameter and field names were checked against the official ``ads_archive`` / ``ArchivedAd`` references in
December 2026.

Env: ``META_ACCESS_TOKEN`` (required; ``META_ADLIB_ACCESS_TOKEN`` from ``.env.example`` is accepted as a
fallback), ``META_GRAPH_VERSION`` (default ``v25.0``: v21.0 expires on 2027-01-21, v25.0 on 2028-07-29),
``META_AD_COUNTRIES`` (comma-separated ISO codes or ``ALL``, default ``TR``).

Coverage note: for ads that are *not* about social issues, elections or politics, the Ad Library API
only returns ads delivered in the EU (DSA transparency). With the default ``TR`` such commercial ads may
come back empty; add EU countries (e.g. ``META_AD_COUNTRIES=TR,DE,NL``) to cover competitors that also
advertise in the EU.

The API returns no media files, only ``ad_snapshot_url``; the user opens it and adds the media manually
(``has_media`` is always False). The access token Meta embeds in ``ad_snapshot_url`` and ``paging.next``
is stripped and never stored or logged.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any

from .base import (
    CollectedItem,
    CollectorDisabled,
    CompetitorSpec,
    as_utc,
    env,
    http_get_json,
    split_url,
    strip_secrets,
    utcnow,
)

GRAPH_BASE = "https://graph.facebook.com"
DEFAULT_GRAPH_VERSION = "v25.0"  # Graph API version lifetimes: research doc
DEFAULT_COUNTRIES = ["TR"]
FIELDS = "id,ad_delivery_start_time,ad_delivery_stop_time,ad_snapshot_url,ad_creative_bodies," \
         "ad_creative_link_titles,page_id"
PAGE_IDS_PER_REQUEST = 10  # API limit for search_page_ids
PAGE_LIMIT = 100  # operational
DEFAULT_MAX_PAGES = 20  # operational limit, not a scoring rule


# --------------------------------------------------------------------------- pure helpers
def parse_meta_time(value: str | None) -> datetime | None:
    """Graph returns either a date (``2024-05-01``) or a timestamp (``2019-03-05T08:00:00+0000``)."""
    if not value:
        return None
    value = value.strip()
    if len(value) == 10:
        return datetime.combine(date.fromisoformat(value), datetime.min.time(), tzinfo=UTC)
    value = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", value.replace("Z", "+00:00"))
    return as_utc(datetime.fromisoformat(value))


def days_active(start: datetime | None, stop: datetime | None, measured_at: datetime) -> float | None:
    """Table 3.5 Meta signal: number of days the ad has been running.

    From Table 3.5: days active (a long-running ad is one the advertiser keeps paying for).
    Formula: (``ad_delivery_stop_time`` or ``measured_at`` for still-running ads) - ``ad_delivery_start_time``,
    in days (fractional for running ads). Design decisions: date-only API values are read as 00:00 UTC; the
    difference is not made inclusive; a stop time later than ``measured_at`` (scheduled end) counts up to
    ``measured_at``; a missing start gives None; negative spans are clamped to 0.
    """
    if start is None:
        return None
    end = min(as_utc(stop), as_utc(measured_at)) if stop else measured_at
    return max(0.0, (as_utc(end) - as_utc(start)).total_seconds() / 86400)


def _norm(texts: list[str] | None) -> str:
    return " | ".join(re.sub(r"\s+", " ", t).strip().casefold() for t in (texts or []) if t and t.strip())


def creative_key(ad: dict[str, Any]) -> tuple[str, str] | None:
    """Normalised (creative bodies, link titles); None when the ad has no creative text at all."""
    body, title = _norm(ad.get("ad_creative_bodies")), _norm(ad.get("ad_creative_link_titles"))
    return (body, title) if body or title else None


def same_creative_counts(ads: list[dict[str, Any]]) -> dict[str, int]:
    """Table 3.5 Meta label (kept separate, not in the score): number of ads using the same creative.

    Design decision: the API gives no creative/media id, so "same creative" is approximated as ads of the
    same ``page_id`` whose creative bodies and link titles are equal after normalisation (whitespace
    collapsed, case-folded). The count includes the ad itself and only covers the ads fetched in this
    collection (a lower bound). Ads without any creative text are not grouped (count 1).
    """
    keys = {str(a["id"]): (str(a.get("page_id") or ""), k) for a in ads if a.get("id") and (k := creative_key(a))}
    counts = Counter(keys.values())
    return {str(a["id"]): (counts[keys[str(a["id"])]] if str(a["id"]) in keys else 1) for a in ads if a.get("id")}


def countries() -> list[str]:
    raw = env("META_AD_COUNTRIES")
    codes = [c.strip().upper() for c in raw.split(",") if c.strip()] if raw else []
    return codes or list(DEFAULT_COUNTRIES)


# --------------------------------------------------------------------------- collector
class MetaAdLibraryCollector:
    platform = "meta_ad_library"

    def __init__(self, clock: Callable[[], datetime] = utcnow, max_pages: int = DEFAULT_MAX_PAGES) -> None:
        self._clock = clock
        self._max_pages = max_pages

    @staticmethod
    def _token() -> str:
        return env("META_ACCESS_TOKEN") or env("META_ADLIB_ACCESS_TOKEN")

    def enabled(self) -> bool:
        return bool(self._token())

    def _fetch(self, page_ids: list[str], since: datetime | None) -> list[dict[str, Any]]:
        version = env("META_GRAPH_VERSION", DEFAULT_GRAPH_VERSION)
        url = f"{GRAPH_BASE}/{version}/ads_archive"
        params: dict[str, Any] = {
            "search_page_ids": ",".join(page_ids),
            "ad_reached_countries": "[" + ",".join(f'"{c}"' for c in countries()) + "]",
            "ad_type": "ALL",
            "ad_active_status": "ALL",
            "fields": FIELDS,
            "limit": PAGE_LIMIT,
        }
        if since is not None:
            params["ad_delivery_date_min"] = since.date().isoformat()
        ads: list[dict[str, Any]] = []
        for _ in range(self._max_pages):
            payload = http_get_json(url, params={**params, "access_token": self._token()})
            ads.extend(payload.get("data") or [])
            nxt = (payload.get("paging") or {}).get("next")
            if not nxt:
                break
            # The next URL carries every query parameter (incl. the token): split it, drop the token, re-send it.
            url, params = split_url(nxt)
        return ads

    def collect(self, spec: CompetitorSpec, since: datetime | None = None) -> list[CollectedItem]:
        if not self.enabled():
            raise CollectorDisabled("Meta Ad Library collector disabled: META_ACCESS_TOKEN not set")
        page_ids = [p.strip() for p in spec.meta_page_ids if p and p.strip()]
        if not page_ids:
            return []
        since = as_utc(since) if since else None
        measured_at = self._clock()
        ads: list[dict[str, Any]] = []
        seen: set[str] = set()
        for i in range(0, len(page_ids), PAGE_IDS_PER_REQUEST):
            for ad in self._fetch(page_ids[i:i + PAGE_IDS_PER_REQUEST], since):
                aid = str(ad.get("id") or "")
                if aid and aid not in seen:
                    seen.add(aid)
                    ads.append(ad)
        same = same_creative_counts(ads)
        items: list[CollectedItem] = []
        for ad in ads:
            aid = str(ad["id"])
            start = parse_meta_time(ad.get("ad_delivery_start_time"))
            stop = parse_meta_time(ad.get("ad_delivery_stop_time"))
            signals: dict[str, float] = {}
            days = days_active(start, stop, measured_at)
            if days is not None:
                signals["days_active"] = days
            raw = dict(signals)
            raw["is_active"] = 0.0 if stop and stop <= measured_at else 1.0
            snapshot = ad.get("ad_snapshot_url")
            items.append(CollectedItem(
                platform=self.platform,
                external_id=aid,
                posted_at=start,
                measured_at=measured_at,
                signals=signals,
                labels={"same_creative_ads": float(same.get(aid, 1))},
                raw_metrics=raw,
                source_url=strip_secrets(snapshot) if snapshot else None,
                has_media=False,
                content_hint=None,
            ))
        return items
