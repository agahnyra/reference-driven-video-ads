"""X (Twitter) collector: official X API v2 with an app bearer token.

Flow per configured competitor handle (``CompetitorSpec.x_accounts`` = the brand's *own* accounts):
``GET /2/users/by/username/{handle}`` -> user id -> ``GET /2/users/{id}/tweets`` with
``tweet.fields=created_at,public_metrics,attachments``, ``expansions=attachments.media_keys``,
``media.fields=type`` (paged with ``meta.next_token``). Retweets and replies are excluded
(design decision: only the brand's own original posts are content references).

Env: ``X_BEARER_TOKEN`` (required).

Items never carry the handle, user id or tweet text; the permalink uses the handle-free
``https://x.com/i/web/status/{id}`` form (R9, §3.4).
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from .base import (
    MIN_MEDIAN_POPULATION,
    CollectedItem,
    CollectorDisabled,
    CompetitorSpec,
    as_utc,
    env,
    http_get_json,
    median_or_none,
    ratio_to_median,
    utcnow,
)

API_BASE = "https://api.x.com/2"
PAGE_LIMIT = 100  # API maximum for /2/users/{id}/tweets
DEFAULT_MAX_PAGES = 5  # operational limit, not a scoring rule
_METRICS = ("like_count", "retweet_count", "reply_count", "quote_count", "impression_count")


# --------------------------------------------------------------------------- pure helpers
def engagement_rate(metrics: dict[str, Any]) -> float | None:
    """(likes + reposts + replies + quotes) / impressions (Table 3.5 X signal numerator/denominator).

    None when impressions are missing or 0 (rate undefined; the tweet is skipped).
    """
    impressions = float(metrics.get("impression_count") or 0)
    if impressions <= 0:
        return None
    interactions = sum(float(metrics.get(k) or 0) for k in ("like_count", "retweet_count", "reply_count",
                                                            "quote_count"))
    return interactions / impressions


def engagement_vs_account_median(rate: float, account_rates: list[float]) -> float | None:
    """Table 3.5 X signal: engagement rate relative to the account median.

    From Table 3.5: (likes + reposts + replies + quotes) / impressions, divided by the median rate of the
    same account. Design decisions: the account population is the tweets fetched in this collection (the
    tweet itself included); fewer than ``MIN_MEDIAN_POPULATION`` (3) rated tweets, or a median of 0, give None.
    """
    return ratio_to_median(rate, median_or_none(account_rates, MIN_MEDIAN_POPULATION))


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    return as_utc(datetime.fromisoformat(value.replace("Z", "+00:00")))


def media_types(tweet: dict[str, Any], media_by_key: dict[str, str]) -> list[str]:
    keys = (tweet.get("attachments") or {}).get("media_keys") or []
    return [media_by_key[k] for k in keys if k in media_by_key]


def content_hint(types: list[str]) -> str:
    if "video" in types:
        return "video"
    if "animated_gif" in types:
        return "gif"
    if "photo" in types:
        return "image"
    return "text"


# --------------------------------------------------------------------------- collector
class XCollector:
    platform = "x"

    def __init__(self, clock: Callable[[], datetime] = utcnow, max_pages: int = DEFAULT_MAX_PAGES) -> None:
        self._clock = clock
        self._max_pages = max_pages

    def enabled(self) -> bool:
        return bool(env("X_BEARER_TOKEN"))

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {env('X_BEARER_TOKEN')}"}

    def _user_id(self, handle: str) -> str | None:
        payload = http_get_json(f"{API_BASE}/users/by/username/{handle}", headers=self._headers())
        data = payload.get("data") if isinstance(payload, dict) else None
        return str(data["id"]) if data and data.get("id") else None

    def _tweets(self, user_id: str, since: datetime | None) -> tuple[list[dict[str, Any]], dict[str, str]]:
        tweets: list[dict[str, Any]] = []
        media_by_key: dict[str, str] = {}
        token: str | None = None
        for _ in range(self._max_pages):
            params: dict[str, Any] = {
                "max_results": PAGE_LIMIT,
                "tweet.fields": "created_at,public_metrics,attachments",
                "expansions": "attachments.media_keys",
                "media.fields": "type",
                "exclude": "retweets,replies",
            }
            if since is not None:
                params["start_time"] = since.strftime("%Y-%m-%dT%H:%M:%SZ")
            if token:
                params["pagination_token"] = token
            payload = http_get_json(f"{API_BASE}/users/{user_id}/tweets", params=params, headers=self._headers())
            tweets.extend(payload.get("data") or [])
            for m in (payload.get("includes") or {}).get("media") or []:
                if m.get("media_key"):
                    media_by_key[m["media_key"]] = m.get("type") or ""
            token = (payload.get("meta") or {}).get("next_token")
            if not token:
                break
        return tweets, media_by_key

    def collect(self, spec: CompetitorSpec, since: datetime | None = None) -> list[CollectedItem]:
        if not self.enabled():
            raise CollectorDisabled("X collector disabled: X_BEARER_TOKEN not set")
        since = as_utc(since) if since else None
        measured_at = self._clock()
        items: list[CollectedItem] = []
        seen: set[str] = set()
        for handle in spec.x_accounts:
            handle = handle.strip().lstrip("@")
            if not handle:
                continue
            user_id = self._user_id(handle)
            if not user_id:
                continue
            tweets, media_by_key = self._tweets(user_id, since)
            rated = [(t, r) for t in tweets if (r := engagement_rate(t.get("public_metrics") or {})) is not None]
            account_rates = [r for _, r in rated]
            for tweet, rate in rated:
                tid = str(tweet.get("id") or "")
                if not tid or tid in seen:
                    continue
                seen.add(tid)
                metrics = tweet.get("public_metrics") or {}
                raw = {k: float(metrics.get(k) or 0) for k in _METRICS}
                raw["engagement_rate"] = rate
                signals: dict[str, float] = {}
                rel = engagement_vs_account_median(rate, account_rates)
                if rel is not None:
                    signals["engagement_vs_account_median"] = rel
                types = media_types(tweet, media_by_key)
                items.append(CollectedItem(
                    platform=self.platform,
                    external_id=tid,
                    posted_at=parse_time(tweet.get("created_at")),
                    measured_at=measured_at,
                    signals=signals,
                    labels={},
                    raw_metrics=raw,
                    source_url=f"https://x.com/i/web/status/{tid}",
                    has_media="video" in types,
                    content_hint=content_hint(types),
                ))
        return items
