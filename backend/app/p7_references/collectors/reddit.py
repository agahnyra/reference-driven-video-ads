"""Reddit collector: official Reddit OAuth API, app-only (client-credentials) access.

Flow: ``POST https://www.reddit.com/api/v1/access_token`` (HTTP basic auth with the app's client id and
secret, ``grant_type=client_credentials``) -> bearer token -> ``GET https://oauth.reddit.com/r/{sub}/new``
(Listing JSON, paged with ``after``). Every request sends a descriptive User-Agent (``REDDIT_USER_AGENT``;
the default carries no personal data), as Reddit's API rules require. Reddit asks for the form
``<platform>:<app id>:<version> (by /u/<developer account>)``; the contact is the *developer's* own account, set by
the user in ``.env`` (never a competitor's or poster's name). App-only tokens live one hour and have no refresh token;
the free tier allows about 100 queries per minute per OAuth client id.

Env: ``REDDIT_CLIENT_ID``, ``REDDIT_CLIENT_SECRET`` (both required), ``REDDIT_USER_AGENT`` (optional).

The ``/new`` listing of each configured subreddit is read once; it serves two purposes:
1. posts that mention the competitor brand or product (title or selftext, case-insensitive, whole word)
   become :class:`CollectedItem` s;
2. *all* fetched posts of the subreddit form the comparison population of
   ``score_vs_subreddit_hour_median``.

The ``author`` field (and every other user-name field) is dropped on parsing and never returned (R9, §3.4).
"""
from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from .base import (
    MIN_MEDIAN_POPULATION,
    CollectedItem,
    CollectorDisabled,
    CollectorError,
    CompetitorSpec,
    as_utc,
    env,
    http_get_json,
    http_post_json,
    median_or_none,
    ratio_to_median,
    utcnow,
)

TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
API_BASE = "https://oauth.reddit.com"
DEFAULT_USER_AGENT = "python:mis492-reference-collector:v0.1 (academic research)"
PAGE_LIMIT = 100  # Reddit listing maximum per request
DEFAULT_MAX_PAGES = 10  # /new exposes about 1000 posts; operational limit, not a scoring rule
GROWTH_WINDOW = timedelta(hours=24)  # Table 3.5: "score growth in the first 24 h"

_VIDEO_HINTS = {"hosted:video", "rich:video"}

# Fields kept from a Reddit post. Anything else (author, author_fullname, ...) is discarded on parsing.
_KEEP = ("id", "name", "title", "selftext", "score", "num_comments", "upvote_ratio", "created_utc",
         "permalink", "is_video", "post_hint", "link_flair_text")

SampleHistory = Callable[[str], list[tuple[datetime, float]]]


# --------------------------------------------------------------------------- pure helpers
def _created(post: dict[str, Any]) -> datetime | None:
    ts = post.get("created_utc")
    return datetime.fromtimestamp(float(ts), tz=UTC) if ts is not None else None


def score_vs_subreddit_hour_median(post: dict[str, Any], same_sub_posts: list[dict[str, Any]]) -> float | None:
    """Table 3.5 Reddit signal: score / median score of posts in the same subreddit posted in the same hour.

    ``post`` and ``same_sub_posts`` are Reddit post dicts (``created_utc``, ``score``, optional ``id``).
    The comparison group is the posts of ``same_sub_posts`` created in the same UTC hour of day (0-23, ±0 h)
    as ``post``, excluding ``post`` itself.

    From Table 3.5: the ratio to the median score of same-subreddit, same-hour posts (popularity relative
    to similar posts, report §2.4). Design decisions: "same hour" is the UTC hour of day; the population is
    the posts fetched from the subreddit's ``/new`` listing (a sample of recent posts, not the whole history);
    the post itself is excluded; fewer than ``MIN_MEDIAN_POPULATION`` (3) comparison posts, or a median
    <= 0 (ratio undefined), give None.
    """
    created = _created(post)
    if created is None:
        return None
    own_id = post.get("id")
    peers = [
        float(p.get("score") or 0)
        for p in same_sub_posts
        if (own_id is None or p.get("id") != own_id)
        and (c := _created(p)) is not None
        and c.hour == created.hour
    ]
    return ratio_to_median(float(post.get("score") or 0), median_or_none(peers, MIN_MEDIAN_POPULATION))


def score_growth_24h(samples: list[tuple[datetime, float]], posted_at: datetime,
                     baseline: float | None = None) -> float | None:
    """Table 3.5 Reddit signal: score growth in the first 24 hours after posting.

    ``samples`` are (measured_at, score) readings of one post. Only readings taken within 24 h of
    ``posted_at`` count. Result = score at the last such reading minus the first reading's score;
    None if there is no reading within 24 h.

    Approximation (design decision): the API exposes only the *current* score, so true growth over
    exactly [posted_at, posted_at + 24 h] is known only if the post was measured at both ends. We use the
    readings the system actually took: the last in-window reading stands in for the 24 h score and the
    first reading for the starting score. When ``baseline`` is given it is used as an implicit first
    reading at ``posted_at`` (the collector passes 0.0: a new post starts with a net score of about zero,
    so a single in-window reading then yields "score reached within 24 h"). Posts first seen after their
    first 24 h therefore have no value, and growth is under-estimated if the last reading is taken well
    before the 24 h mark.
    """
    posted_at = as_utc(posted_at)
    end = posted_at + GROWTH_WINDOW
    window = sorted((as_utc(t), float(s)) for t, s in samples if posted_at <= as_utc(t) <= end)
    if not window:
        return None
    first = baseline if baseline is not None else window[0][1]
    return window[-1][1] - first


def mentions(text: str, terms: list[str]) -> bool:
    """Whole-word, case-insensitive match of any term (design decision: avoids 'Ace' matching 'place')."""
    for term in terms:
        term = term.strip()
        if term and re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, flags=re.IGNORECASE):
            return True
    return False


def brand_terms(spec: CompetitorSpec) -> list[str]:
    return [t for t in (spec.brand_name, spec.product_name) if t and t.strip()]


def content_hint(post: dict[str, Any]) -> str | None:
    """Media type when Reddit reports one ("video"/"image"), otherwise the link flair (may be None)."""
    if post.get("is_video") or post.get("post_hint") in _VIDEO_HINTS:
        return "video"
    if post.get("post_hint") == "image":
        return "image"
    flair = post.get("link_flair_text")
    return flair.strip() if isinstance(flair, str) and flair.strip() else None


def parse_listing(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    """Reddit Listing JSON -> (posts with only the kept fields, ``after`` cursor)."""
    data = payload.get("data") or {}
    posts = []
    for child in data.get("children") or []:
        if child.get("kind") != "t3":
            continue
        raw = child.get("data") or {}
        posts.append({k: raw.get(k) for k in _KEEP})
    return posts, data.get("after")


# --------------------------------------------------------------------------- collector
class RedditCollector:
    platform = "reddit"

    def __init__(self, history: SampleHistory | None = None, clock: Callable[[], datetime] = utcnow,
                 max_pages: int = DEFAULT_MAX_PAGES) -> None:
        """``history(external_id)`` may return earlier (measured_at, score) samples stored by the caller;
        they make ``score_growth_24h`` use the last in-window reading of repeated collections."""
        self._history = history
        self._clock = clock
        self._max_pages = max_pages

    def enabled(self) -> bool:
        return bool(env("REDDIT_CLIENT_ID") and env("REDDIT_CLIENT_SECRET"))

    def _user_agent(self) -> str:
        return env("REDDIT_USER_AGENT", DEFAULT_USER_AGENT)

    def _token(self) -> str:
        payload = http_post_json(
            TOKEN_URL,
            data={"grant_type": "client_credentials"},
            headers={"User-Agent": self._user_agent()},
            auth=(env("REDDIT_CLIENT_ID"), env("REDDIT_CLIENT_SECRET")),
        )
        token = payload.get("access_token") if isinstance(payload, dict) else None
        if not token:
            raise CollectorError("Reddit did not return an access token")
        return token

    def _fetch_new(self, sub: str, headers: dict[str, str], since: datetime | None) -> list[dict[str, Any]]:
        posts: list[dict[str, Any]] = []
        after: str | None = None
        for _ in range(self._max_pages):
            params: dict[str, Any] = {"limit": PAGE_LIMIT, "raw_json": 1}
            if after:
                params["after"] = after
            page, after = parse_listing(http_get_json(f"{API_BASE}/r/{sub}/new", params=params, headers=headers))
            posts.extend(page)
            oldest = min((c for p in page if (c := _created(p)) is not None), default=None)
            if not after or not page or (since is not None and oldest is not None and oldest < since):
                break
        return posts

    def collect(self, spec: CompetitorSpec, since: datetime | None = None) -> list[CollectedItem]:
        if not self.enabled():
            raise CollectorDisabled("Reddit collector disabled: REDDIT_CLIENT_ID / REDDIT_CLIENT_SECRET not set")
        terms = brand_terms(spec)
        if not terms or not spec.subreddits:
            return []
        since = as_utc(since) if since else None
        headers = {"Authorization": f"bearer {self._token()}", "User-Agent": self._user_agent()}
        measured_at = self._clock()
        items: list[CollectedItem] = []
        seen: set[str] = set()
        for sub in spec.subreddits:
            sub = sub.strip().removeprefix("r/").strip("/")
            if not sub:
                continue
            posts = self._fetch_new(sub, headers, since)
            for post in posts:
                pid = str(post.get("id") or "")
                posted_at = _created(post)
                if not pid or pid in seen or posted_at is None:
                    continue
                if since is not None and posted_at < since:
                    continue
                if not mentions(f"{post.get('title') or ''}\n{post.get('selftext') or ''}", terms):
                    continue
                seen.add(pid)
                items.append(self._item(post, posts, posted_at, measured_at))
        return items

    def _item(self, post: dict[str, Any], same_sub: list[dict[str, Any]], posted_at: datetime,
              measured_at: datetime) -> CollectedItem:
        pid = str(post["id"])
        score = float(post.get("score") or 0)
        samples = list(self._history(pid)) if self._history else []
        samples.append((measured_at, score))
        signals: dict[str, float] = {}
        growth = score_growth_24h(samples, posted_at, baseline=0.0)
        if growth is not None:
            signals["score_growth_24h"] = growth
        rel = score_vs_subreddit_hour_median(post, same_sub)
        if rel is not None:
            signals["score_vs_subreddit_hour_median"] = rel
        raw = {"score": score, "num_comments": float(post.get("num_comments") or 0)}
        if post.get("upvote_ratio") is not None:
            raw["upvote_ratio"] = float(post["upvote_ratio"])
        permalink = post.get("permalink")
        hint = content_hint(post)
        return CollectedItem(
            platform=self.platform,
            external_id=pid,
            posted_at=posted_at,
            measured_at=measured_at,
            signals=signals,
            labels={},
            raw_metrics=raw,
            source_url=f"https://www.reddit.com{permalink}" if permalink else None,
            has_media=hint == "video",
            content_hint=hint,
        )
