"""Competitor-content collectors (DFD 7.0, Table 3.5 signals) with recorded API responses; no network."""
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from app.p7_references.collectors import (
    CollectorDisabled,
    CollectorError,
    CompetitorSpec,
    MetaAdLibraryCollector,
    RedditCollector,
    XCollector,
    enabled_platforms,
    get_collectors,
    reddit,
)
from app.p7_references.collectors import meta_ad_library as meta
from app.p7_references.collectors import x as xmod
from app.p7_references.collectors.base import Collector, split_url, strip_secrets

FIX = Path(__file__).parent / "fixtures" / "collectors"
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
ENV_KEYS = ["REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_USER_AGENT", "X_BEARER_TOKEN", "META_ACCESS_TOKEN",
            "META_ADLIB_ACCESS_TOKEN", "META_GRAPH_VERSION", "META_AD_COUNTRIES"]
USER_NAMES = ["alice_92", "bob_k", "carol", "dave77", "erin_s", "frank_t", "gina_r", "someone_user", "glowco_official",
              "author"]

SPEC = CompetitorSpec(brand_name="GlowCo", product_name="Hydra Mist", meta_page_ids=["111", "222"],
                      subreddits=["SkincareAddiction"], x_accounts=["@glowco_official"])


def _fx(name: str) -> dict:
    return json.loads((FIX / name).read_text(encoding="utf-8"))


class _Resp:
    def __init__(self, payload, status=200):
        self.status_code, self._p = status, payload

    def json(self):
        return self._p


class FakeHTTP:
    """Routes httpx.get / httpx.post to fixture payloads and records every call."""

    def __init__(self, monkeypatch, routes):
        self.routes, self.calls = routes, []
        monkeypatch.setattr(httpx, "get", self._handle("GET"))
        monkeypatch.setattr(httpx, "post", self._handle("POST"))

    def _handle(self, method):
        def handler(url, params=None, headers=None, timeout=None, **kw):
            self.calls.append({"method": method, "url": url, "params": dict(params or {}), "headers": headers or {},
                               **kw})
            for match, respond in self.routes:
                if match(method, url, params or {}):
                    out = respond(url, params or {})
                    return out if isinstance(out, _Resp) else _Resp(out)
            raise AssertionError(f"unexpected request {method} {url} {params}")
        return handler

    def gets(self, fragment):
        return [c for c in self.calls if c["method"] == "GET" and fragment in c["url"]]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)


def _assert_no_user_names(items):
    text = repr(items)
    for name in USER_NAMES:
        assert name not in text, name
    assert "FAKE-" not in text  # no token leaked into stored fields


# --------------------------------------------------------------------------- disabled without keys
@pytest.mark.parametrize("cls", [RedditCollector, XCollector, MetaAdLibraryCollector])
def test_disabled_without_env_keys(cls, monkeypatch):
    called = []
    monkeypatch.setattr(httpx, "get", lambda *a, **k: called.append(a))
    monkeypatch.setattr(httpx, "post", lambda *a, **k: called.append(a))
    c = cls()
    assert isinstance(c, Collector)
    assert c.enabled() is False
    with pytest.raises(CollectorDisabled):
        c.collect(SPEC)
    assert called == []  # no network attempt


def test_reddit_needs_both_keys(monkeypatch):
    monkeypatch.setenv("REDDIT_CLIENT_ID", "id")
    assert RedditCollector().enabled() is False
    monkeypatch.setenv("REDDIT_CLIENT_SECRET", "secret")
    assert RedditCollector().enabled() is True


def test_registry(monkeypatch):
    assert [c.platform for c in get_collectors()] == ["reddit", "x", "meta_ad_library"]
    assert enabled_platforms() == []
    monkeypatch.setenv("X_BEARER_TOKEN", "t")
    monkeypatch.setenv("META_ADLIB_ACCESS_TOKEN", "t")  # .env.example name is accepted as fallback
    assert enabled_platforms() == ["x", "meta_ad_library"]


# --------------------------------------------------------------------------- reddit
def _reddit_env(monkeypatch):
    monkeypatch.setenv("REDDIT_CLIENT_ID", "FAKE-ID")
    monkeypatch.setenv("REDDIT_CLIENT_SECRET", "FAKE-SECRET")


def _reddit_http(monkeypatch):
    def listing(url, params):
        return _fx("reddit_new_page2.json") if params.get("after") == "t3_p5" else _fx("reddit_new_page1.json")
    return FakeHTTP(monkeypatch, [
        (lambda m, u, p: m == "POST" and u == reddit.TOKEN_URL, lambda u, p: _fx("reddit_token.json")),
        (lambda m, u, p: m == "GET" and u == "https://oauth.reddit.com/r/SkincareAddiction/new", listing),
    ])


def test_reddit_collect_parses_signals_metrics_and_filters_brand(monkeypatch):
    _reddit_env(monkeypatch)
    http = _reddit_http(monkeypatch)
    items = RedditCollector(clock=lambda: NOW).collect(SPEC)
    by_id = {i.external_id: i for i in items}
    # p1 title "GlowCo", p5 selftext "glowco" (case-insensitive), p7 product "Hydra Mist"; p6 "glowcomparison" is not
    # a whole-word match; p2-p4 do not mention the brand.
    assert set(by_id) == {"p1", "p5", "p7"}

    p1 = by_id["p1"]
    assert p1.platform == "reddit"
    assert p1.posted_at == datetime(2026, 11, 20, 10, 15, tzinfo=UTC)
    assert p1.measured_at == NOW
    # score 120 within 24 h of posting (baseline 0); same-hour (10 UTC) peers p2, p3, p4 = 40/60/80 -> median 60.
    assert p1.signals == {"score_growth_24h": 120.0, "score_vs_subreddit_hour_median": 2.0}
    assert p1.raw_metrics == {"score": 120.0, "num_comments": 34.0, "upvote_ratio": 0.96}
    assert p1.has_media is True and p1.content_hint == "video"
    assert p1.source_url.startswith("https://www.reddit.com/r/SkincareAddiction/comments/p1/")
    assert p1.labels == {}

    p5 = by_id["p5"]
    assert p5.signals == {"score_growth_24h": 10.0}  # only one same-hour peer (p6) -> no median signal
    assert p5.has_media is False and p5.content_hint == "image"

    p7 = by_id["p7"]
    assert p7.signals == {}  # first seen > 24 h after posting, no same-hour peers
    assert p7.content_hint == "Review"

    # token request: basic auth + client credentials + descriptive UA without personal data
    post = http.calls[0]
    assert post["method"] == "POST" and post["data"] == {"grant_type": "client_credentials"}
    assert post["auth"] == ("FAKE-ID", "FAKE-SECRET")
    assert post["headers"]["User-Agent"] == reddit.DEFAULT_USER_AGENT
    gets = http.gets("/new")
    assert len(gets) == 2 and gets[1]["params"]["after"] == "t3_p5"  # paging followed until after = null
    assert gets[0]["headers"]["Authorization"] == "bearer FAKE-REDDIT-TOKEN"
    _assert_no_user_names(items)


def test_reddit_since_stops_paging_and_filters(monkeypatch):
    _reddit_env(monkeypatch)
    monkeypatch.setenv("REDDIT_USER_AGENT", "python:test-agent:v1")
    http = _reddit_http(monkeypatch)
    items = RedditCollector(clock=lambda: NOW).collect(SPEC, since=datetime(2026, 11, 18, tzinfo=UTC))
    assert {i.external_id for i in items} == {"p1", "p5"}
    assert len(http.gets("/new")) == 1  # oldest post of page 1 is older than since -> no second page
    assert http.gets("/new")[0]["headers"]["User-Agent"] == "python:test-agent:v1"


def test_reddit_history_feeds_growth(monkeypatch):
    _reddit_env(monkeypatch)
    _reddit_http(monkeypatch)
    history = {"p7": [(datetime(2026, 11, 2, 10, tzinfo=UTC), 250.0), (datetime(2026, 11, 1, 20, tzinfo=UTC), 90.0)]}
    items = RedditCollector(history=lambda pid: history.get(pid, []), clock=lambda: NOW).collect(SPEC)
    p7 = next(i for i in items if i.external_id == "p7")
    assert p7.signals["score_growth_24h"] == 250.0  # last reading within 24 h (posted 2026-11-01 14:00)


def test_reddit_no_brand_terms_or_subreddits_returns_empty(monkeypatch):
    _reddit_env(monkeypatch)
    http = _reddit_http(monkeypatch)
    assert RedditCollector().collect(CompetitorSpec("GlowCo", None, [], [], [])) == []
    assert http.calls == []


def _p(pid, hour, score, day=10):
    return {"id": pid, "score": score, "created_utc": datetime(2026, 11, day, hour, 30, tzinfo=UTC).timestamp()}


def test_score_vs_subreddit_hour_median_helper():
    post = _p("a", 9, 30)
    peers = [post, _p("b", 9, 10, 1), _p("c", 9, 20, 2), _p("d", 9, 40, 3), _p("e", 10, 1000), _p("f", 8, 0)]
    assert reddit.score_vs_subreddit_hour_median(post, peers) == pytest.approx(1.5)  # median(10, 20, 40) = 20
    # fewer than 3 same-hour peers (the post itself is excluded)
    assert reddit.score_vs_subreddit_hour_median(post, peers[:3]) is None
    # median <= 0 -> undefined
    zeros = [_p("z1", 9, 0, 1), _p("z2", 9, 0, 2), _p("z3", 9, -1, 3)]
    assert reddit.score_vs_subreddit_hour_median(post, zeros) is None
    assert reddit.score_vs_subreddit_hour_median({"id": "x", "score": 5}, peers) is None  # no created_utc
    # even population: median of 4 values
    even = peers[:4] + [_p("g", 9, 60, 4)]
    assert reddit.score_vs_subreddit_hour_median(post, even) == pytest.approx(1.0)  # median(10,20,40,60) = 30


def test_score_growth_24h_helper():
    t0 = datetime(2026, 11, 1, 12, tzinfo=UTC)
    samples = [(t0 + timedelta(hours=2), 10.0), (t0 + timedelta(hours=23), 70.0), (t0 + timedelta(hours=30), 500.0)]
    assert reddit.score_growth_24h(samples, t0) == 60.0  # last in-window minus first reading
    assert reddit.score_growth_24h(list(reversed(samples)), t0) == 60.0  # order independent
    assert reddit.score_growth_24h(samples, t0, baseline=0.0) == 70.0
    assert reddit.score_growth_24h([(t0 + timedelta(hours=24), 5.0)], t0) == 0.0  # 24 h boundary is inclusive
    assert reddit.score_growth_24h([(t0 + timedelta(hours=25), 5.0)], t0) is None
    assert reddit.score_growth_24h([], t0, baseline=0.0) is None
    naive = datetime(2026, 11, 1, 12)  # naive datetimes are read as UTC
    assert reddit.score_growth_24h([(naive + timedelta(hours=1), 3.0)], naive, baseline=0.0) == 3.0


def test_mentions_whole_word_case_insensitive():
    assert reddit.mentions("I love GLOWCO!", ["GlowCo"])
    assert reddit.mentions("the hydra mist is ok", ["Hydra Mist"])
    assert not reddit.mentions("glowcomparison", ["GlowCo"])
    assert not reddit.mentions("anything", ["", "  "])


# --------------------------------------------------------------------------- x
def _x_http(monkeypatch):
    def tweets(url, params):
        return _fx("x_tweets_page2.json") if params.get("pagination_token") else _fx("x_tweets_page1.json")
    return FakeHTTP(monkeypatch, [
        (lambda m, u, p: u == "https://api.x.com/2/users/by/username/glowco_official", lambda u, p: _fx("x_user.json")),
        (lambda m, u, p: u == "https://api.x.com/2/users/1500000000000000001/tweets", tweets),
    ])


def test_x_collect_signals_metrics_media_and_paging(monkeypatch):
    monkeypatch.setenv("X_BEARER_TOKEN", "FAKE-X-TOKEN")
    http = _x_http(monkeypatch)
    items = XCollector(clock=lambda: NOW).collect(SPEC)
    by_id = {i.external_id: i for i in items}
    # tweet ...005 has 0 impressions -> skipped
    assert set(by_id) == {f"186000000000000000{n}" for n in (1, 2, 3, 4)}
    # rates: 0.01, 0.005, 0.03, 0.02 -> account median 0.015
    t1 = by_id["1860000000000000001"]
    assert t1.raw_metrics == {"like_count": 90.0, "retweet_count": 5.0, "reply_count": 3.0, "quote_count": 2.0,
                              "impression_count": 10000.0, "engagement_rate": pytest.approx(0.01)}
    assert t1.signals["engagement_vs_account_median"] == pytest.approx(0.01 / 0.015)
    assert t1.content_hint == "image" and t1.has_media is False
    t3 = by_id["1860000000000000003"]
    assert t3.signals["engagement_vs_account_median"] == pytest.approx(2.0)
    assert t3.content_hint == "video" and t3.has_media is True
    assert by_id["1860000000000000004"].content_hint == "gif"
    assert by_id["1860000000000000002"].content_hint == "text"
    assert t1.posted_at == datetime(2026, 11, 19, 9, tzinfo=UTC) and t1.measured_at == NOW
    assert t1.source_url == "https://x.com/i/web/status/1860000000000000001"

    calls = http.gets("/tweets")
    assert len(calls) == 2 and calls[1]["params"]["pagination_token"] == "7140dibdnow9c7btw4b0ziz6w8e1ys9x"
    p = calls[0]["params"]
    assert p["tweet.fields"] == "created_at,public_metrics,attachments"
    assert p["expansions"] == "attachments.media_keys" and p["media.fields"] == "type"
    assert calls[0]["headers"]["Authorization"] == "Bearer FAKE-X-TOKEN"
    _assert_no_user_names(items)


def test_x_since_sets_start_time(monkeypatch):
    monkeypatch.setenv("X_BEARER_TOKEN", "FAKE-X-TOKEN")
    http = _x_http(monkeypatch)
    XCollector(clock=lambda: NOW).collect(SPEC, since=datetime(2026, 11, 1, tzinfo=UTC))
    assert http.gets("/tweets")[0]["params"]["start_time"] == "2026-11-01T00:00:00Z"


def test_x_helpers():
    assert xmod.engagement_rate({"like_count": 1, "impression_count": 0}) is None
    assert xmod.engagement_rate({"like_count": 3, "retweet_count": 1, "impression_count": 40}) == pytest.approx(0.1)
    assert xmod.engagement_vs_account_median(0.1, [0.1, 0.2]) is None  # fewer than 3 tweets
    assert xmod.engagement_vs_account_median(0.1, [0.0, 0.0, 0.1]) is None  # median 0
    assert xmod.engagement_vs_account_median(0.3, [0.1, 0.2, 0.3]) == pytest.approx(1.5)


# --------------------------------------------------------------------------- meta ad library
def _meta_http(monkeypatch):
    def ads(url, params):
        return _fx("meta_ads_page2.json") if params.get("after") == "QVFIUk5" else _fx("meta_ads_page1.json")
    return FakeHTTP(monkeypatch, [(lambda m, u, p: u == "https://graph.facebook.com/v25.0/ads_archive", ads)])


def test_meta_collect_days_active_same_creative_and_paging(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "FAKE-META-TOKEN")
    http = _meta_http(monkeypatch)
    items = MetaAdLibraryCollector(clock=lambda: NOW).collect(SPEC)
    by_id = {i.external_id[-1]: i for i in items}
    assert set(by_id) == {"1", "2", "3", "4", "5"}

    assert by_id["1"].signals == {"days_active": 30.0}  # 2026-10-01 -> 2026-10-31 (stopped)
    assert by_id["2"].signals == {"days_active": 10.5}  # still running: measured_at - start
    assert by_id["4"].signals == {"days_active": 8.5}  # scheduled stop after measured_at counts to measured_at
    assert by_id["5"].signals["days_active"] == pytest.approx(28 / 24)  # timestamp format "+0000"
    assert by_id["1"].raw_metrics == {"days_active": 30.0, "is_active": 0.0}
    assert by_id["4"].raw_metrics["is_active"] == 1.0
    # page 111: ads 1, 2, 4 share the normalised creative text; ad 3 is another page; ad 5 has no creative text.
    assert {k: i.labels["same_creative_ads"] for k, i in by_id.items()} == {"1": 3.0, "2": 3.0, "4": 3.0, "3": 1.0,
                                                                          "5": 1.0}
    assert "same_creative_ads" not in by_id["1"].signals
    for item in items:
        assert item.platform == "meta_ad_library" and item.has_media is False and item.content_hint is None
        assert "access_token" not in item.source_url
    assert by_id["1"].source_url == "https://www.facebook.com/ads/archive/render_ad/?id=900000000000001"
    assert by_id["5"].posted_at == datetime(2026, 11, 19, 8, tzinfo=UTC)

    calls = http.gets("ads_archive")
    assert len(calls) == 2  # paging.next followed
    first, second = calls[0]["params"], calls[1]["params"]
    assert first["search_page_ids"] == "111,222" and first["ad_reached_countries"] == '["TR"]'
    assert first["ad_active_status"] == "ALL" and first["access_token"] == "FAKE-META-TOKEN"
    assert first["ad_type"] == "ALL"
    assert first["fields"] == ("id,ad_delivery_start_time,ad_delivery_stop_time,ad_snapshot_url,ad_creative_bodies,"
                               "ad_creative_link_titles,page_id")
    # next URL's parameters are re-sent (httpx replaces the query when params are given), token exactly once
    assert second["after"] == "QVFIUk5" and second["access_token"] == "FAKE-META-TOKEN"
    assert "access_token" not in calls[1]["url"]
    _assert_no_user_names(items)


def test_meta_env_overrides_and_since(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "FAKE-META-TOKEN")
    monkeypatch.setenv("META_GRAPH_VERSION", "v22.0")
    monkeypatch.setenv("META_AD_COUNTRIES", "tr, de")
    http = FakeHTTP(monkeypatch, [(lambda m, u, p: "ads_archive" in u, lambda u, p: {"data": []})])
    spec = CompetitorSpec("B", None, [str(n) for n in range(12)], [], [])
    assert MetaAdLibraryCollector(clock=lambda: NOW).collect(spec, since=datetime(2026, 11, 1, tzinfo=UTC)) == []
    calls = http.gets("ads_archive")
    assert [c["url"] for c in calls] == ["https://graph.facebook.com/v22.0/ads_archive"] * 2  # 10 page ids per call
    assert calls[0]["params"]["search_page_ids"] == ",".join(str(n) for n in range(10))
    assert calls[1]["params"]["search_page_ids"] == "10,11"
    assert calls[0]["params"]["ad_reached_countries"] == '["TR","DE"]'
    assert calls[0]["params"]["ad_delivery_date_min"] == "2026-11-01"


def test_meta_error_never_leaks_token(monkeypatch):
    monkeypatch.setenv("META_ACCESS_TOKEN", "FAKE-META-TOKEN")
    FakeHTTP(monkeypatch, [(lambda m, u, p: True, lambda u, p: _Resp({"error": {"message": "bad"}}, 400))])
    with pytest.raises(CollectorError) as exc:
        MetaAdLibraryCollector().collect(SPEC)
    assert "FAKE-META-TOKEN" not in str(exc.value) and "400" in str(exc.value)


def test_meta_helpers():
    assert meta.days_active(None, None, NOW) is None
    start = datetime(2026, 11, 21, tzinfo=UTC)
    assert meta.days_active(start, None, NOW) == 0.0  # clamped
    assert meta.parse_meta_time("2026-11-19") == datetime(2026, 11, 19, tzinfo=UTC)
    assert meta.parse_meta_time("2019-03-05T08:00:00+0000") == datetime(2019, 3, 5, 8, tzinfo=UTC)
    assert meta.parse_meta_time(None) is None
    ads = [{"id": "a", "page_id": "1", "ad_creative_bodies": ["X"]}, {"id": "b", "page_id": "1",
                                                                    "ad_creative_bodies": [" x "]},
           {"id": "c", "page_id": "1"}, {"id": "d", "page_id": "1"}]
    assert meta.same_creative_counts(ads) == {"a": 2, "b": 2, "c": 1, "d": 1}


def test_url_secret_helpers():
    assert strip_secrets("https://h/p?id=1&access_token=s") == "https://h/p?id=1"
    assert split_url("https://h/p?after=c&access_token=s") == ("https://h/p", {"after": "c"})


def test_network_errors_are_wrapped(monkeypatch):
    monkeypatch.setenv("X_BEARER_TOKEN", "FAKE-X-TOKEN")

    def boom(*a, **k):
        raise httpx.ConnectError("no route")
    monkeypatch.setattr(httpx, "get", boom)
    with pytest.raises(CollectorError) as exc:
        XCollector().collect(SPEC)
    assert "FAKE" not in str(exc.value)

