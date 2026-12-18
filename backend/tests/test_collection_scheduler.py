"""Periodic competitor sampling (DFD 7.0 -> D6 REFERENCE_METRIC). No network, no Redis."""
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from app.core import rules
from app.p7_references import scheduler
from app.p7_references.collectors import CollectedItem, get_collectors

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)
ENV_KEYS = ["REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "X_BEARER_TOKEN", "META_ACCESS_TOKEN",
            "META_ADLIB_ACCESS_TOKEN"]


@pytest.fixture(autouse=True)
def no_keys_no_network(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)

    def forbidden(*a, **k):
        raise AssertionError("network call attempted")
    monkeypatch.setattr(httpx, "get", forbidden)
    monkeypatch.setattr(httpx, "post", forbidden)


@pytest.fixture()
def project(db, make_user):
    from app.models import Category, Project

    cat = Category(name="game", conversion_type="install")
    db.add(cat)
    db.flush()
    proj = Project(user_id=make_user("admin").user_id, category_id=cat.category_id, name="p")
    db.add(proj)
    db.commit()
    return proj


class FakeBackend:
    def __init__(self):
        self.now, self.later, self.deleted, self.jobs = [], [], [], {}

    def enqueue_now(self, job_id):
        self.now.append(job_id)
        self.jobs[job_id] = "queued"

    def enqueue_in(self, minutes, job_id):
        self.later.append((minutes, job_id))
        self.jobs[job_id] = "scheduled"

    def pending(self, job_id):
        return self.jobs.get(job_id) in {"queued", "scheduled", "started"}

    def scheduled_at(self, job_id):
        return NOW + timedelta(minutes=60) if self.jobs.get(job_id) == "scheduled" else None

    def delete(self, job_id):
        self.deleted.append(job_id)
        self.jobs.pop(job_id, None)


class StubCollector:
    def __init__(self, platform, enabled=True, items=None, fail=False):
        self.platform, self._enabled, self._items, self._fail = platform, enabled, items or [], fail
        self.calls = []

    def enabled(self):
        return self._enabled

    def collect(self, spec, since=None):
        self.calls.append((spec.brand_name, since))
        if self._fail:
            from app.p7_references.collectors import CollectorError
            raise CollectorError("HTTP 500 from api.example/path")
        return list(self._items)


# --------------------------------------------------------------------------- config
def test_collection_settings_valid_and_cover_all_collectors():
    doc = json.loads((rules.settings_dir() / "collection.json").read_text(encoding="utf-8"))
    rules.validate_document(doc, "collection")
    cfg = scheduler.load_config()
    platforms = {c.platform for c in get_collectors()}
    assert set(cfg.intervals) == set(cfg.lookback_days) == set(cfg.max_pages) == platforms
    assert cfg.intervals["reddit"] <= 60  # Table 3.5 24-h score growth needs dense Reddit readings
    assert cfg.tick_minutes == min(cfg.intervals.values())
    assert cfg.lookback_days["meta_ad_library"] is None  # long-running ads must not be cut off (days active)
    assert all(v > 0 for v in cfg.max_pages.values())


def test_registry_applies_max_pages():
    cols = {c.platform: c for c in get_collectors({"reddit": 3, "x": 2, "meta_ad_library": 7})}
    assert cols["reddit"]._max_pages == 3 and cols["x"]._max_pages == 2  # noqa: SLF001
    assert cols["meta_ad_library"]._max_pages == 7  # noqa: SLF001
    assert get_collectors()[0]._max_pages == 10  # noqa: SLF001  built-in default unchanged


# --------------------------------------------------------------------------- pure helpers
def test_due_platforms():
    intervals = {"reddit": 60, "x": 1440}
    last = {"reddit": NOW - timedelta(minutes=59), "x": None}
    assert scheduler.due_platforms(["reddit", "x", "other"], last, intervals, NOW) == ["x"]
    last["reddit"] = NOW - timedelta(minutes=60)  # boundary inclusive
    assert scheduler.due_platforms(["reddit", "x"], last, intervals, NOW) == ["reddit", "x"]
    last["x"] = NOW - timedelta(hours=23)
    assert scheduler.due_platforms(["reddit", "x"], last, intervals, NOW) == ["reddit"]


def test_since_for():
    assert scheduler.since_for("reddit", {"reddit": 7}, NOW) == NOW - timedelta(days=7)
    assert scheduler.since_for("meta_ad_library", {"meta_ad_library": None}, NOW) is None
    assert scheduler.since_for("unknown", {}, NOW) is None


def test_memory_state_roundtrip():
    s = scheduler.MemoryState()
    assert not s.is_enabled() and s.job_id() is None and s.last_run("x") is None and s.load_status() is None
    s.set_enabled(True)
    s.set_job_id("j1")
    s.set_last_run("x", NOW)
    s.save_status({"a": NOW})
    assert s.is_enabled() and s.job_id() == "j1" and s.last_run("x") == NOW
    assert s.load_status() == {"a": str(NOW)}
    s.set_job_id(None)
    assert s.job_id() is None


def test_redis_state_uses_prefixed_keys():
    class FakeRedis(dict):
        def get(self, k):
            v = super().get(k)
            return v.encode() if v is not None else None

        def set(self, k, v):
            self[k] = v

        def delete(self, k):
            self.pop(k, None)

    r = FakeRedis()
    s = scheduler.RedisState(r)
    s.set_enabled(True)
    s.set_last_run("reddit", NOW)
    assert s.is_enabled() and s.last_run("reddit") == NOW
    assert set(r) == {"mis492:collection:enabled", "mis492:collection:last_run:reddit"}


# --------------------------------------------------------------------------- start / stop / status
def test_start_stop_status_single_chain():
    state, backend = scheduler.MemoryState(), FakeBackend()
    st = scheduler.start(state, backend)
    assert st["enabled"] is True and len(backend.now) == 1 and st["job_id"] == backend.now[0]
    scheduler.start(state, backend)  # already pending -> no second chain
    assert len(backend.now) == 1
    st = scheduler.status(state, backend)
    assert set(st["platforms"]) == {"reddit", "x", "meta_ad_library"}
    assert all(p["keys_configured"] is False for p in st["platforms"].values())
    assert st["platforms"]["reddit"]["interval_minutes"] == 60
    st = scheduler.stop(state, backend)
    assert st["enabled"] is False and st["job_id"] is None and backend.deleted == backend.now


# --------------------------------------------------------------------------- tick
def test_tick_without_keys_makes_no_network_call_and_no_query(monkeypatch):
    state = scheduler.MemoryState()

    class NoDB:
        def scalars(self, *a, **k):
            raise AssertionError("DB queried although every collector is disabled")
    summary = scheduler.run_tick(NoDB(), state, now=NOW)  # real collectors, no keys
    assert {p: v["status"] for p, v in summary["platforms"].items()} == {
        "reddit": "disabled", "x": "disabled", "meta_ad_library": "disabled"}
    assert state.load_status()["platforms"]["x"]["status"] == "disabled"
    assert state.last_run("reddit") is None  # runs as soon as keys are added


def test_tick_runs_due_platforms_with_lookback(db, project, monkeypatch):
    from app.models import Competitor

    proj = project
    db.add_all([Competitor(project_id=proj.project_id, brand_name="A"),
                Competitor(project_id=proj.project_id, brand_name="B")])
    db.commit()
    state = scheduler.MemoryState()
    state.set_last_run("x", NOW - timedelta(hours=2))  # x interval 24 h -> not due
    calls = []

    def fake_sync(db_, comp, collectors=None, since=None):
        calls.append((comp.brand_name, [c.platform for c in collectors], since))
        if comp.brand_name == "B":
            raise RuntimeError("boom")
        return {collectors[0].platform: {"status": "ok", "created": 2, "updated": 1}}

    cols = [StubCollector("reddit"), StubCollector("x"), StubCollector("meta_ad_library", enabled=False)]
    s = scheduler.run_tick(db, state, now=NOW, collectors=cols, sync=fake_sync)
    assert calls == [("A", ["reddit"], NOW - timedelta(days=7)), ("B", ["reddit"], NOW - timedelta(days=7))]
    r = s["platforms"]["reddit"]
    assert r["status"] == "ok" and r["competitors"] == 2 and r["created"] == 2 and r["updated"] == 1
    assert r["errors"] == [{"competitor_id": 2, "message": "RuntimeError"}]
    assert s["platforms"]["x"] == {"status": "not_due"}
    assert s["platforms"]["meta_ad_library"]["status"] == "disabled"
    assert state.last_run("reddit") == NOW and state.last_run("meta_ad_library") is None
    # an hour later reddit is due again, x still not
    s2 = scheduler.run_tick(db, state, now=NOW + timedelta(minutes=60), collectors=cols, sync=fake_sync)
    assert s2["platforms"]["reddit"]["competitors"] == 2 and s2["platforms"]["x"]["status"] == "not_due"


def test_tick_writes_reference_metric_samples(db, project):
    """End to end with the real sync_competitor: repeated ticks append REFERENCE_METRIC samples (score history)."""
    from app.models import Competitor, Reference, ReferenceMetric

    proj = project
    db.add(Competitor(project_id=proj.project_id, brand_name="GlowCo", subreddits=["sub"]))
    db.commit()

    def item(score, at):
        return CollectedItem(platform="reddit", external_id="p1", posted_at=NOW - timedelta(hours=1), measured_at=at,
                             signals={"score_growth_24h": score}, labels={}, raw_metrics={"score": score},
                             source_url="https://www.reddit.com/r/sub/comments/p1/x/", has_media=True,
                             content_hint="video")

    state = scheduler.MemoryState()
    col = StubCollector("reddit", items=[item(10.0, NOW)])
    s = scheduler.run_tick(db, state, now=NOW, collectors=[col])
    assert s["platforms"]["reddit"]["created"] == 1
    col._items = [item(25.0, NOW + timedelta(hours=1))]  # noqa: SLF001
    s = scheduler.run_tick(db, state, now=NOW + timedelta(hours=1), collectors=[col])
    assert s["platforms"]["reddit"]["updated"] == 1
    ref = db.query(Reference).one()
    scores = sorted(m.value for m in db.query(ReferenceMetric).filter_by(reference_id=ref.reference_id,
                                                                         signal="score"))
    assert scores == [10.0, 25.0]
    assert col.calls[0] == ("GlowCo", NOW - timedelta(days=7))


def test_tick_reports_collector_errors(db, project):
    from app.models import Competitor

    proj = project
    db.add(Competitor(project_id=proj.project_id, brand_name="A"))
    db.commit()
    s = scheduler.run_tick(db, scheduler.MemoryState(), now=NOW, collectors=[StubCollector("x", fail=True)])
    assert s["platforms"]["x"]["status"] == "error"
    assert "HTTP 500" in s["platforms"]["x"]["errors"][0]["message"]


def test_collection_tick_reschedules_and_drops_stale_chain(monkeypatch):
    state, backend = scheduler.MemoryState(), FakeBackend()
    monkeypatch.setattr(scheduler, "_state", lambda: state)
    monkeypatch.setattr(scheduler, "_backend", lambda: backend)
    ran = []
    monkeypatch.setattr(scheduler, "run_tick", lambda db, st: ran.append(1) or {"ok": True})

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr("app.core.db.SessionLocal", lambda: Session())

    class Job:
        id = "j-old"
    monkeypatch.setattr("rq.get_current_job", lambda: Job())

    assert scheduler.collection_tick() == {"skipped": "sampling is switched off"}
    state.set_enabled(True)
    state.set_job_id("j-new")
    assert scheduler.collection_tick() == {"skipped": "stale tick chain"} and ran == []
    state.set_job_id("j-old")
    assert scheduler.collection_tick() == {"ok": True} and ran == [1]
    minutes, nxt = backend.later[-1]
    assert minutes == scheduler.load_config().tick_minutes and state.job_id() == nxt


# --------------------------------------------------------------------------- API (admin only)
def test_collection_api_admin_only(client, auth, monkeypatch):
    state, backend = scheduler.MemoryState(), FakeBackend()
    monkeypatch.setattr(scheduler, "_state", lambda: state)
    monkeypatch.setattr(scheduler, "_backend", lambda: backend)
    creative = auth("creative")
    assert client.get("/api/collection/status", headers=creative).status_code == 403
    assert client.post("/api/collection/schedule", json={"enabled": True}, headers=creative).status_code == 403
    admin = auth("admin")
    r = client.post("/api/collection/schedule", json={"enabled": True}, headers=admin)
    assert r.status_code == 200 and r.json()["enabled"] is True and r.json()["job_pending"] is True
    r = client.get("/api/collection/status", headers=admin).json()
    assert r["tick_minutes"] == 60 and r["platforms"]["meta_ad_library"]["lookback_days"] is None
    r = client.post("/api/collection/schedule", json={"enabled": False}, headers=admin).json()
    assert r["enabled"] is False and r["job_id"] is None


def test_collection_api_redis_down_is_503(client, auth, monkeypatch):
    from redis.exceptions import ConnectionError as RedisConnectionError

    def down():
        raise RedisConnectionError("down")
    monkeypatch.setattr(scheduler, "_state", down)
    assert client.get("/api/collection/status", headers=auth("admin")).status_code == 503
