"""MediaOut.cost from the LLM budget helper is unknown (None) until calls are counted, then the ledger spend;
a ledger failure leaves the field empty instead of failing the media list."""
from app.core.llm import budget
from tests import test_analysis_pipeline_e2e as f1

video, queued = f1.video, f1.queued  # shared fixtures (three-shot 10 s clip; enqueue stub)


def _upload(client, h, video) -> tuple[int, int]:
    cat = client.post("/api/categories", headers=h, json={"name": "Game", "conversion_type": "install"}).json()
    pid = client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"]}).json()[
        "project_id"]
    with video.open("rb") as f:
        r = client.post(f"/api/projects/{pid}/media", headers=h, files={"file": ("demo.mp4", f, "video/mp4")},
                        data={"type": "video", "rights_cleared": "false"})
    assert r.status_code == 201, r.text
    return pid, r.json()["media_id"]


def test_cost_is_unknown_until_counted_then_reads_the_ledger(client, auth, video, queued, monkeypatch):
    ledger = budget.MemoryLedger()  # never the shared Redis ledger: test media ids collide with real ones
    monkeypatch.setattr(budget, "default_ledger", lambda: ledger)
    h = auth("creative")
    pid, mid = _upload(client, h, video)

    cost = client.get(f"/api/media/{mid}", headers=h).json()["cost"]
    assert set(cost) == {"spent_usd", "estimate_usd", "cap_usd", "calls", "basis"}
    assert cost["spent_usd"] is None and cost["calls"] is None  # "unknown", not $0
    assert cost["cap_usd"] > 0 and "not counted" in cost["basis"]

    ledger.add(budget.media_scope(mid), 0.12)
    ledger.add(budget.media_scope(mid), 0.03)
    row = next(m for m in client.get(f"/api/projects/{pid}/media", headers=h).json() if m["media_id"] == mid)
    assert row["cost"]["spent_usd"] == 0.15 and row["cost"]["calls"] == 2


def test_ledger_failure_leaves_cost_empty(client, auth, video, queued, monkeypatch):
    def broken():
        raise ConnectionError("redis down")

    monkeypatch.setattr(budget, "default_ledger", broken)
    h = auth("creative")
    pid, mid = _upload(client, h, video)
    r = client.get(f"/api/projects/{pid}/media", headers=h)
    assert r.status_code == 200 and r.json()[0]["cost"] is None
