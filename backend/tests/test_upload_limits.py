"""UC02 upload limits: size and duration are checked before anything is stored or queued."""
import pytest

from app.api import media_routes
from tests import test_analysis_pipeline_e2e as f1

video, queued = f1.video, f1.queued  # shared fixtures (three-shot 10 s clip; enqueue stub)


def _project(client, h) -> int:
    cat = client.post("/api/categories", headers=h, json={"name": "Game", "conversion_type": "install"}).json()
    return client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"]}).json()[
        "project_id"]


ORIGINAL = media_routes.upload_limits


def _limits(**over) -> dict:
    return {**ORIGINAL(), **over}


def test_limits_come_from_settings_with_sources(client, auth):
    lim = client.get("/api/media-limits", headers=auth("creative")).json()
    assert lim["version"] and lim["video_max_duration_sec"] == 900 and lim["video_max_size_mb"] == 4096
    assert lim["video_long_warning_sec"] < lim["video_max_duration_sec"]
    assert set(lim["sources"]) == {"video_max_size_mb", "video_max_duration_sec", "video_long_warning_sec",
                                   "image_max_size_mb"}


def test_video_over_duration_limit_is_refused_and_not_stored(client, auth, video, queued, monkeypatch,
                                                              isolated_storage):
    h = auth("creative")
    pid = _project(client, h)
    monkeypatch.setattr(media_routes, "upload_limits", lambda: _limits(video_max_duration_sec=5))
    with video.open("rb") as f:  # the fixture is 10 s long
        r = client.post(f"/api/projects/{pid}/media", headers=h, files={"file": ("demo.mp4", f, "video/mp4")},
                        data={"type": "video", "rights_cleared": "true"})
    assert r.status_code == 422 and "limit is" in r.json()["detail"]
    assert not queued
    assert client.get(f"/api/projects/{pid}/media", headers=h).json() == []
    assert not list(isolated_storage.rglob("original*"))  # the refused file is removed again

    monkeypatch.setattr(media_routes, "upload_limits", lambda: _limits(video_max_duration_sec=60))
    with video.open("rb") as f:
        r = client.post(f"/api/projects/{pid}/media", headers=h, files={"file": ("demo.mp4", f, "video/mp4")},
                        data={"type": "video", "rights_cleared": "true"})
    assert r.status_code == 201, r.text
    assert len(queued) == 1


def test_size_limit_and_unreadable_video(client, auth, queued, monkeypatch):
    h = auth("creative")
    pid = _project(client, h)
    monkeypatch.setattr(media_routes, "upload_limits", lambda: _limits(image_max_size_mb=0))
    r = client.post(f"/api/projects/{pid}/media", headers=h, files={"file": ("a.png", b"x" * 2048, "image/png")},
                    data={"type": "photo"})
    assert r.status_code == 413 and "upload limit" in r.json()["detail"]
    monkeypatch.setattr(media_routes, "upload_limits", lambda: _limits(video_max_size_mb=0))
    r = client.post(f"/api/projects/{pid}/media", headers=h, files={"file": ("a.mp4", b"x" * 2048, "video/mp4")},
                    data={"type": "video"})
    assert r.status_code == 413 and "data/inbox" in r.json()["detail"]
    monkeypatch.setattr(media_routes, "upload_limits", ORIGINAL)
    r = client.post(f"/api/projects/{pid}/media", headers=h, files={"file": ("a.mp4", b"not a video", "video/mp4")},
                    data={"type": "video", "rights_cleared": "true"})
    assert r.status_code == 422 and "cannot read" in r.json()["detail"]
    assert not queued


@pytest.mark.parametrize("name", ["upload"])
def test_upload_settings_document_is_valid(name):
    from app.core.rules import read_document

    doc = read_document(name)
    assert all(isinstance(i["value"], int | float) and i["value"] >= 0 for i in doc["items"].values())
