"""Model-selection API and provider health: catalog, global/project overrides, roles,
validation, history; health never returns key values."""


def _project(client, h, name="P"):
    cat = client.post("/api/categories", headers=h, json={"name": f"Game {name}", "term_mapping": {},
                                                          "conversion_type": "install"}).json()
    return client.post("/api/projects", headers=h, json={"name": name, "category_id": cat["category_id"]}).json()[
        "project_id"]


def test_catalog_lists_tasks_with_allowed_models_and_effective_choice(client, auth):
    h = auth("creative")
    r = client.get("/api/ai/tasks", headers=h)
    assert r.status_code == 200
    body = r.json()
    tasks = {t["task"]: t for t in body["tasks"]}
    assert {"clip_analysis", "plan_selection", "final_video_review", "music_analysis", "music_generation",
            "tts"} <= set(tasks)
    ca = tasks["clip_analysis"]
    assert ca["ensemble_capable"] and ca["default"]["mode"] == "single"
    assert ca["effective"]["selection_source"] == "default"
    assert {m["model"] for m in ca["allowed"]["gemini"]} >= {"gemini-4-hydrogen", "gemini-4-carbon"}
    assert "anthropic" not in tasks["music_analysis"]["allowed"]
    assert tasks["tts"]["kind"] == "tts" and "fal" in tasks["tts"]["allowed"]
    assert set(body["providers"].values()) <= {"set", "empty"}


def test_project_and_global_overrides_with_roles_and_history(client, auth):
    h_creative, h_admin = auth("creative"), auth("admin")
    pid = _project(client, h_creative)
    body = {"project_id": pid, "mode": "ensemble",
            "ensemble": {"members": [{"provider": "gemini", "model": "gemini-4-carbon"}, {"provider": "glm"}]}}
    r = client.put("/api/ai/tasks/clip_analysis/selection", headers=h_creative, json=body)
    assert r.status_code == 200, r.text
    eff = r.json()["effective"]
    assert eff["mode"] == "ensemble" and eff["selection_source"] == "project"
    assert eff["ensemble"]["members"][0] == {"provider": "gemini", "model": "gemini-4-carbon"}
    assert r.json()["project_override"]["mode"] == "ensemble"

    # global choices are admin-only
    r = client.put("/api/ai/tasks/plan_selection/selection", headers=h_creative, json={"chain": ["gemini"]})
    assert r.status_code == 422 or r.status_code == 403
    r = client.put("/api/ai/tasks/plan_selection/selection", headers=h_creative,
                   json={"chain": [{"provider": "gemini"}]})
    assert r.status_code == 403
    r = client.put("/api/ai/tasks/plan_selection/selection", headers=h_admin,
                   json={"chain": [{"provider": "gemini", "model": "gemini-4-neon"}, {"provider": "anthropic"}]})
    assert r.status_code == 200 and r.json()["effective"]["chain"][0]["model"] == "gemini-4-neon"

    # validation errors are 422 with a message; unknown task 404
    r = client.put("/api/ai/tasks/plan_selection/selection", headers=h_admin, json={"mode": "ensemble"})
    assert r.status_code == 422 and "ensemble" in r.json()["detail"]
    r = client.put("/api/ai/tasks/plan_selection/selection", headers=h_admin,
                   json={"chain": [{"provider": "glm", "model": "claude-opus-5-5"}]})
    assert r.status_code == 422
    assert client.put("/api/ai/tasks/nope/selection", headers=h_admin, json={"mode": "single"}).status_code == 404

    hist = client.get("/api/ai/selection/history", headers=h_creative).json()
    assert [h["scope"] for h in hist][:2] == ["global", f"project:{pid}"]

    r = client.delete(f"/api/ai/tasks/clip_analysis/selection?project_id={pid}", headers=h_creative)
    assert r.status_code == 200 and r.json()["effective"]["selection_source"] == "default"
    assert client.get(f"/api/ai/tasks/clip_analysis?project_id={pid}", headers=h_creative).json()[
        "project_override"] is None


def test_health_reports_set_or_empty_only(client, auth, monkeypatch):
    from app.core.llm import health

    monkeypatch.setattr(health, "key_for", lambda p: "sk-secret-value" if p == "glm" else "")
    h = auth("creative")
    rows = client.get("/api/ai/providers/health", headers=h).json()["providers"]
    by = {r["provider"]: r for r in rows}
    assert by["glm"]["key"] == "set" and by["gemini"]["key"] == "empty" and by["gemini"]["reachable"] is None
    assert "sk-secret-value" not in str(rows)
    assert "clip_analysis" in by["gemini"]["tasks"]
    # live check: probes are mocked; a failure reports unreachable, never the key
    health.clear_cache()
    monkeypatch.setattr(health, "_probe", lambda p, t: (_ for _ in ()).throw(ConnectionError("sk-secret-value")))
    rows = client.get("/api/ai/providers/health?live=true", headers=h).json()["providers"]
    glm = next(r for r in rows if r["provider"] == "glm")
    assert glm["reachable"] is False and "sk-secret-value" not in str(rows)
    health.clear_cache()
