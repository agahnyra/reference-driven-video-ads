"""UC27 users/roles, UC01 create brief (DFD 1.0), UC28 settings."""


def _category(client, h, name="Game"):
    r = client.post("/api/categories", headers=h,
                    json={"name": name, "term_mapping": {"product": "gameplay"}, "conversion_type": "install"})
    assert r.status_code == 201, r.text
    return r.json()


def _brief_payload(**kw):
    p = {"product_name": "Space Miner", "brand_name": "Orba", "channels": ["instagram_reels"],
         "content_types": ["gameplay"], "goal": "sharing", "target_sec": 20}
    p.update(kw)
    return p


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["db"] is True


def test_login_and_me(client, make_user):
    make_user("admin", email="a@x.io")
    r = client.post("/api/auth/login", json={"email": "a@x.io", "password": "password123"})
    assert r.status_code == 200
    tok = r.json()["access_token"]
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok}"}).json()["role"] == "admin"
    assert client.post("/api/auth/login", json={"email": "a@x.io", "password": "wrong"}).status_code == 401
    assert client.get("/api/auth/me").status_code == 401


def test_role_enforcement(client, auth):
    creative = auth("creative")
    assert client.get("/api/users", headers=creative).status_code == 403
    buyer = auth("media_buyer")
    assert client.post("/api/categories", headers=buyer,
                       json={"name": "X", "conversion_type": "install"}).status_code == 403
    admin = auth("admin")
    r = client.post("/api/users", headers=admin,
                    json={"full_name": "N", "email": "n@x.io", "role": "creative", "password": "longenough"})
    assert r.status_code == 201
    assert client.post("/api/users", headers=admin,
                       json={"full_name": "N", "email": "n@x.io", "role": "creative",
                             "password": "longenough"}).status_code == 409


def test_admin_cannot_demote_self(client, make_user):
    u = make_user("admin", email="root@x.io")
    tok = client.post("/api/auth/login", json={"email": "root@x.io", "password": "password123"}).json()
    h = {"Authorization": f"Bearer {tok['access_token']}"}
    assert client.patch(f"/api/users/{u.user_id}", headers=h, json={"role": "creative"}).status_code == 422


def test_uc01_create_brief_end_to_end(client, auth):
    h = auth("creative")
    cat = _category(client, h)
    proj = client.post("/api/projects", headers=h, json={"name": "Launch", "category_id": cat["category_id"]})
    assert proj.status_code == 201
    pid = proj.json()["project_id"]
    r = client.post(f"/api/projects/{pid}/briefs", headers=h, json=_brief_payload())
    assert r.status_code == 201, r.text
    b = r.json()
    assert b["target_sec"] == 20 and b["goal"] == "sharing" and b["channels"] == ["instagram_reels"]
    assert len(client.get(f"/api/projects/{pid}/briefs", headers=h).json()) == 1
    r = client.patch(f"/api/briefs/{b['brief_id']}", headers=h, json={"goal": "awareness"})
    assert r.json()["goal"] == "awareness"


def test_brief_validation(client, auth):
    h = auth("creative")
    cat = _category(client, h)
    pid = client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"]}).json()[
        "project_id"]
    assert client.post(f"/api/projects/{pid}/briefs", headers=h,
                       json=_brief_payload(channels=["tiktok"])).status_code == 422
    assert client.post(f"/api/projects/{pid}/briefs", headers=h,
                       json=_brief_payload(goal="viral")).status_code == 422
    assert client.post(f"/api/projects/{pid}/briefs", headers=h,
                       json=_brief_payload(target_sec=0)).status_code == 422
    # unapproved / missing profile is rejected (DFD 1.0 reads *approved* profiles)
    assert client.post(f"/api/projects/{pid}/briefs", headers=h,
                       json=_brief_payload(profile_id=999)).status_code == 422


def test_settings_endpoints(client, auth):
    h = auth("creative")
    names = {s["name"] for s in client.get("/api/settings", headers=h).json()}
    assert {"llm", "templates"} <= names
    doc = client.get("/api/settings/templates", headers=h).json()
    assert doc["items"]["channels"]["source"]
    assert client.put("/api/settings/templates", headers=h, json=doc).status_code == 403
    admin = auth("admin")
    bad = {**doc, "version": "9.9", "items": {"x": {"value": 1, "ref": "T"}}}
    r = client.put("/api/settings/templates", headers=admin, json=bad)
    assert r.status_code == 422 and "source" in r.json()["detail"]
