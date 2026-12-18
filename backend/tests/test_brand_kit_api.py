"""Project brand kit (deviation Ç-20, Ç-21, Ç-23): read defaults, validated update, own clips/media only,
text style and modular end card, panel options and previews."""
from app.models import Clip, Media, Shot


def _project(client, h, name="P"):
    cat = client.post("/api/categories", headers=h, json={"name": f"Game {name}", "term_mapping": {},
                                                          "conversion_type": "install"}).json()
    return client.post("/api/projects", headers=h, json={"name": name, "category_id": cat["category_id"]}).json()[
        "project_id"]


def _clip(db, pid, status="included", mtype="video"):
    m = Media(project_id=pid, type=mtype, file_path=f"media/{pid}/x.mp4", rights_cleared=True)
    db.add(m)
    db.flush()
    s = Shot(media_id=m.media_id, order_index=0, start_time=0.0, end_time=3.0)
    db.add(s)
    db.flush()
    c = Clip(shot_id=s.shot_id, start_time=0.0, end_time=3.0, library_status=status)
    db.add(c)
    db.commit()
    return c.clip_id, m.media_id


def test_brand_kit_defaults_update_and_validation(client, auth, db):
    h = auth("creative")
    pid, other = _project(client, h, "A"), _project(client, h, "B")
    r = client.get(f"/api/projects/{pid}/brand-kit", headers=h).json()
    assert r["brand_kit"]["style_preset"] is None and "clean_bold" in r["presets"]
    assert r["defaults"]["primary_color"].startswith("#")

    intro, _ = _clip(db, pid)
    outro, _ = _clip(db, pid)
    excluded, _ = _clip(db, pid, status="excluded")
    foreign, _ = _clip(db, other)
    _, logo = _clip(db, pid, mtype="logo")
    _, video_media = _clip(db, pid)

    kit = {"style_preset": "gameplay_punchy", "primary_color": "#9E1B32", "on_primary_color": "#FFFFFF",
           "intro_clip_id": intro, "outro_clip_id": outro, "logo_media_id": logo, "end_card": True}
    r = client.put(f"/api/projects/{pid}/brand-kit", headers=h, json=kit)
    assert r.status_code == 200, r.text
    assert {k: v for k, v in r.json()["brand_kit"].items() if v is not None} == kit
    assert client.get(f"/api/projects/{pid}", headers=h).status_code == 200

    bad = [{"style_preset": "nope"}, {"primary_color": "red"}, {"intro_clip_id": foreign},
           {"outro_clip_id": excluded}, {"logo_media_id": video_media}, {"unknown": 1}]
    for b in bad:
        assert client.put(f"/api/projects/{pid}/brand-kit", headers=h, json=b).status_code == 422, b

    r = client.put(f"/api/projects/{pid}/brand-kit", headers=h, json={"end_card": False})
    assert {k: v for k, v in r.json()["brand_kit"].items() if v is not None} == {"end_card": False}
    assert client.put(f"/api/projects/{pid}/brand-kit", headers=auth("media_buyer"), json={}).status_code == 403


def test_text_style_and_end_card_kit(client, auth, db):
    h = auth("creative")
    pid = _project(client, h, "C")
    r = client.get(f"/api/projects/{pid}/brand-kit", headers=h).json()
    opts = r["options"]
    assert any(t["name"] == "kinetic_words" for t in opts["text_styles"])
    assert {"centered_glow", "split_frame"} <= {v["name"] for v in opts["end_card"]["variants"]}
    assert "Download now" in opts["copy"]["cta_suggestions"]  # install category
    _, photo = _clip(db, pid, mtype="photo")
    kit = {"text_style": "brand_tape", "secondary_color": "#101010",
           "end_card": {"variant": "split_frame", "background": "brand_image", "background_media_id": photo,
                        "components": {"platforms": True, "brand_line": False}, "sec": 2.0,
                        "tagline": "Build a kingdom, hex by hex", "cta_text": "Play free now",
                        "platforms": ["Steam", "App Store"], "cta_style": "outline"}}
    r = client.put(f"/api/projects/{pid}/brand-kit", headers=h, json=kit)
    assert r.status_code == 200, r.text
    assert r.json()["brand_kit"]["end_card"]["variant"] == "split_frame"
    assert r.json()["brand_kit"]["text_style"] == "brand_tape"
    bad = [{"text_style": "nope"}, {"end_card": {"variant": "nope"}}, {"end_card": {"layout": "nope"}},
           {"end_card": {"components": {"sparkles": True}}}, {"end_card": {"sec": 30}},
           {"end_card": {"tagline": "x" * 100}}, {"end_card": {"tagline": "The best game, guaranteed"}},
           {"end_card": {"platforms": ["a", "b", "c", "d", "e"]}}, {"end_card": {"cta_style": "neon"}},
           {"end_card": {"background_media_id": 999999}}, {"end_card": {"extra": 1}}]
    for b in bad:
        assert client.put(f"/api/projects/{pid}/brand-kit", headers=h, json=b).status_code == 422, b


def test_brand_kit_preview_png(client, auth):
    h = auth("creative")
    pid = _project(client, h, "D")
    for body in ({"kind": "text", "text_style": "comic_burst", "text": "Build *your* kingdom"},
                 {"kind": "end_card", "end_card_variant": "minimal_gradient", "aspect_ratio": "16:9",
                  "brand_kit": {"primary_color": "#2266FF", "end_card": {"tagline": "Hex by hex"}}}):
        r = client.post(f"/api/projects/{pid}/brand-kit/preview", headers=h, json=body)
        assert r.status_code == 200, r.text
        assert r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"
    assert client.post(f"/api/projects/{pid}/brand-kit/preview", headers=h,
                       json={"kind": "text", "text_style": "nope"}).status_code == 422
    assert client.post(f"/api/projects/{pid}/brand-kit/preview", headers=h,
                       json={"aspect_ratio": "2:3"}).status_code == 422
    # 1:1 is a render format, so its preview is drawn too
    assert client.post(f"/api/projects/{pid}/brand-kit/preview", headers=h,
                       json={"aspect_ratio": "1:1"}).status_code == 200


def test_edit_profile_and_look_in_brand_kit(client, auth):
    """The project's default edit profile and colour look (edit_tools.json), with panel options."""
    h = auth("creative")
    pid = _project(client, h, "E")
    opts = client.get(f"/api/projects/{pid}/brand-kit", headers=h).json()["options"]
    assert any(p["name"] == "punchy" for p in opts["edit_profiles"])
    assert any(lk["name"] == "vibrant_pop" for lk in opts["looks"]) and opts["goal_profiles"]["sharing"] == "hype"
    r = client.put(f"/api/projects/{pid}/brand-kit", headers=h, json={"edit_profile": "calm", "look": "warm_cinematic"})
    assert r.status_code == 200 and r.json()["brand_kit"]["edit_profile"] == "calm"
    for bad in ({"edit_profile": "nope"}, {"look": "nope"}):
        assert client.put(f"/api/projects/{pid}/brand-kit", headers=h, json=bad).status_code == 422


def test_category_noun_in_brand_kit(client, auth):
    """N-13 category_by (read by qa.category_noun and n13_comprehension): the brand kit stores the category noun
    and the API reads it back; an empty noun is refused."""
    h = auth("creative")
    pid = _project(client, h, "N")
    r = client.put(f"/api/projects/{pid}/brand-kit", headers=h, json={"category_noun": "deckbuilder"})
    assert r.status_code == 200 and r.json()["brand_kit"]["category_noun"] == "deckbuilder"
    assert client.get(f"/api/projects/{pid}/brand-kit", headers=h).json()["brand_kit"]["category_noun"] == "deckbuilder"
    assert client.put(f"/api/projects/{pid}/brand-kit", headers=h, json={"category_noun": ""}).status_code == 422
