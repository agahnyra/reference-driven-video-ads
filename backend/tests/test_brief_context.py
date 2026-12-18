"""Brief and project context (Ç-34): field validation and storage, the brief_context helpers, the RQ2-safe
rule (no user text and the default language -> prompts byte-identical), the brief language (Ç-35) and the fact
check of generated copy (R9), including Turkish number forms."""
from decimal import Decimal
from types import SimpleNamespace as NS

import pytest
from pydantic import ValidationError

from app.core.rules import load_instruction, load_settings
from app.p1_brief.context import (
    brief_context,
    context_block,
    fact_check,
    has_user_text,
    language_info,
    number_tokens,
    with_brief_context,
)
from app.p1_brief.schemas import BriefIn, BriefPatch, ProjectIn, ProjectPatch

EN = {"code": "en", "label": "English", "prompt_name": "English"}
TR = {"code": "tr", "label": "Türkçe", "prompt_name": "Turkish"}


def _brief(**kw):
    base = {"product_name": "Hexlon", "brand_name": "Orba", "purpose": None, "target_audience": None, "avoid": None,
            "cta_text": "Play now"}
    return NS(**(base | kw))


def _project(**kw):
    return NS(**({"description": None, "facts": None} | kw))


# ----------------------------------------------------------------------------- schemas
def test_schema_strips_empties_and_limits():
    p = ProjectIn(name="P", category_id=1, description="  A strategy game.  ", facts=[" Free to play ", "", "  "])
    assert p.description == "A strategy game." and p.facts == ["Free to play"]
    assert ProjectIn(name="P", category_id=1, description="   ", facts=["", " "]).description is None
    assert ProjectIn(name="P", category_id=1, facts=["", " "]).facts is None
    lim = load_settings("brief_context").get("limits")
    with pytest.raises(ValidationError, match="at most"):
        ProjectPatch(facts=["x"] * (lim["project_facts_max"] + 1))
    with pytest.raises(ValidationError, match="at most"):
        ProjectPatch(facts=["x" * (lim["project_fact_max_chars"] + 1)])
    with pytest.raises(ValidationError, match="at most"):
        ProjectPatch(description="x" * (lim["project_description_max_chars"] + 1))
    b = BriefPatch(purpose="  Show the new map ", target_audience="", avoid=None)
    assert b.purpose == "Show the new map" and b.target_audience is None
    assert b.model_dump(exclude_unset=True) == {"purpose": "Show the new map", "target_audience": None,
                                                "avoid": None}
    for k in ("purpose", "target_audience", "avoid"):
        with pytest.raises(ValidationError, match="at most"):
            BriefPatch(**{k: "x" * (lim[f"{k}_max_chars"] + 1)})


# ----------------------------------------------------------------------------- context helpers
def test_brief_context_only_non_empty_items():
    ctx = brief_context(_brief(purpose=" Launch the new mode ", avoid="  "),
                        _project(description="", facts=[" Free to play", "", None]))
    assert ctx == {"language": EN, "product_name": "Hexlon", "brand_name": "Orba", "purpose": "Launch the new mode",
                   "project_facts": ["Free to play"]}
    assert brief_context(None, None) == {"language": EN}  # no brief: the settings default
    assert "cta_text" not in brief_context(_brief(), _project())  # the CTA is not part of the context block


def test_no_user_text_keeps_prompt_byte_identical():
    """RQ2-safe rule: product and brand names alone never switch the block on."""
    prompt = "SYSTEM PROMPT\nline 2\n"
    assert not has_user_text(brief_context(_brief(), _project()))
    assert context_block(_brief(), _project()) == ("", None)
    out, tag = with_brief_context(prompt, _brief(purpose="   "), _project(facts=["", " "]))
    assert out == prompt and out.encode() == prompt.encode() and tag is None
    out, tag = with_brief_context(prompt, None, None)
    assert out == prompt and tag is None


def test_context_block_golden():
    ins = load_instruction("brief_context")
    block, tag = context_block(_brief(purpose="Show the new co-op mode", target_audience="Strategy fans, 25-40",
                                      avoid="Prices"),
                               _project(description="A hex-tile strategy game.", facts=["Free to play", "2-4 players"]))
    assert tag == f"brief_context.md@{ins.version}" == "brief_context.md@1.1"
    assert block == ins.text + "\n\n" + "\n".join([
        "Brief context:",
        "- Language of all copy: English",
        "- Product: Hexlon",
        "- Brand: Orba",
        "- Purpose of this ad (key message): Show the new co-op mode",
        "- Target audience: Strategy fans, 25-40",
        "- Must not say or show: Prices",
        "- About the product: A hex-tile strategy game.",
        "- Verified product facts:",
        "  - Free to play",
        "  - 2-4 players"])
    out, tag2 = with_brief_context("P", _brief(avoid="Prices"), _project())
    assert out.startswith("P\n\n" + ins.text) and out.endswith("- Verified product facts: (none given)")
    assert tag2 == tag


# ----------------------------------------------------------------------------- fact check (R9)
def test_number_tokens_normalised():
    toks = number_tokens("10K players, 1.000 maps, 1,000 heroes, 4,5 stars, 4.5 stars, 2v2, %50, 3D")
    assert [(t.raw, t.value) for t in toks] == [
        ("10K", Decimal(10000)), ("1.000", Decimal(1000)), ("1,000", Decimal(1000)), ("4,5", Decimal("4.5")),
        ("4.5", Decimal("4.5")), ("2", 2), ("2", 2), ("50", 50), ("3", 3)]


def test_fact_check_golden():
    """Golden case: 10K is supported by the fact '10,000 players'; 2-4 by the description; 50% and #1 are not."""
    ctx = brief_context(_brief(purpose="Grow the player base"),
                        _project(description="Hex strategy for 2-4 players.", facts=["Over 10,000 players"]))
    issues = fact_check("Join 10K players! 2-4 player battles. 50% off, rated #1.", ctx, extra=["Play now"])
    assert [(i["token"], i["rule"], i["severity"]) for i in issues] == [
        ("50", "unsupported_number", "warning"), ("1", "unsupported_number", "warning")]
    assert "R9" in issues[0]["message"]
    assert fact_check("Play now", ctx) == []
    assert fact_check("", ctx) == []


def test_fact_check_sources_and_avoid():
    ctx = brief_context(_brief(product_name="Hexlon 2", avoid="Never mention 99 levels"), _project())
    assert fact_check("Hexlon 2 is here", ctx) == []                       # product name supports its number
    assert [i["token"] for i in fact_check("99 levels", ctx)] == ["99"]    # 'avoid' never supports a claim
    assert fact_check("Season 3 starts", ctx, extra=["Play season 3"]) == []  # e.g. the brief's CTA text
    assert [i["token"] for i in fact_check("100 maps", {})] == ["100"]


def test_fact_check_tolerance_from_settings():
    cfg = load_settings("brief_context")
    fc = dict(cfg.get("fact_check"))
    assert fc["abs_tolerance"] == 0 and fc["rel_tolerance"] == 0
    loose = NS(get=lambda k: (fc | {"rel_tolerance": 0.1}) if k == "fact_check" else cfg.get(k))
    ctx = {"project_facts": ["100 maps"]}
    assert fact_check("105 maps", ctx, loose) == []
    assert len(fact_check("105 maps", ctx)) == 1
    off = NS(get=lambda k: (fc | {"rules": []}) if k == "fact_check" else cfg.get(k))
    assert fact_check("105 maps", ctx, off) == []


# ----------------------------------------------------------------------------- brief language (Ç-35)
def test_language_settings_and_schema():
    lang = load_settings("brief_context").get("language")
    assert lang["default"] == "en" and set(lang["options"]) == {"en", "tr"}
    assert lang["options"]["tr"]["label"] == "Türkçe" and lang["options"]["en"]["label"] == "English"
    from app.models import Brief
    assert Brief.__table__.c.language.server_default.arg == lang["default"]  # backfill = settings default
    assert not Brief.__table__.c.language.nullable
    base = {"product_name": "T", "brand_name": "N", "channels": ["instagram_reels"], "goal": "sharing",
            "target_sec": 20}
    assert BriefIn(**base).language == "en" and BriefIn(**base, language="tr").language == "tr"
    for bad in ("de", "TR", "", None):
        with pytest.raises(ValidationError, match="language"):
            BriefIn(**base, language=bad)
    assert BriefPatch(language="tr").model_dump(exclude_unset=True) == {"language": "tr"}
    assert "language" not in BriefPatch(purpose="x").model_dump(exclude_unset=True)
    for bad in ("fr", None):
        with pytest.raises(ValidationError, match="language"):
            BriefPatch(language=bad)
    assert language_info("tr") == TR and language_info(None) == EN
    with pytest.raises(ValueError, match="unknown brief language"):
        language_info("de")


def test_language_block_rule():
    """Default language and no user text: byte-identical (RQ2 freeze). Another language appends the block even
    without user text: the language line and the brief_context.md instruction."""
    ins = load_instruction("brief_context")
    prompt = "SYSTEM PROMPT\n"
    out, tag = with_brief_context(prompt, _brief(language="en"), _project())
    assert out == prompt and tag is None
    out, tag = with_brief_context(prompt, _brief(language="tr"), _project())
    assert tag == f"brief_context.md@{ins.version}"
    assert out == prompt + "\n\n" + ins.text + "\n\n" + "\n".join([
        "Brief context:",
        "- Language of all copy: Turkish",
        "- Product: Hexlon",
        "- Brand: Orba",
        "- Verified product facts: (none given)"])
    assert brief_context(_brief(language="tr"), None)["language"] == TR
    assert "Language of all copy" in ins.text and "in every language" in ins.text


def test_number_tokens_turkish_golden():
    """Turkish forms: dates with month names or digits, number words with case suffixes, %50, 1.000, 4,5."""
    def toks(t):
        return [(x.raw, x.value) for x in number_tokens(t)]

    assert toks("31 Ağustos 2026'da çıkıyor") == [("31", 31), ("Ağustos", 8), ("2026", 2026)]
    assert toks("31.08.2026") == [("31", 31), ("08", 8), ("2026", 2026)]
    assert toks("August 31, 2026") == [("August", 8), ("31", 31), ("2026", 2026)]
    assert toks("ARALIK 2026") == [("ARALIK", 12), ("2026", 2026)]
    assert toks("11 dil desteği") == [("11", 11)]
    assert toks("%50 indirim") == [("50", 50)]
    assert toks("1.000 harita, 4,5 yıldız") == [("1.000", 1000), ("4,5", Decimal("4.5"))]
    assert toks("10 bin oyuncu") == [("10 bin", 10000)]
    assert toks("1 milyondan fazla, 2 MİLYON, 3 milyar'ı") == [
        ("1 milyondan", 10 ** 6), ("2 MİLYON", 2 * 10 ** 6), ("3 milyar", 3 * 10 ** 9)]
    assert toks("Over 2 million players") == [("2 million", 2 * 10 ** 6)]
    assert toks("5 bina") == [("5", 5)]                # not a number word
    assert toks("May the best team win") == []        # a month name counts only next to a number
    assert toks("Mayıs 2026") == [("Mayıs", 5), ("2026", 2026)]


def test_fact_check_turkish_golden():
    """Golden case: Turkish copy checked against English facts (and the other way round): the same numbers in
    another form are supported; a wrong month, an invented discount and a wrong count are not."""
    ctx = brief_context(_brief(language="tr"),
                        _project(facts=["Over 10,000 players", "Launches 31 August 2026", "Available in 11 languages"]))
    assert fact_check("10 bin oyuncu 31 Ağustos'ta seni bekliyor", ctx) == []
    assert fact_check("11 dilde oyna. Çıkış: 31.08.2026", ctx) == []
    issues = fact_check("31 Ekim 2026'da çıkıyor! %50 indirim, 1 milyon oyuncu, 12 dil.", ctx)
    assert [i["token"] for i in issues] == ["Ekim", "50", "1 milyon", "12"]
    tr_ctx = brief_context(_brief(language="en"), _project(facts=["10 bin oyuncu", "31 Ağustos 2026'da çıkıyor"]))
    assert fact_check("Join 10,000 players on August 31", tr_ctx) == []
    assert fact_check("1.000 harita", {"project_facts": ["1,000 maps"]}) == []


# ----------------------------------------------------------------------------- API (UC01)
def _brief_payload(**kw):
    return {"product_name": "Hexlon", "brand_name": "Orba", "channels": ["instagram_reels"], "goal": "sharing",
            "target_sec": 20} | kw


def test_api_project_and_brief_fields(client, auth):
    h = auth("creative")
    cat = client.post("/api/categories", headers=h, json={"name": "Game", "term_mapping": {},
                                                          "conversion_type": "install"}).json()
    r = client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"],
                                                      "description": " A game ", "facts": ["Free", " "]})
    assert r.status_code == 201, r.text
    p = r.json()
    assert p["description"] == "A game" and p["facts"] == ["Free"]
    pid = p["project_id"]
    legacy = client.post("/api/projects", headers=h, json={"name": "Q", "category_id": cat["category_id"]}).json()
    assert legacy["description"] is None and legacy["facts"] is None

    r = client.patch(f"/api/projects/{pid}", headers=h, json={"facts": ["Free to play", "2-4 players"]})
    assert r.status_code == 200 and r.json()["facts"] == ["Free to play", "2-4 players"]
    assert r.json()["description"] == "A game"  # untouched by a partial update
    r = client.patch(f"/api/projects/{pid}", headers=h, json={"description": "  ", "name": "P2"})
    assert r.json()["description"] is None and r.json()["name"] == "P2"
    assert client.patch(f"/api/projects/{pid}", headers=h, json={"name": None}).status_code == 422
    assert client.patch(f"/api/projects/{pid}", headers=h, json={"facts": ["x" * 10_000]}).status_code == 422
    assert client.patch("/api/projects/999999", headers=h, json={"name": "x"}).status_code == 404
    assert client.get(f"/api/projects/{pid}", headers=h).json()["facts"] == ["Free to play", "2-4 players"]

    r = client.post(f"/api/projects/{pid}/briefs", headers=h, json=_brief_payload(purpose=" Launch ", avoid=""))
    assert r.status_code == 201, r.text
    b = r.json()
    assert (b["purpose"], b["target_audience"], b["avoid"]) == ("Launch", None, None)
    old = client.post(f"/api/projects/{pid}/briefs", headers=h, json=_brief_payload()).json()
    assert old["purpose"] is None
    r = client.patch(f"/api/briefs/{b['brief_id']}", headers=h, json={"target_audience": "Strategy fans",
                                                                      "purpose": ""})
    assert (r.json()["purpose"], r.json()["target_audience"]) == (None, "Strategy fans")
    assert client.patch(f"/api/briefs/{b['brief_id']}", headers=h,
                        json={"avoid": "x" * 10_000}).status_code == 422


def test_api_brief_language(client, auth, monkeypatch):
    """Ç-35: BRIEF.language defaults to 'en', accepts 'tr', rejects other values (422); it is not a T3.4 input."""
    from app.api import core_routes
    from app.p3_analysis.roles import brief_change_affects_roles

    assert not brief_change_affects_roles({"language": "tr"})
    calls = []
    real = core_routes.recompute_project_roles
    monkeypatch.setattr(core_routes, "recompute_project_roles", lambda db, pid: calls.append(pid) or real(db, pid))
    h = auth("creative")
    cat = client.post("/api/categories", headers=h, json={"name": "Game", "term_mapping": {},
                                                          "conversion_type": "install"}).json()
    pid = client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"]}).json()[
        "project_id"]
    b = client.post(f"/api/projects/{pid}/briefs", headers=h, json=_brief_payload()).json()
    assert b["language"] == "en"
    r = client.post(f"/api/projects/{pid}/briefs", headers=h, json=_brief_payload(language="tr"))
    assert r.status_code == 201 and r.json()["language"] == "tr"
    assert client.post(f"/api/projects/{pid}/briefs", headers=h,
                       json=_brief_payload(language="de")).status_code == 422
    n = len(calls)
    r = client.patch(f"/api/briefs/{b['brief_id']}", headers=h, json={"language": "tr"})
    assert r.status_code == 200 and r.json()["language"] == "tr"
    assert len(calls) == n  # a language change never rewrites ROLE_SCORE
    for bad in ("de", None):
        assert client.patch(f"/api/briefs/{b['brief_id']}", headers=h, json={"language": bad}).status_code == 422
    assert client.get(f"/api/briefs/{b['brief_id']}", headers=h).json()["language"] == "tr"


# ----------------------------------------------------------------------------- Ç-10 recompute only on role inputs
def test_brief_change_affects_roles():
    from app.p3_analysis.roles import brief_change_affects_roles

    assert not brief_change_affects_roles({"purpose": "x", "target_audience": None, "avoid": "y"})
    assert not brief_change_affects_roles({"channels": ["instagram_reels"], "target_sec": 30, "cta_text": "Go"})
    assert not brief_change_affects_roles({})
    assert brief_change_affects_roles({"goal": "awareness"})
    assert brief_change_affects_roles({"profile_id": None, "purpose": "x"})


def test_text_only_brief_patch_keeps_role_scores(client, auth, monkeypatch):
    """A PATCH of the brief context text fields must not rewrite ROLE_SCORE (reproducibility of frozen configs)."""
    from app.api import core_routes

    calls = []
    real = core_routes.recompute_project_roles
    monkeypatch.setattr(core_routes, "recompute_project_roles", lambda db, pid: calls.append(pid) or real(db, pid))
    h = auth("creative")
    cat = client.post("/api/categories", headers=h, json={"name": "Game", "term_mapping": {},
                                                          "conversion_type": "install"}).json()
    pid = client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"]}).json()[
        "project_id"]
    bid = client.post(f"/api/projects/{pid}/briefs", headers=h, json=_brief_payload()).json()["brief_id"]
    assert calls == [pid]  # creating a brief makes it the latest one: recompute
    for body in ({"purpose": "Launch"}, {"target_audience": "Fans", "avoid": "Prices"}, {"purpose": ""},
                 {"cta_text": "Play"}):
        assert client.patch(f"/api/briefs/{bid}", headers=h, json=body).status_code == 200
    assert calls == [pid]
    assert client.patch(f"/api/briefs/{bid}", headers=h, json={"goal": "awareness", "purpose": "x"}).status_code == 200
    assert calls == [pid, pid]


def test_brief_and_project_expose_version_stamps(client, auth):
    """created_at/updated_at are read-only in BriefOut/ProjectOut; updated_at moves on an edit (printed brief stamp)."""
    from datetime import datetime

    h = auth("creative")
    cat = client.post("/api/categories", headers=h, json={"name": "Game", "term_mapping": {},
                                                          "conversion_type": "install"}).json()
    p = client.post("/api/projects", headers=h, json={"name": "P", "category_id": cat["category_id"]}).json()
    b = client.post(f"/api/projects/{p['project_id']}/briefs", headers=h, json=_brief_payload()).json()
    for o in (p, b):
        assert datetime.fromisoformat(o["created_at"]) <= datetime.fromisoformat(o["updated_at"])
    p2 = client.patch(f"/api/projects/{p['project_id']}", headers=h, json={"description": "A game"}).json()
    b2 = client.patch(f"/api/briefs/{b['brief_id']}", headers=h, json={"purpose": "Launch"}).json()
    assert p2["created_at"] == p["created_at"] and p2["updated_at"] > p["updated_at"]
    assert b2["created_at"] == b["created_at"] and b2["updated_at"] > b["updated_at"]
    assert client.get(f"/api/briefs/{b['brief_id']}", headers=h).json()["updated_at"] == b2["updated_at"]
    # read-only: a client value is ignored
    b3 = client.patch(f"/api/briefs/{b['brief_id']}", headers=h, json={"updated_at": "2000-01-01T00:00:00Z"}).json()
    assert b3["updated_at"] >= b2["updated_at"]
