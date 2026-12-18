"""BRIEF.language in planning (Ç-35; R9, UC12; selection.json claim_terms_language, rule_text_language).

- Pure: Turkish claim terms (with suffixes) are caught only for a Turkish brief; the cue check reads a line as
  English or Turkish only when the cues clearly agree, and names never count.
- End to end with a fake model: an explicit 'en' keeps the concept and selection prompts byte-identical (no block,
  no tag); 'tr' appends the block with the language line and records the tag; a Turkish claim term and an English
  line in a Turkish brief are warnings; a user-edited text (UC12) is checked the same way.
"""
from types import SimpleNamespace

from app.p1_brief.context import context_block
from app.p4_planning import copycheck as cc
from tests.test_brief_context_planning import _plan
from tests.test_planning_e2e import _concept, av_video, library, queued  # noqa: F401 - pytest fixtures


def _ctx(lang):
    b = SimpleNamespace(product_name="Hexlon", brand_name="Orba Games", purpose=None, target_audience=None,
                        avoid=None, cta_text=None, language=lang)
    return cc.for_plan(b, SimpleNamespace(description=None, facts=None, brand_kit={})).ctx


def test_turkish_claim_terms_only_for_a_turkish_brief():
    texts = [(0, "En iyisi burada"), (1, "Garantili kazanç"), (2, "Bir numaralı strateji oyunu"),
             (3, "%100 ÜCRETSİZ"), (4, "Haritayı değiştir"), (5, "Enerjin bitmeden çıkışa ulaş")]
    tr = cc.claim_issues(texts, _ctx("tr"))
    assert [(i.slots, i.rule, i.level) for i in tr] == [([0], "r9_claim", "warning"), ([1], "r9_claim", "warning"),
                                                       ([2], "r9_claim", "warning"), ([3], "r9_claim", "warning")]
    assert "['ücretsiz', '%100']" in tr[3].message and tr[0].source.startswith("design decision")
    assert cc.claim_issues(texts, _ctx("en")) == []  # English briefs: only the unchanged base list (check_plan)


def test_language_cues():
    cues = cc.load_settings("selection").get("rule_text_language")["cues"]
    assert cc.detect_language("Reach the exit before your energy runs out", cues)[0] == "en"
    assert cc.detect_language("Enerjin bitmeden çıkışa ulaş", cues)[0] == "tr"
    assert cc.detect_language("Her kart haritayı değiştirir", cues)[0] == "tr"
    assert cc.detect_language("Hexlon", cues) == (None, [])  # no cue: not flagged
    assert cc.detect_language("Play now", cues) == (None, [])
    assert cc.detect_language("Şölen", cues, strip=["Şölen"]) == (None, [])  # a name with Turkish letters
    tr = cc.language_issues([(0, "Reach the exit before your energy runs out"), (1, "Haritayı değiştir"),
                             (2, "Hexlon")], _ctx("tr"))
    assert [(i.rule, i.level, i.slots) for i in tr] == [("text_language", "warning", [0])]
    assert tr[0].message.startswith("slot 1: on-screen text reads as English (") and tr[0].message.endswith(
        "but the brief language is Turkish")
    en = cc.language_issues([(0, "Her kart haritayı değiştirir"), (1, "Reach the exit")], _ctx("en"))
    assert [i.slots for i in en] == [[0]]


def test_brief_language_in_planning_end_to_end(client, library, queued, db):  # noqa: F811 - imported fixtures
    h, pid, brief_id, _ = library
    from app.models import Brief, Project

    for v in ("x", ""):  # rescore once (see test_brief_context_in_planning_end_to_end)
        assert client.patch(f"/api/briefs/{brief_id}", headers=h, json={"purpose": v}).status_code == 200
    p0, _, s0 = _plan(client, db, h, brief_id, lambda s: False)

    # explicit 'en' (the default): byte-identical prompts, no tag
    assert client.patch(f"/api/briefs/{brief_id}", headers=h, json={"language": "en"}).status_code == 200
    p1, _, s1 = _plan(client, db, h, brief_id, lambda s: False)
    assert s1["prompts"] == s0["prompts"] and s1["concept"] == s0["concept"]
    assert p1["selection"]["brief_context"] is None and p1["concept"]["options"]["brief_context"] is None

    # 'tr': the block with the language line, tag recorded; a Turkish claim term is a warning
    assert client.patch(f"/api/briefs/{brief_id}", headers=h, json={"language": "tr"}).status_code == 200
    db.expire_all()
    block, tag = context_block(db.get(Brief, brief_id), db.get(Project, pid))
    assert tag and "- Language of all copy: Turkish" in block
    p2, _, s2 = _plan(client, db, h, brief_id, lambda s: False, hook="En iyi oyun")
    assert s2["prompts"][0] == f"{s0['prompts'][0]}\n\n{block}" and s2["concept"][0] == f"{s0['concept'][0]}\n\n{block}"
    assert p2["selection"]["brief_context"] == tag and p2["concept"]["options"]["brief_context"] == tag
    got = [(i["rule"], i["slots"]) for i in p2["issues"] if i["rule"] in ("r9_claim", "text_language")]
    assert got == [("r9_claim", [0])] and p2["errors"] == 0

    # an English line in a Turkish brief
    p3, _, _ = _plan(client, db, h, brief_id, lambda s: False, hook="Reach the exit")
    assert [(i["rule"], i["level"], i["slots"]) for i in p3["issues"] if i["rule"] == "text_language"] == [
        ("text_language", "warning", [0])] and p3["errors"] == 0

    # UC12: a user-edited text gets the same warnings
    slot = p3["sequences"][0]["slots"][0]
    r = client.patch(f"/api/slots/{slot['slot_id']}", headers=h, json={"on_screen_text": "Garantili ödül"})
    assert r.status_code == 200 and r.json()["errors"] == 0
    assert sorted(i["rule"] for i in r.json()["issues"] if i["rule"] in ("r9_claim", "text_language")) == ["r9_claim"]


def test_claim_terms_hits_for_audio():
    assert cc.claim_terms_hits("Proven and GARANTİLİ", "tr") == ["proven", "garanti"]
    assert cc.claim_terms_hits("Proven and garantili", "en") == ["proven"]
    assert cc.claim_terms_hits("Nothing to claim", None) == []
