"""Brief and project context in planning (Ç-34; R8, R9, UC12, T3.5; selection.json fact_check).

- Pure: fact-check issues of on-screen text become plan warnings (rule, level, slot, token, source, ref) and
  correction lines; corrections only when the brief context block was given.
- End to end with a fake model: (a) empty fields keep the concept and selection prompts byte-identical and record no
  tag; (b) filled fields append the block and record brief_context.md@1.1; (c) an invented number is sent back once
  and the plan ends clean; without the block it stays a warning; a user-edited text (UC12) gets a warning only.
"""
import re
from types import SimpleNamespace

from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from app.core.rules import load_instruction, load_settings
from app.p1_brief.context import context_block
from app.p4_planning import copycheck as cc
from tests.test_planning_e2e import _concept, av_video, library, queued  # noqa: F401 - pytest fixtures

BRIEF = SimpleNamespace(product_name="Hexlon", brand_name="Orba Games", purpose="Show the volcano race",
                        target_audience=None, avoid="no prices", cta_text="Play now")
PROJECT = SimpleNamespace(description="A deck-building game on a hex board for 2-4 players",
                          facts=["Over 10,000 players"],
                          brand_kit={"end_card": {"tagline": "Build your island before the volcano wakes in 3 days",
                                                  "cta_text": None}})


def test_fact_issues_map_to_plan_warnings():
    bc = cc.for_plan(BRIEF, PROJECT)
    assert bc.tag == load_instruction("brief_context").tag and bc.extra == ["Play now",
                                                             "Build your island before the volcano wakes in 3 days"]
    out = cc.text_issues([(0, "Join 10K players"), (2, None), (3, "50% off, rated #1"), (4, "Win in 3 days")],
                         bc.ctx, bc.extra)
    cfg = load_settings("selection")
    assert [(i.slots, i.token) for i in out] == [([3], "50"), ([3], "1")]  # 10K: facts; 3: the end-card tagline
    i = out[0]
    assert i.rule == "fact_check" and i.level == load_settings("brief_context").get("fact_check")["severity"]
    assert i.source == cfg.source("fact_check") and i.source.startswith("design decision")
    assert i.ref.startswith("F1b §6 / R9")
    assert i.message.startswith("slot 4 on-screen text: '50' does not appear in the brief")
    assert i.as_dict()["token"] == "50"
    assert cc.correction_lines(out)[0] == ("- fact_check: slot 4: number '50' in on_screen_text is not in the brief "
                                           "or the verified product facts; remove it or use a stated fact")
    # 'avoid' never supports a number; the CTA does
    assert [x.token for x in cc.text_issues([(0, "Play now: 2-4 players, no prices")], bc.ctx, bc.extra)] == []


def test_corrections_only_with_the_brief_context_block():
    empty = SimpleNamespace(**{**vars(BRIEF), "purpose": None, "avoid": None})
    bare = SimpleNamespace(description=None, facts=None, brand_kit={})
    bc = cc.for_plan(empty, bare)
    assert bc.tag is None and bc.wrapper is None and not cc.corrects(bc)
    assert cc.corrects(cc.for_plan(BRIEF, PROJECT))
    # still checked (warning) without the block: nothing supports the number
    assert [i.token for i in cc.text_issues([(0, "Top 10 game")], bc.ctx, bc.extra)] == ["10"]


WORDS = ["Build walls", "Trade wood", "Raise towers", "Defend home", "Plan ahead"]  # N-13 gaps


def _selector(state, invent, hook=None):
    """Picks distinct clips; writes an unsupported number on the hook while ``invent`` says so (``hook``: a fixed
    hook text instead)."""
    def r(system, parts, schema):
        text = parts[-1].text
        state["prompts"].append(text)
        slots = re.findall(r"slot (\d+) · sequence (\d+) · role (\w+)", text)
        blocks = re.split(r"\nslot \d+ · ", text)[1:]
        used, prev, out = set(), None, []
        for (n, _, role), block in zip(slots, blocks, strict=True):
            cands = [(int(c), int(s)) for c, s in re.findall(r"clip_id (\d+) · source shot (\d+)", block)]
            pick = next(c for c, s in cands if c not in used and s != prev)
            used.add(pick)
            prev = dict(cands)[pick]
            item = {"slot": int(n), "clip_id": pick, "rationale": f"{role}: fits",
                    "on_screen_text": (hook or ("Join 50K now" if invent(state) else "Grow a village"))
                    if role == "hook" else WORDS[int(n) % len(WORDS)] if int(n) % 2 else ""}  # N-13 gaps
            if "edit" in schema["properties"]["slots"]["items"]["properties"]:
                item["edit"] = {"treatments": [], "transition_out": None}
            out.append(item)
        state["n"] += 1
        ans = {"story": "A village grows.", "slots": out}
        if "video_edit" in schema["properties"]:
            ans["video_edit"] = {"rationale": "profile as is"}
        return ans
    return r


def _concept_rec(state):
    def r(system, parts, schema):
        state["concept"].append(parts[-1].text)
        return _concept(system, parts, schema)
    return r


def _plan(client, db, h, brief_id, invent, hook=None):
    from app.models import Plan
    from app.p4_planning.service import build_plan

    state = {"n": 0, "prompts": [], "concept": []}
    fake = FakeProvider({"plan_selection": _selector(state, invent, hook), "plan_concept": _concept_rec(state)})
    registry.set_override(lambda task, fb: fake)
    try:
        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h,
                              json={"concept": "none"}).json()["plan_id"]  # the plain stage, without a concept
        build_plan(db, db.get(Plan, plan_id))
    finally:
        registry.set_override(None)
    return client.get(f"/api/plans/{plan_id}", headers=h).json(), fake, state


def test_brief_context_in_planning_end_to_end(client, library, queued, db):  # noqa: F811 - imported fixtures
    h, pid, brief_id, _ = library
    from app.models import Brief, Project

    # a brief PATCH rescores the library (the fixture's role scores are hand-set): do it once before (a) so that (a)
    # and (b) see the same candidates; an empty value clears the field again
    for v in ("x", ""):
        assert client.patch(f"/api/briefs/{brief_id}", headers=h, json={"purpose": v}).status_code == 200

    # (a) empty fields: no block, no tag; an invented number is a warning but not sent back (RQ2 freeze)
    p0, _, s0 = _plan(client, db, h, brief_id, lambda s: True)
    assert p0["selection"]["brief_context"] is None and p0["concept"]["options"]["brief_context"] is None
    assert p0["selection"]["correction_rounds"] == 0 and len(s0["prompts"]) == 1
    assert all("Brief context:" not in t for t in s0["prompts"] + s0["concept"])
    fc = [i for i in p0["issues"] if i["rule"] == "fact_check"]
    assert [(i["level"], i["token"], i["slots"]) for i in fc] == [("warning", "50K", [0])] and p0["errors"] == 0

    # (b) filled fields: the same prompts plus the block, tag recorded (R8)
    assert client.patch(f"/api/projects/{pid}", headers=h, json={
        "description": "A deck-building strategy game on a hex board",
        "facts": ["Build your island before the volcano wakes", "Over 10,000 players"]}).status_code == 200
    assert client.patch(f"/api/briefs/{brief_id}", headers=h,
                        json={"purpose": "Show that every card changes the board"}).status_code == 200
    db.expire_all()
    block, tag = context_block(db.get(Brief, brief_id), db.get(Project, pid))
    assert tag == load_instruction("brief_context").tag and block.endswith("  - Over 10,000 players")
    p1, fake, s1 = _plan(client, db, h, brief_id, lambda s: s["n"] == 0)
    assert s1["concept"][0] == f"{s0['concept'][0]}\n\n{block}"  # byte-identical base + the block
    assert s1["prompts"][0] == f"{s0['prompts'][0]}\n\n{block}"
    assert p1["selection"]["brief_context"] == tag and p1["concept"]["options"]["brief_context"] == tag

    # (c) the invented number went back in one correction round; the corrected answer is clean
    assert p1["selection"]["correction_rounds"] == 1
    sel = [c for c in fake.calls if c["task"] == "plan_selection"]
    assert "- fact_check: slot 1: number '50K' in on_screen_text is not in the brief" in sel[1]["history"][0][1]
    assert not [i for i in p1["issues"] if i["rule"] == "fact_check"] and p1["errors"] == 0

    # still invented after the rounds → kept as a warning
    p2, _, s2 = _plan(client, db, h, brief_id, lambda s: True)
    rounds = load_settings("llm").get("max_correction_rounds")
    assert p2["selection"]["correction_rounds"] == rounds and len(s2["prompts"]) == rounds + 1
    assert [i["token"] for i in p2["issues"] if i["rule"] == "fact_check"] == ["50K"] and p2["errors"] == 0

    # UC12: a user-edited text is checked too, warning only; a stated fact is fine
    slot = p1["sequences"][0]["slots"][0]
    r = client.patch(f"/api/slots/{slot['slot_id']}", headers=h, json={"on_screen_text": "50% off today"})
    assert r.status_code == 200 and r.json()["errors"] == 0
    assert [(i["token"], i["level"]) for i in r.json()["issues"] if i["rule"] == "fact_check"] == [("50", "warning")]
    r = client.patch(f"/api/slots/{slot['slot_id']}", headers=h, json={"on_screen_text": "10,000 players already"})
    assert not [i for i in r.json()["issues"] if i["rule"] == "fact_check"]
