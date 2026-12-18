"""Story beats on the planning side (selection.json rule_accent_purpose, F3x-3 design §13): accents carry a story-beat
purpose in the selection schema, the prompt shows each slot's code-computed position and the beats that fit, cleaning
keeps the purpose, and check_plan warns (no correction round) on a missing or ill-fitting purpose and on more accents
than the video maximum. The render applies the budget."""
from jsonschema import Draft202012Validator

from app.core.rules import load_settings
from app.p4_planning.rules import PlannedSlot, check_plan, errors
from app.p4_planning.selection import (
    ClipInfo,
    EditContext,
    build_prompt,
    selection_schema,
    validate_edits,
)
from app.p4_planning.template import SlotSpec, Template
from app.p4_planning.treatments import SlotCtx, clean_slot_edit, load_catalog

ROLES = ["hook", "feature", "feature", "usage", "climax", "closing"]
ACCENT_RULES = {"editor_accent_purpose", "editor_accent_budget"}


def _cat():
    cat = load_catalog()
    assert cat is not None and cat.accents, "edit_tools.json 1.6 with accents is installed"
    return cat


def _tpl(roles=ROLES):
    return Template("test", roles, [SlotSpec(i, r, 0, 2.5, 1.0, 4.0) for i, r in enumerate(roles)], 2.5 * len(roles),
                    [])


def _slot(i, role, edit=None):
    return PlannedSlot(index=i, sequence_index=i, role=role, clip_id=100 + i, shot_id=200 + i, clip_start=0.0,
                       clip_end=10.0, in_point=0.0, out_point=2.5, min_sec=1.0, max_sec=4.0, role_score=4.0,
                       tags={"product_part": f"part {i}", "setting": f"place {i}", "scale": "medium"}, edit=edit)


def _e(*treatments, out=None, source=None):
    e = {"treatments": list(treatments), "transition_out": out}
    if source:
        e["source"] = source
    return e


def _accent_issues(slots):
    iss = check_plan(slots, 2.5 * len(slots))
    assert not [i for i in errors(iss) if i.rule in ACCENT_RULES]  # informative only: never an error
    return [i for i in iss if i.rule in ACCENT_RULES]


def test_schema_has_purpose_on_accents_only():
    cat = _cat()
    ec = EditContext(cat, "sharing", "punchy")
    schema = selection_schema(ec)
    edit = schema["properties"]["slots"]["items"]["properties"]["edit"]["properties"]
    slot_alts = {a["properties"]["tool"]["const"]: a for a in edit["treatments"]["items"]["anyOf"]}
    bnd_alts = {a["properties"]["tool"]["const"]: a for a in edit["transition_out"]["anyOf"] if "properties" in a}
    purposes = ["payoff", "open", "build", "reveal", "cta", "turn"]
    for t in cat.accents["slot_tools"]:
        assert sorted(slot_alts[t]["properties"]["purpose"]["enum"]) == sorted(purposes)
    for t in ("ken_burns", "headline", "framing"):
        assert t in slot_alts and "purpose" not in slot_alts[t]["properties"]
    assert "purpose" not in bnd_alts["cut"]["properties"] and "purpose" in bnd_alts["whip"]["properties"]
    assert all(a["additionalProperties"] is False for a in [*slot_alts.values(), *bnd_alts.values()])
    v = Draft202012Validator(edit["transition_out"])
    assert not list(v.iter_errors({"tool": "whip", "purpose": "turn"}))
    assert list(v.iter_errors({"tool": "cut", "purpose": "turn"}))  # a cut is never an accent
    assert list(v.iter_errors({"tool": "whip", "purpose": "drama"}))


def test_clean_keeps_the_purpose_of_accents():
    cat = _cat()
    ctx = SlotCtx(3, "feature", False, False)
    kept, dropped = clean_slot_edit(cat, _e({"tool": "callout", "params": {"label": "Choose a reward"},
                                             "purpose": "reveal"}, {"tool": "ken_burns", "params": {}},
                                            out={"tool": "whip", "params": {}, "purpose": "turn"}),
                                    ctx, "sharing", [])
    assert not dropped
    assert kept["treatments"][0] == {"tool": "callout", "params": {"label": "Choose a reward"}, "purpose": "reveal"}
    assert kept["treatments"][1] == {"tool": "ken_burns", "params": {}}
    assert kept["transition_out"] == {"tool": "whip", "params": {}, "purpose": "turn"}


def test_prompt_shows_positions_beats_and_the_budget():
    cat = _cat()
    tpl = _tpl()
    clips = [[ClipInfo(clip_id=i + 1, shot_id=i + 1, media_id=1, start=0.0, end=6.0, description=f"clip {i}",
                       tags={}, role_scores={r: 4.0 for r in ROLES}, feature_scores={}, valence="positive",
                       dominant_emotion="excitement")] for i in range(len(ROLES))]
    brief = {"product_name": "P", "brand_name": "B", "category": "game", "goal": "sharing", "channel": "reels"}
    text = build_prompt(tpl, clips, brief, {}, ec=EditContext(cat, "sharing", "punchy"))
    assert "Accent budget (code-enforced)" in text
    assert "story position: first (beats: open) · cut after it: first (beats: open)" in text
    assert "story position: middle (beats: reveal, turn)" in text
    assert "story position: into_climax (beats: build, reveal) · cut after it: into_climax" in text
    assert "story position: climax (beats: payoff, build)" in text
    assert "story position: closing (beats: cta)" in text


def test_purpose_warnings_and_no_correction_round():
    """A pattern seen in live plans: accents on most slots. A middle accent without reveal/turn, a wrong position or
    a tool that is not a device of its purpose gives a warning; a user edit is not judged (R6); validation stays
    clean."""
    plain = _e()
    slots = [_slot(0, "hook", _e({"tool": "punch_in", "params": {}}, out={"tool": "cut", "params": {}})),  # inferred
             _slot(1, "feature", _e({"tool": "callout", "params": {}, "purpose": "reveal"})),
             _slot(2, "feature", _e({"tool": "punch_in", "params": {}}, out={"tool": "whip", "params": {},
                                                                              "purpose": "payoff"})),
             _slot(3, "usage", _e({"tool": "speed", "params": {}, "purpose": "reveal"}, source="user")),
             _slot(4, "climax", _e({"tool": "impact", "params": {}, "purpose": "payoff"},
                                   {"tool": "freeze", "params": {}, "purpose": "cta"})),
             _slot(5, "closing", plain)]
    iss = _accent_issues(slots)
    msgs = {tuple(i.slots): i.message for i in iss if i.rule == "editor_accent_purpose"}
    assert [i.rule for i in iss if not i.slots] == ["editor_accent_budget"]  # 7 accents, user edit counted
    assert set(msgs) == {(2,), (2, 3), (4,)}
    assert "no purpose and no story beat at the middle position" in msgs[(2,)]
    assert "purpose payoff does not fit the middle position" in msgs[(2, 3)]
    assert "purpose cta does not fit the climax position" in msgs[(4,)]
    # not a device of its (fitting) purpose
    slots[1] = _slot(1, "feature", _e({"tool": "speed", "params": {}, "purpose": "reveal"}))
    assert any("speed is not a reveal device" in i.message for i in _accent_issues(slots))
    # the model's answer with such a purpose is not an edit error, so no correction round is spent on it
    cat = _cat()
    ans = {"slots": [{"slot": s.index + 1, "on_screen_text": "", "edit": s.edit} for s in slots]}
    assert not [e for e in validate_edits(ans, _tpl(), EditContext(cat, "sharing", "punchy")) if "purpose" in e]


def test_accent_budget_warning():
    acfg = load_settings("edit_tools").get("accents")
    roles = ["hook", *["feature"] * (acfg["max"] + 1), "climax", "closing"]
    slots = [_slot(0, "hook", _e({"tool": "punch_in", "params": {}, "purpose": "open"}))]
    slots += [_slot(i, r, _e({"tool": "callout", "params": {}, "purpose": "reveal"}))
              for i, r in enumerate(roles[1:-2], start=1)]
    slots += [_slot(len(roles) - 2, "climax", _e({"tool": "impact", "params": {}, "purpose": "payoff"})),
              _slot(len(roles) - 1, "closing", _e())]
    budget = [i for i in _accent_issues(slots) if i.rule == "editor_accent_budget"]
    assert len(budget) == 1 and f"(at most {acfg['max']} per video)" in budget[0].message
    # clean plans (no accents) and plans without edit decisions have no accent issues
    assert not _accent_issues([_slot(i, r, _e()) for i, r in enumerate(ROLES)])
    assert not _accent_issues([_slot(i, r) for i, r in enumerate(ROLES)])


def test_empty_treatments_mean_clean():
    """An explicit empty list from the model is stored as [] and the render keeps the slot clean; the prompt says so
    instead of "the profile recipe fills an empty slot"."""
    cat = _cat()
    kept, dropped = clean_slot_edit(cat, _e(out={"tool": "cut", "params": {}}), SlotCtx(7, "climax", False, False),
                                    "conversion", [])
    assert kept["treatments"] == [] and not dropped
    clips = [[ClipInfo(clip_id=i + 1, shot_id=i + 1, media_id=1, start=0.0, end=6.0, description=f"clip {i}",
                       tags={}, role_scores={r: 4.0 for r in ROLES}, feature_scores={}, valence="positive",
                       dominant_emotion="excitement")] for i in range(len(ROLES))]
    brief = {"product_name": "P", "brand_name": "B", "category": "game", "goal": "conversion", "channel": "reels"}
    text = build_prompt(_tpl(), clips, brief, {}, ec=EditContext(cat, "conversion", "punchy"))
    assert "an empty treatments list keeps the slot clean" in text and "recipe used where you leave" not in text
