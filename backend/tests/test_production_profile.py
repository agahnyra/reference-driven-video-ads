"""The production edit profile (values from the creative direction, rule G8).
Hard cuts stay 55-75 % of the cuts, a whip only where the place or
the product state changes (measured direction, else a zoom), never a dissolve, punch-ins on the action peaks at
most x1.10, a jump-zoom inside long shots, a slow push on plain shots (never on top of shake), kinetic headlines,
reachable speed ramps (x1.6 -> x1.0 over the head of the shot); default for a conversion product demo."""
from types import SimpleNamespace

from app.core.rules import load_settings
from app.p5_render.edit_tools import SlotCtx, Treatment, default_profile, resolve_edit
from app.p5_render.effects import ZoomPlan
from app.p5_render.service import punch_cap, shake_guard, state_change, whip_fallback

ROLES = ["hook", "feature", "feature", "usage", "usage", "usage", "climax", "climax", "closing", "closing"]
TEXT = {0, 2, 4, 6, 8}
CHANGE = {0, 1, 3, 4, 7}  # the cuts after these slots change the place or the product state


def slots(roles=ROLES):
    out = []
    for i, r in enumerate(roles):
        cat = None
        if i < len(roles) - 1:
            cat = "after_hook" if i == 0 else "scene_change"
            if i > 0 and roles[i + 1] == "climax" and r != "climax":
                cat = f"into_climax|{cat}"
        out.append(SlotCtx(900 + i, r, False, cat, 2.0, i in TEXT, i in CHANGE))
    return out


def production(ss=None, decisions=None):
    return resolve_edit(ss or slots(), "conversion", decisions, overrides={"edit_profile": "production"})


def test_conversion_product_demo_defaults_to_production():
    assert default_profile("conversion", content_types=["product_demo", "unboxing"]) == "production"
    assert default_profile("conversion", content_types=["gameplay"]) == "production"
    assert default_profile("awareness", content_types=["product_demo"]) == "production"
    ep = resolve_edit(slots(), "conversion", None, content_types=["product_demo"])
    assert ep.profile == "production" and ep.profile_source == "goal:conversion"
    # a model or user choice in the plan still wins (R6)
    ep2 = resolve_edit(slots(), "conversion", {"video": {"profile": "punchy"}}, content_types=["product_demo"])
    assert ep2.profile == "punchy"


def test_whips_only_on_place_or_state_changes_and_cuts_stay_the_majority():
    ep = production()
    kinds = [b.tool for b in ep.boundaries]
    whips = [i for i, k in enumerate(kinds) if k == "whip"]
    assert whips and all(i in CHANGE for i in whips), kinds
    assert all(b - a >= 2 for a, b in zip(whips, whips[1:], strict=False)), kinds  # min_gap_cuts 2
    assert len(whips) <= 3 and "dissolve" not in kinds
    share = kinds.count("cut") / len(kinds)
    assert 0.55 <= share <= 0.75 + 1e-9, (share, kinds)  # CD G8
    assert all(ep.boundaries[i].source == "profile change" for i in whips)


def test_no_dissolve_even_when_decided():
    dec = {"slots": {"901": {"source": "model", "treatments": [],
                             "transition_out": {"tool": "dissolve", "params": {}, "purpose": "turn"}}}}
    ep = production(decisions=dec)
    assert ep.boundaries[1].tool != "dissolve"
    assert any(d["tool"] == "dissolve" and "never" in d["reason"] for d in ep.dropped)


def test_long_shot_gets_one_jump_zoom():
    ss = slots()
    ss[9].length = 3.3  # creative direction Ad A beat 10: a 3.3 s shot changes once
    ep = production(ss)
    t = [t for t in ep.slots[9] if t.tool == "punch_in"]
    assert t and t[0].source == "profile long_shot" and t[0].params["at"] == "middle" and t[0].params["zoom"] <= 0.1


def test_action_slots_get_a_punch_in_on_their_peak():
    ep = production()
    punches = [(i, t) for i, ts in enumerate(ep.slots) for t in ts if t.tool == "punch_in"]
    action = [(i, t) for i, t in punches if t.source.endswith(":action")]
    assert action and all(ROLES[i] in ("feature", "usage") and t.params["at"] == "peak" for i, t in action)
    assert all(t.params["zoom"] <= 0.1 for _, t in punches)
    assert ep.accents["budget"] == 5  # 3.75 per 15 s over 20 s; transitions counted apart


def test_plain_slots_move_and_text_slots_get_kinetic_headlines():
    ep = production()
    for i, ts in enumerate(ep.slots):
        if i == ROLES.index("climax"):
            continue  # the render's climax emphasis moves this slot
        assert any(t.tool in ("punch_in", "ken_burns") for t in ts), (i, [t.tool for t in ts])
    kb = [t for ts in ep.slots for t in ts if t.tool == "ken_burns"]
    assert kb and all(t.params["zoom"] == 0.06 and t.params["direction"] == "in" for t in kb)
    assert any(t.tool == "ken_burns" for t in ep.slots[0])  # cold open: slow push x1.06
    heads = {i for i, ts in enumerate(ep.slots) for t in ts if t.tool == "headline"}
    assert heads == TEXT


def test_punchy_unchanged():
    ep = resolve_edit(slots(), "skippable", None)
    assert ep.profile == "punchy"
    assert [b.tool for b in ep.boundaries].count("whip") == 0
    assert not any(t.tool == "ken_burns" for ts in ep.slots for t in ts)


def _rec(applied):
    return {"stabilise": None if applied is None else {"applied": applied}, "why": []}


def test_push_in_never_on_top_of_shake():
    rc = load_settings("edit_tools").get("recovery")
    jmin = rc["stabilise"]["jitter_min"]
    for jitter, stab, kept in ((jmin * 3, None, False), (jmin * 3, True, True), (jmin * 3, False, False),
                               (jmin / 2, None, True), (None, None, True)):
        ep = SimpleNamespace(slots=[[Treatment("ken_burns", {"zoom": 0.06}, "profile plain")]], dropped=[])
        seg = SimpleNamespace(zoom=ZoomPlan(kb_zoom=0.06))
        rec = _rec(stab)
        shake_guard(ep, 0, "feature", seg, {"jitter_median": jitter}, rec, rc)
        assert (seg.zoom.kb_zoom > 0) == kept, (jitter, stab)
        assert bool(ep.slots[0]) == kept and (bool(ep.dropped) != kept)


def test_still_outgoing_shot_falls_back_from_whip():
    cfg = load_settings("edit_tools")

    def w():
        return Treatment("whip", {"direction": "left", "sec": 0.2}, "profile change", [], "turn")

    ep = SimpleNamespace(profile="production", boundaries=[w(), w()], dropped=[])
    first = whip_fallback(ep, cfg, 0, "still")
    assert first.tool == "zoom" and first.purpose == "turn"
    ep.boundaries[0] = first
    second = whip_fallback(ep, cfg, 1, "still")
    assert second.tool == "cut" and ep.dropped  # zoom max 1, no flash in this style


def test_state_change_on_setting_or_state_tag():
    cfg = load_settings("edit_tools")

    def same(a, b):
        return a == b

    def c(**t):
        return SimpleNamespace(tags=t)

    assert state_change(c(setting="box"), c(setting="dashboard"), same, cfg)
    assert not state_change(c(setting="car"), c(setting="car"), same, cfg)
    assert state_change(c(setting="car", phone_mounted="no"), c(setting="car", phone_mounted="yes"), same, cfg)
    assert not state_change(c(setting="car", phone_mounted="no"), c(setting="car"), same, cfg)


def test_punch_cap_holds_every_punch_at_x110():
    ep = SimpleNamespace(slots=[[Treatment("punch_in", {"zoom": 0.14}, "profile")],
                                [Treatment("punch_in", {"zoom": 0.08}, "profile")]])
    punch_cap(ep, 0.1)
    assert ep.slots[0][0].params["zoom"] == 0.1 and ep.slots[0][0].notes
    assert ep.slots[1][0].params["zoom"] == 0.08 and not ep.slots[1][0].notes


def _ramp_cfg():
    cfg = load_settings("edit_tools")
    return {**cfg.get("speed_ramp"), **cfg.get("profiles")["production"]["speed_ramp"]}


def test_head_ramp_into_usage_without_a_beat():
    from app.p5_render.edit_apply import ramp_targets

    roles = ["hook", "feature", "usage", "usage", "climax"]
    lengths = [2.2, 1.1, 1.65, 1.65, 2.2]
    out, _ = ramp_targets(roles, lengths, [False] * 5, [], [], "production", 30.0, _ramp_cfg())
    assert out and set(out) <= {1, 2, 3} and len(out) <= 2  # the shot after the cut ramps (position head)
    assert all(r["accent"] is None for r in out.values())
    out2, trace2 = ramp_targets(roles, lengths, [False] * 5, [], [], "production", 30.0, _ramp_cfg(),
                                frozenset({2}))
    assert 2 not in out2 and any("action peak" in (r.get("why") or "") for r in trace2)


def test_head_ramp_pieces_and_shorter_ramp_for_source():
    from app.p5_render.edit_apply import SlotOut, apply_ramp
    from app.p5_render.effects import head_ramp_pieces

    pieces, used = head_ramp_pieces(1.65, 0.5, [1.6, 1.3, 1.0])
    assert pieces[0].factor == 1.6 and abs(used - (1.65 + 0.5 / 3 * 0.9)) < 1e-3
    cfg = _ramp_cfg()
    need = head_ramp_pieces(1.65, 0.5, cfg["steps"])[1]
    row = apply_ramp(SlotOut(consumed=1.65), 1.65, need - 0.01, {"into": 3, "cut": 0.0, "accent": None}, cfg)
    assert not row.get("dropped") and row["params"]["ramp_sec"] < 0.5  # 0.01 s short: a shorter ramp fits


def test_production_profile_has_every_key_the_render_reads():
    prof = load_settings("edit_tools").get("profiles")["production"]
    assert {"change_transitions", "action", "plain", "long_shot", "punch_max_zoom", "forbid", "headlines",
            "accents", "max_per_video", "speed_ramp"} <= set(prof)
