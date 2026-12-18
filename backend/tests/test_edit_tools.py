"""Edit tool catalog and effects (design §17): catalog and model contract, resolution of the edit plan,
moments, retiming inside the clip (T3.5 rule 2), FFmpeg filter builders, callouts, the slam text entry, and one
graph run on generated media."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from app.core.rules import load_settings
from app.p5_render import edit_apply, effects
from app.p5_render.anim import SeqLayer
from app.p5_render.callouts import callout_layer, focus_point
from app.p5_render.edit_apply import SlotIn, moment, slot_plan
from app.p5_render.edit_tools import (
    SlotCtx,
    Treatment,
    budget_of,
    catalog,
    check_decisions,
    llm_schema,
    normalize,
    positions,
    prompt_catalog,
    rank_of,
    resolve_edit,
)
from app.p5_render.effects import Hit, Piece, ZoomPlan
from app.p5_render.ffmpeg import Join, RenderJob, Segment, build_command
from app.p5_render.textstyle import timeline as text_timeline

PUNCHY = {"edit_profile": "punchy"}  # conversion defaults to production; these tests pin the punchy recipe

ROLES = ["hook", "establishing", "feature", "usage", "climax", "closing"]


def ctxs(static=(False,) * 6, cats=("after_hook", "scene_change", "same_scene", "into_climax|scene_change",
                                    "same_scene", None), length=2.5) -> list[SlotCtx]:
    return [SlotCtx(10 + i, r, static[i], cats[i], length) for i, r in enumerate(ROLES)]


def mcfg() -> dict:
    return load_settings("edit_tools").get("moments")


# --------------------------------------------------------------------------- catalog and model contract
def test_catalog_tools_have_scope_params_and_expanded_enums():
    tools = catalog()
    assert {t["scope"] for t in tools.values()} == {"slot", "boundary", "video"}
    assert "clean_box" in tools["headline"]["params"]["style"]["values"]
    assert "vibrant_pop" in tools["look"]["params"]["name"]["values"]
    for t in tools.values():
        for p in t["params"].values():
            if p["type"] == "number":
                assert p["min"] <= p["default"] <= p["max"]
            elif p["type"] == "enum":
                assert p["default"] in p["values"]
    cfg = load_settings("edit_tools")
    for prof in cfg.get("profiles").values():  # every recipe names catalog tools of the right scope
        assert all(tools[k]["scope"] == "video" for k in prof["video"])
        assert all(tools[t["tool"]]["scope"] == "slot" for ts in prof["roles"].values() for t in ts)
        assert all(tools[t["tool"]]["scope"] == "boundary" for t in prof["transitions"].values())
    assert set(cfg.get("goal_profiles").values()) <= set(cfg.get("profiles"))


def test_normalize_clamps_defaults_and_cuts_labels():
    tools = catalog()
    p, notes = normalize("punch_in", {"zoom": 0.9, "at": "sometime", "x": 1}, tools)
    assert p == {"zoom": 0.3, "at": "evidence", "ramp_sec": 0.12}
    assert len(notes) == 3
    p, _ = normalize("callout", {"label": "  A   very long label for a callout  "}, tools)
    assert len(p["label"]) <= 22 and "  " not in p["label"]


def test_llm_schema_accepts_catalog_answers_and_rejects_out_of_range():
    frag = llm_schema("conversion")
    slot = {"type": "object",
            "properties": {"treatments": frag["treatments"], "transition_out": frag["transition_out"]}}
    v = Draft202012Validator(slot)
    ok = {"treatments": [{"tool": "punch_in", "params": {"zoom": 0.15, "at": "evidence"}}],
          "transition_out": {"tool": "whip", "params": {"direction": "left"}}}
    assert not list(v.iter_errors(ok))
    assert list(v.iter_errors({"treatments": [{"tool": "punch_in", "params": {"zoom": 0.5}}]}))
    assert list(v.iter_errors({"treatments": [{"tool": "laser_beams"}]}))
    assert list(v.iter_errors({"transition_out": {"tool": "punch_in"}}))  # slot tool is not a transition
    assert not list(Draft202012Validator(frag["edit"]).iter_errors({"profile": "punchy", "look": "neon_night"}))
    assert list(Draft202012Validator(frag["edit"]).iter_errors({"profile": "classic"}))  # classic is not offered
    # glitch is not offered for awareness (goal filter)
    aw = Draft202012Validator(llm_schema("awareness")["transition_out"])
    assert list(aw.iter_errors({"tool": "glitch"}))


def test_prompt_catalog_lists_tools_and_default_profile():
    txt = prompt_catalog("sharing")
    assert "Default edit profile for this goal: hype" in txt
    assert "- punch_in:" in txt and "- whip:" in txt and "- look:" in txt
    assert "glitch" not in prompt_catalog("awareness")


def test_check_decisions_errors_and_warnings():
    slots = [{"slot": 1, "treatments": [{"tool": "speed"}]},  # speed is not for the hook role → error
             {"slot": 2, "treatments": [{"tool": "punch_in"}, {"tool": "ken_burns"}],  # conflict → warning
              "transition_out": {"tool": "whip"}},
             {"slot": 3, "treatments": [{"tool": "whip"}]}]  # transition used as a treatment → error
    issues = check_decisions(slots, ["hook", "feature", "usage"], "conversion")
    levels = sorted((i["slot"], i["level"]) for i in issues)
    assert levels == [(1, "error"), (2, "warning"), (2, "warning"), (3, "error")]
    assert any("story beat" in i["message"] for i in issues)  # a whip in the middle without a purpose (§19)
    fit = [{"slot": 1, "treatments": [{"tool": "punch_in", "purpose": "open"}]},
           {"slot": 2, "treatments": [{"tool": "callout", "purpose": "payoff"}],  # wrong beat for the position
            "transition_out": {"tool": "zoom", "purpose": "build"}},
           {"slot": 3, "treatments": [{"tool": "impact", "purpose": "payoff"}]}]
    msgs = [i["message"] for i in check_decisions(fit, ["hook", "feature", "climax"], "conversion")]
    assert len(msgs) == 1 and "does not fit the into_climax position" in msgs[0]


# --------------------------------------------------------------------------- edit plan resolution
def test_goal_profile_recipe_puts_accents_on_story_beats_only():
    ep = resolve_edit(ctxs(static=(False, True, False, False, False, False)), "conversion", None, overrides=PUNCHY)
    assert ep.profile == "punchy" and ep.profile_source == "render override"
    assert [(t.tool, t.purpose) for t in ep.slots[0]] == [("punch_in", "open")]
    assert [t.tool for t in ep.slots[1]] == ["ken_burns"]  # static shot keeps its slow move (not an accent)
    assert [t.tool for t in ep.slots[2]] == [] and [t.tool for t in ep.slots[3]] == []  # middle stays clean
    assert ep.boundaries[3].tool == "zoom" and ep.boundaries[3].purpose == "build"  # into the climax
    assert [b.tool for i, b in enumerate(ep.boundaries) if i != 3] == ["cut"] * 4  # hard cut by default
    assert [(t.tool, t.purpose) for t in ep.slots[4]] == [("impact", "payoff")]  # budget 3 for 15 s: slow_mo out
    assert ep.accents["budget"] == 3 and ep.accents["used"] == 3 and ep.accents["shakes"] == 1
    assert any(d["tool"] == "slow_mo" and "budget of 3" in d["reason"] for d in ep.dropped)
    assert set(ep.video) == {"look", "vignette", "progress_bar", "backdrop"}  # no beat pulse, subtle layers
    assert ep.video["vignette"].params["strength"] <= 0.35 and ep.video["look"].params["intensity"] <= 0.7


def test_accent_budget_story_beats_and_reasons():
    roles = ["hook", "feature", "feature", "usage", "usage", "climax", "closing"]
    slots = [SlotCtx(i + 1, r, False, None, L) for i, (r, L) in enumerate(zip(roles, [1.8, 2.2, 2.2, 1.7, 1.7, 2.8,
                                                                                         2.6], strict=True))]
    every = {"slots": {
        "1": {"treatments": [{"tool": "punch_in"}], "transition_out": {"tool": "whip"}},
        "2": {"treatments": [{"tool": "callout"}], "transition_out": {"tool": "flash"}},
        "3": {"treatments": [{"tool": "punch_in"}], "transition_out": {"tool": "dissolve"}},
        "4": {"treatments": [{"tool": "punch_in"}]},
        "5": {"treatments": [{"tool": "callout"}], "transition_out": {"tool": "zoom"}},
        "6": {"treatments": [{"tool": "slow_mo"}, {"tool": "impact"}], "transition_out": {"tool": "dissolve"}},
        "7": {"treatments": [{"tool": "ken_burns"}]}}}
    ep = resolve_edit(slots, "conversion", every, overrides=PUNCHY)
    acc = ep.accents
    assert acc["budget"] == 3 and acc["used"] == 3 and acc["transitions"] <= 2 and acc["shakes"] <= 1
    assert [(k["tool"], k["purpose"]) for k in acc["kept"]] == [("punch_in", "open"), ("zoom", "build"),
                                                                ("impact", "payoff")]
    assert [t.tool for t in ep.slots[6]] == ["ken_burns"]  # not an accent, not counted
    used = [i for i, s in enumerate(ep.slots) if any(t.tool in ("punch_in", "callout", "impact", "slow_mo")
                                                     for t in s)]
    assert all(b - a > 1 for a, b in zip(used, used[1:], strict=False))  # never on consecutive slots
    budget = [d for d in ep.dropped if d["reason"].startswith("accent budget")]
    assert {d["tool"] for d in budget} >= {"whip", "callout", "flash", "dissolve", "slow_mo"}
    assert all(b.tool in ("cut", "zoom") for b in ep.boundaries)
    # a reveal the planner names on a middle slot is kept when the budget allows (20 s → 4)
    longer = [SlotCtx(s.slot_id, s.role, False, None, s.length * 20 / 15) for s in slots]
    named = {"slots": {"1": {"treatments": [{"tool": "punch_in", "purpose": "open"}]},
                       "3": {"treatments": [{"tool": "callout", "purpose": "reveal"}]},
                       "4": {"treatments": [{"tool": "callout", "purpose": "turn"}]},  # callout is not a turn device
                       "5": {"transition_out": {"tool": "zoom", "purpose": "build"}},
                       "6": {"treatments": [{"tool": "impact", "purpose": "payoff"}]}}}
    ep = resolve_edit(longer, "conversion", named, overrides=PUNCHY)
    assert [(k["tool"], k["purpose"]) for k in ep.accents["kept"]] == [
        ("punch_in", "open"), ("callout", "reveal"), ("zoom", "build"), ("impact", "payoff")]
    assert any(d["tool"] == "callout" and "not a turn device" in d["reason"] for d in ep.dropped)



def test_beat_ranks_depend_on_the_goal():
    """For conversion a reveal outranks a build (show the mechanic); sharing and awareness keep
    build above reveal (momentum into the climax). 15 s → budget 3, so only the third beat differs."""
    acfg = load_settings("edit_tools").get("accents")
    order = sorted(acfg["purposes"], key=lambda p: rank_of(p, "conversion", acfg))
    assert order == ["payoff", "open", "reveal", "build", "cta", "turn"]
    for goal in ("sharing", "awareness", None):
        assert sorted(acfg["purposes"], key=lambda p, g=goal: rank_of(p, g, acfg)) == [
            "payoff", "open", "build", "reveal", "cta", "turn"]
    roles = ["hook", "feature", "feature", "usage", "climax", "closing"]
    slots = [SlotCtx(i + 1, r, False, None, 2.5) for i, r in enumerate(roles)]
    named = {"slots": {"1": {"treatments": [{"tool": "punch_in", "purpose": "open"}]},
                       "3": {"treatments": [{"tool": "callout", "purpose": "reveal"}]},
                       "4": {"transition_out": {"tool": "zoom", "purpose": "build"}},
                       "5": {"treatments": [{"tool": "impact", "purpose": "payoff"}]}}}

    def beats(goal):
        ep = resolve_edit(slots, goal, named, overrides={"edit_profile": "standard"})
        assert ep.accents["budget"] == 3 and ep.accents["used"] == 3
        return [k["purpose"] for k in ep.accents["kept"]], ep

    kept, ep = beats("conversion")
    assert kept == ["open", "reveal", "payoff"]
    assert any(d["tool"] == "zoom" and d["reason"].startswith("accent budget") for d in ep.dropped)
    kept, ep = beats("sharing")
    assert kept == ["open", "build", "payoff"]
    assert any(d["tool"] == "callout" and d["reason"].startswith("accent budget") for d in ep.dropped)


def test_budget_scales_with_duration_and_goal_and_positions():
    acfg = load_settings("edit_tools").get("accents")
    assert [budget_of(s, "conversion", acfg) for s in (15, 20, 30, 6)] == [3, 4, 5, 2]
    assert budget_of(15, "awareness", acfg) == 2
    spos, bpos = positions(["hook", "feature", "usage", "climax", "climax", "closing"])
    assert spos == ["first", "middle", "into_climax", "climax", "climax", "closing"]
    assert bpos == ["first", "middle", "into_climax", "climax", "closing"]


def test_one_shake_per_video_and_strong_entries_on_beats_only():
    slots = [SlotCtx(1, "hook", False, None, 3.0), SlotCtx(2, "feature", False, None, 3.0),
             SlotCtx(3, "usage", False, None, 3.0), SlotCtx(4, "climax", False, None, 3.0),
             SlotCtx(5, "closing", False, None, 3.0)]
    dec = {"slots": {"1": {"treatments": [{"tool": "impact", "params": {"shake": 0.02}},
                                          {"tool": "headline", "params": {"entry": "slam"}}]},
                     "2": {"treatments": [{"tool": "headline", "params": {"entry": "slam"}}]},
                     "4": {"treatments": [{"tool": "impact", "params": {"shake": 0.02}}]}}}
    ep = resolve_edit(slots, "conversion", dec, overrides=PUNCHY)
    hook, climax = ep.slots[0][0], ep.slots[3][0]
    assert climax.params["shake"] == 0.02 and hook.params["shake"] == 0.0  # the payoff keeps the only shake
    assert any("shake removed" in n for n in hook.notes) and ep.accents["shakes"] == 1
    assert ep.slots[0][1].params["entry"] == "slam"  # the open may slam
    assert ep.slots[1][0].params["entry"] == "style" and ep.slots[1][0].notes  # a middle slot uses the style entry


def test_model_and_user_decisions_replace_the_recipe_and_are_checked():
    dec = {"video": {"look": "neon_night", "progress_bar": False},
           "slots": {"10": {"treatments": [], "transition_out": {"tool": "glitch"}},  # empty: a clean slot
                     "11": {"treatments": [], "transition_out": None, "source": "user"},  # user: explicitly none
                     "12": {"treatments": [{"tool": "freeze", "params": {"label": "Build a farm"}},
                                           {"tool": "callout"}], "source": "user"},
                     "14": {"treatments": [{"tool": "speed"}]}}}  # speed not allowed for climax
    ep = resolve_edit(ctxs(), "conversion", dec, overrides=PUNCHY)
    assert ep.slots[0] == []  # the model kept the hook clean: the recipe does not overrule it
    no_block = resolve_edit(ctxs(), "conversion", {"slots": {}}, overrides=PUNCHY)  # no decision: the recipe fills it
    assert [t.tool for t in no_block.slots[0]] == ["punch_in"]
    assert ep.boundaries[0].tool == "cut"  # glitch is retired (§19 audit): a cut
    assert ep.slots[1] == [] and ep.boundaries[1].tool == "cut"  # null transition_out: the recipe has none
    assert [t.tool for t in ep.slots[2]] == ["freeze"] and ep.slots[2][0].source == "user"  # user edit kept (R6)
    assert any(k["source"] == "user" and "user edit" in k["why"] for k in ep.accents["kept"])
    # the model's look gives way to the brand grade; a user's look is kept (R6)
    assert ep.video["look"].source == "brand_grade" and "progress_bar" not in ep.video
    assert any(d["tool"] == "look" and "brand grade" in d["reason"] for d in ep.dropped)
    user = resolve_edit(ctxs(), "conversion", {"video": {"look": "neon_night", "source": "user"}})
    assert user.video["look"].params["name"] == "neon_night" and user.video["look"].source == "user"
    reasons = {(d["tool"], d["reason"].split(" ")[0]) for d in ep.dropped}
    assert ("callout", "conflicts") in reasons and ("speed", "role") in reasons and ("glitch", "retired:") in reasons


def test_classic_profile_ignores_decisions_and_max_per_video_holds():
    dec = {"slots": {"10": {"treatments": [{"tool": "punch_in"}]}}}
    ep = resolve_edit(ctxs(static=(True,) * 6), "conversion", dec, overrides={"edit_profile": "classic"})
    assert ep.profile == "classic" and ep.profile_source == "render override"
    assert all([t.tool for t in s] == ["ken_burns"] for s in ep.slots) and not ep.video
    assert all(b is None for b in ep.boundaries)  # style transition rule decides
    many = {"slots": {str(10 + i): {"treatments": [{"tool": "impact"}]} for i in range(5)}}
    ep = resolve_edit(ctxs(), "conversion", many)
    reasons = [d["reason"] for d in ep.dropped if d["tool"] == "impact"]
    assert sum("max 3 per video" in r for r in reasons) == 1  # max_per_video first (establishing: role not allowed)
    assert sum(r.startswith("accent budget") for r in reasons) == 2  # then the middle slots stay clean
    assert [i for i, s in enumerate(ep.slots) if any(t.tool == "impact" for t in s)] == [0]


def test_brand_kit_profile_and_look_and_render_override():
    ep = resolve_edit(ctxs(), "conversion", None, kit={"edit_profile": "calm", "look": "cool_tech"})
    assert ep.profile == "calm" and ep.profile_source == "brand_kit"
    assert ep.video["look"].params["name"] == "cool_tech" and ep.video["look"].source == "brand_kit"
    ep = resolve_edit(ctxs(), "conversion", None, kit={"look": "cool_tech"}, overrides={"look": "neon_night"})
    assert ep.video["look"].params["name"] == "neon_night"


# --------------------------------------------------------------------------- moments and retiming
def _slot(**kw) -> SlotIn:
    base = dict(role="climax", length=2.0, out_start=10.0, in_point=5.0, room=2.4,
                anchors={"emotion": 6.0, "attention": 5.2}, evidence_features=["emotion", "attention"],
                focus=(0.3, 0.6))
    return SlotIn(**{**base, **kw})


def test_moment_evidence_beat_and_fallbacks():
    s = _slot()
    assert moment("evidence", s, 0.0, [], mcfg()) == (1.0, "observed emotion at 6.00 s (R8)")
    m, how = moment("evidence", s, 1.5, [], mcfg())  # 1.0 + 1.5 does not fit → next feature (attention at 0.2)
    assert m == pytest.approx(0.2) and "attention" in how
    assert moment("beat", s, 0.0, [9.0, 10.1, 10.7], mcfg()) == (0.7, "beat at 10.70 s")
    assert moment("evidence", _slot(anchors={}), 0.6, [], mcfg())[1] == "middle"
    assert moment("start", _slot(first=True), 0.0, [], mcfg())[0] == 0.0
    assert moment("start", _slot(), 0.0, [], mcfg())[0] == 0.15


def test_speed_stays_inside_the_clip_rule_2():
    tools = catalog()
    t = Treatment("speed", normalize("speed", {"factor": 1.8}, tools)[0], "model")
    o = slot_plan([t], _slot(role="usage", room=3.0), [], mcfg())
    assert o.consumed == pytest.approx(3.0) and o.applied[0]["factor_used"] == 1.5
    o = slot_plan([t], _slot(role="usage", room=2.05), [], mcfg())  # no room for a speed-up
    assert o.core == [] and o.applied[0]["dropped"]


def test_slow_motion_and_freeze_keep_output_length():
    tools = catalog()
    slow = Treatment("slow_mo", normalize("slow_mo", {"sec": 0.6, "factor": 0.5}, tools)[0], "model")
    o = slot_plan([slow], _slot(), [], mcfg())
    assert sum(p.out_len for p in o.core) == pytest.approx(2.0)
    assert o.consumed == pytest.approx(1.7)
    fr = Treatment("freeze", normalize("freeze", {"sec": 0.5, "label": "Win"}, tools)[0], "model")
    o = slot_plan([fr], _slot(), [], mcfg())
    assert sum(p.out_len for p in o.core) == pytest.approx(2.0) and o.consumed == pytest.approx(1.5)
    assert o.holds and o.callouts[0]["label"] == "Win" and o.flashes


def test_impact_never_flashes_the_first_frame():
    tools = catalog()
    t = Treatment("impact", normalize("impact", {"at": "start"}, tools)[0], "profile:punchy")
    o = slot_plan([t], _slot(first=True, out_start=0.0), [], mcfg())
    assert o.hits[0].t == pytest.approx(0.15)


def test_pieces_with_handles_and_filters():
    core, used = effects.slow_pieces(2.0, 1.0, 0.6, 0.5)
    pcs = effects.with_handles(core, 0.1, 0.1)
    assert pcs[0].a == 0.0 and pcs[0].b == pytest.approx(1.1) and pcs[1].factor == 0.5
    assert pcs[-1].b == pytest.approx(0.1 + used + 0.1)
    v = ";".join(effects.video_pieces("raw0", "rt0", pcs, 30, "k0"))
    assert "split=3" in v and "setpts=(PTS-STARTPTS)/0.5000" in v and "concat=n=3:v=1:a=0,fps=30[rt0]" in v
    fr = effects.video_pieces("r", "o", [Piece(0, 1), Piece(1, 1, 0.0, 0.5), Piece(1, 2)], 30, "k")
    assert any("tpad=stop_mode=clone:stop_duration=0.5000" in x for x in fr)
    a = ";".join(effects.audio_pieces("ar0", "at0", pcs, 48000, "u0"))
    assert "atempo=0.5000" in a and "asplit=3" in a
    assert effects.atempo_chain(0.3) == "atempo=0.5,atempo=0.6000"


def test_zoom_look_motion_flash_and_windows():
    z = ZoomPlan(punches=[(0.5, 0.14, 0.12)], fx=0.3, fy=0.6)
    ch = effects.zoom_chain(1080, 1920, z)
    assert "eval=frame" in ch and "0.3000*(iw-ow)" in ch and "scale=2160" not in ch  # fast punch: 1×
    kb = effects.zoom_chain(1080, 1920, ZoomPlan(kb_zoom=0.06, kb_t1=2.0))
    assert "scale=w='2160*(1+" in kb and "flags=area" in kb  # slow move: 2× precision
    assert effects.zoom_chain(1080, 1920, ZoomPlan()) == ""
    looks = load_settings("edit_tools").get("looks")
    assert effects.look_chain(looks["vibrant_pop"], 0.0).startswith("eq=contrast=1.0:saturation=1.0")
    assert "colorbalance" in effects.look_chain(looks["warm_cinematic"], 1.0)
    rc = load_settings("edit_tools").get("render")
    m = effects.motion_chain(1080, 1920, [(1.0, 0.03, 0.16)], [Hit(2.0, 0.01, 0.3, 0.2)], rc)
    assert m.startswith("scale=w='1080*(1+0.0200+") and "sin(" in m and "clip(" in m
    assert effects.motion_chain(1080, 1920, [], [Hit(2.0, 0.0, 0.3, 0.2)], rc) == ""
    f = effects.flash_chain([Hit(2.0, 0.0, 0.3, 0.2)], [])
    assert f.startswith("eq=contrast='1-(0.300*between(t,2.000,2.200)") and "saturation=" in f
    both = effects.flash_chain([Hit(2.0, 0.0, 0.6, 0.2)], [(2.0, 0.35, 0.12)], cap=0.4)
    assert "max(0.400*between(t,2.000,2.200)" in both and "0.350*between(t,2.000,2.120)" in both and "+" not in both
    w = effects.window_chain([effects.Window("whip_h", 1.0, 1.2), effects.Window("glitch", 3.0, 3.2)], 1080, 1920,
                             rc)
    assert "dblur=angle=0" in w and "chromashift" in w and "noise=" in w


def test_boundary_kinds_windows_and_flash_cuts():
    tools = catalog()
    rc = load_settings("edit_tools").get("render")
    whip = Treatment("whip", normalize("whip", {"direction": "up", "sec": 0.2}, tools)[0], "model")
    zoom = Treatment("zoom", normalize("zoom", {}, tools)[0], "model")
    flash = Treatment("flash", normalize("flash", {}, tools)[0], "model")
    kind, d = edit_apply.boundary_kind(whip, rc)
    assert kind.startswith("custom:") and "(Y+(1-P)*" in kind and "*(6*" in kind and d == 0.2  # eased push up
    assert "st(" not in kind and "ld(" not in kind  # no shared registers: xfade slice threads would race
    assert effects.xfade_arg(kind).startswith("custom:expr='if(")
    zk, zd = edit_apply.boundary_kind(zoom, rc)
    assert "(1+0.3500*(1-P)" in zk and "(1+0.2000*(1-(1-P)" in zk and zd == 0.28  # no flat-colour frame
    assert edit_apply.boundary_kind(flash, rc) == ("cut", 0.0)  # a cut with a flash, never a white frame
    assert edit_apply.boundary_kind(None) is None
    assert effects.xfade_arg("fade") == "fade"
    ep = resolve_edit(ctxs(), "sharing", None)
    ep.boundaries = [whip, flash, None, None, None]
    used = [(kind, 0.2), ("cut", 0.0)] + [("cut", 0)] * 3
    wins = edit_apply.boundary_windows(ep, [1.0, 3.0, 5.0, 7.0, 9.0], used, rc)
    assert [(w.kind, w.a, w.b) for w in wins] == [("whip_v", 0.94, 1.06)]  # blur on the fast middle only
    assert edit_apply.boundary_flashes(ep, [1.0, 3.0, 5.0, 7.0, 9.0]) == [(3.0, 0.3, 0.12)]


def test_custom_transitions_run_in_ffmpeg(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    rc = load_settings("edit_tools").get("render")
    for tool, params in (("whip", {"direction": "left"}), ("whip", {"direction": "down"}), ("zoom", {})):
        x = effects.xfade_arg(effects.xfade_name(tool, params, rc))
        out = tmp_path / f"{tool}_{params.get('direction', '')}.mp4"
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=96x160:r=30:d=1",
                            "-f", "lavfi", "-i", "smptebars=s=96x160:r=30:d=1", "-filter_complex",
                            f"[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];"
                            f"[a][b]xfade=transition={x}:duration=0.3:offset=0.5", str(out)], capture_output=True,
                           text=True)
        assert r.returncode == 0, r.stderr[-400:]


def test_shake_never_aliases_and_impact_flash_is_short():
    rc = load_settings("edit_tools").get("render")
    assert rc["shake_hz"] <= 30 / 4  # at 30 fps at least four frames per swing (18 Hz read as jitter)
    f = effects.flash_chain([Hit(2.0, 0.01, 0.3, 0.22)], [], rc["flash_max"], rc["flash_sec"])
    assert "between(t,2.000,2.120)" in f


# --------------------------------------------------------------------------- callouts and text
def test_focus_point_finds_the_energy_peak_inside_the_window():
    e = np.zeros((54, 96))
    e[40, 70] = 1.0
    fx, fy = focus_point(e, (0.5, 0.0, 0.5, 1.0))
    assert fx == pytest.approx((70.5 / 96 - 0.5) / 0.5, abs=0.03) and fy == pytest.approx(40.5 / 54, abs=0.03)
    assert focus_point(np.zeros((54, 96)), (0, 0, 1, 1)) == (0.5, 0.5)


def test_callout_layer_draws_inside_the_canvas(tmp_path):
    rc = load_settings("edit_tools").get("render")
    safe = {"top": 0.14, "bottom": 0.35, "side": 0.08}
    brand = load_settings("style").get("brand_defaults")
    seq, info = callout_layer("arrow", (800, 600), "Build a farm", brand, (360, 640), safe, rc, 1.0, 2.0, 15,
                              tmp_path, "c")
    assert seq.list_path.is_file() and seq.frames == 15 and 0 <= seq.x and seq.x + seq.w <= 360
    assert info["shape"] == "arrow" and info["label"] == "Build a farm"


def test_slam_entry_keeps_the_first_frame_readable():
    anim = {"in": "slam", "in_sec": 0.2, "out": "fade", "out_sec": 0.1, "slam_from": 1.6, "slam_first_from": 1.12}
    pacing = load_settings("text_styles").get("pacing")
    runs, kind = text_timeline(anim, pacing, 4, 20, 60, 30, True, 30)
    assert kind == "slam" and runs[0][0].alpha == 1.0 and runs[0][0].scale < 1.12
    runs, _ = text_timeline(anim, pacing, 4, 20, 60, 30, False, 30)
    assert runs[0][0].scale == 1.6 and runs[0][0].alpha < 1.0


# --------------------------------------------------------------------------- ffmpeg graph
def _seg(src: Path, **kw) -> Segment:
    base = dict(src=src, v_in=0.0, v_len=1.2, a_in=0.0, a_len=1.2, length=1.0, has_audio=True, crop=(0, 0, 320, 240))
    return Segment(**{**base, **kw})


def _small_job(tmp_path: Path, srcs: list[Path]) -> RenderJob:
    cfg = {k: v["value"] for k, v in load_settings("render").items.items()}
    cfg["output"] = {**cfg["output"], "width": 180, "height": 320, "fps": 15}
    cfg["loudness"] = {**cfg["loudness"], "mode": "single_pass"}
    core, used = effects.freeze_pieces(1.0, 0.4, 0.3)
    s0 = _seg(srcs[0], v_len=0.1 + used + 0.1, a_len=0.1 + used + 0.1,
              pieces=effects.with_handles(core, 0.0, 0.1), a_pieces=effects.with_handles(core, 0.0, 0.1),
              v_out=1.1, a_out=1.1, zoom=ZoomPlan(pulses=[(0.4, 0.7, 0.06, 0.1)], fx=0.4, fy=0.5))
    core2, used2 = effects.speed_pieces(1.0, 1.5)
    s1 = _seg(srcs[1], v_in=0.0, v_len=0.1 + used2, a_len=0.1 + used2, pieces=effects.with_handles(core2, 0.1, 0.0),
              a_pieces=effects.with_handles(core2, 0.1, 0.0), v_out=1.1, a_out=1.1,
              zoom=ZoomPlan(punches=[(0.3, 0.14, 0.1)], fx=0.3, fy=0.4))
    s2 = _seg(srcs[0], v_in=0.5, v_len=1.0, a_len=1.0, zoom=ZoomPlan(kb_zoom=0.06, kb_t1=1.0))
    rc = load_settings("edit_tools").get("render")
    looks = load_settings("edit_tools").get("looks")
    job = RenderJob(segments=[s0, s1, s2], out=tmp_path / "o.mp4", workdir=tmp_path, cfg=cfg,
                    joins=[Join("slideleft", 0.2, 0.2), Join("cut", 0.0, 0.06)], layout="full_bleed")
    job.post_filters = [effects.look_chain(looks["punchy_contrast"], 0.8),
                        effects.motion_chain(180, 320, [(1.5, 0.03, 0.16)], [Hit(2.1, 0.012, 0.3, 0.2)], rc),
                        effects.window_chain([effects.Window("whip_h", 0.9, 1.1),
                                              effects.Window("glitch", 1.95, 2.05)], 180, 320, rc),
                        effects.flash_chain([Hit(2.1, 0.012, 0.3, 0.2)], [(0.4, 0.5, 0.12)]),
                        "vignette=angle=0.3"]
    pcfg = load_settings("edit_tools").get("progress_bar_layout")
    box = effects.progress_bar_box(180, 320, "9:16", "top", {"top": 0.14, "bottom": 0.35, "side": 0.08}, pcfg)
    job.progress_bar = effects.progress_bar_filter(box, "#FFD23F", pcfg, 2.5, 15)
    return job


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_effect_graph_runs_on_generated_media(tmp_path):
    srcs = []
    for k, (pat, hz) in enumerate((("testsrc2", 440), ("smptebars", 660))):
        p = tmp_path / f"in{k}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"{pat}=s=320x240:r=15:d=3", "-f", "lavfi",
                        "-i", f"sine=frequency={hz}:duration=3", "-shortest", "-c:v", "libx264", "-preset",
                        "ultrafast", "-c:a", "aac", "-y", str(p)], check=True)
        srcs.append(p)
    job = _small_job(tmp_path, srcs)
    job.overlays = [SeqLayer(_one_png_seq(tmp_path), 10, 20, 40, 40, 0.5, 1.0, 1, 8)]
    p = subprocess.run(build_command(job), capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-1500:]
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                            str(job.out)], capture_output=True, text=True)
    assert float(probe.stdout) == pytest.approx(job.total, abs=0.12)  # planned length kept after retiming


def _one_png_seq(tmp_path: Path) -> Path:
    from PIL import Image

    Image.new("RGBA", (40, 40), (255, 0, 0, 200)).save(tmp_path / "c_000.png")
    lp = tmp_path / "c.ffconcat"
    lp.write_text("ffconcat version 1.0\nfile c_000.png\nduration 0.533333\nfile c_000.png\n", encoding="utf-8")
    return lp
