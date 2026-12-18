"""Edit tool catalog from edit_tools.json (spec: F3x design §17).

Covers parameter normalisation, the JSON-schema fragments and prompt text the planner model chooses from, semantic
checks of its decisions, and the resolution of the edit plan of one render (profile recipe → model decisions → user
edits → render override).

The model only picks tools and parameter values from this catalog (like it picks candidate clips); it never gives a
time, a screen position or a score. Code turns `at` into a moment and finds the focus point (service.py,
effects.py), per. Pure functions apart from loading settings.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

from app.core.rules import Settings, load_settings

SLOT, BOUNDARY, VIDEO = "slot", "boundary", "video"
ZOOMING = ("punch_in", "ken_burns")  # tools that already move the frame (no extra Ken Burns on static shots)


@dataclass
class Treatment:
    tool: str
    params: dict
    source: str  # profile:<name> | model | user | override
    notes: list[str] = field(default_factory=list)
    purpose: str | None = None  # story beat of an accent (open | reveal | turn | build | payoff | cta)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class EditPlan:
    profile: str
    profile_source: str
    video: dict[str, Treatment]
    slots: list[list[Treatment]]
    boundaries: list[Treatment | None]  # None: the style's own transition rule decides
    dropped: list[dict] = field(default_factory=list)
    accents: dict = field(default_factory=dict)  # budget, kept accents with their story beat (R8)

    def as_dict(self) -> dict:
        return {"profile": self.profile, "profile_source": self.profile_source,
                "video": {k: v.as_dict() for k, v in self.video.items()},
                "slots": [[t.as_dict() for t in s] for s in self.slots],
                "boundaries": [b.as_dict() if b else None for b in self.boundaries], "dropped": self.dropped,
                "accents": self.accents}


def catalog(cfg: Settings | None = None) -> dict:
    """Tools with `$text_styles` / `$looks` enums expanded."""
    cfg = cfg or load_settings("edit_tools")
    tools = copy.deepcopy(cfg.get("tools"))
    looks = list(cfg.get("looks"))
    styles = list(load_settings("text_styles").get("styles"))
    for t in tools.values():
        for p in t["params"].values():
            if p.get("values") == "$looks":
                p["values"] = looks
            elif p.get("values") == "$text_styles":
                p["values"] = styles
    return tools


def _allowed(spec_list, value) -> bool:
    return spec_list == "any" or value in (spec_list or [])


def normalize(tool: str, params: dict | None, tools: dict) -> tuple[dict, list[str]]:
    """Defaults filled, numbers clamped to the catalog range, unknown enum values replaced by the default, labels cut
    to max_chars. Returns (params, notes)."""
    spec = tools[tool]["params"]
    params = dict(params or {})
    out, notes = {}, []
    for k in params:
        if k not in spec:
            notes.append(f"unknown parameter {k} ignored")
    for k, p in spec.items():
        v = params.get(k, p.get("default"))
        if p["type"] == "number":
            try:
                x = float(v)
            except (TypeError, ValueError):
                x = float(p["default"])
                notes.append(f"{k}: not a number, default {x}")
            c = min(max(x, p["min"]), p["max"])
            if c != x:
                notes.append(f"{k}: {x} clamped to {c}")
            out[k] = round(c, 4)
        elif p["type"] == "enum":
            if v not in p["values"]:
                notes.append(f"{k}: {v!r} not allowed, default {p['default']!r}")
                v = p["default"]
            out[k] = v
        elif p["type"] == "bool":
            out[k] = bool(v)
        else:  # text
            s = " ".join(str(v or "").split())
            if len(s) > p["max_chars"]:
                notes.append(f"{k}: cut to {p['max_chars']} characters")
                s = s[: p["max_chars"]].rstrip()
            out[k] = s
    return out, notes


# ---------------------------------------------------------------- model contract (planning-storyboard uses these)

def _params_schema(spec: dict) -> dict:
    props = {}
    for k, p in spec.items():
        if p["type"] == "number":
            props[k] = {"type": "number", "minimum": p["min"], "maximum": p["max"]}
        elif p["type"] == "enum":
            props[k] = {"enum": list(p["values"])}
        elif p["type"] == "bool":
            props[k] = {"type": "boolean"}
        else:
            props[k] = {"type": "string", "maxLength": p["max_chars"]}
    return {"type": "object", "properties": props, "additionalProperties": False}


def _tool_schema(tid: str, spec: dict, purposes: list[str] | None = None) -> dict:
    props = {"tool": {"const": tid}, "params": _params_schema(spec["params"])}
    if purposes:
        props["purpose"] = {"enum": purposes}
    return {"type": "object", "properties": props, "required": ["tool"], "additionalProperties": False}


def is_accent(tid: str, tools: dict, acfg: dict) -> bool:
    """An accent is a slot tool listed in accents.slot_tools or any transition but a cut."""
    spec = tools.get(tid) or {}
    return tid in acfg["slot_tools"] or (spec.get("scope") == BOUNDARY and tid != "cut")


def uncounted(tools: dict) -> set[str]:
    """Slot tools outside max_treatments_per_slot (catalog flag counted = false: headline, framing)."""
    return {k for k, v in tools.items() if v.get("counted") is False}


def llm_schema(goal: str | None, cfg: Settings | None = None) -> dict:
    """JSON-schema fragments for the plan_selection answer: `edit` (video level), `treatments` (per slot) and
    `transition_out` (per slot except the last). Names, enums and ranges come from the catalog, so an unknown tool or
    an out-of-range value is a schema error that goes back to the model (T3.5, at most 2 rounds)."""
    cfg = cfg or load_settings("edit_tools")
    tools = catalog(cfg)
    ok = {k: v for k, v in tools.items() if _allowed(v["goals"], goal)}
    slot = [_tool_schema(k, v) for k, v in ok.items() if v["scope"] == SLOT]
    bnd = [_tool_schema(k, v) for k, v in ok.items() if v["scope"] == BOUNDARY]
    lim = cfg.get("render")["max_treatments_per_slot"]
    acfg = cfg.get("accents")
    purposes = list(acfg["purposes"])
    slot = [_tool_schema(k, v, purposes if k in acfg["slot_tools"] else None) for k, v in ok.items()
            if v["scope"] == SLOT]
    bnd = [_tool_schema(k, v, purposes if k != "cut" else None) for k, v in ok.items() if v["scope"] == BOUNDARY]
    return {
        "edit": {"type": "object", "properties": {
            "profile": {"enum": [p for p in cfg.get("profiles") if p != "classic"]},
            "look": {"enum": list(cfg.get("looks"))},
            "progress_bar": {"type": "boolean"},
            "beat_pulse": {"type": "boolean"}}, "additionalProperties": False},
        "treatments": {"type": "array", "maxItems": lim + len(uncounted(ok)), "items": {"anyOf": slot}},
        "transition_out": {"anyOf": bnd},
        "edit_note": {"type": "string", "maxLength": 160},
    }


def prompt_catalog(goal: str | None, cfg: Settings | None = None) -> str:
    """Compact list of the tools allowed for this goal, for the plan_selection prompt."""
    cfg = cfg or load_settings("edit_tools")
    tools = catalog(cfg)
    prof = default_profile(goal, cfg)
    acfg = cfg.get("accents")
    lines = [f"Default edit profile for this goal: {prof} ({cfg.get('profiles')[prof]['label']}). "
             f"Profiles: {', '.join(p for p in cfg.get('profiles') if p != 'classic')}. "
             f"Looks: {', '.join(cfg.get('looks'))}.",
             f"Accent budget (code-enforced): about {acfg['per_15s']} accents per 15 s "
             f"({acfg['min']}–{acfg['max']} per video), at most {acfg['transitions_max']} transitions other than a "
             f"cut, at most {acfg['shake_max']} shake. An accent ({', '.join(acfg['slot_tools'])}, or a transition "
             "other than cut) needs a `purpose`: " + "; ".join(
                 f"{k} at {'/'.join(v['at'])} with {'/'.join(v['tools'])}" for k, v in acfg["purposes"].items())
             + ". Slots without a story beat stay clean; the default transition is a cut."]
    for scope, title in ((SLOT, "Slot treatments (max "
                          f"{cfg.get('render')['max_treatments_per_slot']} per slot; "
                          f"{', '.join(sorted(uncounted(tools)))} not counted)"),
                         (BOUNDARY, "Transition after a slot (transition_out)"), (VIDEO, "Whole video")):
        lines.append(f"{title}:")
        for k, t in tools.items():
            if t["scope"] != scope or not _allowed(t["goals"], goal):
                continue
            ps = []
            for pk, p in t["params"].items():
                if p["type"] == "number":
                    ps.append(f"{pk} {p['min']}–{p['max']} (default {p['default']})")
                elif p["type"] == "enum":
                    ps.append(f"{pk} {'|'.join(map(str, p['values']))}")
                elif p["type"] == "text":
                    ps.append(f"{pk} text ≤{p['max_chars']} chars")
                else:
                    ps.append(pk)
            roles = "" if t["roles"] == "any" else f" [roles: {', '.join(t['roles'])}]"
            lim = f" [max {t['max_per_video']} per video]" if t["max_per_video"] < 10 else ""
            lines.append(f"- {k}: {t['hint']}{roles}{lim}" + (f"; {'; '.join(ps)}" if ps else ""))
    return "\n".join(lines)


def check_decisions(slots: list[dict], roles: list[str], goal: str | None, cfg: Settings | None = None) -> list[dict]:
    """Semantic checks of the model's per-slot edit decisions (schema checks come first). `slots` are the answer
    entries in template order, `roles` their roles. Unknown tool, wrong scope, role or goal not allowed → error;
    conflicts, too many per slot or per video → warning (code drops the extra treatment at render time)."""
    cfg = cfg or load_settings("edit_tools")
    tools = catalog(cfg)
    lim = cfg.get("render")["max_treatments_per_slot"]
    acfg = cfg.get("accents")
    free = uncounted(tools)
    used: dict[str, int] = {}
    out: list[dict] = []
    spos, bpos = positions(roles)
    n_acc = 0

    def issue(n, level, msg):
        out.append({"slot": n, "level": level, "rule": "edit_tools", "message": msg,
                    "source": "edit_tools.json (F3x design §17)"})

    def purpose_check(n, tid, purpose, pos):
        nonlocal n_acc
        if not is_accent(tid, tools, acfg):
            return
        n_acc += 1
        why = purpose_issue(tid, purpose, pos, acfg)
        if why:
            issue(n, "warning", f"{tid}: {why}")

    for i, (s, role) in enumerate(zip(slots, roles, strict=True)):
        n = s.get("slot", i + 1)
        names = []
        for t in s.get("treatments") or []:
            tid = t.get("tool")
            spec = tools.get(tid)
            if spec is None or spec["scope"] != SLOT:
                issue(n, "error", f"{tid!r} is not a slot treatment")
                continue
            if not _allowed(spec["roles"], role):
                issue(n, "error", f"{tid} is not allowed for the {role} role (allowed: {spec['roles']})")
            if not _allowed(spec["goals"], goal):
                issue(n, "error", f"{tid} is not allowed for goal {goal}")
            for o in names:
                if o in spec["conflicts"]:
                    issue(n, "warning", f"{tid} conflicts with {o} in the same slot; {tid} is dropped")
            purpose_check(n, tid, t.get("purpose"), spos[i])
            names.append(tid)
            used[tid] = used.get(tid, 0) + 1
        if len([x for x in names if x not in free]) > lim:
            issue(n, "warning", f"more than {lim} treatments; the extra ones are dropped")
        tr = s.get("transition_out")
        if tr:
            spec = tools.get(tr.get("tool"))
            if spec is None or spec["scope"] != BOUNDARY:
                issue(n, "error", f"{tr.get('tool')!r} is not a transition")
            elif i == len(slots) - 1:
                issue(n, "warning", "the last slot has no transition after it; ignored")
            else:
                purpose_check(n, tr["tool"], tr.get("purpose"), bpos[i])
                used[tr["tool"]] = used.get(tr["tool"], 0) + 1
    for tid, k in used.items():
        if k > tools[tid]["max_per_video"]:
            issue(None, "warning", f"{tid} used {k}× (max {tools[tid]['max_per_video']}); later uses are dropped")
    if n_acc > acfg["max"]:
        issue(None, "warning", f"{n_acc} accents chosen (budget at most {acfg['max']}); code keeps the strongest "
                               "story beats and drops the rest")
    return out


# ---------------------------------------------------------------- story beats and the accent budget

def positions(roles: list[str]) -> tuple[list[str], list[str]]:
    """Story position of each slot and each boundary (between slot i and i + 1): first | middle | into_climax |
    climax | closing, from the slot roles of the template (code, not the model)."""
    n = len(roles)

    def slot(i: int) -> str:
        if i == 0:
            return "first"
        if roles[i] == "climax":
            return "climax"
        if roles[i] == "closing" or i == n - 1:
            return "closing"
        if roles[i + 1] == "climax":
            return "into_climax"
        return "middle"

    def bnd(i: int) -> str:
        if i == 0:
            return "first"
        if roles[i + 1] == "climax":
            return "climax" if roles[i] == "climax" else "into_climax"
        if roles[i + 1] == "closing" or i + 1 == n - 1:
            return "closing"
        return "middle"

    return [slot(i) for i in range(n)], [bnd(i) for i in range(n - 1)]


def purpose_issue(tid: str, purpose: str | None, pos: str, acfg: dict) -> str | None:
    """Why an accent's purpose does not fit (None: it fits). Missing purpose: inferred from the position."""
    ps = acfg["purposes"]
    if purpose is None:
        return None if acfg["infer"].get(pos) else f"no purpose and no story beat at the {pos} position"
    if purpose not in ps:
        return f"unknown purpose {purpose!r}"
    if pos not in ps[purpose]["at"]:
        return f"purpose {purpose} does not fit the {pos} position (allowed at {', '.join(ps[purpose]['at'])})"
    if tid not in ps[purpose]["tools"]:
        return f"{tid} is not a {purpose} device (use {', '.join(ps[purpose]['tools'])})"
    return None


def budget_of(total_sec: float, goal: str | None, acfg: dict) -> int:
    scale = acfg["goal_scale"].get(goal or "", acfg["goal_scale"]["default"])
    n = round(acfg["per_15s"] * (total_sec or 15.0) / 15.0 * scale)
    return int(min(max(n, acfg["min"]), acfg["max"]))


def rank_of(purpose: str, goal: str | None, acfg: dict) -> int:
    """Serving rank of a story beat for this goal (1 = served first); goals without their own rank use default."""
    r = acfg["purposes"][purpose]["rank"]
    return r.get(goal or "", r["default"]) if isinstance(r, dict) else r


def apply_budget(plan: EditPlan, slots: list[SlotCtx], goal: str | None, tools: dict, acfg: dict) -> None:
    """Clean by default: an accent stays only at a story beat (its purpose fits the position and the tool is a
    device of that purpose), within the video's budget. Beats are served in the goal's rank order (rank_of), best
    accent of each beat first, then a second round; per slot at most per_slot accents (per_slot_payoff on the
    payoff), no slot accents on two consecutive slots unless a build leads into the payoff, at most
    transitions_max transitions and shake_max shakes. User edits are kept (R6) and counted. Every dropped accent
    is reported with its reason (R8)."""
    roles = [s.role for s in slots]
    spos, bpos = positions(roles)
    ps = acfg["purposes"]
    total = sum(s.length for s in slots)
    budget = budget_of(total, goal, acfg)
    cands = []  # (kind, index, treatment, purpose, position, where)
    for i, ts in enumerate(plan.slots):
        for t in ts:
            if is_accent(t.tool, tools, acfg):
                cands.append(("slot", i, t, spos[i], f"slot {i + 1} ({slots[i].role})"))
    for i, t in enumerate(plan.boundaries):
        if t is not None and is_accent(t.tool, tools, acfg):
            cands.append(("boundary", i, t, bpos[i], f"after slot {i + 1}"))

    def drop(c, reason):
        kind, i, t, _, where = c
        plan.dropped.append({"where": where, "tool": t.tool, "reason": f"accent budget: {reason}",
                             "source": t.source, "purpose": t.purpose})
        if kind == "slot":
            plan.slots[i].remove(t)
        else:
            plan.boundaries[i] = Treatment("cut", {}, "accent budget", [f"{t.tool} dropped: {reason}"])

    live = []
    for c in cands:
        _, _, t, pos, _ = c
        given = t.purpose
        bad = purpose_issue(t.tool, given, pos, acfg) if given is not None else None
        if bad:
            t.notes.append(f"{bad}; purpose from the position instead")
            given = None
        t.purpose = given or acfg["infer"].get(pos)
        if t.source == "user":  # a user edit stays (R6), with whatever beat fits
            live.append(c)
            continue
        why = f"no story beat at the {pos} position (clean)" if t.purpose is None else \
            purpose_issue(t.tool, t.purpose, pos, acfg)
        if why and bad:
            why = f"{bad}; {why}"
        if why:
            drop(c, why)
            continue
        live.append(c)

    def strength(c) -> tuple:
        _, i, t, _, _ = c
        tl = ps[t.purpose]["tools"] if t.purpose in ps else []
        return (0 if t.source == "user" else 1, rank_of(t.purpose, goal, acfg) if t.purpose in ps else 0,
                tl.index(t.tool) if t.tool in tl else 99, i)

    live.sort(key=strength)
    order, seen = [], {}
    for c in live:  # user edits first (they use the budget, R6), then round robin over the beats: the best accent
        if c[2].source == "user":  # of every beat before any second one
            order.append((-1, c))
            continue
        k = seen.get(c[2].purpose, 0)
        seen[c[2].purpose] = k + 1
        order.append((k, c))
    order.sort(key=lambda x: (x[0], strength(x[1])))
    kept, slot_n, slot_p = [], {}, {}
    n_tr = n_shake = n_mid = 0
    tr_max = acfg["transitions_max"]
    if acfg.get("transitions_max_share") is not None:  # hard cuts stay the majority (55-75 %)
        tr_max = min(tr_max, int(acfg["transitions_max_share"] * len(plan.boundaries)))
    for _, c in order:
        kind, i, t, pos, where = c
        user = t.source == "user"
        reason = None
        if not user:
            in_budget = acfg.get("transitions_in_budget", True)
            counted = kept if in_budget else [k for k in kept if k[1]["kind"] == "slot"]
            if (kind == "slot" or in_budget) and len(counted) >= budget:
                reason = f"budget of {budget} accents for {total:.1f} s used"
            elif kind == "boundary" and n_tr >= tr_max:
                reason = f"at most {tr_max} transitions per video"
            elif kind == "slot" and slot_n.get(i, 0) >= (acfg["per_slot_payoff"] if t.purpose == "payoff"
                                                         else acfg["per_slot"]):
                reason = "slot already carries its accent"
            elif t.purpose in acfg["middle_purposes"] and n_mid >= acfg["middle_max"]:
                reason = f"at most {acfg['middle_max']} middle beat (reveal or turn) per video"
            elif kind == "slot" and not acfg.get("allow_adjacent", False):
                for j in (i - 1, i + 1):
                    if j in slot_p and not ({slot_p[j], t.purpose} == {"build", "payoff"}):
                        reason = f"slot {j + 1} next to it already has an accent (no effects on consecutive slots)"
                        break
        if reason:
            drop(c, reason)
            continue
        if t.tool == "impact" and t.params.get("shake", 0) > 0:
            if n_shake >= acfg["shake_max"] or t.purpose not in acfg["shake_purposes"]:
                t.params = {**t.params, "shake": 0.0}
                t.notes.append("shake removed: at most one shake per video, only on "
                               + " or ".join(acfg["shake_purposes"]))
            else:
                n_shake += 1
        kept.append((i + (0.5 if kind == "boundary" else 0.0),  # story order: slot i, then the cut after it
                     {"where": where, "kind": kind, "tool": t.tool, "purpose": t.purpose, "position": pos,
                      "source": t.source,
                      "why": f"user edit (R6) at the {pos} position" if user else
                      f"{t.purpose} at the {pos} position"}))
        n_tr += kind == "boundary"
        n_mid += t.purpose in acfg["middle_purposes"]
        if kind == "slot":
            slot_n[i] = slot_n.get(i, 0) + 1
            slot_p[i] = t.purpose
    plan.accents = {"budget": budget, "total_sec": round(total, 3), "used": len(kept),
                    "kept": [k for _, k in sorted(kept, key=lambda x: x[0])], "transitions": n_tr, "shakes": n_shake}


def strong_entry(entry: str, pos: str, acfg: dict) -> tuple[str, str | None]:
    """A slam or pop headline entry lands only on a story beat; elsewhere the text style's own entry is used."""
    if entry in acfg["strong_entries"] and pos not in acfg["strong_entry_positions"]:
        return "style", f"entry {entry} only at {', '.join(acfg['strong_entry_positions'])}; style entry instead"
    return entry, None


# ---------------------------------------------------------------- render side

def default_profile(goal: str | None, cfg: Settings | None = None, content_types: list[str] | None = None) -> str:
    """Goal default; a goal + content rule (goal_content_profiles, e.g. conversion + product_demo -> production)
    comes first when the brief's content types include one of its types."""
    cfg = cfg or load_settings("edit_tools")
    gp = cfg.get("goal_profiles")
    rules = cfg.get("goal_content_profiles") if "goal_content_profiles" in cfg.items else []
    for r in rules or []:
        if r["goal"] == goal and set(r["content_types"]) & set(content_types or []):
            return r["profile"]
    return gp.get(goal or "", gp["default"])


def profile_accents(cfg: Settings, prof: dict) -> dict:
    """The accent rules of a profile: edit_tools.accents with the profile's own `accents` block on top."""
    return {**cfg.get("accents"), **(prof.get("accents") or {})}


def tool_max(tid: str, tools: dict, prof: dict) -> int:
    """Uses per video of a tool: the profile's max_per_video, else the catalog's."""
    return int((prof.get("max_per_video") or {}).get(tid, tools[tid]["max_per_video"]))


@dataclass
class SlotCtx:
    slot_id: int
    role: str
    static: bool
    category: str | None  # boundary after this slot: after_hook | into_climax | scene_change | same_scene
    length: float = 0.0  # planned output seconds (accent budget)
    has_text: bool = False  # the slot carries on-screen text (profile headline rule)
    change: bool = False  # the cut after this slot changes the place or the product state


def resolve_edit(slots: list[SlotCtx], goal: str | None, decisions: dict | None, kit: dict | None = None,
                 overrides: dict | None = None, cfg: Settings | None = None,
                 content_types: list[str] | None = None) -> EditPlan:
    """Edit plan of one render. Profile: render override → plan edit block → brand kit → goal. The profile recipe
    fills every slot; model and user decisions (plan_meta.edit) replace the recipe of the slots they name; the
    `classic` profile ignores decisions (the earlier look, kept for before/after comparison). Every value is normalised
    against the catalog and every dropped treatment is recorded (R8)."""
    cfg = cfg or load_settings("edit_tools")
    tools = catalog(cfg)
    profiles = cfg.get("profiles")
    decisions = decisions or {}
    overrides = overrides or {}
    dvideo = decisions.get("video") or {}
    name = default_profile(goal, cfg, content_types)
    src = f"goal:{goal}" if name == default_profile(goal, cfg) else f"goal:{goal}+content"
    for cand, csrc in (((kit or {}).get("edit_profile"), "brand_kit"), (dvideo.get("profile"), "plan"),
                       (overrides.get("edit_profile"), "render override")):
        if cand in profiles:
            name, src = cand, csrc
    prof = profiles[name]
    use_decisions = name != "classic"
    plan = EditPlan(profile=name, profile_source=src, video={}, slots=[[] for _ in slots],
                    boundaries=[None] * max(0, len(slots) - 1))
    tag = f"profile:{name}"

    retired = cfg.get("retired")

    def make(tid, params, source, where, purpose=None) -> Treatment | None:
        if tid in retired:
            plan.dropped.append({"where": where, "tool": tid, "reason": f"retired: {retired[tid]}", "source": source})
            return None
        if tid not in tools:
            plan.dropped.append({"where": where, "tool": tid, "reason": "unknown tool", "source": source})
            return None
        p, notes = normalize(tid, params, tools)
        return Treatment(tid, p, source, notes, purpose)

    # video level: recipe, then the plan's edit block (look / progress_bar / beat_pulse), then the brand kit look
    for tid, params in (prof.get("video") or {}).items():
        t = make(tid, params, tag, "video")
        if t:
            plan.video[tid] = t
    if use_decisions:
        if dvideo.get("look"):
            t = make("look", {**(plan.video["look"].params if "look" in plan.video else {}), "name": dvideo["look"]},
                     dvideo.get("source", "model"), "video")
            if t:
                plan.video["look"] = t
        for flag in ("progress_bar", "beat_pulse", "vignette"):
            if flag in dvideo and isinstance(dvideo[flag], bool):
                if dvideo[flag] and flag not in plan.video:
                    t = make(flag, {}, dvideo.get("source", "model"), "video")
                    if t:
                        plan.video[flag] = t
                elif not dvideo[flag]:
                    plan.video.pop(flag, None)
    if (kit or {}).get("look") in cfg.get("looks") and name != "classic":
        base = plan.video["look"].params if "look" in plan.video else {}
        plan.video["look"] = make("look", {**base, "name": kit["look"]}, "brand_kit", "video")
    bgc = cfg.get("brand_grade") if "brand_grade" in cfg.items else None
    prev = plan.video.get("look")
    if bgc and bgc.get("enabled") and name != "classic" and not (prev is not None and prev.source == "user"):
        # one grade for every creative of a brand; a user's storyboard choice (R6) is kept
        lk = kit["look"] if (kit or {}).get("look") in cfg.get("looks") else bgc["default_look"]
        if prev is not None and (prev.params.get("name") != lk or prev.params.get("intensity") != bgc["intensity"]):
            plan.dropped.append({"where": "video", "tool": "look", "source": prev.source,
                                 "reason": f"replaced by the brand grade ({prev.params.get('name')} "
                                           f"{prev.params.get('intensity')} -> {lk} {bgc['intensity']})"})
        t = make("look", {"name": lk, "intensity": bgc["intensity"]},
                 "brand_kit" if lk == (kit or {}).get("look") else "brand_grade", "video")
        if t:
            plan.video["look"] = t
    if overrides.get("look") in cfg.get("looks"):
        base = plan.video["look"].params if "look" in plan.video else {}
        plan.video["look"] = make("look", {**base, "name": overrides["look"]}, "render override", "video")

    dslots = (decisions.get("slots") or {}) if use_decisions else {}
    free = uncounted(tools)
    used: dict[str, int] = {}
    lim = cfg.get("render")["max_treatments_per_slot"]
    for i, s in enumerate(slots):
        d = dslots.get(str(s.slot_id)) or dslots.get(s.slot_id) or {}
        dsrc = d.get("source", "model")
        # a decided list is final, an empty one means a clean slot (model or user); the recipe fills only slots
        # without a decision. Clean by default: a recipe accent against the model's "stays clean" rationale would
        # break R8.
        if "treatments" in d and d["treatments"] is not None:
            wanted = [(t.get("tool"), t.get("params"), dsrc, t.get("purpose")) for t in d.get("treatments") or []]
        else:
            wanted = [(t["tool"], t.get("params"), tag, t.get("purpose"))
                      for t in prof.get("roles", {}).get(s.role, [])]
        if s.static and not any(w[0] in ZOOMING or w[0] in ("speed", "slow_mo", "freeze") for w in wanted):
            wanted += [(t["tool"], t.get("params"), tag, None) for t in prof.get("static", [])]
        act = prof.get("action")  # a punch-in on the action peak of every action slot (render finds the peak)
        if act and s.role in act["roles"] and not any(w[0] in ZOOMING or w[0] in RETIMING for w in wanted):
            wanted.append((act["tool"], act.get("params"), f"{tag}:action", act.get("purpose")))
        hl = prof.get("headlines")  # kinetic headline on every text slot the decisions leave without one
        if hl and s.has_text and not any(w[0] == "headline" for w in wanted):
            wanted.append(("headline", {"style": hl["style"], "entry": hl["entry"]}, f"{tag}:headline", None))
        names: list[str] = []
        for tid, params, source, purpose in wanted:
            where = f"slot {i + 1} ({s.role})"
            if tid in retired:
                plan.dropped.append({"where": where, "tool": tid, "reason": f"retired: {retired[tid]}",
                                     "source": source})
                continue
            spec = tools.get(tid)
            if spec is None or spec["scope"] != SLOT:
                plan.dropped.append({"where": where, "tool": tid, "reason": "not a slot treatment", "source": source})
                continue
            reason = None
            if not _allowed(spec["roles"], s.role) and not source.startswith("profile"):
                reason = f"role {s.role} not allowed"
            elif not _allowed(spec["goals"], goal) and not source.startswith("profile"):
                reason = f"goal {goal} not allowed"
            elif any(o in spec["conflicts"] or tid in tools[o]["conflicts"] for o in names):
                reason = "conflicts with " + ", ".join(o for o in names if o in spec["conflicts"]
                                                        or tid in tools[o]["conflicts"])
            elif tid in names:
                reason = "already in this slot"
            elif tid not in free and len([x for x in names if x not in free]) >= lim:
                reason = f"more than {lim} treatments in the slot"
            elif used.get(tid, 0) >= tool_max(tid, tools, prof):
                reason = f"max {tool_max(tid, tools, prof)} per video"
            if reason:
                plan.dropped.append({"where": where, "tool": tid, "reason": reason, "source": source})
                continue
            t = make(tid, params, source, where, purpose)
            if t and source.endswith(":action"):
                t.params = {**t.params, "at": "peak"}  # placed by the action-peak finder at render time
                t.notes.append("at the slot's action peak (render measure), as the climax emphasis (§18.12)")
            if t:
                plan.slots[i].append(t)
                names.append(tid)
                used[tid] = used.get(tid, 0) + 1
        if i < len(slots) - 1:
            tr = d.get("transition_out") if "transition_out" in d else None
            if tr:
                want = (tr.get("tool"), tr.get("params"), dsrc, tr.get("purpose"))
            else:
                want = None
                for c in (s.category or "").split("|"):  # e.g. "into_climax|scene_change": first match wins
                    if c and c in (prof.get("transitions") or {}):
                        r = prof["transitions"][c]
                        want = (r["tool"], r.get("params"), tag, r.get("purpose"))
                        break
            if want:
                tid, params, source, purpose = want
                spec = tools.get(tid)
                where = f"after slot {i + 1}"
                if tid in retired:
                    plan.dropped.append({"where": where, "tool": tid, "reason": f"retired: {retired[tid]}",
                                         "source": source})
                elif spec is None or spec["scope"] != BOUNDARY:
                    plan.dropped.append({"where": where, "tool": tid, "reason": "not a transition", "source": source})
                elif used.get(tid, 0) >= tool_max(tid, tools, prof):
                    plan.dropped.append({"where": where, "tool": tid, "reason": f"max {tool_max(tid, tools, prof)} "
                                         "per video", "source": source})
                else:
                    plan.boundaries[i] = make(tid, params, source, where, purpose)
                    used[tid] = used.get(tid, 0) + 1
    if prof.get("change_transitions"):  # a whip where the place or product state changes
        change_transitions(plan, slots, prof["change_transitions"], tools, prof, used, make)
    for i, b in enumerate(plan.boundaries):  # this style never dissolves
        if b is not None and b.tool in (prof.get("forbid") or []):
            plan.dropped.append({"where": f"after slot {i + 1}", "tool": b.tool, "source": b.source,
                                 "reason": f"profile {name} never uses {b.tool}"})
            plan.boundaries[i] = None
    if name != "classic":  # clean by default: accents only at story beats within the budget
        acfg = profile_accents(cfg, prof)
        apply_budget(plan, slots, goal, tools, acfg)
        for i, b in enumerate(plan.boundaries):
            if b is None and acfg["clean_boundaries"]:
                plan.boundaries[i] = Treatment("cut", {}, "clean default", ["no story beat: hard cut (§19)"])
        spos, _ = positions([s.role for s in slots])
        for i, ts in enumerate(plan.slots):
            for t in ts:
                if t.tool == "headline":
                    e, note = strong_entry(t.params.get("entry", "style"), spos[i], acfg)
                    if note:
                        t.params = {**t.params, "entry": e}
                        t.notes.append(note)
    if prof.get("long_shot"):  # no shot over 2.5 s without a change inside it
        long_shots(plan, slots, prof["long_shot"], tools, prof, used, cfg, make)
    if prof.get("plain"):  # a gentle push-in on every slot the edit leaves without movement
        plain_motion(plan, slots, prof["plain"], tools, prof, used, cfg, make)
    return plan


RETIMING = ("speed", "slow_mo", "freeze")


def change_transitions(plan: EditPlan, slots: list[SlotCtx], rule: dict, tools: dict, prof: dict, used: dict,
                       make) -> None:
    """Put a whip on cuts where the place or the product state changes (SlotCtx.change).

    Only at least min_gap_cuts after the previous transition, at the positions the rule names (with the story beat
    it gives each position), and on cuts no decision or category rule filled. The render (service.py) turns the
    whip the way the outgoing content moves, or uses the fallback tools when it does not move."""
    _, bpos = positions([s.role for s in slots])
    since = 10 ** 6
    for i, b in enumerate(plan.boundaries):
        since += 1
        if b is not None and b.tool != "cut":
            since = 0
            continue
        if b is not None or not slots[i].change or since < int(rule["min_gap_cuts"]) \
                or bpos[i] not in rule["positions"]:
            continue
        tid = rule["tool"]
        if used.get(tid, 0) >= tool_max(tid, tools, prof):
            plan.dropped.append({"where": f"after slot {i + 1}", "tool": tid, "source": "profile change",
                                 "reason": f"max {tool_max(tid, tools, prof)} per video"})
            continue
        t = make(tid, rule.get("params"), "profile change", f"after slot {i + 1}", rule["positions"][bpos[i]])
        if t:
            t.notes.append("the place or product state changes at this cut (§34.1); direction from the measured "
                           "motion, else " + " or ".join(rule["fallback"]))
            plan.boundaries[i] = t
            used[tid] = used.get(tid, 0) + 1
            since = 0


def emphasis_slot(slots: list[SlotCtx], cfg: Settings) -> int | None:
    """The slot whose climax emphasis the render moves (the first slot of an emphasis role), or None."""
    emph = cfg.get("emphasis") if "emphasis" in cfg.items else {}
    if not emph.get("enabled"):
        return None
    return next((k for k, s in enumerate(slots) if s.role in emph.get("roles", [])), None)


def long_shots(plan: EditPlan, slots: list[SlotCtx], rule: dict, tools: dict, prof: dict, used: dict,
               cfg: Settings, make) -> None:
    """Give a slot longer than min_sec with no zoom or retiming tool one jump-zoom (a fast punch-in) at its middle.

    This keeps any shot from running past min_sec without a change inside it. It is a rule of the style, not an
    accent; the emphasis slot keeps its own punch-in on the action peak."""
    tid = rule["tool"]
    ci = emphasis_slot(slots, cfg)
    for i, s in enumerate(slots):
        if i == ci or s.length <= float(rule["min_sec"]) or any(t.tool in ZOOMING or t.tool in RETIMING
                                                     for t in plan.slots[i]):
            continue
        if used.get(tid, 0) >= tool_max(tid, tools, prof):
            plan.dropped.append({"where": f"slot {i + 1} ({s.role})", "tool": tid, "source": "profile long_shot",
                                 "reason": f"max {tool_max(tid, tools, prof)} per video"})
            continue
        t = make(tid, rule.get("params"), "profile long_shot", f"slot {i + 1} ({s.role})")
        if t:
            t.notes.append(f"shot {s.length:.2f} s > {rule['min_sec']} s: a jump-zoom inside it (§34.1)")
            plan.slots[i].append(t)
            used[tid] = used.get(tid, 0) + 1


def plain_motion(plan: EditPlan, slots: list[SlotCtx], rule: dict, tools: dict, prof: dict, used: dict,
                 cfg: Settings, make) -> None:
    """Give every slot without a zooming or retiming tool (after the budget) the rule's gentle push-in.

    The emphasis roles are skipped because the render puts its punch-in there. On shaky footage the render keeps
    the push-in only when the slot is stabilised (service.py, rule shake_guard)."""
    ci = emphasis_slot(slots, cfg)
    tid = rule["tool"]
    for i, s in enumerate(slots):
        if i == ci or any(t.tool in ZOOMING or t.tool in RETIMING for t in plan.slots[i]):
            continue
        if used.get(tid, 0) >= tool_max(tid, tools, prof):
            plan.dropped.append({"where": f"slot {i + 1} ({s.role})", "tool": tid, "source": "profile plain",
                                 "reason": f"max {tool_max(tid, tools, prof)} per video"})
            continue
        t = make(tid, rule.get("params"), "profile plain", f"slot {i + 1} ({s.role})")
        if t:
            t.notes.append("plain slot: gentle push-in (§34)")
            plan.slots[i].append(t)
            used[tid] = used.get(tid, 0) + 1
