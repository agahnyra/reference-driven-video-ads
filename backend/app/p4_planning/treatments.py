"""Edit decisions in planning (DFD 4.0): the options the model may pick from the edit tool catalog
(``edit_tools.json``, owned by the render side) and their validation (pure, no I/O except settings).

The model picks a tool and its parameters for a slot (treatments), for the boundary after a slot (transition_out)
and for the whole video (edit profile + video tools). It never gives times or scores: the moment of a treatment is
an enum (``at``) that code resolves. Code checks every pick against the catalog: tool, scope, role,
goal, parameter type and range, text length and claim terms (R9), per-video limits, conflicts inside a slot and the
per-slot treatment limit. Errors go back to the model (at most twice, T3.5); what is still invalid after that is
dropped and reported as a warning (F3x-3 design §3.2).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.core.rules import RuleConfigError, Settings, load_settings

SLOT, BOUNDARY, VIDEO = "slot", "boundary", "video"
HEADLINE = "headline"  # styles the slot's on-screen text; not counted in the per-slot limit (render contract)
VIDEO_FLAGS = ("progress_bar", "beat_pulse", "vignette")  # whole-video switches the render reads from plan_meta.edit


@dataclass
class Catalog:
    version: str
    tools: dict[str, dict]
    profiles: dict[str, dict]
    goal_profiles: dict[str, str]
    max_per_slot: int
    enums: dict[str, list] = field(default_factory=dict)  # "$text_styles", "$looks"
    accents: dict = field(default_factory=dict)  # edit_tools.json story-beat accents (applied by the render module)

    def of_scope(self, scope: str) -> dict[str, dict]:
        return {k: v for k, v in self.tools.items() if v.get("scope") == scope}

    @property
    def purposes(self) -> list[str]:
        """Story-beat purposes an accent may carry (open, reveal, turn, build, payoff, cta); empty without accents."""
        return list((self.accents or {}).get("purposes") or {})

    def is_accent(self, tool: str) -> bool:
        """An accent: a slot tool of accents.slot_tools, or any transition but a cut (edit_tools.json accents)."""
        if not self.accents:
            return False
        return tool in self.accents.get("slot_tools", []) or (
            self.tools.get(tool, {}).get("scope") == BOUNDARY and tool != "cut")


def load_catalog() -> Catalog | None:
    """The edit tool catalog, or None when it is not installed (planning then makes no edit decisions)."""
    try:
        cfg = load_settings("edit_tools")
    except (FileNotFoundError, RuleConfigError, KeyError):
        return None
    return catalog_from(cfg)


def catalog_from(cfg: Settings) -> Catalog:
    items = cfg.items
    enums: dict[str, list] = {}
    if "looks" in items:
        enums["$looks"] = sorted(cfg.get("looks"))
    try:
        enums["$text_styles"] = sorted(load_settings("text_styles").get("styles"))
    except (FileNotFoundError, RuleConfigError, KeyError):
        enums["$text_styles"] = []
    render = cfg.get("render") if "render" in items else {}
    return Catalog(version=cfg.version, tools=cfg.get("tools"),
                   profiles=cfg.get("profiles") if "profiles" in items else {},
                   goal_profiles=cfg.get("goal_profiles") if "goal_profiles" in items else {},
                   max_per_slot=int(render.get("max_treatments_per_slot", 2)), enums=enums,
                   accents=cfg.get("accents") if "accents" in items else {})


def _allowed(spec: dict, key: str, value: str) -> bool:
    v = spec.get(key, "any")
    return v == "any" or value in (v or [])


def tools_for(cat: Catalog, scope: str, role: str | None, goal: str) -> list[str]:
    """Tools of a scope that the catalog allows for this role and goal (code-filtered options)."""
    return sorted(k for k, v in cat.of_scope(scope).items()
                  if _allowed(v, "goals", goal) and (role is None or _allowed(v, "roles", role)))


def profile_for(cat: Catalog, goal: str, content_types: list[str] | None = None) -> str | None:
    """The goal's default edit profile, resolved as p5_render.edit_tools.default_profile does.

    A goal + content rule (edit_tools.json goal_content_profiles, e.g. conversion + product_demo -> production) comes
    first when the brief's content types meet it."""
    if content_types:
        from app.core.rules import load_settings

        et = load_settings("edit_tools")
        for r in (et.get("goal_content_profiles") if "goal_content_profiles" in et.items else []) or []:
            if r["goal"] == goal and set(r["content_types"]) & set(content_types) and r["profile"] in cat.profiles:
                return r["profile"]
    p = cat.goal_profiles.get(goal) or cat.goal_profiles.get("default")
    return p if p in cat.profiles else None


def _enum_values(cat: Catalog, spec: dict) -> list:
    v = spec.get("values")
    return cat.enums.get(v, []) if isinstance(v, str) else list(v or [])


def describe_tools(cat: Catalog, names: list[str]) -> list[str]:
    """One prompt line per tool: name, hint, parameters with ranges or values."""
    out = []
    for n in names:
        t = cat.tools[n]
        ps = []
        for pn, ps_ in (t.get("params") or {}).items():
            if ps_["type"] == "number":
                ps.append(f"{pn} {ps_['min']}–{ps_['max']} (default {ps_['default']})")
            elif ps_["type"] == "enum":
                ps.append(f"{pn} one of {_enum_values(cat, ps_)} (default {ps_['default']})")
            elif ps_["type"] == "text":
                ps.append(f"{pn} text ≤ {ps_['max_chars']} chars (default \"\")")
        lim = f"; at most {t['max_per_video']} per video" if t.get("max_per_video", 99) < 99 else ""
        conf = f"; not with {', '.join(t['conflicts'])}" if t.get("conflicts") else ""
        out.append(f"- {n}: {t.get('hint', t.get('label', ''))}. Params: {', '.join(ps) or 'none'}{lim}{conf}")
    return out


def check_params(cat: Catalog, tool: str, params: dict, where: str, claim_terms: list[str]) -> list[str]:
    spec = cat.tools[tool].get("params") or {}
    errs = []
    if not isinstance(params, dict):
        return [f"{where}: params of {tool} must be an object"]
    for k, v in params.items():
        p = spec.get(k)
        if p is None:
            errs.append(f"{where}: {tool} has no parameter '{k}' (allowed: {sorted(spec) or 'none'})")
            continue
        if p["type"] == "number":
            if isinstance(v, bool) or not isinstance(v, int | float) or not p["min"] <= v <= p["max"]:
                errs.append(f"{where}: {tool}.{k} = {v!r} is outside {p['min']}–{p['max']}")
        elif p["type"] == "enum":
            vals = _enum_values(cat, p)
            if v not in vals:
                errs.append(f"{where}: {tool}.{k} = {v!r} is not one of {vals}")
        elif p["type"] == "text":
            if not isinstance(v, str) or len(v) > int(p["max_chars"]):
                errs.append(f"{where}: {tool}.{k} must be text of at most {p['max_chars']} characters")
            elif claim_hits(v, claim_terms):
                errs.append(f"{where}: {tool}.{k} contains claim term(s) {claim_hits(v, claim_terms)} (R9)")
    return errs


def claim_hits(text: str, terms: list[str]) -> list[str]:
    t = text.lower()
    return [w for w in terms if re.search(rf"(?<![a-z0-9]){re.escape(w.lower())}(?![a-z0-9])", t)]


def _pick(item, where: str) -> tuple[str | None, dict, list[str]]:
    if not isinstance(item, dict) or not isinstance(item.get("tool"), str):
        return None, {}, [f"{where}: each pick needs a 'tool' name"]
    return item["tool"], item.get("params") or {}, []


@dataclass
class SlotCtx:
    number: int  # 1-based slot number in the plan
    role: str
    has_text: bool
    last: bool


def validate_slot_edit(cat: Catalog, edit: dict | None, ctx: SlotCtx, goal: str,
                       claim_terms: list[str]) -> list[str]:
    """Errors of one slot's edit block: treatments (slot scope) and transition_out (boundary scope)."""
    if edit is None:
        return []
    errs: list[str] = []
    where = f"slot {ctx.number}"
    tr = edit.get("treatments") or []
    if not isinstance(tr, list):
        return [f"{where}: treatments must be a list"]
    free = uncounted(cat)
    counted = [t for t in tr if not (isinstance(t, dict) and t.get("tool") in free)]
    if len(counted) > cat.max_per_slot:
        errs.append(f"{where}: at most {cat.max_per_slot} treatments per slot besides {', '.join(sorted(free))} "
                    f"({len(counted)} given)")
    names: list[str] = []
    for item in tr:
        tool, params, e = _pick(item, where)
        errs += e
        if tool is None:
            continue
        spec = cat.tools.get(tool)
        if spec is None or spec.get("scope") != SLOT:
            errs.append(f"{where}: '{tool}' is not a slot treatment (allowed: {tools_for(cat, SLOT, ctx.role, goal)})")
            continue
        if not _allowed(spec, "roles", ctx.role) or not _allowed(spec, "goals", goal):
            errs.append(f"{where}: '{tool}' is not allowed for role {ctx.role} and goal {goal}")
        if tool == "headline" and not ctx.has_text:
            errs.append(f"{where}: 'headline' needs on-screen text in this slot")
        errs += check_params(cat, tool, params, where, claim_terms)
        names.append(tool)
    if len(set(names)) < len(names):
        errs.append(f"{where}: a treatment is used twice in one slot")
    for a in names:
        for b in cat.tools.get(a, {}).get("conflicts") or []:
            if b in names and a < b:
                errs.append(f"{where}: '{a}' and '{b}' cannot be combined in one slot")
    t_out = edit.get("transition_out")
    if t_out is not None:
        tool, params, e = _pick(t_out, where)
        errs += e
        if tool is not None:
            spec = cat.tools.get(tool)
            if ctx.last:
                errs.append(f"{where}: the last slot has no transition after it; use null")
            elif spec is None or spec.get("scope") != BOUNDARY:
                errs.append(f"{where}: '{tool}' is not a transition (allowed: {tools_for(cat, BOUNDARY, None, goal)})")
            elif not _allowed(spec, "goals", goal):
                errs.append(f"{where}: transition '{tool}' is not allowed for goal {goal}")
            else:
                errs += check_params(cat, tool, params, where, claim_terms)
    return errs


def validate_video_edit(cat: Catalog, edit: dict | None, goal: str) -> list[str]:
    """Whole-video choices in the format the render module reads: profile, look (name), progress_bar / beat_pulse /
    vignette."""
    if edit is None:
        return []
    errs = []
    prof = edit.get("profile")
    if prof is not None and prof not in cat.profiles:
        errs.append(f"edit profile '{prof}' does not exist (allowed: {sorted(cat.profiles)})")
    look = edit.get("look")
    if look is not None and look not in cat.enums.get("$looks", []):
        errs.append(f"look '{look}' is not one of {cat.enums.get('$looks', [])}")
    for f in VIDEO_FLAGS:
        if f in edit and edit[f] is not None:
            spec = cat.tools.get(f)
            if not isinstance(edit[f], bool):
                errs.append(f"{f} must be true or false")
            elif spec is None or spec.get("scope") != VIDEO or (edit[f] and not _allowed(spec, "goals", goal)):
                errs.append(f"video tool '{f}' is not available for goal {goal}")
    return errs


def clean_video_edit(cat: Catalog, edit: dict | None, goal: str) -> tuple[dict, list[str]]:
    out, dropped = {}, []
    for k, v in (edit or {}).items():
        if k not in ("profile", "look", *VIDEO_FLAGS) or v is None:
            continue
        if validate_video_edit(cat, {k: v}, goal):
            dropped.append(f"video: {k}")
        else:
            out[k] = v
    return out, dropped


def per_video_errors(cat: Catalog, slot_edits: list[dict | None]) -> list[str]:
    """max_per_video over the model's slot treatments and transitions."""
    counts: dict[str, int] = {}
    for e in slot_edits:
        if not e:
            continue
        for item in (e.get("treatments") or []):
            if isinstance(item, dict) and isinstance(item.get("tool"), str):
                counts[item["tool"]] = counts.get(item["tool"], 0) + 1
        t = e.get("transition_out")
        if isinstance(t, dict) and isinstance(t.get("tool"), str):
            counts[t["tool"]] = counts.get(t["tool"], 0) + 1
    errs = [f"'{k}' is used {n} times; at most {cat.tools[k]['max_per_video']} per video"
            for k, n in sorted(counts.items()) if k in cat.tools and n > int(cat.tools[k].get("max_per_video", 99))]
    styles = headline_styles(slot_edits)
    if len(styles) > 1:
        errs.append(f"headline styles differ between slots ({', '.join(styles)}); use one style for the whole video "
                    "(the entry may change per slot)")
    return errs


def uncounted(cat: Catalog) -> set[str]:
    """Slot tools outside the per-slot limit: catalog flag ``"counted": false`` (edit_tools.json: headline,
    framing). A catalog without the flag keeps headline uncounted, as the render contract expects."""
    flagged = {k for k, v in cat.tools.items() if v.get("counted") is False}
    if flagged or not any("counted" in v for v in cat.tools.values()):
        return flagged | ({HEADLINE} if HEADLINE in cat.tools and "counted" not in cat.tools[HEADLINE] else set())
    return flagged


def headline_styles(slot_edits: list[dict | None]) -> list[str]:
    out: list[str] = []
    for e in slot_edits:
        for item in (e or {}).get("treatments") or []:
            if isinstance(item, dict) and item.get("tool") == HEADLINE:
                st = (item.get("params") or {}).get("style")
                if isinstance(st, str) and st not in out:
                    out.append(st)
    return out


def _kept_pick(cat: Catalog, item: dict) -> dict:
    """A valid pick as stored: tool and params, plus its story-beat purpose when the tool is an accent."""
    out = {"tool": item["tool"], "params": dict(item.get("params") or {})}
    if cat.is_accent(item["tool"]) and item.get("purpose") in cat.purposes:
        out["purpose"] = item["purpose"]
    return out


def clean_slot_edit(cat: Catalog, edit: dict | None, ctx: SlotCtx, goal: str,
                    claim_terms: list[str]) -> tuple[dict | None, list[str]]:
    """Keep the valid picks of a slot's edit block; return (kept block, dropped descriptions)."""
    if edit is None:
        return None, []
    dropped: list[str] = []
    kept: list[dict] = []
    for item in (edit.get("treatments") or []):
        trial = {"treatments": [*kept, item]}
        if validate_slot_edit(cat, trial, ctx, goal, claim_terms):
            dropped.append(f"slot {ctx.number}: {item.get('tool') if isinstance(item, dict) else item}")
        else:
            kept.append(_kept_pick(cat, item))
    t_out = edit.get("transition_out")
    if t_out is not None and validate_slot_edit(cat, {"transition_out": t_out}, ctx, goal, claim_terms):
        dropped.append(f"slot {ctx.number}: transition {t_out.get('tool') if isinstance(t_out, dict) else t_out}")
        t_out = None
    elif t_out is not None:
        t_out = _kept_pick(cat, t_out)
    out = {"treatments": kept, "transition_out": t_out}
    if edit.get("rationale"):
        out["rationale"] = str(edit["rationale"]).strip()
    return out, dropped


def enforce_per_video(cat: Catalog, edits: list[dict | None]) -> list[str]:
    """Drop picks beyond max_per_video, keeping the earliest ones (the hook first); one headline style per video
    (the first slot's style wins, typography stays consistent)."""
    counts: dict[str, int] = {}
    dropped: list[str] = []
    styles = headline_styles(edits)
    if len(styles) > 1:
        for e in edits:
            for item in (e or {}).get("treatments") or []:
                if item.get("tool") == HEADLINE and (item.get("params") or {}).get("style") not in (None, styles[0]):
                    item["params"] = {**item["params"], "style": styles[0]}
        dropped.append(f"headline styles {styles[1:]} replaced by {styles[0]} (one style per video)")
    for i, e in enumerate(edits):
        if not e:
            continue
        keep = []
        for item in e.get("treatments") or []:
            n = counts.get(item["tool"], 0) + 1
            if n > int(cat.tools[item["tool"]].get("max_per_video", 99)):
                dropped.append(f"slot {i + 1}: {item['tool']} (over the per-video limit)")
                continue
            counts[item["tool"]] = n
            keep.append(item)
        e["treatments"] = keep
        t = e.get("transition_out")
        if t:
            n = counts.get(t["tool"], 0) + 1
            if n > int(cat.tools[t["tool"]].get("max_per_video", 99)):
                dropped.append(f"slot {i + 1}: transition {t['tool']} (over the per-video limit)")
                e["transition_out"] = None
            else:
                counts[t["tool"]] = n
    return dropped
