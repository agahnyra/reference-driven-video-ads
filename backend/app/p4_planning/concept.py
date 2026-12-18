"""Concept stage of DFD 4.0: the model picks the video's direction from options that code built for the brief's goal.

Before the clips are chosen, the model picks the pacing variant, edit profile, single message and hook approach
(F3x-3 design §3.1), plus the concept (templates.json concepts whose clip needs the library meets) and its hook
angle (selection.json hook_angles).

Code makes the options (templates.json goal structures, edit_tools.json profiles, hook types seen among the hook
candidates of the library); the model only chooses among them and explains why. Validation errors
go back to the model at most twice (T3.5); if the model still fails, code falls back to the goal's defaults.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from jsonschema import Draft202012Validator

from app.core.llm.base import LLMProvider, TextPart
from app.core.rules import Settings, load_settings
from app.p4_planning import template as tpl
from app.p4_planning.rules import part_key, place_matcher, role_filter_ok
from app.p4_planning.selection import ClipInfo
from app.p4_planning.treatments import Catalog, profile_for

TASK = "plan_concept"
NO_CONCEPT = "none"  # requested at plan creation: the plain goal structure, no concept is offered


@dataclass
class ConceptOptions:
    goal: str
    target_sec: float
    pacing: dict[str, dict] = field(default_factory=dict)  # variant -> {label, slots, mean_shot_sec}
    profiles: dict[str, str] = field(default_factory=dict)  # edit profile -> label
    hook_types: dict[str, int] = field(default_factory=dict)  # hook type -> eligible hook clips showing it
    product_parts: list[tuple[str, int]] = field(default_factory=list)
    default_pacing: str | None = None
    default_profile: str | None = None
    arc: str = ""
    profile_locked: str | None = None  # template from an approved reference profile: pacing is not chosen
    user_pacing: str | None = None  # chosen by the user at plan creation: the model does not choose it
    user_profile: str | None = None
    concepts: dict[str, dict] = field(default_factory=dict)  # offered concept -> {label, angles, beats, ...}
    not_offered: dict[str, str] = field(default_factory=dict)  # concept of the goal -> why code did not offer it
    user_concept: str | None = None
    user_angle: str | None = None

    def as_dict(self) -> dict:
        return {"goal": self.goal, "pacing": self.pacing, "profiles": self.profiles, "hook_types": self.hook_types,
                "product_parts": self.product_parts, "default_pacing": self.default_pacing,
                "default_profile": self.default_profile, "profile_locked": self.profile_locked,
                "user_pacing": self.user_pacing, "user_profile": self.user_profile,
                "concepts": {k: {"label": v["label"], "angles": v["angles"], "fit": v["fit"],
                                 **({"pacing": v["pacing"]} if v.get("pacing") else {})}
                             for k, v in self.concepts.items()},
                "concepts_not_offered": self.not_offered, "user_concept": self.user_concept,
                "user_angle": self.user_angle}

    @property
    def ask_pacing(self) -> bool:
        return bool(self.pacing) and not self.user_pacing

    @property
    def ask_profile(self) -> bool:
        return bool(self.profiles) and not self.user_profile

    @property
    def ask_concept(self) -> bool:
        return bool(self.concepts) and not self.user_concept

    @property
    def ask_angle(self) -> bool:
        return bool(self.concepts) and not self.user_angle

    @property
    def default_concept(self) -> str | None:
        return self.user_concept or next(iter(self.concepts), None)


def concept_fit(cdef: dict, clips: list[ClipInfo], min_rs: float, has_voiceover: bool) -> tuple[dict, str | None]:
    """What the library offers for a concept's needs (templates.json concepts needs) and why it falls short.

    Role clips count only clips that meet the role's filter (observed hook types, speech); the measured still share
    is left to the candidate lists. min_speech_clips counts analysis L5 speech clips, min_pairs counts before/after
    pairs of the same footage, and parts_roles names the roles whose product parts count."""
    needs = cdef.get("needs") or {}
    filters = cdef.get("role_filters") or {}
    fit: dict = {}
    why = []

    def eligible(c: ClipInfo, role: str) -> bool:
        return c.role_scores.get(role, 0.0) >= min_rs and role_filter_ok(filters.get(role), c.hook_yes, c.speech)
    if needs.get("hook_types"):
        want = set(needs["hook_types"])
        n = sum(1 for c in clips if c.role_scores.get("hook", 0.0) >= min_rs and want & set(c.hook_yes))
        fit["hook_clips"] = n
        if n < needs.get("min_hook_clips", 1):
            why.append(f"{n} hook candidate(s) show {sorted(want)} (needs {needs.get('min_hook_clips', 1)})")
    for role, k in (needs.get("min_role_clips") or {}).items():
        n = sum(1 for c in clips if eligible(c, role))
        fit[f"{role}_clips"] = n
        if n < k:
            why.append(f"{n} {role} candidate(s)" + (" that fit its filter" if role in filters else "")
                       + f" (needs {k})")
    if needs.get("min_speech_clips"):
        n = sum(1 for c in clips if c.speech and any(eligible(c, r) for r in cdef["role_sequence"]))
        fit["speech_clips"] = n
        if n < needs["min_speech_clips"]:
            why.append(f"{n} speech clip(s) (needs {needs['min_speech_clips']}; analysis L5 marks them)")
    ba = (cdef.get("pairs") or {}).get("before_after")
    if needs.get("min_pairs") and ba:
        befores = [c for c in clips if eligible(c, ba["before"])]
        afters = [c for c in clips if eligible(c, ba["after"])]
        same_place = place_matcher()
        n = sum(1 for b in befores for a in afters
                if a.media_id == b.media_id and a.clip_id != b.clip_id and a.start >= b.start + ba["min_gap_sec"]
                and same_place(b.tags, a.tags))
        fit["before_after_pairs"] = n
        if n < needs["min_pairs"]:
            why.append(f"{n} before/after pair(s) of the same footage (needs {needs['min_pairs']})")
    if needs.get("min_product_parts"):
        roles = needs.get("parts_roles") or [r for r in cdef["role_sequence"] if r not in ("hook", "closing")]
        parts = {part_key(c.tags) for c in clips
                 if part_key(c.tags) and any(c.role_scores.get(r, 0.0) >= min_rs for r in roles)}
        fit["product_parts"] = len(parts)
        if len(parts) < needs["min_product_parts"]:
            why.append(f"{len(parts)} distinct product parts (needs {needs['min_product_parts']})")
    if cdef.get("requires_voiceover") and not has_voiceover:
        why.append("needs a voiceover and the brief has none")
    return fit, "; ".join(why) or None


def offered_concepts(goal: str, clips: list[ClipInfo], min_rs: float, has_voiceover: bool,
                     tcfg: Settings | None = None) -> tuple[dict[str, dict], dict[str, str]]:
    """The concepts made for the goal whose needs the library meets (in templates.json order), and the others
    of the goal with the reason."""
    tcfg = tcfg or load_settings("templates")
    offered, not_offered = {}, {}
    for k, cd in (tcfg.get("concepts") if "concepts" in tcfg.items else {}).items():
        if goal not in cd["goals"]:
            continue
        fit, why = concept_fit(cd, clips, min_rs, has_voiceover)
        if why:
            not_offered[k] = why
            continue
        offered[k] = offer_entry(cd, fit)
    return offered, not_offered


def offer_entry(cd: dict, fit: dict) -> dict:
    """One offered concept as the concept stage shows it, with its own pacing variants if it has any."""
    return {"label": cd["label"], "angles": list(cd["hook_angles"]), "fit": fit,
            "beats": [f"{r}: {(cd['beats'].get(r) or {}).get('beat', r)}" for r in cd["role_sequence"]],
            "pacing": tpl.concept_pacing(cd)}


def inventory(clips: list[ClipInfo], min_rs: float, has_voiceover: bool = True,
              tcfg: Settings | None = None) -> dict[str, dict]:
    """Library inventory: for every concept (whatever the goal) its goals, whether the library meets its needs, the
    counts and the reason it falls short (concept_fit). Measured filters are not counted, so it is optimistic."""
    tcfg = tcfg or load_settings("templates")
    out = {}
    for k, cd in (tcfg.get("concepts") if "concepts" in tcfg.items else {}).items():
        fit, why = concept_fit(cd, clips, min_rs, has_voiceover)
        out[k] = {"label": cd["label"], "goals": list(cd["goals"]), "supported": why is None, "fit": fit,
                  "why_not": why, "pacing": tpl.concept_pacing(cd)}
    return out


def build_options(goal: str, target_sec: float, clips: list[ClipInfo], cat: Catalog | None,
                  tcfg: Settings | None = None, scfg: Settings | None = None,
                  profile_locked: str | None = None, requested: dict | None = None,
                  has_voiceover: bool = False, content_types: list[str] | None = None) -> ConceptOptions:
    """Code options for the concept stage. ``requested`` = the user's choices at plan creation (pacing,
    edit_profile, concept, hook_angle); a valid choice is fixed and recorded, the model then chooses only the rest.
    A requested concept is used even when code would not offer it (the reason stays in concepts_not_offered)."""
    tcfg = tcfg or load_settings("templates")
    scfg = scfg or load_settings("selection")
    g = tpl.goal_structure(goal, tcfg) or {}
    o = ConceptOptions(goal=goal, target_sec=float(target_sec), arc=g.get("arc", ""), profile_locked=profile_locked)
    if not profile_locked:
        variants = tcfg.get("pacing_variants") if "pacing_variants" in tcfg.items else {}
        for p in tpl.pacing_options(goal, tcfg):
            t = tpl.from_goal(goal, p, target_sec, tcfg)
            o.pacing[p] = {"label": variants[p]["label"], "slots": len(t.slots),
                           "mean_shot_sec": round(target_sec / len(t.slots), 2)}
        o.default_pacing = next(iter(o.pacing), None)
    if cat is not None:
        o.profiles = offered_profiles(cat, scfg)
        o.default_profile = profile_for(cat, goal, content_types)
    req = requested or {}
    if req.get("pacing") in o.pacing:
        o.user_pacing = o.default_pacing = req["pacing"]
    if req.get("edit_profile") in o.profiles:
        o.user_profile = o.default_profile = req["edit_profile"]
    min_rs = scfg.get("candidates")["min_role_score"]
    if req.get("concept") == NO_CONCEPT:
        o.not_offered = {"*": "the user asked for the plain goal structure (concept none)"}
    elif not profile_locked:  # an approved reference profile fixes the role order: no concept
        o.concepts, o.not_offered = offered_concepts(goal, clips, min_rs, has_voiceover, tcfg)
        rc = req.get("concept")
        cd = tpl.concept_def(rc, tcfg) if rc else None
        if cd is not None and goal in cd["goals"]:
            if rc not in o.concepts:
                fit, _ = concept_fit(cd, clips, min_rs, has_voiceover)
                o.concepts = {rc: offer_entry(cd, fit), **o.concepts}
            o.user_concept = rc
            if req.get("hook_angle") in cd["hook_angles"]:
                o.user_angle = req["hook_angle"]
    hooks = [c for c in clips if c.role_scores.get("hook", 0.0) >= min_rs]
    counts = Counter(h for c in hooks for h in c.hook_yes)
    preferred = g.get("hook_types") or []
    o.hook_types = {h: counts[h] for h in sorted(counts, key=lambda h: (h not in preferred, -counts[h], h))}
    parts = Counter((c.tags or {}).get("product_part") for c in clips if (c.tags or {}).get("product_part"))
    o.product_parts = parts.most_common(int(scfg.get("concept")["product_parts_shown"]))
    return o


def offered_profiles(cat: Catalog, scfg: Settings | None = None) -> dict[str, str]:
    """Edit profiles the model and the user may choose (selection.json concept.profiles_not_offered are skipped)."""
    scfg = scfg or load_settings("selection")
    skip = set(scfg.get("concept").get("profiles_not_offered", []))
    return {k: v.get("label", k) for k, v in cat.profiles.items() if k not in skip}


def schema(o: ConceptOptions) -> dict:
    props: dict = {
        "message": {"type": "string"},
        "hook_approach": {"type": "string"},
        "arc": {"type": "string"},
        "rationale": {"type": "string"},
    }
    req = ["message", "hook_approach", "arc", "rationale"]
    if o.ask_concept:
        props["concept"] = {"type": "string"}
        req.append("concept")
    if o.ask_angle:
        props["hook_angle"] = {"type": "string"}
        req.append("hook_angle")
    if o.ask_pacing:
        props["pacing"] = {"type": "string"}
        req.append("pacing")
    if o.ask_profile:
        props["edit_profile"] = {"type": "string"}
        req.append("edit_profile")
    return {"type": "object", "additionalProperties": False, "required": req, "properties": props}


def build_prompt(o: ConceptOptions, brief: dict) -> str:
    lines = [
        f"Product: {brief['product_name']} · Brand: {brief['brand_name']} · Category: {brief['category']}",
        f"Category terms: {json.dumps(brief.get('term_mapping') or {}, ensure_ascii=False)}",
        f"Campaign goal: {o.goal} · Channel: {brief['channel']} · Target length: {o.target_sec:g} s",
        f"Call to action (added by code at the end): {brief.get('cta_text') or '(none)'}",
        f"Goal arc (code template): {o.arc or '(none)'}",
        "",
    ]
    if o.profile_locked:
        lines.append(f"Pacing: fixed by the approved reference profile {o.profile_locked} (do not choose).")
    elif o.user_pacing:
        v = o.pacing[o.user_pacing]
        lines.append(f"Pacing: {o.user_pacing} ({v['label']} → {v['slots']} slots, mean shot {v['mean_shot_sec']} s), "
                     "fixed by the user (do not choose).")
    else:
        lines.append("Pacing variants (choose one; code turns it into slots):")
        lines += [f"- {k}: {v['label']} → {v['slots']} slots, mean shot {v['mean_shot_sec']} s"
                  + (" (goal default)" if k == o.default_pacing else "") for k, v in o.pacing.items()]
    if o.user_profile:
        lines.append(f"\nEdit profile: {o.user_profile} ({o.profiles[o.user_profile]}), fixed by the user "
                     "(do not choose).")
    elif o.profiles:
        lines.append("\nEdit profiles (choose one; the code recipe of looks, transitions and effects):")
        lines += [f"- {k}: {v}" + (" (goal default)" if k == o.default_profile else "") for k, v in o.profiles.items()]
    lines += concept_prompt(o)
    lines.append("\nHook types seen in the library's hook candidates (clips showing it; goal-preferred first):")
    lines += [f"- {k}: {n}" for k, n in o.hook_types.items()] or ["- (none)"]
    lines.append("- any: no specific hook type")
    lines.append("\nMost frequent product parts in the library (clips):")
    lines += [f"- {p}: {n}" for p, n in o.product_parts] or ["- (none)"]
    return "\n".join(lines)


def concept_prompt(o: ConceptOptions) -> list[str]:
    """Prompt lines for the offered concepts with their beats and hook angles (selection.json hook_angles)."""
    if not o.concepts:
        return []
    sel = load_settings("selection")
    angles = sel.get("hook_angles")["angles"] if "hook_angles" in sel.items else {}
    lines = []
    if o.user_concept:
        c = o.concepts[o.user_concept]
        lines.append(f"\nConcept: {o.user_concept} ({c['label']}; beats {' → '.join(c['beats'])}), fixed by the user "
                     "(do not choose).")
    else:
        lines.append("\nConcepts (choose one; code builds the slots from its role order and beats):")
        lines += [f"- {k}: {v['label']} · beats {' → '.join(v['beats'])} · hook angles {', '.join(v['angles'])} · "
                  f"library: {', '.join(f'{a} {b}' for a, b in v['fit'].items()) or 'no special needs'}"
                  + (f" · its own pacing: {', '.join(v['pacing'])} (code uses it whatever pacing you choose)"
                     if v.get("pacing") else "")
                  for k, v in o.concepts.items()]
    if o.user_angle:
        lines.append(f"Hook angle: {o.user_angle} ({angles.get(o.user_angle, {}).get('label', '')}), fixed by the user "
                     "(do not choose).")
    else:
        used = [a for k, v in o.concepts.items() if not o.user_concept or k == o.user_concept for a in v["angles"]]
        lines.append("Hook angles (choose one of the chosen concept's angles; the hook headline must take this form):")
        lines += [f"- {a}: {angles[a]['label']} ({angles[a]['hint']})" for a in dict.fromkeys(used) if a in angles]
    return lines


def validate(ans: dict, o: ConceptOptions, max_words: int) -> list[str]:
    errs = [f"schema: {e.message}" for e in Draft202012Validator(schema(o)).iter_errors(ans)]
    if errs:
        return errs
    if o.ask_pacing and ans["pacing"] not in o.pacing:
        errs.append(f"pacing '{ans['pacing']}' is not one of {list(o.pacing)}")
    if o.ask_profile and ans["edit_profile"] not in o.profiles:
        errs.append(f"edit_profile '{ans['edit_profile']}' is not one of {list(o.profiles)}")
    concept = o.user_concept or ans.get("concept")
    if o.ask_concept and concept not in o.concepts:
        errs.append(f"concept '{concept}' is not one of {list(o.concepts)}")
    elif o.ask_angle and ans.get("hook_angle") not in o.concepts[concept]["angles"]:
        errs.append(f"hook_angle '{ans.get('hook_angle')}' is not one of {o.concepts[concept]['angles']} (the "
                    f"angles of concept '{concept}')")
    if ans["hook_approach"] != "any" and ans["hook_approach"] not in o.hook_types:
        errs.append(f"hook_approach '{ans['hook_approach']}' is not one of {[*o.hook_types, 'any']}")
    if not ans["message"].strip() or len(ans["message"].split()) > max_words:
        errs.append(f"message must be one sentence of at most {max_words} words")
    if not ans["rationale"].strip():
        errs.append("rationale is empty")
    return errs


@dataclass
class ConceptResult:
    pacing: str | None
    edit_profile: str | None
    message: str | None
    hook_approach: str | None
    arc: str | None
    rationale: str | None
    rounds: int
    fallback: bool
    errors: list[str]
    logs: list[str]
    model_version: str | None
    options: dict
    concept: str | None = None
    hook_angle: str | None = None

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("pacing", "edit_profile", "message", "hook_approach", "arc",
                                              "rationale", "rounds", "fallback", "errors", "logs",
                                              "model_version", "options", "concept", "hook_angle")}


def defaults(o: ConceptOptions, errs: list[str], logs: list[str], rounds: int) -> ConceptResult:
    concept = o.default_concept
    angle = o.user_angle or (o.concepts[concept]["angles"][0] if concept else None)
    return ConceptResult(o.default_pacing, o.default_profile, None, None, None, None, rounds, True, errs, logs, None,
                         o.as_dict(), concept, angle)


def choose(provider: LLMProvider, instruction: str, o: ConceptOptions, brief: dict, max_tokens: int,
           rounds: int, context: Callable[[str], str] | None = None) -> ConceptResult:
    """One concept call with up to ``rounds`` corrections; the goal defaults when the answer stays invalid.
    ``context`` appends the brief context block to the prompt; None leaves the prompt unchanged."""
    max_words = int(load_settings("selection").get("concept")["message_max_words"])
    prompt = build_prompt(o, brief)
    parts = [TextPart(context(prompt) if context else prompt)]
    history: list[tuple[str, str]] = []
    logs: list[str] = []
    errs: list[str] = []
    for attempt in range(rounds + 1):
        res = provider.complete_json(system=instruction, parts=parts, schema=schema(o), max_tokens=max_tokens,
                                     task=TASK, history=history)  # LLMError: the caller tries the fallback model
        if res.log_path:
            logs.append(res.log_path)
        errs = validate(res.data, o, max_words)
        if not errs:
            a = res.data
            concept = o.user_concept or a.get("concept")
            return ConceptResult(o.user_pacing or a.get("pacing", o.default_pacing),
                                 o.user_profile or a.get("edit_profile", o.default_profile),
                                 a["message"].strip(), a["hook_approach"], a["arc"].strip(), a["rationale"].strip(),
                                 attempt, False, [], logs, res.model_version, o.as_dict(), concept,
                                 (o.user_angle or a.get("hook_angle")) if concept else None)
        history.append((res.raw_text, "Your answer has errors. Fix them and return the complete JSON again.\n"
                        + "\n".join(f"- {e}" for e in errs)))
    return defaults(o, errs, logs, rounds)
