"""Fresh edit decisions for a replaced clip (UC11).

A model edit is written for one clip (``SLOT.edit.for_clip``). When the editor replaces the clip, the old decisions
no longer fit the picture; simply clearing them makes the slot fall back to the profile recipe and lose its
accents. This module asks the planning model for the edit decisions of that one slot again, for the new clip and
its neighbours as they stand, with the same catalog options and checks as the selection call. The model picks
among code-filtered options and code validates; errors go back at most twice (T3.5). What is still
invalid after the rounds is dropped (``clean_slot_edit``), as in the selection call; a result that breaks a
per-video limit is not stored. The call uses the plan_selection provider and model of llm.json
The system text is plan_slot_edit.md plus the "Edit decisions" section of plan_selection.md, so both
calls follow one set of edit rules; both versions are recorded on the stored edit (R8).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from jsonschema import Draft202012Validator
from sqlalchemy.orm import Session

from app.core.llm.base import LLMProvider, TextPart
from app.core.llm.registry import get_provider, task_config
from app.core.rules import load_instruction, load_settings
from app.models import Brief, Plan, Slot
from app.p4_planning.editing import label_text, measurer
from app.p4_planning.selection import _label_cfg, _pick_schema, accent_budget_line, beats_at, screen_label
from app.p4_planning.treatments import (
    BOUNDARY,
    SLOT,
    Catalog,
    SlotCtx,
    clean_slot_edit,
    describe_tools,
    headline_styles,
    load_catalog,
    per_video_errors,
    tools_for,
    validate_slot_edit,
)

log = logging.getLogger(__name__)

TASK = "plan_slot_edit"
PROVIDER_TASK = "plan_selection"
RULES_SECTION = "## Edit decisions"


def rules_section(selection_text: str) -> str:
    """The "Edit decisions" section of plan_selection.md (up to the next ``## `` heading)."""
    i = selection_text.find(RULES_SECTION)
    if i < 0:
        return ""
    j = selection_text.find("\n## ", i + len(RULES_SECTION))
    return selection_text[i:j if j >= 0 else None].strip()


def system_text() -> tuple[str, dict]:
    own, sel = load_instruction(TASK), load_instruction(PROVIDER_TASK)
    return own.text + "\n\n" + rules_section(sel.text), {TASK: own.version, PROVIDER_TASK: sel.version}


def schema(cat: Catalog, role: str, goal: str, last: bool) -> dict:
    t_out = {"type": "null"} if last else {
        "anyOf": [*_pick_schema(cat, tools_for(cat, BOUNDARY, None, goal)).get("anyOf", []), {"type": "null"}]}
    picks = _pick_schema(cat, tools_for(cat, SLOT, role, goal))
    return {"type": "object", "additionalProperties": False, "required": ["treatments", "transition_out", "rationale"],
            "properties": {"treatments": {"type": "array", "items": picks}, "transition_out": t_out,
                           "rationale": {"type": "string"}}}


def edit_summary(e: dict | None) -> str:
    """One prompt phrase for a slot's edit decisions as they stand (None: the profile recipe fills it at render)."""
    if e is None:
        return "no decision (the profile's recipe)"
    tr = ", ".join(t["tool"] + (f" ({t['purpose']})" if t.get("purpose") else "")
                   for t in e.get("treatments") or [] if isinstance(t, dict) and t.get("tool")) or "clean"
    t = e.get("transition_out")
    out = (t.get("tool") + (f" ({t['purpose']})" if t.get("purpose") else "")) if isinstance(t, dict) else "cut"
    return f"treatments: {tr} · transition after it: {out}"


def used_limits(cat: Catalog, others: list[dict | None]) -> list[str]:
    """What the other slots already use of the tools with a per-video limit."""
    counts: dict[str, int] = {}
    for e in others:
        for item in [*((e or {}).get("treatments") or []), (e or {}).get("transition_out")]:
            if isinstance(item, dict) and isinstance(item.get("tool"), str):
                counts[item["tool"]] = counts.get(item["tool"], 0) + 1
    return [f"{k}: {n} of {cat.tools[k]['max_per_video']} used" for k, n in sorted(counts.items())
            if k in cat.tools and "max_per_video" in cat.tools[k]]


@dataclass
class SlotView:
    number: int
    role: str
    length: float
    clip_id: int
    shows: str
    text: str | None
    edit: dict | None


def build_prompt(brief: dict, concept: dict, profile: str | None, cat: Catalog, goal: str, views: list[SlotView],
                 k: int, clip_line: str, spos: list[str], bpos: list[str], others: list[dict | None]) -> str:
    me = views[k]
    beats = (((concept.get("definition") or {}).get("beats") or {}).get(me.role) or {})
    lines = [f"Product: {brief['product_name']} · Brand: {brief['brand_name']} · Campaign goal: {goal}",
             f"Concept: {concept.get('concept') or '(none)'} · hook angle: {concept.get('hook_angle') or '-'} · "
             f"one message: {concept.get('message') or '-'}",
             f"Edit profile: {profile or '(none)'}"]
    if budget := accent_budget_line(goal) if cat.accents else None:
        lines.append(budget)
    lines += ["", "Storyboard (only THIS SLOT is yours; the others stay as they are):"]
    for v in views:
        mark = "THIS SLOT · " if v.number == me.number else ""
        lines.append(f"- {mark}slot {v.number} · {v.role} · {v.length:.2f} s · clip {v.clip_id} · on-screen text: "
                     f"{v.text or '-'} · " + ("(new clip, below)" if mark else
                                               f"{edit_summary(v.edit)} · shows: {v.shows}"))
    lines += ["", f"THIS SLOT: slot {me.number} · role {me.role} · {me.length:.2f} s"
              + (" · the last slot: transition_out must be null" if k == len(views) - 1 else ""),
              f"  new clip: {clip_line}",
              f"  story position: {spos[k]} (beats: {', '.join(beats_at(cat, spos[k])) or 'none'})"
              + (f" · cut after it: {bpos[k]} (beats: {', '.join(beats_at(cat, bpos[k])) or 'none'})"
                 if k < len(bpos) else "")]
    if beats:
        lines.append(f"  concept beat of this role: {beats.get('beat', me.role)} · suggested devices: "
                     f"{', '.join(beats.get('tools') or []) or 'none'}")
    if k > 0:
        lines.append(f"  the cut into this slot (slot {k}'s transition): {edit_summary(views[k - 1].edit)}")
    styles = headline_styles(others)
    lines.append(f"  headline: {'allowed (the slot has on-screen text)' if me.text else 'not allowed (no text)'}"
                 + (f"; use the style {styles[0]}" if styles else ""))
    used = used_limits(cat, others)
    lines.append(f"  per-video limits already used by the other slots: {'; '.join(used) or 'none'}")
    lines += ["", "Treatments allowed for this slot:"]
    lines += describe_tools(cat, tools_for(cat, SLOT, me.role, goal))
    if k < len(views) - 1:
        lines.append("Transitions (the cut after this slot):")
        lines += describe_tools(cat, tools_for(cat, BOUNDARY, None, goal))
    lines.append(f"At most {cat.max_per_slot} counted treatments in this slot.")
    return "\n".join(lines)


def validate(answer: dict, sch: dict, cat: Catalog, ctx: SlotCtx, goal: str, terms: list[str],
             others: list[dict | None]) -> list[str]:
    errs = [f"schema: {e.message}" for e in Draft202012Validator(sch).iter_errors(answer)]
    if errs:
        return errs
    errs = validate_slot_edit(cat, answer, ctx, goal, terms) + per_video_errors(cat, [*others, answer])
    if not answer["rationale"].strip():
        errs.append("rationale is empty")
    return errs


@dataclass
class Suggestion:
    edit: dict | None  # the stored edit block, None when nothing valid is left
    errors: list[str]  # what was still wrong after the rounds (dropped picks or a per-video limit)
    rounds: int
    logs: list[str] = field(default_factory=list)
    model_version: str | None = None


def ask(provider: LLMProvider, system: str, prompt: str, sch: dict, cat: Catalog, ctx: SlotCtx, goal: str,
        terms: list[str], others: list[dict | None], rounds: int, max_tokens: int) -> Suggestion:
    history: list[tuple[str, str]] = []
    logs: list[str] = []
    for attempt in range(rounds + 1):
        res = provider.complete_json(system=system, parts=[TextPart(prompt)], schema=sch, max_tokens=max_tokens,
                                     task=TASK, history=history)
        if res.log_path:
            logs.append(res.log_path)
        errs = validate(res.data, sch, cat, ctx, goal, terms, others)
        if not errs:  # stored as the selection call stores a pick (tool, params, an accent's purpose)
            return Suggestion(clean_slot_edit(cat, res.data, ctx, goal, terms)[0], [], attempt, logs,
                              res.model_version)
        if attempt == rounds:
            if any(e.startswith("schema:") for e in errs):
                return Suggestion(None, errs, attempt, logs, res.model_version)
            kept, dropped = clean_slot_edit(cat, res.data, ctx, goal, terms)
            left = per_video_errors(cat, [*others, kept])
            return Suggestion(None if left else kept, dropped + left, attempt, logs, res.model_version)
        history.append((res.raw_text, "Fix these errors and return the complete JSON again:\n"
                        + "\n".join(f"- {e}" for e in errs)))
    raise AssertionError("unreachable")  # pragma: no cover


def _tool_names(e: dict | None) -> list[str]:
    out = [t["tool"] for t in (e or {}).get("treatments") or [] if isinstance(t, dict) and t.get("tool")]
    t = (e or {}).get("transition_out")
    return out + ([f"transition {t['tool']}"] if isinstance(t, dict) and t.get("tool") else [])


def dropped_tools(before: dict | None, after: dict | None, reason: str) -> list[dict]:
    """Every tool of the old decisions that the new ones do not keep, with its reason (G5)."""
    left = _tool_names(after)
    out = []
    for n in _tool_names(before):
        if n in left:
            left.remove(n)
        else:
            out.append({"tool": n, "reason": reason})
    return out


CLIP_TEXT_PARAMS = ("label",)  # freeze / callout labels name what the old picture showed


def retarget(cat: Catalog, edit: dict, old_clip: int | None, new_clip: int, new_direction: str | None
             ) -> tuple[dict, list[dict]]:
    """Move the old decisions to the new clip in code; the G5 fallback when the model call failed.

    Moments are moment types (start, evidence, middle, end, beat) that the render module finds on the slot's own
    clip, so they carry over. A label names the old picture and is dropped. A whip takes the new clip's tagged
    direction when it is one of the whip's values, else its default. Every change has a reason (R8)."""
    notes: list[dict] = []
    picks = []
    for t in edit.get("treatments") or []:
        if not isinstance(t, dict) or not t.get("tool"):
            continue
        params = dict(t.get("params") or {})
        for p in CLIP_TEXT_PARAMS:
            if p in params:
                notes.append({"tool": t["tool"], "param": p, "reason": f"the {p} '{params.pop(p)}' named what clip "
                                                                       f"{old_clip} showed"})
        picks.append({**t, "params": params})
    t_out = edit.get("transition_out")
    if isinstance(t_out, dict) and t_out.get("tool") == "whip":
        params = dict(t_out.get("params") or {})
        allowed = (((cat.tools.get("whip") or {}).get("params") or {}).get("direction") or {}).get("values") or []
        if new_direction in allowed and params.get("direction") != new_direction:
            notes.append({"tool": "transition whip", "param": "direction",
                          "reason": f"clip {new_clip} moves {new_direction}"})
            params["direction"] = new_direction
        elif new_direction not in allowed and "direction" in params:
            notes.append({"tool": "transition whip", "param": "direction",
                          "reason": f"clip {new_clip} has no whip direction tagged; the default applies"})
            params.pop("direction")
        t_out = {**t_out, "params": params}
    kept = ", ".join(_tool_names({"treatments": picks, "transition_out": t_out})) or "a clean slot"
    out = {"treatments": picks, "transition_out": t_out, "source": "code", "for_clip": new_clip,
           "retargeted_from": old_clip, "catalog_version": cat.version,
           "rationale": f"Code moved the decisions written for clip {old_clip} to clip {new_clip} ({kept}); their "
                        "moments are found on this clip at render."}
    return out, notes


def suggest(db: Session, plan: Plan, slot: Slot) -> tuple[dict | None, dict]:
    """The model's edit decisions for ``slot`` and its current clip, and a trace note for the change log (R8).
    (None, note) when the plan has no edit decisions, no catalog is installed or nothing valid came back."""
    from app.p4_planning import service as svc

    meta = plan.plan_meta or {}
    cat = load_catalog()
    if cat is None or "edit" not in meta:
        return None, {"status": "skipped", "reason": "the plan has no edit decisions (F3x-3 catalog)"}
    brief = db.get(Brief, plan.brief_id)
    rows = svc.plan_slots(db, plan)
    k = next(i for i, (_, s) in enumerate(rows) if s.slot_id == slot.slot_id)
    infos = {c.clip_id: c for c in svc.library_clips(db, brief.project_id)}
    views = []
    for i, (seq, s) in enumerate(rows):
        c = infos.get(s.clip_id)
        views.append(SlotView(i + 1, seq.role, round(s.out_point - s.in_point, 3), s.clip_id,
                              c.description if c else "", s.on_screen_text, s.edit))
    c = infos.get(slot.clip_id)
    if c is None:
        return None, {"status": "skipped", "reason": f"clip {slot.clip_id} is not an included library clip"}
    role = rows[k][0].role
    meas = measurer(db, brief.project_id)(c.clip_id, slot.in_point, slot.out_point)
    t = c.tags
    clip_line = (f"clip_id {c.clip_id} · scale {t.get('scale')} · camera {t.get('camera')} · direction "
                 f"{t.get('direction')} · product part: {t.get('product_part')} · setting: {t.get('setting')} · "
                 f"emotion {c.dominant_emotion} · hook types: {', '.join(c.hook_yes) or 'none'} · window "
                 f"{slot.in_point:.2f}–{slot.out_point:.2f} s · {label_text(meas, _label_cfg(role))}"
                 f"{screen_label(c)} · {c.description}")
    from app.p5_render.edit_tools import positions

    spos, bpos = positions([v.role for v in views])
    others = [v.edit for v in views if v.number != k + 1]
    profile = (meta.get("edit") or {}).get("video", {}).get("profile")
    goal = brief.goal
    terms = list(load_settings("selection").get("claim_terms"))
    ctx = SlotCtx(k + 1, role, bool((slot.on_screen_text or "").strip()), k == len(rows) - 1)
    sch = schema(cat, role, goal, ctx.last)
    prompt = build_prompt({"product_name": brief.product_name, "brand_name": brief.brand_name},
                          meta.get("concept") or {}, profile, cat, goal, views, k, clip_line, spos, bpos, others)
    system, versions = system_text()
    rounds = load_settings("llm").get("max_correction_rounds")
    res, errors = None, []
    for fb in (False, True):
        try:
            res = ask(get_provider(PROVIDER_TASK, fb), system, prompt, sch, cat, ctx, goal, terms, others, rounds,
                      task_config(PROVIDER_TASK, fb).get("max_tokens", 16000))
            break
        except Exception as e:  # noqa: BLE001  (provider, quota, network: the swap itself never fails on it)
            errors.append(f"{type(e).__name__}: {str(e)[:200]}")
            log.warning("plan %s slot %s: edit suggestion failed: %s", plan.plan_id, slot.slot_id, errors[-1])
    note = {"status": "failed", "errors": errors, "instruction": versions}
    if res is None:
        return None, note
    note = {"status": "stored" if res.edit is not None else "failed", "rounds": res.rounds, "errors": res.errors,
            "model_version": res.model_version, "instruction": versions, "llm_logs": res.logs}
    if res.edit is None:
        return None, note
    edit = {"treatments": res.edit.get("treatments") or [], "transition_out": res.edit.get("transition_out"),
            "rationale": str(res.edit.get("rationale") or "").strip(), "source": "model", "for_clip": slot.clip_id,
            "catalog_version": cat.version, "model_version": res.model_version, "task": TASK,
            "instruction": versions}
    return edit, note
