"""Hook variants of DFD 4.0 (PLAN.parent_plan_id, variation_axis = hook): the same body, another hook angle.

Code offers the parent's hook candidates that stay legal next to the body (rules.pair_conflicts; payoff_first keeps
the hook clip, its callback repeats it); the model chooses one and writes the hook headline in the new angle
(plan_hook_variant). Code checks the whole variant (check_plan); errors that concern the hook go back at most twice
(T3.5). The call uses the plan_selection provider and model of llm.json (: model id from settings).
"""
from __future__ import annotations

import copy
import dataclasses
import json
import logging
import traceback

from jsonschema import Draft202012Validator
from sqlalchemy.orm import Session

from app.core.db import SessionLocal
from app.core.llm.base import LLMError, TextPart
from app.core.llm.registry import get_provider, task_config
from app.core.rules import load_instruction, load_settings
from app.models import AudioPlan, Brief, Category, Plan, Project, Sequence, Slot
from app.p4_planning import service as svc
from app.p4_planning import template as tpl
from app.p4_planning.editing import label_text, measurer
from app.p4_planning.rules import (
    PlannedSlot,
    check_plan,
    is_ui_panel,
    pair_conflicts,
    retry_issues,
    weak_window_reasons,
)
from app.p4_planning.selection import (
    ClipInfo,
    Opening,
    as_planned,
    hook_strength,
    in_point_grid,
    opens_like,
    overlay_free,
    overlay_hit,
    still_ok,
    text_limit,
    visible_of,
    window_still,
)

log = logging.getLogger(__name__)
TASK = "plan_hook_variant"
PROVIDER_TASK = "plan_selection"
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["clip_id", "on_screen_text", "rationale"],
          "properties": {"clip_id": {"type": "integer"}, "on_screen_text": {"type": "string"},
                         "rationale": {"type": "string"}}}
COPIED = ("template", "story", "category_terms", "pins", "distinct_setting_words", "pacing", "settings_versions",
          "beat_grid", "concept", "dropped_edits")


def other_angles(meta: dict) -> tuple[dict, list[str]]:
    con = meta.get("concept") or {}
    cd = tpl.concept_def(con.get("concept"))
    if cd is None:
        raise svc.PlanningError("hook variants need a plan built on a concept (F3x-4)")
    return cd, [a for a in cd["hook_angles"] if a != con.get("hook_angle")]


def start_hook_variant(db: Session, parent: Plan, angle: str | None = None) -> Plan:
    meta = parent.plan_meta or {}
    if meta.get("status") != "ready":
        raise svc.PlanningError("the parent plan is not ready")
    if parent.variation_axis:
        raise svc.PlanningError("make hook variants of the base plan, not of a variant")
    _, angles = other_angles(meta)
    angle = angle or (angles[0] if angles else None)
    if angle not in angles:
        raise svc.PlanningError(f"hook_angle must be one of {angles} (the concept's other angles)")
    plan = Plan(brief_id=parent.brief_id, parent_plan_id=parent.plan_id, channel=parent.channel,
                content_type=parent.content_type, status="draft", variation_axis="hook",
                plan_meta={"status": "queued", "timing": {"plan_requested": svc.now_iso()}, "change_log": [],
                           "variant": {"of": parent.plan_id, "axis": "hook", "hook_angle": angle,
                                       "hook_set": svc.hook_set_of(meta)}})
    db.add(plan)
    db.commit()
    return plan


def hook_library(db: Session, project_id: int, cfg) -> list[ClipInfo]:
    """The project's library with motion profiles, as the parent plan was selected from.

    The motion profiles feed selection.json still_window and closing_action; without them the hook window is never
    moved off a still stretch."""
    clips = svc.library_clips(db, project_id)
    svc.add_motion(db, project_id, clips, cfg)
    return clips


def hook_candidates(template: tpl.Template, body: list[PlannedSlot], ids: list[int], by_id: dict[int, ClipInfo],
                    measure, cfg=None, distinct: dict | None = None) -> list[ClipInfo]:
    """The parent's hook candidates that break no error-level pair rule with the body; payoff_first keeps its clip."""
    spec = template.slots[0]
    if any(s.callback_of == 0 for s in template.slots):
        return [by_id[body[0].clip_id]] if body[0].clip_id in by_id else []
    out = []
    for cid in ids:
        c = by_id.get(cid)
        if c is None:
            continue
        ps = as_planned(0, spec, c, measure)
        if not any(pair_conflicts(ps, q, cfg, distinct) for q in body[1:]):
            out.append(c)
    return out


def new_openings(template: tpl.Template, cands: list[ClipInfo], avoid: list[Opening], cfg) -> tuple[list[ClipInfo],
                                                                                                  str | None]:
    """Offer first the hook candidates that do not open like the parent or another plan of its set.

    Implements selection.json hook_variety.variant_new_clip: a hook variant changes the text, voiceover and opening
    shot and keeps the body. When no fresh candidate is left the parent's candidates stay, with a note. payoff_first
    keeps its clip, because the hook is the climax callback, and changes its window instead (payoff_window)."""
    if "hook_variety" not in cfg.items or not cfg.get("hook_variety")["variant_new_clip"] or not avoid:
        return cands, None
    if any(s.callback_of == 0 for s in template.slots):
        return cands, None
    ov = cfg.get("hook_variety")["same_footage_overlap"]
    fresh = [c for c in cands if not any(opens_like(c, o, ov) for o in avoid)]
    if not fresh:
        return cands, ("no other legal hook candidate: the variant may open on the parent's clip or another plan's "
                       "of the set (hook_variety)")
    dropped = [c.clip_id for c in cands if c not in fresh]
    return fresh, (f"not offered, already opening the parent or another plan of the set: clips {dropped} "
                   "(hook_variety)" if dropped else None)


def payoff_window(template: tpl.Template, c: ClipInfo, body: list[PlannedSlot], cfg, measure
                  ) -> tuple[tuple[float, float] | None, str | None]:
    """Pick another window of the callback clip for a payoff_first hook variant (hook_strength.variant_payoff_window).

    The window overlaps neither the parent's opening nor its climax callback window and passes the opening gates
    (ui_overlay, still_window, weak_window with crisp_open_roles, dark_clip, ui_panel). The strongest by
    hook_strength wins; ties go to the one nearest the code's in point. Returns ((in, out) or None, note); None with a
    warning note means no such window exists and the variant keeps the parent's window."""
    if (not any(s.callback_of == 0 for s in template.slots) or "hook_strength" not in cfg.items
            or not cfg.get("hook_strength").get("variant_payoff_window") or measure is None):
        return None, None
    spec, dur = template.slots[0], template.slots[0].duration
    taken = [(body[0].in_point, body[0].out_point)] + [(body[j].in_point, body[j].out_point)
                                                       for j, s in enumerate(template.slots) if s.callback_of == 0]
    ww, ml = cfg.get("weak_window"), cfg.get("measure_labels")
    ui = cfg.get("ui_panel") if "ui_panel" in cfg.items else None
    hs = cfg.get("hook_strength")
    best, best_key = None, None
    default_in = as_planned(0, spec, c, None).in_point
    for rank, x in enumerate(in_point_grid(c, dur, default_in)):
        out = round(min(c.end, x + dur), 3)
        if out - x < dur - 1e-3 or any(a < out - 1e-6 and b > x + 1e-6 for a, b in taken):
            continue
        if not overlay_free(c, x, dur) or not still_ok(c, x, visible_of(spec), cfg):
            continue
        m = measure(c.clip_id, x, out)
        if not m or m.get("luma_med") is None or m["luma_med"] < ml["dark_max"]:
            continue
        if weak_window_reasons(m, ww, still=spec.role not in set(ww["near_still_exempt_roles"]),
                               crisp=spec.role in ww.get("crisp_open_roles", [])):
            continue
        if ui is not None and is_ui_panel(c.tags, m, ui, ml, c.description, overlay=overlay_hit(c, x, out)):
            continue
        key = (-hook_strength(c, x, m, hs)["score"], rank)
        if best_key is None or key < best_key:
            best, best_key = (x, out), key
    wins = ", ".join(f"{a:.2f}-{b:.2f} s" for a, b in taken)
    if best is None:
        log.warning("payoff_first variant: no other gated window of clip %s; keeping the parent's", c.clip_id)
        return None, (f"payoff_first: no window of clip {c.clip_id} that overlaps neither the parent's opening nor "
                      f"its climax ({wins}) passes the opening gates; the variant keeps the parent's window "
                      "(hook_strength.variant_payoff_window)")
    return best, (f"payoff_first: opens on another window of the callback clip {c.clip_id}, {best[0]:.2f}-"
                  f"{best[1]:.2f} s (hook strength {-best_key[0]:.2f}), apart from the parent's opening and climax "
                  f"({wins}) (hook_strength.variant_payoff_window)")


def window_slot(spec, c: ClipInfo, win: tuple[float, float], measure) -> PlannedSlot:
    """The opening slot of ``c`` cut at ``win`` instead of the code's default window."""
    ps = as_planned(0, spec, c, None)
    return dataclasses.replace(ps, in_point=win[0], out_point=win[1],
                               measure=measure(c.clip_id, win[0], win[1]) if measure else None,
                               still_sec=window_still(c, win[0], visible_of(spec)))


def build_prompt(brief: dict, template: tpl.Template, body: list[PlannedSlot], parent_angle: str, angle: str,
                 cands: list[ClipInfo], measure, text_spec: dict | None,
                 window: tuple[float, float] | None = None) -> str:
    sel = load_settings("selection")
    angles = sel.get("hook_angles")["angles"]
    spec = template.slots[0]
    n = text_limit(spec, text_spec, True)
    lines = [
        f"Product: {brief['product_name']} · Brand: {brief['brand_name']} · Category: {brief['category']}",
        f"Category terms: {json.dumps(brief.get('term_mapping') or {}, ensure_ascii=False)}",
        f"Campaign goal: {brief['goal']} · Channel: {brief['channel']} · Target length: {template.target_sec:g} s",
        f"Call to action (added by code in the closing): {brief.get('cta_text') or '(none)'}",
        f"Template source: {template.source}",
        "",
        f"Parent hook (slot 1, {spec.duration:.2f} s): clip {body[0].clip_id} · angle {parent_angle} · headline "
        f"'{body[0].on_screen_text or ''}'",
        f"New hook angle: {angle}: {angles[angle]['label']}; the slot 1 headline must be {angles[angle]['hint']}; "
        "never a definition of the product",
        f"Slot 1 on-screen text: at most {n} characters" if n else "Slot 1 on-screen text: none fits",
        "",
        "The body stays as it is (slots 2 onward; their headlines continue the hook's message):",
    ]
    for s in body[1:]:
        lines.append(f"- slot {s.index + 1} · {s.role}{f' · beat {s.beat}' if s.beat else ''} · clip {s.clip_id} · "
                     f"headline '{s.on_screen_text or ''}'")
    lines += ["", "Hook candidates for slot 1 (choose one):"]
    ml = sel.get("measure_labels")
    for c in cands:
        ps = window_slot(spec, c, window, measure) if window else as_planned(0, spec, c, measure)
        t = c.tags or {}
        lines.append(f"- clip_id {c.clip_id} · role score {c.role_scores.get(spec.score_role, 0.0):.2f} · scale "
                     f"{t.get('scale')} · product part: {t.get('product_part')} · setting: {t.get('setting')} · hook "
                     f"types: {', '.join(c.hook_yes) or 'none'} · {label_text(ps.measure, ml)} · {c.description}"
                     + (f" · opening window {ps.in_point:.2f}-{ps.out_point:.2f} s of the clip: another shot of the "
                        "same payoff than the parent's opening" if window else ""))
    return "\n".join(lines)


def build_hook_variant(db: Session, plan: Plan) -> Plan:
    parent = db.get(Plan, plan.parent_plan_id)
    pmeta = parent.plan_meta or {}
    angle = (plan.plan_meta or {})["variant"]["hook_angle"]
    parent_angle = (pmeta.get("concept") or {}).get("hook_angle")
    brief = db.get(Brief, parent.brief_id)
    project = db.get(Project, brief.project_id)
    category = db.get(Category, project.category_id)
    template = tpl.from_dict(pmeta["template"])
    rows = svc.plan_slots(db, parent)
    cfg = load_settings("selection")
    clips = hook_library(db, project.project_id, cfg)
    by_id = {c.clip_id: c for c in clips}
    measure = measurer(db, project.project_id)
    body = svc.planned_from_db(db, parent)
    distinct = pmeta.get("distinct_setting_words")
    hook_sid = str(rows[0][1].slot_id)
    ids = [c["clip_id"] for c in (pmeta.get("candidates") or {}).get(hook_sid, [])]
    cands = hook_candidates(template, body, ids, by_id, measure, cfg, distinct)
    if not cands:
        raise svc.PlanningError("no hook candidate stays legal next to the body")
    pclip = by_id.get(body[0].clip_id)
    avoid = svc.set_openings(db, project.project_id, svc.hook_set_of(plan.plan_meta), plan.plan_id)
    if pclip is not None and not any(o.plan_id == parent.plan_id for o in avoid):
        avoid.append(Opening(parent.plan_id, pclip.clip_id, pclip.media_id, body[0].in_point, body[0].out_point))
    cands, variety_note = new_openings(template, cands, avoid, cfg)
    payoff = any(s.callback_of == 0 for s in template.slots)
    win, win_note = payoff_window(template, cands[0], body, cfg, measure) if payoff else (None, None)
    if payoff and win is None and win_note:  # (c): keep the parent's window, with the warning
        win = (body[0].in_point, body[0].out_point)
    variety_note = win_note or variety_note
    ctx = svc._brief_ctx(brief, category, parent.channel)
    rc = svc.render_ctx(db, brief, parent)
    ckw = {"end_card": rc["end_card"], "text_spec": rc["text_spec"],
           "concept": {"concept": (pmeta.get("concept") or {}).get("concept"), "hook_angle": angle}}
    prompt = build_prompt(ctx, template, body, parent_angle, angle, cands, measure, rc["text_spec"], win)
    instruction = load_instruction(TASK)
    rounds = load_settings("llm").get("max_correction_rounds")
    cfg_llm = task_config(PROVIDER_TASK)
    provider = get_provider(PROVIDER_TASK)
    history: list[tuple[str, str]] = []
    logs: list[str] = []
    hook_edit = rows[0][1].edit
    res = planned = issues = None
    attempt = 0
    for attempt in range(rounds + 1):
        res = provider.complete_json(system=instruction.text, parts=[TextPart(prompt)], schema=SCHEMA,
                                     max_tokens=cfg_llm.get("max_tokens", 16000), task=TASK, history=history)
        if res.log_path:
            logs.append(res.log_path)
        a = res.data
        errs = [f"schema: {e.message}" for e in Draft202012Validator(SCHEMA).iter_errors(a)]
        if not errs and a["clip_id"] not in [c.clip_id for c in cands]:
            errs.append(f"clip_id {a['clip_id']} is not one of the hook candidates {[c.clip_id for c in cands]}")
        if not errs and not a["rationale"].strip():
            errs.append("rationale is empty")
        if not errs:
            hook = (window_slot(template.slots[0], by_id[a["clip_id"]], win, measure) if win
                    else as_planned(0, template.slots[0], by_id[a["clip_id"]], measure))
            hook.on_screen_text = a["on_screen_text"].strip() or None
            hook.edit = hook_edit
            planned = [hook, *body[1:]]
            issues = check_plan(planned, brief.target_sec, pmeta.get("category_terms"), cfg,
                                distinct_words=distinct, **ckw)
            hook_errs = [i for i in retry_issues(issues) if 0 in i.slots]
            if not hook_errs:
                break
            errs = [f"{i.rule}: {i.message}" for i in hook_errs]
        if attempt == rounds:
            break
        history.append((res.raw_text, "Your answer has errors. Fix them and return the complete JSON again.\n"
                        + "\n".join(f"- {e}" for e in errs)))
    if planned is None:
        raise svc.PlanningError(f"hook variant answer still invalid after {rounds} corrections")

    # persist: copy the parent's sequences and slots, the hook slot replaced
    seqs: dict[int, Sequence] = {}
    new_ids: dict[str, str] = {}
    a = res.data
    for k, (seq, s) in enumerate(rows):
        if seq.sequence_id not in seqs:
            seqs[seq.sequence_id] = Sequence(plan_id=plan.plan_id, role=seq.role, order_index=seq.order_index,
                                             purpose=seq.purpose)
            db.add(seqs[seq.sequence_id])
            db.flush()
        if k == 0:
            h = planned[0]
            edit = ({**hook_edit, "for_clip": h.clip_id} if hook_edit else None)
            ns = Slot(sequence_id=seqs[seq.sequence_id].sequence_id, clip_id=h.clip_id, order_index=s.order_index,
                      in_point=h.in_point, out_point=h.out_point, rationale=a["rationale"].strip(),
                      on_screen_text=h.on_screen_text, model_version=res.model_version, edit=edit)
        else:
            ns = Slot(sequence_id=seqs[seq.sequence_id].sequence_id, clip_id=s.clip_id, order_index=s.order_index,
                      in_point=s.in_point, out_point=s.out_point, rationale=s.rationale,
                      on_screen_text=s.on_screen_text, model_version=s.model_version, edit=copy.deepcopy(s.edit))
        db.add(ns)
        db.flush()
        new_ids[str(s.slot_id)] = str(ns.slot_id)
    db.add(AudioPlan(plan_id=plan.plan_id, mode="manual", source_audio="original",
                     lufs_target=load_settings("render").get("loudness")["lufs_target"]))
    meta = dict(plan.plan_meta or {})
    meta.update({k: copy.deepcopy(pmeta[k]) for k in COPIED if k in pmeta})
    if ((pmeta.get("audio") or {}).get("cut_grid")):  # the same body on the same cut grid (PQ-7)
        meta["audio"] = {"cut_grid": copy.deepcopy(pmeta["audio"]["cut_grid"])}
    for k in ("candidates", "alternatives", "suggested"):
        meta[k] = {new_ids.get(sid, sid): copy.deepcopy(v) for sid, v in (pmeta.get(k) or {}).items()}
    meta["suggested"][new_ids[hook_sid]] = planned[0].clip_id
    if "concept" in meta:
        meta["concept"]["hook_angle"] = angle
    if "edit" in pmeta:
        meta["edit"] = {**copy.deepcopy(pmeta["edit"]), "slots": {}}
    meta["selection"] = {**(pmeta.get("selection") or {}), "variant_instruction": instruction.tag}
    meta["variant"] = {**meta["variant"], "parent_hook": {"clip_id": body[0].clip_id, "text": body[0].on_screen_text,
                                                          "angle": parent_angle},
                       "provider": cfg_llm["provider"], "model_version": res.model_version,
                       "correction_rounds": attempt, "llm_logs": logs,
                       "candidates": [c.clip_id for c in cands], "hook_variety": variety_note}
    meta["status"] = "ready"
    meta.setdefault("timing", {})["plan_created"] = svc.now_iso()
    plan.plan_meta = meta
    svc.sync_edit_meta(db, plan)
    db.flush()
    svc.recheck(db, plan)
    db.commit()
    return plan


def hook_variant_job(plan_id: int) -> None:
    """RQ entry point."""
    db = SessionLocal()
    try:
        plan = db.get(Plan, plan_id)
        if plan is None:
            return
        plan.plan_meta = {**(plan.plan_meta or {}), "status": "planning"}
        db.commit()
        build_hook_variant(db, plan)
    except (Exception, LLMError) as e:
        db.rollback()
        log.error("hook variant %s failed: %s", plan_id, traceback.format_exc())
        plan = db.get(Plan, plan_id)
        if plan is not None:
            plan.plan_meta = {**(plan.plan_meta or {}), "status": "failed", "error": str(e)[:2000]}
            db.commit()
    finally:
        db.close()
