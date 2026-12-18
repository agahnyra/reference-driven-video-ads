"""Duration cutdowns of DFD 4.0 (PLAN.parent_plan_id, variation_axis = duration; templates.json cutdowns).

A cutdown is its own plan, derived by code from a ready parent plan; there is no model call and the R8 rationales
are written by code. The template for the target length is the concept's goal template, or the 6 s bumper
(hook → climax → closing), on the parent's tempo.

Each new slot takes the parent's slot of the same role: the first for the hook, the last for the closing, and the
best role scores in the parent's order for other roles. It is cut to the new length from the parent's in point; the
closing and a speaker slot re-place their window as in planning. Slots the parent cannot fill take the code-ranked
best legal library candidate (Table 3.5 priority, the same candidate filters). check_plan runs on the result;
headlines and slot edits that break their rules at the new lengths are dropped and recorded. The cutdown needs its
own approval (UC10); the audio module reuses the parent's music, keyed on parent_plan_id + variation_axis.
"""
from __future__ import annotations

import copy
import dataclasses
import logging
import traceback

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.db import SessionLocal
from app.core.rules import load_settings
from app.models import AudioPlan, Brief, Plan, Project, Sequence, Slot
from app.p4_planning import service as svc
from app.p4_planning import template as tpl
from app.p4_planning.editing import measurer
from app.p4_planning.rules import PlannedSlot, check_plan, pair_conflicts, retry_issues
from app.p4_planning.selection import ClipInfo, as_planned, candidate_lists

log = logging.getLogger(__name__)
AXIS = "duration"
COPIED = ("story", "category_terms", "distinct_setting_words", "pacing", "concept", "edit")  # pins: parent indices


def cut_cfg() -> dict:
    return load_settings("templates").get("cutdowns")


def target_of(plan: Plan) -> float | None:
    return ((plan.plan_meta or {}).get("cutdown") or {}).get("target_sec")


def existing(db: Session, parent: Plan, target: float) -> Plan | None:
    for p in db.scalars(select(Plan).where(Plan.parent_plan_id == parent.plan_id, Plan.variation_axis == AXIS)):
        if target_of(p) == target and (p.plan_meta or {}).get("status") != "failed":
            return p
    return None


def start_cutdown(db: Session, parent: Plan, target: float) -> Plan:
    meta = parent.plan_meta or {}
    cfg = cut_cfg()
    if meta.get("status") != "ready":
        raise svc.PlanningError("the parent plan is not ready")
    if parent.variation_axis == AXIS:
        raise svc.PlanningError("make cutdowns of the base plan, not of a cutdown")
    if target not in cfg["targets"]:
        raise svc.PlanningError(f"target must be one of {cfg['targets']} s")
    if (old := existing(db, parent, target)) is not None:
        raise svc.PlanningError(f"plan {old.plan_id} is already the {target:g} s cutdown of plan {parent.plan_id}")
    plan = Plan(brief_id=parent.brief_id, parent_plan_id=parent.plan_id, channel=parent.channel,
                content_type=parent.content_type, status="draft", variation_axis=AXIS, total_sec=float(target),
                plan_meta={"status": "queued", "timing": {"plan_requested": svc.now_iso()}, "change_log": [],
                           "cutdown": {"parent_plan_id": parent.plan_id, "target_sec": float(target)}})
    db.add(plan)
    db.commit()
    return plan


# ----------------------------------------------------------------------------- pure parts
def keep_slots(new_roles: list[str], parent: list[tuple[str, float]], keep: dict) -> list[int | None]:
    """For each new slot, the parent slot (index) it takes, or None (filled from the library). Per role, in order:
    with fewer new slots than the parent has, the hook keeps the parent's first ones, the closing its last ones
    (templates.json cutdowns.keep), other roles their best role scores, in the parent's order; with more, the
    parent's slots fill the role's first new slots."""
    out: list[int | None] = [None] * len(new_roles)
    for role in dict.fromkeys(new_roles):
        new_i = [i for i, r in enumerate(new_roles) if r == role]
        par_i = [j for j, (r, _) in enumerate(parent) if r == role]
        if len(par_i) > len(new_i):
            how = keep.get(role, keep["default"])
            if how == "first":
                par_i = par_i[:len(new_i)]
            elif how == "last":
                par_i = par_i[-len(new_i):]
            else:
                par_i = sorted(sorted(par_i, key=lambda j: (-parent[j][1], j))[:len(new_i)])
        for i, j in zip(new_i, par_i, strict=False):
            out[i] = j
    return out


def cut_window(parent_in: float, c: ClipInfo, duration: float) -> tuple[float, float] | None:
    """The parent's moment at the new length: from the parent's in point, moved back so the window stays inside
    the clip; None when the clip is shorter than the slot."""
    if c.length + 1e-6 < duration:
        return None
    in_p = round(max(c.start, min(parent_in, c.end - duration)), 3)
    return in_p, round(in_p + duration, 3)


card_room = svc.card_room  # moved to service (every plan); kept here for the cutdown callers


# ----------------------------------------------------------------------------- build
def cutdown_template(brief: Brief, pmeta: dict, target: float, cfg: dict,
                     end_card: dict | None = None) -> tpl.Template:
    concept = (pmeta.get("concept") or {}).get("concept")
    pacing = (pmeta.get("pacing") or {}).get("variant")
    bpm = ((pmeta.get("audio") or {}).get("cut_grid") or {}).get("bpm")
    room = max(svc.cta_room_sec(brief) or 0.0, card_room(end_card)) or None
    if target <= cfg["bumper"]["max_sec"]:
        t = tpl.bumper(brief.goal, target, cfg["bumper"], concept)
        room = max(cfg["bumper"]["closing_min_sec"], room or 0.0)
    elif tpl.pacing_options(brief.goal):
        t = tpl.from_goal(brief.goal, tpl.pacing_for(brief.goal, pacing, concept), target, concept=concept)
    else:
        return tpl.from_channel(pmeta.get("channel") or "instagram_reels", target)
    return svc.grid_template(t, room, profile_bpm=bpm, voice=svc.voice_on(brief))


def build_cutdown(db: Session, plan: Plan) -> Plan:
    parent = db.get(Plan, plan.parent_plan_id)
    pmeta = parent.plan_meta or {}
    brief = db.get(Brief, parent.brief_id)
    project = db.get(Project, brief.project_id)
    cfg = cut_cfg()
    sel = load_settings("selection")
    target = float(target_of(plan))
    bumper = target <= cfg["bumper"]["max_sec"]
    rctx = svc.render_ctx(db, brief, parent)
    template = cutdown_template(brief, pmeta, target, cfg, rctx["end_card"])
    rctx = svc.render_ctx(db, brief, parent, grid=template.grid)  # the card start on the cutdown's own grid
    template = tpl.with_end_cut(template, lambda d: svc.end_card_cut_len(d, rctx["end_card"], template.target_sec))

    rows = svc.plan_slots(db, parent)
    body = svc.planned_from_db(db, parent, with_measure=False)
    clips = svc.library_clips(db, project.project_id)
    svc.add_motion(db, project.project_id, clips, sel)
    by_id = {c.clip_id: c for c in clips}
    measure = measurer(db, project.project_id)
    distinct = pmeta.get("distinct_setting_words")
    take = keep_slots([s.role for s in template.slots], [(p.role, p.role_score) for p in body], cfg["keep"])

    planned: list[PlannedSlot | None] = [None] * len(template.slots)
    origin: list[dict] = [{} for _ in template.slots]
    for i, (spec, j) in enumerate(zip(template.slots, take, strict=True)):
        if j is None or body[j].clip_id not in by_id:
            continue
        c, ps, (_, prow) = by_id[body[j].clip_id], body[j], rows[j]
        if (spec.role == "closing" and i == len(template.slots) - 1) or spec.source_audio:
            p = as_planned(i, spec, c, measure)  # the closing action before the end card; a speaker on sentences
        else:
            win = cut_window(ps.in_point, c, spec.duration)
            if win is None:
                continue
            p = dataclasses.replace(as_planned(i, spec, c, None), in_point=win[0], out_point=win[1],
                                    measure=measure(c.clip_id, *win) if measure else None)
        p.on_screen_text = prow.on_screen_text if (not bumper or spec.role in cfg["bumper"]["text_roles"]) else None
        p.edit = {**copy.deepcopy(prow.edit), "for_clip": c.clip_id} if prow.edit else None
        planned[i] = p
        origin[i] = {"parent_slot": j, "rationale": f"Cutdown of plan {parent.plan_id} (slot {j + 1}, "
                                                    f"{ps.in_point:.2f}-{ps.out_point:.2f} s): {prow.rationale}"}

    filled: list[int] = []
    if any(p is None for p in planned):
        fixed = {i: by_id[p.clip_id] for i, p in enumerate(planned) if p is not None}
        cands, _ = candidate_lists(template, clips, sel, fixed, measure, distinct)
        for i, spec in enumerate(template.slots):
            if planned[i] is not None:
                continue
            used = {p.clip_id for p in planned if p is not None}
            for c in cands[i]:
                if c.clip_id in used:
                    continue
                p = as_planned(i, spec, c, measure)
                if any(pair_conflicts(p, q, sel, distinct) for q in planned if q is not None):
                    continue
                planned[i] = p
                filled.append(i)
                origin[i] = {"parent_slot": None,
                             "rationale": f"Cutdown of plan {parent.plan_id}: the parent has no {spec.role} slot "
                                          f"for this place; code took the best-ranked legal candidate (role score "
                                          f"{p.role_score:.2f}, Table 3.5 priority)."}
                break
            if planned[i] is None:
                raise svc.PlanningError(f"no legal clip for cutdown slot {i + 1} ({spec.role}, {spec.duration:.2f} s)")

    ckw = {**svc.check_kwargs(db, brief, parent), "vo_words": None,  # the parent's voice is on another timeline
           "comprehension": None}
    dropped_texts: list[dict] = []
    dropped_edits: list[int] = []
    issues = []
    for _ in range(3):
        issues = check_plan(planned, target, pmeta.get("category_terms"), sel, distinct_words=distinct, **ckw)
        bad_text = {k for i in retry_issues(issues) if i.rule in cfg["text_drop_rules"] for k in i.slots
                    if planned[k].on_screen_text}
        bad_edit = {k for i in retry_issues(issues) if i.rule in cfg["edit_drop_rules"] for k in i.slots
                    if planned[k].edit}
        if not bad_text and not bad_edit:
            break
        for k in sorted(bad_text):
            dropped_texts.append({"slot": k + 1, "text": planned[k].on_screen_text})
            planned[k].on_screen_text = None
        for k in sorted(bad_edit):
            dropped_edits.append(k + 1)
            planned[k].edit = None

    # persist
    seqs: dict[int, Sequence] = {}
    purposes = load_settings("templates").get("role_purposes")
    for si, role in enumerate(template.roles):
        seqs[si] = Sequence(plan_id=plan.plan_id, role=role, order_index=si, purpose=purposes.get(role))
        db.add(seqs[si])
    db.flush()
    slot_ids = []
    for p, spec, o in zip(planned, template.slots, origin, strict=True):
        prow = rows[o["parent_slot"]][1] if o.get("parent_slot") is not None else None
        s = Slot(sequence_id=seqs[spec.sequence_index].sequence_id, clip_id=p.clip_id, order_index=spec.order_index,
                 in_point=p.in_point, out_point=p.out_point, rationale=o["rationale"], on_screen_text=p.on_screen_text,
                 model_version=prow.model_version if prow is not None else None, edit=p.edit)
        db.add(s)
        db.flush()
        slot_ids.append(s.slot_id)
    db.add(AudioPlan(plan_id=plan.plan_id, mode="manual", source_audio="original",
                     lufs_target=load_settings("render").get("loudness")["lufs_target"]))

    meta = dict(plan.plan_meta or {})
    meta.update({k: copy.deepcopy(pmeta[k]) for k in COPIED if k in pmeta})
    if "edit" in meta:
        meta["edit"] = {**meta["edit"], "slots": {}}
    if bumper:  # the audio module reads this plan-level list even without a known concept: closing CTA only
        meta["concept"] = {**(meta.get("concept") or {}), "voiceover_roles": list(cfg["bumper"]["voiceover_roles"])}
    meta["template"] = template.as_dict()
    meta["suggested"] = {str(sid): p.clip_id for sid, p in zip(slot_ids, planned, strict=True)}
    alts, _ = candidate_lists(template, clips, sel)  # storyboard alternatives (UC11), as build_plan stores them
    ranked = {str(sid): [{"clip_id": c.clip_id, "role_score": round(c.role_scores.get(spec.score_role, 0.0), 4)}
                         for c in cs] for sid, spec, cs in zip(slot_ids, template.slots, alts, strict=True)}
    meta["candidates"], meta["alternatives"] = ranked, copy.deepcopy(ranked)
    meta["cutdown"] = {**meta["cutdown"], "parent_status": parent.status,
                       "kept": [o.get("parent_slot") for o in origin], "filled": [i + 1 for i in filled],
                       "dropped_texts": dropped_texts, "dropped_edits": dropped_edits, "bumper": bumper,
                       "rules": f"templates@{load_settings('templates').version}/selection@{sel.version}"}
    meta["settings_versions"] = svc.settings_versions()
    meta["issues"] = [i.as_dict() for i in issues]
    meta["status"] = "ready"
    meta.setdefault("timing", {})["plan_created"] = svc.now_iso()
    plan.plan_meta = meta
    bg = svc.store_cut_grid(plan, template, [p.length for p in planned])
    if bg:
        plan.plan_meta = {**plan.plan_meta, "beat_grid": bg}
    plan.total_sec = round(sum(p.length for p in planned), 3)
    svc.sync_edit_meta(db, plan)
    db.flush()
    svc.recheck(db, plan)
    db.commit()
    return plan


def cutdown_job(plan_id: int) -> None:
    """RQ entry point."""
    db = SessionLocal()
    try:
        plan = db.get(Plan, plan_id)
        if plan is None:
            return
        plan.plan_meta = {**(plan.plan_meta or {}), "status": "planning"}
        db.commit()
        build_cutdown(db, plan)
    except Exception as e:
        db.rollback()
        log.error("cutdown %s failed: %s", plan_id, traceback.format_exc())
        plan = db.get(Plan, plan_id)
        if plan is not None:
            plan.plan_meta = {**(plan.plan_meta or {}), "status": "failed", "error": str(e)[:2000]}
            db.commit()
    finally:
        db.close()
