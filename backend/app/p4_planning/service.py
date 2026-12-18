"""DFD 4.0 Prepare Content and Audio Plan (core): plan creation, storyboard changes, approval (UC06, UC07 core,
UC10–UC12). Every change is a FEEDBACK row plus a change-log entry (R6); timing is kept for R10."""
from __future__ import annotations

import logging
import re
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.db import SessionLocal
from app.core.llm.base import LLMError
from app.core.llm.registry import get_provider, task_config
from app.core.rules import Settings, load_instruction, load_settings
from app.models import (
    AudioPlan,
    Brief,
    Category,
    Clip,
    Feedback,
    Media,
    Plan,
    Profile,
    Project,
    RoleScore,
    Sequence,
    Shot,
    Slot,
)
from app.p4_planning import concept as cpt
from app.p4_planning import copycheck as cc
from app.p4_planning import template as tpl
from app.p4_planning.editing import measurer, motion_profiler, pin_slots, stored_motion
from app.p4_planning.rules import (
    Issue,
    PlannedSlot,
    activity_stretches,
    blocks,
    check_plan,
    closing_kwargs,
    closing_stats,
    end_card_cut,
    errors,
    still_run,
)
from app.p4_planning.selection import (
    TASK,
    ClipInfo,
    EditContext,
    Opening,
    anchors_of,
    callback_if_short,
    candidate_lists,
    choose_in_point,
    pin_mode,
    pin_of,
    pin_offer_notes,
    pinned_clip,
    select_clips,
)
from app.p4_planning.treatments import Catalog, SlotCtx, clean_slot_edit, load_catalog, per_video_errors
from app.p4_planning.treatments import validate_slot_edit as _validate_slot_edit

log = logging.getLogger(__name__)
NO_CONCEPT = cpt.NO_CONCEPT
SETTINGS_USED = ("templates", "selection", "role_weights", "feature_scoring", "clip_rules", "llm", "edit_tools",
                 "text_styles")


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


class PlanningError(ValueError):
    pass


# ----------------------------------------------------------------------------- inputs
def screen_shows_of(c) -> dict | None:
    """What a visible device screen in the clip shows, as {value, orientation} (analysis screen_content).

    None for a clip analysed before the field existed: unknown, not "no screen"."""
    ss = ((c.analysis_meta or {}).get("screen_content") or {}).get("screen_shows")
    if not isinstance(ss, dict) or not ss.get("value"):
        return None
    return {"value": ss["value"], "orientation": ss.get("orientation")}


def library_clips(db: Session, project_id: int) -> list[ClipInfo]:
    rows = db.execute(
        select(Clip, Shot).join(Shot, Clip.shot_id == Shot.shot_id).join(Media, Shot.media_id == Media.media_id)
        .where(Media.project_id == project_id, Clip.library_status == "included")
    ).all()
    ids = [c.clip_id for c, _ in rows]
    excl = {m.media_id: exclusions_of(m) for m in db.scalars(select(Media).where(Media.project_id == project_id))}
    scores: dict[int, dict[str, float]] = {}
    if ids:
        for rs in db.scalars(select(RoleScore).where(RoleScore.clip_id.in_(ids))):
            scores.setdefault(rs.clip_id, {})[rs.role] = rs.score
    sel = load_settings("selection")
    pad = sel.get("ui_overlay")["pad_sec"] if "ui_overlay" in sel.items else None
    lf = sel.get("long_footage") if "long_footage" in sel.items else {}
    window, dedup = lf.get("source_unit") == "window", bool(lf)
    out = []
    for c, sh in rows:
        ir = c.indicator_responses or {}
        spans, most = overlay_of(c, pad)
        out.append(ClipInfo(
            clip_id=c.clip_id, shot_id=c.shot_id, media_id=sh.media_id, start=c.start_time, end=c.end_time,
            description=c.description or "", tags=c.tags or {}, role_scores=scores.get(c.clip_id, {}),
            feature_scores=c.feature_scores or {}, valence=_answer(ir.get("valence")),
            dominant_emotion=_answer(ir.get("dominant_emotion")),
            hook_yes=[k for k, v in (c.hook_types or {}).items() if v == "yes"], anchors=anchors_of(c.rationales),
            indicators={k: a for k, v in ir.items() if (a := _answer(v)) is not None},
            overlay_spans=spans, overlay_most=most, speech=speech_of(c), source=source_of(c, window),
            dup_group=dup_of(c) if dedup else None, sentences=sentences_of(c), excluded=excl.get(sh.media_id, []),
            screen_shows=screen_shows_of(c)))
    if "activity_stretch" in sel.items:  # stretches of repeated activity, per media from the product part
        st = activity_stretches([(c.clip_id, c.media_id, c.start, c.tags.get("product_part")) for c in out],
                                sel.get("activity_stretch"))
        out = [replace(c, stretch=st.get(c.clip_id, ())) for c in out]
    return out


def source_of(c: Clip, window: bool) -> tuple | None:
    """The source unit of a clip under selection.json long_footage.source_unit "window".

    A clip of a long take that analysis split into windows (analysis_meta.source_window.long) has its window
    (shot_id, window start in media seconds) as its source. Other clips, and source_unit "shot", return None."""
    sw = (c.analysis_meta or {}).get("source_window") or {}
    if not window or not sw.get("long") or not isinstance(sw.get("start"), int | float):
        return None
    return (c.shot_id, round(float(sw["start"]), 3))


def exclusions_of(media: Media | None) -> list[tuple[float, float]]:
    """MEDIA.exclusions as (start, end) media seconds, for selection.json excluded_spans.

    The list holds manual spans and third_party_content rejections from analysis; [] when absent (nothing
    excluded)."""
    out = []
    for sp in getattr(media, "exclusions", None) or []:
        if isinstance(sp, dict) and isinstance(sp.get("start"), int | float) and isinstance(sp.get("end"), int | float):
            out.append((float(sp["start"]), float(sp["end"])))
    return out


def sentences_of(c: Clip) -> list[tuple[float, float]]:
    """The clip's spoken sentences (analysis_meta.speech.sentences, clip-relative) as media seconds."""
    out = []
    for s in ((c.analysis_meta or {}).get("speech") or {}).get("sentences") or []:
        if isinstance(s, dict) and isinstance(s.get("start"), int | float) and isinstance(s.get("end"), int | float):
            out.append((round(c.start_time + s["start"], 3), round(c.start_time + s["end"], 3)))
    return out


def dup_of(c: Clip) -> int | None:
    """The clip's near-duplicate group (analysis_meta.near_dup.group: the group's smallest clip id)."""
    g = ((c.analysis_meta or {}).get("near_dup") or {}).get("group")
    return g if isinstance(g, int) else None


def speech_of(c: Clip) -> bool | None:
    """Whether the clip is a speech clip, from CLIP.analysis_meta.speech.has_speech.

    The flag is set when words cover at least preprocess.json speech.speech_share_min of the clip. None when the key
    is missing (a clip analysed before the field: unknown, not a speech clip)."""
    v = ((c.analysis_meta or {}).get("speech") or {}).get("has_speech")
    return v if isinstance(v, bool) else None


def overlay_of(c: Clip, pad: float | None) -> tuple[list[tuple[float, float]], bool]:
    """The observed interface-overlay spans of a clip and whether the overlay covers most of it (selection.json
    ui_overlay).

    Spans come from CLIP.analysis_meta.overlay.ui_overlay (clip-relative) and are returned in media seconds, widened
    by ``pad`` on each side and clamped to the clip. No record, or the rule off, means unknown: no spans."""
    u = ((c.analysis_meta or {}).get("overlay") or {}).get("ui_overlay") or {}
    if pad is None or u.get("value") not in ("brief", "most"):
        return [], False
    spans = [(round(max(c.start_time, c.start_time + s["start"] - pad), 3),
              round(min(c.end_time, c.start_time + s["end"] + pad), 3))
             for s in u.get("spans") or [] if s.get("end", 0) > s.get("start", 0)]
    return spans, u.get("value") == "most"


def _answer(v) -> str | None:
    if isinstance(v, dict):
        return v.get("answer")
    return v if isinstance(v, str) else None


def _approved_profile(db: Session, brief: Brief) -> Profile | None:
    if brief.profile_id:
        prof = db.get(Profile, brief.profile_id)
        if prof is not None and prof.approval_status == "approved" and prof.role_sequence:
            return prof
    return None


def profile_rejection(db: Session, brief: Brief) -> tuple[int, str] | None:
    """(profile_id, why) when the brief's approved profile cannot make an ad structure (templates.json 2.14
    profile_validity, template.profile_problem), else None."""
    prof = _approved_profile(db, brief)
    if prof is None:
        return None
    why = tpl.profile_problem(prof.role_sequence, prof.slot_durations, prof.cut_frequency, brief.target_sec)
    return (prof.profile_id, why) if why else None


def profile_template(db: Session, brief: Brief) -> tpl.Template | None:
    """T3.5: an approved reference profile gives the template (it wins over the goal structure), when its structure
    can make an ad (templates.json 2.14 profile_validity); a rejected one gives none and build_template names it."""
    prof = _approved_profile(db, brief)
    if prof is not None and profile_rejection(db, brief) is None:
        return tpl.from_profile(prof.profile_id, prof.role_sequence, prof.slot_durations, prof.cut_frequency,
                                brief.target_sec)
    return None


def _with_rejection(t: tpl.Template, rejected: tuple[int, str] | None) -> tpl.Template:
    """The goal or channel template built in place of a rejected profile structure: its source and notes say so."""
    if rejected is None:
        return t
    pid, why = rejected
    return replace(t, source=f"{t.source} (profile:{pid} structure rejected: {why})",
                   notes=[*t.notes, f"reference profile {pid} structure rejected ({why}): the goal or channel template "
                                    "builds the slots; its emotion and tempo still guide the audio"])


def build_template(db: Session, brief: Brief, channel: str, pacing: str | None = None,
                   concept: str | None = None, end_card: dict | None = None,
                   lane_fn: Callable[[list[float]], dict | None] | None = None) -> tpl.Template:
    """Build the plan template: approved profile, else goal structure, else channel template.

    The goal structure uses the chosen pacing and concept, with slot lengths snapped to the audio cut grid
    (templates.json beat_grid, see grid_template). The last closing slot is made long enough for the spoken CTA
    (cta_room_sec) and for the end card's QA minimum next to the picture the render keeps (card_room)."""
    prof = profile_template(db, brief)
    if prof is not None:
        return prof
    rejected = profile_rejection(db, brief)
    opts = tpl.pacing_options(brief.goal)
    if opts:
        t = tpl.from_goal(brief.goal, tpl.pacing_for(brief.goal, pacing, concept), brief.target_sec, concept=concept)
        return _with_rejection(grid_template(t, max(cta_room_sec(brief) or 0.0, card_room(end_card)) or None,
                                             voice=voice_on(brief), lane_fn=lane_fn), rejected)
    return _with_rejection(tpl.from_channel(channel, brief.target_sec), rejected)


def card_room(end_card: dict | None) -> float:
    """The closing length that fits the end card's QA minimum next to the picture the render keeps.

    The render cuts min(sec, closing - min_clip_sec), so the closing needs qa.json pq_observed PQ-10 min_card_sec
    plus end_card.min_clip_sec; without this a short closing leaves a card below the minimum. 0 without a card."""
    if not end_card or not end_card.get("enabled"):
        return 0.0
    need = float(load_settings("qa").get("pq_observed")["PQ-10"]["min_card_sec"])
    return round(min(float(end_card["sec"]), need) + float(end_card["min_clip_sec"]), 3)


def cta_room_sec(brief: Brief) -> float | None:
    """Seconds the last closing slot needs to speak the brief's call to action as one phrase (selection.json
    closing_cta, PQ-11).

    words / words_per_second_max (brief language) + lead_in_sec + tail_sec, from audio.json voiceover. None with the
    voiceover off or no call to action (template unchanged)."""
    from app.p4_planning.audio import language as langmod
    from app.p4_planning.audio import voiceover as vomod

    sel = load_settings("selection")
    if "closing_cta" not in sel.items or not sel.get("closing_cta")["enabled"]:
        return None
    if not brief.cta_text or not brief.cta_text.split() or not vomod.enabled_for(brief):
        return None
    vo = load_settings("audio").get("voiceover")
    wps = langmod.words_per_second(langmod.resolve(brief).code, vo["words_per_second_max"])
    return round(len(brief.cta_text.split()) / wps + vo["lead_in_sec"] + vo["tail_sec"], 3)


def voice_on(brief: Brief) -> bool:
    """The brief's voiceover is on (audio voiceover.enabled_for): the closing cut follows the voice (G3 (a))."""
    from app.p4_planning.audio import voiceover as vomod

    return bool(vomod.enabled_for(brief))


def grid_template(t: tpl.Template, closing_room: float | None = None,
                  profile_bpm: float | None = None, voice: bool = True,
                  lane_fn: Callable[[list[float]], dict | None] | None = None) -> tpl.Template:
    """Snap the template's cuts to the audio cut grid (templates.json beat_grid, PQ-7).

    Tempo and snap come from p4_planning/audio/grid.py (choose_grid, snap_lengths; audio.json cut_grid): every cut
    moves to a beat inside its slot range and the video length stays. The grid travels with the template and is
    stored by build_plan.

    ``closing_room`` (selection.json closing_cta) is the last closing slot's minimum, applied after the tempo is
    chosen so the snap rounds it up to the grid. ``profile_bpm`` keeps a cutdown on its parent's tempo, so audio can
    reuse the parent's music. ``lane_fn`` (set variety, audio set_voice.pick_lane) picks a set ad's music lane from
    the template's lengths before the tempo; its BPM band replaces the global range and the pick is stored as
    grid.music_lane. Without a lane the grid is chosen from the global range."""
    tcfg = load_settings("templates")
    bg = tcfg.get("beat_grid") if "beat_grid" in tcfg.items else None
    if not bg or not bg.get("enabled") or len(t.slots) < 2:
        return tpl.with_closing_room(t, closing_room)
    from app.p4_planning.audio import grid as ag

    lane = lane_fn([s.duration for s in t.slots]) if lane_fn is not None and profile_bpm is None else None
    if lane is not None and (lane.get("lane") or {}).get("bpm_band"):
        from app.p4_planning.audio import set_voice

        g = ag.choose_grid([s.duration for s in t.slots], profile_bpm,
                           bpm_range=set_voice.band_range(lane["lane"]["bpm_band"]))
    else:
        g = ag.choose_grid([s.duration for s in t.slots], profile_bpm)
    if lane is not None:
        g = {**g, "music_lane": lane}
    t = tpl.with_closing_room(t, closing_room, g["beat_sec"])
    lengths = [s.duration for s in t.slots]
    new, rep = ag.snap_lengths(lengths, [(s.min_sec, s.max_sec) for s in t.slots], [s.max_sec for s in t.slots], g)
    note = f"cuts snapped to the {g['bpm']:g} BPM cut grid ({rep['on_beat']}/{rep['cuts']} on a beat)"
    # With a voice only the climax cut is put on a bar, because the closing cut follows the voice. Without a voice
    # nothing leads the closing cut, so it keeps its bar (bar_roles_no_voice).
    bar_roles = bg.get("bar_roles") if voice else bg.get("bar_roles_no_voice", bg.get("bar_roles"))
    if bar_roles:  # the listed roles' cuts go on a bar
        new, bars = tpl.snap_bars(new, [s.role for s in t.slots], [(s.min_sec, s.max_sec) for s in t.slots], g,
                                  bar_roles, bg["bar_max_shift_beats"],
                                  {r for r in [tpl.payoff_role(tpl.concept_def(tpl.concept_of(t)))] if r})
        rep = {**rep, "bars": bars}
        on_bar = [b["role"] for b in bars if "to" in b]
        note += f"; on a bar: {', '.join(on_bar) or 'none'}"
    return tpl.with_lengths(t, new, {**g, "template_snap": rep}, note)


def store_cut_grid(plan: Plan, template: tpl.Template, lengths: list[float]) -> dict | None:
    """plan_meta.audio.cut_grid (audio grid.store_grid) with the PQ-7 measure on the planned lengths, and
    plan_meta.beat_grid (bpm, beat_sec, on-beat share) for the storyboard."""
    if not template.grid or not lengths:
        return None
    from app.p4_planning.audio import grid as ag

    g = {k: v for k, v in template.grid.items() if k != "template_snap"}
    rep = {**ag.on_beat(lengths, ag.beats(g, sum(lengths) + g["beat_sec"]), ag.tolerance_sec()),
           "template": template.grid.get("template_snap")}
    ag.store_grid(plan, g, rep)
    return {"bpm": g["bpm"], "beat_sec": g["beat_sec"], "on_beat": rep["on_beat"], "cuts": rep["cuts"],
            "ratio": rep["ratio"]}


def run_concept(db: Session, brief: Brief, ctx: dict, clips: list[ClipInfo], cat: Catalog | None,
                requested: dict | None = None, bc: cc.BriefContext | None = None) -> cpt.ConceptResult | None:
    """Run the concept stage: the model picks pacing, edit profile, message and hook approach among code options.

    None when the goal has no structure and no catalog exists; planning then uses the goal defaults."""
    prof = profile_template(db, brief)
    if not tpl.pacing_options(brief.goal) and cat is None:
        return None
    o = cpt.build_options(brief.goal, brief.target_sec, clips, cat,
                          profile_locked=prof.source if prof is not None else None, requested=requested,
                          has_voiceover=bool(brief.voiceover), content_types=list(brief.content_types or []))
    if not o.pacing and not o.profiles:
        return None
    instruction = load_instruction(cpt.TASK)
    rounds = load_settings("llm").get("max_correction_rounds")
    last = None
    for fb in (False, True):
        cfg = task_config(TASK, fb)
        try:
            r = cpt.choose(get_provider(TASK, fb), instruction.text, o, ctx, cfg.get("max_tokens", 16000), rounds,
                           bc.wrapper if bc is not None else None)
            r.options["instruction"] = instruction.tag
            r.options["brief_context"] = bc.tag if bc is not None else None
            r.options["provider"] = cfg["provider"]
            return r
        except LLMError as e:
            last = e
            log.warning("concept with %s failed: %s", "fallback" if fb else "primary", e)
        except Exception as e:  # noqa: BLE001 - the concept is advisory: code falls back to the goal defaults
            last = e
            log.warning("concept stage failed, goal defaults used: %s", e)
            break
    r = cpt.defaults(o, [f"model error: {last}"], [], 0)
    r.options["instruction"] = instruction.tag
    r.options["brief_context"] = bc.tag if bc is not None else None
    return r


def _brief_ctx(brief: Brief, category: Category, channel: str) -> dict:
    return {"product_name": brief.product_name, "brand_name": brief.brand_name, "category": category.name,
            "term_mapping": category.term_mapping, "goal": brief.goal, "channel": channel, "cta_text": brief.cta_text}


def place_words(clips: list[ClipInfo], terms: list[str]) -> dict[str, float]:
    """Rare setting-tag words of the project library, for the same-place rule (stored in plan_meta, R8)."""
    from app.p4_planning.rules import distinct_setting_words, stop_words

    cfg = load_settings("selection")
    if "rule_p5_same_screen" not in cfg.items or "same_place_max_df" not in cfg.get("rule_p5_same_screen"):
        return {}
    return distinct_setting_words([c.tags or {} for c in clips], stop_words(cfg, terms),
                                  float(cfg.get("rule_p5_same_screen")["same_place_max_df"]))


def category_terms(category: Category) -> list[str]:
    return [v for v in (category.term_mapping or {}).values() if isinstance(v, str)]


# ----------------------------------------------------------------------------- UC06 create plan
def plan_options(db: Session, brief: Brief) -> dict:
    """What the user may choose when creating a plan: goal structure, pacing variants with their slots, edit profiles.

    Anything left unchosen is picked by the model in the concept stage."""
    project = db.get(Project, brief.project_id)
    clips = library_clips(db, project.project_id)
    cat = load_catalog()
    prof = profile_template(db, brief)
    o = cpt.build_options(brief.goal, brief.target_sec, clips, cat,
                          profile_locked=prof.source if prof is not None else None,
                          has_voiceover=bool(brief.voiceover), content_types=list(brief.content_types or []))
    g = tpl.goal_structure(brief.goal) or {}
    pacing = []
    for k, v in o.pacing.items():
        t = tpl.from_goal(brief.goal, k, brief.target_sec)
        pacing.append({"id": k, **v, "default": k == o.default_pacing,
                       "slots_preview": [{"role": s.role, "duration": round(s.duration, 2),
                                          "min": round(s.min_sec, 2), "max": round(s.max_sec, 2)}
                                         for s in t.slots]})
    return {
        "brief_id": brief.brief_id, "goal": brief.goal, "target_sec": brief.target_sec,
        "template_source": prof.source if prof is not None else _with_rejection(tpl.Template(
            f"goal:{brief.goal}" if o.pacing else "channel", [], [], brief.target_sec, []),
            profile_rejection(db, brief)).source,
        "profile_locked": o.profile_locked,
        "structure": {"role_sequence": g.get("role_sequence", []), "role_share": g.get("role_share", []),
                      "arc": g.get("arc", ""), "hook_types": g.get("hook_types", [])},
        "pacing": pacing,
        "edit_profiles": [{"id": k, "label": v, "default": k == o.default_profile} for k, v in o.profiles.items()],
        "hook_types_in_library": o.hook_types,
        "concepts": [{"id": k, **v} for k, v in o.concepts.items()],
        "concepts_not_offered": o.not_offered,
        "catalog_version": cat.version if cat is not None else None,
    }


def concept_inventory(db: Session, project_id: int) -> dict:
    """The project's library inventory per concept (concept.inventory), with the templates settings version."""
    if db.get(Project, project_id) is None:
        raise PlanningError("project not found")
    clips = library_clips(db, project_id)
    min_rs = load_settings("selection").get("candidates")["min_role_score"]
    tcfg = load_settings("templates")
    inv = cpt.inventory(clips, min_rs, True, tcfg)
    return {"project_id": project_id, "clips": len(clips), "templates_version": tcfg.version,
            "supported": [k for k, v in inv.items() if v["supported"]], "concepts": inv}


def check_plan_request(db: Session, brief: Brief, pacing: str | None, edit_profile: str | None,
                       concept: str | None = None, hook_angle: str | None = None, hook_set: str | None = None,
                       set_fields: dict | None = None) -> dict:
    """Validate the user's plan-creation choices and return the ``requested`` record; raise PlanningError otherwise.

    ``set_fields`` (set_variety, only with a hook_set) may hold: lead_fact, one of the project's verified facts (R9)
    that the narration carries; music_lane_hint and voice_hint, honoured by audio set_voice when unused and allowed;
    delivered_refs, delivered plans of the project counted for openings and copy; and reserved_openings, clips that
    other ads of the set will open on."""
    req: dict = {}
    if hook_set is not None:  # selection.json hook_variety: the plans built together as one set share this label
        label = hook_set.strip()
        if not label or len(label) > 64:
            raise PlanningError("hook_set must be a label of 1 to 64 characters")
        req["hook_set"] = label
    if concept == NO_CONCEPT:  # the plain goal structure, e.g. for RQ2-comparable plans
        if hook_angle is not None:
            raise PlanningError("hook_angle needs a concept")
        req["concept"] = NO_CONCEPT
    elif concept is not None:
        if profile_template(db, brief) is not None:
            raise PlanningError("the concept is fixed by the brief's approved reference profile (T3.5); leave it out")
        cd = tpl.concept_def(concept)
        if cd is None or brief.goal not in cd["goals"]:
            made = [k for k, v in (load_settings("templates").get("concepts") or {}).items()
                    if brief.goal in v["goals"]]
            raise PlanningError(f"concept must be one of {made} for goal '{brief.goal}'")
        _, why = cpt.concept_fit(cd, library_clips(db, brief.project_id),
                                 load_settings("selection").get("candidates")["min_role_score"], bool(brief.voiceover))
        if why:  # a concept the library cannot fill would only end in hard errors at planning time
            raise PlanningError(f"the project's clips do not support concept '{concept}': {why}")
        req["concept"] = concept
        if hook_angle is not None:
            if hook_angle not in cd["hook_angles"]:
                raise PlanningError(f"hook_angle must be one of {cd['hook_angles']} for concept '{concept}'")
            req["hook_angle"] = hook_angle
    elif hook_angle is not None:
        raise PlanningError("hook_angle needs a concept")
    if pacing is not None:
        if profile_template(db, brief) is not None:
            raise PlanningError("pacing is fixed by the brief's approved reference profile (T3.5); leave it out")
        opts = tpl.pacing_options(brief.goal)
        if pacing not in opts:
            raise PlanningError(f"pacing must be one of {opts} for goal '{brief.goal}'")
        req["pacing"] = pacing
    if edit_profile is not None:
        cat = load_catalog()
        offered = cpt.offered_profiles(cat) if cat is not None else {}
        if edit_profile not in offered:
            raise PlanningError(f"edit_profile must be one of {list(offered)}")
        req["edit_profile"] = edit_profile
    req.update(check_set_fields(db, brief, set_fields, req.get("hook_set")))
    return req


def check_set_fields(db: Session, brief: Brief, fields: dict | None, hook_set: str | None) -> dict:
    """Validate the set_variety request fields (see check_plan_request); empty values are left out."""
    f = {k: v for k, v in (fields or {}).items() if v not in (None, "", [])}
    if not f:
        return {}
    if not hook_set:
        raise PlanningError(f"{sorted(f)} need a hook_set (set variety)")
    out: dict = {}
    if "lead_fact" in f:
        facts = [str(x).strip() for x in (db.get(Project, brief.project_id).facts or [])]
        if str(f["lead_fact"]).strip() not in facts:
            raise PlanningError("lead_fact must be one of the project's verified facts, word for word (R9)")
        out["lead_fact"] = str(f["lead_fact"]).strip()
    for k in ("music_lane_hint", "voice_hint"):
        if k in f:
            out[k] = f[k]
    if "reserved_openings" in f:  # other ads' planned opening clips (set_variety: kept off this ad's opening)
        res = [int(x) for x in f["reserved_openings"]]
        known = {c.clip_id for c in library_clips(db, brief.project_id)}
        if set(res) - known:
            raise PlanningError(f"reserved_openings must be clips of this project: {sorted(set(res) - known)}")
        out["reserved_openings"] = res
    if "delivered_refs" in f:
        refs = [int(x) for x in f["delivered_refs"]]
        ok = set(db.scalars(select(Plan.plan_id).join(Brief, Plan.brief_id == Brief.brief_id)
                            .where(Brief.project_id == brief.project_id, Plan.plan_id.in_(refs))).all())
        if set(refs) - ok:
            raise PlanningError(f"delivered_refs must be plans of this project: {sorted(set(refs) - ok)}")
        out["delivered_refs"] = refs
    return out


def hook_set_of(meta: dict | None) -> str | None:
    """selection.json hook_variety: the set label of a plan (its request) or of a hook variant (its parent's)."""
    m = meta or {}
    return (m.get("requested") or {}).get("hook_set") or (m.get("variant") or {}).get("hook_set")


def set_openings(db: Session, project_id: int, label: str | None, exclude_plan_id: int | None = None
                 ) -> list[Opening]:
    """selection.json hook_variety: the opening slot (clip and window) of every ready plan of the project's set
    ``label``, the plan ``exclude_plan_id`` left out."""
    if not label:
        return []
    out = []
    plans = db.scalars(select(Plan).join(Brief, Plan.brief_id == Brief.brief_id)
                       .where(Brief.project_id == project_id).order_by(Plan.plan_id)).all()
    for p in plans:
        meta = p.plan_meta or {}
        if p.plan_id == exclude_plan_id or meta.get("status") != "ready" or hook_set_of(meta) != label:
            continue
        rows = plan_slots(db, p)
        clip = db.get(Clip, rows[0][1].clip_id) if rows else None
        if clip is None:
            continue
        shot = db.get(Shot, clip.shot_id)
        out.append(Opening(plan_id=p.plan_id, clip_id=clip.clip_id, media_id=shot.media_id,
                           start=float(rows[0][1].in_point), end=float(rows[0][1].out_point)))
    return out


@dataclass
class SetContext:
    """What a plan of a set sees of its siblings (selection.json set_variety, Ç-92)."""
    label: str
    siblings: list  # set_variety.AdRecord, build order; delivered references last (copy_only)
    scenes: dict[int, int]  # clip id -> scene id of the project's library
    media_of: dict[int, int]  # clip id -> media id
    cfg: dict
    stopwords: list[str]
    exempt: list[str]
    delivered: list[int]
    reserved: list = field(default_factory=list)  # PLAN request reserved_openings: other ads' planned openings
    frames: Callable | None = None  # opening_scene_exception: measures two opening windows (opening_frames)

    @property
    def guarded(self) -> list:
        """What the candidate filter and the pair checks keep this ad apart from: the siblings and the reserved
        openings (not used for lanes, voices or headline repeats)."""
        return [*self.siblings, *self.reserved]


def _set_ad(db: Session, p: Plan, media_of: dict[int, int], scenes: dict[int, int], copy_only: bool = False):
    """A sibling's AdRecord: from its stored ledger, else (a plan built before set ledgers existed) its slots."""
    from app.p4_planning import set_variety as sv

    rec = sv.ledger_of(p.plan_meta)
    if rec is not None:
        return sv.record_of(p.plan_id, rec, copy_only)
    planned = planned_from_db(db, p)
    heads = [x.on_screen_text for x in planned if x.on_screen_text]
    return sv.AdRecord(p.plan_id, sv.windows_of(planned, media_of, scenes), headlines=heads,
                       hook_headline=planned[0].on_screen_text if planned else None, copy_only=copy_only)


def set_context(db: Session, brief: Brief, plan: Plan, clips: list[ClipInfo], cfg: Settings) -> SetContext | None:
    """The set a plan belongs to (its request's hook_set label) with its siblings' ledger records, ready plans in
    build order, and the request's delivered references (PLAN request delivered_refs; copy only); None without a label
    or with set_variety off."""
    from app.p4_planning import set_variety as sv

    label = hook_set_of(plan.plan_meta)
    if not label or "set_variety" not in cfg.items:
        return None
    sc = cfg.get("set_variety")
    scenes = sv.scene_key(sv.scene_clips(clips), sc["scene"])
    media_of = {c.clip_id: c.media_id for c in clips}
    plans = db.scalars(select(Plan).join(Brief, Plan.brief_id == Brief.brief_id)
                       .where(Brief.project_id == brief.project_id).order_by(Plan.plan_id)).all()
    ready = [p for p in plans if (p.plan_meta or {}).get("status") == "ready"]  # Plan.status: draft | approved
    sibs = [_set_ad(db, p, media_of, scenes) for pid, _ in sv.siblings(ready, label, plan.plan_id)
            for p in ready if p.plan_id == pid]
    refs = [int(x) for x in ((plan.plan_meta or {}).get("requested") or {}).get("delivered_refs") or []]
    sibs += [_set_ad(db, p, media_of, scenes, copy_only=True) for p in plans if p.plan_id in refs]
    project = db.get(Project, brief.project_id)
    category = db.get(Category, project.category_id) if project is not None else None
    exempt = [brief.brand_name, brief.product_name, *category_terms(category)] if category is not None else [
        brief.brand_name, brief.product_name]
    stop = list((sc.get("hook_stopwords") or {}).get(brief.language or "", []))
    req = (plan.plan_meta or {}).get("requested") or {}
    by_id = {c.clip_id: c for c in clips}
    taken = {b.opening.clip_id for b in sibs if b.opening is not None}
    reserved = [sv.reserved_record(c.clip_id, c.media_id, c.start, c.end, scenes.get(c.clip_id))
                for c in (by_id.get(int(x)) for x in req.get("reserved_openings") or []) if c is not None
                and c.clip_id not in taken]
    return SetContext(label, sibs, scenes, media_of, sc, stop, [x for x in exempt if x], refs, reserved,
                      opening_frames(db, sc))


def opening_frames(db: Session, sc: dict) -> Callable | None:
    """Frame comparison of two opening windows on their source footage (set_variety.opening_scene_exception).

    Uses the render QA PQ-17 functions and method (p5_render.set_qa opening_of / opening_pair, qa.json
    pq17_set_variety probe_sec and grids), so planning and QA agree. It runs only when two openings share a scene.
    None when the exception is off."""
    if not (sc.get("opening_scene_exception") or {}).get("enabled"):
        return None
    cache: dict[tuple, list] = {}

    def greys(w) -> list:
        from app.core import storage
        from app.p5_render import qa as Q

        key = (w.media_id, round(w.t0, 3), round(w.t1, 3))
        if key not in cache:
            m = load_settings("qa").get("pq17_set_variety")
            path = storage.abspath(db.get(Media, w.media_id).file_path)
            v = Q.probe(path)
            times = [float(t) for t in m["probe_sec"] if float(t) < (w.t1 - w.t0) - 1.0 / v.fps]
            out: dict[float, object] = {}
            want: dict[int, list] = {}
            for t in times:
                want.setdefault(int(round((w.t0 + t) * v.fps)), []).append(
                    lambda fr, t=t: out.__setitem__(t, Q.gray(fr)))
            for i, fr in Q.iter_frames(path, v.width, v.height, want):
                for fn in want[i]:
                    fn(fr)
            cache[key] = [(t, out[t]) for t in times if t in out]
        return cache[key]

    def frames(a, b) -> dict | None:
        from app.p5_render import set_qa

        m = load_settings("qa").get("pq17_set_variety")
        try:
            ga, gb = greys(a), greys(b)
        except Exception:  # noqa: BLE001 - no footage, no exception: the shared scene stays an error
            return None
        return set_qa.opening_pair(set_qa.opening_of(0, ga, m), set_qa.opening_of(0, gb, m), sc)

    return frames


def set_ad_of(sctx: SetContext, plan_id: int, planned: list, meta: dict, brief: Brief, first_sentence: str | None):
    """This plan's AdRecord from its planned slots (the selection answer or the stored slots)."""
    from app.p4_planning import set_variety as sv

    con = meta.get("concept") or {}
    key = ":".join(x for x in (con.get("concept"), con.get("hook_angle")) if x) or None
    lead = ((meta.get("requested") or {}).get("lead_fact")) or brief.purpose
    heads = [p.on_screen_text for p in planned if p.on_screen_text]
    return sv.AdRecord(plan_id, sv.windows_of(planned, sctx.media_of, sctx.scenes), key, lead,
                       planned[0].on_screen_text if planned else None, first_sentence, heads)


def set_issues_for(sctx: SetContext, ad) -> list[Issue]:
    """The set_variety limits this ad breaks against its siblings, as plan issues (selection.json set_variety
    levels: footage and copy return to the model and block approval)."""
    from app.p4_planning import set_variety as sv

    sc = sctx.cfg
    rows = sv.ad_issues(ad, sc, sctx.scenes)
    for b in sctx.guarded:
        rows += [{**x, "plan": b.plan_id}
                 for x in sv.pair_issues(ad, b, sc, sctx.scenes, sctx.stopwords, sctx.exempt, sctx.frames)]
    rep = sv.repeated_headlines([ad, *sctx.siblings], sctx.exempt)
    if len(rep) > sc["max_repeated_headlines"]:
        rows.append({"part": "headlines", "detail": f"{len(rep)} headlines repeat in the set > "
                     f"{sc['max_repeated_headlines']}: {sorted(rep)}"})
    by_slot = {w.slot: w for w in ad.windows}
    out = []
    for r in rows:
        slots = [0] if r["part"].startswith("opening") or r["part"] == "hook_copy" else []
        msg = r["detail"] + (f" (sibling {sv.who(r['plan'])})" if "plan" in r else "")
        out.append(Issue(rule="set_variety", level=sc["levels"].get(r["part"], sc["levels"]["default"]),
                         slots=[s for s in slots if s in by_slot], message=f"{r['part']}: {msg}",
                         source=sc_source(), ref="selection.json set_variety; F3x5 planning concepts §7h"))
    return out


def lane_picker(sctx: SetContext | None, plan: Plan) -> Callable[[list[float]], dict | None] | None:
    """The music-lane picker for a set ad (audio set_voice.pick_lane); None without a set.

    The lane is picked from the siblings' lanes and the request's music_lane_hint, using the template's lengths,
    before grid_template chooses the tempo."""
    if sctx is None:
        return None
    from app.p4_planning.audio import set_voice

    hint = ((plan.plan_meta or {}).get("requested") or {}).get("music_lane_hint")
    return lambda lengths: set_voice.pick_lane(sctx.siblings, hint, lengths)


def lane_fields(grid: dict | None) -> dict:
    """The set ledger's planned music lane fields from the template grid's pick (audio set_voice contract)."""
    pick = (grid or {}).get("music_lane")
    if not pick:
        return {}
    out = {"music_lane": pick.get("lane"), "music_lane_hint": pick.get("hint"),
           "hint_honoured": {"lane": pick.get("honoured")}}
    if not pick.get("honoured") and pick.get("reason"):
        out["music_lane_reason"] = pick["reason"]
    return out


def set_ledger_of(sctx: SetContext, ad, keep: dict | None = None) -> dict:
    """plan_meta.set_ledger with the siblings it was checked against.

    Fields written by the audio module (music_lane, voice, sfx_profile and their _used) are kept from ``keep``."""
    from app.p4_planning import set_variety as sv

    rec = sv.ledger_record(sctx.label, ad, sctx.delivered)
    rec["siblings"] = [b.plan_id for b in sctx.siblings]
    rec["reserved_openings"] = [-b.plan_id for b in sctx.reserved]
    for k, v in (keep or {}).items():
        if k not in rec:
            rec[k] = v
    return rec


def set_recheck(db: Session, plan: Plan, brief: Brief, planned: list) -> list[dict]:
    """Check the stored ad (slots, headlines, narration's first sentence) against its set as it is now.

    Called by recheck. The ledger is refreshed, keeping the audio fields. A plan without a set label or ledger gets
    no rows."""
    from app.p4_planning import narration as nar
    from app.p4_planning import set_variety as sv

    meta = plan.plan_meta or {}
    old = sv.ledger_of(meta)
    if old is None:
        return []
    sel = load_settings("selection")
    sctx = set_context(db, brief, plan, library_clips(db, brief.project_id), sel)
    if sctx is None:
        return []
    v = nar.stored(plan) or {}
    first = next((str(x.get("text") or "").strip() for x in v.get("sentences") or [] if x.get("text")), None)
    ad = set_ad_of(sctx, plan.plan_id, planned, meta, brief, first)
    out = [i.as_dict() for i in set_issues_for(sctx, ad)]  # slots are plan positions, as check_plan's
    if v.get("text") or first:
        from app.p4_planning.audio.naturalness import syllables

        txt = v.get("text") or " ".join(str(x.get("text") or "") for x in v.get("sentences") or [])
        out += [{"rule": "set_variety", "level": sctx.cfg["levels"].get("script_density", "warning"), "slots": [],
                 "message": f"script_density: {x['detail']}", "source": sc_source(),
                 "ref": "selection.json set_variety.script_density; audio voice probe 2026-12-13"}
                for x in sv.density_issues(txt, brief.language, syllables(txt, brief.language), sctx.cfg)]
    plan.plan_meta = {**meta, "set_ledger": set_ledger_of(sctx, ad, old)}
    return out


def sc_source() -> str:
    return "selection.json set_variety (Ç-92, user feedback and manager decision 2026-12-13)"


def start_plan(db: Session, brief: Brief, channel: str | None = None, requested: dict | None = None) -> Plan:
    channel = channel or (brief.channels[0] if brief.channels else "instagram_reels")
    meta = {"status": "queued", "timing": {"plan_requested": now_iso()}, "change_log": []}
    if requested:
        meta["requested"] = {**requested, "at": now_iso()}
    plan = Plan(brief_id=brief.brief_id, channel=channel,
                content_type=(brief.content_types[0] if brief.content_types else None), status="draft",
                plan_meta=meta)
    db.add(plan)
    db.commit()
    return plan


def build_plan(db: Session, plan: Plan) -> Plan:
    brief = db.get(Brief, plan.brief_id)
    project = db.get(Project, brief.project_id)
    category = db.get(Category, project.category_id)
    clips = library_clips(db, project.project_id)
    ctx = _brief_ctx(brief, category, plan.channel)
    cat = load_catalog()
    bc = cc.for_plan(brief, project)  # the brief context block, only when the user wrote one of its fields
    concept = run_concept(db, brief, ctx, clips, cat, (plan.plan_meta or {}).get("requested"), bc)
    # the edit profile chosen for this plan (EditContext below) decides the end card the render draws and its beat
    # snap, so it is passed in before the plan stores it
    prof = ((concept.edit_profile if concept else None) or _default_profile(cat, brief)) if cat is not None else None
    rctx = render_ctx(db, brief, plan, profile=prof)
    sctx = set_context(db, brief, plan, clips, load_settings("selection"))  # set_variety (Ç-92)
    template = build_template(db, brief, plan.channel, concept.pacing if concept else None,
                              concept.concept if concept else None, rctx["end_card"],
                              lane_fn=lane_picker(sctx, plan))
    rctx = render_ctx(db, brief, plan, profile=prof, grid=template.grid)  # the card start on the planned grid
    template = tpl.with_end_cut(template, lambda d: end_card_cut_len(d, rctx["end_card"], template.target_sec))
    template = callback_if_short(template, clips, load_settings("selection"))  # Ç-58 (a)
    # brand-kit intro/outro pins (Ç-21); a pinned slot lasts at most its clip. With selection.json brand_pins a
    # "candidate" pin is never forced: its clip competes for the slot like any other (T3.5)
    sel_cfg = load_settings("selection")
    by_clip = {c.clip_id: c for c in clips}
    pins, offered_pins, pin_notes = {}, {}, []
    for idx, (name, cid) in pin_slots([s.role for s in template.slots], project.brand_kit or {}).items():
        if cid not in by_clip:
            pin_notes.append(f"brand-kit {name} clip {cid} is not an included library clip of this project; ignored")
        elif pin_mode(sel_cfg, name) == "candidate":
            offered_pins[idx] = (name, cid)
        else:
            pins[idx] = (name, cid)
            by_clip[cid] = pinned_clip(by_clip[cid])
    clips = [by_clip[c.clip_id] for c in clips]  # pinned clips: in point from the clip start (in_point.pinned)
    if pins:
        template = tpl.with_fixed(template, {i: by_clip[cid].length for i, (_, cid) in pins.items()})
        template = tpl.with_end_cut(template, lambda d: end_card_cut_len(d, rctx["end_card"], template.target_sec))
    add_motion(db, project.project_id, clips, sel_cfg)
    measure = measurer(db, project.project_id)
    terms = category_terms(category)
    distinct = place_words(clips, terms)
    fixed = {i: by_clip[cid] for i, (_, cid) in pins.items()}
    label = hook_set_of(plan.plan_meta)
    openings = set_openings(db, project.project_id, label, plan.plan_id) if "hook_variety" in sel_cfg.items else []
    cands, cand_notes = candidate_lists(template, clips, load_settings("selection"), fixed, measure, distinct,
                                        openings, (sctx.guarded, sctx.scenes) if sctx is not None else None)
    # storyboard alternatives (UC11): the code-ranked best per slot, unfiltered by the other slots; the model is
    # offered the pairwise-legal lists above (selection.json candidates.legal_pairs), stored as "candidates"
    alts, _ = candidate_lists(template, clips, load_settings("selection"), fixed)
    cand_notes += pin_notes + pin_offer_notes(offered_pins, cands, template, clips, sel_cfg, measure)
    empty = [f"slot {i + 1} ({s.role}, {s.duration:.2f} s)" for i, (s, c) in enumerate(zip(template.slots, cands,
                                                                                            strict=True)) if not c]
    if empty:
        raise PlanningError("no candidate clip (role score ≥ 3.0 and long enough) for " + ", ".join(empty))

    instruction = load_instruction(TASK)
    llm = load_settings("llm")
    rounds = llm.get("max_correction_rounds")
    purposes = load_settings("templates").get("role_purposes")
    ec = None
    if cat is not None:
        goal_arc = (tpl.goal_structure(brief.goal) or {}).get("arc", "")
        ec = EditContext(cat, brief.goal, (concept.edit_profile if concept else None) or _default_profile(cat, brief),
                         {**(concept.as_dict() if concept else {}), "goal_arc": goal_arc},
                         list(load_settings("selection").get("claim_terms")),
                         tpl.concept_def(concept.concept) if concept and concept.concept else None)
    pctx = {"concept": {"concept": concept.concept, "hook_angle": concept.hook_angle}
            if concept and concept.concept else None,
            "text_spec": with_text_system(rctx["text_spec"], ec.profile) if ec is not None else rctx["text_spec"]}
    from app.p4_planning.headline_subject import SubjectCheck

    sel_cfg = load_settings("selection")
    subj = SubjectCheck(db, brief.project_id,
                        sel_cfg.get("headline_rules") if "headline_rules" in sel_cfg.items else None)
    from app.p4_planning import claim_check

    claims = claim_check.for_brief(db, brief)  # the model's headlines claim no more than the facts (R9)
    used_fallback, res, primary_error = False, None, None
    for fb in (False, True):
        cfg = task_config(TASK, fb)
        try:
            res = select_clips(get_provider(TASK, fb), instruction.text, template, cands, ctx, terms,
                               cfg.get("max_tokens", 16000), rounds, purposes, measure, pins, ec, distinct,
                               context=bc.wrapper, text_check=lambda ps: cc.plan_text_issues(ps, bc) + subj(ps)
                               + claims.headline_issues(ps, "model")
                               + (set_issues_for(sctx, set_ad_of(sctx, plan.plan_id, ps, {
                                   **(plan.plan_meta or {}), "concept": concept.as_dict() if concept else {}},
                                   brief, None)) if sctx is not None else []),
                               correct_text=cc.corrects(bc), end_card=rctx["end_card"], plan_ctx=pctx)
            used_fallback = fb
            break
        except LLMError as e:
            primary_error = str(e)
            log.warning("plan selection with %s failed: %s", "fallback" if fb else "primary", e)
    if res is None:
        raise PlanningError(f"model selection failed: {primary_error}")
    if not res.planned or len(res.planned) != len(template.slots):
        raise PlanningError(f"model answer still invalid after {rounds} corrections: {res.validation_errors[:3]}")

    # persist SEQUENCE / SLOT rows
    picked = {int(s["slot"]): s for s in res.answer["slots"]}
    seqs: dict[int, Sequence] = {}
    for si, role in enumerate(template.roles):
        seqs[si] = Sequence(plan_id=plan.plan_id, role=role, order_index=si, purpose=purposes.get(role))
        db.add(seqs[si])
    db.flush()
    slot_ids: list[int] = []
    for p in res.planned:
        a = picked[p.index + 1]
        s = Slot(sequence_id=seqs[p.sequence_index].sequence_id, clip_id=p.clip_id,
                 order_index=template.slots[p.index].order_index, in_point=p.in_point, out_point=p.out_point,
                 rationale=a["rationale"].strip(), on_screen_text=(a.get("on_screen_text") or "").strip() or None,
                 model_version=res.model_version,
                 edit=({**a["edit"], "source": "model", "for_clip": p.clip_id}
                       if ec is not None and a.get("edit") is not None else None))
        db.add(s)
        db.flush()
        slot_ids.append(s.slot_id)

    # UC07 core: manual audio plan (original sound unless the brief says the user supplies audio)
    if db.scalar(select(AudioPlan).where(AudioPlan.plan_id == plan.plan_id)) is None:
        db.add(AudioPlan(plan_id=plan.plan_id, mode="manual", source_audio="original",
                         lufs_target=load_settings("render").get("loudness")["lufs_target"]))

    meta = dict(plan.plan_meta or {})
    meta.update({
        "status": "ready",
        "template": template.as_dict(),
        "candidates": {str(sid): [{"clip_id": c.clip_id, "role_score": round(c.role_scores[s.role], 4),
                                   **({"hook_strength": c.hook_strength} if k == 0 and c.hook_strength else {})}
                                  for c in cs]
                       for k, (sid, s, cs) in enumerate(zip(slot_ids, template.slots, cands, strict=True))},
        "alternatives": {str(sid): [{"clip_id": c.clip_id, "role_score": round(c.role_scores[s.role], 4)}
                                    for c in cs]
                         for sid, s, cs in zip(slot_ids, template.slots, alts, strict=True)},
        "suggested": {str(sid): p.clip_id for sid, p in zip(slot_ids, res.planned, strict=True)},
        "story": res.answer.get("story"),
        "candidate_notes": cand_notes,
        "hook_set": {"label": label, "avoided": [{"plan_id": o.plan_id, "clip_id": o.clip_id} for o in openings]}
        if label else None,
        "issues": [i.as_dict() for i in res.issues],
        "validation_errors": res.validation_errors,
        "selection": {"instruction": instruction.tag, "brief_context": bc.tag,
                      "provider": task_config(TASK, used_fallback)["provider"],
                      "model_version": res.model_version, "fallback_used": used_fallback,
                      "correction_rounds": res.rounds, "llm_logs": res.logs},
        "settings_versions": settings_versions(),
        "category_terms": terms,
        "pins": {str(i): {"name": n, "clip_id": c} for i, (n, c) in pins.items()},
        "distinct_setting_words": distinct,
    })
    if concept is not None:
        meta["concept"] = concept.as_dict()
        meta["pacing"] = {"variant": concept.pacing, "template_source": template.source}
        cd = tpl.concept_def(concept.concept) if concept.concept else None
        if cd is not None:  # what render and audio need of the concept (beats, voiceover task)
            meta["concept"]["definition"] = {k: cd[k] for k in ("label", "role_sequence", "beats", "voiceover",
                                                                "requires_voiceover", "hook_angles")}
    if sctx is not None:  # set_variety: what selection saw of this ad and its siblings (R8)
        meta["set_ledger"] = {**set_ledger_of(sctx, set_ad_of(sctx, plan.plan_id, res.planned, meta, brief, None)),
                              **lane_fields(template.grid)}
    meta["closing_fit"] = res.planned[-1].fit if res.planned else None
    if hs := subj.record(res.planned, slot_ids):  # G7: the headline subject observations (R8)
        meta["headline_subject"] = hs
    if claims.enabled and ((ch := claims.headline_records(res.planned, slot_ids, "model")) or claims.failed):
        meta["claim_check"] = {"headlines": ch, "failed": claims.failed[:3]}  # R8
    if ec is not None:
        ve = dict(res.answer.get("video_edit") or {})
        rationale = ve.pop("rationale", None)
        prof_src = "user" if concept and concept.options.get("user_profile") else (
            "model" if concept and not concept.fallback else "goal_default")
        meta["edit"] = {"video": {"profile": ec.profile, **ve, "source": "model", "profile_source": prof_src,
                                  "rationale": rationale},
                        "slots": {}, "catalog_version": cat.version}
        meta["dropped_edits"] = res.dropped_edits
    meta.setdefault("timing", {})["plan_created"] = now_iso()
    plan.plan_meta = meta
    bg = store_cut_grid(plan, template, [p.length for p in res.planned])
    if bg:
        plan.plan_meta = {**plan.plan_meta, "beat_grid": bg}
    plan.total_sec = round(sum(p.length for p in res.planned), 3)
    sync_edit_meta(db, plan)
    db.commit()
    return plan


def sync_edit_meta(db: Session, plan: Plan) -> None:
    """Rewrite the plan_meta mirrors the render reads (edit.slots, text_chips, story_state) after a change.

    SLOT.edit is the record of truth (storyboard, FEEDBACK); the render reads the slot decisions from
    plan_meta.edit.slots."""
    sync_text_chips(db, plan)
    sync_story_state(db, plan)
    meta = dict(plan.plan_meta or {})
    if "edit" not in meta:
        return
    db.flush()
    meta["edit"] = {**meta["edit"], "slots": {str(s.slot_id): s.edit for _, s in plan_slots(db, plan)
                                              if s.edit is not None}}
    plan.plan_meta = meta


def text_chips(numbers: list[int | None], texts: list[str | None], slot_ids: list[int]) -> dict[str, str]:
    """Number chips for a numbered sequence (selection.json headline_rules.number_chip, G6).

    The step or reason number goes on the first slot of that number that carries a headline, as a chip the render
    draws next to the text (plan_meta.text_chips {slot_id: label}). The headline itself never holds the number."""
    out: dict[str, str] = {}
    seen: set[int] = set()
    for n, t, sid in zip(numbers, texts, slot_ids, strict=True):
        if n and n not in seen and (t or "").strip():
            out[str(sid)] = str(n)
            seen.add(n)
    # Ç-58 (b): a step that is one slot of its own keeps its chip without a headline (step_breath_exempt), so the
    # count stays visible; the render draws the chip alone
    for n, sid in zip(numbers, slot_ids, strict=True):
        if n and n not in seen and numbers.count(n) == 1:
            out[str(sid)] = str(n)
            seen.add(n)
    return out


def sync_text_chips(db: Session, plan: Plan) -> None:
    """The render contract plan_meta.text_chips, rewritten with the edit mirror after every change (an empty map
    when the concept is not numbered or headline_rules.number_chip is off)."""
    sel = load_settings("selection")
    on = "headline_rules" in sel.items and sel.get("headline_rules").get("number_chip")
    tslots = (plan.plan_meta or {}).get("template", {}).get("slots", [])
    if not on and "text_chips" not in (plan.plan_meta or {}):
        return
    db.flush()
    rows = plan_slots(db, plan)
    nums = [(tslots[i].get("number") if i < len(tslots) else None) for i in range(len(rows))]
    chips = text_chips(nums, [s.on_screen_text for _, s in rows], [s.slot_id for _, s in rows]) if on else {}
    plan.plan_meta = {**(plan.plan_meta or {}), "text_chips": chips}


def sync_story_state(db: Session, plan: Plan) -> None:
    """Write plan_meta.story_state {slot_id: stage or None} (selection.json story_continuity, G7, N-10).

    This is the single contract the render QA check N-10 reads. Each slot's stage comes from the observed state tags
    (CLIP.tags) first, with the description stages as the fallback (rules.slot_stage);
    plan_meta.story_state_source {slot_id: {source: tags | regex | None, rule}} records which one was used (R8)."""
    from app.p4_planning.rules import slot_stage

    sel = load_settings("selection")
    if "story_continuity" not in sel.items:
        return
    st = sel.get("story_continuity")["state"]
    names = [x["name"] for x in st["stages"]]
    db.flush()
    out, src = {}, {}
    for _, s in plan_slots(db, plan):
        c = db.get(Clip, s.clip_id)
        k, how, r = slot_stage(c.description, (c.tags or {}).get("product_part"), screen_shows_of(c), c.tags, st)
        out[str(s.slot_id)] = names[k] if k is not None else None
        src[str(s.slot_id)] = {"source": how, "rule": f"{r['tag']}={r['value']}" if r else None}
    plan.plan_meta = {**(plan.plan_meta or {}), "story_state": out, "story_state_source": src}


def end_card_of(db: Session, brief: Brief, plan: Plan) -> dict:
    """The end card the render puts inside the closing slot, for the plan check text_reading_time.

    Resolved by p5_render style.resolve (preset, goal/channel rules, brand kit). A render-time end_card_variant
    override is not known here."""
    return render_ctx(db, brief, plan)["end_card"]


def render_ctx(db: Session, brief: Brief, plan: Plan, profile: str | None = None,
               grid: dict | None = None) -> dict:
    """What the text checks need of the render style (p5_render style.resolve).

    Returns the end card inside the closing and the creative's resolved text style (entry animation and exit fade,
    PQ-3). ``profile`` is the edit profile: the plan's by default, or at build time the chosen one not yet stored.
    ``grid`` is the planned cut grid for the end-card beat snap; by default the plan's music or cut grid
    (card_grid)."""
    from app.p5_render.style import resolve

    project = db.get(Project, brief.project_id)
    ar = load_settings("render").get("output")["aspect_ratio"]
    st = resolve(brief.goal, plan.channel, plan.content_type, ar, dict(project.brand_kit or {}))
    profile = profile or (((plan.plan_meta or {}).get("edit") or {}).get("video") or {}).get("profile")
    e = profile_end(st.end, profile, dict(project.brand_kit or {}))
    card = {"enabled": bool(e["enabled"]), "sec": e["sec"], "min_clip_sec": e["min_clip_sec"]}
    if (e.get("beat_snap") or {}).get("enabled"):  # the render starts the card on a bar or beat
        card.update({"beat_snap": dict(e["beat_snap"]), "sec_min": e.get("sec_min"),
                     "grid": card_grid(plan.plan_meta, grid)})
    return {"end_card": card, "text_spec": with_text_system(dict(st.text) if st.text else None, profile)}


def card_grid(meta: dict | None, planned: dict | None = None, horizon: float = 120.0) -> dict | None:
    """Beats and downbeats on the output timeline for the end-card snap (render style.snap_card).

    Sources in order: ``planned`` (the template's cut grid, given at build time and for a cutdown's own timeline);
    the music's own grid once audio has made it (plan_meta.audio.beat_grid times/downbeats, which the render reads);
    the stored cut grid (plan_meta.audio.cut_grid). A cut grid gives a beat every beat_sec from its offset and a
    downbeat every beats_per_bar beats; audio puts the music bed's downbeats on these bars. None without any grid."""
    au = (meta or {}).get("audio") or {}
    bg = au.get("beat_grid") or {}
    if bg.get("times") and not planned:
        return {"beats": sorted(float(t) for t in bg["times"]),
                "downbeats": sorted(float(t) for t in bg.get("downbeats") or []), "source": "audio.beat_grid"}
    g = planned or au.get("cut_grid")
    if not g or not g.get("beat_sec"):
        return None
    step, off, bpb = float(g["beat_sec"]), float(g.get("offset") or 0.0), int(g.get("beats_per_bar") or 4)
    beats = [round(off + k * step, 4) for k in range(int((horizon - off) / step) + 1)]
    return {"beats": beats, "downbeats": beats[::bpb], "source": "cut_grid"}


def profile_end(end: dict, profile: str | None, kit: dict | None) -> dict:
    """The end card for an edit profile, as p5_render.style.profile_end_card resolves it.

    A profile with its own end card (e.g. the production profile's offer card) replaces the preset's card length
    and minimum clip; other profiles keep the preset's."""
    if not profile:
        return end
    from app.p5_render.style import profile_end_card

    et = load_settings("edit_tools")
    rule = ((et.get("profiles") if "profiles" in et.items else {}).get(profile) or {}).get("end_card")
    return profile_end_card(end, rule, kit, None) if rule else end


def with_text_system(spec: dict | None, profile: str | None) -> dict | None:
    """Apply a profile's text system (edit_tools profiles.<p>.text_system) to the creative's text spec.

    A text system gives every headline of the ad one style and entry, and clears the text exit_before_cut_sec
    before the next cut. The returned spec carries the text_system for the plan checks (rules.slot_text_spec,
    text_windows). Profiles without one keep the creative's spec."""
    if not profile:
        return spec
    et = load_settings("edit_tools")
    tsys = ((et.get("profiles") if "profiles" in et.items else {}).get(profile) or {}).get("text_system")
    if not tsys:
        return spec
    from app.p5_render.style import text_style_spec

    base = spec or {}
    out = {**text_style_spec(tsys["style"]), "text_system": dict(tsys)}
    for k in ("lang", "keep_case"):
        if k in base:
            out[k] = base[k]
    if tsys.get("entry") and tsys["entry"] != "style":
        out = {**out, "animation": {**out["animation"], "in": tsys["entry"]}}
    return out


def end_card_cut_len(length: float, end_card: dict | None, total: float | None = None) -> float:
    """rules.card_sec for a closing slot of ``length`` seconds (``total``: the video length, for the beat snap)."""
    from app.p4_planning.rules import card_sec

    return card_sec(length, end_card, total)


def add_motion(db: Session, project_id: int, clips: list[ClipInfo], cfg) -> None:
    """Attach motion profiles to the clips (still_window, closing_action; PQ-7).

    Every clip with a stored preprocess motion_profile gets it. A clip that may close the video (closing role score
    at least the candidate minimum) and has none is measured over the whole clip, cached."""
    closing, still = "closing_action" in cfg.items, "still_window" in cfg.items
    if not (closing or still):
        return
    min_rs = cfg.get("candidates")["min_role_score"]
    prof = motion_profiler(db, project_id)
    for c in clips:
        if c.motion:
            continue
        got = stored_motion(db.get(Clip, c.clip_id)) if still else None
        if got is None and closing and c.role_scores.get("closing", 0.0) >= min_rs:
            got = prof(c.clip_id)
        if got:
            c.motion_fps, c.motion, c.motion_t0, c.motion_peak = got


def check_kwargs(db: Session, brief: Brief, plan: Plan) -> dict:
    """check_plan arguments of a stored plan: end card, text fade, concept, take words and comprehension inputs."""
    rc = render_ctx(db, brief, plan)
    con = (plan.plan_meta or {}).get("concept") or {}
    words = take_words(plan.plan_meta)  # the words the render times the headlines to
    return {"end_card": rc["end_card"], "text_spec": rc["text_spec"],
            "concept": {"concept": con.get("concept"), "hook_angle": con.get("hook_angle")}
            if con.get("concept") else None, "vo_words": words or None,
            "in_use_footage": in_use_footage(db, brief), "comprehension": comprehension_of(db, brief, plan, words)}


def headline_min_sec(db: Session, plan: Plan) -> dict[int, float]:
    """{slot_id: the shortest length at which the slot's headline stays readable without a hold} for every slot with
    on-screen text (rules.headline_min_lengths with the creative's text style). Audio's fit_plan_to_voice raises each
    slot's template minimum to this before a voice-led cut move."""
    from app.p4_planning.rules import headline_min_lengths

    brief = db.get(Brief, plan.brief_id)
    rows = plan_slots(db, plan)
    planned = planned_from_db(db, plan, with_measure=False)
    mins = headline_min_lengths(planned, render_ctx(db, brief, plan)["text_spec"], load_settings("text_styles"),
                                load_settings("selection"))
    return {s.slot_id: m for (_, s), m in zip(rows, mins, strict=True) if m is not None}


def comprehension_of(db: Session, brief: Brief, plan: Plan, words: list | None) -> dict | None:
    """Inputs for the N-13 comprehension check, from the same sources the render QA uses (selection.json
    n13_comprehension).

    Category from qa.category_noun (PROJECT.brand_kit.category_noun, else the product-name tail), brand from
    BRIEF.brand_name, and the take's words when current, else the stored narration's estimated word times (None
    without a script). Returns None when the rule is off."""
    if "n13_comprehension" not in load_settings("selection").items:
        return None
    from app.p5_render.qa import category_noun

    project = db.get(Project, brief.project_id)
    kit = dict(getattr(project, "brand_kit", None) or {})
    cat = category_noun(kit, brief.product_name, load_settings("qa").get("naturalness")["n13"])
    return {"category": cat, "brand": brief.brand_name, "words": words or estimated_words(db, plan),
            "estimated": not words}


def estimated_words(db: Session, plan: Plan) -> list | None:
    """[[word, start, end], ...] of the stored narration before a take: each sentence where narration.spoken_spans
    places it (its anchor slot's cut, the rate with its pauses), its words at narration.word_sec."""
    from app.p4_planning import narration as nar

    v = nar.stored(plan)
    if not v or not v.get("sentences"):
        return None
    _, slots, _, ck, _ = nar.context(db, plan)
    sents = nar._sentences_of(v, slots)
    texts = [s["text"] for s in sents]
    out = []
    for text, span in zip(texts, nar.spoken_spans(nar.groups_of(sents), texts, ck), strict=True):
        t = span[0] if span else None
        for w in text.split() if t is not None else []:
            d = nar.word_sec(w, ck.lang, ck.budget.rate, ck.cfg)
            out.append([w, round(t, 3), round(t + d, 3)])
            t += d
    return out or None


def in_use_footage(db: Session, brief: Brief) -> bool | None:
    """Whether the project's library has a clip that may open the ad: product in use and identifiable.

    Reads selection.json hook_in_use; None without the rule."""
    sel = load_settings("selection")
    if "hook_in_use" not in sel.items:
        return None
    from app.p4_planning.rules import hook_eligible

    rule = sel.get("hook_in_use")
    return any(hook_eligible(c.tags, rule) for c in library_clips(db, brief.project_id))


def take_words(meta: dict | None) -> list | None:
    """The voiceover take's words on the output timeline, while they still match the current narration.

    The words are plan_meta.audio.subtitles.words, which the render times headlines to. They count only while they
    say plan_meta.voiceover.sentences word for word; after a narration edit the take is stale, audio rebuilds it
    before any render, and the text checks fall back to the cut. None without a current take.

    A rejected take (plan_meta.audio.voiceover.rejected, or generated false) is never current: its subtitles stay in
    plan_meta.audio for the record but do not time a headline. The comparison keeps each word's trailing
    punctuation (. , ; : ? !), because turning a comma into a full stop changes the pause and how the render splits
    sentences; only the last mark of the read is ignored."""
    au, vo = (meta or {}).get("audio") or {}, (meta or {}).get("voiceover") or {}
    take = au.get("voiceover") or {}
    if take.get("rejected") or take.get("generated") is False:
        return None
    words = (au.get("subtitles") or {}).get("words") or [] if au.get("subtitle_source") == "voiceover" else []

    def keys(text: str) -> list[str]:  # ElevenLabs delivery tags ("[excited]") are never spoken words
        text = re.sub(r"\[[^\]]*\]", " ", text)
        out = []
        for w in text.split():
            k = "".join(c for c in w.lower() if c.isalnum())
            tail = w.rstrip("\"'’”)»")
            mark = tail[-1] if tail and tail[-1] in ".,;:?!" else ""
            if k:
                out.append(k + mark)
            elif mark and out:  # a mark the aligner split off as its own token belongs to the word before
                out[-1] += mark
        if out:  # the read's closing mark changes no pause (nothing follows), and aligners may drop it
            out[-1] = out[-1].rstrip(".,;:?!")
        return out

    said = keys(" ".join(str(w[0]) for w in words))
    script = keys(" ".join(x.get("text") or "" for x in vo.get("sentences") or []))
    return words if said and said == script else None


def settings_versions() -> dict[str, str]:
    out = {}
    for n in SETTINGS_USED:
        try:
            out[n] = load_settings(n).version
        except FileNotFoundError:  # edit_tools.json is optional
            continue
    return out


def _default_profile(cat: Catalog, brief: Brief) -> str | None:
    from app.p4_planning.treatments import profile_for

    return profile_for(cat, brief.goal, list(brief.content_types or []))


def build_plan_job(plan_id: int) -> None:
    """RQ entry point."""
    db = SessionLocal()
    try:
        plan = db.get(Plan, plan_id)
        if plan is None:
            return
        plan.plan_meta = {**(plan.plan_meta or {}), "status": "planning"}
        db.commit()
        build_plan(db, plan)
    except Exception as e:
        db.rollback()
        log.error("planning %s failed: %s", plan_id, traceback.format_exc())
        plan = db.get(Plan, plan_id)
        if plan is not None:
            plan.plan_meta = {**(plan.plan_meta or {}), "status": "failed", "error": str(e)[:2000]}
            db.commit()
    finally:
        db.close()


# ----------------------------------------------------------------------------- storyboard (UC10–UC12)
def plan_slots(db: Session, plan: Plan) -> list[tuple[Sequence, Slot]]:
    return list(db.execute(
        select(Sequence, Slot).join(Slot, Slot.sequence_id == Sequence.sequence_id)
        .where(Sequence.plan_id == plan.plan_id).order_by(Sequence.order_index, Slot.order_index)
    ).all())


def planned_from_db(db: Session, plan: Plan, with_measure: bool = True) -> list[PlannedSlot]:
    tslots = (plan.plan_meta or {}).get("template", {}).get("slots", [])
    project_id = db.get(Brief, plan.brief_id).project_id
    infos = {c.clip_id: c for c in library_clips(db, project_id)}
    pins = {int(k): (v["name"], v["clip_id"]) for k, v in (plan.plan_meta or {}).get("pins", {}).items()}
    measure = measurer(db, project_id) if with_measure else None
    rows = plan_slots(db, plan)
    out = []
    for i, (seq, s) in enumerate(rows):
        c = infos.get(s.clip_id)
        if c is None:  # clip excluded after planning: keep it visible as an error through the role score check
            clip = db.get(Clip, s.clip_id)
            c = ClipInfo(s.clip_id, clip.shot_id, 0, clip.start_time, clip.end_time, clip.description or "",
                         clip.tags or {}, {}, {}, None, None,
                         excluded=exclusions_of(db.get(Media, db.get(Shot, clip.shot_id).media_id)))
        spec = tslots[i] if i < len(tslots) else {"min_sec": 0.0, "max_sec": 1e9}
        for_clip = rationale_clip(plan, s)
        out.append(PlannedSlot(index=i, sequence_index=seq.order_index, role=seq.role, clip_id=s.clip_id,
                               shot_id=c.shot_id, clip_start=c.start, clip_end=c.end, in_point=s.in_point,
                               out_point=s.out_point, min_sec=spec["min_sec"], max_sec=spec["max_sec"],
                               role_score=c.role_scores.get(spec.get("rank_role") or seq.role, 0.0), tags=c.tags,
                               valence=c.valence, dominant_emotion=c.dominant_emotion, on_screen_text=s.on_screen_text,
                               measure=measure(s.clip_id, s.in_point, s.out_point) if measure else None,
                               pinned=pin_of(pins, i, s.clip_id), edit=s.edit, rationale_for_clip=for_clip,
                               beat=spec.get("beat"), callback_of=spec.get("callback_of"), number=spec.get("number"),
                               callback_distinct=bool(spec.get("callback_distinct")),
                               media_id=c.media_id or None, hook_yes=list(c.hook_yes), speech=c.speech,
                               source=c.source, dup_group=c.dup_group,
                               sentences=list(c.sentences) if spec.get("source_audio") else None,
                               excluded=list(c.excluded), stretch=c.stretch, description=c.description,
                               screen_shows=c.screen_shows))
    if with_measure and out and out[-1].role == "closing" and len(tslots) == len(out) \
            and "closing_action" in load_settings("selection").items:
        out[-1].fit = stored_closing_fit(db, plan, out[-1])
    if with_measure and "still_window" in load_settings("selection").items:
        add_still(db, plan, out)
    return out


def add_still(db: Session, plan: Plan, out: list[PlannedSlot]) -> None:
    """Set each stored slot's longest still run in its visible window (PQ-7 no_still), from the motion profile.

    The last closing slot is measured up to its end card."""
    sm = load_settings("selection").get("measure_labels")["static_max"]
    ec = render_ctx(db, db.get(Brief, plan.brief_id), plan)["end_card"] if out else None
    for s in out:
        prof = stored_motion(db.get(Clip, s.clip_id))
        if prof is None:
            continue
        cut = end_card_cut(s, ec, sum(x.length for x in out)) if s is out[-1] and s.role == "closing" else 0.0
        s.still_sec = still_run(prof[1], prof[0], s.clip_start, s.in_point, s.length - cut, sm, prof[2])


def stored_closing_fit(db: Session, plan: Plan, last: PlannedSlot) -> dict | None:
    """closing_action stats of a stored plan's closing window (its in point as stored)."""
    prof = motion_profiler(db, db.get(Brief, plan.brief_id).project_id)(last.clip_id)
    if not prof:
        return None
    brief = db.get(Brief, plan.brief_id)
    cut = end_card_cut(last, render_ctx(db, brief, plan)["end_card"], plan.total_sec)
    sel = load_settings("selection")
    st = closing_stats(prof[1], prof[0], last.clip_start, last.in_point, last.length - cut,
                       sel.get("measure_labels")["static_max"], prof[2], prof[3],
                       **closing_kwargs(sel.get("closing_action")))
    return {**st, "ok": None} if st else None


def rationale_clip(plan: Plan, slot: Slot) -> int | None:
    """The clip a model-written edit rationale was written for: the ``for_clip`` stamp, or for plans built before the
    stamp the clip before the first replacement (change log) after the slot's last edit change."""
    e = slot.edit or {}
    if e.get("source") != "model" or not e.get("rationale"):
        return None
    if e.get("for_clip") is not None:
        return int(e["for_clip"])
    first = None
    for entry in (plan.plan_meta or {}).get("change_log", []):
        if entry.get("slot_id") != slot.slot_id:
            continue
        if entry.get("action") == "edit_treatment":
            first = None
        elif entry.get("action") == "replace_clip" and first is None:
            first = entry.get("before")
    return first


def target_sec_of(plan: Plan, brief: Brief) -> float:
    """The length a plan is checked against: a cutdown's own target (plan_meta.cutdown), else the brief's."""
    return float(((plan.plan_meta or {}).get("cutdown") or {}).get("target_sec") or brief.target_sec)


def script_copy_issues(db: Session, plan: Plan, brief: Brief) -> list[dict]:
    """Copy warnings on the stored voiceover script (selection.json script_copy; p4_planning.script_check, pure).

    Flags false cause links, filler, words of the project's visual vocabulary that the clips under a sentence do
    not show, and a set sibling's lead fact in the first half. Rows are at script_copy.level (warning): they point
    the editor at a line and never block. No script, no rows."""
    from app.p4_planning import narration as nar
    from app.p4_planning import script_check as sc
    from app.p4_planning import set_variety as sv
    from app.p4_planning.audio import language as langmod

    v = nar.stored(plan)
    sents = [x for x in (v or {}).get("sentences") or [] if str(x.get("text") or "").strip()]
    if not sents:
        return []
    sel = load_settings("selection")
    cfg = sel.get(sc.SETTING)
    project = db.get(Project, brief.project_id)
    slots = plan_slots(db, plan)
    clips = {c.clip_id: c for c in db.query(Clip).filter(Clip.clip_id.in_([s.clip_id for _, s in slots
                                                                           if s.clip_id is not None]))}
    slot_text = [[(clips[s.clip_id].description or "") if s.clip_id in clips else "", s.on_screen_text or ""]
                 for _, s in slots]
    meta = plan.plan_meta or {}
    req = meta.get("requested") or {}
    label = req.get("hook_set") or (meta.get("variant") or {}).get("hook_set")
    sibs = [(pid, rec["lead_fact"]) for pid, rec in sv.siblings(
        db.query(Plan).filter(Plan.brief_id.in_(select(Brief.brief_id).where(Brief.project_id == brief.project_id))),
        label, plan.plan_id) if rec.get("lead_fact")] if label else []
    lc = library_clips(db, brief.project_id)
    anchors = [(x.get("anchor") or {}).get("slot") for x in sents]
    ctx = sc.CopyContext(
        langmod.resolve(brief).code, [str(x["text"]).strip() for x in sents], sc.covers_of(anchors, slot_text),
        [str(k) for k in [*(getattr(project, "facts", None) or []), brief.product_name, brief.brand_name,
                          brief.cta_text, req.get("lead_fact")] if k],
        sc.vocabulary([getattr(c, "description", None) for c in lc], cfg, "en"), req.get("lead_fact"),
        brief.cta_text, sibs)
    out = []
    for r in sc.copy_warnings(ctx, cfg):
        n = r["sentence"]
        at = next((a for a in reversed(anchors[:n]) if a is not None), None) if n else None
        where = [at - 1] if at and at <= len(slots) else []  # plan positions, as check_plan's
        out.append({"rule": f"script_{r['rule']}", "level": cfg["level"], "slots": where,
                    "message": (f"sentence {n}: " if n else "") + r["detail"], "source": sel.source(sc.SETTING),
                    "ref": "selection.json script_copy; p4_planning/script_check.py; docs/plan/08 P4"})
    return out


def window_override_issues(db: Session, plan: Plan) -> list[dict]:
    """One info row per logged plan_meta.window_overrides record, with its take evidence, for recheck.

    A record is marked retired when the stored script before its sentence is no longer the recorded text. A plan
    without the key gets no rows."""
    from app.p4_planning import narration as nar

    recs = (plan.plan_meta or {}).get("window_overrides") or []
    if not recs:
        return []
    v = nar.stored(plan) or {}
    texts = [str(x.get("text") or "").strip() for x in v.get("sentences") or []]
    ids = {n: s.slot_id for n, (_, s) in enumerate(plan_slots(db, plan), start=1)}
    out = []
    for o in recs:
        n = o.get("sentence") or 0
        live = o.get("texts") == texts[:n]
        out.append({"rule": "window_override", "level": "info", "slots": [ids[o["slot"]]] if o.get("slot") in ids
                    else [], "message": f"sentence {n} on slot {o.get('slot')}: the estimator's window prediction "
                    f"is corrected by take evidence ({o.get('take')}): the read before it reached "
                    f"{o.get('measured_sec')} s where the estimate said {o.get('predicted_sec')} s; "
                    f"{o.get('reason')} (by {o.get('by')})" + ("" if live else "; retired: the script before it "
                                                                         "changed, the estimate applies"),
                    "source": "manager decision 2026-12-13 (plan 159, take evidence)",
                    "ref": "narration.window_override_of; F3x5 planning concepts (window override)"})
    return out


def recheck(db: Session, plan: Plan) -> list[dict]:
    brief = db.get(Brief, plan.brief_id)
    planned = planned_from_db(db, plan)
    meta = plan.plan_meta or {}
    issues = [i.as_dict() for i in check_plan(planned, target_sec_of(plan, brief), meta.get("category_terms"),
                                              distinct_words=meta.get("distinct_setting_words"),
                                              **check_kwargs(db, brief, plan))]
    # R9: model-written and user-edited (UC12) on-screen text, warnings only
    issues += [i.as_dict() for i in cc.plan_text_issues(planned, cc.for_plan(brief, db.get(Project, brief.project_id)))]
    from app.p4_planning.claim_check import claim_issues  # stored answers, at their author's level

    issues += claim_issues(meta.get("claim_check"), [(s.slot_id, k, s.on_screen_text)
                                                     for k, (_, s) in enumerate(plan_slots(db, plan))])
    issues += window_override_issues(db, plan)
    issues += set_recheck(db, plan, brief, planned)  # set_variety (Ç-92)
    issues += script_copy_issues(db, plan, brief)  # the spoken script's copy, warnings
    from app.p4_planning.render_mirror import mirror_issues  # render QA checks, mirrored at plan time

    issues += mirror_issues(db, plan, brief, planned)
    plan.plan_meta = {**(plan.plan_meta or {}), "issues": issues}
    plan.total_sec = round(sum(p.length for p in planned), 3)
    return issues


def template_differences(db: Session, plan: Plan) -> dict:
    """The plan-time template rebuilt at the current settings (build_template with the stored concept and pacing, the
    end-card cut, callback_if_short, as build_plan makes it) against plan_meta.template: {field: [stored, now]} per
    differing field or slot field; {} when the current settings would give the same template."""
    brief = db.get(Brief, plan.brief_id)
    meta = plan.plan_meta or {}
    con = meta.get("concept") or {}
    rctx = render_ctx(db, brief, plan)
    t = build_template(db, brief, plan.channel, con.get("pacing"), con.get("concept"), rctx["end_card"])
    card = render_ctx(db, brief, plan, grid=t.grid)["end_card"]
    t = tpl.with_end_cut(t, lambda d: end_card_cut_len(d, card, t.target_sec))
    t = callback_if_short(t, library_clips(db, brief.project_id), load_settings("selection"))
    now, old = t.as_dict(), meta.get("template") or {}
    out = {k: [old.get(k), now.get(k)] for k in ("source", "roles", "target_sec") if old.get(k) != now.get(k)}
    a, b = old.get("slots") or [], now["slots"]
    if len(a) != len(b):
        out["slots"] = [len(a), len(b)]
        return out
    for k, (x, y) in enumerate(zip(a, b, strict=True)):
        d = {f: [x.get(f), y.get(f)] for f in sorted(set(x) | set(y)) if x.get(f) != y.get(f)}
        if d:
            out[f"slot {k + 1}"] = d
    return out


def manual_concept_change(plan: Plan) -> dict | None:
    """The last change_log concept_change (UC12) that explains the plan's current concept, for PQ-14.

    It must have a non-empty reason and its result must be the plan's concept and hook angle now; None otherwise."""
    meta = plan.plan_meta or {}
    con = meta.get("concept") or {}
    for e in reversed(meta.get("change_log") or []):
        if e.get("action") != "concept_change":
            continue
        to = e.get("to") or {}
        ok = (str(e.get("reason") or "").strip() and to.get("concept") == con.get("concept")
              and to.get("hook_angle", con.get("hook_angle")) == con.get("hook_angle"))
        return {k: e.get(k) for k in ("from", "to", "reason", "at")} if ok else None
    return None


def take_say_show_errors(db: Session, plan: Plan, words: list) -> list[str]:
    """Run the render QA check N-13 say_show (p5_render.qa.n13_say_show) on the take, as the render calls it.

    Uses the take's words and the plan's slots on the output timeline, up to the end card (end_card_cut, as
    text_windows). Returns one message per take sentence whose fact is not shown long enough; [] when it passes or
    does not apply."""
    from app.p4_planning.narration import say_show_facts
    from app.p5_render.qa import n13_say_show

    brief = db.get(Brief, plan.brief_id)
    project = db.get(Project, brief.project_id)
    planned = planned_from_db(db, plan)
    t, slots = 0.0, []
    for p in planned:
        slots.append({"clip_id": p.clip_id, "output_in": t, "output_out": t + p.length})
        t += p.length
    cut = end_card_cut(planned[-1], render_ctx(db, brief, plan)["end_card"], t) if planned else 0.0
    sel = load_settings("selection").get("say_show")
    cids = [s["clip_id"] for s in slots if s["clip_id"] is not None]
    shows = {c.clip_id: ((c.tags or {}).get("features_visible") if "features_visible" in (c.tags or {}) else None)
             for c in db.query(Clip).filter(Clip.clip_id.in_(cids))} if cids else {}
    r = n13_say_show({"slots": slots}, words, t - cut if cut > 0 else None,
                     say_show_facts(sel, getattr(project, "facts", None)), shows,
                     (plan.plan_meta or {}).get("say_show_overrides"), load_settings("qa").get("naturalness")["n13"],
                     sel.get("clause_marks"))
    if r.get("pass") is not False:
        return []
    return [f"sentence {row.get('sentence')}: '{row.get('fact')}' is shown {row.get('share')} of its spoken time "
            f"(at least {row.get('min_share')})" for row in r.get("rows") or [] if row.get("pass") is False]


# PQ-14: the clips were scored and chosen under these settings, so a plan whose stamp differs in any of them needs a
# rebuild, never a re-stamp. templates is covered by template_differences; selection, edit_tools and text_styles are
# rule checks the recheck repeats, so they can be re-stamped.
REBUILD_SETTINGS = ("role_weights", "feature_scoring", "llm", "clip_rules")


def rebase_versions(db: Session, plan: Plan, user_id: int | None, reason: str) -> dict:
    """Re-stamp plan_meta.settings_versions at the current settings without touching the editor's work (PQ-14).

    Slots, clips, headlines and script stay as they are; the stamp is applied only if the plan passes unchanged:
    recheck has no error, the narration passes its gate (below) and the current settings give the same template
    (template_differences). Otherwise nothing is stamped and the result names every error and differing field. A
    stamp is logged as change_log rebase_versions with from/to and the reason (R6/R8).

    A stamp is refused when a generation setting differs (REBUILD_SETTINGS; listed in result "rebuild"). An approved
    plan is re-stamped in place: status, approval and timing stay, so R10 storyboard_review_seconds does not move;
    on any error it stays approved and nothing is stamped. The audio module's narration fingerprint and music
    timeline are untouched.

    Narration gate (result "gate"): with a current take (take_words) the narration is judged on the take as the
    render judges it, by the recheck and by N-13 say_show on the take words (take_say_show_errors). The pre-take
    estimate (narration.validate, pure code, stored claim answers kept, no model call) runs only without a take,
    because after a take and a post-take fit it would measure an estimate the take has replaced. "gate" is "take",
    "estimate" or None without narration.

    A template the current settings cannot rebuild (ValueError, e.g. a concept no longer offered for the goal) is a
    reported difference, never a stamp, unless the concept comes from a manual concept_change logged with a reason
    (manual_concept_change). Then the versions are stamped if every other condition holds, and the difference is
    reported in "known" and logged with the stamp."""
    from app.p4_planning import narration as nar

    if plan.status not in ("draft", "approved"):
        raise PlanningError(f"a {plan.status} plan is not rebased (PQ-14)")
    old = dict((plan.plan_meta or {}).get("settings_versions") or {})
    new = settings_versions()
    out = {"plan_id": plan.plan_id, "from": old, "to": new, "stamped": False,
           "changed": {k: [old.get(k), new.get(k)] for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)},
           "errors": [f"{i['rule']}: {i['message']}" for i in recheck(db, plan)
                      if blocks(i["level"]) and i["rule"] != "say_show_take"]}  # judged below (take gate)
    out["rebuild"] = [k for k in REBUILD_SETTINGS if k in out["changed"]]
    if out["rebuild"]:
        out["errors"].append(f"rebuild needed: the clips were chosen under other {', '.join(out['rebuild'])} settings")
    v = nar.stored(plan)
    out["gate"] = None
    words = take_words(plan.plan_meta) if v and v.get("sentences") else None
    if words:
        out["gate"] = "take"
        out["errors"] += [f"say_show (take): {e}" for e in take_say_show_errors(db, plan, words)]
    elif v and v.get("sentences"):
        out["gate"] = "estimate"
        _, slots, _, ck, _ = nar.context(db, plan)
        ck.require_tags = v.get("source") != "user"  # as accepted: UC12 editor scripts carry no delivery tag
        out["errors"] += [f"narration: {e}" for e in nar.critical({"sentences": nar._sentences_of(v, slots)}, ck)]
    out["known"] = {}
    try:
        out["differs"] = template_differences(db, plan)
    except ValueError as ex:  # the current settings cannot build this plan's template: a difference, not a pass
        diff = {"template": [None, f"not rebuilt at the current settings: {ex}"]}
        cc = manual_concept_change(plan)
        if cc is not None:  # the editor chose this concept, logged with a reason: a known difference
            out["differs"], out["known"] = {}, {**diff, "concept_change": cc}
        else:
            out["differs"] = diff
    if not out["errors"] and not out["differs"]:
        out["stamped"] = True
        if out["changed"]:
            plan.plan_meta = {**(plan.plan_meta or {}), "settings_versions": new}
            take_at = ((plan.plan_meta or {}).get("audio") or {}).get("built_at") if out["gate"] == "take" else None
            _log(plan, user_id, "rebase_versions", **{"from": old, "to": new}, gate=out["gate"],
                 **({"take_built_at": take_at} if take_at else {}),
                 **({"known_differences": out["known"]} if out["known"] else {}), **_why(reason))
    db.commit()
    return out


def _why(reason: str | None) -> dict:
    """The editor's optional reason for a change-log entry (R6/R8), under the same key replace_clip uses.

    Empty when no reason is given."""
    return {"reason": reason.strip()} if reason and reason.strip() else {}


def _log(plan: Plan, user_id: int | None, action: str, **detail) -> None:
    meta = dict(plan.plan_meta or {})
    meta["change_log"] = [*meta.get("change_log", []), {"at": now_iso(), "user_id": user_id, "action": action,
                                                         **detail}]
    plan.plan_meta = meta


def _require_draft(plan: Plan) -> None:
    if plan.status != "draft":
        raise PlanningError("the plan is approved; reopen it before changing the storyboard (C4)")


def mark_opened(db: Session, plan: Plan) -> None:
    timing = dict((plan.plan_meta or {}).get("timing", {}))
    if "storyboard_opened" not in timing and (plan.plan_meta or {}).get("status") == "ready":
        timing["storyboard_opened"] = now_iso()
        plan.plan_meta = {**(plan.plan_meta or {}), "timing": timing}
        db.commit()


_UNSET = object()


def slot_ctx(db: Session, plan: Plan, slot: Slot, text: str | None) -> SlotCtx:
    rows = plan_slots(db, plan)
    i = next(k for k, (_, s) in enumerate(rows) if s.slot_id == slot.slot_id)
    return SlotCtx(i + 1, rows[i][0].role, bool((text or "").strip()), i == len(rows) - 1)


def check_edit(db: Session, plan: Plan, slot: Slot, edit: dict | None, text: str | None) -> dict | None:
    """Validate storyboard edit decisions with the same catalog rules as the model's; errors → PlanningError."""
    if edit is None:
        return None
    cat = load_catalog()
    if cat is None:
        raise PlanningError("no edit tool catalog is installed")
    brief = db.get(Brief, plan.brief_id)
    terms = list(load_settings("selection").get("claim_terms"))
    block = {"treatments": edit.get("treatments") or [], "transition_out": edit.get("transition_out"),
             "rationale": edit.get("rationale")}
    errs = _validate_slot_edit(cat, block, slot_ctx(db, plan, slot, text), brief.goal, terms)
    others = [s.edit for _, s in plan_slots(db, plan) if s.slot_id != slot.slot_id]
    errs += per_video_errors(cat, [*others, block])
    if errs:
        raise PlanningError("; ".join(errs[:4]))
    kept, _ = clean_slot_edit(cat, block, slot_ctx(db, plan, slot, text), brief.goal, terms)
    return {**kept, "source": "user", "catalog_version": cat.version, "for_clip": slot.clip_id}


def edit_options(db: Session, plan: Plan) -> dict:
    """Panel contract: per slot the catalog tools the storyboard may pick (code-filtered by role and goal)."""
    from app.p4_planning.treatments import BOUNDARY, SLOT, VIDEO, tools_for

    cat = load_catalog()
    if cat is None:
        return {"catalog_version": None, "tools": {}, "slots": []}
    brief = db.get(Brief, plan.brief_id)
    rows = plan_slots(db, plan)
    tools = {k: {"scope": v.get("scope"), "label": v.get("label"), "hint": v.get("hint"),
                 "params": v.get("params") or {}, "max_per_video": v.get("max_per_video"),
                 "conflicts": v.get("conflicts") or []} for k, v in cat.tools.items()}
    for t in tools.values():
        for spec in t["params"].values():
            if spec.get("type") == "enum" and isinstance(spec.get("values"), str):
                spec["values"] = cat.enums.get(spec["values"], [])
    return {"catalog_version": cat.version, "goal": brief.goal, "max_treatments_per_slot": cat.max_per_slot,
            "profile": (plan.plan_meta or {}).get("edit", {}).get("profile"), "profiles": sorted(cat.profiles),
            "tools": tools, "video_tools": tools_for(cat, VIDEO, None, brief.goal),
            "slots": [{"slot_id": s.slot_id, "index": i, "role": seq.role,
                       "treatments": tools_for(cat, SLOT, seq.role, brief.goal),
                       "transitions": [] if i == len(rows) - 1 else tools_for(cat, BOUNDARY, None, brief.goal)}
                      for i, (seq, s) in enumerate(rows)]}


REPLACED = "User replaced clip {old} with {new} (UC11)"
MODEL_PART = "Model rationale for clip "


def model_rationale(text: str | None, clip_id: int) -> tuple[int, str]:
    """(clip, text) of the model's selection rationale inside a slot rationale, also after earlier replacements."""
    t = text or ""
    if t.startswith("User replaced clip ") and MODEL_PART in t:
        rest = t[t.index(MODEL_PART) + len(MODEL_PART):]
        head, _, body = rest.partition(": ")
        if head.isdigit():
            return int(head), body
    return clip_id, t


def replaced_rationale(text: str | None, old: int, new: int, reason: str | None = None) -> str:
    """R8: SLOT.rationale after a clip replacement (UC11), written by code: who changed what, the editor's reason if
    given, and the model's rationale kept for the clip it was written for; back on the model's clip it is restored."""
    m_clip, m_text = model_rationale(text, old)
    if new == m_clip:
        return m_text
    why = f": {reason.strip()}" if reason and reason.strip() else ""
    return f"{REPLACED.format(old=old, new=new)}{why}. {MODEL_PART}{m_clip}: {m_text}"


def update_slot(db: Session, plan: Plan, slot: Slot, user_id: int, clip_id: int | None = None,
                on_screen_text: str | None = None, in_point: float | None = None, edit=_UNSET,
                reason: str | None = None, allow_shorter: bool = False) -> None:
    """UC11 replace clip, UC12 edit on-screen text, trim (in point), edit decisions. Each change →
    FEEDBACK + change log (R6).

    A replacement clip shorter than the slot is refused with the shortfall named, so the ad is never shortened
    silently. With ``allow_shorter`` and a reason the slot takes the clip's length and the change log carries
    slot_shortened {from_sec, to_sec}."""
    _require_draft(plan)
    suggested = (plan.plan_meta or {}).get("suggested", {}).get(str(slot.slot_id))
    replaced = clip_id is not None and clip_id != slot.clip_id
    if replaced:
        new = db.get(Clip, clip_id)
        if new is None or new.library_status != "included":
            raise PlanningError("clip not found in the library or excluded")
        shot = db.get(Shot, new.shot_id)
        media = db.get(Media, shot.media_id)
        brief = db.get(Brief, plan.brief_id)
        if media.project_id != brief.project_id:
            raise PlanningError("clip belongs to another project")
        length = slot.out_point - slot.in_point
        short = round(length - (new.end_time - new.start_time), 3)
        if short > 1e-3 and not (allow_shorter and reason and reason.strip()):
            raise PlanningError(f"clip {clip_id} is {new.end_time - new.start_time:.3f} s, {short:.3f} s shorter than "
                                f"the slot ({length:.3f} s): pick a longer clip, or replace it with allow_shorter and "
                                "a reason (the slot and the ad get shorter)")
        old = slot.clip_id
        role = db.get(Sequence, slot.sequence_id).role
        in_p, _ = choose_in_point(new.start_time, new.end_time, length, role, anchors_of(new.rationales))
        slot.clip_id, slot.in_point = clip_id, in_p
        slot.out_point = round(min(new.end_time, in_p + length), 3)
        rat = {"before": slot.rationale, "after": replaced_rationale(slot.rationale, old, clip_id, reason)}
        slot.rationale = rat["after"]
        db.add(Feedback(slot_id=slot.slot_id, suggested_clip_id=suggested, selected_clip_id=clip_id,
                        type="replace_clip"))
        extra = {"reason": reason.strip()} if reason and reason.strip() else {}
        if short > 1e-3:
            extra["slot_shortened"] = {"from_sec": round(length, 3), "to_sec": round(slot.out_point - in_p, 3)}
        _log(plan, user_id, "replace_clip", slot_id=slot.slot_id, before=old, after=clip_id, rationale=rat, **extra)
    if on_screen_text is not None and (on_screen_text.strip() or None) != slot.on_screen_text:
        before = slot.on_screen_text
        slot.on_screen_text = on_screen_text.strip() or None
        db.add(Feedback(slot_id=slot.slot_id, suggested_clip_id=suggested, selected_clip_id=slot.clip_id,
                        type="edit_text"))
        _log(plan, user_id, "edit_text", slot_id=slot.slot_id, before=before, after=slot.on_screen_text,
             **_why(reason))
        from app.p4_planning import claim_check  # the editor's headline is checked too; a claim only warns

        claims = claim_check.for_brief(db, db.get(Brief, plan.brief_id))
        if claims.enabled:
            if slot.on_screen_text:
                claims.check([claim_check.Line("headline", 0, slot.on_screen_text)], "editor")
            plan.plan_meta = claim_check.store_headline(plan.plan_meta, slot.slot_id, slot.on_screen_text, claims,
                                                        "editor")
    if in_point is not None and abs(in_point - slot.in_point) > 1e-6:
        length = slot.out_point - slot.in_point
        clip = db.get(Clip, slot.clip_id)
        if in_point < clip.start_time - 1e-6 or in_point + length > clip.end_time + 1e-6:
            raise PlanningError(f"in point must keep the slot inside the clip ({clip.start_time:.2f}–"
                                f"{clip.end_time - length:.2f} s), Table 3.5 editing rule 2")
        before = [slot.in_point, slot.out_point]
        slot.in_point, slot.out_point = round(in_point, 3), round(in_point + length, 3)
        db.add(Feedback(slot_id=slot.slot_id, suggested_clip_id=suggested, selected_clip_id=slot.clip_id,
                        type="trim"))
        _log(plan, user_id, "trim", slot_id=slot.slot_id, before=before, after=[slot.in_point, slot.out_point],
             **_why(reason))
    if replaced and edit is _UNSET:
        note = fresh_edit(db, plan, slot, user_id)  # the new clip gets its own edit decisions
        _annotate(plan, "replace_clip", slot.slot_id, edit_suggest=note)
    if edit is not _UNSET:
        new = check_edit(db, plan, slot, edit, slot.on_screen_text)
        if _edit_changed(new, slot.edit, edit):
            before = slot.edit
            slot.edit = new
            db.add(Feedback(slot_id=slot.slot_id, suggested_clip_id=suggested, selected_clip_id=slot.clip_id,
                            type="edit_treatment"))
            why = (reason or "").strip() or ("the editor cleared the decisions: the profile recipe applies"
                                             if new is None else "")
            _log(plan, user_id, "edit_treatment", slot_id=slot.slot_id, before=before, after=new,
                 **({"reason": why} if why else {}))  # N-8: no after null without a reason
            if "edit" not in (plan.plan_meta or {}):
                plan.plan_meta = {**(plan.plan_meta or {}), "edit": {"video": {}, "slots": {}}}
            sync_edit_meta(db, plan)
    db.flush()
    sync_text_chips(db, plan)
    sync_story_state(db, plan)
    recheck(db, plan)
    db.commit()


def _annotate(plan: Plan, action: str, slot_id: int, **detail) -> None:
    """Add detail to the latest change-log entry of ``action`` on ``slot_id`` (R8: the swap carries its outcome)."""
    meta = dict(plan.plan_meta or {})
    entries = list(meta.get("change_log", []))
    for i in range(len(entries) - 1, -1, -1):
        if entries[i].get("action") == action and entries[i].get("slot_id") == slot_id:
            entries[i] = {**entries[i], **detail}
            break
    plan.plan_meta = {**meta, "change_log": entries}


def earlier_model_edit(plan: Plan, slot: Slot) -> dict | None:
    """The latest model edit this slot had for its current clip, from the change log (edit_suggested before/after):
    swapping back to a clip restores the decisions written for it instead of asking again."""
    for e in reversed((plan.plan_meta or {}).get("change_log", [])):
        if e.get("slot_id") != slot.slot_id or e.get("action") not in ("edit_suggested", "edit_retargeted"):
            continue
        for x in (e.get("after"), e.get("before")):
            if isinstance(x, dict) and x.get("source") == "model" and x.get("for_clip") == slot.clip_id:
                return x
    return None


def fresh_edit(db: Session, plan: Plan, slot: Slot, user_id: int | None, force: bool = False) -> dict:
    """Have the model rewrite a slot's edit decisions for its new clip after a replacement (UC11, edit_suggest).

    The editor's own decisions (source user) stay, a model edit written for this clip stays, and one written for it
    earlier is restored from the change log. ``force`` (the editor asks for it, POST /slots/{id}/suggest-edit) skips
    these keeps. A stored suggestion is logged as edit_suggested (before/after, dropped tools with their reason); the
    returned note goes into the replace_clip entry. If the model call fails, code moves the stale decisions to the
    new clip (edit_suggest.retarget, G5; logged as edit_retargeted with a reason per change); a slot without
    decisions keeps the profile recipe."""
    from app.p4_planning import edit_suggest

    e = slot.edit
    if not force:
        if e is not None and e.get("source") == "user":
            return {"status": "kept", "reason": "the editor's own edit decisions stay"}
        if e is not None and (e.get("for_clip") or rationale_clip(plan, slot)) == slot.clip_id:
            return {"status": "kept", "reason": f"the edit was written for clip {slot.clip_id}"}
        if (back := earlier_model_edit(plan, slot)) is not None:
            slot.edit = back
            _log(plan, user_id, "edit_suggested", slot_id=slot.slot_id, before=e, after=back, restored=True)
            sync_edit_meta(db, plan)
            return {"status": "restored", "for_clip": slot.clip_id}
    db.flush()
    new, note = edit_suggest.suggest(db, plan, slot)
    if new is None:
        cat = load_catalog()
        old = (e or {}).get("for_clip") or (rationale_clip(plan, slot) if e else None)
        stale = e is not None and e.get("source") != "user" and old not in (None, slot.clip_id)
        if not stale or cat is None or note.get("status") == "skipped":
            return note
        # G5: the old decisions are moved to the new clip by code rather than lost
        new, changes = edit_suggest.retarget(cat, e, old, slot.clip_id,
                                             (db.get(Clip, slot.clip_id).tags or {}).get("direction"))
        slot.edit = new
        _log(plan, user_id, "edit_retargeted", slot_id=slot.slot_id, before=e, after=new, changes=changes,
             model_errors=note.get("errors"))
        sync_edit_meta(db, plan)
        return {"status": "retargeted", "changes": changes, "model_errors": note.get("errors")}
    slot.edit = new
    _log(plan, user_id, "edit_suggested", slot_id=slot.slot_id, before=e, after=new,
         dropped=edit_suggest.dropped_tools(e, new, f"the model wrote the decisions again for clip {slot.clip_id}"),
         **{k: note[k] for k in ("rounds", "errors", "model_version", "llm_logs") if k in note})
    sync_edit_meta(db, plan)
    return {"status": "stored", "model_version": note.get("model_version")}


def suggest_slot_edit(db: Session, plan: Plan, slot: Slot, user_id: int) -> dict:
    """The editor asks the model for this slot's edit decisions again (any slot, e.g. one cleared to the recipe)."""
    _require_draft(plan)
    note = fresh_edit(db, plan, slot, user_id, force=True)
    db.flush()
    recheck(db, plan)
    db.commit()
    return note


def sync_replaced_rationales(db: Session, plan: Plan, user_id: int) -> list[int]:
    """Plans whose clips were replaced before rationales were rewritten (R8): apply ``replaced_rationale`` from the
    change log (the clip before the first replacement, the last reason). Draft only; logged as rationale_sync."""
    _require_draft(plan)
    done = []
    log = (plan.plan_meta or {}).get("change_log", [])
    for _, s in plan_slots(db, plan):
        swaps = [e for e in log if e.get("slot_id") == s.slot_id and e.get("action") == "replace_clip"]
        if not swaps or (s.rationale or "").startswith("User replaced clip ") or "rationale" in swaps[-1]:
            continue
        first = swaps[0]["before"]
        reason = next((e["reason"] for e in reversed(swaps) if e.get("reason")), None)
        after = replaced_rationale(s.rationale, first, s.clip_id, reason)
        if after == s.rationale:
            continue
        before, s.rationale = s.rationale, after
        _log(plan, user_id, "rationale_sync", slot_id=s.slot_id, before=before, after=after)
        done.append(s.slot_id)
    db.commit()
    return done


def approve(db: Session, plan: Plan, user_id: int) -> None:
    """UC10: errors block approval; unchanged slots are recorded as accepted suggestions (R6)."""
    _require_draft(plan)
    issues = recheck(db, plan)
    blocking = [i for i in issues if blocks(i["level"])]  # v1.80 issue_levels: advisory_retry never blocks
    if blocking:
        db.commit()
        raise PlanningError(f"{len(blocking)} error(s) must be fixed before approval: "
                            + "; ".join(i["message"] for i in blocking[:3]))
    changed = {e.get("slot_id") for e in (plan.plan_meta or {}).get("change_log", [])
               if e.get("action") in ("replace_clip", "edit_text", "trim", "edit_treatment")}
    suggested = (plan.plan_meta or {}).get("suggested", {})
    accepted = {(f.slot_id, f.selected_clip_id) for f in db.scalars(
        select(Feedback).join(Slot, Slot.slot_id == Feedback.slot_id).join(Sequence, Sequence.sequence_id ==
                                                                           Slot.sequence_id)
        .where(Sequence.plan_id == plan.plan_id, Feedback.type == "accepted"))}
    for _, s in plan_slots(db, plan):
        # a re-approval after reopen (C4) does not record the same acceptance twice
        if s.slot_id not in changed and (s.slot_id, s.clip_id) not in accepted:
            db.add(Feedback(slot_id=s.slot_id, suggested_clip_id=suggested.get(str(s.slot_id)),
                            selected_clip_id=s.clip_id, type="accepted"))
    plan.status, plan.approved_at = "approved", datetime.now(UTC)
    _log(plan, user_id, "approve")
    timing = dict((plan.plan_meta or {}).get("timing", {}))
    timing["plan_approved"] = plan.approved_at.isoformat()
    plan.plan_meta = {**plan.plan_meta, "timing": timing}
    db.commit()


def _edit_core(e: dict | None) -> tuple | None:
    if e is None:
        return None
    return (repr(e.get("treatments") or []), repr(e.get("transition_out")))


def _edit_changed(new: dict | None, old: dict | None, sent: dict | None) -> bool:
    """A storyboard edit counts as a change when the decisions differ or the editor sent a different rationale."""
    if _edit_core(new) != _edit_core(old):
        return True
    return bool(new and sent and "rationale" in sent
                and (new.get("rationale") or "") != ((old or {}).get("rationale") or ""))


def reopen(db: Session, plan: Plan, user_id: int) -> None:
    """C4 editable project: an approved plan can be reopened; the change is logged."""
    if plan.status != "approved":
        raise PlanningError("only an approved plan can be reopened")
    plan.status, plan.approved_at = "draft", None
    _log(plan, user_id, "reopen")
    db.commit()


def blocking_errors(db: Session, plan: Plan) -> list:
    meta = plan.plan_meta or {}
    brief = db.get(Brief, plan.brief_id)
    return errors(check_plan(planned_from_db(db, plan), target_sec_of(plan, brief), meta.get("category_terms"),
                             distinct_words=meta.get("distinct_setting_words"), **check_kwargs(db, brief, plan)))
