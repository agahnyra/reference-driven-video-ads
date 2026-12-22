"""Audio plan (DB side): AI audio plan (UC07 full, UC09), track selection and custom uploads (UC08), voiceover
script edits (UC12), subtitles. Only audio with a license record is used (R9)."""
from __future__ import annotations

import json
import logging
import math
import statistics
import subprocess
import tempfile
import traceback
from collections import Counter
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core import storage
from app.core.db import SessionLocal
from app.core.llm.base import LLMError
from app.core.llm.registry import get_provider, task_config
from app.core.rules import load_instruction, load_settings
from app.models import AudioFile, AudioItem, AudioPlan, Brief, Clip, Feedback, Plan, Profile, Project, Slot
from app.p1_brief.context import with_brief_context
from app.p4_planning.audio import beats as beatmod
from app.p4_planning.audio import fal_adapter, libraries, music_analysis, music_edit, music_prompt
from app.p4_planning.audio import grid as gridmod
from app.p4_planning.audio import language as langmod
from app.p4_planning.audio import voiceover as vomod
from app.p4_planning.audio.music_edit import (
    MusicEdit,
    duck_expr,
    duck_zones,
    plan_edit,
    prepare_bed,
    speech_intervals,
)
from app.p4_planning.audio.music_edit import ending as music_ending
from app.p4_planning.audio.script import TASK, SlotBrief, validate_audio, voiceover_fact_warnings, write_script
from app.p4_planning.audio.subtitles import Word, build_cues, burn_cues, to_ass, to_srt
from app.p4_planning.audio.tts import TTSUnavailable, get_tts
from app.p4_planning.service import PlanningError, _log, now_iso, plan_slots, recheck

log = logging.getLogger(__name__)


class AudioError(ValueError):
    pass


# ----------------------------------------------------------------------------- helpers
def _audio_plan(db: Session, plan: Plan) -> AudioPlan:
    a = db.scalar(select(AudioPlan).where(AudioPlan.plan_id == plan.plan_id))
    if a is None:
        a = AudioPlan(plan_id=plan.plan_id, mode="manual", source_audio="original",
                      lufs_target=load_settings("render").get("loudness")["lufs_target"])
        db.add(a)
        db.flush()
    return a


def _timeline(db: Session, plan: Plan) -> list[dict]:
    out, t = [], 0.0
    for i, (seq, s) in enumerate(plan_slots(db, plan)):
        ln = round(s.out_point - s.in_point, 3)
        out.append({"number": i + 1, "slot": s, "role": seq.role, "start": round(t, 3), "length": ln})
        t += ln
    return out


def _meta(plan: Plan) -> dict:
    return dict((plan.plan_meta or {}).get("audio", {}))


def _set_meta(plan: Plan, **kv) -> None:
    m = dict(plan.plan_meta or {})
    m["audio"] = {**m.get("audio", {}), **kv}
    plan.plan_meta = m


def script_of(a: AudioPlan) -> dict:
    try:
        return json.loads(a.voiceover_script) if a.voiceover_script else {}
    except json.JSONDecodeError:
        return {}


def require_license(af: AudioFile) -> None:
    """R9: audio without a license record (or with a license that does not allow commercial use) is never used."""
    allowed = load_settings("audio").get("allowed_licenses")
    if not af.license or (af.license not in allowed and af.license not in ("owned", "generated")):
        raise AudioError(f"audio file {af.audio_file_id} has no usable license record ('{af.license}')")
    if af.license in allowed and allowed[af.license]["attribution_required"] and not af.attribution_text:
        raise AudioError(f"audio file {af.audio_file_id}: license '{af.license}' needs an attribution text")


def add_item(db: Session, a: AudioPlan, af: AudioFile, start: float, end: float, level_db: float) -> AudioItem:
    require_license(af)
    it = AudioItem(audio_plan_id=a.audio_plan_id, audio_file_id=af.audio_file_id, start_time=round(start, 3),
                   end_time=round(end, 3), level_db=level_db)
    db.add(it)
    db.flush()
    return it


def items_of(db: Session, a: AudioPlan) -> list[tuple[AudioItem, AudioFile]]:
    return list(db.execute(select(AudioItem, AudioFile).join(AudioFile, AudioItem.audio_file_id ==
                                                             AudioFile.audio_file_id)
                           .where(AudioItem.audio_plan_id == a.audio_plan_id).order_by(AudioItem.start_time)).all())


# ----------------------------------------------------------------------------- UC07 / UC09 AI audio plan
VO_ADDENDUM = "audio_plan_voiceover_slots"  # per-slot lines; audio_plan_voiceover.md is the one read


def script_instruction(brief: Brief | None, narrated: bool = False) -> tuple[str, list[str]]:
    """System text of the script call and the instruction tags (R8). With the voiceover on, the voiceover addendum
    (one message per slot: the line restates its slot's on-screen text) follows audio_plan; with it off the text is
    audio_plan alone, byte for byte (RQ2). With the planning narration (``narrated``) the voiceover is
    written there and this call plans music and SFX only: audio_plan alone."""
    base = load_instruction(TASK)
    if brief is None or not vomod.enabled_for(brief) or narrated:
        return base.text, [base.tag]
    add = load_instruction(VO_ADDENDUM)
    return f"{base.text}\n\n{add.text}", [base.tag, add.tag]


def voiceover_story(plan: Plan, brief: Brief | None) -> dict | None:
    """The plan's concept (plan_meta.concept.concept, chosen in planning) with its narrator and one voiceover beat per
    role (templates.json concepts); None with the voiceover off, which leaves the prompt unchanged (RQ2). Without a
    known concept: {"name": None, "beats": {}} (the base voiced roles, still a spoken CTA). A plan-level
    ``plan_meta.concept.voiceover_roles`` (a 6 s bumper: ["closing"], the spoken CTA only) overrides the
    concept's voiced roles; the source-audio roles and the music role stay the concept's."""
    if brief is None or not vomod.enabled_for(brief):
        return None
    pc = (plan.plan_meta or {}).get("concept") or {}
    name = pc.get("concept")
    own = pc.get("voiceover_roles") if isinstance(pc.get("voiceover_roles"), list) else None
    tcfg = load_settings("templates")
    lib = tcfg.get("concepts") if "concepts" in tcfg.items else {}
    cd = lib.get(name) if name else None
    if not cd:
        base = {"name": name if name else None, "voice": None, "beats": {}}
        return {**base, "voiceover_roles": own} if own is not None else base
    angle = ((plan.plan_meta or {}).get("concept") or {}).get("hook_angle")  # selection.json voiceover_lines
    sel = load_settings("selection")
    angles = sel.get("hook_angles")["angles"] if "hook_angles" in sel.items else {}
    label = (angles.get(angle or "") or {}).get("label")
    return {"name": name, "voice": cd.get("voiceover"),
            "beats": {r: b["vo"] for r, b in (cd.get("beats") or {}).items() if b.get("vo")},
            "hook_angle": angle, "hook_angle_label": label,
            # who speaks where, and the music's role (templates.json)
            "voiceover_roles": own if own is not None else cd.get("voiceover_roles"),
            "source_audio_roles": cd.get("source_audio_roles") or [],
            "music": cd.get("music") or "bed"}


def voiced_roles_of(story: dict | None) -> set[str]:
    """Roles with a voiceover line: audio.json voiceover_roles, plus every role the concept gives a voiceover beat
    (pov_story / payoff_first: the establishing slot is narrated too). A concept with
    ``voiceover_roles`` (hype_montage: hook and closing; testimonial) is narrated on exactly those roles; the roles
    whose source audio plays (``source_audio_roles``, testimonial: the speaker is heard) never get a line."""
    st = story or {}
    roles = st.get("voiceover_roles")
    voiced = set(roles) if roles is not None else set(load_settings("audio").get("voiceover_roles")) | set(
        st.get("beats", {}))
    return voiced - set(st.get("source_audio_roles") or [])


def spoken_cta_rule(story: dict | None, tl: list[dict], brief: Brief) -> dict | None:
    """PQ-11: with the voiceover on, the closing slot's line says the call to action out loud."""
    if story is None:
        return None
    closing = [r["number"] for r in tl if r["role"] == "closing"]
    if not closing:
        return None
    return {"slot": closing[-1], "cta": brief.cta_text, "rule": load_settings("audio").get("spoken_cta")}


def build_ai_audio(db: Session, plan: Plan, subtitle_source: str = "auto") -> dict:
    from app.p4_planning.audio.meta_merge import guard

    guard(db)  # a write to the plan during the build survives (merge-on-write)
    if not (plan.plan_meta or {}).get("template"):
        raise AudioError("the storyboard is not ready")
    brief = db.get(Brief, plan.brief_id)
    story = voiceover_story(plan, brief)  # None with the voiceover off (prompt unchanged, RQ2)
    narr = None
    if story is not None:  # one read for the whole ad, written by the planning narration
        from app.p4_planning import narration

        try:
            narr = narration.ensure_narration(db, plan)
        except narration.NarrationUnusable as e:
            # the narration check raises before anything here is rebuilt, so the previous take would still read
            # "generated"; it is blocked (render voiceover_ready refuses it, the items stay to be heard), committed,
            # and the job still fails with the narration message
            old = _meta(plan).get("voiceover") or {}
            if old:
                _set_meta(plan, voiceover={**old, "status": f"blocked (narration): {str(e)[:300]}", "blocked": {
                    "reason": str(e)[:1000], "errors": narration.unusable_errors(
                        (plan.plan_meta or {}).get("voiceover")), "at": now_iso()}})
                db.commit()
            raise
        narr = narr if isinstance(narr, dict) and narr.get("sentences") else None
    voiced_roles = voiced_roles_of(story) if narr is None else set()
    project = db.get(Project, brief.project_id)
    profile = db.get(Profile, brief.profile_id) if brief.profile_id else None
    tl = _timeline(db, plan)
    slots = [SlotBrief(r["number"], r["role"], r["length"], db.get(Clip, r["slot"].clip_id).description or "",
                       r["slot"].on_screen_text, r["role"] in voiced_roles,
                       (story or {}).get("beats", {}).get(r["role"])) for r in tl]
    ctx = {"product_name": brief.product_name, "brand_name": brief.brand_name, "goal": brief.goal,
           "voiceover": brief.voiceover if narr is None else None, "cta_text": brief.cta_text}
    prof = None if profile is None or profile.approval_status != "approved" else {
        "dominant_emotion": profile.dominant_emotion, "music_tempo": profile.music_tempo}
    system, instruction_tags = script_instruction(brief, narrated=narr is not None)
    rounds = load_settings("llm").get("max_correction_rounds")
    vl = langmod.resolve(brief)  # script, TTS and voiceover subtitles follow the brief language
    res, used_fb, err = None, False, None
    for fb in (False, True):
        try:
            res = write_script(get_provider(TASK, fb), system, slots, ctx, prof,
                               task_config(TASK, fb).get("max_tokens", 8000), rounds, brief_row=brief,
                               project=project, lang=vl.code, lang_line=langmod.override_line(vl),
                               story=story if narr is None else None,
                               spoken_cta=spoken_cta_rule(story, tl, brief) if narr is None else None)
            used_fb = fb
            break
        except LLMError as e:
            err = f"{task_config(TASK, fb)['provider']}: {e}"
    if res is None:
        raise AudioError(f"model failed: {err}")
    if any(e.startswith("schema:") for e in res.errors):
        raise AudioError(f"model answer invalid after {rounds} corrections: {res.errors[:3]}")

    a = _audio_plan(db, plan)
    a.mode = "ai"
    by_num = {r["number"]: r for r in tl}
    lines = [{"slot_id": by_num[ln["slot"]]["slot"].slot_id, "slot": ln["slot"], "text": ln["text"].strip()}
             for ln in res.answer["lines"] if ln["slot"] in by_num]
    if narr is not None:
        lines = narration_lines(narr, tl)
    a.voiceover_script = json.dumps({
        "lines": lines, "music_query": res.answer["music_query"], "tempo_bpm": res.answer["tempo_bpm"],
        "sfx": res.answer["sfx"], "model_version": res.model_version, "instruction": instruction_tags[0],
        "instruction_addenda": instruction_tags[1:], "brief_context": res.brief_context,
        "fact_check": res.fact_warnings,
        "language": vl.code, "language_source": vl.source, "language_warnings": vl.warnings,
        "words_per_second": res.words_per_second, "placeholders": langmod.placeholder_notes(vl.code),
        "correction_rounds": res.rounds, "remaining_errors": res.errors, "fallback_used": used_fb,
        "story": story, "narration": None if narr is None else {
            "source": "plan_meta.voiceover", "instruction": narr.get("instruction"),
            "model_version": narr.get("model_version")},
        "fallback_reason": err if used_fb else None,
        "llm_logs": res.logs}, ensure_ascii=False)
    # remove earlier generated voiceover items; keep user-selected music/SFX
    for it, af in items_of(db, a):
        if af.type == "voiceover":
            db.delete(it)
    db.flush()

    music = libraries.search_all(res.answer["music_query"], "music")
    sfx = [{"slot": x["slot"], "query": x["query"], **libraries.search_all(x["query"], "sound_effect",
                                                                           limit=5)} for x in res.answer["sfx"]]
    vo_status = _voiceover(db, plan, a, tl, lines)
    if subtitle_source == "auto":
        subtitle_source = "voiceover" if vo_status["generated"] else "original"
    _set_meta(plan, music_search=music, sfx_search=sfx, voiceover=vo_status, subtitle_source=subtitle_source,
              built_at=now_iso())
    errs = plan_errors(db, plan)
    _set_meta(plan, plan_errors=errs, ready_for_approval=not errs, plan_errors_at_build=errs,
              plan_errors_checked="build")
    _log(plan, None, "audio_plan_ai", music_query=res.answer["music_query"], voiceover=vo_status["status"],
         plan_errors=len(errs))
    db.commit()
    return {"script": script_of(a), "music": music, "sfx": sfx, "voiceover": vo_status, "plan_errors": errs,
            "ready_for_approval": not errs}


def refresh_plan_errors_at_approval(db: Session, plan: Plan, user_id: int | None) -> dict | None:
    """Refresh the stored plan errors from the live recheck when the plan is approved.

    The build stores ``plan_errors`` and ``ready_for_approval``, and the post-take planning edits then fix those
    errors before approval, so an approved plan could keep a list that contradicted its approval. At approval both
    are refreshed from the live recheck (the one approval itself runs); the build's list stays under
    ``plan_errors_at_build`` (moved there for a plan built before this field existed) and ``plan_errors_checked``
    says which check the stored list is. A plan whose audio was never built is left as it is. Committed with a log
    entry (R8)."""
    meta = _meta(plan)
    if "plan_errors" not in meta:
        return None
    errs = plan_errors(db, plan)
    build = meta["plan_errors_at_build"] if "plan_errors_at_build" in meta else meta.get("plan_errors") or []
    _set_meta(plan, plan_errors=errs, ready_for_approval=not errs, plan_errors_at_build=build,
              plan_errors_checked="approval")
    _log(plan, user_id, "plan_errors_at_approval", plan_errors=len(errs), at_build=len(build))
    db.commit()
    return {"plan_errors": errs, "plan_errors_at_build": build}


def plan_errors(db: Session, plan: Plan) -> list[dict]:
    """The blocking planning errors on the timeline the take left.

    Voice-led cuts can open a gap without a headline that would otherwise show only at approval. This runs the
    same ``recheck`` approval runs, after the re-cut and the subtitles are stored; it only refreshes
    plan_meta.issues. Returns the rule, slots and message of each issue at a blocking level
    (selection.json issue_levels.blocking, through p4_planning.rules.blocks)."""
    from app.p4_planning.rules import blocks

    return [{"rule": i.get("rule"), "slots": i.get("slots"), "message": i.get("message")}
            for i in recheck(db, plan) if blocks(str(i.get("level")))]


def narration_lines(narr: dict, tl: list[dict]) -> list[dict]:
    """The planning narration as slot lines (pure): an anchored sentence starts its slot's line, a sentence without an
    anchor joins the line before it. The take reads the sentences themselves; these lines are the script record
    and the fallback when the take cannot be used."""
    num = {r["slot"].slot_id: r["number"] for r in tl}
    out: list[dict] = []
    for s in narr.get("sentences") or []:
        text = vomod.strip_tags(str(s.get("text") or "")).strip()
        sid = (s.get("anchor") or {}).get("slot_id")
        if not text:
            continue
        if sid in num and not (out and out[-1]["slot_id"] == sid):
            out.append({"slot_id": sid, "slot": num[sid], "text": text})
        elif out:
            out[-1]["text"] += " " + text
    return out


def voiceover_warnings(db: Session, plan: Plan) -> list[dict]:
    """Fact-check warnings (R9) and language warnings of the voiceover lines that are in the mix, for the
    edit report."""
    a = db.scalar(select(AudioPlan).where(AudioPlan.plan_id == plan.plan_id))
    if a is None or not any(af.type == "voiceover" for _, af in items_of(db, a)):
        return []
    sc = script_of(a)
    return list(sc.get("fact_check") or []) + list(sc.get("language_warnings") or [])


def _voiceover(db: Session, plan: Plan, a: AudioPlan, tl: list[dict], lines: list[dict]) -> dict:
    """``_voiceover_take``; a rejected take (N-11 / N-2) in a draft plan leaves no fit behind.

    Otherwise the voice-led cuts of a rejected take would stay and the next script could not fit the planned grid.
    The slot lengths go back to what they were before the take, logged as ``voiceover_fit_reverted``."""
    rows = [r["slot"] for r in tl] if plan.status == "draft" else []  # the session's slot objects the fit moves
    before = {s.slot_id: s.out_point for s in rows}
    out = _voiceover_take(db, plan, a, tl, lines)
    if before and out.get("rejected"):
        moved = [(s, before[s.slot_id]) for s in rows if abs(s.out_point - before[s.slot_id]) > 1e-6]
        if moved:
            for s, op in moved:
                s.out_point = op
            _log(plan, None, "voiceover_fit_reverted", slots=[s.slot_id for s, _ in moved],
                 reason=f"the take was {out['status']}; its fit is put back to the lengths before the take")
            db.flush()
            recheck(db, plan)
            out = {**out, "fit_reverted": [s.slot_id for s, _ in moved]}
    return out


def _voiceover_take(db: Session, plan: Plan, a: AudioPlan, tl: list[dict], lines: list[dict]) -> dict:
    """UC09. With ``voiceover.take.enabled`` the whole script is ONE TTS take (the planning
    ``plan_meta.voiceover`` sentences when given, else the slot lines), cut at its own pauses into slot groups and
    landed on the slots as ONE item (``_land_solve``: pauses, cuts to the voice, +-5 % stretch; at most one split;
    never per slot); one loudness gain for the take.
    Otherwise one TTS call per voiced slot, each with its neighbours' text where the endpoint takes it. In a
    draft plan a group longer than its slot lengthens the slot within its template range (bar cuts move only by
    whole bars); the word timings then place the voiceover items, the subtitles, the ducking (word spans,
    ``voiceover_words``) and the SFX word check."""
    brief = db.get(Brief, plan.brief_id)
    vo = load_settings("audio").get("voiceover")
    if not vomod.enabled_for(brief):  # on only when the brief has voiceover settings
        return {"status": "off: the brief has no voiceover", "generated": False}
    tts = get_tts(brief.project_id)
    if not any(ln["text"] for ln in lines):
        return {"status": "no lines", "generated": False}
    if not tts.enabled():
        return {"status": f"script only: {tts.name} TTS not configured (FAL_KEY / ELEVENLABS_API_KEY)",
                "generated": False, "provider": tts.name}
    bvo = brief.voiceover or {}
    lang = langmod.resolve(brief).code  # TTS language code
    model = tts.model() if hasattr(tts, "model") else None
    voice, voice_warn = vomod.choose_voice(bvo.get("voice") or bvo.get("voice_id"), lang, model)
    from app.p4_planning.audio import set_voice  # a set ad's voice from the pool (none: unchanged, RQ2)

    picked = set_voice.assign_at_build(db, plan, lang)
    if picked and picked.get("voice_used"):
        voice = picked["voice_used"]
    spend = dict(_meta(plan).get("voiceover_spend") or {"spent_usd": 0.0, "calls": 0})
    tc = vo.get("take") or {}
    dcfg = load_settings("audio").get("voiceover_delivery")
    order_of = {r["slot"].slot_id: i for i, r in enumerate(tl)}
    groups, take_notes = ([], [])
    if tc.get("enabled"):
        groups, take_notes = vomod.take_groups(
            lines, order_of, (plan.plan_meta or {}).get("voiceover"),
            bool(getattr(tts, "supports_tags", lambda: False)()), {r["number"]: r["slot"].slot_id for r in tl},
            {"cfg": dcfg, "lang": lang, "model": model, "names": [brief.product_name, brief.brand_name]}
            if dcfg.get("enabled") else None)
    seeds: list[int] = []
    if groups:
        spoken = " ".join(g.spoken for g in groups)
        seeds = take_seeds(dcfg, tts, spoken)
        syn_lines = ([{"slot_id": k, "text": spoken, "seed": sd} for k, sd in enumerate(seeds)]
                     or [{"slot_id": 0, "text": spoken}])

        def dst_of(sid):
            return storage.abspath(f"plans/{plan.plan_id}/audio/vo_take" + (f"_{sid + 1}" if seeds else "")
                                   + ".mp3")
    else:
        syn_lines = vomod.with_context(sorted(lines, key=lambda ln: order_of.get(ln["slot_id"], 0)))

        def dst_of(sid):
            return storage.abspath(f"plans/{plan.plan_id}/audio/vo_slot{sid}.mp3")
    probe = None
    if seeds:  # one seed first; a rate far from the expected stops before the rest
        probe = _rate_probe(plan, tts, syn_lines, voice, lang, spend, dst_of, dcfg)
        if probe is not None:
            spend = probe.pop("spend")
            _set_meta(plan, voiceover_spend=spend)
            if probe.get("stop"):
                return {"status": probe["status"], "generated": False, "provider": tts.name, "model": model,
                        "voice": voice, "language": lang, "rate_probe": probe, "spent_usd": spend["spent_usd"],
                        "cap_usd": vo["max_usd_per_plan"], "mode": "take", "take_notes": take_notes}
    try:
        # a logged one-time allowance {usd, reason, by, at} raises this plan's cap only; the spent counter stays
        # true (R8)
        from app.p4_planning.audio import allowance as alw  # the cap adds the allowance ledger's sum

        allow = alw.summary(_meta(plan), "voiceover") or {}
        syn = vomod.synthesize(tts, syn_lines, voice, lang, float(spend["spent_usd"]), dst_of,
                               float(allow.get("usd") or 0.0))
    except TTSUnavailable as e:
        return {"status": f"failed: {e}", "generated": False, "provider": tts.name}
    paid_calls = len(syn.speech) - len(syn.cached)
    spend = alw.add_spend(spend, syn.paid_usd, paid_calls, alw.script_key(ln["text"] for ln in syn_lines))
    _set_meta(plan, voiceover_spend=spend)
    base = {"provider": tts.name, "model": model, "voice": voice, "language": lang, "voice_warnings": voice_warn,
            "estimate_usd": syn.estimate_usd, "cost_usd": syn.paid_usd, "cached_slots": syn.cached,
            "spent_usd": spend["spent_usd"], "cap_usd": vo["max_usd_per_plan"],
            **({"cap_allowance": allow} if allow else {}), **({"rate_probe": probe} if probe else {}),
            "cap_report": alw.report(_meta(plan), vo["max_usd_per_plan"]),
            "mode": "take" if groups else "lines", "take_notes": take_notes}
    if syn.status != "generated":  # over the cap or a line failed after its retries: the script is kept
        return {"status": syn.reason, "generated": False, **base, "failed": syn.failed}
    speech = syn.speech
    fit_notes: list[dict] = []
    total = sum(r["length"] for r in tl)
    # pieces: (slot_id, file, start on the output timeline, duration, words relative to the piece start)
    best_of = None
    if groups:
        take = speech[0]
        lc = tc.get("land") or {}
        landing = bool(lc.get("enabled")) and len(groups) > 1
        if len(speech) > 1:  # emotion control: best of N seeds, ranked by code, then heard (N-11) as read
            order, best_of = pick_take(speech, " ".join(g.text for g in groups), lang, dcfg, seeds)
            take, _ = listen_pick(speech, order, dcfg, lang, best_of, lambda k: None if landing else storage.abspath(
                f"plans/{plan.plan_id}/audio/vo_take_{k + 1}_fit.wav"))
        read = take  # N-5 is measured on the take as read (the calibration data are unprocessed)
        # one pass: with the landing the tempo fit is not applied on its own; its ratio and
        # target become the landing's bounds, so a speed-up and a slow-down never compound
        take, tempo = fit_tempo(take, dcfg, lang, storage.abspath(f"plans/{plan.plan_id}/audio/vo_take_fit.wav"),
                                apply=not landing)
        if landing and tempo:
            tempo["applied"] = "in the landing (one pass)"
        try:
            segs = vomod.split_take(take.words, groups, take.duration, tc["pre_pad_sec"], tc["post_pad_sec"])
        except ValueError as e:
            return {"status": f"failed: {e}", "generated": False, **base}
        t0 = vo["lead_in_sec"] - (segs[0].src_in + segs[0].onset)  # the take as read: first word at lead_in
        voice_led = plan.status == "draft" and bool(tc.get("voice_led_cuts"))
        if landing and tempo is None:  # a fast read that is short for its fixed cuts is slowed (bounded)
            tempo = slow_fit(take, dcfg, lang, ((plan.plan_meta or {}).get("set_ledger") or {}).get("est_read_rate"),
                             lambda: _land_solve(tl, take, segs, t0, total, vo, tc, lang,
                                                 _fixed_cuts(plan) if voice_led else None, None))
        # pass 1 (voice-led draft): the read is landed on the cuts that do not move, so the others can follow it
        pre = _land_solve(tl, take, segs, t0, total, vo, tc, lang, _fixed_cuts(plan), tempo) if landing and voice_led \
            else None
        moved = pre["shift"] if pre and pre.get("adds") else [0.0] * (len(segs) - 1)
        if pre:
            pre.pop("stretches", None)
        needs = {sg.slot_id: round(vo["lead_in_sec"] + sg.speech + vo["tail_sec"], 3) for sg in segs}
        starts0 = {r["number"]: r["start"] for r in tl}  # the storyboard's cuts before the voice moves them
        if plan.status == "draft":
            if voice_led:  # the anchored cuts move to the voice, the bar cuts stay
                num = {r["slot"].slot_id: r["number"] for r in tl}
                firsts = [(num[sg.slot_id], t0 + sg.src_in + sg.onset + moved[k]) for k, sg in enumerate(segs[1:])
                          if num[sg.slot_id] > 1]
                leads = voice_led_leads([x for _, x in firsts], [starts0[n] for n, _ in firsts], tc)
                pn = payoff_slot(plan, tl) if tc.get("payoff_cut_on_beat") else None
                on_beat = {n - 1: (round(x - tc["anchor_late_sec"], 3), round(x + tc["max_lead_sec"], 3))
                           for n, x in firsts if n == pn}
                fit_notes = fit_plan_to_voice(db, plan, {n - 1: round(x - ld, 3)
                                                         for (n, x), ld in zip(firsts, leads, strict=True)},
                                              on_beat)
            else:
                fit_notes = fit_plan_to_speech(db, plan, needs)
            tl = _timeline(db, plan)
            total = sum(r["length"] for r in tl)
        starts = {r["slot"].slot_id: r["start"] for r in tl}
        nxt = {r["slot"].slot_id: r["start"] + r["length"] for r in tl}

        def met(first_word: float, cut: float) -> bool:
            return cut - tc["max_lead_sec"] - 1e-6 <= first_word <= cut + tc["anchor_late_sec"] + 1e-6

        missed = [{"slot_id": sg.slot_id, "first_word": round(t0 + sg.src_in + sg.onset, 3),
                   "window": [round(starts[sg.slot_id] - tc["max_lead_sec"], 3),
                              round(starts[sg.slot_id] + tc["anchor_late_sec"], 3)]}
                  for sg in segs[1:] if not met(t0 + sg.src_in + sg.onset, starts[sg.slot_id])]
        read_end = round(t0 + segs[-1].src_out, 3)
        # pass 2: every anchor against the final cuts; a take is never placed per slot
        fin = _land_solve(tl, take, segs, t0, total, vo, tc, lang, None, tempo) if landing else {
            "adds": None, "mode": "one item", "why": "landing off" if not lc.get("enabled") else "one group"}
        as_read = (take, segs, t0)

        def realize_fin(f: dict, tag: str = "") -> tuple:
            tk, sg_, z0 = as_read  # always from the as-read take: the audio is processed once
            if f.get("adds") and any(abs(x) > 1e-4 for x in f["adds"]):
                fr = f.get("tempo_ratio") or 1.0
                ratios, pauses = vomod.realize(f["stretches"], f["adds"], lc["min_ratio_step"],
                                               (1 / fr - 1) if fr < 1 else 0.0)
                if any(r != 1.0 for r in ratios) or pauses:
                    tk = vomod.land(tk, f["stretches"], ratios, pauses,
                                    storage.abspath(f"plans/{plan.plan_id}/audio/vo_take_landed{tag}.wav"))
                    sg_ = vomod.split_take(tk.words, groups, tk.duration, tc["pre_pad_sec"], tc["post_pad_sec"])
                    z0 = vo["lead_in_sec"] - (sg_[0].src_in + sg_[0].onset)
                f["ratios"] = ratios
                f["pauses"] = [{"at": t, "added_sec": x} for t, x in pauses]
            return tk, sg_, z0

        # the anchors are checked on the realized take; a miss re-solves
        fin, (take, segs, t0) = verify_landing(
            fin, realize_fin(fin), starts, tc,
            lambda tc2: _land_solve(tl, as_read[0], as_read[1], as_read[2], total, vo, tc2, lang, None, tempo),
            lambda f: realize_fin(f, "_v")) if landing else (fin, realize_fin(fin))
        split = fin.get("split")
        fin.pop("stretches", None)
        parts = [(0, len(segs))] if split is None else [(0, split + 1), (split + 1, len(segs))]
        placed, pieces = [], []
        for n_part, (i, j) in enumerate(parts):
            st0 = t0 + segs[i].src_in if i == 0 else round(fin["target"] - segs[i].onset, 3)
            placed += [round(st0 + segs[k].src_in - segs[i].src_in, 3) for k in range(i, j)]
            f = storage.abspath(f"plans/{plan.plan_id}/audio/vo_take_cut{'' if split is None else n_part + 1}.wav")
            _cut_take(Path(take.path), segs[i].src_in, segs[j - 1].src_out, f)
            ws = [Word(w.text, round(w.start + sg.src_in - segs[i].src_in, 3),
                       round(w.end + sg.src_in - segs[i].src_in, 3)) for sg in segs[i:j] for w in sg.words]
            pieces.append((segs[i].slot_id, f, round(st0, 3), round(segs[j - 1].src_out - segs[i].src_in, 3), ws))
        loud = _vo_loudness({0: take}, vo)
        gains = [loud["line_gains_db"][0]] * len(pieces)
        heard = [(w.text, round(w.start + pc[2], 3), round(w.end + pc[2], 3)) for pc in pieces for w in pc[4]]
        num = {r["slot"].slot_id: r["number"] for r in tl}
        n3 = hold_n3(db, plan, heard, {num[sg.slot_id]: round(st + sg.onset, 3) for sg, st in
                                       zip(segs, placed, strict=True)}, tc, voice_led)
        if n3.get("rounds"):  # the hold moved cuts: the take info reads the final ones
            tl = _timeline(db, plan)
            total = sum(r["length"] for r in tl)
            starts = {r["slot"].slot_id: r["start"] for r in tl}
            nxt = {r["slot"].slot_id: r["start"] + r["length"] for r in tl}
        final_listen = listen_placed(pieces, total, lang, dcfg,
                                     storage.abspath(f"plans/{plan.plan_id}/audio/vo_placed.wav"))
        take_info = {"n3": n3, "final_listen": final_listen, "file": storage.relpath(take.path),
                     "duration": take.duration, "best_of": best_of,
                     "tempo_fit": tempo, "placement": fin["mode"], "landing": {"pre": pre, "final": fin},
                     "as_read": {"missed": missed, "end": read_end,
                                 "end_limit": round(total - vo["tail_sec"], 3)}, "groups": [
            {"slot_id": sg.slot_id, "take_in": sg.src_in, "take_out": sg.src_out, "start": st,
             "first_word": round(st + sg.onset, 3), "cut": starts[sg.slot_id],
             "before_cut": round(max(0.0, starts[sg.slot_id] - st - sg.onset), 3),
             "past_slot_end": round(max(0.0, st + sg.onset + sg.speech - nxt[sg.slot_id]), 3)}
            for sg, st in zip(segs, placed, strict=True)]}
        take_info["anchors"] = [
            {"slot_id": g["slot_id"], "first_word": g["first_word"], "cut": g["cut"],
             "window": [round(g["cut"] - tc["max_lead_sec"], 3), round(g["cut"] + tc["anchor_late_sec"], 3)],
             "met": met(g["first_word"], g["cut"]) or k == 0,
             "off_sec": 0.0 if met(g["first_word"], g["cut"]) or k == 0 else round(
                 g["first_word"] - g["cut"] - (tc["anchor_late_sec"] if g["first_word"] > g["cut"]
                                               else -tc["max_lead_sec"]), 3)}
            for k, g in enumerate(take_info["groups"])]
        end = pieces[-1][2] + pieces[-1][3]
        take_info["overrun_sec"] = round(max(0.0, end - (total - vo["tail_sec"])), 3)
        take_info["overrun_tol_sec"] = overrun_tol(tc)
        _derive_lines(plan, tl, [(w.text, round(w.start + pc[2], 3)) for pc in pieces for w in pc[4]])
        shifted, fits = [], take_info["overrun_sec"] <= take_info["overrun_tol_sec"] + 1e-6
        sp_ref = take
        n5_read = read
    else:
        needs = {sid: round(vo["lead_in_sec"] + sp.duration + vo["tail_sec"], 3) for sid, sp in speech.items()}
        if plan.status == "draft":
            fit_notes = fit_plan_to_speech(db, plan, needs)
            tl = _timeline(db, plan)
        starts = {r["slot"].slot_id: r["start"] for r in tl}
        order = sorted(speech, key=lambda sid: starts[sid])
        # the last line ends tail_sec before the video (and its end card) ends
        placed, fits = beatmod.place_lines([starts[sid] + vo["lead_in_sec"] for sid in order],
                                           [speech[sid].duration for sid in order],
                                           sum(r["length"] for r in tl) - vo["tail_sec"], vo["min_gap_sec"])
        at = dict(zip(order, placed, strict=True))
        shifted = [{"slot_id": sid, "anchor": round(starts[sid] + vo["lead_in_sec"], 3), "start": at[sid]}
                   for sid in order if abs(at[sid] - starts[sid] - vo["lead_in_sec"]) > 1e-3]
        loud = _vo_loudness(speech, vo)
        pieces = [(sid, Path(sp.path), at[sid], sp.duration, sp.words) for sid, sp in speech.items()]
        gains = loud["line_gains_db"]
        take_info = None
        final_listen = None
        sp_ref = next(iter(speech.values()))
        n5_read = None
    words: list[Word] = []
    item_words: dict[str, list] = {}
    for (_sid, f, off, dur, ws), gain in zip(pieces, gains, strict=True):
        af = AudioFile(type="voiceover", source=f"{tts.name}:{sp_ref.voice_id}:{sp_ref.model_id}",
                       license="generated",
                       attribution_text=f"Voice generated with {sp_ref.model_id}" + (" via fal.ai" if tts.name == "fal"
                                                                                     else ""),
                       file_path=storage.relpath(f))
        db.add(af)
        db.flush()
        it = add_item(db, a, af, off, round(off + dur, 3), round(vo["level_db"] + gain, 2))
        words += [Word(w.text, round(w.start + off, 3), round(w.end + off, 3)) for w in ws]
        item_words[str(it.audio_item_id)] = [[w.text, w.start, w.end] for w in ws]
    _set_meta(plan, voiceover_words=item_words)  # ducking and SFX follow the spoken words
    cost = sum(sp.cost_usd or 0.0 for sp in speech.values())
    nat_report = _naturalness(pieces, words, sp_ref, voice, lang, take_mode=bool(groups), read=n5_read)
    src = source_speech(db, plan)  # the speaker's own words join the subtitles
    words += [Word(t, ws, we) for w in src for t, ws, we in w["words"]]
    words.sort(key=lambda w: w.start)
    if words:
        write_subtitles(db, plan, a, words, "voiceover+source" if src else "voiceover", lang)
    lengths = {r["slot"].slot_id: r["length"] for r in tl}
    overruns = [{"slot_id": sid, "need": n, "length": lengths[sid]} for sid, n in needs.items()
                if n > lengths[sid] + 1e-3]
    sources = sorted({sp.timing_source for sp in speech.values()})
    rejected = n11_rejection(best_of) or final_rejection(final_listen) or fit_rejection(take_info, nat_report)
    return {**base, "status": rejected["status"] if rejected else "generated", "generated": True,
            **({"rejected": rejected} if rejected else {}), "words": len(words),
            "source_speech_words": sum(len(w["words"]) for w in src),
            "source_speech_language": source_speech_language(src, lang),
            "model": sp_ref.model_id, "voice": sp_ref.voice_id,
            "timing_source": sources, "needs": {str(k): v for k, v in needs.items()},
            "slot_fit": fit_notes, "overruns": overruns, "shifted": shifted, "fits": fits, "loudness": loud,
            "take": take_info, "naturalness": nat_report, "cost_usd": round(cost, 5), "synthetic": True}


def rate_probe_check(rate: float | None, est: float | None, pace: float, cfg: dict) -> dict | None:
    """The probe seed's as-read rate against the expected rate, the plan's control-voice estimate times the
    voice's pace (pure). None when the probe is off or a number is missing."""
    if not cfg.get("enabled") or not rate or not est:
        return None
    expected = round(float(est) * float(pace or 1.0), 3)
    ratio = round(float(rate) / expected, 4)
    tol = float(cfg["max_mismatch"])
    return {"rate": rate, "expected": expected, "est_read_rate": est, "voice_pace": pace, "ratio": ratio,
            "max_mismatch": tol, "pass": abs(ratio - 1.0) <= tol + 1e-9,
            "direction": "fast" if ratio > 1 else "slow"}


def _rate_probe(plan: Plan, tts, syn_lines: list[dict], voice: str | None, lang: str, spend: dict, dst_of,
                dcfg: dict) -> dict | None:
    """Synthesize the first best-of seed alone and judge its rate
    (``rate_probe_check``). Not judged (None, nothing changes): the probe off, delivery off, no est_read_rate (no
    set ledger, RQ2), or a probe that cannot be paid or fails (the take path reports it). Judged but never stopping:
    every seed already cached (a cached rebuild costs nothing) or a logged ``rate_probe_override`` {reason, by}.
    Returns the record with ``spend`` (the counter after the probe) and ``stop``."""
    from app.p4_planning.audio import naturalness as nat
    from app.p4_planning.audio import set_voice

    pc = dcfg.get("rate_probe") or {}
    est = ((plan.plan_meta or {}).get("set_ledger") or {}).get("est_read_rate")
    if not dcfg.get("enabled") or not pc.get("enabled") or not est or not syn_lines:
        return None
    rest_cached = all(vomod.is_cached(tts, ln, voice, lang) for ln in syn_lines[1:])
    from app.p4_planning.audio import allowance as alw

    syn = vomod.synthesize(tts, syn_lines[:1], voice, lang, float(spend["spent_usd"]), dst_of,
                           alw.total(_meta(plan), "voiceover"))
    if syn.status != "generated" or syn_lines[0]["slot_id"] not in syn.speech:
        return None
    sp = syn.speech[syn_lines[0]["slot_id"]]
    rate = nat.speech_measures([(w.text, w.start, w.end) for w in sp.words], lang).get("syllables_per_sec")
    res = rate_probe_check(rate, est, set_voice.voice_pace(lang, voice), pc)
    if res is None:
        return None
    paid = len(syn.speech) - len(syn.cached)
    override = _meta(plan).get("rate_probe_override") or {}
    stop = not res["pass"] and not rest_cached and not override
    note = (None if res["pass"] else "every seed already cached: not stopped" if rest_cached
            else f"override by {override.get('by')}: {override.get('reason')}" if override else None)
    res.update(seed=syn_lines[0].get("seed"), cost_usd=syn.paid_usd, cached=bool(syn.cached), stop=stop,
               note=note, spend=alw.add_spend(spend, syn.paid_usd, paid,
                                              alw.script_key(ln["text"] for ln in syn_lines)))
    if stop:
        res["status"] = (f"rate probe: seed {res['seed']} read {rate} syllables/s, expected {res['expected']} "
                         f"(estimate {est} x voice pace {res['voice_pace']}), {res['direction']} by "
                         f"{abs(res['ratio'] - 1) * 100:.1f} % > {res['max_mismatch'] * 100:.0f} %: resize the "
                         f"script before the take (no further seeds paid)")
    from app.p4_planning.audio import read_model

    res["copy"] = read_model.copy_measures(syn_lines[0]["text"], lang)
    _log(plan, None, "voiceover_rate_probe", **{k: v for k, v in res.items() if k != "spend"})
    _append_probe_log(pc.get("log_file"), {"plan_id": getattr(plan, "plan_id", None), "lang": lang, "voice": voice,
                                           "at": now_iso(), **{k: v for k, v in res.items()
                                                               if k not in ("spend", "status", "note")}})
    return res


def _append_probe_log(rel: str | None, row: dict) -> None:
    """Append one JSON line per judged rate probe, kept for calibrating the probe; a log that cannot be written is
    only warned about, never fatal."""
    if not rel:
        return
    try:
        f = storage.abspath(rel)
        f.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(row, ensure_ascii=False, default=str)
        json.loads(line)
        with open(f, "a", encoding="utf-8", newline="") as fh:
            fh.write(line + "\n")
    except Exception:
        log.warning("rate probe log %s could not be written", rel, exc_info=True)


def take_seeds(dcfg: dict, tts, spoken: str) -> list[int]:
    """Emotion control: the seeds of the best-of-N takes, as many as
    ``best_of.max_usd_per_creative`` pays for at the estimated price of one take; none (one plain take) when
    delivery is off, the model takes no seed or the price is unknown."""
    bo = dcfg.get("best_of") or {}
    if not dcfg.get("enabled") or bo.get("takes", 1) < 2 or not getattr(tts, "supports_seed", lambda: False)():
        return []
    est = tts.estimate_usd(spoken) if hasattr(tts, "estimate_usd") else None
    if not est:
        return []
    n = min(bo["takes"], len(bo["seeds"]), int(bo["max_usd_per_creative"] // est + 1e-9))
    return list(bo["seeds"][:n]) if n >= 2 else []


def take_measures(sp, plain: str, lang: str) -> dict:
    """Measured values of one take for best-of-N: Whisper character error against the script, syllable rate,
    whole-read pitch spread and the between-sentence measures (naturalness)."""
    from app.p4_planning.audio import delivery as dl
    from app.p4_planning.audio import naturalness as nat
    from app.p4_planning.audio.tts import whisper_words

    w3 = [(w.text, w.start, w.end) for w in sp.words]
    m = {"syllables_per_sec": nat.speech_measures(w3, lang).get("syllables_per_sec")}
    try:
        m["cer"] = dl.cer(plain, " ".join(w.text for w in whisper_words(Path(sp.path), lang)), lang)
    except Exception as e:  # a measure that cannot run is reported, never fatal
        m["cer"], m["asr_error"] = None, str(e)[:200]
    try:
        m.update({k: v for k, v in nat.f0_spread(str(sp.path)).items() if k == "f0_std_st"})
        sv = nat.sentence_variation(str(sp.path), w3)
        m.update({k: sv.get(k) for k in ("sentence_pitch_range_st", "between_pitch_std_st", "between_energy_std_db")})
        js = nat.junction_steps(str(sp.path), w3)  # reported only, no threshold
        m.update({k: js.get(k) for k in ("junction_loudness_step_max_lu", "junction_pitch_step_max_st")})
    except Exception as e:
        m["f0_error"] = str(e)[:200]
    return m


def pick_take(speech: dict, plain: str, lang: str, dcfg: dict, seeds: list[int]) -> tuple[list[int], dict]:
    """Best of N: measure every take and rank them (``delivery.choose_take`` / ``rank``: code, not the model). The
    N-2 rate window allows for the tempo fit. Returns (take keys in pick order, report)."""
    from app.p4_planning.audio import delivery as dl
    from app.p4_planning.audio import naturalness as nat

    lims = nat.limits_for(load_settings("audio").get("naturalness")["limits"], lang)  # per-language limits
    lim = lims.get("syllables_per_sec") or {}
    floors = {k: v["min"] for k, v in lims.items() if v.get("gate") == "N-5" and not v.get("report_only")
              and v.get("min") is not None}  # N-5 is measured on the take as read, as here
    tf = dl.tempo_fit_for(dcfg, lang)
    lo = lim.get("min")
    rate = ((round(lo / tf["max_ratio"], 3) if tf.get("enabled") else lo), lim.get("max")) if lo and lim.get(
        "max") else None
    keys = sorted(speech)
    ms = [take_measures(speech[k], plain, lang) for k in keys]
    k, rows = dl.choose_take(ms, dcfg, rate, floors)
    order = [keys[i] for i in dl.rank(rows)]
    return order, {"chosen": keys[k], "chosen_by": "code", "order": order, "seeds": seeds, "rate_window": rate,
                   "takes": [{**r, "seed": seeds[i] if i < len(seeds) else None, "file": storage.relpath(
                       speech[keys[i]].path), "measures": ms[i]} for i, r in enumerate(rows)]}


def n3_estimate(db: Session, plan: Plan, words: list[tuple[str, float, float]]) -> dict:
    """N-3 as QA measures it (``p5_render.qa.n3_metronome`` with qa.json naturalness.n3) on the plan's current
    timeline: the placed voiceover words plus the kept source speech, as the subtitles carry them. The end card
    lies inside the closing slot, so every cut before it counts. An estimate from the sentences' first words alone
    can read 0.2 where QA, taking the first word of any kind after cut - j_cut_sec, finds 0.095."""
    from app.p5_render.qa import n3_metronome

    tl = _timeline(db, plan)
    rep = {"slots": [{"output_in": r["start"], "output_out": round(r["start"] + r["length"], 3)} for r in tl]}
    ws = sorted([*words, *[(t, a, b) for w in source_speech(db, plan) for t, a, b in w["words"]]], key=lambda w: w[1])
    return n3_metronome(rep, ws, None, load_settings("qa").get("naturalness")["n3"])


def spread_offsets(xs: list[float], free: dict[int, tuple[float, float]], aim: float, step: float) -> list[float]:
    """N-3 hold (pure): move the free offsets (index -> allowed (lo, hi)) away from their mean, one ``step`` at a
    time, always the move that raises the standard deviation most, until it reaches ``aim`` or no move is left.
    The offsets that already vary most carry the change, so the fewest cuts move."""
    xs = list(xs)
    for _ in range(int(10.0 / step)):
        cur = statistics.pstdev(xs)
        if cur >= aim - 1e-9:
            break
        m = sum(xs) / len(xs)
        best = None
        for i, (lo, hi) in sorted(free.items()):
            d = 1 if xs[i] > m + 1e-9 else -1 if xs[i] < m - 1e-9 else (1 if hi - xs[i] >= xs[i] - lo else -1)
            v = round(xs[i] + d * step, 4)
            if not lo - 1e-9 <= v <= hi + 1e-9:
                continue
            g = statistics.pstdev([*xs[:i], v, *xs[i + 1:]]) - cur
            if g > 1e-12 and (best is None or g > best[0]):
                best = (g, i, v)
        if best is None:
            break
        xs[best[1]] = best[2]
    return xs


def _runs(xs: list[float], tol: float) -> list[tuple[int, int]]:
    """Maximal runs (start index, length) of consecutive offsets within ``tol`` of the one before, as QA's N-3
    repeats measure counts them (pure)."""
    out, s = [], 0
    for i in range(1, len(xs) + 1):
        if i == len(xs) or abs(xs[i] - xs[i - 1]) > tol + 1e-6:
            out.append((s, i - s))
            s = i
    return out


def break_runs(xs: list[float], free: dict[int, tuple[float, float]], tol: float, max_run: int,
               margin: float) -> list[float]:
    """Break runs of near-equal cut offsets longer than ``max_run`` (N-3 repeats hold, pure).

    The spread step only aims at the standard deviation, so three offsets in a row can still repeat. For each run
    longer than ``max_run``, one free offset of the run (index -> allowed (lo, hi)) moves to ``tol + margin``
    beyond both neighbours, the smallest such move that leaves no run over ``max_run`` anywhere; a run with no such
    move stays (QA then reports it)."""
    xs = list(xs)
    for _ in range(len(xs)):
        bad = [(a, n) for a, n in _runs(xs, tol) if n > max_run]
        if not bad:
            break
        a, n = bad[0]
        opts = []
        for i in range(a, a + n):
            if i not in free:
                continue
            lo, hi = free[i]
            nb = [xs[j] for j in (i - 1, i + 1) if 0 <= j < len(xs)]
            for v in (max(nb) + tol + margin, min(nb) - tol - margin):
                v = round(v, 4)
                trial = [*xs[:i], v, *xs[i + 1:]]
                if lo - 1e-9 <= v <= hi + 1e-9 and max(m for _, m in _runs(trial, tol)) <= max_run:
                    opts.append((abs(v - xs[i]), abs(i - (a + n // 2)), i, v))
        if not opts:
            break
        _, _, i, v = min(opts)
        xs[i] = v
    return xs


def hold_n3(db: Session, plan: Plan, words: list[tuple[str, float, float]], firsts: dict[int, float], tc: dict,
            voice_led: bool) -> dict:
    """N-3 on the final landed timeline, where a re-land can drop the spread under QA's minimum.

    Measured as QA measures it (``n3_estimate``). In a voice-led draft whose spread is under QA's
    min_std_sec plus ``take.n3_spread.margin_sec``, the cuts whose first word in QA's window is their own
    sentence's first word (``firsts``: slot number -> first word) move, so their offsets spread
    (``spread_offsets``); the payoff cut and the planned bar cuts stay, each moved cut keeps its sentence inside the
    anchor window, no earlier word enters QA's window and both slots stay inside their ranges. Up to ``rounds``
    rounds, each re-measured; the snap to the grid is off (it would undo the spread); a move that adds a blocking
    plan error goes back (``fit_plan_to_voice``). Returns {before, rounds, after} (R8)."""
    sc = tc.get("n3_spread") or {}
    est = n3_estimate(db, plan, words)
    out: dict = {"before": est, "rounds": []}
    if not (voice_led and sc.get("enabled")):
        return {**out, "after": est}
    qn = load_settings("qa").get("naturalness")["n3"]
    aim = qn["min_std_sec"] + sc["margin_sec"]
    starts_w = sorted(a for _, a, _ in words)
    fixed = _fixed_cuts(plan)
    for _ in range(sc["rounds"]):
        sp = (est.get("parts") or {}).get("spread") or {}
        rep = (est.get("parts") or {}).get("repeats") or {}
        offs = sp.get("offsets") or []
        if sp.get("std_sec") is None or (sp["std_sec"] >= aim - 1e-9 and rep.get("pass") is not False):
            break
        tl = _timeline(db, plan)
        tslots = (plan.plan_meta or {}).get("template", {}).get("slots", [])
        pn = payoff_slot(plan, tl)
        by_start = {round(r["start"], 3): i for i, r in enumerate(tl)}
        free: dict[int, tuple[float, float]] = {}
        for j, o in enumerate(offs):
            i = by_start.get(round(o["cut"], 3))
            if i is None or i == 0:
                continue
            n, fw = tl[i]["number"], round(o["cut"] + o["offset"], 3)
            if n == pn or (n - 1) in fixed or abs(firsts.get(n, -99.0) - fw) > 2e-3:
                continue
            p, q = tl[i - 1], tl[i]
            mx = [min(tslots[k]["max_sec"], round(db.get(Clip, tl[k]["slot"].clip_id).end_time
                                                  - tl[k]["slot"].in_point, 3)) for k in (i - 1, i)]
            q_end = q["start"] + q["length"]
            lo_c = max(p["start"] + tslots[i - 1]["min_sec"], q_end - mx[1])
            hi_c = min(p["start"] + mx[0], q_end - tslots[i]["min_sec"])
            prev = max((a for a in starts_w if a < fw - 1e-6), default=None)
            hi = min(tc["anchor_late_sec"], fw - lo_c) if prev is None else min(
                tc["anchor_late_sec"], fw - lo_c, fw - prev - qn["j_cut_sec"] - sc["step_sec"])
            lo = max(-tc["max_lead_sec"], fw - hi_c)
            if lo <= o["offset"] + 1e-9 and o["offset"] - 1e-9 <= hi:
                free[j] = (round(lo, 4), round(hi, 4))
        xs = [o["offset"] for o in offs]
        new = spread_offsets(xs, free, aim, sc["step_sec"])
        # the spread can pass while three offsets in a row repeat; break those runs too
        new = break_runs(new, free, qn["same_tol_sec"], qn["max_same_run"], sc.get("run_margin_sec", 0.0))
        moved = {tl[by_start[round(offs[j]["cut"], 3)]]["number"] - 1: round(offs[j]["cut"] + xs[j] - new[j], 3)
                 for j in free if abs(new[j] - xs[j]) > 1e-4}
        if not moved:
            break
        targets = {r["number"] - 1: round(r["start"], 3) for r in tl[1:] if (r["number"] - 1) not in fixed}
        notes = fit_plan_to_voice(db, plan, {**targets, **moved}, snap=False)
        est = n3_estimate(db, plan, words)
        out["rounds"].append({"aim_std_sec": round(aim, 3), "targets": {str(k): v for k, v in moved.items()},
                              "notes": notes, "std_sec": ((est.get("parts") or {}).get("spread") or {}).get(
                                  "std_sec"), "longest_same_run": ((est.get("parts") or {}).get("repeats")
                                                                   or {}).get("longest_same_run")})
    out["after"] = est
    return out


def voice_led_leads(firsts: list[float], cuts: list[float], tc: dict) -> list[float]:
    """N-3: each moved cut keeps the sentence's own as-read variation against the storyboard cut.

    Without it every voice-led cut sits exactly cut_lead_sec before its sentence and the offsets repeat. The lead
    is cut_lead_sec plus the sentence's as-read offset to its
    storyboard cut less their median, compressed into +-``voice_led_spread_sec`` (spread x tanh(d / spread): a
    large deviation keeps its order instead of piling on one clamp value, which would repeat) and kept inside the
    anchor window (pure)."""
    sp = float(tc.get("voice_led_spread_sec") or 0.0)
    if not firsts or sp <= 0:
        return [tc["cut_lead_sec"]] * len(firsts)
    off = [x - c for x, c in zip(firsts, cuts, strict=True)]
    mid = sorted(off)[len(off) // 2]
    lo, hi = -tc["max_lead_sec"], tc["anchor_late_sec"]  # lead = first word less cut, inside the window
    return [round(min(max(tc["cut_lead_sec"] + sp * math.tanh((o - mid) / sp), lo), hi), 3) for o in off]


def n11_rejection(best_of: dict | None) -> dict | None:
    """A pick whose heard takes all failed the N-11 listener never ships.

    The take stays on the plan to be heard (R8), but the voiceover status is "rejected (N-11)" (render
    voiceover_ready refuses it) and the audio plan job fails with the listener's reasons. None when a take passed
    or none was heard."""
    if not best_of or not best_of.get("n11_flag"):
        return None
    heard = [{"seed": r.get("seed"), "file": r.get("file"), "failed": (r.get("listener") or {}).get("failed")}
             for r in best_of.get("takes") or [] if (r.get("listener") or {}).get("observed")]
    why = "; ".join(f"seed {h['seed']}: {', '.join(h['failed'] or [])}" for h in heard)
    return {"gate": "N-11", "status": "rejected (N-11): no take passed the listener", "takes": heard,
            "reason": f"no take passed the N-11 listener ({why}); a script that reads as one continuous line is "
                      f"needed, or other seeds"}


def listen_gate(path: Path, lang: str) -> dict:
    """N-11 on one sound file by the delivery gate's own rule (narration_review.json ``gate``, the rule QA judges
    with, e.g. a majority of 5): up to ``repeats`` independent listener calls
    (``narration_review.listen_file``), judged by ``combine_calls``; it stops once the calls left cannot reach
    ``min_call_passes`` (a failed read costs fewer calls). A call that errors is tried again up to
    ``voiceover_delivery.listener.error_retries`` times, so one network error does not leave a take unheard; one
    that still cannot hear ends it, "not observed", never a
    pass (``no_provider`` when no listener is configured). Returns {observed, pass, failed, verdicts, calls,
    parts (answers and votes per question), cost_usd, rule} (R8)."""
    from app.p3_analysis import narration_review as nr

    gate = load_settings("narration_review").get("gate")
    n, need = int(gate["repeats"]), int(gate.get("min_call_passes", gate["repeats"]))
    calls: list[dict] = []
    per_call: list[dict] = []
    retries = int((load_settings("audio").get("voiceover_delivery").get("listener") or {}).get("error_retries", 0))
    errors: list[str] = []
    for _ in range(n):
        rep = None
        for attempt in range(retries + 1):
            try:
                rep = nr.listen_file(path, lang)
                break
            except Exception as e:  # not observed, never a pass
                errors.append(f"{type(e).__name__}: {str(e)[:200]}")
                if type(e).__name__ == "NoProviderAvailable" or attempt == retries:
                    calls.append({"observed": False, "error": errors[-1]})
                    return {"observed": False, "pass": None, "calls": calls, "rule": gate["rule"], "errors": errors,
                            "no_provider": type(e).__name__ == "NoProviderAvailable",
                            "cost_usd": round(sum(c.get("cost_usd") or 0.0 for c in calls), 5)}
        v = rep.get("verdict") or {}
        per_call.append(v)
        calls.append({"observed": True, "pass": bool(v.get("pass")), "failed": v.get("failed"),
                      "warnings": v.get("warnings"), "answers": rep.get("answers"),
                      "model_version": rep.get("model_version"), "versions": rep.get("versions"),
                      "cost_usd": rep.get("cost_usd")})
        if sum(1 for c in calls if not c["pass"]) > n - need:
            break
    res = nr.combine_calls(per_call, gate["rule"], gate)
    done = len(calls) == n
    ok = bool(res["pass"]) if done else False   # stopped early: it cannot reach min_call_passes
    votes = Counter(q for c in calls for q in (c.get("failed") or []))
    need_votes = int(gate.get("min_answer_votes", 1))
    failed = None if ok else (res["failed"] or [q for q, m in votes.items() if m >= need_votes]
                              or ["too few passing calls"])
    return {"observed": True, "pass": ok, "failed": failed,
            "verdicts": [c["pass"] for c in calls], "calls": len(calls), "call_log": calls,
            "parts": {q: {k: x.get(k) for k in ("pass", "answer", "votes", "answers")}
                      for q, x in res["parts"].items()},
            "rule": gate["rule"], "cost_usd": round(sum(c.get("cost_usd") or 0.0 for c in calls), 5)}


def listen_placed(pieces: list[tuple], total: float, lang: str, dcfg: dict, dst: Path) -> dict | None:
    """N-11 on the read as it is placed: the landing moves pauses, so a take that passed at the pick can fail as
    placed. The placed pieces are laid on the
    video's timeline (their offsets, pauses and gaps as the render plays them) and heard by the delivery gate's
    rule (``listen_gate``); a call that cannot hear is "not observed", never a pass. None with the listener or
    ``final`` off (R8: the verdicts are kept)."""
    lc = dcfg.get("listener") or {}
    if not (lc.get("enabled") and lc.get("final")) or not pieces:
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    ins, fl = [], []
    for k, pc in enumerate(pieces):
        ins += ["-i", str(pc[1])]
        fl.append(f"[{k}:a]aresample=48000,aformat=channel_layouts=mono,adelay={int(round(pc[2] * 1000))}:all=1[a{k}]")
    fl.append("".join(f"[a{k}]" for k in range(len(pieces))) + f"amix=inputs={len(pieces)}:normalize=0,"
              f"apad=whole_dur={total:.3f},atrim=0:{total:.3f}[o]")
    subprocess.run(["ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", ";".join(fl), "-map", "[o]",
                    "-c:a", "pcm_s16le", str(dst)], check=True)
    return {"file": storage.relpath(dst), **listen_gate(dst, lang)}


def final_rejection(final: dict | None) -> dict | None:
    """The placed read failed the N-11 listener: the voiceover is "rejected (N-11)" like a pick with no passing take
    (render refuses it; a rebuild re-picks and re-lands from the cached takes). A listener that could not hear is
    recorded and not judged here, as in the pick (``listen_pick``); QA's N-11 still hears the render."""
    if final is None or final.get("pass") or not final.get("observed"):
        return None
    why = f"failed {', '.join(final.get('failed') or [])}"
    return {"gate": "N-11", "status": "rejected (N-11): the placed read failed the listener", "file": final["file"],
            "failed": list(final.get("failed") or []),
            "verdicts": final["verdicts"], "reason": f"the read as placed on the timeline {why}; rebuild to re-pick "
                                                       f"and re-land (cached takes, no TTS spend)"}


def overrun_tol(tc: dict | None = None) -> float:
    """The end-of-take overrun allowed: ``take.overrun_tol_frames`` output frames (render frame quantisation,
    1/fps), so a few milliseconds past the end do not reject a take."""
    tc = tc if tc is not None else load_settings("audio").get("voiceover")["take"]
    fps = float(load_settings("render").get("output")["fps"])
    return round(float(tc.get("overrun_tol_frames") or 0) / fps, 4)


def fit_rejection(take_info: dict | None, nat_report: dict) -> dict | None:
    """A take that ends past the video less its tail (``take.overrun_sec``) is "rejected (N-2)", because its last
    words would be cut off; the script must change before a rebuild. The syllable rate alone never rejects a take: it
    stays in ``naturalness`` as a recommendation, and the listener (N-11) judges how the read sounds. Per-slot lines
    (no take) are not judged here."""
    if not take_info:
        return None
    over = float(take_info.get("overrun_sec") or 0.0)
    tol = float(take_info["overrun_tol_sec"]) if "overrun_tol_sec" in take_info else overrun_tol()
    bad = [c for c in nat_report.get("checks") or [] if c.get("gate") == "N-2" and not c.get("pass")]
    if over <= tol + 1e-6:
        return None
    why = [f"the read ends {over:.2f} s past the video less its tail (tolerance {tol:.3f} s)"] + [
        f"{c['measure']} {c['value']} outside {c.get('min')}-{c.get('max')}" for c in bad]
    return {"gate": "N-2", "status": "rejected (N-2): the take does not fit the video", "overrun_sec": over,
            "reason": "; ".join(why) + "; shorten the script and rebuild"}


def listen_pick(speech: dict, order: list[int], dcfg: dict, lang: str, report: dict, fit_dst):
    """N-11 gate in the pick: the take code ranks first can fail the listener while a lower one passes. In
    code order each take is tempo-fitted and heard by the N-11 listener under the delivery gate's own
    rule (``listen_gate``: narration_review.json gate, e.g. a majority of 5; the model observes
    with fixed options, code decides); the first take that passes is used. Any N-11 fail moves on, at most
    ``listener.max_calls`` calls. A listener that cannot hear (no provider, invalid output) is "not observed",
    never a pass: with no provider the loop stops. No take passes: the code's first, flagged (the release gate
    blocks it). The verdict of every heard take goes into ``report`` (VO status, R8). Returns (speech, tempo)."""
    lc = dcfg.get("listener") or {}
    rows = {r["take"]: r for r in report["takes"]}
    keys = sorted(speech)
    first = None
    for i, k in enumerate(order):
        dst = fit_dst(k)
        sp, tempo = fit_tempo(speech[k], dcfg, lang, dst) if dst is not None else (speech[k], None)
        if first is None:
            first = (k, sp, tempo)
        if not lc.get("enabled") or i >= lc["max_calls"]:
            break
        row = rows[keys.index(k)]
        heard = listen_gate(Path(sp.path), lang)
        if not heard["observed"]:
            row["listener"] = heard
            if heard.get("no_provider"):
                break
            continue
        row["listener"] = {**heard, "file": storage.relpath(sp.path)}
        passed = heard["pass"]
        if passed:
            report.update(chosen=k, chosen_by="listener (N-11 passed)", tempo_fit=tempo)
            return sp, tempo
    k, sp, tempo = first
    heard = [r for r in report["takes"] if (r.get("listener") or {}).get("observed")]
    report.update(chosen=k, tempo_fit=tempo, chosen_by=(
        "code; listener off" if not lc.get("enabled") else
        "code; no take passed N-11 (flagged: the release gate blocks it)" if heard else
        "code; listener not observed"), n11_flag=bool(heard))
    return sp, tempo


def fit_tempo(sp, dcfg: dict, lang: str, dst: Path, apply: bool = True):
    """N-2 tempo fit: some model and voice pairs read under the syllable-rate floor (one measured 5.1-5.5 against
    5.5). A take of a ``tempo_fit.models`` model under ``below_syllables_per_sec`` is sped up toward
    ``target_syllables_per_sec``, at most ``max_ratio`` (rubberband, pitch and formants kept); its word times
    scale with it. ``apply`` False: only the report (ratio, target), the take is left as read (the landing
    applies it in its one pass). Returns (speech, report or None)."""
    from dataclasses import replace

    from app.p4_planning.audio import delivery as dl
    from app.p4_planning.audio import naturalness as nat

    tf = dl.tempo_fit_for(dcfg, lang)  # per-language tempo fit
    r = nat.speech_measures([(w.text, w.start, w.end) for w in sp.words], lang).get("syllables_per_sec")
    if (not dcfg.get("enabled") or not tf.get("enabled") or sp.model_id not in (tf.get("models") or [])
            or not r or r >= tf["below_syllables_per_sec"]):
        return sp, None
    ratio = round(min(tf["max_ratio"], tf["target_syllables_per_sec"] / r), 4)
    if ratio <= 1.001:
        return sp, None
    if not apply:
        return sp, {"ratio": ratio, "target": tf["target_syllables_per_sec"], "rate_before": r}
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(sp.path), "-af",
                    f"rubberband=tempo={ratio}:formant=preserved:pitchq=quality", "-ar", "44100", str(dst)],
                   check=True)
    words = [Word(w.text, round(w.start / ratio, 3), round(w.end / ratio, 3)) for w in sp.words]
    return replace(sp, path=dst, duration=round(sp.duration / ratio, 3), words=words), {
        "ratio": ratio, "rate_before": r, "rate_after": round(r * ratio, 2), "file": storage.relpath(dst)}


def slow_fit(take, dcfg: dict, lang: str, est: float | None, solve) -> dict | None:
    """Slow fit, the mirror of the up-fit: a read that is fast and short for its cuts is slowed rather than padded
    with long pauses, which the placed listener fails.

    A take of a ``tempo_fit.models`` model that reads faster than the plan's estimate (``est``, set_ledger
    est_read_rate, syllables per second as N-2 counts them) and is short for its fixed cuts (``solve()``, the
    landing on them as read, has to add time or cannot land) gets the ratio est / rate, at least
    ``tempo_fit.slow_fit.min_ratio``; the landing then slows each stretch by up to that before its pauses grow, in
    its one pass. None (nothing changes, RQ2): the fit off, no estimate, a take at or under it, or a read that
    lands without added time."""
    from app.p4_planning.audio import delivery as dl
    from app.p4_planning.audio import naturalness as nat

    tf = dl.tempo_fit_for(dcfg, lang)
    sf = tf.get("slow_fit") or {}
    if (not dcfg.get("enabled") or not tf.get("enabled") or not sf.get("enabled") or not est
            or take.model_id not in (tf.get("models") or [])):
        return None
    r = nat.speech_measures([(w.text, w.start, w.end) for w in take.words], lang).get("syllables_per_sec")
    if not r or r <= float(est):
        return None
    ratio = round(max(float(sf["min_ratio"]), float(est) / r), 4)
    if ratio >= 0.999:
        return None
    probe = solve()
    adds = probe.get("adds")
    if adds is not None and sum(adds) <= 1e-3:
        return None
    return {"ratio": ratio, "target": round(float(est), 3), "rate_before": r, "direction": "slow",
            "applied": "in the landing (one pass)", "why": "reads faster than the estimate and is short for its "
            "fixed cuts" + ("" if adds is not None else " (no landing as read)")}


def _naturalness(pieces: list, words: list[Word], sp_ref, voice: str | None, lang: str,
                 take_mode: bool = False, read=None) -> dict:
    """Naturalness standard, the audio-side measures of the voiceover as placed: N-1 (voiceover items, longest
    gap between words), N-2 (syllables per second), N-4 (a native voice), N-5 (pitch movement over the whole read).
    ``checks`` holds the gates from ``audio.json`` naturalness; the share of speech before the end card (N-1) is
    measured by the render, which knows the card (``naturalness.share_before`` on
    ``plan_meta.audio.voiceover_words``). In take mode N-5 is measured on ``read``, the take as read (the file the
    pick listener heard, unprocessed like the N-5 calibration data); N-1, N-2 and N-4 on the voiceover as
    delivered. Processing artifacts are heard by the delivery listener (N-11 on the rendered creative)."""
    from app.p4_planning.audio import naturalness as nat

    cfg = load_settings("audio").get("naturalness")
    m = {"vo_items": len(pieces), **nat.speech_measures([(w.text, w.start, w.end) for w in words], lang),
         "native_voice": vomod.is_native(voice, lang)}
    if cfg.get("measure_f0") and getattr(sp_ref, "path", None):
        try:
            n5 = read if take_mode and read is not None else sp_ref
            m.update(nat.f0_spread(str(n5.path)))
            m["n5_file"] = storage.relpath(n5.path)
            if take_mode:  # N-5: per sentence and between sentences, on the take as read
                sv = nat.sentence_variation(str(n5.path), [(w.text, w.start, w.end) for w in n5.words])
                m.update({k: sv.get(k) for k in ("sentences_measured", "sentence_pitch_range_st",
                                                  "between_pitch_std_st", "between_energy_std_db")})
                m.update(nat.junction_steps(str(sp_ref.path), [(w.text, w.start, w.end) for w in sp_ref.words]))
        except Exception as e:  # a measure that cannot run is reported, never fatal
            m["f0_error"] = str(e)[:200]
    m["checks"] = nat.gate(m, nat.limits_for(cfg["limits"], lang))  # N-2 per language
    return m


def _cut_take(src: Path, a: float, b: float, dst: Path) -> None:
    """One slot group of the take as its own file (sample-exact cut, 10/20 ms fades against clicks)."""
    dur = round(b - a, 3)
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ss", f"{a:.3f}", "-t", f"{dur:.3f}", "-af",
                    f"afade=t=in:d=0.01,afade=t=out:st={max(0.0, dur - 0.02):.3f}:d=0.02", "-c:a", "pcm_s16le",
                    str(dst)], check=True, capture_output=True)


def voiceover_speech(plan: Plan, items: list) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """(speech spans, word spans) of the voiceover on the output timeline: from the stored
    word timings (``voiceover_words``, per item, relative to its start) when there are any, merged across gaps up
    to ``ducking.word_merge_gap_sec`` (a breath of 0.6 s or more is not speech: the music comes up); an item
    without word timings counts as speech from its start to its end, merged across ``merge_gap_sec``."""
    dk = load_settings("audio").get("ducking")
    vw = _meta(plan).get("voiceover_words") or {}
    words, spans = [], []
    for it, f in items:
        if f.type != "voiceover":
            continue
        ws = vw.get(str(it.audio_item_id))
        if ws:
            s0, s1 = float(it.start_time), float(it.end_time)
            words += [(round(s0 + float(w[1]), 3), round(min(s1, s0 + float(w[2])), 3)) for w in ws]
        else:
            spans.append((it.start_time, it.end_time))
    speech = speech_intervals(speech_intervals(words, dk.get("word_merge_gap_sec", dk["merge_gap_sec"]))
                              + speech_intervals(spans, dk["merge_gap_sec"]), 0.0)
    return speech, sorted(words)


def _vo_loudness(speech: dict, vo: dict) -> dict:
    """Measure each line (EBU R128 integrated) and bring each to ``voiceover.lufs`` (plan
    gain plus a per-line trim within ``line_trim_db``). ``line_gains_db`` follows ``speech``'s order."""
    from app.p5_render.ffmpeg import measure_loudness

    lines = []
    for sp in speech.values():
        try:
            v = measure_loudness(Path(sp.path)).get("integrated_lufs")
        except Exception:  # an unmeasurable line keeps the configured level
            v = None
        lines.append((float(sp.duration or 0.0), v if v is not None and v > -70 else None))
    return vomod.line_gains_db(lines, vo["lufs"], vo["max_gain_db"], vo["line_trim_db"])


def voiceover_disclosure(plan: Plan, files: list[AudioFile]) -> dict | None:
    """R8: the edit report says the voice is synthetic, with model, preset voice, language and cost."""
    if not files:
        return None
    st = _meta(plan).get("voiceover") or {}
    models = sorted({f.source.split(":", 2)[-1] for f in files})
    voices = sorted({f.source.split(":", 2)[1] for f in files if f.source.count(":") >= 2})
    return {"synthetic": True, "disclosure": f"AI-generated voiceover ({', '.join(models)}; preset voice "
                                             f"{', '.join(voices)})",
            "provider": st.get("provider"), "models": models, "voices": voices, "language": st.get("language"),
            "lines": len(files), "cost_usd": st.get("cost_usd"), "plan_spent_usd": st.get("spent_usd"),
            "attribution": sorted({f.attribution_text for f in files if f.attribution_text})}


def fit_plan_to_speech(db: Session, plan: Plan, needs: dict[int, float]) -> list[dict]:
    rows = plan_slots(db, plan)
    tslots = (plan.plan_meta or {}).get("template", {}).get("slots", [])
    lengths = [round(s.out_point - s.in_point, 3) for _, s in rows]
    ranges = [(t["min_sec"], t["max_sec"]) for t in tslots[: len(rows)]]
    max_len = [round(db.get(Clip, s.clip_id).end_time - s.in_point, 3) for _, s in rows]
    need = [needs.get(s.slot_id, 0.0) for _, s in rows]
    g = gridmod.grid_of(plan)
    # the cuts planning put on a bar (cut_grid.snap.template.bars) move only by whole bars
    bars = (((g or {}).get("snap") or {}).get("template") or {}).get("bars") or []
    bar_cuts = {b["cut"] for b in bars if isinstance(b, dict) and "to" in b and isinstance(b.get("cut"), int)}
    new, notes = beatmod.fit_to_speech(lengths, ranges, max_len, need, g, bar_cuts)
    before = _error_keys(db, plan)
    for (_, s), ln in zip(rows, new, strict=True):
        s.out_point = round(s.in_point + ln, 3)
    if notes:
        notes = _keep_plan_valid(db, plan, rows, lengths, before, notes)
    if notes:
        _log(plan, None, "voiceover_fit", cuts=notes)
        db.flush()
        recheck(db, plan)
    return notes


def _fixed_cuts(plan: Plan) -> set[int]:
    """The planned bar cuts (the climax and the closing): cut k ends slot k; they never follow the voice."""
    g = gridmod.grid_of(plan)
    bars = (((g or {}).get("snap") or {}).get("template") or {}).get("bars") or []
    return {b["cut"] for b in bars if isinstance(b, dict) and isinstance(b.get("cut"), int)}


def _land_solve(tl: list[dict], take, segs: list, t0: float, total: float, vo: dict, tc: dict, lang: str,
                fixed: set[int] | None, tempo: dict | None = None) -> dict:
    """Landing: a take never falls back to per-slot placement; the remedies are tried in order. The
    take is cut into stretches at the pause before each anchored sentence; each stretch may gain time in its
    sentence-end pauses (each up to the N-1 word-gap limit less ``take.land.margin_sec``) or be slowed or sped up
    by up to ``take.land.max_stretch``, so every anchored sentence lands in its window around its cut, the read
    keeps the N-2 rate window and ends by the video end less the tail (``vomod.land_plan``).

    ``fixed`` (pass 1 of a voice-led draft): only the sentences on those cuts must land, the others must not be
    pushed past their windows (their cuts then follow the voice). ``fixed`` None (pass 2, the final cuts): every
    anchor must land; if they cannot, the take is split once, at the anchor closest to the one that failed, the
    second part starting on its cut; if no split lands, one item with the windows widened step by step
    (``take.land.relax_sec``), then without N-2.

    ``tempo`` (the tempo fit, not applied: one pass): a stretch may also be sped up by the fit's
    ratio, and the read is first landed at the fit's target rate, then at the N-2 floor. Returns {"adds",
    "shift", "mode", "why", "split", "target", "stretches"}."""
    from app.p4_planning.audio import naturalness as nat

    lc = tc["land"]
    lim = nat.limits_for(load_settings("audio").get("naturalness")["limits"], lang)
    start = {r["slot"].slot_id: r["start"] for r in tl}
    num = {r["slot"].slot_id: r["number"] for r in tl}
    firsts = [round(sg.src_in + sg.onset, 3) for sg in segs[1:]]
    gap = lim["max_word_gap_sec"]["max"] - lc["margin_sec"]
    fr = (tempo or {}).get("ratio") or 1.0
    # with the slow fit (fr < 1) a stretch may be slowed by up to (1 + max_stretch) / fr
    hi_ratio = (1 + lc["max_stretch"]) / fr if fr < 1 else 1 + lc["max_stretch"]
    st = vomod.stretches_of(take.words, firsts, lc["sentence_ends"], gap, hi_ratio, take.duration)
    # the tempo fit times the landing stretch stays within the language's max_total_ratio (e.g. en 1.10); with
    # none (tr) the stretch keeps its own limit
    from app.p4_planning.audio import delivery as dl

    top = dl.tempo_fit_for(load_settings("audio").get("voiceover_delivery"), lang).get("max_total_ratio")
    add_lo = [max((1 - lc["max_stretch"]) / fr - 1, (1 / top - 1) if top else -1.0) * (x.b - x.a) for x in st]
    add_hi = [(hi_ratio - 1) * (x.b - x.a) + x.room for x in st]
    n = len(firsts)
    x0 = [t0 + f for f in firsts]
    cuts = [start[sg.slot_id] for sg in segs[1:]]
    wm = lc.get("window_margin_sec", 0.0)  # aimed inside the edge: word times are stored in ms (1 ms out)
    lo = [c - tc["max_lead_sec"] + wm for c in cuts]
    hi = [c + tc["anchor_late_sec"] - wm for c in cuts]
    want = [c + tc["cut_lead_sec"] for c in cuts]
    inf = float("inf")
    if fixed is not None:
        hard = [num[sg.slot_id] - 1 in fixed for sg in segs[1:]]
        lo = [a if h else -inf for a, h in zip(lo, hard, strict=True)]
        hi = [b if h else max(b, x) for b, h, x in zip(hi, hard, x0, strict=True)]
    syl = nat.speech_measures([(w.text, w.start, w.end) for w in take.words], lang)["syllables"]
    span0 = take.words[-1].end - take.words[0].start
    r2 = lim["syllables_per_sec"]
    n2 = (syl / r2["max"] - span0, syl / r2["min"] - span0)
    floors = sorted({r2["min"], max(r2["min"], (tempo or {}).get("target") or r2["min"])}, reverse=True)
    end_room = total - vo["tail_sec"] - (t0 + segs[-1].src_out)
    base = {"stretches": st, "split": None, "target": None, "max_pause_sec": round(gap, 3),
            "max_stretch": lc["max_stretch"], "rate_window": [r2["min"], r2["max"]], "syllables": syl,
            "tempo_ratio": fr}

    def done(adds: list[float], mode: str, why: str = "", **kv) -> dict:
        shift, acc = [], 0.0
        for a in adds[:-1]:
            acc += a
            shift.append(round(acc, 3))
        return {**base, "adds": adds, "shift": shift, "added_sec": round(sum(adds), 3), "mode": mode, "why": why,
                **kv}

    pref = None
    if fixed is None and lc.get("aim") == "read_offsets" and n:
        # N-3: anchors in a row on the window edge would repeat the voice-to-cut offset, so
        # each sentence aims at its own as-read offset to its cut, shifted so their median sits cut_lead_sec after
        # the cut, so the read keeps its own rhythm against the cuts
        off = [x - c for x, c in zip(x0, cuts, strict=True)]
        mid = sorted(off)[len(off) // 2]
        pref = [min(max(c + o - mid + tc["cut_lead_sec"], a), b) - x
                for c, o, a, b, x in zip(cuts, off, lo, hi, x0, strict=True)]
        if lc.get("headline_no_later_than_read"):
            # N-9: the aim can move an on-time sentence past its cut, too late for its slot's headline to be read
            # on the word (planning text_on_word); a headline slot's sentence aims no later than its own read time
            # or cut_lead_sec after its cut, whichever is later
            texted = {r["slot"].slot_id for r in tl if (getattr(r["slot"], "on_screen_text", None) or "").strip()}
            pref = [min(p, max(0.0, c + tc["cut_lead_sec"] - x)) if sg.slot_id in texted else p
                    for p, c, x, sg in zip(pref, cuts, x0, segs[1:], strict=True)]
    for f in floors:
        adds, bad = vomod.land_plan(x0, lo, hi, add_lo, add_hi, n2[0], min(syl / f - span0, end_room), pref)
        if adds is not None:
            return done(adds, "one item", rate_floor=f, aim="read offsets" if pref else "least change")
    culprit = segs[1 + min(bad, n - 1)].slot_id
    why = (f"slot {culprit}: no pauses or stretch within N-1 / N-2 land it" if bad < n
           else "the read cannot keep the N-2 rate window and end in time")
    if fixed is not None:
        return {**base, "adds": None, "shift": None, "mode": "as read", "why": why}
    for g in sorted(range(n), key=lambda j: (abs(j - min(bad, n - 1)), j)):
        tgt = min(max(want[g], lo[g]), hi[g])
        xb = [tgt + firsts[j] - firsts[g] for j in range(g + 1, n)]
        b_room = total - vo["tail_sec"] - (tgt + segs[-1].src_out - firsts[g])
        adds_b, _ = vomod.land_plan(xb, lo[g + 1:], hi[g + 1:], add_lo[g + 1:], add_hi[g + 1:], -inf, b_room)
        b_start = tgt - (firsts[g] - st[g].b)
        a_room = b_start - vo["min_gap_sec"] - (t0 + st[g].b)
        adds_a, _ = vomod.land_plan(x0[:g], lo[:g], hi[:g], add_lo[:g + 1], add_hi[:g + 1], -inf, a_room)
        if adds_a is not None and adds_b is not None:
            return done(adds_a + adds_b, f"split at slot {segs[g + 1].slot_id} (2 items)", why, split=g,
                        target=round(tgt, 3))
    for w in lc["relax_sec"]:
        adds, _ = vomod.land_plan(x0, [a - w for a in lo], [b + w for b in hi], add_lo, add_hi, n2[0],
                                  min(n2[1], end_room))
        if adds is not None:
            return done(adds, f"one item, windows widened by {w:g} s", why)
    adds, _ = vomod.land_plan(x0, [-inf] * n, [inf] * n, add_lo, add_hi, -inf, end_room)
    if adds is not None:
        return done(adds, "one item, anchors and N-2 not kept", why)
    return done([0.0] * (n + 1), "one item as read (it overruns)", why)


def payoff_slot(plan: Plan, tl: list[dict]) -> int | None:
    """The slot number whose cut QA's payoff_on_accent judges (mirror of render qa.accent_parts): the last slot of
    the concept's payoff role (templates shot_rhythm / concept rhythm), else the first climax slot; None for the
    first slot or without one."""
    from app.p4_planning import template as tpl

    tcfg = load_settings("templates")
    concept = ((plan.plan_meta or {}).get("concept") or {}).get("concept")
    role = tpl.payoff_role(tpl.concept_def(concept, tcfg), tcfg)
    pk = [r["number"] for r in tl if role and r["role"] == role]
    n = pk[-1] if pk else next((r["number"] for r in tl if r["role"] == "climax"), None)
    return n if n and n > 1 else None


def fit_plan_to_voice(db: Session, plan: Plan, targets: dict[int, float],
                      on_beat: dict[int, tuple[float, float]] | None = None, snap: bool = True) -> list[dict]:
    """The anchored cuts of a draft plan move to the voice
    (``beats.cuts_to_voice``); the planned bar cuts (the climax and the closing) stay; a moved cut that adds a
    blocking plan error moves back (``_keep_plan_valid``). ``on_beat``: the cut into the payoff goes to a grid
    beat inside its anchor window (``take.payoff_cut_on_beat``). A slot with on-screen text never shrinks below the
    length its headline needs to be read without a hold (p4_planning.service.headline_min_sec; a slot already
    shorter keeps its length as the floor)."""
    from app.p4_planning import service as psvc

    rows = plan_slots(db, plan)
    tslots = (plan.plan_meta or {}).get("template", {}).get("slots", [])
    lengths = [round(s.out_point - s.in_point, 3) for _, s in rows]
    hmin = psvc.headline_min_sec(db, plan)
    ranges = [(max(t["min_sec"], min(float(hmin.get(s.slot_id) or 0.0), ln)), t["max_sec"])
              for t, (_, s), ln in zip(tslots[: len(rows)], rows, lengths, strict=False)]
    max_len = [round(db.get(Clip, s.clip_id).end_time - s.in_point, 3) for _, s in rows]
    g = gridmod.grid_of(plan)
    fixed = _fixed_cuts(plan)
    new, notes = beatmod.cuts_to_voice(lengths, ranges, max_len, targets, g, fixed,
                                       load_settings("audio").get("voiceover")["take"]["snap_tol_sec"] if snap else 0.0,
                                       {k: w for k, w in (on_beat or {}).items() if k not in fixed})
    before = _error_keys(db, plan)
    for (_, s), ln in zip(rows, new, strict=True):
        s.out_point = round(s.in_point + ln, 3)
    if notes:
        notes = _keep_plan_valid(db, plan, rows, lengths, before, notes)
        _log(plan, None, "voiceover_fit", cuts=notes, mode="voice-led")
        db.flush()
        recheck(db, plan)
    return notes


def _derive_lines(plan: Plan, tl: list[dict], words: list[tuple[str, float]]) -> None:
    """With a planning narration in ``plan_meta.voiceover``, the words as heard per
    slot go back to ``plan_meta.voiceover.lines`` ([{slot_id, slot, text}]) after the take is placed."""
    pv = (plan.plan_meta or {}).get("voiceover")
    if not isinstance(pv, dict) or pv.get("mode") != "narration":
        return
    lines = []
    for r in tl:
        a, b = r["start"], r["start"] + r["length"]
        said = [t for t, at in words if a - 1e-6 <= at < b - 1e-6]
        if said:
            lines.append({"slot_id": r["slot"].slot_id, "slot": r["number"], "text": " ".join(said)})
    m = dict(plan.plan_meta or {})
    m["voiceover"] = {**pv, "lines": lines}
    plan.plan_meta = m


def _error_keys(db: Session, plan: Plan) -> set[tuple]:
    from app.p4_planning.service import blocking_errors

    return {(i.rule, tuple(i.slots)) for i in blocking_errors(db, plan)}


def _keep_plan_valid(db: Session, plan: Plan, rows: list, lengths: list[float], before: set[tuple],
                     notes: list[dict]) -> list[dict]:
    """A longer slot for the voiceover never makes an approvable plan unapprovable (a slot only 0.11 s longer can
    show the same screen across the cut). A fitted cut that adds a blocking error moves back: both slots it touched
    get their time back, so the video length is unchanged (a per-slot revert would restore one side of the cut
    only and let the total drift). The line then overruns and is shifted like any other overrun. Each fit note
    carries its cut's move (``from`` → ``to``)."""
    added = _error_keys(db, plan) - before
    for note in [n for n in notes if "cut" in n and "to" in n]:
        if not added:
            break
        i, d = note["cut"] - 1, round(note["to"] - note["from"], 3)
        (_, a), (_, b) = rows[i], rows[i + 1]
        fitted = (a.out_point, b.out_point)
        a.out_point, b.out_point = round(a.out_point - d, 3), round(b.out_point + d, 3)
        now = _error_keys(db, plan) - before
        if len(now) < len(added):
            added = now
            notes = [*notes, {"cut": note["cut"], "kept": note["from"], "slot_ids": [a.slot_id, b.slot_id],
                              "reason": "voiceover fit reverted: the moved cut breaks a blocking plan rule"}]
        else:
            a.out_point, b.out_point = fitted
    return notes


def write_subtitles(db: Session, plan: Plan, a: AudioPlan, words: list[Word], source: str,
                    language: str | None = None) -> list[dict]:
    st = load_settings("audio").get("subtitles")
    out = load_settings("render").get("output")
    cues = build_cues(words, st["max_chars_per_line"], st["max_lines"], st["max_cue_sec"], st["min_cue_sec"],
                      min_words_per_line=st["min_words_per_line"])
    base = f"plans/{plan.plan_id}/audio"
    storage.abspath(f"{base}/subtitles.srt").parent.mkdir(parents=True, exist_ok=True)
    storage.abspath(f"{base}/subtitles.srt").write_text(to_srt(cues), encoding="utf-8")
    storage.abspath(f"{base}/subtitles.ass").write_text(to_ass(cues, out["width"], out["height"], st),
                                                        encoding="utf-8")
    a.subtitle_path = f"{base}/subtitles.ass"
    _set_meta(plan, subtitles={"source": source, "language": language, "cues": [c.as_dict() for c in cues],
                               "words": [[w.text, w.start, w.end] for w in words],
                               "at": now_iso()})
    return [c.as_dict() for c in cues]


def burned_captions(plan: Plan, headlines: list[tuple[float, float]], end_card_start: float | None
                    ) -> tuple[list[dict], dict]:
    """Voiceover captions to burn into the video (audio.json subtitles_burn): none while a headline is on
    screen, none from the end-card start. Called by the render with the windows it lays out; the SRT and
    plan_meta keep every word."""
    st = load_settings("audio").get("subtitles")
    rule = load_settings("audio").get("subtitles_burn")
    sub = _meta(plan).get("subtitles") or {}
    hide = headlines if rule["skip_headline_slots"] else []
    until = end_card_start if rule["until_end_card"] else None
    if sub.get("words") is None:  # subtitles stored without words: filter the stored cues by their midpoint
        keep = [c for c in sub.get("cues") or [] if not (
            (until is not None and (c["start"] + c["end"]) / 2 >= until)
            or any(a <= (c["start"] + c["end"]) / 2 < b for a, b in hide))]
        return keep, {"burned": len(keep), "from": "cues", "rule": "subtitles_burn"}
    words = [Word(t, s, e) for t, s, e in sub["words"]]
    cues, info = burn_cues(words, hide, until, st["max_chars_per_line"], st["max_lines"], st["max_cue_sec"],
                           st["min_cue_sec"], st["min_words_per_line"])
    return [c.as_dict() for c in cues], {**info, "from": "words", "rule": "subtitles_burn",
                                          "end_card_start": until, "headline_windows": len(hide)}


def landing_miss(segs: list, t0: float, starts: dict, tc: dict) -> float:
    """The largest distance (s) by which a group's first word (every group after the first) lies outside
    its anchor window [cut - max_lead_sec, cut + anchor_late_sec] on the realized take, at the ms the take info
    records; 0.0 when every one is inside."""
    worst = 0.0
    for sg in segs[1:]:
        fw, c = round(t0 + sg.src_in + sg.onset, 3), starts[sg.slot_id]
        worst = max(worst, fw - (c + tc["anchor_late_sec"]), (c - tc["max_lead_sec"]) - fw)
    return round(max(0.0, worst), 4)


def verify_landing(fin: dict, first: tuple, starts: dict, tc: dict, resolve, realize_fn) -> tuple[dict, tuple]:
    """The landing's anchors checked on the realized take ``first`` (take, segs, t0), whose onsets can fall a few
    ms past the solver's aim. On a miss the landing is solved once
    more (``resolve(tc2)``) with take.land.window_margin_sec widened by the miss plus verify.pad_sec and realized
    again from the as-read take (``realize_fn``); the realization with the smaller miss is kept and
    ``fin["verify"]`` records both. A split landing, no adds or verify.retries 0: unchanged."""
    lc = tc["land"]
    vc = lc.get("verify") or {}
    if not vc.get("retries") or not fin.get("adds") or fin.get("split") is not None:
        return fin, first
    worst = landing_miss(first[1], first[2], starts, tc)
    if worst <= 1e-6:
        return fin, first
    margin = round(float(lc.get("window_margin_sec", 0.0)) + worst + float(vc["pad_sec"]), 4)
    note = {"first_miss_sec": worst, "margin_sec": margin}
    fin2 = resolve({**tc, "land": {**lc, "window_margin_sec": margin}})
    if fin2.get("adds") and fin2.get("split") is None:
        second = realize_fn(fin2)
        w2 = landing_miss(second[1], second[2], starts, tc)
        note["second_miss_sec"] = w2
        if w2 < worst - 1e-9:
            fin2["verify"] = {**note, "kept": "second"}
            return fin2, second
        note["kept"] = "first"
    else:
        note.update(kept="first", why="no single-item landing with the wider margin")
    fin["verify"] = note
    return fin, first


def after_take(db: Session, plan: Plan) -> dict | None:
    """Run the planning post-take headline fit on an accepted take, before approval, so music is placed on the
    final timeline. Runs only when voiceover_delivery.post_take_fit is on and the take is generated
    and not rejected (a rate-probe stop or a rejected take: None). post_take_fit commits its own edits; the result
    (or the exception, which never fails a good take) is kept in plan_meta.audio.post_take_fit. Scripts that call
    build_ai_audio directly call this after it."""
    vo = _meta(plan).get("voiceover") or {}
    cfg = (load_settings("audio").get("voiceover_delivery") or {}).get("post_take_fit") or {}
    if not cfg.get("enabled") or not vo.get("generated") or vo.get("rejected"):
        return None
    pid = plan.plan_id
    try:
        from app.p4_planning.post_take import post_take_fit

        res = post_take_fit(db, plan, None, "post-take fit")
    except Exception as e:
        db.rollback()
        log.warning("post-take fit for plan %s failed", pid, exc_info=True)
        res = {"applied": False, "fixed": [], "residual": [], "error": str(e)[:500], "at": now_iso()}
    plan = db.get(Plan, pid)
    _set_meta(plan, post_take_fit=res)
    db.commit()
    return res


def grant_allowance(db: Session, plan: Plan, kind: str, usd: float, reason: str, by: str) -> dict:
    """Append one per-plan allowance (``kind`` voiceover or music; ``usd`` this raise
    only) to the ledger, log allowance_granted and commit. Never a hand edit of the running value."""
    from app.p4_planning.audio import allowance as alw

    new = alw.grant(_meta(plan), kind, usd, reason, by, now_iso())
    _set_meta(plan, **new)
    entry = next(iter(new.values()))[-1]
    _log(plan, None, "allowance_granted", kind=kind, **entry)
    db.commit()
    return entry


FLOW_PART = "narration_flow"


def flow_feedback(rej: dict | None) -> str | None:
    """The listener's finding to hand to the narration rewrite (pure), or None when the N-11 rejection does not name
    narration_flow. Reads the pick's rejection (takes[].failed) and the placed read's (failed)."""
    if not rej or rej.get("gate") != "N-11":
        return None
    takes = [t for t in rej.get("takes") or [] if isinstance(t, dict)]
    hit = [t for t in takes if FLOW_PART in (t.get("failed") or [])]
    placed = FLOW_PART in (rej.get("failed") or [])
    if not hit and not placed:
        return None
    where = []
    if hit:
        where.append(f"{len(hit)} of {len(takes)} takes")
    if placed:
        where.append("the read as placed on the timeline")
    return ("a listener heard the voiceover as separate fragments, not one continuous line (N-11 narration_flow, "
            f"{' and '.join(where)}); the other listening checks passed")


def flow_rewrite(db: Session, plan: Plan) -> dict | None:
    """N-11 narration_flow backstop: after a rejection that names narration_flow, planning rewrites the
    model's script once with the listener's finding (narration.rewrite_for_listener); the job then builds once more.
    None, with nothing changed, when the setting is off, the rejection is another one, or the script is an editor's
    (source user, never rewritten). The rewrite's own NarrationUnusable propagates (the job fails with it)."""
    cfg = ((load_settings("audio").get("voiceover_delivery") or {}).get("listener") or {}).get("flow_rewrite") or {}
    if not cfg.get("enabled"):
        return None
    rej = (_meta(plan).get("voiceover") or {}).get("rejected")
    fb = flow_feedback(rej)
    v = (plan.plan_meta or {}).get("voiceover")
    if fb is None or not isinstance(v, dict) or v.get("source") != "model":
        return None
    from app.p4_planning import narration
    from app.p4_planning.audio import allowance as alw

    rec = {"trigger": f"N-11 {FLOW_PART}", "feedback": fb, "rejection": rej.get("reason"),
           "script_before": alw.script_key([v.get("text") or ""]), "at": now_iso()}
    _log(plan, None, "narration_flow_rewrite", feedback=fb, rejection=str(rej.get("reason"))[:500])
    db.commit()
    out = narration.rewrite_for_listener(db, plan, fb)
    if out is None:
        return None
    plan = db.get(Plan, plan.plan_id)
    rec["script_after"] = alw.script_key([((plan.plan_meta or {}).get("voiceover") or {}).get("text") or ""])
    _set_meta(plan, flow_rewrite=rec)
    db.commit()
    return rec


def build_ai_audio_job(plan_id: int, subtitle_source: str = "auto") -> None:
    from app.p4_planning.audio.meta_merge import guard

    db = guard(SessionLocal())
    try:
        plan = db.get(Plan, plan_id)
        _set_meta(plan, status="building", error=None)
        db.commit()
        build_ai_audio(db, plan, subtitle_source)
        plan = db.get(Plan, plan_id)
        rej = (_meta(plan).get("voiceover") or {}).get("rejected")
        fr = flow_rewrite(db, plan) if rej else None  # once per job
        if fr is not None:
            plan = db.get(Plan, plan_id)
            build_ai_audio(db, plan, subtitle_source)
            plan = db.get(Plan, plan_id)
            rej = (_meta(plan).get("voiceover") or {}).get("rejected")
            _set_meta(plan, flow_rewrite={**fr, "result": "rejected" if rej else "passed"})
        if rej:  # N-11: a take no listener passed is never "ready"
            _set_meta(plan, status="failed", error=rej["reason"])
        else:  # an earlier build's error never stays on a ready plan
            after_take(db, plan)
            plan = db.get(Plan, plan_id)
            _set_meta(plan, status="ready", error=None)
        db.commit()
    except Exception as e:
        db.rollback()
        log.error("audio plan %s failed: %s", plan_id, traceback.format_exc())
        plan = db.get(Plan, plan_id)
        if plan is not None:
            _set_meta(plan, status="failed", error=str(e)[:2000])
            db.commit()
    finally:
        db.close()


def repair_feedback(vo: dict) -> str:
    """What the writer is told about a voiceover that was not usable (pure)."""
    rej = vo.get("rejected") or {}
    if rej.get("gate") == "N-2":
        return (f"the read ran {float(rej.get('overrun_sec') or 0):.1f} s past the end of the video, so its last words "
                "would be cut off; write a shorter script")
    if rej:
        return flow_feedback(rej) or f"a listener rejected the voiceover: {rej.get('reason')}"
    return str(vo.get("status") or "the voiceover could not be made")


def _repair(db: Session, plan: Plan, cfg: dict) -> None:
    """Change what stopped the last build so that the next one can pass: a new script for a rejected or unusable one,
    a small logged allowance for a spend cap reached halfway. A provider or network error needs only the next try."""
    from app.p4_planning import narration
    from app.p4_planning.audio import allowance as alw

    meta = _meta(plan)
    vo = meta.get("voiceover") or {}
    stored = narration.stored(plan) or {}
    if not vo.get("generated") and "cap" in str(vo.get("status")).lower():
        grant_allowance(db, plan, "voiceover", cfg["allowance_usd"], "finish the video of a render request", "system")
        return
    unusable = bool(narration.unusable_errors(stored))
    if stored.get("source") != "model" or not (vo.get("rejected") or vo.get("rate_probe", {}).get("stop") or unusable):
        return
    cap = float(vo.get("cap_usd") or 0.0) + alw.total(meta, "voiceover")
    if vo.get("rejected") and float(vo.get("spent_usd") or 0.0) + float(vo.get("estimate_usd") or 0.0) > cap:
        grant_allowance(db, plan, "voiceover", cfg["allowance_usd"], "one more take for a render request", "system")
    text = "; ".join(narration.unusable_errors(stored)[:4]) if unusable else repair_feedback(vo)
    try:
        narration.rewrite_for_listener(db, plan, text, trigger="render request repair")
    except narration.NarrationUnusable as e:  # the next round writes again
        log.warning("plan %s: rewritten script still has errors: %s", plan.plan_id, e)


def accept_take(db: Session, plan: Plan) -> bool:
    """Use the last take although a check rejected it, once the repairs are used up, so the user gets a video to
    judge. The finding is kept in ``voiceover.accepted_with`` and render QA still reports it. False without a take."""
    vo = dict(_meta(plan).get("voiceover") or {})
    rej = vo.pop("rejected", None)
    if not vo.get("generated") or not rej:
        return False
    _set_meta(plan, voiceover={**vo, "status": "generated", "accepted_with": rej}, status="building", error=None)
    _log(plan, None, "voiceover_accepted_with_finding", gate=rej.get("gate"), reason=str(rej.get("reason"))[:500])
    db.commit()
    after_take(db, plan)
    plan = db.get(Plan, plan.plan_id)
    _set_meta(plan, status="ready", error=None)
    db.commit()
    return True


def produce_audio(plan_id: int, subtitle_source: str = "auto") -> dict:
    """Build the voiceover for a render request and repair it without asking anyone.

    Up to ``voiceover_delivery.auto_repair.attempts`` builds; between two builds the cause of the failure is repaired
    (``_repair``). After the last one a rejected take is still used (``accept_take``). Returns {"ok", "attempts",
    "error"}; not ok only when no voice could be made at all."""
    from app.p4_planning.audio.meta_merge import guard

    cfg = load_settings("audio").get("voiceover_delivery")["auto_repair"]
    db = guard(SessionLocal())
    try:
        for n in range(1, cfg["attempts"] + 1):
            build_ai_audio_job(plan_id, subtitle_source)
            db.expire_all()
            plan = db.get(Plan, plan_id)
            meta = _meta(plan)
            vo = meta.get("voiceover") or {}
            if meta.get("status") == "ready" and vo.get("status") == "generated":
                return {"ok": True, "attempts": n, "error": None}
            error = meta.get("error") or vo.get("status")
            log.warning("plan %s: audio build %s of %s: %s", plan_id, n, cfg["attempts"], error)
            if n < cfg["attempts"]:
                try:
                    _repair(db, plan, cfg)
                except Exception:  # the next build is tried as it is
                    db.rollback()
                    log.warning("plan %s: audio repair failed", plan_id, exc_info=True)
                if vo.get("rate_probe", {}).get("stop") and n == cfg["attempts"] - 1:
                    _set_meta(plan, rate_probe_override={"reason": "last build of a render request", "by": "system"})
                    db.commit()
        plan = db.get(Plan, plan_id)
        return {"ok": accept_take(db, plan), "attempts": cfg["attempts"], "error": error}
    finally:
        db.close()


# ----------------------------------------------------------------------------- UC08 tracks
def _find_candidate(plan: Plan, provider: str, external_id: str) -> dict | None:
    m = _meta(plan)
    pools = [m.get("music_search", {}).get("candidates", [])]
    pools += [s.get("candidates", []) for s in m.get("sfx_search", [])]
    pools += [m.get("custom_search", {}).get("candidates", [])]
    for pool in pools:
        for c in pool:
            if c["provider"] == provider and c["external_id"] == external_id:
                return c
    return None


def search_tracks(db: Session, plan: Plan, query: str, category: str) -> dict:
    res = libraries.search_all(query, category)
    _set_meta(plan, custom_search=res)
    db.commit()
    return res


def import_candidate(db: Session, cand: dict, kind: str) -> AudioFile:
    """Download a library candidate into the audio library (D9) with its license record."""
    if not libraries.allowed(cand.get("license")):
        raise AudioError(f"license '{cand.get('license')}' is not allowed for commercial use (R9)")
    existing = db.scalar(select(AudioFile).where(AudioFile.source == f"{cand['provider']}:{cand['external_id']}"))
    if existing is not None:
        return existing
    ext = Path(cand["download_url"].split("?")[0]).suffix.lower() or ".mp3"
    rel = f"audio_library/{cand['provider']}_{cand['external_id']}{ext if len(ext) <= 5 else '.mp3'}"
    libraries.download(cand["download_url"], storage.abspath(rel))
    bpm = None
    if kind == "music":
        bpm = _tempo(storage.abspath(rel))
    af = AudioFile(type=kind, source=f"{cand['provider']}:{cand['external_id']}", license=cand["license"],
                   attribution_text=cand["attribution_text"], bpm=bpm, file_path=rel)
    db.add(af)
    db.flush()
    return af


def _tempo(path: Path) -> float | None:
    try:
        import librosa

        y, sr = librosa.load(str(path), sr=22050, mono=True, duration=120)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        return round(float(tempo if not hasattr(tempo, "__len__") else tempo[0]), 1)
    except Exception:
        return None


def _beat_times(path: Path) -> list[float]:
    """Beats of a source track without a sidecar (render: a user-chosen track), with the current beat tracking
    (whole track, fine onset envelope; music_analysis.track_beats) rather than librosa's trimmed default."""
    return music_analysis.track_beats(path)[0]


def music_grid_on_timeline(db: Session, plan: Plan, a: AudioPlan) -> dict:
    """The music item's beat grid on the output timeline, read by p5_render.service, after the
    music edit (in-point, stretch, loops): {"beats", "downbeats", "strengths" (per beat, 0-1 or None), "accents"
    ([{"t", "kind": downbeat | section | peak, "strength"}]), "bpm", "beats_per_bar", "audio_file_id", "source",
    "code_version"}; empty lists without a music item."""
    for it, af in items_of(db, a):
        if af.type != "music":
            continue
        an = music_analysis.load_analysis(af.file_path) or analyze_file(db, af, use_models=False)
        ed = plan_music_edit(db, plan, af, an)
        g = edit_grid(ed, an)
        end, off = it.end_time - it.start_time, it.start_time
        keep = [k for k, t in enumerate(g["beats"]) if t <= end]
        return {**g, "beats": [round(g["beats"][k] + off, 3) for k in keep],
                "strengths": [g["strengths"][k] for k in keep],
                "downbeats": [round(t + off, 3) for t in g["downbeats"] if t <= end],
                "accents": [{**x, "t": round(x["t"] + off, 3)} for x in g["accents"] if x["t"] <= end],
                "audio_file_id": af.audio_file_id,
                "source": f"music item {af.audio_file_id} (edited: in-point {ed.in_point:.2f} s)"}
    return {"beats": [], "downbeats": [], "strengths": [], "accents": [], "source": "no music"}


def music_beats_on_timeline(db: Session, plan: Plan, a: AudioPlan) -> tuple[list[float], list[float], str]:
    """Beats and downbeats of the AI music item on the output timeline, after the music edit (in-point and
    loops): (beats, downbeats, source). Empty without a music item. The full grid: ``music_grid_on_timeline``."""
    g = music_grid_on_timeline(db, plan, a)
    return g["beats"], g["downbeats"], g["source"]


def use_track(db: Session, plan: Plan, af: AudioFile, user_id: int | None, slot_number: int | None = None,
              align: bool = True) -> dict:
    """Place a licensed music bed (whole video) or a sound effect (at a slot) in the audio plan."""
    require_license(af)
    cfg = load_settings("audio")
    a = _audio_plan(db, plan)
    a.mode = "ai"
    tl = _timeline(db, plan)
    total = round(sum(r["length"] for r in tl), 3)
    notes: list[dict] = []
    if af.type == "music":
        for it, f in items_of(db, a):
            if f.type == "music":
                db.delete(it)
        mc = cfg.get("music")
        # the level is relative to the prepared bed; ducking under the voice is an envelope at render time
        add_item(db, a, af, 0.0, total, mc["level_db"])
        analysis = music_analysis.load_analysis(af.file_path) or music_analysis.analyze(af.file_path,
                                                                                         use_models=False)
        ed = plan_music_edit(db, plan, af, analysis)
        ba = cfg.get("beat_align")
        # a landed voiceover take leads the cuts (voice-led; only the climax is bar-locked): placing a track
        # never moves them, so a music retry cannot shift the closing cut
        voice_led = bool((_meta(plan).get("voiceover") or {}).get("take"))
        if align and ba["enabled"] and plan.status == "draft" and not voice_led:
            # beats in video time: the track's beats shifted by the in-point (first segment)
            beats_v = [round(b - ed.in_point, 3) for b in analysis["measurements"]["beats"] if b >= ed.in_point]
            notes = align_plan_to_beats(db, plan, beats_v, ba["tolerance_sec"], user_id)
            if notes:
                ed = plan_music_edit(db, plan, af, analysis)
        _store_music_edit(plan, af, ed, analysis)
    else:
        if slot_number is None or not 1 <= slot_number <= len(tl):
            raise AudioError("a sound effect needs a slot number")
        r = tl[slot_number - 1]
        sc = cfg.get("sfx")
        add_item(db, a, af, r["start"], r["start"] + min(r["length"], sc["max_duration_sec"]), sc["level_db"])
    _log(plan, user_id, "audio_track", audio_file_id=af.audio_file_id, type=af.type, beat_align=notes)
    db.commit()
    return {"audio_file_id": af.audio_file_id, "beat_align": notes}


def align_plan_to_beats(db: Session, plan: Plan, beat_times: list[float], tolerance: float,
                        user_id: int | None) -> list[dict]:
    rows = plan_slots(db, plan)
    tslots = (plan.plan_meta or {}).get("template", {}).get("slots", [])
    lengths = [round(s.out_point - s.in_point, 3) for _, s in rows]
    # a slot never gets shorter than its voiceover needs
    needs = {int(k): v for k, v in (_meta(plan).get("voiceover") or {}).get("needs", {}).items()}
    ranges = [(max(t["min_sec"], needs.get(s.slot_id, 0.0)), t["max_sec"])
              for t, (_, s) in zip(tslots[: len(rows)], rows, strict=False)]
    max_len = [round(db.get(Clip, s.clip_id).end_time - s.in_point, 3) for _, s in rows]
    new, notes = beatmod.align_cuts(lengths, ranges, max_len, beat_times, tolerance)
    for (_, s), ln in zip(rows, new, strict=True):
        s.out_point = round(s.in_point + ln, 3)
    if notes:
        _log(plan, user_id, "beat_align", cuts=notes)
        db.flush()
        recheck(db, plan)
    return notes


def upload_audio(db: Session, file_path_rel: str, kind: str, license_code: str, attribution: str | None,
                 rights_confirmed: bool, source: str | None) -> AudioFile:
    """UC08 custom music / SFX: stored only with a license record (R9)."""
    allowed = load_settings("audio").get("allowed_licenses")
    if license_code == "owned":
        if not rights_confirmed:
            raise AudioError("confirm that you own the rights to this audio")
    elif license_code not in allowed:
        raise AudioError(f"license '{license_code}' not allowed; use one of {sorted(allowed)} or 'owned'")
    elif allowed[license_code]["attribution_required"] and not (attribution or "").strip():
        raise AudioError(f"license '{license_code}' needs an attribution text")
    af = AudioFile(type=kind, source=source or "user upload", license=license_code,
                   attribution_text=(attribution or "").strip() or None, file_path=file_path_rel,
                   bpm=_tempo(storage.abspath(file_path_rel)) if kind == "music" else None)
    db.add(af)
    db.commit()
    return af


def remove_item(db: Session, plan: Plan, item_id: int, user_id: int) -> None:
    a = _audio_plan(db, plan)
    was_music = any(it.audio_item_id == item_id and f.type == "music" for it, f in items_of(db, a))
    db.execute(delete(AudioItem).where(AudioItem.audio_item_id == item_id, AudioItem.audio_plan_id ==
                                       a.audio_plan_id))
    if was_music:  # the music edit and its beat grid belong to the removed track; auto music never re-adds it
        _set_meta(plan, music_edit=None, beat_grid=None, music_removed_by_user=True)
    _log(plan, user_id, "audio_item_removed", audio_item_id=item_id)
    db.commit()


# ----------------------------------------------------------------------------- UC12 script edits
def edit_script(db: Session, plan: Plan, edits: dict[int, str], user_id: int) -> dict:
    if plan.status != "draft":
        raise PlanningError("the plan is approved; reopen it before changing the voiceover")
    a = _audio_plan(db, plan)
    sc = script_of(a)
    if not sc:
        raise AudioError("no voiceover script yet; create the AI audio plan first")
    cfg = load_settings("audio")
    vo = cfg.get("voiceover")
    tl = _timeline(db, plan)
    by_slot = {r["slot"].slot_id: r for r in tl}
    voiced = voiced_roles_of(sc.get("story"))  # the concept's narrated roles, as when the script was written
    lines = {ln["slot_id"]: ln for ln in sc.get("lines", [])}
    for sid, text in edits.items():
        if sid not in by_slot:
            raise AudioError(f"slot {sid} is not in this plan")
        r = by_slot[sid]
        lines[sid] = {"slot_id": sid, "slot": r["number"], "text": text.strip()}
    check = {"lines": [{"slot": ln["slot"], "text": ln["text"]} for ln in lines.values()],
             "music_query": sc.get("music_query") or "x", "tempo_bpm": sc.get("tempo_bpm") or [1, 1], "sfx": []}
    slots = [SlotBrief(r["number"], r["role"], r["length"], "", None, r["role"] in voiced) for r in tl]
    brief = db.get(Brief, plan.brief_id)
    lang = langmod.resolve(brief).code  # the edited lines are checked with the script language's limits
    errs = validate_audio(check, slots, langmod.words_per_second(lang, vo["words_per_second_max"]),
                          vo["lead_in_sec"], load_settings("selection").get("claim_terms"),
                          cfg.get("sfx")["max_per_video"], lang)
    if errs:
        raise AudioError("; ".join(errs))
    before = {ln["slot_id"]: ln["text"] for ln in sc.get("lines", [])}
    sc["lines"] = sorted(lines.values(), key=lambda x: x["slot"])
    sc["fact_check"] = voiceover_fact_warnings(sc["lines"], brief, db.get(Project, brief.project_id))  # R9
    a.voiceover_script = json.dumps(sc, ensure_ascii=False)
    for sid in edits:
        if before.get(sid) != lines[sid]["text"]:
            slot = db.get(Slot, sid)
            db.add(Feedback(slot_id=sid, suggested_clip_id=slot.clip_id, selected_clip_id=slot.clip_id,
                            type="edit_voiceover"))
            _log(plan, user_id, "edit_voiceover", slot_id=sid, before=before.get(sid), after=lines[sid]["text"])
    for it, af in items_of(db, a):
        if af.type == "voiceover":
            db.delete(it)
    db.flush()
    st = _voiceover(db, plan, a, tl, sc["lines"])
    _set_meta(plan, voiceover=st)
    db.commit()
    return {"script": sc, "voiceover": st}


# ----------------------------------------------------------------------------- music: analysis, edit, generation
def _analysis_summary(an: dict | None) -> dict | None:
    if not an:
        return None
    m = an["measurements"]
    obs = an.get("observation") or {}
    return {"tempo": m["tempo"], "duration": m["duration"], "sections": len(m["sections"]), "peak": an.get("peak"),
            "decision": an.get("decision"), "observation_status": obs.get("status"),
            "model_version": (obs.get("trace") or {}).get("model_version"), "instruction": obs.get("instruction"),
            "code_version": an.get("code_version")}


def edit_beats(ed: MusicEdit, analysis: dict) -> tuple[list[float], list[float]]:
    """Track beats/downbeats mapped onto the output timeline through the edit segments (pure)."""
    m = analysis["measurements"]
    r = ed.tempo_ratio or 1.0  # edit times are stretched track times
    out: list[list[float]] = [[], []]
    for k, key in enumerate(("beats", "downbeats")):
        for seg in ed.segments:
            out[k] += [round(seg.dst_start + b / r - seg.src_in, 3) for b in m[key]
                       if seg.src_in <= b / r < seg.src_out]
        out[k] = sorted(t for t in set(out[k]) if 0 <= t <= ed.total)
    return out[0], out[1]


def _map_times(ed: MusicEdit, times: list[float]) -> list[tuple[float, int]]:
    """(output time, index into ``times``) of track times through the edit segments, first use of each output time."""
    r = ed.tempo_ratio or 1.0  # edit times are stretched track times
    out: dict[float, int] = {}
    for seg in ed.segments:
        for i, b in enumerate(times):
            if seg.src_in <= b / r < seg.src_out:
                t = round(seg.dst_start + b / r - seg.src_in, 3)
                if 0 <= t <= ed.total:
                    out.setdefault(t, i)
    return sorted(out.items())


def edit_grid(ed: MusicEdit, analysis: dict) -> dict:
    """The track's beats, downbeats, per-beat strength and accents on the edit's timeline (pure).
    Accents (audio.json beat_accents): downbeats at least ``min_strength`` strong (every beat with
    ``downbeats_only`` off), the starts of the track's sections after the first and the landed peak. The render
    picks its speed ramps / hits from them by its own budget; code measures, no model."""
    m = analysis["measurements"]
    cfg = load_settings("audio").get("beat_accents")
    st = m.get("beat_strength") or []
    beats = _map_times(ed, m["beats"])
    downs = {t for t, _ in _map_times(ed, m["downbeats"])}
    strengths = [st[i] if i < len(st) else None for _, i in beats]
    acc = [{"t": t, "kind": "downbeat" if t in downs else "beat", "strength": s}
           for (t, _), s in zip(beats, strengths, strict=True)
           if s is not None and s >= cfg["min_strength"] and (t in downs or not cfg["downbeats_only"])]
    if cfg["section_starts"]:
        acc += [{"t": t, "kind": "section", "strength": None}
                for t, _ in _map_times(ed, [x["start"] for x in (m.get("sections") or [])[1:]])]
    if cfg["peak"] and ed.peak_lands_at is not None and 0 <= ed.peak_lands_at <= ed.total:
        acc.append({"t": round(ed.peak_lands_at, 3), "kind": "peak", "strength": None})
    acc.sort(key=lambda x: (x["t"], x["kind"]))
    return {"beats": [t for t, _ in beats], "downbeats": sorted(downs), "strengths": strengths, "accents": acc,
            # the bed is stretched by tempo_ratio onto the grid: the tempo heard in the video
            "bpm": round(m["tempo"] * (ed.tempo_ratio or 1.0), 2) if m.get("tempo") else None,
            "beats_per_bar": load_settings("audio").get("music_analysis")["beats_per_bar"],
            "code_version": analysis.get("code_version")}


def _store_music_edit(plan: Plan, af: AudioFile, ed: MusicEdit, analysis: dict) -> None:
    """plan_meta.audio.music_edit (decision + analysis summary) and beat_grid (output-timeline beats for the
    beat-synced edit tools of the render; with strengths and accents, ``edit_grid``)."""
    beats, downs = edit_beats(ed, analysis)
    g = edit_grid(ed, analysis)
    _set_meta(plan, music_edit={"audio_file_id": af.audio_file_id, **ed.as_dict(),
                                "analysis": _analysis_summary(analysis)},
              beat_grid={"source": str(af.audio_file_id), "bpm": analysis["measurements"]["tempo"],
                         "times": beats, "downbeats": downs, "in_point": ed.in_point,
                         "strengths": g["strengths"] if g["beats"] == beats else None, "accents": g["accents"],
                         "beats_per_bar": g["beats_per_bar"], "code_version": g["code_version"]})


def final_hit(beats: list[float], strengths: list[float] | None, release: float | None,
              min_strength: float | None) -> float | None:
    """The track's final hit (pure): its last beat at or before the release with an onset strength of at least
    ``min_strength`` (music_analysis beat_strength, 0-1 against its own strong beats). None without strengths."""
    if release is None or not strengths or min_strength is None or len(strengths) != len(beats):
        return None
    hits = [b for b, s in zip(beats, strengths, strict=True) if b <= release + 1e-6 and s >= min_strength]
    return round(hits[-1], 3) if hits else None


def _climax_row(plan: Plan, tl: list[dict]) -> dict | None:
    """The climax slot the music hits: the one whose cut planning put on a bar with role "climax"
    (cut_grid.snap.template.bars: the cut into the held payoff, the last climax slot), else
    the first slot of the ``align_peak_to`` role."""
    target = load_settings("audio").get("music_edit")["align_peak_to"]
    g = gridmod.grid_of(plan)
    bars = (((g or {}).get("snap") or {}).get("template") or {}).get("bars") or []
    for b in bars:
        k = b.get("cut") if isinstance(b, dict) and b.get("role") == target else None
        if isinstance(k, int) and 0 <= k < len(tl) and tl[k]["role"] == target:
            return tl[k]
    return next((r for r in tl if r["role"] == target), None)


def _climax_start(plan: Plan, tl: list[dict]) -> float | None:
    r = _climax_row(plan, tl)
    return r["start"] if r else None


def plan_music_edit(db: Session, plan: Plan, af: AudioFile, analysis: dict | None = None,
                    end_card_start: float | None = None, speech_end: float | None = None) -> MusicEdit:
    """Code decision for the music bed of this plan (pure ``plan_edit`` on the stored analysis). ``speech_end``
    (the mix: the last spoken word) keeps the ending out from under the voice (N-6)."""
    analysis = analysis or music_analysis.load_analysis(af.file_path) or music_analysis.analyze(af.file_path,
                                                                                                use_models=False)
    tl = _timeline(db, plan)
    total = round(sum(r["length"] for r in tl), 3)
    m = analysis["measurements"]
    dec = analysis.get("decision") or {}
    peak = analysis.get("peak")
    fade_out = load_settings("audio").get("music")["fade_out_sec"]
    onset = m.get("onset_sec")
    if onset is None:  # a sidecar made before this measure
        onset = music_analysis.onset_of(af.file_path)
    release = m.get("release_sec")  # where the music ends (a sidecar made before it: measured now)
    if release is None:
        release = music_analysis.release_of(af.file_path)
    # PQ-7: with a cut grid the track is stretched onto the grid tempo and its beats lock to the grid
    grid = gridmod.grid_of(plan)
    r, why = (1.0, None)
    if grid:
        cg = load_settings("audio").get("cut_grid")
        r, why = gridmod.tempo_ratio(gridmod.track_bpm(m["beats"], cg["tempo_run_tol"]), grid["bpm"],
                                     cg["max_stretch"])

    def sc(x):
        return None if x is None else x / r

    mend = load_settings("audio").get("music_ending")
    hit = final_hit(m.get("beats") or [], m.get("beat_strength"), release, mend.get("hit_strength_min"))
    ed = plan_edit(m["duration"] / r, [d / r for d in m["downbeats"]], total, sc(peak["start"] if peak else None),
                   _climax_start(plan, tl), dec.get("intro") == "quiet", load_settings("audio").get("music_edit"),
                   fade_out,
                   sc(onset), [b / r for b in m["beats"]] if grid else None, sc(release),
                   cut_at=end_card_start, hit_end=mend.get("mode") == "hit", final_hit=sc(hit),
                   hit_lead=mend.get("min_hit_lead_sec", 0.0))
    ed.tempo_ratio = r
    if why:
        ed.notes.append(f"cut grid: {why}")
    if grid and (why or "").startswith("stretched"):  # a track the grid cannot reach is left as it is
        _lock_to_grid(ed, analysis, grid)
        ed.release_at = music_edit.out_time(ed.segments, sc(release))  # the lock moved the source positions
        ed.hit_at = music_edit.out_time(ed.segments, sc(hit if hit is not None else release))
    pn = payoff_slot(plan, tl) if (_meta(plan).get("voiceover") or {}).get("generated") else None
    if pn is not None and _phase_to_cut(ed, analysis, next(r["start"] for r in tl if r["number"] == pn),
                                        m["duration"] / r):
        ed.release_at = music_edit.out_time(ed.segments, sc(release))
        ed.hit_at = music_edit.out_time(ed.segments, sc(hit if hit is not None else release))
    if end_card_start is not None:  # the render knows the end card; the music resolves over it
        ed.fade_out, ed.fade_curve, note = music_ending(total, end_card_start, fade_out, mend, ed.release_at,
                                                        ed.hit_at, speech_end)
        ed.notes.append(note)
    return ed


def nat_gate(measures: dict, limits: dict) -> list[dict]:
    from app.p4_planning.audio import naturalness as nat

    return nat.gate(measures, limits)


def _dropout(plan: Plan, climax: tuple[float, float] | None, an: dict, ed: MusicEdit) -> dict | None:
    """One short drop-out of the bed that ends on the climax cut (one
    beat or half a beat within ``music_edit.dropout`` min/max), so the climax lands on the music coming back.
    None without a climax slot or when it starts too early."""
    cfg = load_settings("audio").get("music_edit").get("dropout") or {}
    if not cfg.get("enabled") or climax is None or climax[0] < cfg["min_climax_sec"]:
        return None
    g = gridmod.grid_of(plan)
    tempo = (an.get("measurements") or {}).get("tempo")
    beat = g["beat_sec"] if g else (60.0 / (tempo / (ed.tempo_ratio or 1.0)) if tempo else None)
    sec = music_edit.dropout_len(beat, cfg["min_sec"], cfg["max_sec"])
    end = round(climax[0], 3)
    start = round(end - sec, 3)
    return {"start": start, "end": end, "sec": sec, "floor_db": cfg["floor_db"], "ramp_sec": cfg["ramp_sec"],
            "expr": music_edit.dropout_expr(start, end, cfg["ramp_sec"], cfg["floor_db"])}


def _lock_to_grid(ed: MusicEdit, analysis: dict, grid: dict) -> None:
    """PQ-7: after the global stretch the whole bed shifts by the median offset of its beats from the grid
    (an exact shift of the source positions, at most half a beat; no stretch), so one off-line beat at the in-point
    does not set the phase. Then it shifts by whole beats so the track's downbeats land on the plan's bars
    (grid beats 0, 4, 8 ... from the grid offset; planning snaps the cuts into the climax and the closing to them),
    only where the bed stays inside the track and the peak stays within ``music_edit.max_peak_shift_sec`` of its
    target. Recorded in the edit notes (R8)."""
    beats, _ = edit_beats(ed, analysis)
    off = gridmod.phase_offset(beats, grid, ed.total)
    dur = analysis["measurements"]["duration"] / (ed.tempo_ratio or 1.0)
    if abs(off) > 1e-3 and _shift_ok(ed, off, dur):
        _shift_bed(ed, off)
        ed.notes.append(f"cut grid: beat phase moved {off * 1000:+.0f} ms (median beat offset)")
    _, downs = edit_beats(ed, analysis)
    bpb = load_settings("audio").get("music_analysis")["beats_per_bar"]
    max_peak = load_settings("audio").get("music_edit")["max_peak_shift_sec"]
    step = grid["beat_sec"]

    def fits(n: int) -> bool:
        d = n * step
        moved = None if ed.peak_lands_at is None else ed.peak_lands_at - d
        peak_ok = (ed.peak_target is None or moved is None or abs(moved - ed.peak_target) <= max_peak + 1e-6
                   or abs(moved - ed.peak_target) <= abs(ed.peak_lands_at - ed.peak_target) + 1e-6)
        return n == 0 or (_shift_ok(ed, d, dur) and peak_ok)

    n = gridmod.bar_shift(downs, grid, ed.total, bpb, [k for k in range(-(bpb // 2), bpb - bpb // 2) if fits(k)])
    if n:
        _shift_bed(ed, n * step)
        ed.notes.append(f"cut grid: downbeats moved {-n:+d} beat(s) onto the plan's bars ({bpb} beats a bar)")


def _phase_to_cut(ed: MusicEdit, analysis: dict, cut: float, dur: float) -> bool:
    """The music follows the voice-led edit: with a voiceover the cut into
    the payoff is where the voice put it, so when no downbeat or accent of the bed is within one frame of it the
    bed's phase moves by the smallest shift (at most ``music_edit.payoff_phase.max_shift_beats`` beats) that puts
    the nearest one on the cut and keeps the bed inside the track; one that is also a beat comes first (PQ-7
    beat_cuts counts this bar-locked cut against the beats, payoff_on_accent against the downbeats and accents). The
    grid lock comes first. Returns whether it moved (noted in the edit)."""
    pc = load_settings("audio").get("music_edit").get("payoff_phase") or {}
    if not pc.get("enabled"):
        return False
    g = edit_grid(ed, analysis)
    strong = sorted({round(float(t), 3) for t in g["downbeats"]} | {round(float(a["t"]), 3) for a in g["accents"]})
    beats = sorted(float(b) for b in g["beats"])
    if not strong or len(beats) < 2:
        return False
    tol = 1.0 / load_settings("render").get("output")["fps"]
    if min(abs(t - cut) for t in strong) <= tol + 1e-6:
        return False
    step = statistics.median(b - a for a, b in zip(beats, beats[1:], strict=False))
    lim = pc["max_shift_beats"] * step + 1e-6

    def on_beat(t: float) -> bool:   # PQ-7 beat_cuts counts the cut too: a strong point on a beat comes first
        return any(abs(t - b) <= 1e-3 for b in beats)

    late = float(pc.get("max_late_start_sec") or 0.0)
    for t in sorted((x for x in strong if abs(cut - x) <= lim), key=lambda x: (not on_beat(x), abs(x - cut), x)):
        move = round(cut - t, 3)   # the bed's beats come ``move`` later on the output timeline
        if _shift_ok(ed, -move, dur, late):
            _shift_bed(ed, -move)
            kind = "downbeat" if any(abs(t - x) < 1e-3 for x in g["downbeats"]) else "accent"
            ed.notes.append(f"payoff phase: the bed moved {move * 1000:+.0f} ms so its {kind} at {t:.3f} s lands "
                            f"on the payoff cut {cut:.3f} s" + (f"; it enters {ed.segments[0].dst_start:.3f} s after "
                                                               "the start" if ed.segments[0].dst_start > 0 else ""))
            return True
    ed.notes.append(f"payoff phase: no downbeat or accent within {pc['max_shift_beats']} beats of the payoff cut "
                    f"{cut:.3f} s fits the track")
    return False


def _shift_ok(ed: MusicEdit, d: float, dur: float, late: float = 0.0) -> bool:
    """The shifted bed stays inside the track; with ``late`` (the payoff phase) the first segment may
    start up to that much before the track's start, i.e. the bed enters that much after the video starts."""
    return all((0 <= s.src_in + d or (k == 0 and s.src_in + d >= -late - 1e-9)) and s.src_out + d <= dur
               for k, s in enumerate(ed.segments))


def _shift_bed(ed: MusicEdit, d: float) -> None:
    """Play the bed ``d`` seconds later in the track (its beats come ``d`` earlier on the output timeline). A first
    segment that would start before the track's start starts at the track's start that much later on the output
    (``dst_start``; ``music_edit.bed_filter`` delays it), so every beat keeps its output time."""
    segs = []
    for k, s in enumerate(ed.segments):
        a, b = round(s.src_in + d, 3), round(s.src_out + d, 3)
        segs.append(type(s)(0.0, b, round(s.dst_start - a, 3)) if k == 0 and a < 0 else type(s)(a, b, s.dst_start))
    ed.segments = segs
    ed.in_point = round(ed.in_point + d, 3)
    if ed.peak_lands_at is not None:
        ed.peak_lands_at = round(ed.peak_lands_at - d, 3)


def analyze_file(db: Session, af: AudioFile, use_models: bool = True, project_id: int | None = None,
                 section_hints: list[float] | None = None) -> dict:
    instrumental = af.type == "music" and af.license == "generated"
    return music_analysis.analyze(af.file_path, use_models=use_models, instrumental_known=instrumental,
                                  project_id=project_id, section_hints=section_hints, tempo_hint=af.bpm)


def analyze_job(audio_file_id: int, plan_id: int | None = None) -> None:
    """RQ: model observation of a track (GLM + Gemini via the router), then the plan's music edit is refreshed."""
    db = SessionLocal()
    try:
        af = db.get(AudioFile, audio_file_id)
        plan = db.get(Plan, plan_id) if plan_id else None
        pid = db.get(Brief, plan.brief_id).project_id if plan else None
        an = analyze_file(db, af, True, pid)
        if plan is not None:
            _store_music_edit(plan, af, plan_music_edit(db, plan, af, an), an)
            db.commit()
    except Exception:
        db.rollback()
        log.error("music analysis %s failed: %s", audio_file_id, traceback.format_exc())
    finally:
        db.close()


def _plan_info(db: Session, plan: Plan, tl: list[dict]) -> dict:
    return {"story": (plan.plan_meta or {}).get("story"),
            "slots": [{"number": r["number"], "role": r["role"], "length": r["length"],
                       "description": (db.get(Clip, r["slot"].clip_id).description or "")[:200]} for r in tl]}


def music_targets(db: Session, plan: Plan) -> dict:
    """Code decisions for a generated track: length, BPM, sections."""
    g = load_settings("audio").get("music_generation")
    tl = _timeline(db, plan)
    total = round(sum(r["length"] for r in tl), 3)
    brief = db.get(Brief, plan.brief_id)
    profile = db.get(Profile, brief.profile_id) if brief.profile_id else None
    prof_bpm = profile.music_tempo if profile is not None and profile.approval_status == "approved" else None
    sc = script_of(_audio_plan(db, plan))
    rng = sc.get("tempo_bpm") if isinstance(sc.get("tempo_bpm"), list) and len(sc["tempo_bpm"]) == 2 else None
    lo, hi = g["bpm_range"]
    if rng:  # the audio plan's tempo range narrows the settings range (never widens it)
        lo, hi = max(lo, min(rng)), min(hi, max(rng))
        if lo > hi:
            lo, hi = g["bpm_range"]
    bpm, how = music_prompt.target_bpm([r["length"] for r in tl], (lo, hi), g["beats_per_cut"], g["bpm_preferred"],
                                       prof_bpm)
    grid = gridmod.grid_of(plan)
    if grid:  # PQ-7: the cuts are on the plan's grid; the track is asked for that tempo
        bpm, how = grid["bpm"], "plan cut grid"
    secs = music_prompt.sections_from_timeline([r["role"] for r in tl], [r["length"] for r in tl],
                                               g["section_of_role"], g["min_section_sec"], g["tail_sec"])
    return {"total": total, "duration": round(total + g["tail_sec"], 3), "bpm": bpm, "bpm_source": how,
            "bpm_range": [lo, hi], "sections": secs, "timeline": tl}


def write_music_prompt(db: Session, plan: Plan, tg: dict) -> tuple[dict, dict]:
    """Task ``music_prompt`` through the router (Claude by default); code validates, at most 2 corrections."""
    from app.core.llm.base import TextPart
    from app.core.llm.router import run_task

    brief = db.get(Brief, plan.brief_id)
    profile = db.get(Profile, brief.profile_id) if brief.profile_id else None
    prof = None if profile is None or profile.approval_status != "approved" else {
        "dominant_emotion": profile.dominant_emotion, "music_tempo": profile.music_tempo}
    style = (plan.plan_meta or {}).get("style")
    style_name = style.get("profile") if isinstance(style, dict) else style
    ctx = {"product_name": brief.product_name, "brand_name": brief.brand_name, "goal": brief.goal,
           "cta_text": brief.cta_text}
    # purpose, audience and avoid may shape the mood; no fact check here (the answer is style words, not copy).
    # Without user text the prompt is byte-identical (RQ2) and the tag is None.
    text, bc_tag = with_brief_context(
        music_prompt.build_prompt(ctx, tg["sections"], tg["bpm"], tg["duration"],
                                  _plan_info(db, plan, tg["timeline"]), prof, style_name),
        brief, db.get(Project, brief.project_id))
    # set variety: a set ad's planned music lane goes into the prompt and is checked in the answer;
    # without a set ledger the prompt is unchanged (RQ2)
    from app.p4_planning.audio import set_voice

    led = set_voice.ledger(plan)
    lane = (led or {}).get("music_lane") if isinstance((led or {}).get("music_lane"), dict) else None
    if lane:
        text = f"{text}\n\n{set_voice.lane_prompt_line(lane)}"
    instruction = load_instruction(music_prompt.TASK)
    g = load_settings("audio").get("music_generation")
    rounds = load_settings("llm").get("max_correction_rounds")

    def attempt(provider, cfg):
        history: list[tuple[str, str]] = []
        for i in range(rounds + 1):
            res = provider.complete_json(system=instruction.text, parts=[TextPart(text)],
                                         schema=music_prompt.prompt_schema(), max_tokens=cfg.get("max_tokens", 4000),
                                         task=music_prompt.TASK, history=history)
            errs = music_prompt.validate_prompt(res.data, tg["sections"], g)
            if not errs and lane:
                errs = set_voice.lane_errors(res.data, lane)
            if not errs:
                return res, i
            if i == rounds:
                err = LLMError(f"invalid music description after {rounds} corrections: {errs[:3]}")
                err.kind = "invalid_output"
                raise err
            history.append((res.raw_text, "Fix these errors and return the complete JSON again:\n"
                            + "\n".join(f"- {e}" for e in errs)))
        raise AssertionError("unreachable")  # pragma: no cover

    out = run_task(music_prompt.TASK, attempt, None, brief.project_id)
    res, rounds_used = out.result
    data = set_voice.apply_lane(res.data, lane, g["max_styles"]) if lane else res.data
    return data, {**out.trace(), "instruction": instruction.tag, "brief_context": bc_tag,
                  "correction_rounds": rounds_used, "llm_log": res.log_path,
                  **({"set_lane": lane} if lane else {})}


def request_bpm(tg: dict, attempt: int, double_below: float | None) -> tuple[float, str]:
    """The tempo a generated track is asked for (pure). A grid slower than ``double_below`` is asked for in
    double time on the first attempt
    (models keep an upbeat tempo far better than a slow one; the tempo rule takes double time as on the grid);
    a later attempt asks for the grid tempo itself."""
    bpm, how = tg["bpm"], tg["bpm_source"]
    if how == "plan cut grid" and double_below and bpm < double_below and attempt == 0:
        return round(2 * bpm, 1), "plan cut grid, double time"
    return bpm, how if attempt == 0 else f"{how} (attempt {attempt + 1})"


def generate_music(db: Session, plan: Plan, model: str | None, user_id: int | None, attempt: int = 0) -> dict:
    fm = load_settings("audio").get("fal_music")
    project_id = db.get(Brief, plan.brief_id).project_id
    sel = fal_adapter.selection_for("music_generation", project_id)
    if model and model != sel["model"]:
        sel = {**sel, "model": model, "selection_source": "request"}
    model = sel["model"]
    if model not in fm["models"]:
        raise AudioError(f"music model '{model}' has no request mapping in audio.json; "
                         f"use one of {sorted(fm['models'])}")
    if not fal_adapter.enabled():
        raise AudioError("FAL_KEY is not set: AI music cannot be generated (library music still works)")
    from app.p4_planning.audio.auto_music import cfg as auto_cfg
    from app.p4_planning.audio.auto_music import with_deadline

    to = auto_cfg()["timeouts"]
    paid = paid_unfinished(db, plan)
    if paid is not None:  # the track of a run that stopped after paying: no second payment
        af, g = paid
        model = g.get("model") or model
        _log(plan, user_id, "music_reused", audio_file_id=af.audio_file_id, model=model,
             request_id=(g.get("fal") or {}).get("request_id"))
    else:
        tg = music_targets(db, plan)
        bpm, how = request_bpm(tg, attempt, load_settings("audio").get("music_generation").get("double_time_below_bpm"))
        tg = {**tg, "bpm": bpm, "bpm_source": how}
        answer, trace = with_deadline(lambda: write_music_prompt(db, plan, tg), to["prompt_sec"], "music prompt")
        if trace.get("set_lane"):  # set variety: what the track was asked for (the band of the grid tempo it is on)
            from app.p4_planning.audio import set_voice

            grid_bpm = (gridmod.grid_of(plan) or {}).get("bpm") or tg["bpm"]
            used = {**trace["set_lane"], "bpm_band": set_voice.band_of(grid_bpm)}
            set_voice.write_ledger(plan, music_lane_used=used)
            _log(plan, user_id, "set_music_lane_used", **used)
        voiced = bool((_meta(plan).get("voiceover") or {}).get("generated"))  # N-6: a continuous bed under it
        args = music_prompt.generation_args(model, answer, tg["sections"], tg["bpm"], tg["duration"], voiced=voiced)
        _set_meta(plan, music_generation={
            "status": "generating", "model": model, "selection": sel, "description": answer, "prompt_trace": trace,
            "arguments": args,
            "targets": {k: v for k, v in tg.items() if k not in ("sections", "timeline")},
            "sections": [s.as_dict() for s in tg["sections"]],
            "cost_estimate_usd": music_prompt.estimate_cost(model, args), "at": now_iso()})
        db.commit()
        # bounded by fal.json (run_timeout_sec for submit + polling, download_timeout_sec per file)
        res = fal_adapter.run(model, args, task="music_generation",
                              download_dir=f"audio_library/generated/plan_{plan.plan_id}")
        rel = fal_adapter.audio_file(res)
        if not rel:
            raise AudioError(f"{model}: no audio file in the response")
        af = AudioFile(type="music", source=f"fal:{model}:{res.request_id}", license="generated",
                       attribution_text=f"Music generated with {model} via fal.ai", bpm=tg["bpm"], file_path=rel)
        db.add(af)
        db.flush()
        # the paid track is kept before its analysis, so a run that stops later never pays twice
        _set_meta(plan, music_generation={**_meta(plan).get("music_generation", {}), "status": "downloaded",
                                          "audio_file_id": af.audio_file_id, "fal": res.as_trace(),
                                          "at": now_iso()})
        db.commit()
        g = _meta(plan)["music_generation"]
    # a composition plan fixes the section lengths, so its section starts are the track's sections (snapped to
    # downbeats); a text-only model gets clustered sections. The sections are the ones the track was made for.
    hints = ([s["start"] for s in g.get("sections", [])[1:]]
             if fm["models"].get(model, {}).get("composition_plan") else None)
    an = with_deadline(lambda: analyze_file(db, af, True, project_id, section_hints=hints), to["analysis_sec"],
                       "music analysis")
    placed = use_track(db, plan, af, user_id)
    _set_meta(plan, music_generation={**_meta(plan).get("music_generation", {}), "status": "done",
                                      "audio_file_id": af.audio_file_id, "reused": paid is not None,
                                      "analysis": _analysis_summary(an), "at": now_iso()})
    gm = _meta(plan).get("music_generation") or {}
    usage = ((gm.get("fal") or {}).get("usage") or {}).get("est_cost_usd")
    # the ledger entry of this payment (one per paid track; a reused unfinished run is logged here once): the
    # per-plan music cap is the sum of these (auto_music.spent_ledger)
    _log(plan, user_id, "music_generated", audio_file_id=af.audio_file_id, model=model,
         cost_usd=usage if usage is not None else gm.get("cost_estimate_usd"))
    db.commit()
    return {"audio_file_id": af.audio_file_id, "reused": paid is not None, **placed}


def paid_unfinished(db: Session, plan: Plan) -> tuple[AudioFile, dict] | None:
    """A generated track this plan paid for whose run did not finish (downloaded, then stopped), or None."""
    g = _meta(plan).get("music_generation") or {}
    if g.get("status") == "done" or not g.get("audio_file_id"):
        return None
    af = db.get(AudioFile, g["audio_file_id"])
    if af is None or af.license != "generated" or not storage.abspath(af.file_path).is_file():
        return None
    return af, g


def generate_music_job(plan_id: int, model: str | None = None, user_id: int | None = None) -> None:
    db = SessionLocal()
    try:
        generate_music(db, db.get(Plan, plan_id), model, user_id)
    except Exception as e:
        db.rollback()
        log.error("music generation %s failed: %s", plan_id, traceback.format_exc())
        plan = db.get(Plan, plan_id)
        if plan is not None:
            _set_meta(plan, music_generation={**_meta(plan).get("music_generation", {}), "status": "failed",
                                              "error": f"{type(e).__name__}: {str(e)[:1000]}"})
            db.commit()
    finally:
        db.close()


def music_library(db: Session) -> list[dict]:
    rows = db.scalars(select(AudioFile).where(AudioFile.type == "music").order_by(AudioFile.audio_file_id.desc()))
    out = []
    for af in rows:
        an = music_analysis.load_analysis(af.file_path)
        origin = ("generated" if af.license == "generated" else
                  "upload" if (af.source or "").startswith("user") or af.license == "owned" else "library")
        out.append({"audio_file_id": af.audio_file_id, "origin": origin, "source": af.source, "license": af.license,
                    "attribution_text": af.attribution_text, "bpm": af.bpm,
                    "duration": an["measurements"]["duration"] if an else None, "analysis": _analysis_summary(an)})
    return out


# ----------------------------------------------------------------------------- render support
def original_sound(db: Session, plan: Plan) -> dict:
    """Whether the clips' own sound plays in an AI-audio mix. audio.json
    original_sound by the project's conversion type (CATEGORY.conversion_type): "keep" (a game's own sound, at the
    render level under the music) or "mute" (a physical product filmed on a phone: car and room noise would play
    between the voiceover lines); the concept's source-audio roles (testimonial: the speaker) always keep their
    sound. {"mode", "keep_roles", "conversion", "reason"} for the render and the edit report (R8)."""
    brief = db.get(Brief, plan.brief_id)
    project = db.get(Project, brief.project_id) if brief is not None else None
    conv = project.category.conversion_type if project is not None and project.category is not None else None
    rule = load_settings("audio").get("original_sound")
    mode = rule["by_conversion"].get(conv or "", rule["default"])
    st = voiceover_story(plan, brief) or {}
    keep = sorted(set(st.get("source_audio_roles") or []))
    return {"mode": mode, "keep_roles": keep, "conversion": conv,
            "reason": f"conversion type {conv}: {mode}" + (f"; source audio kept on {keep}" if keep else "")}


def source_speech(db: Session, plan: Plan, keep_roles: list[str] | None = None) -> list[dict]:
    """Where the clips' own speech plays, on the output timeline. A slot whose role keeps
    its source audio (the concept's source_audio_roles; testimonial: the speaker) and whose clip is a speech clip
    (CLIP.analysis_meta.speech.has_speech) contributes its spoken sentences (speech.sentences, seconds from the
    clip start), mapped through the slot's in-point and clamped to the slot: [{"slot", "role", "clip_id", "start",
    "end", "text", "lang", "words"}]; ``words`` [[text, start, end]] on the output timeline (clip analysis
    sentences[].words, clip seconds; a clip analysed without them: the sentence's time spread evenly over its words),
    only words whose middle lies inside the slot. Empty when audio.json source_speech is off or no role keeps its
    sound. The voiceover never speaks there (voiced_roles_of); the music ducks under it like under the voiceover;
    the render cleans and levels it (source_speech.filter, level_lufs); its words join the subtitles."""
    cfg = load_settings("audio").get("source_speech")
    if keep_roles is None:
        keep_roles = original_sound(db, plan)["keep_roles"]
    if not cfg["enabled"] or not keep_roles:
        return []
    out = []
    for r in _timeline(db, plan):
        if r["role"] not in keep_roles:
            continue
        s = r["slot"]
        c = db.get(Clip, s.clip_id)
        sp = ((c.analysis_meta or {}).get("speech") or {}) if c is not None else {}
        if not sp.get("has_speech"):
            continue
        lo, hi = r["start"], round(r["start"] + r["length"], 3)
        shift = r["start"] + c.start_time - s.in_point  # clip seconds -> output seconds
        for x in sp.get("sentences") or []:
            if not (isinstance(x, dict) and isinstance(x.get("start"), int | float)
                    and isinstance(x.get("end"), int | float)):
                continue
            a, b = max(round(x["start"] + shift, 3), lo), min(round(x["end"] + shift, 3), hi)
            if b - a < cfg["min_window_sec"]:
                continue
            ws = [w for w in x.get("words") or [] if isinstance(w, list | tuple) and len(w) == 3]
            if not ws:  # analysed before sentence words: spread the sentence over its words
                toks = (x.get("text") or "").split()
                d = (x["end"] - x["start"]) / max(len(toks), 1)
                ws = [[t, x["start"] + k * d, x["start"] + (k + 1) * d] for k, t in enumerate(toks)]
            words = [[str(t), round(max(ws_ + shift, lo), 3), round(min(we + shift, hi), 3)] for t, ws_, we in ws
                     if lo <= (ws_ + we) / 2 + shift < hi]
            out.append({"slot": r["number"], "role": r["role"], "clip_id": c.clip_id, "start": a, "end": b,
                        "text": x.get("text") or "", "lang": x.get("lang"), "words": words})
    return out


def source_speech_language(windows: list[dict], lang: str | None) -> list[dict]:
    """Speaker sentences whose detected language (analysis sentences[].lang) is not the brief language.
    A warning in the report, never a rewrite (the speaker said it); sentences shorter than
    ``source_speech.lang_check_min_sec`` are not judged (detection is unreliable on them)."""
    if not lang:
        return []
    mn = load_settings("audio").get("source_speech")["lang_check_min_sec"]
    return [{"slot": w["slot"], "start": w["start"], "lang": w["lang"], "expected": lang, "text": w["text"][:80]}
            for w in windows if w.get("lang") and w["lang"] != lang and w["end"] - w["start"] >= mn]


def music_role(plan: Plan) -> dict:
    """The music's role in the plan's concept (templates.json concept ``music``: lead | bed, default
    bed) and its mix (audio.json music_roles: bed loudness and ducking depth under the voiceover). Applies with
    the voiceover on or off; a plan without a known concept is a bed."""
    name = ((plan.plan_meta or {}).get("concept") or {}).get("concept")
    tcfg = load_settings("templates")
    lib = tcfg.get("concepts") if "concepts" in tcfg.items else {}
    roles = load_settings("audio").get("music_roles")
    role = (lib.get(name) or {}).get("music") if name else None
    role = role if role in roles else "bed"
    voiced = load_settings("audio").get("music_roles_voiced") if "music_roles_voiced" in load_settings(
        "audio").items else None
    if voiced and role in voiced and (_meta(plan).get("voiceover") or {}).get("generated"):
        return {"role": role, **roles[role], **voiced[role], "voiced": True}  # voiceover on only
    return {"role": role, **roles[role]}


def bed_context(db: Session, plan: Plan, items: list) -> dict:
    """What the bed is measured and ducked against (shared by the render and the music pick): the voiceover speech,
    the kept source speech, their merged intervals, the music role, the climax and the duck zones."""
    dk = load_settings("audio").get("ducking")
    vo, _ = voiceover_speech(plan, items)  # the spoken words; breaths lift the music
    orig = original_sound(db, plan)
    src = source_speech(db, plan, orig["keep_roles"])  # the music ducks under source speech too
    heard = speech_intervals(vo + [(w["start"], w["end"]) for w in src], dk["merge_gap_sec"])
    mr = music_role(plan)
    cr = _climax_row(plan, _timeline(db, plan))
    climax = (cr["start"], cr["start"] + cr["length"]) if cr else None
    duck_iv, duck_depths = duck_zones(heard, mr["music_depth_db"], climax, dk.get("climax_depth_db"))
    return {"vo": vo, "src": src, "heard": heard, "orig": orig, "mr": mr, "climax": climax, "duck_iv": duck_iv,
            "duck_depths": duck_depths}


def n6_runs(bc: dict) -> list[tuple[float, float]]:
    """N-6 is measured per speech run: the heard runs (voiceover and kept source speech, merged across
    ``ducking.merge_gap_sec``), not the duck zones, which split one run at the climax only because the duck depth
    changes there (a short zone would turn the 5-95 % spread into a max - min)."""
    return list(bc["heard"])


def bed_n6(db: Session, plan: Plan, af: AudioFile, analysis: dict | None = None) -> dict | None:
    """N-6 of a candidate track at the music pick, so a stop-time groove is caught before it is placed. Its bed is
    cut for this plan and measured under the plan's speech the way ``music_for_render`` measures it (same
    intervals, edit, drop-out skip and steady step). The end card, which only the render places, is taken to
    start at the last word: the render ending never runs
    under the voice (``music_ending`` with ``speech_end``), so the pick measures the track's groove, not an ending
    the render will not make. None without speech (voiceover off: the pick is unchanged, RQ2) or with the pick
    switched off."""
    pc = load_settings("audio").get("auto_music").get("n6_pick") or {}
    if not pc.get("enabled"):
        return None
    bc = bed_context(db, plan, items_of(db, _audio_plan(db, plan)))
    if not bc["heard"]:
        return None
    an = analysis or music_analysis.load_analysis(af.file_path) or analyze_file(db, af, use_models=False)
    last = max(b for _, b in bc["heard"])
    ed = plan_music_edit(db, plan, af, an, last, last)
    drop = _dropout(plan, bc["climax"], an, ed)
    with tempfile.TemporaryDirectory() as tmp:
        st = music_edit.measure_steady(storage.abspath(af.file_path), ed, Path(tmp), n6_runs(bc),
                                       [(drop["start"], drop["end"])] if drop else None)
    if not st or st.get("music_speech_spread_db") is None:
        return None
    spread = st["music_speech_spread_db"]
    worst = (st.get("after_rider") or st.get("after") or st["before"]).get("interval")
    return {"spread_db": spread, "max_db": st["max_spread_db"], "pass": spread <= st["max_spread_db"],
            "interval": worst, "leveled": st.get("leveled"), "rider": bool(st.get("rider"))}


def music_for_render(db: Session, plan: Plan, a: AudioPlan, workdir: Path, end_card_start: float | None = None) -> dict:
    """Prepared render inputs: a music bed per music item (cut, looped, faded, normalised, ducked under the voice)
    and the ducking envelope of the original sound. {"beds": {audio_item_id: path}, "original_duck": expr | None,
    "report": {...}} — the report goes into the edit report (R8)."""
    dk = load_settings("audio").get("ducking")
    items = items_of(db, a)
    bc = bed_context(db, plan, items)
    vo, src, heard, orig, mr = bc["vo"], bc["src"], bc["heard"], bc["orig"], bc["mr"]
    out: dict = {"beds": {}, "original_duck": duck_expr(vo, dk["original_depth_db"], dk["attack_sec"],
                                                        dk["release_sec"]),
                 "source_speech": src,
                 "report": {"speech_intervals": vo, "source_speech": src, "music_duck_intervals": heard,
                            "ducking": dk if heard else None, "music": [],
                            "auto_music": _meta(plan).get("auto_music"),
                            "voiceover": voiceover_disclosure(plan, [af for _, af in items
                                                                     if af.type == "voiceover"])}}
    out["report"]["music_role"] = mr
    climax, duck_iv, duck_depths = bc["climax"], bc["duck_iv"], bc["duck_depths"]
    out["report"]["music_duck_intervals"] = duck_iv
    out["report"]["music_duck_depths_db"] = duck_depths
    out["original_sound"] = out["report"]["original_sound"] = orig
    for it, af in items:
        if af.type != "music":
            continue
        an = music_analysis.load_analysis(af.file_path) or analyze_file(db, af, use_models=False)
        ed = plan_music_edit(db, plan, af, an, end_card_start, max((b for _, b in heard), default=None))
        dst = workdir / f"music_bed_{it.audio_item_id}.wav"
        drop = _dropout(plan, climax, an, ed)
        expr = drop.pop("expr") if drop else None
        info = prepare_bed(storage.abspath(af.file_path), ed, dst,
                           duck_expr(duck_iv, duck_depths, dk["attack_sec"], dk["release_sec"]),
                           mr["bed_lufs"], expr, speech=n6_runs(bc),
                           skip=[(drop["start"], drop["end"])] if drop else None)
        st = info.get("steady")
        if st and st.get("music_speech_spread_db") is not None:  # N-6, the audio-side check
            st["checks"] = nat_gate({"music_speech_spread_db": st["music_speech_spread_db"]},
                                    {"music_speech_spread_db": {"max": st["max_spread_db"], "gate": "N-6"}})
        out["beds"][it.audio_item_id] = dst
        out["report"]["music"].append({"audio_item_id": it.audio_item_id, "audio_file_id": af.audio_file_id,
                                       "edit": ed.as_dict(), "bed": info, "dropout": drop,
                                       "analysis": _analysis_summary(an)})
    return out
