"""DFD 5.0 Produce Video: approved plan → vertical video + edit report (UC13, R7, R8, R10)."""
from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import time
import traceback
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core import storage
from app.core.db import SessionLocal
from app.core.queue import enqueue
from app.core.rules import load_settings
from app.models import AudioPlan, Brief, Clip, Creative, Media, Plan, Project, Shot
from app.p1_brief.context import language_info
from app.p2_preprocess import media_io
from app.p3_analysis.roles import project_context
from app.p3_analysis.scoring import all_role_scores, feature_scores
from app.p4_planning.audio.subtitles import Word
from app.p4_planning.rules import is_ui_panel
from app.p4_planning.selection import anchors_of, choose_in_point
from app.p4_planning.service import blocking_errors, now_iso, plan_slots
from app.p5_render.anim import frames_of
from app.p5_render.callouts import callout_layer, focus_point, ring_inside
from app.p5_render.captions import caption_ass, phrases
from app.p5_render.edit_apply import (
    SlotIn,
    apply_ramp,
    beat_pulses,
    boundary_flashes,
    boundary_kind,
    boundary_windows,
    ramp_targets,
    slot_plan,
    video_filters,
    zoom_plan,
)
from app.p5_render.edit_tools import SlotCtx, Treatment, resolve_edit
from app.p5_render.effects import (
    content_safe,
    flash_list,
    look_chain,
    pick_flashes,
    progress_bar_box,
    progress_bar_filter,
    with_handles,
)
from app.p5_render.endcard import Copy, cta_only_layer, first_statements, render_end_card
from app.p5_render.ffmpeg import (
    EndCard,
    Join,
    RenderJob,
    Segment,
    build_command,
    correct_true_peak,
    grade_chain,
    measure_loudness,
    normalize_loudness,
    run,
    segment_lufs,
)
from app.p5_render.framing import Placement, chunk_count, consistent_rect, crop_x_expr, gamma_expr
from app.p5_render.framing import backdrop as backdrop_floor
from app.p5_render.framing import choose as choose_framing
from app.p5_render.grade import (
    bridge_points,
    cap_saturation,
    closed_loop_gains,
    dim_lift,
    edge_ratios,
    exposure_bridge,
    exposure_match,
    grades,
    light_beat,
    lighting_changes,
    log_cast,
    shown_luma,
    wb_estimate,
    wb_gains,
)
from app.p5_render.layout import frame_overlay, hud_px, hud_rows, text_zone
from app.p5_render.measure import measure_window, motion_window, neutral_rgb, read_frames
from app.p5_render.overlays import rgba
from app.p5_render.pro_edit import (
    action_trace,
    anchor_on_canvas,
    callout_anchor,
    choose_closeups,
    closeup_ramp_yield,
    closeup_window,
    emphasis_moment,
    motion_peak_moments,
    motion_share,
    slot_action,
    source_time,
)
from app.p5_render.reframe import (
    Window,
    choose_fg_aspect,
    cover_aspect_share,
    cover_upscale,
    full_bleed_retained,
    plan_layout,
    window_for,
)
from app.p5_render.restore import (
    cap_zoom,
    detect,
    measure_noise,
    recovery_plan,
    source_chain,
    stab_border,
    tech_measures,
    upscale_plan,
)
from app.p5_render.style import case_names, font_path, profile_end_card, resolve, text_style_spec
from app.p5_render.textstyle import SIMPLE_IN, entry_sec, format_of, layout_text, size_floor, text_layer
from app.p5_render.timeline import SegTime, boundary_categories, plan_handles, shift_dark_lead
from app.p5_render.transitions import content_motion, frame_at, mark_matches, match_score, split_edit, whip_direction

log = logging.getLogger(__name__)


SLAM_IN = ("slam", "pop")  # headline entries that land with a hit (PQ-11 SFX accent)


class RenderError(ValueError):
    pass


def _timing(plan: Plan, **kv) -> None:
    meta = dict(plan.plan_meta or {})
    meta["timing"] = {**meta.get("timing", {}), **kv}
    plan.plan_meta = meta


def _src_size(media: Media, src: Path) -> tuple[int, int]:
    if media.resolution and "x" in media.resolution:
        w, h = media.resolution.lower().split("x")
        return int(w), int(h)
    p = media_io.probe(src)
    return int(p["width"]), int(p["height"])


def brand_kit_of(db: Session, brief: Brief) -> dict:
    project = db.get(Project, brief.project_id)
    return dict(project.brand_kit or {}) if project is not None else {}


def _logo_of(db: Session, brief: Brief, kit: dict) -> Path | None:
    if kit.get("logo_media_id"):
        m = db.get(Media, int(kit["logo_media_id"]))
        if m is not None and m.project_id == brief.project_id:
            p = storage.abspath(m.file_path)
            if p.is_file():
                return p
    if brief.logo_path:
        p = storage.abspath(brief.logo_path)
        if p.is_file():
            return p
    return None


def _photo_of(db: Session, brief: Brief, media_id: int | None) -> Path | None:
    """End-card brand image (a photo of the same project)."""
    if not media_id:
        return None
    m = db.get(Media, int(media_id))
    if m is None or m.project_id != brief.project_id:
        return None
    p = storage.abspath(m.file_path)
    return p if p.is_file() else None


def grab_frame(src: Path, t: float, dst: Path, grade: dict | None = None, max_w: int = 1280) -> Path | None:
    """One source frame (graded like the render) for the split end card's product frame."""
    from app.p5_render.ffmpeg import grade_chain

    vf = f"scale='min({max_w},iw)':-2"
    if grade:
        vf += "," + grade_chain(grade, sharpen=False)
    try:
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(src), "-frames:v", "1", "-vf", vf,
             str(dst)])
    except Exception:  # the card falls back to a layout without the frame
        log.warning("frame grab failed for %s at %.2f", src, t)
        return None
    return dst if dst.is_file() else None


def _setting_matcher(plan: Plan):
    from app.p4_planning.rules import _Ctx

    ctx = _Ctx(load_settings("selection"), (plan.plan_meta or {}).get("category_terms") or [])

    def same(a: str | None, b: str | None) -> bool:
        if not a or not b:
            return a == b
        return ctx.same(a, b)

    return same


GRID_KEYS = ("downbeats", "accents", "bpm", "beats_per_bar", "code_version", "audio_file_id")


def beat_times(db: Session, plan: Plan, audio: AudioPlan | None) -> tuple[list[float], str, dict]:
    """Return the music beats on the output timeline, their source label and the rest of the beat grid.

    An AI music item is recomputed through the music edit (in-point, loops) for the current timeline; a user track
    gives its own beats; otherwise the stored beat grid is used. The third item holds the other grid fields from
    music_grid_on_timeline (GRID_KEYS) for the edit report and QA PQ-7; a user track has none."""
    grid = ((plan.plan_meta or {}).get("audio") or {}).get("beat_grid") or {}
    try:
        from app.p4_planning.audio.service import _beat_times, music_grid_on_timeline

        if audio is not None and audio.mode == "ai":
            g = music_grid_on_timeline(db, plan, audio)
            if g.get("beats"):
                return sorted(g["beats"]), g["source"], {k: g.get(k) for k in GRID_KEYS}
        if audio is not None and audio.source_audio and audio.source_audio != "original":
            return _beat_times(storage.abspath(audio.source_audio)), "music track", {"downbeats": [], "accents": []}
    except Exception as e:  # beats are optional; tools fall back to other moments
        log.warning("beat detection failed: %s", e)
    if grid.get("times"):
        return (sorted(float(t) for t in grid["times"]), "audio plan beat grid",
                {k: grid.get(k) for k in GRID_KEYS if grid.get(k) is not None})
    return [], "no music", {}


def edit_events(ep, info: list[dict], bounds: list, outs: list, until: float, kinds: tuple = (),
                calls: list | None = None, fps: int = 30) -> list[dict]:
    """Return the hit points on the output timeline for the code-decided SFX layer.

    Every boundary with its kind (the edit tool, else cut/dissolve), impacts and freezes, all before the end card.
    With `kinds` from the profile's events rule, punch-ins (at their moment) and drawn callouts (when the ring starts
    drawing) are added too. A punch-in within a frame of an action peak is left to the caller as action_punch."""
    ev = []
    if "punch_in" in kinds:
        ev += [{"t": round(r["out_start"] + m, 3), "kind": "punch_in"}
               for s, r in zip(outs, info, strict=True) for m, _, _ in s.punches]
    if "callout" in kinds:
        ev += [{"t": round(c["layer"]["start"], 3), "kind": "callout"} for c in calls or []
               if c.get("shape") != "none"]
    for i, r in enumerate(info[:-1]):
        t = ep.boundaries[i].tool if i < len(ep.boundaries) and ep.boundaries[i] else bounds[i].kind
        ev.append({"t": round(r["out_end"], 3), "kind": t})
    ev += [{"t": round(h.t, 3), "kind": "impact"} for s in outs for h in s.hits]
    ev += [{"t": round(t, 3), "kind": "freeze"} for s in outs for t, a, _ in s.flashes if a < 0]
    return sorted((e for e in ev if e["t"] < until), key=lambda e: e["t"])


def tactile_event(desc: str | None, peak: float | None, out_start: float, length: float, fps: int, guard: dict,
                   kinds: dict, tcfg: dict) -> dict | None:
    """Place one tactile sound event on a slot's measured action peak, or return None.

    The cue comes from tactile.cue_of on the clip description, which the analysis model wrote as an observation;
    matching its words is code. The event (`kinds`: cue -> event kind) sits on the action frame, not on the cut,
    kept inside the slot by the emphasis edge guards and snapped to a frame. Without a cue or a measured peak no
    moment is invented."""
    from app.p4_planning.audio import tactile as tac

    cue, ev = tac.cue_of(desc, [], tcfg)
    if cue is None or cue not in kinds or peak is None:
        return None
    lo, hi = guard["edge_guard_sec"], max(guard["edge_guard_sec"], length - guard["min_hold_sec"])
    t = round(round((out_start + min(max(peak, lo), hi)) * fps) / fps, 3)
    return {"t": t, "kind": kinds[cue], "cue": cue, "evidence": ev}


def state_change(a, b, same, ecfg) -> bool:
    """Return True when the cut from clip a to clip b changes the place or the product state.

    The place changes when the setting tags differ (the same matcher as the scene-change rule). The state changes
    when a tag in transition_vocabulary.state_tags has two different observed values."""
    ta, tb = a.tags or {}, b.tags or {}
    if not same(ta.get("setting"), tb.get("setting")):
        return True
    tv = ecfg.get("transition_vocabulary") if "transition_vocabulary" in ecfg.items else {}
    for k in tv.get("state_tags", []):
        if ta.get(k) is not None and tb.get(k) is not None and ta.get(k) != tb.get(k):
            return True
    return False


def punch_cap(ep, cap: float | None) -> None:
    """Cap every punch-in's zoom at the profile's punch_max_zoom and note each lowered one (R8)."""
    if cap is None:
        return
    for ts in ep.slots:
        for t in ts:
            if t.tool == "punch_in" and t.params.get("zoom", 0) > cap + 1e-9:
                t.notes.append(f"zoom {t.params['zoom']} held at {cap} (punch_max_zoom)")
                t.params = {**t.params, "zoom": cap}


def whip_fallback(ep, ecfg, i: int, why: str):
    """Replace an every-n whip whose outgoing content does not move.

    The replacement is the profile's first fallback transition still under its per-video limit (zoom, then flash),
    else a hard cut. The reason is recorded (R8)."""
    from app.p5_render.edit_tools import Treatment, catalog, tool_max

    prof = ecfg.get("profiles")[ep.profile]
    rule = prof["change_transitions"]
    tools = catalog(ecfg)
    b = ep.boundaries[i]
    for tid in rule["fallback"]:
        n = sum(1 for x in ep.boundaries if x is not None and x.tool == tid)
        if n < tool_max(tid, tools, prof):
            return Treatment(tid, {k: v["default"] for k, v in tools[tid]["params"].items()}, "profile change",
                             [f"{why}; {tid} instead of a whip"], b.purpose)
    ep.dropped.append({"where": f"after slot {i + 1}", "tool": "whip", "source": "profile change",
                       "reason": f"{why}; fallbacks {rule['fallback']} at their per-video limit: hard cut"})
    return Treatment("cut", {}, "profile change", [f"{why}; no fallback left: hard cut"])


def shake_guard(ep, i: int, role: str, seg, tm: dict | None, rec: dict, reccfg: dict) -> None:
    """Drop the profile's plain push-in from a shaky slot; a push-in should never add motion on top of shake.

    The push-in stays when the slot's measured jitter is below the stabiliser threshold or the slot is stabilised
    (the zoom then runs after the stabiliser, on the steadied crop). Otherwise it is removed and recorded."""
    plain = [t for t in ep.slots[i] if t.source == "profile plain"]
    if not plain or seg.zoom is None:
        return
    j = (tm or {}).get("jitter_median")
    st = rec.get("stabilise")
    steady = j is None or j < reccfg["stabilise"]["jitter_min"]
    if steady or (st and st.get("applied", True)):
        rec["why"].append("plain push-in kept: " + ("jitter not measured" if j is None else
                          f"jitter {j:.4f} below {reccfg['stabilise']['jitter_min']}" if steady else
                          "on the stabilised frame"))
        return
    seg.zoom.kb_zoom = 0.0
    for t in plain:
        ep.slots[i].remove(t)
        ep.dropped.append({"where": f"slot {i + 1} ({role})", "tool": t.tool, "source": t.source,
                           "reason": f"jitter {j:.4f} >= {reccfg['stabilise']['jitter_min']} and the slot is not "
                                     "stabilised: no push-in on top of shake"})


def _wkey(w: str) -> str:
    from app.p5_render.overlays import lower_for

    return "".join(ch for ch in lower_for(w, "tr") if ch.isalnum())


def spoken_word(text: str, words: list, a: float, b: float, rule: dict) -> dict | None:
    """Find the spoken voiceover word a headline belongs to, so the text can appear on it.

    Returns the first word of subtitles.words (output seconds) starting in [a - early_sec, b) that shares a prefix
    of at least min_prefix letters (the whole word when shorter) with a headline word of min_len letters or more.
    Turkish case rules apply and suffixes do not stop a match (bandını / bandı). None when no spoken word matches."""
    keys = [k for k in (_wkey(w) for w in text.split()) if len(k) >= rule["min_len"]]
    for t, s, _e in words:
        if not (a - rule["early_sec"] <= float(s) < b):
            continue
        v = _wkey(str(t))
        for k in keys:
            n = min(rule["min_prefix"], len(k), len(v))
            if n >= rule["min_len"] and v[:n] == k[:n]:
                return {"word": str(t), "start": round(float(s), 3), "keyword": k}
    return None


def offer_chips(facts: list | None, rule: dict, lang: str | None) -> tuple[list[str], list[dict]]:
    """Return end-card offer chips for the verified project facts, as (labels, trace).

    One chip per offer rule that a fact matches (Turkish lower-case, whole phrase), in rule order and at most the
    rule's max. The label is the rule's, in the brief language."""
    from app.p5_render.overlays import lower_for

    texts = [lower_for(str(f), "tr") for f in facts or [] if str(f).strip()]
    out, trace = [], []
    lg = (lang or "en").split("-")[0]
    for r in rule["rules"]:
        hit = next((f for f in texts for m in r["match"] if lower_for(m, "tr") in f), None)
        if hit is not None and len(out) < rule["max"]:
            label = r["label"].get(lg) or r["label"]["en"]
            out.append(label)
            trace.append({"chip": label, "fact": hit})
    return out, trace


def text_system_of(ecfg, profile: str) -> dict | None:
    """The profile's single text system, or None."""
    return (ecfg.get("profiles").get(profile) or {}).get("text_system")


def one_text_system(ep, tsys: dict | None) -> None:
    """Give every headline treatment the text system's style and entry, so an ad uses one font and one animation.

    Already decided treatments are changed too; each change is noted (R8)."""
    if not tsys:
        return
    for ts in ep.slots:
        for t in ts:
            if t.tool == "headline" and (t.params.get("style"), t.params.get("entry")) != (tsys["style"],
                                                                                          tsys["entry"]):
                t.notes.append(f"{t.params.get('style')}/{t.params.get('entry')} -> {tsys['style']}/{tsys['entry']}: "
                               "one text system per ad")
                t.params = {**t.params, "style": tsys["style"], "entry": tsys["entry"]}


def headline_spec(style, treatments: list) -> dict:
    """Text style of one slot's headline: the resolved style, or the headline tool's style and entry."""
    hl = next((t.params for t in treatments if t.tool == "headline"), None)
    if not hl:
        return style.text
    spec = {**text_style_spec(hl["style"]), "lang": style.language, "keep_case": style.keep_case}
    if hl["entry"] != "style":
        spec = {**spec, "animation": {**spec["animation"], "in": hl["entry"]}}
    return spec


def headline_box(text: str, spec: dict, style, canvas: tuple[int, int], product: str | None,
                 safe: dict | None = None) -> tuple[float, float, float, float]:
    """Canvas box a headline covers when it sits over the picture under the top safe edge.

    Framing uses it to place the picture so the headline hides as little of the content as possible."""
    W, H = canvas
    tcfg = load_settings("text_styles")
    safe = safe or style.safe
    lay = layout_text(text, spec, min(W, H), W - 2 * int(safe["side"] * W), True, product, tcfg,
                      size_floor(format_of(canvas), tcfg))
    y0 = safe["top"] * H + tcfg.get("placement")["band_gap_share"] * H
    x0, x1 = (0.0, float(W)) if lay.bg == "band" else (W / 2 - lay.box_w / 2, W / 2 + lay.box_w / 2)
    return x0, y0, x1, y0 + lay.box_h


def band_height(text: str, spec: dict, canvas: tuple[int, int], product: str | None, safe: dict) -> int:
    """Height of a headline at its style size in the free strip above a foreground (no over-footage background)."""
    W, H = canvas
    tcfg = load_settings("text_styles")
    return layout_text(text, spec, min(W, H), W - 2 * int(safe["side"] * W), False, product, tcfg,
                       size_floor(format_of(canvas), tcfg)).box_h


def reading_sec(text: str, rt: dict) -> float:
    """Minimum time a headline stays readable (text_styles reading_time): its characters at chars_per_sec, never
    under min_sec."""
    return max(rt["min_sec"], len(text) / rt["chars_per_sec"])


def text_spec_of(base: dict, hl: dict | None, language: str | None, keep_case: list | None) -> dict:
    """The text style of one headline: its headline tool's style and entry (the text system's when one is set),
    else the creative's resolved text style."""
    if not hl:
        return base
    spec = {**text_style_spec(hl["style"]), "lang": language, "keep_case": keep_case}
    if hl["entry"] != "style":
        spec = {**spec, "animation": {**spec["animation"], "in": hl["entry"]}}
    return spec


def exit_sec_of(spec: dict, tsys: dict | None, fade_on: bool) -> float:
    """Seconds the text-system exit takes off the end of a held text.

    That is exit_before_cut_sec plus the fade-out tail when the style fades and fade tails are on; 0 without the
    exit rule."""
    if not (tsys and tsys.get("exit_before_cut_sec")):
        return 0.0
    a = spec["animation"]
    return float(tsys["exit_before_cut_sec"]) + (float(a["out_sec"]) if fade_on and a.get("out") == "fade" else 0.0)


def on_word_start(word_at: float, cut: float, room_end: float, need: float, rule: dict) -> tuple[float | None, str]:
    """Start time of a headline timed to its spoken keyword, so the text follows the voice.

    The text starts on the word, or up to max_lead_sec before it when that leaves need + min_hold_sec before
    ``room_end`` (the slot end, or the end of the next slot it may carry into); never before the cut. ``need`` is the
    whole display need: reading, entry lead, exit and fade, as headline_hold gets it. Returns (None, why) when even
    the full lead leaves too little room; the text then starts on the cut. Planning mirrors this rule to pick a
    headline whose keyword comes earlier."""
    short = need + rule["min_hold_sec"] - (room_end - word_at)
    if short <= 1e-6:
        return round(word_at, 3), "on the word"
    lead = rule.get("max_lead_sec", 0.0)
    if short <= lead + 1e-6 and word_at - short >= cut - 1e-6:
        return round(word_at - short, 3), f"{short:.2f} s before the word (max {lead:.2f} s)"
    return None, (f"only {room_end - word_at:.2f} s left after the word for {need:.2f} s of reading "
                  f"(+{rule['min_hold_sec']:.2f} s hold, lead up to {lead:.2f} s): starts on the cut")


def headline_hold(text: str, start: float, end: float, nxt: dict | None, end_card_start: float | None,
                  rt: dict, lead: float = 0.0, exit_sec: float = 0.0) -> tuple[float, dict | None]:
    """End time of a headline layer and its hold record (R8).

    A headline shown shorter than its reading time continues into the next slot when `nxt` allows it (same
    sequence, no text of its own, same picture area), up to the reading time but never past that slot's end
    (nxt["end"]) or the end card. `nxt` is {"index", "end"} or {"index", "why_not"}; None means no next slot.
    Returns (end, None) when the slot is long enough.

    `lead` is the seconds of entry animation before the text is fully shown (PQ-3); the layer needs them on top of
    the reading time. `exit_sec` is text_system.exit_before_cut_sec: the exit makes the text, fade included, gone
    this long before the layer end. A hold whose text is gone before the cut (new - exit_sec <= end) is taken even
    when it gains less than min_gain_sec, since that minimum only guards against a sliver of text past the cut."""
    need = reading_sec(text, rt) + lead
    if not rt["enabled"] or end - start >= need - 1e-6:
        return end, None
    rec = {"needed_sec": round(need, 3), "slot_sec": round(end - start, 3), "held": False}
    if nxt is None or nxt.get("why_not"):
        rec["why"] = nxt["why_not"] if nxt else "last slot"
        return end, rec
    limit = nxt["end"] if end_card_start is None else min(nxt["end"], end_card_start)
    new = min(start + need, limit)
    if new - end < rt["min_gain_sec"] and new - exit_sec > end + 1e-6:
        rec["why"] = "no room in the next slot before its end or the end card"
        return end, rec
    rec.update(held=True, until=round(new, 3), into_slot=nxt["index"], extra_sec=round(new - end, 3))
    if start + need > new + 1e-6:
        rec["still_short_sec"] = round(start + need - new, 3)
    return new, rec


def ui_panel_slot(clip: Clip, m, sel) -> bool:
    """Is the slot's clip a still UI or text panel, by the same definition planning uses?

    Uses rules.is_ui_panel with selection.json ui_panel and measure_labels: an observed product_part, or a UI-like
    setting on a statically measured window."""
    if "ui_panel" not in sel.items:
        return False
    ml = sel.get("measure_labels")
    return is_ui_panel(clip.tags, {"motion": m.motion, "static_share": m.static_share(ml["static_max"])},
                       sel.get("ui_panel"), ml)


def panel_region(luma: np.ndarray, win, fg: tuple[int, int] | None, H: int, pc: dict) -> dict | None:
    """Rows of the output frame (px) covered by the bright face of a UI panel (text_styles panel_clearance).

    The face is located on the measured mean-luma map inside the crop window. A cell is bright at luma_min and at
    median_ratio × the window median or more; a row counts when row_share_min of its cells are bright, and the face
    spans the first to the last such row. Also returns the clearance a headline keeps: one map row in px plus
    rim_share × H."""
    rows, cols = luma.shape
    c0 = min(int(win.x0 * cols), cols - 1)
    c1 = max(c0 + 1, min(cols, int(np.ceil((win.x0 + win.w) * cols))))
    r0 = min(int(win.y0 * rows), rows - 1)
    r1 = max(r0 + 1, min(rows, int(np.ceil((win.y0 + win.h) * rows))))
    sub = luma[r0:r1, c0:c1]
    thr = max(pc["luma_min"], pc["median_ratio"] * float(np.median(sub)))
    hit = [r0 + k for k, row in enumerate(sub) if float(np.mean(row >= thr)) >= pc["row_share_min"]]
    if not hit:
        return None
    top, h = fg if fg else (0, H)

    def y(r: float) -> float:
        return top + (r / rows - win.y0) / win.h * h
    return {"face_px": [int(max(top, y(hit[0]))), int(np.ceil(min(top + h, y(hit[-1] + 1))))],
            "clearance_px": int(np.ceil(h / (rows * win.h) + pc["rim_share"] * H)), "threshold": round(thr, 3)}


def panel_clear(block: list[int], region: dict) -> dict:
    """Does a headline block (x0, y0, x1, y1) keep the clearance from a panel's face? R8 record."""
    (a, b), c = region["face_px"], region["clearance_px"]
    gap = a - block[3] if block[3] <= a else block[1] - b if block[1] >= b else -1
    return {**region, "block_px": [block[1], block[3]], "gap_px": int(gap), "clear": gap >= c}


def fade_tail(i: int, end: float, fade: float, info: list[dict], panels: list[bool], end_card_start: float | None,
              total: float, cta_last: bool, blockers: list[str]) -> tuple[float, str]:
    """Length of a headline's exit fade after its opaque end (PQ-3, text_styles opaque_reading), as (seconds, why).

    The fade runs into what follows unless something there blocks it: another slot's own text or CTA layer, a UI
    panel slot, the end card or the video end. A blocked text leaves with a hard cut (0 s)."""
    if fade <= 0:
        return 0.0, "the style has no exit fade"
    a, b = end, end + fade
    if "video_end" in blockers and b > total + 1e-6:
        return 0.0, "hard cut: the video ends"
    if "end_card" in blockers and end_card_start is not None and b > end_card_start + 1e-6:
        return 0.0, "hard cut: the end card starts"
    for q, r in enumerate(info):
        if q == i or r["out_end"] <= a + 1e-6 or r["out_start"] >= b - 1e-6:
            continue
        if "own_text" in blockers and (r["slot"].on_screen_text or (cta_last and q == len(info) - 1)):
            return 0.0, f"hard cut: slot {q + 1} has its own text"
        if "ui_panel" in blockers and panels[q]:
            return 0.0, f"hard cut: slot {q + 1} is a UI panel"
    return fade, "fades out after the reading time"


def edge_cast(proxy: Path, t: float, win, g: dict, look: str, mcfg: dict, min_share: float,
              size: list[int]) -> tuple[float, float] | None:
    """Colour cast of one source frame of a slot's shown window, after its grade and the video look.

    The cast is (log R/G, log B/G) of the near-neutral mean; the grade uses the slot gamma and no sharpening.
    None when FFmpeg fails or fewer than min_share of the pixels are near-neutral."""
    import subprocess

    w, h = int(size[0]), int(size[1])
    gg = {**g, "gamma": g["gamma"] if not isinstance(g["gamma"], str) else 1.0}
    vf = (f"crop=iw*{win.w:.4f}:ih*{win.h:.4f}:iw*{win.x0:.4f}:ih*{win.y0:.4f},scale={w}:{h}:flags=area,"
          f"{grade_chain(gg, sharpen=False)},{look}")
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(proxy), "-frames:v", "1",
                        "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    if r.returncode != 0 or len(r.stdout) < w * h * 3:
        return None
    f = np.frombuffer(r.stdout[: w * h * 3], np.uint8).reshape(1, h, w, 3).astype(np.float32) / 255.0
    neu, _, share = neutral_rgb(f, mcfg)
    return log_cast(neu) if share >= min_share else None


def border_guard(rec: dict, src: Path, trf: Path, v_in: float, v_len: float, crop: tuple[int, int, int, int],
                 scfg: dict, qcfg: dict) -> None:
    """Keep the stabiliser's exact border within QA's max_exact_border (PQ-16).

    The border (restore.stab_border) is measured at the planned smoothing and, while it is over the limit, at the
    smaller smoothing_steps shares. If no step is within the limit, the slot is rendered unstabilised. A panning crop
    is measured across the full source width. The result goes to render.recovery.stabilise.border_check together
    with the trf file that QA re-measures."""
    bc = scfg.get("border_check") or {}
    st = rec["stabilise"]
    st.update({"trf": trf.name, "v_in": round(v_in, 3), "v_len": round(v_len, 3), "border_crop_px": list(crop)})
    if not bc.get("enabled"):
        return
    limit, base, tried = qcfg["max_exact_border"], st["smoothing"], []
    for f in bc["smoothing_steps"]:
        p = {**st, "smoothing": max(1, int(round(base * f)))}
        b = stab_border(src, trf, p, v_in, v_len, crop, qcfg)
        tried.append({"smoothing": p["smoothing"], "border_share": b})
        if b is not None and b <= limit + 1e-9:
            if p["smoothing"] != base:
                rec["why"].append(f"stabiliser border {tried[0]['border_share']} > {limit} at smoothing {base}: "
                                  f"smoothing {p['smoothing']} ({b})")
            st["smoothing"] = p["smoothing"]
            break
    else:
        st["applied"] = False
        rec["why"].append(f"stabiliser border above {limit} at every smoothing step {tried}: rendered unstabilised")
    st["border_check"] = {"limit": limit, "tried": tried, "method": "crop=black vs crop=keep pixel difference"}


def end_card_choice(db: Session, brief: Brief, kit: dict, lang: str | None) -> dict:
    """Choose the end-card design for this brief's project (endcard_style.choose_end_card, end_cards.json selection).

    Inputs are the vertical from CATEGORY.conversion_type, whether the verified facts give offer chips, the
    brief goal and the brand kit's end_card.variant pin."""
    from app.p5_render.endcard_style import choose_end_card
    from app.p5_render.style import end_card_kit

    ecfg = load_settings("end_cards")
    project = db.get(Project, brief.project_id)
    conv = project.category.conversion_type if project is not None and project.category is not None else None
    offers, _ = offer_chips(getattr(project, "facts", None), ecfg.get("offer_chips"), lang)
    return choose_end_card(ecfg.get("selection"), ecfg.get("variants"), conv, brief.goal, bool(offers),
                           end_card_kit(kit).get("variant"))


def end_card_claims(db: Session, brief: Brief, copy: dict) -> dict:
    """Run the planning claim check on the end-card copy as drawn (R9-EC).

    Checks the brand kit's tagline and the offer chips; the record is stored in editing.end_card.claim_check for
    render QA. A failed observation never stops the render: it is recorded and QA counts the text as unobserved."""
    from app.p4_planning.claim_check import end_card_record

    try:
        return end_card_record(db, brief, copy)  # selection claim_check.end_card.fields picks the texts
    except Exception as e:  # recorded; render QA holds the creative (R9-EC missing)
        log.warning("end-card claim check: %s", str(e)[:200])
        return {"author": None, "lines": [], "findings": [], "failed": [str(e)[:300]]}


def platforms_of(ec: dict, cta: str | None, ecfg, brief_text: str = "") -> tuple[list[str], str]:
    """End-card platform chips (PQ-10): text only, no store badges.

    The chips are the brand kit's platforms minus any store the CTA already names. When only the CTA names a store
    (end_cards copy.store_platforms, e.g. "Play it on Steam"), a store chip would repeat it, so the chip shows the
    devices the brief names instead (copy.device_platforms as whole words, one line "PC · Mac"), or nothing."""
    cp = ecfg.get("copy")
    low = f" {cta.lower()} " if cta else ""
    named = [p for p in cp.get("store_platforms", cp["platform_suggestions"]) if low and f" {p.lower()} " in low]
    kit = list(ec.get("platforms") or [])
    rest = [p for p in kit if p.lower() not in {n.lower() for n in named}]
    if rest:
        return rest, "brand_kit" + (" (the store the CTA names left out)" if len(rest) < len(kit) else "")
    if not named or not cp.get("platforms_from_cta"):
        return [], "none"
    devs = [d for d in cp.get("device_platforms", []) if re.search(rf"(?<![\w]){re.escape(d)}(?![\w])", brief_text)]
    if (ec.get("platform_row") or {}).get("store_from_cta"):  # store row: "Available on STEAM · PC · MAC"
        return [named[0], *devs], f"the store the CTA names ({named[0]}) and the devices the brief names (store row)"
    if devs:
        return [cp["device_separator"].join(devs)], f"devices the brief names (the CTA already names {named[0]})"
    return [], f"none (the CTA already names {named[0]}; the brief names no device)"


def fingerprint(paths: list[Path], root: Path) -> str:
    """Short hash of file names and contents.

    PQ-14 compares these so that every creative of a delivered set is rendered from the same code and settings."""
    h = hashlib.sha1()
    for p in sorted(paths):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def build_fingerprints() -> dict:
    from app.core.rules import settings_dir

    app_dir = Path(__file__).resolve().parents[1]
    return {"code_fingerprint": fingerprint(list(app_dir.rglob("*.py")), app_dir),
            "settings_fingerprint": fingerprint(list(settings_dir().glob("*.json")), settings_dir())}


def caption_windows(info: list[dict], drawn: list[tuple[float, float]], cta_last: bool) -> list[tuple[float, float]]:
    """Windows in which no voiceover caption is burned (burned_captions `headlines`).

    These are every text layer as drawn (`drawn`, reading-time holds and the CTA-only layer included) plus,
    conservatively, the whole of every slot with a headline and, with `cta_last`, the closing slot."""
    slots = [(r["out_start"], r["out_end"]) for i, r in enumerate(info)
             if r["slot"].on_screen_text or (cta_last and i == len(info) - 1)]
    return slots + list(drawn)


def grow_band(pl: Placement, need: int, band_top: int, band_min: int, line: float, H: int,
              pad: int = 0) -> str | None:
    """Move a foreground down so the free strip above it holds the headline at its style size.

    Applies only to a strip that is a band (≥ band_min) but shorter than the headline, and only while the picture's
    bottom stays above the bottom cover line (or no lower than it already was) and on the canvas, so the visible
    share of the content measured by framing does not change. Adds up to `pad` px more (a gap under the headline) where
    the room allows. Returns the trace for the framing reason, or None if there is no band."""
    if pl.fg is None:
        return None
    top, fh = pl.fg
    have = top - band_top
    if have < band_min or have >= need:
        return None
    new = band_top + need + (band_top + need) % 2
    room = int(min(H, max(line, top + fh))) - (new + fh)
    if room < 0:
        return (f"headline band {have}px < {need}px and the picture cannot move down (bottom {new + fh}px past the "
                f"cover line {line:.0f}px): headline over the picture at its style size")
    new += min(pad, room) // 2 * 2
    pl.fg = (new, fh)
    return f"moved down {new - top}px so the headline band keeps the style size ({need}px)"


def speech_filter(cfg: dict) -> str:
    """audio.json source_speech.filter as an ffmpeg chain (dialogue cleanup)."""
    f = cfg["filter"]
    return f"highpass=f={f['highpass_hz']},lowpass=f={f['lowpass_hz']},afftdn=nr={f['denoise_nr_db']}"


def speech_gain(measured: float | None, cfg: dict) -> float:
    """Static gain (dB) that brings the cleaned speech to level_lufs, within the source_speech_level bounds of
    render.json; 0 when nothing was measurable."""
    if measured is None:
        return 0.0
    return round(min(cfg["max_gain_db"], max(-cfg["max_cut_db"], cfg["level_lufs"] - measured)), 2)


def speech_level(src: Path, a_in: float, a_len: float, cfg: dict) -> tuple[dict, dict]:
    """Speech chain and edit-report row of a speaker slot, as (segment chain, report row).

    The chain is the cleanup filter followed by a static gain measured on the slot's own cleaned sound (EBU R128
    integrated, gated)."""
    chain = speech_filter(cfg)
    lufs = segment_lufs(src, a_in, a_len, chain)
    g = speech_gain(lufs, cfg)
    return ({"filter": chain, "gain_db": g},
            {"filter": chain, "measured_lufs": lufs, "target_lufs": cfg["level_lufs"], "gain_db": g,
             "why": "nothing measurable: no gain" if lufs is None else
             f"{lufs} LUFS -> {cfg['level_lufs']} (bounded to +{cfg['max_gain_db']}/-{cfg['max_cut_db']} dB)"})


def slot_speech(clip, a: float, b: float) -> bool:
    """Speech inside the media window [a, b) of a clip: a sentence of the clip's speech analysis overlapping it
    (sentence times in media or clip seconds), else the clip-level flag when the sentences carry no times."""
    sp = (clip.analysis_meta or {}).get("speech") or {}
    if not sp.get("has_speech"):
        return False
    c0 = float(clip.start_time or 0.0) if getattr(clip, "start_time", None) is not None else 0.0
    timed = [s for s in sp.get("sentences") or [] if s.get("start") is not None and s.get("end") is not None]
    if not timed:
        return True
    return any(float(s["start"]) + off < b and float(s["end"]) + off > a for s in timed for off in {0.0, c0})


def tactile_gain(gain: float, tl: dict) -> float:
    """Gain for a kept tactile slot, held within ±max_gain_db.

    `gain` comes from tactile.gain_db: it brings the slot's loudest momentary loudness (EBU R128) to the voiceover
    level + under_voice_db, falling back to slot RMS when loudness is not measured."""
    return round(min(max(gain, -tl["max_gain_db"]), tl["max_gain_db"]), 1)


def tactile_slots(info: list[dict], times: list, muted: list[bool], tl: dict | None) -> list[dict | None]:
    """Let a muted slot play its own tactile sound (a click, a snap) when the evidence supports it.

    A slot qualifies with a tactile cue (tactile.cue_of on the clip description, which the analysis model wrote as
    an observation), no speech in its window and a clean transient (tactile.sound_check / decide); its sound then
    plays at the tactile target level. Returns the tactile decision per muted slot, with the gain for a kept one,
    and unmutes the kept slots in `muted`."""
    out: list[dict | None] = [None] * len(info)
    if not tl or not tl.get("enabled") or not any(muted):
        return out
    from app.p4_planning.audio import tactile as tac

    tcfg = tac.cfg_of()
    if not tcfg.get("enabled"):
        return out
    target = tac.target_lufs(tcfg)
    for i, r in enumerate(info):
        if not muted[i] or not r["has_audio"]:
            continue
        st = times[i]
        cue, ev = tac.cue_of(r["clip"].description, [], tcfg)
        spk = slot_speech(r["clip"], st.in_point, st.out_point) if cue else False
        chk = tac.sound_check(str(r["src"]), st.in_point, st.length, tcfg) if cue and not spk else None
        d = tac.decide(cue, ev, spk, chk, tcfg)
        g = tac.gain_db(chk, tcfg) if d["keep"] else None
        if g is not None:
            d.update(gain_db=tactile_gain(g, tl), target_level=target,
                     measured_on="loudness_lufs" if (chk or {}).get("loudness_lufs") is not None else "level_dbfs")
            muted[i] = False
        elif d["keep"]:  # no level to bring to the target: the slot stays muted
            d.update(keep=False, reason=d["reason"] + "; no measured level for the gain")
        out[i] = d
    return out


def muted_slots(roles: list[str], osnd: dict | None) -> list[bool]:
    """Per slot: is the clip's own sound muted?

    Only under the original_sound mode "mute" (purchase/visit projects), and never on its keep_roles, the concept's
    source-audio roles such as the testimonial hook and usage."""
    if not osnd or osnd.get("mode") != "mute":
        return [False] * len(roles)
    keep = set(osnd.get("keep_roles") or [])
    return [r not in keep for r in roles]


def build_job(db: Session, plan: Plan, creative_id: int, aspect_ratio: str | None = None,
              overrides: dict | None = None) -> tuple[RenderJob, list[dict]]:
    """Build the render job for an approved plan.

    Measurements, framing, grading, transitions and layers are decided here by code and returned per slot for the
    edit report (R8). `overrides` may name a text style and an end-card variant for this render only."""
    cfg = {k: v["value"] for k, v in load_settings("render").items.items()}
    if aspect_ratio and aspect_ratio != cfg["output"]["aspect_ratio"]:  # same plan, another canvas
        w, h = cfg["formats"][aspect_ratio]
        cfg["output"] = {**cfg["output"], "aspect_ratio": aspect_ratio, "width": w, "height": h}
    ar = cfg["output"]["aspect_ratio"]
    W, H = cfg["output"]["width"], cfg["output"]["height"]
    brief = db.get(Brief, plan.brief_id)
    kit = brand_kit_of(db, brief)
    style = resolve(brief.goal, plan.channel, plan.content_type, ar, kit, overrides=overrides,
                    language=language_info(getattr(brief, "language", None))["code"],
                    names=case_names(brief, db.get(Project, brief.project_id)))
    scfg = load_settings("style")
    mcfg, rcfg = scfg.get("measure"), scfg.get("reframe")
    audio = db.scalar(select(AudioPlan).where(AudioPlan.plan_id == plan.plan_id))
    out_rel = f"creatives/{plan.plan_id}/{creative_id}/video.mp4"
    out = storage.abspath(out_rel)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.parent / "work"
    cache = storage.abspath(f"measure/{brief.project_id}")
    labels_cfg = load_settings("selection").get("measure_labels")
    head_sec = labels_cfg["head_sec"]

    rows = plan_slots(db, plan)
    info: list[dict] = []
    times: list[SegTime] = []
    stats: list = []
    for seq, s in rows:
        clip = db.get(Clip, s.clip_id)
        shot = db.get(Shot, clip.shot_id)
        media = db.get(Media, shot.media_id)
        src = storage.abspath(media.file_path)
        proxy = storage.abspath(media.proxy_path) if media.proxy_path else src
        if not proxy.is_file():
            proxy = src
        dur = media.duration_sec or media_io.probe(src)["duration_sec"]
        st = SegTime(s.in_point, s.out_point, clip.start_time, clip.end_time, float(dur))
        m = measure_window(proxy, st.in_point, st.length, mcfg, cache, head_sec)
        shift = shift_dark_lead(st, m.dark_lead_sec) if m.dark_lead_sec > 0 else 0.0
        if shift > 0:
            m = measure_window(proxy, st.in_point, st.length, mcfg, cache, head_sec)
        pos = (clip.tags or {}).get("product_position", "center")
        info.append({"slot_id": s.slot_id, "sequence": seq.order_index, "role": seq.role, "clip": clip, "shot": shot,
                     "media": media, "slot": s, "crop_anchor": float(cfg["crop_anchor"].get(pos, 0.5)),
                     "product_position": pos, "src": src, "src_size": _src_size(media, src),
                     "has_audio": media_io.probe(src)["has_audio"], "dark_lead_shift": shift, "proxy": proxy})
        times.append(st)
        stats.append(m)

    # framing: one layout for the whole plan, then a window per slot
    retained = [full_bleed_retained(m.energy_map(), (W, H), r["src_size"], r["crop_anchor"], rcfg)
                for m, r in zip(stats, info, strict=True)]
    ups = [cover_upscale((W, H), r["src_size"]) for r in info]
    layout = plan_layout(retained, ar, rcfg, ups)
    fg = None
    fa = None
    pillar = None  # (left x, width) of the full-height foreground on a square or landscape canvas
    if layout == "pillar":
        fa = choose_fg_aspect([m.energy_map() for m in stats], [r["src_size"] for r in info],
                              [r["crop_anchor"] for r in info], ar, rcfg, kind="pillar")
        fw = min(W, int(round(H * fa[0] / fa[1] / 2)) * 2)
        pillar = (int((W - fw) // 4) * 2, fw)
    pic_w = pillar[1] if pillar else W  # width of the picture the source crop is scaled to
    layout_why = {"layout": layout, "full_bleed_retained": [round(x, 3) for x in retained],
                  "cover_upscale": [round(u, 3) for u in ups], "crop_min_retained": rcfg["crop_min_retained"],
                  "max_full_bleed_upscale": rcfg.get("max_full_bleed_upscale"),
                  "pillar": {"x": pillar[0], "width": pillar[1], "aspect": fa} if pillar else None}
    if layout == "stacked":
        fa = choose_fg_aspect([m.energy_map() for m in stats], [r["src_size"] for r in info],
                              [r["crop_anchor"] for r in info], ar, rcfg)
        fh = int(round(W * fa[1] / fa[0] / 2)) * 2
        fg = (int(round(rcfg["stacked"][ar]["fg_top"] * H / 2)) * 2, fh)
    same = _setting_matcher(plan)
    cats = boundary_categories([{"role": r["role"], "setting": (r["clip"].tags or {}).get("setting"),
                                 "luma": m.luma_med} for r, m in zip(info, stats, strict=True)], style["transitions"],
                               same)
    # edit plan: profile recipe → model/user decisions → render override
    ecfg = load_settings("edit_tools")
    mom = ecfg.get("moments")
    statics = [m.motion < labels_cfg["static_max"] for m in stats]
    ctxs = []
    for i, r in enumerate(info):
        cat = cats[i][0] if i < len(cats) else None
        if cat and cat != "after_hook" and info[i + 1]["role"] == "climax":
            cat = f"into_climax|{cat}"
        ctxs.append(SlotCtx(r["slot_id"], r["role"], statics[i], cat, times[i].length,
                            bool((r["slot"].on_screen_text or "").strip()),
                            i < len(info) - 1 and state_change(r["clip"], info[i + 1]["clip"], same, ecfg)))
    ep = resolve_edit(ctxs, brief.goal, (plan.plan_meta or {}).get("edit"), kit, overrides, ecfg,
                      brief.content_types)
    tsys = text_system_of(ecfg, ep.profile)
    one_text_system(ep, tsys)
    pec = (ecfg.get("profiles").get(ep.profile) or {}).get("end_card")
    ec_choice = None
    if pec and pec.get("variant") == "auto":  # the project's end-card design, chosen by code
        ec_choice = end_card_choice(db, brief, kit, style.language)
    if pec:  # the profile's end card (brand kit and render override still win)
        style.end = profile_end_card(style.end, pec, kit, overrides, style.trace,
                                     ec_choice["chosen"] if ec_choice else None)
    # progress bar box first: text, callout labels and subtitles keep clear of it
    pcfg = ecfg.get("progress_bar_layout")
    bar_box = (progress_bar_box(W, H, ar, ep.video["progress_bar"].params["position"], style.safe, pcfg)
               if "progress_bar" in ep.video else None)
    tsafe = content_safe(style.safe, bar_box, H, pcfg["content_gap_share"])
    ccfg = style["color"]
    if "look" in ep.video:  # the edit look replaces the preset look; per-slot matching stays
        ccfg = {**ccfg, "look": {"contrast": 1.0, "saturation": 1.0, "sharpen": ccfg["look"].get("sharpen", 0.0)}}
    # no look leaves a dim clip darker than its source; a bounded lift instead
    dcfg = ecfg.get("dim_lift") if "dim_lift" in ecfg.items else {"enabled": False}
    gscfg = ecfg.get("grade_shown") if "grade_shown" in ecfg.items else {"enabled": False}
    wbcfg = ecfg.get("wb_match") if "wb_match" in ecfg.items else {"enabled": False}
    footage = footage_kind(brief.content_types, ecfg.get("footage_kind") if "footage_kind" in ecfg.items else None)
    if footage["kind"] == "cg":  # the palette of CG / screen capture is art direction, not a camera cast
        wbcfg = {**wbcfg, "enabled": False}
    wbs = wb_gains([wb_estimate(m.rgb_neutral, m.rgb_mean, m.neutral_share, wbcfg) if wbcfg.get("enabled")
                    else (None, 0.0, "off") for m in stats], wbcfg)  # white balance across cuts
    xcfg = ecfg.get("exposure_match") if "exposure_match" in ecfg.items else {"enabled": False}
    if footage["kind"] == "cg":
        xcfg = {**xcfg, "enabled": False}
    beats_exempt = [None] + [light_beat(ep.boundaries[i - 1], ep.slots[i], xcfg) if xcfg.get("enabled") else None
                             for i in range(1, len(stats))]  # deliberate light changes keep their jump
    vlook = ep.video["look"].params if "look" in ep.video else None
    vlook_def = ecfg.get("looks").get(vlook["name"]) if vlook else None
    v_int = vlook["intensity"] if vlook else 1.0

    def grade_slots(lumas: list[float]) -> list[dict]:
        out = grades(lumas, [m.sat_med for m in stats], ccfg)
        for lum, g in zip(lumas, out, strict=True):
            gam, rec = dim_lift(lum, g, vlook_def, v_int, dcfg)
            if rec is not None:
                g["gamma"], g["dim_lift"] = gam, rec
            if gscfg["enabled"]:  # the matching boost never stacks with the look into a cast
                sat, srec = cap_saturation(g["saturation"], vlook_def, v_int, gscfg["saturation_total_max"])
                if srec is not None:
                    g["saturation"], g["saturation_cap"] = sat, srec
        for g, wb in zip(out, wbs, strict=True):
            if wb is not None:
                g["wb"] = wb
        if xcfg.get("enabled"):  # a differently lit scene keeps its colour temperature
            lc = lighting_changes([m.rgb_neutral for m in stats], [m.neutral_share for m in stats], wbs,
                                  [c for c, _ in cats], xcfg["temperature_exempt"], wbcfg["neutral_min_share"])
            for g, why in zip(out, lc, strict=True):
                if why is not None:
                    g["lighting_change"] = why  # QA PQ-15 skips the cast test of the cut into this slot
        xs = exposure_match(lumas, [g["gamma"] for g in out], beats_exempt, xcfg)
        for g, x, why in zip(out, xs, beats_exempt, strict=True):
            if x is not None:
                g["gamma"], g["exposure_match"] = x["gamma"], x
            if why is not None:
                g["light_beat"] = why  # QA PQ-15 skips the exposure test of the cut into this slot, for this reason
        return out
    grades_ = grade_slots([m.luma_med for m in stats])
    # per-slot framing (fill / tall / split / stacked) for every profile but classic
    fcfg = ecfg.get("framing")
    fprefs = ecfg.get("profiles")[ep.profile].get("framing")
    per_slot = bool(fprefs) and ar in fcfg["formats"] and ar in rcfg["stacked"]
    if per_slot and fg is None and ar in rcfg["stacked"]:
        # the stacked fallback needs a foreground even when no slot needed it before
        fa = choose_fg_aspect([m.energy_map() for m in stats], [r["src_size"] for r in info],
                              [r["crop_anchor"] for r in info], ar, rcfg)
        fg = (int(round(rcfg["stacked"][ar]["fg_top"] * H / 2)) * 2, int(round(W * fa[1] / fa[0] / 2)) * 2)
    bg_darken, bg_look, backdrop, scrim = rcfg["bg_darken"], "", None, 0.0
    if fg is not None and "backdrop" in ep.video:  # livelier background, larger foreground
        bp = ep.video["backdrop"].params
        b = ecfg.get("backdrops")[bp["mode"]]
        bg_darken = b["darken"]
        bg_look = f",eq=saturation={b['saturation']}:contrast={b['contrast']}:brightness={b['brightness']}"
        scrim = b["band_scrim"]  # the headline band above each foreground stays dark enough for text
        fh2 = min(int(round(fg[1] * bp["foreground_zoom"] / 2)) * 2,
                  int(ecfg.get("render")["foreground_max_bottom_share"] * H) - fg[0])
        backdrop = {**bp, "foreground_px": [fg[0], fh2], "foreground_before_px": list(fg)}
        fz = fg[1] / fh2 if fh2 > fg[1] else 1.0
        fg = (fg[0], max(fg[1], fh2))
    else:
        fz = 1.0
    beats, beats_src, beat_grid = beat_times(db, plan, audio)
    # audio.json original_sound: in an AI-audio mix the clips' own sound is muted for purchase/visit projects
    # (camera footage brings background noise between the voiceover lines), except on the concept's source-audio
    # roles such as a testimonial speaker. On those roles the speaker's sentences are source-speech windows; their
    # slots keep natural speed and get the cleaned, levelled sound.
    osnd, speech = None, []
    if audio is not None and audio.mode == "ai" and not (audio.source_audio and audio.source_audio != "original"):
        from app.p4_planning.audio.service import original_sound, source_speech

        osnd = original_sound(db, plan)
        speech = source_speech(db, plan, osnd["keep_roles"]) if osnd["keep_roles"] else []
    muted = muted_slots([r["role"] for r in info], osnd)
    tactile = tactile_slots(info, times, muted, ecfg.get("tactile_level") if "tactile_level" in ecfg.items else None)
    speakers = sorted({int(w["slot"]) - 1 for w in speech if 0 < int(w["slot"]) <= len(info)})
    ev_feats = load_settings("selection").get("in_point")["evidence_features"]
    sel_all = load_settings("selection")
    panels_all = [ui_panel_slot(r["clip"], m, sel_all) for r, m in zip(info, stats, strict=True)]
    starts = [round(sum(x.length for x in times[:k]), 3) for k in range(len(times))]
    motions: dict[int, dict] = {}

    def motion_of(k: int) -> dict:  # frame-difference measure of a slot, only where a decision needs it
        if k not in motions:
            motions[k] = motion_window(info[k]["proxy"], times[k].in_point, times[k].length, mcfg, cache)
        return motions[k]

    def action_of(k: int, acfg: dict) -> dict:
        c = info[k]["clip"]  # stored trace (CLIP.analysis_meta.measures, clip seconds) when measured, else none
        trace = action_trace((c.analysis_meta or {}).get("measures"), float(c.start_time), times[k].in_point,
                             times[k].length)
        return slot_action(trace, motion_of(k), times[k].in_point, times[k].length, acfg)
    # PQ-6: the climax gets a punch-in and an impact on its action peak, moved onto the nearest beat
    emph_cfg = ecfg.get("emphasis") if "emphasis" in ecfg.items else {"enabled": False}
    emphasis, peaks = None, {}
    ci = next((k for k, r in enumerate(info) if r["role"] in emph_cfg.get("roles", [])), None)
    if emph_cfg["enabled"] and ci is not None:
        act = action_of(ci, emph_cfg)
        emo = emphasis_moment(act["peak"], starts[ci], times[ci].length, beats, cfg["output"]["fps"], emph_cfg)
        keep, where = [], f"slot {ci + 1} ({info[ci]['role']})"
        for t_ in ep.slots[ci]:
            if t_.tool in ("punch_in", "impact") or (emph_cfg["drop_retiming"] and t_.tool in ("speed", "slow_mo",
                                                                                                "freeze", "ken_burns")):
                ep.dropped.append({"where": where, "tool": t_.tool, "source": "render",
                                   "reason": "replaced by the climax emphasis on the action peak (PQ-6)"})
            else:
                keep.append(t_)
        note = [f"PQ-6: {emo['why']} ({act['source']})"]
        keep.append(Treatment("punch_in", {**emph_cfg["punch"], "at": "peak"}, "render:emphasis", list(note),
                              "payoff"))
        keep.append(Treatment("impact", {**emph_cfg["impact"], "at": "peak"}, "render:emphasis", list(note),
                              "payoff"))
        ep.slots[ci] = keep
        for k, sl in enumerate(ep.slots):  # one shake per video: the payoff's
            for t_ in sl:
                if k != ci and t_.tool == "impact" and t_.params.get("shake", 0) > 0:
                    t_.params = {**t_.params, "shake": 0.0}
                    t_.notes.append("shake moved to the climax emphasis (accents.shake_max)")
        peaks[ci] = (emo["t_slot"], f"{emo['why']} ({act['source']})")
        emphasis = {"slot": ci, **emo, "peak_source": act["source"], "centroid": act["centroid"],
                    "tools": [emph_cfg["tool"], "impact"], "sfx": "impact"}
    elif emph_cfg["enabled"]:
        emphasis = {"slot": None, "why": "no slot of the emphasis roles"}
    punch_cap(ep, ecfg.get("profiles")[ep.profile].get("punch_max_zoom"))
    action_peaks = []  # the production profile's punch-ins land on each action slot's own peak
    for k, sl in enumerate(ep.slots):
        if not emph_cfg.get("enabled") or k == ci or not any(t_.tool == "punch_in" and t_.params.get("at") == "peak"
                                                             for t_ in sl):
            continue
        act = action_of(k, emph_cfg)
        emo = emphasis_moment(act["peak"], starts[k], times[k].length, beats, cfg["output"]["fps"], emph_cfg)
        peaks[k] = (emo["t_slot"], f"{emo['why']} ({act['source']})")
        action_peaks.append({"slot": k, **emo, "peak_source": act["source"]})
    tev_cfg = (ecfg.get("profiles").get(ep.profile) or {}).get("events") or {}
    tactile_events, tactile_dropped = [], []  # press / tap / peel / unbox on each slot's own action frame
    if tev_cfg.get("tactile_kinds") and emph_cfg.get("enabled"):
        from app.p4_planning.audio import tactile as tac

        tcfg = tac.cfg_of()
        for k, r in enumerate(info):
            if k == ci or tac.cue_of(r["clip"].description, [], tcfg)[0] is None:  # climax: its emphasis sounds
                continue
            if tactile[k] and tactile[k]["keep"]:  # the clip's own sound plays, no synthetic double
                tactile_dropped.append({"slot": k, "cue": tactile[k]["cue"],
                                        "why": "the clip's own sound plays on this slot: no synthetic double"})
                continue
            act = action_of(k, emph_cfg)
            pk = None if act["source"].startswith("slot middle") else act["peak"]  # no motion measured: no moment
            te = tactile_event(r["clip"].description, pk, starts[k], times[k].length, cfg["output"]["fps"], emph_cfg,
                               tev_cfg["tactile_kinds"], tcfg)
            if te:
                tactile_events.append({"slot": k, **te, "peak_source": act["source"]})
    motion_peaks = []  # each other slot's measured motion peak, a visible moment for the audio SFX intents/gaps
    if "motion_peak" in (tev_cfg.get("kinds") or []) and emph_cfg.get("enabled"):
        taken = {ci} | {a["slot"] for a in action_peaks} | {e["slot"] for e in tactile_events}
        acts = {k: action_of(k, emph_cfg) for k in range(len(info)) if k not in taken}
        motion_peaks = motion_peak_moments(acts, starts, [t_.length for t_ in times], cfg["output"]["fps"], emph_cfg)
    # one centred picture area for the whole creative, the same rect in every slot
    fixed, fixed_trace = None, None
    if per_slot and fcfg.get("consistent", {}).get("enabled") and ar in fcfg["consistent"]["candidates"]:
        tbs = [headline_box(r["slot"].on_screen_text, headline_spec(style, ep.slots[i]), style, (W, H),
                            brief.product_name, tsafe) if r["slot"].on_screen_text else None
               for i, r in enumerate(info)]
        sel_ = load_settings("selection")  # UI panel slots do not drive the rect
        pans = [ui_panel_slot(r["clip"], m, sel_) for r, m in zip(info, stats, strict=True)]
        fa_c, top_c, fixed_trace = consistent_rect([m.energy_map() for m in stats], [r["src_size"] for r in info],
                                                   tbs, [r["crop_anchor"] for r in info], (W, H), ar, fcfg, rcfg,
                                                   pans)
        fixed = (fa_c, top_c)
    # speed ramps into climax cuts that land on the music's downbeats/accents (never on speaker slots)
    strong = sorted([(float(x), "downbeat") for x in beat_grid.get("downbeats") or []]
                    + [(float(a["t"]), str(a.get("kind") or "accent")) for a in beat_grid.get("accents") or []])
    sr_cfg = ({**ecfg.get("speed_ramp"), **(ecfg.get("profiles")[ep.profile].get("speed_ramp") or {})}
              if "speed_ramp" in ecfg.items else {"enabled": False})  # the profile's own ramp rule on top
    ramps, ramp_trace = ramp_targets([r["role"] for r in info], [st.length for st in times], statics, speakers,
                                     strong, ep.profile, float(cfg["output"]["fps"]),
                                     sr_cfg, frozenset(a["slot"] for a in action_peaks))
    # PQ-12: action-centred digital close-ups from the 4K source inside the same picture area
    ccu = ecfg.get("closeup") if "closeup" in ecfg.items else {"enabled": False}
    cu_on = bool((per_slot or fg is None) and ccu["enabled"])  # square and landscape canvases too

    def closeup_skip(i: int, retimed: bool) -> str | None:
        """Why slot i cannot be a close-up (R8), None when it can be offered."""
        r = info[i]
        return ("first or last slot" if i in (0, len(info) - 1) else "climax emphasis slot" if i == ci
                else f"role {r['role']}" if r["role"] not in ccu["roles"] else "UI panel" if panels_all[i]
                else "shorter than min_slot_sec" if times[i].length < ccu["min_slot_sec"]
                else "retimed (speed)" if retimed
                else "headline slot" if ccu.get("skip_text_slots") and r["slot"].on_screen_text else None)

    def closeup_cand(i: int, pl: Placement, o) -> dict:
        """Slot i as a close-up candidate: its window around the action and the motion share inside it."""
        act = action_of(i, ccu)
        dyn = max([o.kb["zoom"] if o.kb else 0.0] + [z for _, z, _ in o.punches] + [z for _, _, z in o.holds])
        cw, rec = closeup_window(pl.window, act["centroid"], info[i]["src_size"], (pic_w, pl.fg[1] if pl.fg else H),
                                 ccu, dyn)
        share = motion_share(motion_of(i)["grid"], cw, pl.window) if cw is not None else 0.0
        return {"index": i, "eligible": cw is not None and share >= ccu["min_motion_share"], "score": share,
                "window": cw, "rec": {**rec, "motion_share": share, "peak_source": act["source"]}}

    # when the speed ramps take every slot the other close-up rules leave open, the longest of them keeps its
    # natural speed for the close-up, if it is eligible there (edit_tools closeup.ramp_yield)
    ramp_yield = (closeup_ramp_yield([k for k in range(len(info)) if closeup_skip(k, False) is None], set(ramps),
                                     [st.length for st in times]) if cu_on and ccu.get("ramp_yield") else None)
    yield_rec: dict | None = None
    wins, focus, outs, lengths, places = [], [], [], [], []
    t = 0.0
    for i, (r, st, m) in enumerate(zip(info, times, stats, strict=True)):
        win = window_for(m.energy_map(), "stacked" if fg else layout, (W, H), r["src_size"], r["crop_anchor"], ar,
                         rcfg, fa)
        if fz < 1.0:  # larger foreground: the crop narrows around the window centre (same height)
            cx, nw = win.x0 + win.w / 2, win.w * fz
            win = Window(min(max(cx - nw / 2, 0.0), 1.0 - nw), win.y0, nw, win.h, win.retained)
        base = Placement("stacked" if fg else "pillar" if pillar else "fill", win, fg, fa,
                         reason="plan layout" + (" pillar" if pillar else ""))
        if per_slot:
            ft = next((x for x in ep.slots[i] if x.tool == "framing"), None)
            n = chunk_count(st.length, fcfg["pan"])
            chunks = [measure_window(r["proxy"], st.in_point + k * st.length / n, st.length / n, mcfg, cache,
                                     head_sec).energy_map() for k in range(n)] if n > 1 else []
            tags = r["clip"].tags or {}
            txt = r["slot"].on_screen_text
            tb = headline_box(txt, headline_spec(style, ep.slots[i]), style, (W, H), brief.product_name,
                              tsafe) if txt else None
            pl = choose_framing(m.energy_map(), chunks, r["src_size"], (W, H), ar, fcfg, rcfg, prefer=fprefs,
                                role=r["role"], clutter=(r["clip"].indicator_responses or {}).get("clutter") == "yes",
                                static_share=m.static_share(labels_cfg["static_max"]), length=st.length,
                                anchor_x=r["crop_anchor"], direction=tags.get("direction"),
                                text_box=tb, forced=ft.params["mode"] if ft else None,
                                pan_mode=ft.params["pan"] if ft else "auto", stacked=base, fixed=fixed)
            if fixed_trace is not None:
                pl.candidates = {"consistent": fixed_trace}
            fmt = fcfg["formats"].get(ar)
            if txt and fmt and pl.fg is not None and fixed is None:
                # the headline keeps its size and the band grows instead (not with one fixed picture area)
                why = grow_band(pl, band_height(txt, headline_spec(style, ep.slots[i]), (W, H), brief.product_name,
                                                tsafe), int(tsafe["top"] * H), int(fmt["band_min_share"] * H),
                                (1 - fmt["cover_bottom"]) * H, H,
                                int(load_settings("text_styles").get("placement")["band_gap_share"] * H / 2))
                if why:
                    pl.reason += f"; {why}"
        else:
            pl = base
        places.append(pl)
        win = pl.window
        f = focus_point(m.energy_map(), (win.x0, win.y0, win.w, win.h))
        room = round(min(st.clip_end, st.media_dur) - st.in_point, 3)
        si = SlotIn(role=r["role"], length=st.length, out_start=round(t, 3), in_point=st.in_point, room=room,
                    anchors=anchors_of(r["clip"].rationales), evidence_features=ev_feats.get(r["role"], []), focus=f,
                    first=i == 0, peak=peaks.get(i, (None, ""))[0], peak_why=peaks.get(i, (None, ""))[1],
                    natural_speed=i in speakers)
        o = slot_plan(ep.slots[i], si, beats, mom)
        if i == ramp_yield and i in ramps:
            yc = closeup_cand(i, pl, o)
            yield_rec = {"slot": i, "eligible": yc["eligible"], "motion_share": yc["score"],
                         "min_motion_share": ccu["min_motion_share"], "zoom": yc["rec"].get("zoom"),
                         "why": yc["rec"].get("why")}
            if yc["eligible"]:
                ramps[i].update({"applied": False, "yielded_to_closeup": True,
                                 "notes": ["yielded to the close-up: the speed ramps took every slot the close-up "
                                           "rules leave open (edit_tools closeup.ramp_yield)"]})
        if i in ramps and not ramps[i].get("yielded_to_closeup"):
            row = apply_ramp(o, st.length, room, ramps[i], sr_cfg)
            o.applied.append(row)
            ramps[i]["applied"] = not row.get("dropped")
            ramps[i]["notes"] = row["notes"]
        lengths.append(st.length)
        if o.core:  # retimed: the source used changes, the planned output length stays
            st.out_point = round(st.in_point + o.consumed, 3)
        wins.append(win)
        focus.append(f)
        outs.append(o)
        t += lengths[-1]
    # PQ-9: the footage's HUD measured across the gameplay slots, the headline zone under it, the designed frame
    lcfg = ecfg.get("layout") if "layout" in ecfg.items else {"enabled": False}
    layout_meta, zone, hpx = None, None, None
    # a square or landscape canvas (no per-slot framing) is full bleed or a full-height pillar, so its HUD and
    # headline zone (under the progress bar) are measured too
    whole = not per_slot and fg is None
    if lcfg["enabled"] and (whole or (per_slot and fixed is not None and all(p.fg == places[0].fg for p in places))):
        pic = (places[0].fg if not whole else None) or (0, H)  # full bleed: the picture is the canvas, no bands
        bands = pic[0] > 0 or pic[0] + pic[1] < H
        hud = hud_rows([m.energy_map() for m in stats], [p.window for p in places], panels_all, lcfg["hud"])
        w0 = places[0].window
        hpx = hud_px(hud, pic, w0.y0, w0.h)
        bar_bottom = bar_box.y + bar_box.h if bar_box is not None and bar_box.position == "top" else 0
        zone = text_zone((W, H), tsafe, hpx, int(lcfg["text_gap_share"] * H), bar_bottom)
        if bands:
            work.mkdir(parents=True, exist_ok=True)
            frame_overlay((W, H), pic, lcfg["designs"][lcfg["design"]], style.brand, brief.product_name,
                          bar_bottom).save(work / "frame.png", compress_level=1)
        layout_meta = {"design": lcfg["design"] if bands else "pillar" if pillar else "full_bleed",
                       "picture_px": list(pic), "hud": hud,
                       "hud_px": hpx, "text_safe_px": zone, "frame_png": "frame.png" if bands else None}
    # PQ-12: the close-ups (ccu, closeup_skip and closeup_cand are defined before the slot loop for the ramp yield)
    closeups: dict[int, dict] = {}
    cu_meta: dict = {"candidates": [], "skipped": {}}  # R8: why each slot is or is not a close-up
    if ramp_yield is not None:
        cu_meta["ramp_yield"] = {**(yield_rec or {"slot": ramp_yield}),
                                 "yielded": bool(yield_rec and yield_rec["eligible"]),
                                 **({} if yield_rec and yield_rec["eligible"] else
                                    {"kept_ramp": "the slot is not an eligible close-up; the ramp stays"})}
    if cu_on:
        cands = []
        for i in range(len(info)):
            why = closeup_skip(i, bool(outs[i].core))
            if why:
                cu_meta["skipped"][i] = why
                continue
            cands.append(closeup_cand(i, places[i], outs[i]))
        cu_meta["candidates"] = [{"slot": c["index"], "eligible": c["eligible"], "motion_share": c["score"],
                                  "zoom": c["rec"].get("zoom"), "why": c["rec"].get("why")} for c in cands]
        for i in choose_closeups(cands, len(info), ccu):
            c = next(x for x in cands if x["index"] == i)
            pl = places[i]
            pl.window, pl.pan, pl.pan_kind = c["window"], [], None
            pl.reason += f"; digital close-up ×{c['rec']['zoom']} on the action (PQ-12)"
            wins[i] = c["window"]
            focus[i] = focus_point(stats[i].energy_map(), (c["window"].x0, c["window"].y0, c["window"].w,
                                                           c["window"].h))
            closeups[i] = c["rec"]
    if gscfg["enabled"]:  # grade the part of the source each slot shows, not the whole frame
        shown = [shown_luma(m.luma_med, m.luma_grid, (w.x0, w.y0, w.w, w.h), tuple(gscfg["ratio_bounds"]))
                 for m, w in zip(stats, wins, strict=True)]
        grades_ = grade_slots(shown)
        for m, g in zip(stats, grades_, strict=True):
            g["luma_frame"], g["luma_from"] = round(m.luma_med, 4), "shown window (edit_tools grade_shown)"
    if xcfg.get("enabled"):  # match the frames at each cut, not only the slot medians
        rat = [edge_ratios(m.luma_frame_maps(), (w.x0, w.y0, w.w, w.h), float(m.fps), xcfg["edge_sec"])
               for m, w in zip(stats, wins, strict=True)]
        brs = exposure_bridge([g["luma"] for g in grades_], [g["gamma"] for g in grades_], rat, beats_exempt, xcfg)
        for g, r_, b_ in zip(grades_, rat, brs, strict=True):
            g["edge_ratio"] = list(r_)
            if b_ is not None:
                g["exposure_bridge"] = b_
    clcfg = wbcfg.get("closed_loop") if wbcfg.get("enabled") else None
    if clcfg and clcfg.get("enabled"):  # close the white-balance loop at the cuts, through grade and look
        lc = look_chain(vlook_def, v_int) if vlook_def else "null"
        probe = load_settings("qa").get("pq15_colour")["probe_sec"]
        skip = [bool(g.get("lighting_change")) for g in grades_]
        for _ in range(int(clcfg["iterations"])):
            ecs = [[edge_cast(r["proxy"], t_, w, g, lc, mcfg, wbcfg["neutral_min_share"], clcfg["frame_size"])
                    for t_ in (st.in_point + probe, st.out_point - probe)]
                   for r, st, w, g in zip(info, times, wins, grades_, strict=True)]
            new = closed_loop_gains(ecs, [g.get("wb") for g in grades_],
                                    {**clcfg, "max_gain_dev": wbcfg["max_gain_dev"]}, skip)
            for g, w in zip(grades_, new, strict=True):
                if w is not None:
                    g["wb"] = w
    # direction-matched whips, match cuts, split edits
    tv = ecfg.get("transition_vocabulary") if "transition_vocabulary" in ecfg.items else None
    vocab: list[dict] = [{} for _ in cats]
    if tv is not None:
        msz = tuple(tv["match"]["frame_size"])
        for i in range(len(cats)):
            a_r, b_r, a_t, b_t = info[i], info[i + 1], times[i], times[i + 1]
            fa = frame_at(a_r["proxy"], a_t.out_point - tv["match"]["edge_sec"], msz)
            fb = frame_at(b_r["proxy"], b_t.in_point, msz)
            if fa is not None and fb is not None and tv["match"]["enabled"]:
                vocab[i]["match"] = match_score(fa, fb, tv["match"])
            b = ep.boundaries[i]
            if b is not None and b.tool == "whip" and tv["whip"]["enabled"]:
                tail = tv["whip"]["tail_sec"]
                fr = read_frames(a_r["proxy"], max(a_t.in_point, a_t.out_point - tail), tail,
                                 {"width": tv["whip"]["frame_size"][0], "height": tv["whip"]["frame_size"][1],
                                  "fps": tv["whip"]["fps"]})
                mo = content_motion(fr, float(tv["whip"]["fps"]))
                d, why = whip_direction(mo, tv["whip"]["min_speed"])
                vocab[i]["whip"] = {"motion": mo, "direction": d or b.params["direction"],
                                    "planned": b.params["direction"], "why": why}
                if d and d != b.params["direction"]:
                    b.params = {**b.params, "direction": d}
                    b.notes.append(why)
                if d is None and b.source == "profile change":  # no measured motion, no whip to match
                    fb = whip_fallback(ep, ecfg, i, why)
                    if fb is not None:
                        ep.boundaries[i] = fb
        mark_matches([v.get("match") for v in vocab], tv["match"])
    kinds = []
    for i, (c, reason) in enumerate(cats):
        bk = boundary_kind(ep.boundaries[i], ecfg.get("render"))
        m = vocab[i].get("match")
        if m and m["match"]:
            b = ep.boundaries[i]
            if bk is not None and bk[0] != "cut":
                ep.dropped.append({"where": f"boundary {i + 1}", "tool": b.tool, "source": b.source,
                                   "reason": f"match cut (colour {m['colour']}, shape {m['shape']}): a transition "
                                             "would hide the match"})
            kinds.append(("cut", f"match cut (colour {m['colour']}, shape {m['shape']}); {reason}"))
        elif bk is None:
            kinds.append((style["transitions"][c], reason))
        else:
            b = ep.boundaries[i]
            kinds.append((bk[0], f"edit tool {b.tool} ({b.source}); {reason}", bk[1]))
    splits = None
    if tv is not None:
        splits = []
        for i, ((c, _), k) in enumerate(zip(cats, kinds, strict=True)):
            j, why = split_edit(c, (info[i]["role"], info[i + 1]["role"]), k[0], tv["split_edits"],
                                float(style["transitions"]["j_cut_sec"]))
            if j and muted[i] and muted[i + 1]:  # both sides silent: nothing to lead or trail
                j, why = 0.0, "clip sound muted on both sides (original_sound)"
            splits.append(j)
            vocab[i]["split"] = {"j": j, "why": why}
    bounds = plan_handles(times, kinds, style["transitions"], splits)
    for b_, v in zip(bounds, vocab, strict=True):
        b_.vocabulary = v
    segs: list[Segment] = []
    reccfg = ecfg.get("recovery") if "recovery" in ecfg.items else None
    speech_cfg = ({**load_settings("audio").get("source_speech"), **cfg["source_speech_level"]}
                  if speakers else None)
    t = 0.0
    for i, (r, st, m, g) in enumerate(zip(info, times, stats, grades_, strict=True)):
        sw, sh = r["src_size"]
        win, o, L, pl = wins[i], outs[i], lengths[i], places[i]
        bg, bg_gamma, floor = None, 1.0, {}
        if pl.fg is not None or pillar:
            cw = cover_aspect_share(W, H, sw, sh)
            if cw > 1.0:  # landscape canvas over a narrower source: a full-width strip around the window centre
                ch = 1.0 / cw
                cy = min(max(win.y0 + win.h / 2, ch / 2), 1 - ch / 2)
                bgw = Window(0.0, cy - ch / 2, 1.0, ch, 0.0)
            else:
                cx = min(max(win.x0 + win.w / 2, cw / 2), 1 - cw / 2)
                bgw = Window(cx - cw / 2, 0.0, cw, 1.0, 0.0)
            if per_slot:  # a dim source keeps a visibly lit background
                bgw, gs, floor = backdrop_floor(m.luma_frame_maps(), m.energy_map(), bgw, win, pl.fg, H, bg_darken,
                                                fcfg["backdrop_floor"], rcfg["content_quantile"])
                if o.core and gs:  # retimed: the sampled times no longer match the picture, one gamma for the slot
                    bg_gamma = sorted(gs)[len(gs) // 2]
                elif gs:
                    bg_gamma = gamma_expr([(st.pre + k / m.fps, g) for k, g in enumerate(gs)])
            bg = bgw.pixels(sw, sh)
        static = statics[i]
        zp = zoom_plan(o, st.pre, L, focus[i])
        crop = win.pixels(sw, sh)
        sg = g
        if g.get("exposure_bridge"):
            if o.core:  # retimed: the local time no longer matches the measured frames, the slot gamma stays
                g["exposure_bridge"]["skipped"] = "retimed slot"
            else:
                sg = {**g, "gamma": gamma_expr(bridge_points(g["gamma"], g["exposure_bridge"], st.pre, L, xcfg))}
        seg = Segment(src=r["src"], v_in=st.v_in, v_len=st.v_len, a_in=st.a_in, a_len=st.a_len,
                      length=L, has_audio=r["has_audio"] and not muted[i], crop=crop, grade=sg,
                      push_in=0.0, bg_crop=bg, zoom=zp, fg=pl.fg, crop_x=crop_x_expr(pl.pan, sw, crop[2], st.pre, L),
                      overview_h=pl.overview_h, overview_top=pl.overview_top, bg_gamma=bg_gamma)
        rec = None
        if reccfg is not None:  # measured stabilise / denoise / sharpen
            tm = tech_measures(r["clip"])
            dn = reccfg["denoise"]
            noise = (measure_noise(r["proxy"], st.in_point, st.length, dn["noise_frames"])
                     if dn["enabled"] and tm and tm.get("luma_mean") is not None
                     and tm["luma_mean"] <= dn["luma_mean_max"] else None)
            rec = recovery_plan(tm, reccfg, sw, float(r["media"].frame_rate or cfg["output"]["fps"]), noise)
            trf = detect(r["src"], st.v_in, st.v_len, rec["stabilise"], work / "vidstab") if rec["stabilise"] else None
            if rec["stabilise"] and trf is None:
                rec["why"].append("vidstabdetect failed: rendered without stabilisation")
                rec["stabilise"]["applied"] = False
            if rec["stabilise"] and trf is not None:  # the border measured exactly, not inferred
                border_guard(rec, r["src"], trf, st.v_in, st.v_len,
                             (0, crop[1], sw, crop[3]) if seg.crop_x else tuple(crop), reccfg["stabilise"],
                             load_settings("qa").get("pq16_stabilised"))
            seg.restore = source_chain(rec, trf)
            shake_guard(ep, i, info[i]["role"], seg, tm, rec, reccfg)
            if rec["sharpen"]:
                g["cas"] = seg.grade["cas"] = rec["sharpen"]["cas"]  # seg.grade may be a copy (exposure bridge)
            up = upscale_plan(crop[2], pic_w, reccfg["upscale"]) if "upscale" in reccfg else None
            if up is not None:  # a low-resolution source is enlarged, sharpened, zoomed less
                rec["upscale"] = up
                rec["why"].append(up["why"])
                g["cas"] = seg.grade["cas"] = max(g.get("cas") or 0.0, up["cas"])
                capped = cap_zoom(seg.zoom, up["zoom_cap"])
                if capped is not None:
                    up["zoom_capped"] = capped
                    rec["why"].append(f"zoom tools {capped['from']} -> {capped['to']} (max upscale)")
        if pl.overview_h:
            seg.divider_px = max(2, int(round(fcfg["split_divider_share"] * min(W, H) / 2)) * 2)
            seg.divider_color = "0x" + style.brand["primary_color"].lstrip("#")
        if o.core:
            seg.pieces = with_handles(o.core, st.pre, st.post)
            seg.v_out = round(st.pre + L + st.post, 3)
            if seg.has_audio and not (audio and audio.source_audio and audio.source_audio != "original"):
                seg.a_pieces = with_handles(o.core, st.a_pre, st.a_post)
                seg.a_out = round(st.a_pre + L + st.a_post, 3)
        sp_row = None
        if i in speakers and seg.has_audio:  # the speaker's own sound, cleaned and levelled
            seg.speech, sp_row = speech_level(r["src"], st.a_in, st.a_len, speech_cfg)
        elif tactile[i] and tactile[i]["keep"] and seg.has_audio:  # the product's own sound, at its level
            seg.speech = {"filter": "anull", "gain_db": tactile[i]["gain_db"]}
        segs.append(seg)
        r.update({"out_start": round(t, 3), "out_end": round(t + L, 3), "render_in": st.in_point,
                  "render_out": st.out_point,
                  "render": {"measure": m.summary(labels_cfg["static_max"]), "source_speech": sp_row,
                             "clip_sound": ("muted" if muted[i] else "tactile" if tactile[i] else "kept"
                                            if osnd and osnd["mode"] == "mute" else "original")
                             if r["has_audio"] else "none",
                             "tactile": tactile[i],
                             "full_bleed_retained": round(retained[i], 4),
                             "framing": {**pl.as_dict(), "backdrop_floor": floor or None},
                             "window": win.as_dict(), "crop_px": list(win.pixels(sw, sh)),
                             "background_px": list(bg) if bg else None, "grade": g, "static": static,
                             "focus": [round(v, 3) for v in focus[i]], "treatments": o.applied,
                             "retimed": bool(o.core), "source_used_sec": round(o.consumed, 3),
                             "handles": {"video": [st.pre, st.post], "audio": [st.a_pre, st.a_post]},
                             "dark_lead_shift_sec": r["dark_lead_shift"], "closeup": closeups.get(i),
                             "recovery": rec,
                             # the headline zone a feature callout keeps clear of
                             "headline_box_px": [round(v) for v in headline_box(
                                 r["slot"].on_screen_text, headline_spec(style, ep.slots[i]), style, (W, H),
                                 brief.product_name, tsafe)] if r["slot"].on_screen_text else None}})
        t += L
    joins = [Join(b.kind, b.d, b.audio_d) for b in bounds]
    total = round(t, 3)

    # end card inside the closing slot (modular kit)
    work.mkdir(parents=True, exist_ok=True)
    fps = cfg["output"]["fps"]
    track = None
    if audio and audio.source_audio and audio.source_audio != "original":
        track = storage.abspath(audio.source_audio)
    ec = style.end
    last = info[-1]
    end_card = None
    ec_info = None
    logo = _logo_of(db, brief, kit)
    cta_text = ec.get("cta_text") or brief.cta_text
    if ec["enabled"] and last["role"] == "closing":
        sec = round(min(ec["sec"], segs[-1].length - ec["min_clip_sec"]), 3)
        from app.p5_render.style import snap_card

        sec, ec_snap = snap_card(total, sec, last["out_start"], ec, beats,  # the card starts on a bar
                                 [float(x) for x in beat_grid.get("downbeats") or []])
        if sec >= 0.6:
            start = round(total - sec, 3)
            media_img = None
            needs_frame = ec["components"].get("media") or any(  # a crisp closing frame in the background
                ly["type"] == "frame" for ly in load_settings("end_cards").get("backgrounds")[ec["background"]].get(
                    "layers", []))
            if needs_frame:
                st_last = times[-1]
                fpath = grab_frame(last["src"], st_last.in_point + (start - last["out_start"]),
                                   work / "end_card_frame.png", info[-1]["render"]["grade"])
                media_img = Image.open(fpath).convert("RGB") if fpath else None
            photo = _photo_of(db, brief, ec.get("background_media_id"))
            bg_img = Image.open(photo).convert("RGB") if photo else None
            plats, plats_src = platforms_of(ec, cta_text, load_settings("end_cards"),
                                             " ".join(filter(None, [brief.purpose, brief.target_audience])))
            tag, tag_cut = first_statements(ec.get("tagline"),
                                            load_settings("end_cards").get("limits")["tagline_max_statements"])
            offers, offer_trace = [], []
            if ec["components"].get("offer"):  # offer chips from the verified project facts
                offers, offer_trace = offer_chips(getattr(db.get(Project, brief.project_id), "facts", None),
                                                  load_settings("end_cards").get("offer_chips"), style.language)
            copy = Copy(brief.product_name, brief.brand_name, cta_text, tag, plats, offers,
                        short=ec.get("short_name") or brief.brand_name)  # brand kit short name, else brand
            anchor = last["render"]["window"]["x0"] + last["render"]["window"]["w"] / 2
            card = render_end_card(ec, style.brand, (W, H), style.safe, copy, logo, media_img, bg_img, start, sec, fps,
                                   work / "end_card", media_anchor=anchor,
                                   beat_points=[(float(x), "downbeat") for x in beat_grid.get("downbeats") or []]
                                   + [(float(x["t"]), str(x.get("kind") or "accent"))
                                      for x in beat_grid.get("accents") or []])
            end_card = EndCard(start=start, sec=sec, content=card.seq, mode=card.mode,
                               blur_sigma=rcfg["bg_blur_share"] * min(W, H) * 1.4, darken=card.darken,
                               fade_sec=card.bg_sec, bg_png=card.bg_png, reward=card.reward)
            ec_info = {"start": start, "sec": sec, "beat_snap": ec_snap, **card.info, "product": brief.product_name,
                       "tagline_cut": ({"from": ec.get("tagline"), "to": tag, "why": "one value statement (PQ-10)"}
                                       if tag_cut else None),
                       "cta_source": "brand_kit" if ec.get("cta_text") else "brief", "platforms_source": plats_src,
                       "offer_facts": offer_trace,
                       "sec_check": ({"min": ec["sec_min"], "met": sec >= ec["sec_min"] - 1e-6,
                                      "closing_slot_sec": round(segs[-1].length, 3),
                                      "why": None if sec >= ec["sec_min"] - 1e-6 else
                                      f"closing slot {segs[-1].length:.2f} s leaves {sec:.2f} s after "
                                      f"{ec['min_clip_sec']} s of the shot; needs "
                                      f"{ec['sec_min'] + ec['min_clip_sec']:.2f} s"}
                                     if ec.get("sec_min") else None)}
            ec_info["style_choice"] = ({**ec_choice, "drawn": ec["variant"]} if ec_choice else None)
            ec_info["claim_check"] = end_card_claims(db, brief, {**(card.info.get("copy") or {}),  # R9-EC
                                                                 "cta_source": ec_info["cta_source"]})
            if card.mode == "reward":  # PQ-10: zoom until the closing picture area fills the canvas
                lp = places[-1]
                ftop, fh_ = lp.fg if lp.fg else (0, H)
                z0 = H / fh_ if fh_ < H else 1.0 + (card.reward or {}).get("fill_extra", 0.1)
                act = action_of(len(info) - 1, emph_cfg if emph_cfg.get("smooth_steps") else
                                {"smooth_steps": 3, "centroid_window_sec": 0.5})
                lw = lp.window
                xc = min(max((act["centroid"][0] - lw.x0) / lw.w, 0.0), 1.0)
                yc = (ftop + fh_ / 2) / H

                def at(c: float) -> float:
                    return min(max((c * z0 - 0.5) / (z0 - 1), 0.0), 1.0) if z0 > 1.0 else 0.5
                end_card.reward_zoom, end_card.reward_center = round(z0, 4), (round(at(xc), 4), round(at(yc), 4))
                ec_info["reward"] = {**(card.reward or {}), "zoom_fill": round(z0, 4),
                                     "center": list(end_card.reward_center), "action": act,
                                     "frozen_at": start}
    # headlines (on-screen text) in the resolved text style; the CTA lives on the end card, or on the closing slot
    # if there is none
    texts, text_windows, slams, text_starts = [], [], [], []
    cta_layer_at: float | None = None
    band_min = int(fcfg["formats"][ar]["band_min_share"] * H) if per_slot else 0
    rt = load_settings("text_styles").get("reading_time")
    pc = load_settings("text_styles").get("panel_clearance")
    sel = load_settings("selection")
    panels = [pc["enabled"] and ui_panel_slot(r["clip"], m, sel) for r, m in zip(info, stats, strict=True)]
    tcfg_ = load_settings("text_styles")
    oq = tcfg_.get("opaque_reading") if "opaque_reading" in tcfg_.items else {"enabled": False}
    min_win = tcfg_.get("opaque_reading")["min_window_sec"]  # no text in a window shorter than this
    cta_last = bool(info[-1]["role"] == "closing" and end_card is None and cta_text)
    ameta = (plan.plan_meta or {}).get("audio", {}) or {}
    vo_words = ((ameta.get("subtitles") or {}).get("words") or []) if ameta.get("subtitle_source") == "voiceover" \
        else []
    chips = (plan.plan_meta or {}).get("text_chips") or {}  # step/reason numbers per slot id, set by planning
    gap_min = load_settings("qa").get("pq13_picture")["min_headline_gap_sec"]  # carry stops before the next headline
    for i, r in enumerate(info):
        pfg = places[i].fg
        band = (int(tsafe["top"] * H), pfg[0]) if pfg else None
        if per_slot and band and band[1] - band[0] < band_min:
            band = None  # thin band: the headline sits over the picture with its over-footage background
        txt = r["slot"].on_screen_text
        cta_here = i == len(info) - 1 and r["role"] == "closing" and end_card is None and cta_text
        lone = (str(chips.get(str(r["slot_id"])) or "") or None) if tsys and tsys.get("chips") and not txt \
            and not cta_here else None  # a step slot without its headline keeps its number chip
        if not txt and not cta_here and not lone:
            continue
        start, end = r["out_start"], r["out_end"]
        if i > 0 and joins[i - 1].d > 0:
            start += joins[i - 1].d / 2
        if i < len(joins) and joins[i].d > 0:
            end -= joins[i].d / 2
        if end_card is not None and i == len(info) - 1:
            end = min(end, end_card.start)
        if end - start < min_win:
            continue
        if lone:  # the chip alone, placed as next to the nearest step headline, same style and entry
            ref = next((info[k]["slot"].on_screen_text for k in sorted(range(len(info)), key=lambda k: abs(k - i))
                        if info[k]["slot"].on_screen_text and chips.get(str(info[k]["slot_id"]))), None) or lone
            spec = {**text_style_spec(tsys["style"]), "lang": style.language, "keep_case": style.keep_case}
            if tsys["entry"] != "style":
                spec = {**spec, "animation": {**spec["animation"], "in": tsys["entry"]}}
            if tsys.get("exit_before_cut_sec"):
                end = round(max(start + min_win, end - tsys["exit_before_cut_sec"]), 3)
            mt = zone[0] if zone else None
            seq, tinfo = text_layer(ref, spec, style.brand, (W, H), tsafe, band, band is None, brief.product_name,
                                    round(start, 3), round(end, 3), False, fps, work / f"chip_{i}", f"chip_{i}",
                                    picture_top=pfg[0] if pfg else 0, floor_y=0, min_top=mt, chip=lone,
                                    chip_only=True)
            texts.append(seq)
            # not a headline: no text_layer (PQ-13 headline gaps, text coverage and captions ignore it)
            r["render"]["chip_layer"] = {"chip": tinfo["chip"], "placed_as_next_to": ref, "from": round(start, 3),
                                         "to": round(end, 3), "layer": tinfo["layer"],
                                         "why": "numbered step slot without a headline"}
            continue
        spec_i = text_spec_of(style.text, outs[i].headline or ({"style": tsys["style"], "entry": tsys["entry"]}
                                                            if tsys else None), style.language, style.keep_case)
        # PQ-3: the entry frames before the text is fully shown do not count as reading time
        lead_i = entry_sec(spec_i, txt, fps, i == 0, tcfg_) if txt and oq["enabled"] else 0.0
        exit_i = exit_sec_of(spec_i, tsys, oq["enabled"])
        on_word, carry = None, None
        if txt and tsys and tsys.get("on_word", {}).get("enabled") and vo_words and i > 0:
            # The text starts on its spoken keyword; the hook keeps frame 0 (PQ-3). It may enter up to
            # max_lead_sec before the word and carry across the next cut into a slot without its own text, with
            # the same picture area and not a UI panel. A carry ends min_headline_gap_sec before the next
            # headline and never runs past the end card.
            ow = spoken_word(txt, vo_words, start, end, tsys["on_word"])
            need_ = reading_sec(txt, rt) + lead_i + exit_i  # what the hold must give after the exit trim
            j = i + 1
            if tsys["on_word"].get("carry_cut") and j < len(info) and not info[j]["slot"].on_screen_text \
                    and not (j == len(info) - 1 and info[j]["role"] == "closing" and end_card is None and cta_text) \
                    and not (pc["no_hold_into_ui_panel"] and panels[j]) \
                    and (places[j].mode, places[j].fg) == (places[i].mode, places[i].fg):
                c_end = info[j]["out_end"] - (joins[j].d / 2 if j < len(joins) and joins[j].d > 0 else 0)
                if end_card is not None:
                    c_end = min(c_end, end_card.start)
                if j + 1 < len(info) and info[j + 1]["slot"].on_screen_text:
                    c_end = min(c_end, info[j + 1]["out_start"] - gap_min)
                carry = {"index": j, "end": round(c_end, 3)} if c_end > end + 1e-6 else None
            room = carry["end"] if carry else end
            if ow is None:
                on_word = {"matched": False, "why": "no spoken word of the text in this slot: starts on the cut"}
            else:
                at, why_ = on_word_start(ow["start"], start, room, need_, tsys["on_word"])
                if at is None:
                    on_word = {**ow, "matched": True, "moved": False, "why": why_, "room_end": round(room, 3)}
                    carry = None
                else:
                    on_word = {**ow, "matched": True, "moved": True, "from": round(start, 3), "at": at, "why": why_,
                               "lead_sec": round(ow["start"] - at, 3),
                               "carried_into": carry["index"] if carry and at + need_ > end else None}
                    start = max(start, at)
                    if not (carry and at + need_ + tsys["on_word"]["min_hold_sec"] > end):
                        carry = None
        if txt:  # reading time: a short headline holds into the next text-less slot of its sequence
            j = i + 1
            nxt = None
            if j < len(info):
                q = info[j]
                why = ("next slot starts a new sequence" if q["slot"].sequence_id != r["slot"].sequence_id else
                       "next slot has its own text" if q["slot"].on_screen_text or (
                           j == len(info) - 1 and q["role"] == "closing" and end_card is None and cta_text) else
                       "next slot is a UI or text panel (ui_panel: observed product_part "
                       f"'{(q['clip'].tags or {}).get('product_part')}')"
                       if pc["no_hold_into_ui_panel"] and panels[j] else
                       "next slot has a different picture area" if (places[j].mode, places[j].fg) != (
                           places[i].mode, places[i].fg) else None)
                nxt = {"index": j, "why_not": why} if why else {
                    "index": j, "end": q["out_end"] - (joins[j].d / 2 if j < len(joins) and joins[j].d > 0 else 0)}
            if carry:  # the text timed to its word carries across the cut (sequence change allowed)
                nxt = carry
            spec, lead = spec_i, lead_i
            # the hold also covers the exit and fade the text loses at its end, so the trimmed text still shows its
            # full reading time; without this, a carried text would end a few hundredths of a second short
            end, hold = headline_hold(txt, start, end, nxt, end_card.start if end_card is not None else None, rt,
                                      lead + exit_i, float((tsys or {}).get("exit_before_cut_sec") or 0.0))
            if hold and hold["held"]:
                info[j]["render"]["text_held_from_slot"] = i
            fade, fade_why = (fade_tail(i, end, spec["animation"]["out_sec"] if spec["animation"].get("out") == "fade"
                                        else 0.0, info, panels_all, end_card.start if end_card is not None else None,
                                        total, cta_last, oq["tail_blockers"]) if oq["enabled"] else (None, None))
            tail_n = frames_of(fade, fps) if fade is not None else None
            if tsys and tsys.get("exit_before_cut_sec"):  # the text leaves before the next cut
                cut_end = end
                end = round(max(start + min_win, end - tsys["exit_before_cut_sec"] - (tail_n or 0) / fps), 3)
                exit_rec = {"cut": round(cut_end, 3), "gone_at": round(end + (tail_n or 0) / fps, 3)}
            else:
                exit_rec = None
            # top scrim over the picture: from the picture's top edge, never above the bar; with a measured
            # HUD (PQ-9) it starts under the HUD, and so does the headline zone
            bar_y = bar_box.y + bar_box.h if bar_box is not None and bar_box.position == "top" else 0
            scrim_at = ({"picture_top": None, "floor_y": max(bar_y, hpx[1])} if hpx else
                        {"picture_top": pfg[0] if pfg else 0, "floor_y": bar_y})
            mt = zone[0] if zone else None
            chip = str(chips.get(str(r["slot_id"])) or "") or None if tsys and tsys.get("chips") else None
            seq, tinfo = text_layer(txt, spec, style.brand, (W, H), tsafe, band, band is None,
                                    brief.product_name, round(start, 3), round(end, 3), i == 0, fps,
                                    work / f"text_{i}", f"text_{i}", **scrim_at, min_top=mt, tail_frames=tail_n,
                                    chip=chip)
            if per_slot and band is not None and not band[0] <= tinfo["block"][1] <= tinfo["block"][3] <= band[1]:
                # the headline did not fit the band: over the picture, with its background
                seq, tinfo = text_layer(txt, spec, style.brand, (W, H), tsafe, None, True,
                                        brief.product_name, round(start, 3), round(end, 3), i == 0, fps,
                                        work / f"text_{i}", f"text_{i}", **scrim_at, min_top=mt,
                                        tail_frames=tail_n, chip=chip)
            need = reading_sec(txt, rt)
            tinfo["opaque"].update(needed_sec=round(need, 3), met=tinfo["opaque"]["sec"] >= need - 1 / fps,
                                   fade_out_sec=round(tail_n / fps, 3) if tail_n is not None else None,
                                   fade_why=fade_why)
            if zone:
                tinfo["zone"] = {"text_safe_px": zone, "hud_px": hpx,
                                 "inside": zone[0] <= tinfo["block"][1] and tinfo["block"][3] <= zone[1]}
        else:
            seq, tinfo = cta_only_layer(cta_text, ec, style.brand, (W, H), tsafe, round(start, 3),
                                        round(end, 3), fps, work / f"cta_{i}")
        texts.append(seq)
        text_windows.append((start, max(end, seq.end)))
        if txt and i > 0:
            text_starts.append(round(start, 3))  # the text's first frame (on its spoken word)
        if txt and spec["animation"]["in"] in SLAM_IN and not (i == 0 and spec["animation"]["in"] in SIMPLE_IN):
            slams.append(round(start, 3))  # a headline lands with a slam/pop: the SFX layer's hit (PQ-11)
        elif not txt:  # the CTA-only layer: its button is the CTA hit
            cta_layer_at = round(start, 3)
        if txt:
            tinfo["hold"] = hold
            if tsys:
                tinfo["text_system"] = {"style": tsys["style"], "entry": tsys["entry"], "on_word": on_word,
                                        "exit": exit_rec, "chars": len(txt.replace("*", "")),
                                        "keyword_ok": len(txt.replace("*", "")) <= tsys["keyword_max_chars"]}
            if panels[i]:  # in its own slot the headline keeps clear of the panel's face (warning if not)
                reg = panel_region(stats[i].luma_map(), places[i].window, places[i].fg, H, pc)
                tinfo["panel"] = panel_clear(tinfo["block"], reg) if reg else {"face_px": None, "clear": True}
        r["render"]["text_layer"] = tinfo

    if audio and audio.lufs_target is not None:
        cfg["loudness"] = {**cfg["loudness"], "lufs_target": audio.lufs_target}
    spans = [(info[i]["out_start"], info[i]["out_end"]) for i in speakers if segs[i].speech]
    spans += [(info[i]["out_start"], info[i]["out_end"]) for i in range(len(info))  # tactile: own level, no ducking
              if i not in speakers and tactile[i] and tactile[i]["keep"] and segs[i].speech]
    spans.sort()
    job = RenderJob(segments=segs, out=out, workdir=work, cfg=cfg, joins=joins, layout=layout, speech_spans=spans,
                    fg=fg if layout == "stacked" else None, pillar=pillar, band_scrim=scrim,
                    bg_blur_sigma=rcfg["bg_blur_share"] * min(W, H) * 1.4, bg_darken=bg_darken, bg_look=bg_look,
                    texts=texts,
                    end_card=end_card, audio_track=track, fonts_dir=font_path("x").parent,
                    end_fade_sec=style["audio"]["end_fade_sec"], safe_bottom=float(tsafe["bottom"]))
    if layout_meta is not None and layout_meta["frame_png"]:  # PQ-9: designed bands up to the end card
        job.frame_png = work / "frame.png"
        job.frame_until = end_card.start if end_card is not None else total
        layout_meta["until"] = round(job.frame_until, 3)
    if audio is not None and audio.mode == "ai":  # licensed music/SFX, voiceover, subtitles
        from app.p4_planning.audio.service import items_of, music_for_render, require_license

        acfg = load_settings("audio")
        items = items_of(db, audio)
        for _, af in items:
            require_license(af)  # R9: never mix audio without a license record
        # music items play as prepared beds (cut, looped, faded, normalised, ducked under the voice)
        prep = music_for_render(db, plan, audio, work, end_card.start if end_card is not None else None)
        for it, af in items:
            src = prep["beds"].get(it.audio_item_id, storage.abspath(af.file_path))
            job.extra_audio.append((src, it.start_time, it.end_time, it.level_db or 0.0))
        if any(af.type == "music" for _, af in items):
            job.original_db = style["audio"]["original_under_music_db"]
        if prep["original_duck"]:
            job.duck_expr = prep["original_duck"]  # the clip sound dips only while the voice speaks
        elif any(af.type == "voiceover" for _, af in items):
            job.duck_db = acfg.get("original_under_voice_db")  # fallback: static level for the whole video
        prep["report"]["original_ducking"] = ("envelope" if job.duck_expr else
                                              "static" if job.duck_db is not None else None)
        sub_src = (plan.plan_meta or {}).get("audio", {}).get("subtitle_source")
        sub = (plan.plan_meta or {}).get("audio", {}).get("subtitles", {}) or {}
        cues = sub.get("cues") or []
        vcap = load_settings("text_styles").get("voice_captions") if "voice_captions" in load_settings(
            "text_styles").items else {"enabled": False}
        if sub_src == "voiceover" and cues:  # no caption under a headline or over the end card
            from app.p4_planning.audio.service import burned_captions

            cta_last = bool(info[-1]["role"] == "closing" and end_card is None and cta_text)  # CTA-only layer
            hide = caption_windows(info, text_windows, cta_last)  # drawn layers, reading-time holds included
            cues, prep["report"]["captions"] = burned_captions(plan, hide,
                                                               end_card.start if end_card is not None else None)
            if tsys and tsys.get("captions") == "none":  # captions all-or-none; none burned here
                prep["report"]["captions"]["burned"] = "none: keyword text and chips only, the full captions in the " \
                                                       "sidecar (text_system.captions)"
                prep["report"]["captions"]["mode"] = "sidecar"  # written next to the video (render_plan)
                cues = []
            elif vcap["enabled"] and sub.get("words"):  # large phrase captions, the spoken word lit
                rule = acfg.get("subtitles_burn")
                job.subtitles, look = voice_captions(
                    [Word(t, s, e) for t, s, e in sub["words"]], hide if rule["skip_headline_slots"] else [],
                    end_card.start if end_card is not None and rule["until_end_card"] else None, (W, H),
                    tuple(zone) if zone else (int(tsafe["top"] * H), int((1 - tsafe["bottom"]) * H)),
                    int(tsafe["side"] * W), style.brand, vcap, work / "subtitles.ass")
                prep["report"]["captions"]["look"] = look
        work.mkdir(parents=True, exist_ok=True)
        (work / "audio_mix.json").write_text(json.dumps(prep["report"], default=str), encoding="utf-8")
        if sub_src == "voiceover" and cues and job.subtitles is None:
            job.subtitles = canvas_subtitles(cues, (W, H), job.safe_bottom, work / "subtitles.ass")
    edit_meta = apply_video_edit(job, ep, outs, info, end_card, beats, beats_src, bounds, style, fg, ecfg, work,
                                 bar_box, tsafe)
    edit_meta["backdrop"] = backdrop
    edit_meta["closeups"] = cu_meta  # PQ-12 (R8)
    edit_meta["emphasis"] = emphasis  # PQ-6 (the audio SFX layer reads t; also an impact in timeline_events)
    edit_meta["action_peaks"] = action_peaks  # R8: every action punch-in with its measured peak
    edit_meta["tactile_events"] = tactile_events  # R8: every tactile sound moment with its cue and peak
    if end_card is not None:  # a peak under the end card is not visible
        motion_peaks = [m_ for m_ in motion_peaks if m_["t"] < end_card.start - 1e-6]
    edit_meta["motion_peaks"] = motion_peaks  # R8: the visible moments given to the audio SFX layer
    edit_meta["tactile_events_dropped"] = tactile_dropped  # R8: a tactile slot that keeps its own sound
    edit_meta["beats"]["times"] = [round(b, 3) for b in beats]
    edit_meta["speed_ramps"] = ramp_trace  # R8: every cut into a climax, ramped or why not
    edit_meta["beats"].update(beat_grid)  # downbeats, accents, bpm (recorded, not used), ... for PQ-7
    # PQ-11: the SFX layer's accent moments next to the boundaries, impacts and freezes
    pev = (ecfg.get("profiles").get(ep.profile) or {}).get("events") or {}
    pk = set(pev.get("kinds", []))
    if "text_pop" in pk:  # each text or chip entry is a pop on its first frame, not a slam
        extra = [{"t": t, "kind": "text_pop"} for t in text_starts]
    else:
        extra = [{"t": t, "kind": "headline_slam"} for t in slams]
    tslots = {e["slot"] for e in tactile_events}  # a tactile slot sounds its action, not a second punch
    extra += [{"t": a["t"], "kind": "action_punch"} for a in action_peaks if a["slot"] not in tslots]
    extra += [{"t": e["t"], "kind": e["kind"]} for e in tactile_events]
    extra += [{"t": m_["t"], "kind": "motion_peak", "slot": m_["slot"]} for m_ in motion_peaks]
    evs = edit_meta["timeline_events"]
    if action_peaks:  # the punch-in on an action peak is one sound (action_punch)
        evs = [e for e in evs if not (e["kind"] == "punch_in" and any(abs(e["t"] - a["t"]) <= 1.5 / fps
                                                                      for a in action_peaks))]
    if "cold_open" in pk:  # a whoosh on frame 0 opens the ad
        extra.append({"t": 0.0, "kind": "cold_open"})
    if emphasis and emphasis.get("t") is not None:  # the emphasis impact is the climax accent (one sound)
        evs = [e for e in evs if not (e["kind"] == "impact" and abs(e["t"] - emphasis["t"]) < 1e-3)]
        extra.append({"t": emphasis["t"], "kind": "climax_accent"})
    if end_card is not None and ec_info and ec_info.get("cta_appear_sec") is not None:
        extra.append({"t": round(end_card.start + ec_info["cta_appear_sec"], 3), "kind": "cta_button"})
    elif cta_layer_at is not None:
        extra.append({"t": cta_layer_at, "kind": "cta_button"})
    edit_meta["timeline_events"] = sorted(evs + extra, key=lambda e: (e["t"], e["kind"]))
    if audio is not None and audio.mode == "ai":  # code-decided SFX on the edit's events (R9 licensed)
        from app.p4_planning.audio.sfx import sfx_for_render

        sfx = sfx_for_render(db, plan, edit_meta["timeline_events"], end_card.start if end_card is not None else None,
                             job.total, work)
        job.extra_audio += sfx["items"]
        prep["report"]["sfx_layer"] = sfx["report"]
        (work / "audio_mix.json").write_text(json.dumps(prep["report"], default=str), encoding="utf-8")
    job_meta = {"style": style.as_dict(), "overrides": overrides or {}, "layout": layout, "edit": edit_meta,
                "edit_events": edit_meta["timeline_events"],  # the SFX layer reads these hit points
                "foreground": list(fg) if fg else None,
                "framing": {"per_slot": per_slot, "modes": [p.mode for p in places], "plan_layout": layout_why},
                "foreground_aspect": fa,
                "boundaries": [b.as_dict() for b in bounds], "end_card": ec_info, "frame_layout": layout_meta,
                "footage": footage,
                "original_sound_db": job.original_db if job.duck_db is None else job.duck_db,
                "original_sound": ({**osnd, "muted_slots": [i for i, x in enumerate(muted) if x]} if osnd else None),
                "source_speech": {"windows": speech, "slots": speakers, "level_spans": [list(x) for x in spans]}
                if speech else None}
    for r in info:
        r["job"] = job_meta
    return job, info


def footage_kind(content_types: list[str] | None, cfg: dict | None) -> dict:
    """Classify the footage as CG / screen capture or camera, from the brief's content types (edit_tools footage_kind).

    For CG the palette is art direction, so white-balance and exposure matching are off and QA PQ-15 does not judge
    the cast."""
    types = sorted(set(content_types or []))
    if cfg is None:
        return {"kind": "camera", "content_types": types, "why": "footage_kind not configured"}
    cg = cfg["cg_content_types"]
    if types and all(t in cg for t in types):
        return {"kind": "cg", "content_types": types, "matching": "off",
                "why": "CG/screen-capture footage: palette is art direction",
                "rule": f"every brief content type is one of {cg}", "source": "design decision"}
    return {"kind": "camera", "content_types": types, "matching": "on",
            "why": "camera-captured footage" + ("" if types else " (no content types in the brief)"),
            "rule": f"not every brief content type is one of {cg}"}


def callout_place(s, r: dict, tool: str, start: float, end: float, in_slot: int, drawn: int, rad: float,
                  fps: float, pillar: tuple[int, int] | None, canvas: tuple[int, int], acfg: dict
                  ) -> tuple[str | None, dict]:
    """Place a feature callout of slot `r` (its SlotOut `s`) on the measured subject, or say why it is not drawn.

    The anchor is the analysis' measured motion centre at the shown moment; a position is never guessed. Budgets
    apply per slot and per video, no callout is drawn while a zoom moves the picture (it would drift), and the ring
    stays off the headline zone. Returns (reason or None, anchor trace with canvas_px)."""
    W, H = canvas
    anchor: dict = {"start": round(start, 3), "end": round(end, 3)}
    L = r["out_end"] - r["out_start"]
    a, b = start - r["out_start"], end - r["out_start"]
    if end - start < 0.3:
        return "too short after the first-frame guard", anchor
    if in_slot >= acfg["max_per_slot"]:
        return f"budget: {acfg['max_per_slot']} per slot", anchor
    if drawn >= acfg["max_per_video"]:
        return f"budget: {acfg['max_per_video']} per video", anchor
    if s.kb or any(m <= b for m, _, _ in s.punches) or any(z > 0 and h0 < b and a < h1 for h0, h1, z in s.holds):
        return "a zoom (Ken Burns, punch-in or freeze zoom) moves the picture under the callout", anchor
    t0, t1 = float(r["clip"].start_time), float(r["render_in"])
    span = (t1 + source_time(s.core, a), t1 + source_time(s.core, b))
    if tool == "freeze":  # one held frame
        span = (span[0], span[0] + 1.0 / fps)
    anc, why = callout_anchor((r["clip"].analysis_meta or {}).get("measures"), t0, span, acfg)
    if anc is None:
        return why, anchor
    anchor.update({"measured": anc, "source": "analysis action_centroid (CLIP.analysis_meta.measures)"})
    pos = anchor_on_canvas((anc["x"], anc["y"]), r["render"].get("framing") or {}, pillar, a / max(L, 1e-9),
                           (W, H))
    if pos is None:
        return "the measured subject is outside the slot's crop", anchor
    hb = r["render"].get("headline_box_px")
    if hb and pos[0] + rad > hb[0] and pos[0] - rad < hb[2] and pos[1] + rad > hb[1] and pos[1] - rad < hb[3]:
        return "the measured subject is under the headline", anchor
    anchor["canvas_px"] = [round(pos[0]), round(pos[1])]
    return None, anchor


def apply_video_edit(job: RenderJob, ep, outs: list, info: list[dict], end_card, beats: list[float], beats_src: str,
                     bounds: list, style, fg: tuple[int, int] | None, ecfg, work: Path, bar_box=None,
                     tsafe: dict | None = None) -> dict:
    """Apply video-level effects on the joined timeline, callouts and the progress bar.

    Returns the edit trace for the report (R8)."""
    o = job.cfg["output"]
    W, H, fps = o["width"], o["height"], o["fps"]
    rc = ecfg.get("render")
    tsafe = tsafe or style.safe
    until = end_card.start if end_card is not None else job.total
    hits = [h for s in outs for h in s.hits if h.t < until]
    flashes = [(t, rc["freeze_flash"] if a < 0 else a, rc["flash_sec"]) for s in outs for t, a, _ in s.flashes
               if t < until]
    pulses = []
    if "beat_pulse" in ep.video and beats:
        p = ep.video["beat_pulse"].params
        spans = [(r["out_start"], r["out_end"]) for r in info if r["role"] in rc["beat_pulse_roles"]]
        pulses = [x for x in beat_pulses(beats, p, until, rc) if any(a <= x[0] < b for a, b in spans)]
        pulses = pulses[: rc["beat_pulse_max"]]  # pulses only inside the climax
        if p["flash"] > 0:
            flashes += [(t, p["flash"], rc["flash_sec"]) for t, _, _ in pulses]
    times = [r["out_end"] for r in info[:-1]]
    windows = boundary_windows(ep, times, [(b.kind, b.d) for b in bounds], rc)
    flashes += [f for f in boundary_flashes(ep, times) if f[0] < until]  # flash cuts
    # no flash on the hook or the closing slot, at most flash_max_count per video
    quiet = [(r["out_start"], r["out_end"]) for r in info if r["role"] in rc.get("flash_quiet_roles", [])]
    flashes, flash_dropped = pick_flashes(flash_list(hits, flashes, rc["flash_sec"]), quiet,
                                          rc.get("flash_max_count"))
    fx_hits = [replace(h, flash=0.0) for h in hits]  # the impact keeps its shake; its flash is in `flashes`
    job.post_filters = video_filters(ep, ecfg.get("looks"), W, H, fx_hits, flashes, pulses, windows, rc)
    calls = []
    acfg = ecfg.get("callout_anchor") if "callout_anchor" in ecfg.items else {"enabled": False}
    drawn = 0

    def drop(where: str, tool: str, reason: str) -> None:
        ep.dropped.append({"where": where, "tool": tool, "source": "render", "reason": reason})
        if tool == "callout" and ep.accents:
            kept = ep.accents.get("kept") or []
            gone = [x for x in kept if x["tool"] == "callout" and x["where"] == where]
            ep.accents["kept"] = [x for x in kept if x not in gone]
            ep.accents["used"] = ep.accents.get("used", 0) - len(gone)

    for i, (s, r) in enumerate(zip(outs, info, strict=True)):
        fx, fy = r["render"]["focus"]
        fr = r["render"].get("framing") or {}
        if fr.get("overview_px"):  # split: the focus is in the close-up below the overview
            focus_c = (fx * W, fr["overview_px"] + fy * (H - fr["overview_px"]))
        elif fr.get("foreground_px"):
            focus_c = (fx * W, fr["foreground_px"][0] + fy * fr["foreground_px"][1])
        elif job.pillar:  # the picture is the centred full-height pillar
            focus_c = (job.pillar[0] + fx * job.pillar[1], fy * H)
        else:
            focus_c = (fx * W, fy * H)
        in_slot = 0
        for k, c in enumerate(s.callouts):
            start, end = round(c["start"], 3), round(min(c["end"], r["out_end"], until), 3)
            where, tool = f"slot {i + 1} ({r['role']})", c.get("tool", "callout")
            center, label, anchor = focus_c, c["label"], None
            rad = rc["callout_ring_share"] * min(W, H) / 2
            if acfg["enabled"] and c["draw_shape"]:
                start = max(start, acfg["min_start_sec"])  # the first frames stay clean
                why, anchor = callout_place(s, r, tool, start, end, in_slot, drawn, rad, fps, job.pillar,
                                            (W, H), acfg)
                if why:
                    drop(where, tool, f"feature callout not drawn: {why}")
                    continue
                center = tuple(anchor["canvas_px"])
                if label and len(label.split()) > acfg["max_label_words"]:
                    anchor["label_dropped"] = f"'{label}' has more than {acfg['max_label_words']} words"
                    label = ""
            elif end - start < 0.3:
                continue
            if c["draw_shape"] and not ring_inside(center, rad, (W, H), tsafe):
                # the marked spot is under the app UI (caption/CTA band, header) or the bar: a ring there would be
                # covered, so the callout is not drawn; a freeze keeps its hold
                drop(where, tool, f"callout under the app UI: ring at ({int(center[0])}, {int(center[1])}) "
                                  f"r {int(rad)} is outside the content safe zone")
                continue
            seq, cinfo = callout_layer(c["shape"] if c["draw_shape"] else "none", center, label, style.brand,
                                       (W, H), tsafe, rc, start, end, fps, work / f"callout_{i}_{k}",
                                       f"callout_{i}_{k}")
            job.overlays.append(seq)
            calls.append({"slot": i + 1, **cinfo, **({"anchor": anchor} if anchor else {})})
            if c["draw_shape"]:
                in_slot, drawn = in_slot + 1, drawn + 1
    bar = None
    if "progress_bar" in ep.video:
        p = ep.video["progress_bar"].params
        color = style.brand["primary_color"] if p["color"] == "brand_primary" else "#FFFFFF"
        if bar_box is None:  # build_job passes the box; other callers get the default anchor
            bar_box = progress_bar_box(W, H, "default", p["position"], style.safe, ecfg.get("progress_bar_layout"))
        job.progress_bar = progress_bar_filter(bar_box, color, ecfg.get("progress_bar_layout"), until, fps)
        bar = {**p, "position": bar_box.position, "until": round(until, 3), "anchor": bar_box.anchor,
               "box_px": bar_box.as_list()}
    return {**ep.as_dict(), "beats": {"source": beats_src, "count": len(beats)},
            "timeline_events": edit_events(ep, info, bounds, outs, until, tuple(
                (ecfg.get("profiles").get(ep.profile) or {}).get("events", {}).get("kinds", [])), calls, fps),
            "events": {"hits": [h.__dict__ for h in hits], "flashes": flashes, "flashes_dropped": flash_dropped,
                       "flash_style": rc.get("flash_style", "white"), "pulses": pulses,
                       "transition_fx": [w.__dict__ for w in windows]},
            "callouts": calls, "progress_bar": bar, "content_safe": tsafe, "video_filters": job.post_filters}


def canvas_subtitles(cues: list[dict], canvas: tuple[int, int], safe_bottom: float, dst: Path) -> Path:
    """ASS written for this output canvas: no stretching in 4:5/16:9, cues above the bottom safe zone."""
    from app.p4_planning.audio.subtitles import cues_from, to_ass

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(to_ass(cues_from(cues), canvas[0], canvas[1], load_settings("audio").get("subtitles"),
                          safe_bottom), encoding="utf-8")
    return dst


def voice_captions(words: list, hide: list[tuple[float, float]], until: float | None, canvas: tuple[int, int],
                   zone: tuple[int, int], side_px: int, brand: dict, cfg: dict, dst: Path) -> tuple[Path, dict]:
    """Write voiceover captions (text_styles voice_captions): phrases of the spoken words, the current word lit.

    The phrases sit in the text zone. Returns the ASS file and the look record for the edit report."""
    cols = {k: rgba(v, 1.0, brand)[:3] for k, v in cfg["colors"].items()}
    script, rec = caption_ass(phrases(words, hide, until, cfg), canvas, zone, cfg, cols, side_px)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(script, encoding="utf-8")
    return dst, rec


def burn_original_subtitles(db: Session, plan: Plan, video: Path, job: RenderJob) -> dict:
    """Subtitles from the original sound: transcribe the rendered audio with word timestamps (output timeline,
    so no time mapping is needed), drop non-speech segments, then burn the cues in a second pass."""
    from app.p2_preprocess.analyzers import transcribe_words
    from app.p4_planning.audio.service import _audio_plan, write_subtitles
    from app.p4_planning.audio.subtitles import Word, keep_speech

    acfg = load_settings("audio")
    wav = video.parent / "work" / "audio.wav"
    media_io.extract_audio_wav(video, wav, 16000)
    segs = keep_speech(transcribe_words(wav, load_settings("preprocess").get("transcript")),
                       acfg.get("transcript_filter"))
    words = [Word(w["text"], w["start"], w["end"]) for sg in segs for w in sg["words"]]
    a = _audio_plan(db, plan)
    cues = write_subtitles(db, plan, a, words, "original")
    if not cues:
        return {"source": "original", "cues": 0}
    tmp = video.with_name("video_sub.mp4")
    o = job.cfg["output"]
    ass = canvas_subtitles(cues, (o["width"], o["height"]), job.safe_bottom, job.workdir / "subtitles.ass")
    from app.p5_render.ffmpeg import _ff_path
    fdir = f":fontsdir='{_ff_path(job.fonts_dir)}'" if job.fonts_dir else ""
    run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vf", f"subtitles='{_ff_path(ass)}'{fdir}",
         "-c:v", o["vcodec"], "-preset", o["preset"], "-crf", str(o["crf"]), "-pix_fmt", o["pix_fmt"],
         "-c:a", "copy", "-movflags", "+faststart", str(tmp)])
    tmp.replace(video)
    return {"source": "original", "cues": len(cues)}


def in_point_basis(slot_id: int, in_point: float, auto_in: float, feat: str | None, anchors: dict,
                   change_log: list[dict], closing_fit: dict | None, still: dict | None) -> dict:
    """Explain why a slot's source window starts where it does (R8).

    In order: the user's trim (UC11) when the change log trims this slot to this in point; the evidence rule when
    it gives this in point; otherwise a move made by planning code (selection.window_in). That move is
    `closing_action` for the last closing slot (plan_meta.closing_fit), or `still_window` past a still opening,
    where `still` holds the stored still runs at the evidence and at the used in point. A code move is never
    reported as a user trim."""
    trims = [e for e in change_log if e.get("action") == "trim" and e.get("slot_id") == slot_id]
    if trims and abs(float((trims[-1].get("after") or [None])[0] or -1) - in_point) < 1e-3:
        return {"basis": "trimmed by the user (UC11, change log)", "at": trims[-1].get("at")}
    if abs(auto_in - in_point) <= 1e-3:
        return ({"basis": "evidence", "feature": feat, "at_sec": anchors[feat]} if feat else {"basis": "clip_start"})
    moved = {"evidence_in": round(auto_in, 3), "rule": "selection.json window_in"}
    if closing_fit is not None:
        return {"basis": "closing_action", **moved, "fit": closing_fit}
    if still is not None:
        return {"basis": "still_window", **moved, **still}
    return {"basis": "moved by planning code", **moved}


def _slot_report(db: Session, row: dict, goal: str, plan_meta: dict | None = None, last_closing: bool = False
                 ) -> dict:
    c: Clip = row["clip"]
    fcfg = load_settings("feature_scoring")
    meta = c.analysis_meta or {}
    roles_meta = meta.get("roles", {})
    ftrace = {f: r.as_dict() for f, r in feature_scores(c.indicator_responses, fcfg).items()}
    rtrace = all_role_scores(c.feature_scores, (c.tags or {}).get("scale", "medium"), roles_meta.get("goal", goal),
                             hook_types=c.hook_types, dominant_hook_type=roles_meta.get("dominant_hook_type"))
    s = row["slot"]
    anchors = anchors_of(c.rationales)
    auto_in, feat = choose_in_point(c.start_time, c.end_time, s.out_point - s.in_point, row["role"], anchors)
    pm = plan_meta or {}
    still = None
    if abs(auto_in - s.in_point) > 1e-3 and not last_closing:
        from app.p4_planning.editing import stored_motion
        from app.p4_planning.rules import still_run

        prof = stored_motion(c)
        if prof is not None:
            sm = load_settings("selection").get("measure_labels")["static_max"]
            length = s.out_point - s.in_point
            fps_, raw, t0 = prof[0], prof[1], prof[2]
            still = {"still_sec_at_evidence_in": still_run(raw, fps_, c.start_time, auto_in, length, sm, t0),
                     "still_sec": still_run(raw, fps_, c.start_time, s.in_point, length, sm, t0)}
    basis = in_point_basis(s.slot_id, s.in_point, auto_in, feat, anchors, pm.get("change_log") or [],
                           pm.get("closing_fit") if last_closing else None, still)
    return {
        "slot_id": s.slot_id, "in_point_basis": basis, "sequence": row["sequence"] + 1, "role": row["role"],
        "output_in": row["out_start"], "output_out": row["out_end"],
        "clip_id": c.clip_id, "media_id": row["media"].media_id, "source_file": row["media"].original_filename,
        "source_in": s.in_point, "source_out": s.out_point, "clip_bounds": [c.start_time, c.end_time],
        "rationale": s.rationale, "on_screen_text": s.on_screen_text, "model_version": s.model_version,
        "tags": c.tags, "crop": {"product_position": row["product_position"], "anchor": row["crop_anchor"]},
        "role_score": rtrace[row["role"]].as_dict(), "feature_scores": ftrace,
        "indicator_rationales": c.rationales, "clip_model_version": c.model_version,
        "clip_instruction": meta.get("instruction"),
        "render_in": row.get("render_in"), "render_out": row.get("render_out"), "render": row.get("render"),
    }


def _lufs_target(db: Session, plan: Plan, rcfg) -> float:
    a = db.scalar(select(AudioPlan).where(AudioPlan.plan_id == plan.plan_id))
    return a.lufs_target if a is not None and a.lufs_target is not None else rcfg.get("loudness")["lufs_target"]


def text_size_warnings(info: list[dict]) -> list[dict]:
    """Edit-report warnings (R8) for a headline drawn below its format's minimum readable size.

    Only a single word wider than the safe box at the floor size can cause this."""
    out = []
    for k, r in enumerate(info):
        sz = ((r.get("render") or {}).get("text_layer") or {}).get("size") or {}
        if sz and not sz["floor_met"]:
            out.append({"ref": "text_styles.json placement.min_size_share", "rule": "text_size_floor",
                        "level": "warning", "slots": [k],
                        "source": "design decision (text_styles placement.min_size_share)",
                        "message": f"slot {k + 1} headline drawn at {sz['font_px']}px, below the {sz['floor_px']}px "
                                   "floor: a word is wider than the safe box at the floor (shorten the line)"})
    return out


def text_panel_warnings(info: list[dict]) -> list[dict]:
    """Edit-report warnings (R8) for a headline closer to a UI panel's face in its own slot than the clearance.

    The headline already sits at its highest place, so the fix is in the plan: no text on a panel slot."""
    out = []
    for k, r in enumerate(info):
        p = ((r.get("render") or {}).get("text_layer") or {}).get("panel")
        if p and not p["clear"]:
            out.append({"ref": "text_styles.json panel_clearance", "rule": "headline_over_panel",
                        "level": "warning", "slots": [k],
                        "source": "design decision (text_styles panel_clearance)",
                        "message": f"slot {k + 1} headline (y {p['block_px'][0]}-{p['block_px'][1]} px) is "
                                   f"{p['gap_px']} px from the UI panel (y {p['face_px'][0]}-{p['face_px'][1]} px), "
                                   f"under the {p['clearance_px']} px clearance: move the text to a footage slot"})
    return out


def music_warnings(meta: dict) -> list[dict]:
    """Warnings when the chosen music did not make it into the render (failed, lost or too slow music job)."""
    from app.p4_planning.audio.auto_music import report_warnings

    return report_warnings(meta)


def voiceover_warnings(db: Session, plan: Plan) -> list[dict]:
    """Warnings for numbers in the rendered voiceover lines that the brief and project context do not support (R9)."""
    from app.p4_planning.audio.service import voiceover_warnings as vo_warnings

    return vo_warnings(db, plan)


def edit_report(db: Session, plan: Plan, creative: Creative, info: list[dict], probe: dict, loud: dict) -> dict:
    brief = db.get(Brief, plan.brief_id)
    project = db.get(Project, brief.project_id)
    goal = project_context(db, project.project_id)["goal"]
    meta = plan.plan_meta or {}
    rcfg = load_settings("render")
    return {
        "report": "edit report (R8, UC13)", "generated_at": now_iso(),
        "creative_id": creative.creative_id, "aspect_ratio": creative.aspect_ratio, "plan_id": plan.plan_id,
        "brief_id": brief.brief_id,
        "project": project.name, "product": brief.product_name, "brand": brief.brand_name, "goal": brief.goal,
        "channel": plan.channel, "target_sec": brief.target_sec, "template": meta.get("template"),
        "story": meta.get("story"), "selection": meta.get("selection"),
        "settings_versions": {**meta.get("settings_versions", {}), "render": rcfg.version,
                              "style": load_settings("style").version,
                              "edit_tools_render": load_settings("edit_tools").version,  # plan's entry: planning time
                              "end_cards": load_settings("end_cards").version,
                              "audio": load_settings("audio").version,  # music edit, mix, voiceover
                              "text_styles": load_settings("text_styles").version},
        "slots": [_slot_report(db, r, goal, meta, k == len(info) - 1 and r["role"] == "closing")
                  for k, r in enumerate(info)],
        "warnings": [i for i in meta.get("issues", []) if i["level"] == "warning"] + music_warnings(meta)
        + voiceover_warnings(db, plan) + text_size_warnings(info) + text_panel_warnings(info),
        "change_log": meta.get("change_log", []),
        "output": {"file": creative.file_path, **probe, "loudness": loud,
                   "loudness_target": _lufs_target(db, plan, rcfg)},
        "timing": meta.get("timing", {}),
        "editing": info[0].get("job") if info else None,
        "ethics": "Competitor media is never used in outputs; only the project's rights-cleared media (R9).",
        "build": build_fingerprints(),  # PQ-14
    }


def report_html(rep: dict) -> str:
    e = html.escape
    rows = []
    for s in rep["slots"]:
        rs = s["role_score"]
        terms = ", ".join(f"{e(str(t.get('feature')))} {t.get('weight')}×{t.get('value')}"
                          for t in rs.get("terms", []))
        rows.append(
            f"<tr><td>{s['sequence']}</td><td>{e(s['role'])}</td><td>{s['output_in']:.2f}–{s['output_out']:.2f}</td>"
            f"<td>#{s['clip_id']} · {e(str(s['source_file']))}<br><small>{s['source_in']:.2f}–{s['source_out']:.2f} s"
            f"</small></td><td>{rs.get('score', 0):.2f}<br><small>{terms}</small><br>"
            f"<small>{e('; '.join(rs.get('sources', [])))}"
            f"</small></td><td>{e(s['rationale'] or '')}</td><td>{e(s['on_screen_text'] or '')}</td></tr>")
    warns = "".join(f"<li>{e(w['rule'])}: {e(w['message'])} <small>({e(w['source'])})</small></li>"
                    for w in rep["warnings"]) or "<li>none</li>"
    out = rep["output"]
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Edit report #{rep['creative_id']}</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;color:#222}}
table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ccc;padding:6px;vertical-align:top;font-size:14px}}th{{background:#f3f3f3}}
small{{color:#666}}</style>
</head><body><h1>Edit report — creative #{rep['creative_id']}</h1>
<p>{e(rep['product'])} · {e(rep['brand'])} · goal {e(rep['goal'])} · channel {e(rep['channel'])} ·
target {rep['target_sec']} s · template {e(str((rep.get('template') or {}).get('source')))}</p>
<p><b>Story:</b> {e(str(rep.get('story') or ''))}</p>
<p><b>Output:</b> {out.get('width')}×{out.get('height')}, {out.get('duration_sec')} s,
{out['loudness'].get('integrated_lufs')} LUFS (target {out.get('loudness_target')})</p>
<table><tr><th>Seq</th><th>Role</th><th>Output (s)</th><th>Clip / source in–out</th><th>Role score (trace, source)</th>
<th>Rationale</th><th>On-screen text</th></tr>{''.join(rows)}</table>
<h2>Warnings</h2><ul>{warns}</ul>
<h2>Model and settings</h2><pre>{e(json.dumps({'selection': rep.get('selection'),
 'settings_versions': rep.get('settings_versions')}, indent=2, ensure_ascii=False))}</pre>
<p><small>{e(rep['ethics'])}</small></p></body></html>"""


def audio_report(db: Session, plan: Plan, subs: dict | None) -> dict:
    """Audio sources with their license records (R9) for the edit report."""
    from app.p4_planning.audio.service import items_of, script_of

    a = db.scalar(select(AudioPlan).where(AudioPlan.plan_id == plan.plan_id))
    if a is None:
        return {}
    return {"mode": a.mode, "source_audio": a.source_audio, "lufs_target": a.lufs_target,
            "voiceover_script": script_of(a).get("lines"), "subtitles": subs,
            "items": [{"type": f.type, "start": it.start_time, "end": it.end_time, "level_db": it.level_db,
                       "source": f.source, "license": f.license, "attribution": f.attribution_text}
                      for it, f in items_of(db, a)]}


def caption_sidecar(plan: Plan, base: str) -> dict | None:
    """Write the voiceover's full captions as captions.srt next to the video.

    The screen shows keyword text only; the full captions (plan_meta.audio.subtitles.cues, every word) travel as a
    sidecar attached at publish. Returns None without voiceover captions."""
    from app.p4_planning.audio.subtitles import Cue, to_srt

    sub = ((plan.plan_meta or {}).get("audio") or {}).get("subtitles") or {}
    cues = [Cue(float(c["start"]), float(c["end"]), str(c["text"])) for c in sub.get("cues") or []]
    if ((plan.plan_meta or {}).get("audio") or {}).get("subtitle_source") != "voiceover" or not cues:
        return None
    path = f"{base}/captions.srt"
    storage.abspath(path).write_text(to_srt(cues), encoding="utf-8")
    return {"file": path, "format": "srt", "cues": len(cues), "language": sub.get("language"),
            "from": "plan_meta.audio.subtitles.cues (voiceover, every word)"}


def voiceover_ready(brief: Brief, plan: Plan) -> None:
    """Refuse to render a brief that requires a voiceover before the voiceover is generated.

    The requirement is the QA rule qa.json naturalness.vo_required; the state is plan_meta.audio.voiceover.status.
    This saves a render and QA cycle on an ad without narration."""
    from app.p5_render.qa import vo_required

    why = vo_required(brief, load_settings("qa").get("naturalness")["vo_required"])
    status = (((plan.plan_meta or {}).get("audio") or {}).get("voiceover") or {}).get("status")
    if why and status != "generated":
        raise RenderError(f"the brief requires a voiceover ({why}) and the plan's voiceover is "
                          f"{status or 'not built'}: build the audio first (nothing rendered)")


def render_plan(db: Session, plan: Plan, aspect_ratio: str | None = None, overrides: dict | None = None
                ) -> Creative:
    if plan.status != "approved":
        raise RenderError("only an approved storyboard is rendered (UC10 before UC13)")
    if blocking_errors(db, plan):
        raise RenderError("the plan has errors")
    brief = db.get(Brief, plan.brief_id)
    voiceover_ready(brief, plan)
    rcfg = load_settings("render")
    aspect_ratio = aspect_ratio or rcfg.get("output")["aspect_ratio"]
    if aspect_ratio not in rcfg.get("formats"):
        raise RenderError(f"unknown aspect ratio {aspect_ratio}")
    creative = Creative(brief_id=brief.brief_id, plan_id=plan.plan_id, type="video", channel=plan.channel,
                        aspect_ratio=aspect_ratio, approval_status="pending")
    db.add(creative)
    db.flush()
    _timing(plan, render_started=now_iso())
    job, info = build_job(db, plan, creative.creative_id, aspect_ratio, overrides)
    run(build_command(job))
    norm = normalize_loudness(job.mix_path, job.out, job.cfg) if job.two_pass else {"mode": "single_pass"}
    subs = None
    a_meta = (plan.plan_meta or {}).get("audio", {})
    if a_meta.get("subtitle_source") == "original":
        subs = burn_original_subtitles(db, plan, job.out, job)
    elif job.subtitles is not None:
        subs = {"source": "voiceover", "cues": len(a_meta.get("subtitles", {}).get("cues", []))}
    probe = media_io.probe(job.out)
    loud = {**correct_true_peak(job.out, job.cfg, measure_loudness(job.out)), "normalization": norm}
    out_rel = storage.relpath(job.out)
    creative.file_path = out_rel
    _timing(plan, render_finished=now_iso())
    rep = edit_report(db, plan, creative, info, probe, loud)
    rep["audio"] = audio_report(db, plan, subs)
    mix_file = job.workdir / "audio_mix.json"
    if rep["audio"] and mix_file.is_file():  # music edit, bed loudness, ducking (R8)
        rep["audio"]["mix"] = json.loads(mix_file.read_text(encoding="utf-8"))
    base = Path(out_rel).parent.as_posix()
    if rep["audio"]:
        rep["audio"]["captions_sidecar"] = caption_sidecar(plan, base)
    storage.abspath(f"{base}/edit_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=str),
                                                           encoding="utf-8")
    storage.abspath(f"{base}/edit_report.html").write_text(report_html(rep), encoding="utf-8")
    creative.edit_report_path = f"{base}/edit_report.json"
    db.commit()
    return creative


def audio_needed(db: Session, brief: Brief, plan: Plan) -> bool:
    """True when the brief requires a voiceover and the plan has no current take: none was generated, it was
    rejected, the narration changed after it was recorded, or the storyboard changed after the script was written."""
    from app.p4_planning.narration import outdated
    from app.p4_planning.service import take_words
    from app.p5_render.qa import vo_required

    if not vo_required(brief, load_settings("qa").get("naturalness")["vo_required"]):
        return False
    meta = plan.plan_meta or {}
    audio = meta.get("audio") or {}
    if (audio.get("voiceover") or {}).get("status") != "generated":
        return True
    scripted = bool((meta.get("voiceover") or {}).get("sentences"))
    if scripted and audio.get("subtitle_source") == "voiceover" and take_words(meta) is None:
        return True
    return outdated(db, plan)


def _wait_for_audio_build(plan_id: int) -> None:
    """Wait while another worker builds this plan's audio, so the same voiceover is not generated twice."""
    from rq.job import Job
    from rq.registry import StartedJobRegistry

    from app.core.queue import queue

    q = queue()
    poll = load_settings("audio").get("auto_music")["render_poll_sec"]
    while True:
        running = Job.fetch_many(StartedJobRegistry(queue=q).get_job_ids(), connection=q.connection)
        if not any(j and j.func_name.endswith("build_ai_audio_job") and j.args and j.args[0] == plan_id
                   for j in running):
            return
        time.sleep(poll)


def produce_job(plan_id: int, aspect_ratio: str | None = None, overrides: dict | None = None,
                user_id: int | None = None) -> None:
    """RQ entry point of the render button: build the missing audio, approve the storyboard, add the music and
    queue the render.

    Only missing steps run. The render request is the user's approval (UC10); a blocking rule error still stops
    it. ``plan_meta.render.stage`` names the step in progress; a failure is stored as a failed render."""
    from app.p4_planning.audio.auto_music import after_approval
    from app.p4_planning.audio.meta_merge import guard
    from app.p4_planning.audio.service import items_of, produce_audio
    from app.p4_planning.service import approve, reopen

    db = guard(SessionLocal())

    def stage(name: str) -> None:
        plan.plan_meta = {**(plan.plan_meta or {}), "render": {
            "status": "queued", "stage": name, "aspect_ratio": aspect_ratio, "overrides": overrides or {},
            "at": now_iso()}}
        db.commit()

    try:
        plan = db.get(Plan, plan_id)
        if plan is None:
            return
        brief = db.get(Brief, plan.brief_id)
        stage("audio")
        _wait_for_audio_build(plan_id)
        db.refresh(plan)
        if audio_needed(db, brief, plan):
            if plan.status == "approved":  # voice-led cuts move the storyboard, so it is approved again below
                reopen(db, plan, user_id)
            made = produce_audio(plan_id)  # builds, repairs and commits in its own session
            db.refresh(plan)
            if not made["ok"]:
                raise RenderError(f"the voiceover could not be produced: {made['error']}")
            voiceover_ready(brief, plan)
        approved_now = plan.status != "approved"
        if approved_now:
            stage("approval")
            approve(db, plan, user_id)
        a = db.scalar(select(AudioPlan).where(AudioPlan.plan_id == plan_id))
        has_music = a is not None and any(f.type == "music" for _, f in items_of(db, a))
        music = (((plan.plan_meta or {}).get("audio") or {}).get("auto_music") or {}).get("status")
        stage("music")
        if approved_now or (not has_music and music in (None, "failed")):
            try:  # a music failure never stops the video (edit-report warning)
                after_approval(db, plan, user_id)
            except Exception:
                db.rollback()
                log.warning("music before render failed for plan %s", plan_id, exc_info=True)
        # the music job was queued first, and render_job waits for it
        enqueue("app.p5_render.service.render_job", plan_id, aspect_ratio, overrides or {}, job_timeout=3600)
    except Exception as e:
        db.rollback()
        log.error("producing plan %s failed: %s", plan_id, traceback.format_exc())
        plan = db.get(Plan, plan_id)
        if plan is not None:
            plan.plan_meta = {**(plan.plan_meta or {}), "render": {"status": "failed", "error": str(e)[:2000]}}
            db.commit()
    finally:
        db.close()


def render_job(plan_id: int, aspect_ratio: str | None = None, overrides: dict | None = None) -> None:
    """RQ entry point."""
    from app.p4_planning.audio.auto_music import wait_for_music

    # a queued or running music job (after approval) finishes first; a failed, lost or too slow one is marked
    # failed and the render goes ahead without music (edit-report warning)
    wait_for_music(plan_id)
    db = SessionLocal()
    try:
        plan = db.get(Plan, plan_id)
        if plan is None:
            return
        meta = dict(plan.plan_meta or {})
        meta["render"] = {"status": "rendering", "aspect_ratio": aspect_ratio, "overrides": overrides or {},
                          "at": now_iso()}
        plan.plan_meta = meta
        db.commit()
        c = render_plan(db, plan, aspect_ratio, overrides)
        plan = db.get(Plan, plan_id)
        plan.plan_meta = {**plan.plan_meta, "render": {"status": "done", "creative_id": c.creative_id,
                                                       "aspect_ratio": c.aspect_ratio, "at": now_iso()}}
        db.commit()
    except Exception as e:
        db.rollback()
        log.error("render %s failed: %s", plan_id, traceback.format_exc())
        plan = db.get(Plan, plan_id)
        if plan is not None:
            plan.plan_meta = {**(plan.plan_meta or {}), "render": {"status": "failed", "error": str(e)[:2000]}}
            db.commit()
    finally:
        db.close()


def production_seconds(db: Session, plan: Plan, approved_at: datetime) -> dict:
    """R10: from the first upload of the media used in the plan to the approved video, review time included."""
    media_ids = {db.get(Shot, db.get(Clip, s.clip_id).shot_id).media_id for _, s in plan_slots(db, plan)}
    first = min(db.get(Media, m).created_at for m in media_ids)
    timing = (plan.plan_meta or {}).get("timing", {})
    review = None
    if timing.get("storyboard_opened") and timing.get("plan_approved"):
        review = (datetime.fromisoformat(timing["plan_approved"])
                  - datetime.fromisoformat(timing["storyboard_opened"])).total_seconds()
    return {"first_upload": first.isoformat(), "approved_video": approved_at.isoformat(),
            "production_seconds": round((approved_at - first).total_seconds(), 1),
            "storyboard_review_seconds": round(review, 1) if review is not None else None}


def set_creative_approval(db: Session, creative: Creative, status: str) -> dict:
    """UC13: the user approves or rejects the final video; approval closes the R10 measurement."""
    creative.approval_status = status
    plan = db.get(Plan, creative.plan_id) if creative.plan_id else None
    out = {}
    if plan is not None and status == "approved":
        now = datetime.now(UTC)
        out = production_seconds(db, plan, now)
        _timing(plan, creative_approved=now.isoformat(), production=out)
    db.commit()
    return out
