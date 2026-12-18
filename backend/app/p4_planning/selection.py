"""Table 3.5 candidate filtering (code) and clip selection by the model among the five best (DFD 4.0, UC06).

Code filters and ranks; the model only picks one of the given candidates per slot and writes a rationale
and optional on-screen text. Validation errors and editing-rule errors go back to the model at most twice.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from jsonschema import Draft202012Validator

from app.core.llm.base import LLMProvider, TextPart
from app.core.rules import Settings, load_settings
from app.p4_planning.copycheck import RULE as TEXT_RULE
from app.p4_planning.copycheck import correction_lines
from app.p4_planning.editing import MeasureFn, label_text
from app.p4_planning.rules import (
    SAMPLE_TEXT,
    Issue,
    PlannedSlot,
    check_plan,
    closing_kwargs,
    closing_ok,
    closing_stats,
    concept_pair,
    entry_lead,
    is_ui_panel,
    no_action_reason,
    overlaps_excluded,
    pair_conflicts,
    place_matcher,
    reading_sec,
    retry_issues,
    role_filter_ok,
    source_key,
    still_run,
    weak_window_reasons,
)
from app.p4_planning.template import SlotSpec, Template, concept_def, concept_of
from app.p4_planning.treatments import (
    BOUNDARY,
    SLOT,
    VIDEO,
    VIDEO_FLAGS,
    Catalog,
    SlotCtx,
    clean_slot_edit,
    clean_video_edit,
    describe_tools,
    enforce_per_video,
    per_video_errors,
    tools_for,
    validate_slot_edit,
    validate_video_edit,
)

TASK = "plan_selection"


@dataclass
class ClipInfo:
    clip_id: int
    shot_id: int
    media_id: int
    start: float
    end: float
    description: str
    tags: dict
    role_scores: dict[str, float]
    feature_scores: dict
    valence: str | None
    dominant_emotion: str | None
    hook_yes: list[str] = field(default_factory=list)
    anchors: dict[str, float] = field(default_factory=dict)  # feature -> observed moment (rationale at_sec, R8)
    indicators: dict[str, str] = field(default_factory=dict)  # observed indicator answers (CLIP.indicator_responses)
    motion: list[float] = field(default_factory=list)  # frame differences over the whole clip (measure.py)
    motion_fps: float = 0.0
    motion_t0: float = 0.0  # seconds from the clip start to the first motion sample (the frame-pair midpoint)
    motion_peak: list[float] = field(default_factory=list)  # preprocess local motion (camera pan removed), for the peak
    overlay_spans: list[tuple[float, float]] = field(default_factory=list)  # ui_overlay spans (media s)
    overlay_most: bool = False  # ui_overlay 'most': a menu or panel covers most of the clip
    hook_strength: dict | None = None  # selection.json hook_strength: the opening-slot tie-break evidence (R8)
    speech: bool | None = None  # analysis L5 speech clip (CLIP.analysis_meta.speech; None unknown)
    source: tuple | None = None  # (shot_id, window start) of a long take (selection.json long_footage)
    dup_group: int | None = None  # analysis L6 near-duplicate group (analysis_meta.near_dup.group)
    sentences: list[tuple[float, float]] = field(default_factory=list)  # spoken sentences (media s, L5)
    excluded: list[tuple[float, float]] = field(default_factory=list)  # MEDIA.exclusions of its media (s)
    stretch: tuple[str, ...] = ()  # activity stretches of the clip (rules.activity_stretches)
    screen_shows: dict | None = None  # analysis screen_content.screen_shows {value, orientation}; None unknown

    @property
    def length(self) -> float:
        return round(self.end - self.start, 3)


def anchors_of(rationales: dict | None) -> dict[str, float]:
    return {f: float(r["at_sec"]) for f, r in (rationales or {}).items()
            if isinstance(r, dict) and isinstance(r.get("at_sec"), int | float)}


def choose_in_point(start: float, end: float, duration: float, role: str, anchors: dict[str, float],
                    cfg: dict | None = None) -> tuple[float, str | None]:
    """In point of a slot window inside the clip (T3.5 Editing rule 2): lead_sec before the observed moment of the
    role's first listed evidence feature, clamped so the window stays inside the clip; clip start otherwise.
    Returns (in_point, feature used or None)."""
    cfg = cfg if cfg is not None else load_settings("selection").get("in_point")
    if not isinstance(cfg, dict) or cfg.get("mode") != "evidence":
        return start, None
    latest = max(start, end - duration)
    for f in cfg["evidence_features"].get(role, []):
        if f in anchors:
            return round(min(max(anchors[f] - cfg["lead_sec"], start), latest), 3), f
    return start, None


def pinned_clip(c: ClipInfo, cfg: dict | None = None) -> ClipInfo:
    """A brand-kit pin (Ç-21) plays from its clip start when ``in_point.pinned`` = clip_start: the user chose the
    clip itself, so no evidence anchor moves its window (selection.json in_point)."""
    cfg = cfg if cfg is not None else load_settings("selection").get("in_point")
    if isinstance(cfg, dict) and cfg.get("pinned", "evidence") == "clip_start":
        return replace(c, anchors={})
    return c


def closing_in_point(c: ClipInfo, duration: float, visible: float, default_in: float, cfg: Settings | None = None
                     ) -> tuple[float, dict | None]:
    """selection.json closing_action (PQ-8): the in point of the last closing slot nearest to ``default_in``
    whose visible part (before the end card) has its strongest motion at most peak_before_end_sec before its end
    and at most still_tail_max_sec of stillness at its end; ``default_in`` and its stats when none does."""
    cfg = cfg or load_settings("selection")
    if "closing_action" not in cfg.items or not c.motion or c.motion_fps <= 0:
        return default_in, None
    ca, sm = cfg.get("closing_action"), cfg.get("measure_labels")["static_max"]
    kw = closing_kwargs(ca)
    for in_p in in_point_grid(c, duration, default_in):
        st = closing_stats(c.motion, c.motion_fps, c.start, in_p, visible, sm, c.motion_t0, c.motion_peak, **kw)
        if closing_ok(st, ca, sm) and still_ok(c, in_p, visible, cfg) and overlay_free(c, in_p, visible):
            return in_p, {**st, "ok": True, "moved_sec": round(in_p - default_in, 3)}
    st = closing_stats(c.motion, c.motion_fps, c.start, default_in, visible, sm, c.motion_t0, c.motion_peak,
                       **kw)
    return default_in, ({**st, "ok": False} if st else None)


def in_point_grid(c: ClipInfo, duration: float, default_in: float) -> list[float]:
    """In points inside the clip on the motion sample grid, nearest to ``default_in`` first (``default_in`` itself
    first)."""
    step = 1.0 / c.motion_fps if c.motion_fps > 0 else 0.1
    latest = max(c.start, c.end - duration)
    grid = [round(c.start + k * step, 3) for k in range(int((latest - c.start) / step + 1e-6) + 1)]
    return [x for x in sorted({default_in, *grid}, key=lambda x: (abs(x - default_in), x)) if x <= latest + 1e-6]


def window_still(c: ClipInfo, in_p: float, visible: float, cfg: Settings | None = None) -> float | None:
    """selection.json still_window (PQ-7 no_still): longest still run (s) of the visible window, from the
    clip's motion profile; None without one (nothing is claimed)."""
    cfg = cfg or load_settings("selection")
    if "still_window" not in cfg.items or not c.motion or c.motion_fps <= 0:
        return None
    return still_run(c.motion, c.motion_fps, c.start, in_p, visible, cfg.get("measure_labels")["static_max"],
                     c.motion_t0)


def still_ok(c: ClipInfo, in_p: float, visible: float, cfg: Settings | None = None) -> bool:
    cfg = cfg or load_settings("selection")
    r = window_still(c, in_p, visible, cfg)
    return r is None or r <= cfg.get("still_window")["max_still_sec"] + 1e-6


def visible_of(spec: SlotSpec) -> float:
    """Seconds of the slot before the end card (the whole slot when no end card is cut into it)."""
    return spec.duration - spec.end_cut if spec.end_cut is not None else spec.duration


def overlay_free(c: ClipInfo, in_p: float, dur: float) -> bool:
    """selection.json ui_overlay: the window [in_p, in_p + dur] meets none of the clip's observed overlay
    spans (analysis clip_overlay, padded)."""
    return not any(a < in_p + dur - 1e-6 and b > in_p + 1e-6 for a, b in c.overlay_spans)


def overlay_hit(c: ClipInfo, in_p: float, out_p: float) -> bool:
    """A tooltip, popup or text panel is drawn over this window, or over most of the clip (ui_overlay)."""
    return c.overlay_most or not overlay_free(c, in_p, out_p - in_p)


def inside_sentence(t: float, sentences: list[tuple[float, float]], tol: float) -> bool:
    """selection.json long_footage speech_cut: ``t`` cuts a spoken sentence more than ``tol`` from its edges."""
    return any(a + tol < t < b - tol for a, b in sentences)


def sentence_in_point(c: ClipInfo, duration: float, default_in: float) -> float | None:
    """The in point of a source-audio slot (selection.json long_footage speech_cut).

    It is a sentence start inside the clip, or the clip start when no sentence is running there, preferring one whose
    window also ends between sentences, then the one nearest the evidence in point. None when no such start fits;
    the evidence in point then stays and the plan check warns."""
    lf = load_settings("selection").get("long_footage")
    tol = lf["speech_cut_tolerance_sec"]
    latest = c.end - duration + 1e-6
    starts = {round(a, 3) for a, _ in c.sentences if c.start - 1e-6 <= a <= latest}
    if not inside_sentence(c.start, c.sentences, tol):
        starts.add(round(c.start, 3))
    if not starts:
        return None
    return min(starts, key=lambda x: (inside_sentence(x + duration, c.sentences, tol), abs(x - default_in), x))


def window_in(spec: SlotSpec, c: ClipInfo) -> tuple[float, str | None, dict | None]:
    """In point of a slot window: the evidence rule (choose_in_point) with the role that ranks the slot; for the last
    closing slot (PQ-8) moved so that its action lands right before the end card. Returns (in point, basis
    feature or "closing_action", closing stats)."""
    in_p, feat = choose_in_point(c.start, c.end, spec.duration, spec.score_role, c.anchors)
    if spec.source_audio and c.sentences:  # the speaker's own sound starts and ends between sentences
        new = sentence_in_point(c, spec.duration, in_p)
        if new is not None:
            return new, "sentence", None
    if spec.role == "closing" and spec.end_cut is not None and c.motion:
        new, fit = closing_in_point(c, spec.duration, spec.duration - spec.end_cut, in_p)
        if fit is not None and abs(new - in_p) > 1e-6:
            return new, "closing_action", fit
        return in_p, feat, fit
    still = bool(c.motion and c.motion_fps > 0)
    if (still and not still_ok(c, in_p, spec.duration)) or not overlay_free(c, in_p, spec.duration):
        # PQ-7 no_still: the nearest window without a long still run (the clip often opens before the action),
        # and (ui_overlay) without an observed tooltip or popup over it
        new = next((x for x in in_point_grid(c, spec.duration, in_p)
                    if (not still or still_ok(c, x, spec.duration)) and overlay_free(c, x, spec.duration)), None)
        if new is not None and abs(new - in_p) > 1e-6:
            return new, "still_window" if still and not still_ok(c, in_p, spec.duration) else "ui_overlay", None
    return in_p, feat, None


def ranked_for(spec: SlotSpec, clips: list[ClipInfo], cfg: Settings | None = None,
               keep: Callable[[ClipInfo], bool] | None = None, min_len: float | None = None) -> list[ClipInfo]:
    """All eligible clips of a slot: role score ≥ min, long enough, ranked by role score, one per source shot
    (with long_footage: one per long-take window, and one per near-duplicate group).
    ``keep`` filters clips before the one-per-shot choice (ui_panel: a gameplay clip of a shot is not lost to a
    panel clip of the same shot)."""
    cfg = cfg or load_settings("selection")
    cc = cfg.get("candidates")
    one_per_shot = cfg.get("diversity")["one_clip_per_source_shot"]
    role = spec.score_role
    need = max(spec.duration, min_len or 0.0)
    ok = [c for c in clips if c.role_scores.get(role, 0.0) >= cc["min_role_score"] and c.length >= need
          and (keep is None or keep(c)) and overlaps_excluded(c.start, c.end, c.excluded) is None]
    pr = cfg.get("payoff_rank") if "payoff_rank" in cfg.items else None
    ok.sort(key=lambda c: (-c.role_scores[role], *payoff_key(c, spec.role, pr), c.clip_id))
    dedup = "long_footage" in cfg.items
    ac = cfg.get("activity_stretch") if "activity_stretch" in cfg.items else None
    out, shots, dups, kept = [], set(), set(), {}
    for c in ok:
        key = source_key(c.shot_id, c.source)
        if one_per_shot and key in shots:
            continue
        if dedup and c.dup_group is not None and c.dup_group in dups:
            continue
        if ac and any(len(kept.get(k, [])) >= ac["max_slots"]
                      or any(abs(c.start - t) < ac["spread_sec"] for t in kept.get(k, [])) for k in c.stretch):
            continue  # at most max_slots members of one activity stretch, spread in time
        shots.add(key)
        if c.dup_group is not None:
            dups.add(c.dup_group)
        for k in c.stretch:
            kept.setdefault(k, []).append(c.start)
        out.append(c)
    return out


def source_label(c: ClipInfo) -> str:
    """The source the prompt shows (rule 3, diversity): the shot, or a long take's window as 'shot/start s'."""
    return str(c.shot_id) if c.source is None else f"{c.shot_id}/{c.source[1]:g}s"


def payoff_key(c: ClipInfo, role: str, pr: dict | None) -> tuple:
    """Tie-break key for selection.json payoff_rank among clips with the same role score.

    A payoff role ranks first the clip the model observed showing the product working or a surprise (yes answers to
    ``indicators``), then the one with the strongest local motion peak (preprocess motion_profile local, camera pan
    removed). Other roles get no key, so their order is unchanged."""
    if not pr or role not in pr["roles"]:
        return ()
    yes = sum(1 for i in pr["indicators"] if c.indicators.get(i) == "yes")
    return (-yes, -round(max(c.motion_peak or [0.0]), 3))


def candidates_for(spec: SlotSpec, clips: list[ClipInfo], cfg: Settings | None = None) -> list[ClipInfo]:
    """Table 3.5: the five best candidates of one slot."""
    cfg = cfg or load_settings("selection")
    return ranked_for(spec, clips, cfg)[: cfg.get("candidates")["top_k"]]


def _matching_size(cands: list[list[ClipInfo]]) -> int:
    """Maximum bipartite matching slots ↔ distinct clips (Kuhn's algorithm)."""
    owner: dict[int, int] = {}

    def augment(i: int, seen: set[int]) -> bool:
        for c in cands[i]:
            if c.clip_id in seen:
                continue
            seen.add(c.clip_id)
            if c.clip_id not in owner or augment(owner[c.clip_id], seen):
                owner[c.clip_id] = i
                return True
        return False

    return sum(1 for i in range(len(cands)) if augment(i, set()))


@dataclass(frozen=True)
class Opening:
    """The opening slot of another plan of the same set (selection.json hook_variety): its clip and window in media
    seconds."""
    plan_id: int
    clip_id: int
    media_id: int
    start: float
    end: float


def opens_like(c: ClipInfo, o: Opening, overlap: bool = True) -> bool:
    """``c`` would open on the same picture as ``o``: the same clip, or (``overlap``) a clip of the same footage
    whose bounds overlap ``o``'s window."""
    if c.clip_id == o.clip_id:
        return True
    return overlap and c.media_id == o.media_id and c.start < o.end - 1e-6 and c.end > o.start + 1e-6


def hook_variety(ranked: list[list[ClipInfo]], openings: list[Opening], cfg: Settings,
                 fixed: dict[int, ClipInfo]) -> list[str]:
    """selection.json hook_variety: no two plans of a set built together (PLAN request hook_set) open alike.

    No two open on the same clip or on overlapping footage, so the opening slot's candidates that open like another
    plan of the set are not offered. A brand-kit pin is exempt; a slot left without a candidate keeps its list with
    a note. Changes ``ranked`` in place; returns the notes."""
    if not openings or "hook_variety" not in cfg.items or 0 in fixed or not ranked:
        return []
    ov = cfg.get("hook_variety")["same_footage_overlap"]
    hit = [c for c in ranked[0] if any(opens_like(c, o, ov) for o in openings)]
    if not hit:
        return []
    by = {c.clip_id: sorted({o.plan_id for o in openings if opens_like(c, o, ov)}) for c in hit}
    kept = [c for c in ranked[0] if c.clip_id not in by]
    what = ", ".join(f"clip {cid} (plan {', '.join(map(str, pids))})" for cid, pids in by.items())
    if not kept:
        return [f"slot 1: every opening candidate already opens another plan of the set ({what}); they stay offered "
                "(hook_variety)"]
    ranked[0] = kept
    return [f"slot 1: not offered, already opening another plan of the set: {what} (hook_variety)"]


def set_filter(template: Template, ranked: list[list[ClipInfo]], siblings: list | None, scenes: dict[int, int],
               cfg: Settings, fixed: dict[int, ClipInfo]) -> list[str]:
    """selection.json set_variety (Ç-92): a slot does not offer a clip whose window would repeat a sibling ad.

    The window is the code's in point for the slot. Repeats are: the opening on a sibling's opening scene, or on
    footage a sibling shows; any slot on a sibling's opening footage; a hook, climax or closing window overlapping the
    same role's sibling window by more than role_overlap_sec; a window shared with a sibling in the same role.

    A delivered reference (copy_only) counts for openings only. Clips a sibling shows elsewhere are ranked after the
    unshown ones (the clip share limit), not dropped. A brand-kit pin is exempt; a slot left without a candidate keeps
    its list with a note. Changes ``ranked`` in place; returns the notes. Pair-wide limits (shared windows, clip
    share, source overlap, scenes per ad) are checked on the model's answer (set_variety.pair_issues)."""
    from app.p4_planning import set_variety as sv

    if not siblings or "set_variety" not in cfg.items:
        return []
    sc = cfg.get("set_variety")
    mo, ro, roles = sc["min_overlap_sec"], sc["role_overlap_sec"], set(sc["role_overlap_roles"])
    opens = [(b.plan_id, b.opening) for b in siblings if b.opening is not None]
    open_scenes = {(b.opening.scene if b.opening.scene is not None else scenes.get(b.opening.clip_id)): b.plan_id
                   for b in siblings if b.opening is not None}
    notes = []
    for i, spec in enumerate(template.slots):
        if i in fixed or not ranked[i]:
            continue
        why: dict[int, str] = {}
        for c in ranked[i]:
            in_p = window_in(spec, c)[0]
            w = sv.Window(c.media_id, round(in_p, 3), round(in_p + spec.duration, 3), spec.role, c.clip_id, i,
                          scenes.get(c.clip_id))
            hit = None
            if i == 0 and w.scene is not None and w.scene in open_scenes:
                hit = f"opening scene of {sv.who(open_scenes[w.scene])}"
            for pid, o in opens:
                if hit is None and sv.overlap(w, o) >= mo - 1e-9:
                    hit = f"opening footage of {sv.who(pid)}"
            for b in siblings:
                if hit is not None or b.copy_only:
                    continue
                for x in b.windows:
                    ov = sv.overlap(w, x)
                    if i == 0 and ov >= mo - 1e-9:
                        hit = f"footage plan {b.plan_id} shows"
                    elif x.role == spec.role and (ov >= mo - 1e-9 or (spec.role in roles and ov > ro + 1e-9)):
                        hit = f"{spec.role} footage of plan {b.plan_id}"
                    if hit is not None:
                        break
            if hit is not None:
                why[c.clip_id] = hit
        shown = {x.clip_id for b in siblings if not b.copy_only for x in b.windows}
        if not why:
            ranked[i] = [c for c in ranked[i] if c.clip_id not in shown] + [c for c in ranked[i] if c.clip_id in shown]
            continue
        what = ", ".join(f"clip {cid} ({r})" for cid, r in why.items())
        kept = [c for c in ranked[i] if c.clip_id not in why]
        if not kept:
            notes.append(f"slot {i + 1}: every candidate repeats a sibling ad of the set ({what}); they stay offered "
                         "(set_variety)")
            continue
        ranked[i] = [c for c in kept if c.clip_id not in shown] + [c for c in kept if c.clip_id in shown]
        notes.append(f"slot {i + 1}: not offered, repeats a sibling ad of the set: {what} (set_variety)")
    return notes


def callback_weak(template: Template, fixed: dict[int, ClipInfo], ranked: list[list[ClipInfo]],
                  weak: list[set[int]]) -> None:
    """payoff_first: the hook and its callback share one clip, so a clip weak in either slot is weak in both.

    A zoom without a product action is no payoff in the climax callback, so it is no payoff opening either.
    Changes ``ranked`` and ``weak`` in place."""
    for i, spec in enumerate(template.slots):
        j = spec.callback_of
        if j is None or i in fixed or j in fixed:
            continue
        both = weak[i] | weak[j]
        weak[i], weak[j] = set(both), set(both)
        ranked[j] = [c for c in ranked[j] if c.clip_id not in both] + [c for c in ranked[j] if c.clip_id in both]
        ranked[i] = list(ranked[j])


def hook_strength(c: ClipInfo, in_p: float, m: dict | None, hs: dict) -> dict:
    """selection.json hook_strength: the measured stop-the-scroll strength of an opening window.

    It only orders exact role-score ties; the T3.4 scores are unchanged. The parts are the mean raw preprocess
    motion of the samples in the first head_sec, the in-point spatial contrast (contrast_head) and the window's
    median saturation (sat_med), each divided by its ref and capped at 1, weighted. A missing part counts 0."""
    parts: dict[str, float] = {}
    if c.motion and c.motion_fps > 0:
        step, a, b = 1.0 / c.motion_fps, in_p - c.start - c.motion_t0, in_p - c.start - c.motion_t0 + hs["head_sec"]
        xs = [v for k, v in enumerate(c.motion) if a - 1e-6 <= k * step <= b + 1e-6]
        if xs:
            parts["motion"] = sum(xs) / len(xs)
    for k, key in (("contrast", "contrast_head"), ("saturation", "sat_med")):
        if (m or {}).get(key) is not None:
            parts[k] = float(m[key])
    w, ref = hs["weights"], hs["refs"]
    score = sum(w[k] * min(1.0, max(0.0, v / ref[k])) for k, v in parts.items())
    return {"score": round(score, 4), **{k: round(v, 4) for k, v in parts.items()}}


def hook_ties(template: Template, ranked: list[list[ClipInfo]], cfg: Settings, fixed: dict[int, ClipInfo],
              measure: MeasureFn | None) -> list[str]:
    """selection.json hook_strength: the opening slot's candidates with the same role score (4 decimals) are ordered
    by hook_strength (higher first, then clip id); other orders are unchanged. The values are kept on the clips
    (``ClipInfo.hook_strength``, stored with the slot's candidates) and the tie order in a note (R8)."""
    if "hook_strength" not in cfg.items or measure is None or 0 in fixed or not ranked or len(ranked[0]) < 2:
        return []
    hs, spec = cfg.get("hook_strength"), template.slots[0]
    role = spec.score_role

    def key(c: ClipInfo) -> float:
        return round(c.role_scores.get(role, 0.0), 4)
    counts: dict[float, int] = {}
    for c in ranked[0]:
        counts[key(c)] = counts.get(key(c), 0) + 1
    tied = [c for c in ranked[0] if counts[key(c)] > 1]
    if not tied:
        return []
    for c in tied:
        ps = as_planned(0, spec, c, measure)
        c.hook_strength = hook_strength(c, ps.in_point, ps.measure, hs)
    pos = {c.clip_id: i for i, c in enumerate(ranked[0])}
    ranked[0] = sorted(ranked[0], key=lambda c: (-key(c), -(c.hook_strength or {}).get("score", 0.0)
                                                 if counts[key(c)] > 1 else pos[c.clip_id], c.clip_id))
    groups = []
    for sc in sorted({key(c) for c in tied}, reverse=True):
        g = [c for c in ranked[0] if key(c) == sc]
        groups.append(f"{sc:g}: " + ", ".join(f"{c.clip_id} ({c.hook_strength['score']:.2f})" for c in g[:8])
                      + (f" … {len(g) - 8} more" if len(g) > 8 else ""))
    return ["slot 1: role-score ties ordered by measured hook strength (motion in the first "
            f"{hs['head_sec']:g} s, in-point contrast, saturation; hook_strength): " + "; ".join(groups)]


def hook_gate(template: Template, clips: list[ClipInfo], cfg: Settings, fixed: dict[int, ClipInfo],
              ranked: list[list[ClipInfo]]) -> list[str]:
    """selection.json hook_in_use: slot 1 is offered only clips that show an identifiable product in use.

    The clips pass rules.hook_eligible and are ranked by hook role score. The role floor applies after this gate:
    a gated clip under it is a warning in check_role_score. When the footage has no such clip, the list is unchanged
    and a note says so."""
    if "hook_in_use" not in cfg.items or 0 in fixed or not ranked or not template.slots:
        return []
    from app.p4_planning.rules import hook_eligible

    rule, spec = cfg.get("hook_in_use"), template.slots[0]
    role, need = spec.score_role, spec.duration
    gated = [c for c in clips if hook_eligible(c.tags, rule) and c.length >= need
             and overlaps_excluded(c.start, c.end, c.excluded) is None]
    if not gated:
        return ["slot 1: no clip shows the product in use with an identifiable product; the hook list is unchanged "
                "(hook_in_use)"]
    gated.sort(key=lambda c: (-c.role_scores.get(role, 0.0), c.clip_id))
    before = [c.clip_id for c in ranked[0][:5]]
    ranked[0] = gated
    return [f"slot 1: only clips showing the product in use are offered ({', '.join(str(c.clip_id) for c in gated[:8])}"
            f"; before the gate: {', '.join(map(str, before))}) (hook_in_use)"]


def candidate_lists(template: Template, clips: list[ClipInfo], cfg: Settings | None = None,
                    fixed: dict[int, ClipInfo] | None = None, measure: MeasureFn | None = None,
                    distinct_words: dict[str, float] | None = None, openings: list[Opening] | None = None,
                    siblings: tuple[list, dict[int, int]] | None = None
                    ) -> tuple[list[list[ClipInfo]], list[str]]:
    """The five best per slot; if no plan with distinct clips exists among them (slots of similar roles share the
    same best clips), the lists grow one rank at a time until one does (Ç-15). A slot pinned by the brand kit
    (Ç-21) has its clip as the only candidate, and that clip is not offered to the other slots.
    With ``candidates.legal_pairs`` and a measurer, the lists are made pairwise legal instead (``legal_lists``).
    With ``ui_panel``, still UI or text panels are not offered for its roles (``no_panels``). With ``openings`` (the
    other plans of the set), the opening slot avoids their clips (``hook_variety``). With ``siblings`` (the set's
    ledger records and the project's scene ids), no slot repeats a sibling's opening or role footage
    (``set_variety``)."""
    cfg = cfg or load_settings("selection")
    fixed = fixed or {}
    k = cfg.get("candidates")["top_k"]
    pinned_ids = {c.clip_id for c in fixed.values()}
    min_len = callback_lengths(template)
    ranked = [[fixed[i]] if i in fixed else [c for c in ranked_for(s, clips, cfg, min_len=min_len.get(i))
                                             if c.clip_id not in pinned_ids]
              for i, s in enumerate(template.slots)]
    n = len(template.slots)
    notes: list[str] = stretch_members(ranked, cfg, fixed)  # the same few stretch clips in every list
    notes += no_panels(template, clips, cfg, fixed, pinned_ids, measure, ranked)
    notes += no_dark(template, cfg, fixed, measure, ranked)
    notes += concept_filters(template, cfg, fixed, measure, ranked)  # concept role filters and pairs
    notes += hook_gate(template, clips, cfg, fixed, ranked)  # the opening shows the product in use
    notes += hook_variety(ranked, openings or [], cfg, fixed)  # after the filters that re-rank
    if siblings is not None:  # set_variety (Ç-92)
        notes += set_filter(template, ranked, siblings[0], siblings[1], cfg, fixed)
    notes += hook_ties(template, ranked, cfg, fixed, measure)
    for i, spec in enumerate(template.slots):  # payoff_first: the callback repeats the hook's clip
        if spec.callback_of is not None and i not in fixed:
            ranked[i] = list(ranked[spec.callback_of])
    weak_notes, weak = weak_windows(template, cfg, fixed, measure, ranked)
    notes += weak_notes
    callback_weak(template, fixed, ranked, weak)
    if cfg.get("candidates").get("legal_pairs") and measure is not None:
        lists, legal_notes = legal_lists(template, ranked, k, measure, cfg, distinct_words, fixed, weak)
        return lists, notes + legal_notes
    cands = [r[:k] for r in ranked]
    if cfg.get("candidates").get("extend_if_infeasible"):
        longest = max((len(r) for r in ranked), default=0)
        kk = k
        while _matching_size(cands) < n and kk < longest:
            kk += 1
            cands = [r[:kk] for r in ranked]
        if kk > k:
            notes.append(f"candidate lists extended from {k} to {kk}: the {k} best clips of the slots overlap, so no "
                         "plan with distinct clips existed among them")
    return cands, notes


def stretch_members(ranked: list[list[ClipInfo]], cfg: Settings, fixed: dict[int, ClipInfo]) -> list[str]:
    """selection.json activity_stretch across the plan: per stretch, only the max_slots best members stay offered.

    The members that rank best in any slot's list (spread_sec apart) stay in every list, so the slots cannot together
    pick more; otherwise three slots could each be offered a different member of one stretch. Changes ``ranked``
    in place."""
    if "activity_stretch" not in cfg.items:
        return []
    ac = cfg.get("activity_stretch")
    best: dict[int, tuple[int, ClipInfo]] = {}
    for i, r in enumerate(ranked):
        if i in fixed:
            continue
        for pos, c in enumerate(r):
            if c.stretch and (c.clip_id not in best or pos < best[c.clip_id][0]):
                best[c.clip_id] = (pos, c)
    keep: dict[str, list[ClipInfo]] = {}
    for _, c in sorted(best.values(), key=lambda x: (x[0], x[1].clip_id)):
        for k in c.stretch:
            got = keep.setdefault(k, [])
            if len(got) < ac["max_slots"] and all(abs(c.start - o.start) >= ac["spread_sec"] for o in got):
                got.append(c)
    allowed = {c.clip_id for cs in keep.values() for c in cs}
    allowed = {cid for cid in allowed if all(cid in {c.clip_id for c in keep[k]} for k in best[cid][1].stretch)}
    dropped = sorted(cid for cid in best if cid not in allowed)
    if not dropped:
        return []
    for i, r in enumerate(ranked):
        if i not in fixed:
            r[:] = [c for c in r if not c.stretch or c.clip_id in allowed]
    return [f"activity stretch: clips {', '.join(map(str, sorted(allowed)))} are the only ones offered from "
            f"{', '.join(sorted(keep))} (at most {ac['max_slots']} per plan); clips "
            f"{', '.join(map(str, dropped))} are not offered"]


def concept_filters(template: Template, cfg: Settings, fixed: dict[int, ClipInfo], measure: MeasureFn | None,
                    ranked: list[list[ClipInfo]]) -> list[str]:
    """selection.json concept_rules (templates.json concepts): a role's candidates must meet the concept's role
    filter (rules.role_filter_ok; the measured still share only with a measurer); a slot left without
    one keeps its list, with a note. before_after: the after slot's candidates that have a before candidate of the
    same footage at least min_gap_sec earlier come first, and the before candidates that have such an after. Changes
    ``ranked`` in place; returns the notes (R8)."""
    cdef = concept_def(concept_of(template)) if "concept_rules" in cfg.items else None
    if not cdef:
        return []
    notes = []
    for i, spec in enumerate(template.slots):
        flt = (cdef.get("role_filters") or {}).get(spec.role)
        if not flt or i in fixed or not ranked[i]:
            continue
        keep = [c for c in ranked[i] if role_filter_ok(
            flt, c.hook_yes, c.speech,
            as_planned(i, spec, c, measure).measure if measure and "max_static_share" in flt else None)]
        cut = [c.clip_id for c in ranked[i] if c not in keep]
        if not keep:
            notes.append(f"slot {i + 1} ({spec.role}): no candidate fits the concept's {spec.role} "
                         f"({', '.join(f'{k} {v}' for k, v in flt.items())}); they stay offered (concept_rules)")
            continue
        if cut:
            notes.append(f"slot {i + 1} ({spec.role}): {len(cut)} candidate(s) do not fit the concept's {spec.role} "
                         f"({', '.join(f'{k} {v}' for k, v in flt.items())})"
                         + (f": {cut[:12]}" if cfg.get("concept_rules").get("role_filter_note") else "")
                         + " (concept_rules)")
        ranked[i] = keep
    ba = (cdef.get("pairs") or {}).get("before_after")
    if ba:
        roles = [s.role for s in template.slots]
        if ba["before"] in roles and ba["after"] in roles:
            bi, ai = roles.index(ba["before"]), roles.index(ba["after"])
            bin_ = {c.clip_id: as_planned(bi, template.slots[bi], c, None).in_point for c in ranked[bi]}
            ain = {c.clip_id: as_planned(ai, template.slots[ai], c, None).in_point for c in ranked[ai]}
            same_place = place_matcher(cfg)

            def pairs_with(a: ClipInfo, b: ClipInfo) -> bool:
                return a.media_id == b.media_id and a.clip_id != b.clip_id \
                    and ain[a.clip_id] >= bin_[b.clip_id] + ba["min_gap_sec"] - 1e-6 and same_place(b.tags, a.tags)
            if ai not in fixed:
                ok = [a for a in ranked[ai] if any(pairs_with(a, b) for b in ranked[bi])]
                ranked[ai] = ok + [a for a in ranked[ai] if a not in ok]
            if bi not in fixed:
                okb = [b for b in ranked[bi] if any(pairs_with(a, b) for a in ranked[ai])]
                ranked[bi] = okb + [b for b in ranked[bi] if b not in okb]
            n = sum(1 for a in ranked[ai] for b in ranked[bi] if pairs_with(a, b))
            notes.append(f"slots {bi + 1} (before) and {ai + 1} (after): {n} before/after pair(s) of the same place "
                         f"and footage at least {ba['min_gap_sec']:g} s apart; paired candidates first (concept_rules)")
    return notes


def callback_if_short(template: Template, clips: list[ClipInfo], cfg: Settings) -> Template:
    """templates.json callback only_when_short (Ç-58): keep the callback only when the library is short of clips.

    The callback is kept only when the library lacks fresh clips for the slots from its source slot to the end. A
    clip is fresh for them when it shows the product's last story stage (selection.json story_continuity,
    rules.slot_stage) and its role score reaches candidates.min_role_score for one of their roles. With enough such
    clips the callback is dropped and every slot gets its own clip."""
    from dataclasses import replace as _replace

    from app.p4_planning.rules import slot_stage

    cb = [(i, s) for i, s in enumerate(template.slots) if s.callback_of is not None and s.callback_distinct]
    if not cb or "story_continuity" not in cfg.items:
        return template
    st = cfg.get("story_continuity")["state"]
    last = len(st["stages"]) - 1
    j = cb[0][1].callback_of
    after = template.slots[j:]
    roles = {s.role for s in after}
    shortest = min(s.duration for s in after)
    min_rs = cfg.get("candidates")["min_role_score"]
    fresh = [c for c in clips if c.length >= shortest and max(c.role_scores.get(r, 0.0) for r in roles) >= min_rs
             and slot_stage(c.description, (c.tags or {}).get("product_part"), c.screen_shows, c.tags, st)[0] == last]
    if len(fresh) < len(after):
        return template
    slots = [_replace(s, callback_of=None, callback_distinct=False) if i in dict(cb) else s
             for i, s in enumerate(template.slots)]
    return _replace(template, slots=slots)


def distinct_window(spec: SlotSpec, c: ClipInfo, in_p: float, src: PlannedSlot | None) -> float:
    """A distinct callback of the same clip (Ç-58) takes the nearest window that does not overlap its source
    slot's (the clip's other part); ``in_p`` when there is none (rules callback_window then reports it)."""
    if not spec.callback_distinct or src is None or src.clip_id != c.clip_id:
        return in_p

    def clear(x: float) -> bool:
        return x + spec.duration <= src.in_point + 1e-6 or x >= src.out_point - 1e-6

    if clear(in_p):
        return in_p
    return next((x for x in in_point_grid(c, spec.duration, in_p) if clear(x)), in_p)


def callback_lengths(template: Template) -> dict[int, float]:
    """payoff_first: the hook and its callback slot share one clip, long enough for the longer of the two."""
    out: dict[int, float] = {}
    for i, s in enumerate(template.slots):
        if s.callback_of is not None:
            d = max(s.duration, template.slots[s.callback_of].duration)
            out[i] = out[s.callback_of] = d
    return out


def no_dark(template: Template, cfg: Settings, fixed: dict[int, ClipInfo], measure: MeasureFn | None,
            ranked: list[list[ClipInfo]]) -> list[str]:
    """selection.json dark_clip (PQ-13): a window darker than measure_labels.dark_max is not offered; a slot
    left without a candidate keeps its list and gets a note. Changes ``ranked`` in place; returns the notes."""
    if "dark_clip" not in cfg.items or not cfg.get("dark_clip").get("not_offered") or measure is None:
        return []
    dark_max = cfg.get("measure_labels")["dark_max"]
    before = [list(r) for r in ranked]
    notes = []
    for i, spec in enumerate(template.slots):
        if i in fixed:
            continue

        def dark(c: ClipInfo, i=i, spec=spec) -> bool:
            lu = (as_planned(i, spec, c, measure).measure or {}).get("luma_med")
            return lu is not None and lu < dark_max
        bad = [c.clip_id for c in ranked[i] if dark(c)]
        if not bad:
            continue
        kept = [c for c in ranked[i] if c.clip_id not in bad]
        if not kept:
            notes.append(f"slot {i + 1} ({spec.role}): every candidate is dark; they are offered (dark_clip)")
            continue
        ranked[i] = kept
        notes.append(f"slot {i + 1} ({spec.role}): dark candidate(s) {bad} not offered (dark_clip)")
    if notes and _matching_size(ranked) < len(template.slots) <= _matching_size(before):
        ranked[:] = before  # without the dark clips no plan with distinct clips exists: they stay offered
        return ["dark candidates stay offered: without them no plan with distinct clips exists (dark_clip)"]
    return notes


def no_panels(template: Template, clips: list[ClipInfo], cfg: Settings, fixed: dict[int, ClipInfo],
              pinned_ids: set[int], measure: MeasureFn | None, ranked: list[list[ClipInfo]]) -> list[str]:
    """selection.json ui_panel: a still UI or text panel (rules.is_ui_panel) is not offered for the listed roles
    (climax: the payoff is a moment of play, not a results screen). Brand-kit pins are exempt. A slot left without
    a candidate keeps its unfiltered list and gets a note. Changes ``ranked`` in place; returns the notes."""
    if "ui_panel" not in cfg.items:
        return []
    ui, ml = cfg.get("ui_panel"), cfg.get("measure_labels")
    notes = []
    for i, spec in enumerate(template.slots):
        if i in fixed or spec.role not in ui["roles"]:
            continue

        def keep(c: ClipInfo, i=i, spec=spec) -> bool:
            p = as_planned(i, spec, c, measure)
            return not is_ui_panel(c.tags, p.measure, ui, ml, c.description,
                                   overlay_hit(c, p.in_point, p.out_point))
        kept = [c for c in ranked_for(spec, clips, cfg, keep) if c.clip_id not in pinned_ids]
        removed = len([c for c in ranked[i] if not keep(c)])
        if not kept:
            notes.append(f"slot {i + 1} ({spec.role}): every candidate is a UI or text panel; the unfiltered list is "
                         "offered (ui_panel)")
            continue
        if removed:
            notes.append(f"slot {i + 1} ({spec.role}): {removed} UI or text panel candidate(s) not offered (ui_panel)")
        ranked[i] = kept
    return notes


def hazy_close(spec: SlotSpec, c: ClipInfo, in_p: float, cfg: Settings, measure: MeasureFn) -> str | None:
    """selection.json closing_action.crisp_sat_min: the closing before the end card must be as crisp as the hook.

    That part of the last slot holds the frames the viewer acts on. A median colour saturation below crisp_sat_min
    reads as fogged; luma contrast does not separate a game's distance fog, saturation does."""
    smin = cfg.get("closing_action").get("crisp_sat_min") if "closing_action" in cfg.items else None
    if smin is None or spec.role != "closing":
        return None
    sat = (measure(c.clip_id, in_p, round(min(c.end, in_p + visible_of(spec)), 3)) or {}).get("sat_med")
    if sat is None or sat >= smin:
        return None
    return f"hazy last frames before the end card (saturation {sat:.2f} < {smin:g})"


def weak_windows(template: Template, cfg: Settings, fixed: dict[int, ClipInfo], measure: MeasureFn | None,
                 ranked: list[list[ClipInfo]]) -> tuple[list[str], list[set[int]]]:
    """selection.json weak_window: candidates whose measured window opens hazy, or outside the roles of
    near_still_exempt_roles is near-still (rules.weak_window_reasons), or in action_roles show only a
    camera move without a product action (rules.no_action_reason), are moved below the
    other candidates, so they are offered only when too few others exist. UI or text panels (the slots' facts,
    rules.is_ui_panel) and brand-kit pins keep their rank. Changes ``ranked`` in place; returns the notes with each
    displaced candidate (one that ranked above the k-th steady candidate) and its reasons (R8), and per slot the ids
    of the weak candidates (legal_lists offers them only to a slot left without a steady legal candidate)."""
    weak: list[set[int]] = [set() for _ in template.slots]
    if "weak_window" not in cfg.items or measure is None:
        return [], weak
    ww, ml = cfg.get("weak_window"), cfg.get("measure_labels")
    ui = cfg.get("ui_panel") if "ui_panel" in cfg.items else None
    still_exempt = set(ww["near_still_exempt_roles"])
    k = cfg.get("candidates")["top_k"]
    notes = []
    for i, spec in enumerate(template.slots):
        if i in fixed:
            continue
        why: dict[int, list[str]] = {}
        for c in ranked[i]:
            m = as_planned(i, spec, c, measure).measure
            if ui is None or not is_ui_panel(c.tags, m, ui, ml, c.description):
                reasons = weak_window_reasons(m, ww, still=spec.role not in still_exempt,
                                              crisp=spec.role in ww.get("crisp_open_roles", []))
                if spec.role in ww["action_roles"] and (r := no_action_reason(c.tags, c.indicators, ww)):
                    reasons.append(r)
                bare = as_planned(i, spec, c, None)
                fit = bare.fit
                if i == len(template.slots) - 1 and fit is not None and not fit.get("ok"):
                    reasons.append("no action right before the end card (closing_action)")
                if i == len(template.slots) - 1 and (r := hazy_close(spec, c, bare.in_point, cfg, measure)):
                    reasons.append(r)
                still_max = cfg.get("still_window")["max_still_sec"] if "still_window" in cfg.items else None
                if still_max is not None and bare.still_sec is not None and bare.still_sec > still_max + 1e-6:
                    reasons.append(f"holds still {bare.still_sec:.1f} s (still_window)")
                if reasons:
                    why[c.clip_id] = reasons
        if not why:
            continue
        weak[i] = set(why)
        old = ranked[i]
        good = [c for c in old if c.clip_id not in why]
        cutoff = old.index(good[k - 1]) if len(good) >= k else len(old)
        hit = [c for c in old[:cutoff] if c.clip_id in why]
        ranked[i] = good + [c for c in old if c.clip_id in why]
        if hit:
            notes.append(f"slot {i + 1} ({spec.role}): " + "; ".join(
                f"clip {c.clip_id} {', '.join(why[c.clip_id])}" for c in hit)
                + f" — moved below the {len(good)} other candidate(s)"
                + (", still offered: too few others" if len(good) < k else "") + " (weak_window)")
    return notes, weak


def as_planned(i: int, spec: SlotSpec, c: ClipInfo, measure: MeasureFn | None, pinned: str | None = None
               ) -> PlannedSlot:
    """The slot window code would cut from clip ``c`` (T3.5 Editing rule 2 in point; closing action), measured."""
    in_p, _, fit = window_in(spec, c)
    out_p = round(min(c.end, in_p + spec.duration), 3)
    return PlannedSlot(index=i, sequence_index=spec.sequence_index, role=spec.role, clip_id=c.clip_id,
                       shot_id=c.shot_id, clip_start=c.start, clip_end=c.end, in_point=in_p, out_point=out_p,
                       min_sec=spec.min_sec, max_sec=spec.max_sec,
                       role_score=c.role_scores.get(spec.score_role, 0.0), tags=c.tags, valence=c.valence,
                       dominant_emotion=c.dominant_emotion,
                       measure=measure(c.clip_id, in_p, out_p) if measure else None, pinned=pinned,
                       beat=spec.beat, callback_of=spec.callback_of, callback_distinct=spec.callback_distinct,
                       number=spec.number, fit=fit,
                       still_sec=window_still(c, in_p, visible_of(spec)), media_id=c.media_id,
                       hook_yes=list(c.hook_yes), speech=c.speech, source=c.source, dup_group=c.dup_group,
                       sentences=list(c.sentences) if spec.source_audio else None, excluded=list(c.excluded),
                       stretch=c.stretch, description=c.description, screen_shows=c.screen_shows)


def legal_lists(template: Template, ranked: list[list[ClipInfo]], k: int, measure: MeasureFn | None,
                cfg: Settings, distinct_words: dict[str, float] | None = None,
                fixed: dict[int, ClipInfo] | None = None, weak: list[set[int]] | None = None
                ) -> tuple[list[list[ClipInfo]], list[str]]:
    """Pairwise-legal candidate lists (selection.json candidates.legal_pairs): no offered candidate breaks an
    error-level pair rule (clip used twice, same source shot across a cut, P5 a/c/d; ``rules.pair_conflicts``) with
    any candidate offered to another slot, so every combination the model can pick passes those checks.

    The model picks all slots in one answer, so the lists are built greedily before the call: brand-kit pins first,
    then one candidate per slot per round (slots with the fewest eligible clips first, each in role-score order), a
    candidate kept only if it conflicts with no candidate already kept elsewhere; up to ``k`` per slot. A slot left
    without a legal candidate gets its unfiltered best ``k`` (the earlier behaviour) and a note; check_plan stays
    the final check. ``weak`` (weak_windows, at the end of ``ranked``): a slot's weak candidates are offered only
    when no steady candidate of the slot is legal; the walk stops at them once the slot has a candidate."""
    fixed = fixed or {}
    n = len(template.slots)
    pair = concept_pair([s.role for s in template.slots], concept_def(concept_of(template)))  # (Ç-98)
    partner = {pair[0]: pair[1], pair[1]: pair[0]} if pair else {}
    weak = weak or [set() for _ in range(n)]
    weak_used = [False] * n
    kept: list[list[PlannedSlot]] = [[] for _ in range(n)]
    clips: list[list[ClipInfo]] = [[] for _ in range(n)]
    for i in fixed:
        kept[i].append(replace(as_planned(i, template.slots[i], ranked[i][0], measure, pinned="pin"),
                               pair_of=partner.get(i)))
        clips[i].append(ranked[i][0])
    ptr = [0] * n
    dropped = [0] * n
    active = [i for i in sorted(range(n), key=lambda i: (len(ranked[i]), i)) if i not in fixed]
    while active:
        nxt = []
        for i in active:
            while ptr[i] < len(ranked[i]):
                c = ranked[i][ptr[i]]
                if c.clip_id in weak[i] and kept[i] and not weak_used[i]:
                    ptr[i] = len(ranked[i])  # a steady legal candidate exists: the weak tail is not offered
                    break
                ptr[i] += 1
                ps = replace(as_planned(i, template.slots[i], c, measure), pair_of=partner.get(i))
                if any(pair_conflicts(ps, q, cfg, distinct_words) for j in range(n) if j != i for q in kept[j]):
                    dropped[i] += 1
                    continue
                kept[i].append(ps)
                clips[i].append(c)
                weak_used[i] = weak_used[i] or c.clip_id in weak[i]
                break
            if len(kept[i]) < k and ptr[i] < len(ranked[i]):
                nxt.append(i)
        active = nxt
    notes = []
    for i in range(n):
        if i in fixed:
            continue
        if not clips[i]:
            clips[i] = ranked[i][:k]
            notes.append(f"slot {i + 1} ({template.slots[i].role}): no candidate is legal next to the others (clip "
                         "twice, same shot or P5 same screen/place); its unfiltered best are offered and the plan "
                         "checks decide")
        elif dropped[i]:
            notes.append(f"slot {i + 1}: {dropped[i]} candidate(s) skipped that would repeat a screen, place, shot "
                         "or clip of another slot")
        if weak_used[i]:
            notes.append(f"slot {i + 1} ({template.slots[i].role}): no steady candidate is legal next to the others; "
                         f"weak candidate(s) {[c.clip_id for c in clips[i] if c.clip_id in weak[i]]} offered "
                         "(weak_window)")
    return clips, notes


@dataclass
class EditContext:
    """What the selection call needs for edit decisions: the catalog, the goal, the chosen concept."""
    catalog: Catalog
    goal: str
    profile: str | None
    concept: dict = field(default_factory=dict)
    claim_terms: list[str] = field(default_factory=list)
    concept_def: dict | None = None  # templates.json concepts entry of the chosen concept

    def slot_ctx(self, template: Template, i: int, text: str | None) -> SlotCtx:
        return SlotCtx(i + 1, template.slots[i].role, bool((text or "").strip()), i == len(template.slots) - 1)


def _param_schema(cat: Catalog, spec: dict) -> dict:
    if spec["type"] == "number":
        return {"type": "number"}
    if spec["type"] == "enum":
        vals = cat.enums.get(spec["values"], []) if isinstance(spec.get("values"), str) else list(spec["values"])
        return {"enum": vals}
    if spec["type"] == "bool":
        return {"type": "boolean"}
    return {"type": "string"}


def _pick_schema(cat: Catalog, names: list[str]) -> dict:
    """One alternative per catalog tool: its name and its own parameters (ranges are checked by code, so that an
    out-of-range value comes back to the model with a clear message). An accent (edit_tools.json) may carry its
    story-beat ``purpose``; non-accents (cut, ken_burns, headline, framing) have none."""
    alts = []
    for n in names:
        params = {k: _param_schema(cat, v) for k, v in (cat.tools[n].get("params") or {}).items()}
        props = {"tool": {"const": n},
                 "params": {"type": "object", "additionalProperties": False, "properties": params}}
        if cat.is_accent(n) and cat.purposes:
            props["purpose"] = {"enum": cat.purposes}
        alts.append({"type": "object", "additionalProperties": False, "required": ["tool"], "properties": props})
    return {"anyOf": alts} if alts else {"type": "null"}


def selection_schema(ec: EditContext | None = None) -> dict:
    slot_props: dict = {
        "slot": {"type": "integer"},
        "clip_id": {"type": "integer"},
        "rationale": {"type": "string"},
        "on_screen_text": {"type": "string"},
    }
    req = ["slot", "clip_id", "rationale", "on_screen_text"]
    top: dict = {"story": {"type": "string"}}
    top_req = ["story", "slots"]
    if ec is not None:  # edit decisions from the catalog
        cat = ec.catalog
        slot_props["edit"] = {
            "type": "object", "additionalProperties": False, "required": ["treatments", "transition_out"],
            "properties": {"treatments": {"type": "array",
                                          "items": _pick_schema(cat, tools_for(cat, SLOT, None, ec.goal))},
                           "transition_out": {"anyOf": [*_pick_schema(cat, tools_for(cat, BOUNDARY, None, ec.goal))
                                                        .get("anyOf", []), {"type": "null"}]},
                           "rationale": {"type": "string"}}}
        req.append("edit")
        top["video_edit"] = {"type": "object", "additionalProperties": False, "required": ["rationale"],
                             "properties": {"look": {"type": ["string", "null"]},
                                            **{f: {"type": ["boolean", "null"]} for f in VIDEO_FLAGS},
                                            "rationale": {"type": "string"}}}
        top_req.append("video_edit")
    top["slots"] = {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": req,
                                               "properties": slot_props}}
    return {"type": "object", "additionalProperties": False, "required": top_req, "properties": top}


def edit_prompt(template: Template, ec: EditContext) -> list[str]:
    """Concept and the catalog part of the prompt: tool descriptions and the code-filtered options per slot."""
    c = ec.concept or {}
    cat = ec.catalog
    prof = cat.profiles.get(ec.profile or "", {})
    lines = ["", "Concept (chosen earlier; build the video around it):",
             f"- one message: {c.get('message') or '(none given: derive one from the brief)'}",
             f"- hook approach: {c.get('hook_approach') or 'any'}",
             f"- arc: {c.get('arc') or c.get('goal_arc') or '(none)'}",
             f"- pacing: {template.source} · {len(template.slots)} slots, mean shot "
             f"{template.target_sec / max(1, len(template.slots)):.2f} s",
             f"- edit profile (look and whole-video choices; an empty treatments list keeps the slot clean): "
             f"{ec.profile or '(none)'}"
             + (f" ({prof.get('label', '')})" if prof else "")]
    lines += concept_lines(template, ec)
    lines += ["", "Edit tools (catalog v" + cat.version + "). Slot treatments:"]
    slot_tools = sorted({t for i in range(len(template.slots))
                         for t in tools_for(cat, SLOT, template.slots[i].role, ec.goal)})
    lines += describe_tools(cat, slot_tools)
    lines.append("Transitions (the boundary after a slot):")
    lines += describe_tools(cat, tools_for(cat, BOUNDARY, None, ec.goal))
    flags = [f for f in VIDEO_FLAGS if f in tools_for(cat, VIDEO, None, ec.goal)]
    lines.append("Whole video (video_edit; leave a key out or null to keep the profile's choice):")
    lines.append(f"- look: one of {cat.enums.get('$looks', [])}")
    lines += [f"- {f}: true or false ({cat.tools[f].get('hint', '')})" for f in flags]
    from app.p4_planning.treatments import uncounted

    lines.append(f"At most {cat.max_per_slot} treatments per slot ({', '.join(sorted(uncounted(cat)))} not counted).")
    budget = accent_budget_line(ec.goal) if cat.accents else None
    if budget:
        lines.append(budget)
    return lines


def concept_lines(template: Template, ec: EditContext) -> list[str]:
    """The chosen concept, its hook angle and the beat of every sequence (templates.json concepts, selection.json
    hook_angles, text_breath, text_coverage)."""
    cd = ec.concept_def
    if not cd:
        return []
    sel = load_settings("selection")
    angle = ec.concept.get("hook_angle")
    a = (sel.get("hook_angles")["angles"] if "hook_angles" in sel.items else {}).get(angle or "") or {}
    lines = [f"- concept: {ec.concept.get('concept')} ({cd['label']})"]
    if a:
        lines.append(f"- hook angle: {angle}: {a['label']}; the slot 1 headline must be {a['hint']}; never a "
                     "definition of the product (\"<name>, a <category>\", \"<name> is a …\")")
    lines.append("- beats (one headline per beat on one slot of its sequence; read in order, the headlines are one "
                 "message: setup → tension or turn → payoff → call to action):")
    seen: set[int] = set()
    for s in template.slots:
        if s.sequence_index in seen:
            continue
        seen.add(s.sequence_index)
        b = (cd.get("beats") or {}).get(s.role) or {}
        tools = ", ".join(b.get("tools") or []) or "none"
        lines.append(f"  - sequence {s.sequence_index + 1} ({s.role}) · {b.get('beat', s.role)}: {b.get('text', '')} "
                     f"· suggested devices: {tools}")
    lines += concept_rule_lines(cd)
    gap = sel.get("text_breath")["min_gap_sec"] if "text_breath" in sel.items else None
    cov = sel.get("text_coverage")["max_share"] if "text_coverage" in sel.items else None
    if gap is not None or cov is not None:
        lines.append(f"- headlines: at least {gap:g} s without text between two headlines (never on two neighbouring "
                     f"slots); text on at most {cov:.0%} of the video")
    return lines


def concept_rule_lines(cd: dict) -> list[str]:
    """What code checks for the concepts (selection.json concept_rules), said to the model."""
    lines = []
    if cd.get("text_roles"):
        lines.append(f"- headlines only on {', '.join(cd['text_roles'])}; every other slot stays without text (the "
                     "images and the music carry it)")
    if cd.get("source_audio_roles"):
        lines.append(f"- the {', '.join(cd['source_audio_roles'])} slots play the speaker's own words (speech clips): "
                     "their headline condenses what the speaker says in that clip, never a claim they do not make")
    pairs = cd.get("pairs") or {}
    if (ba := pairs.get("before_after")):
        lines.append(f"- the {ba['after']} clip (after) shows the same place as the {ba['before']} clip (before), "
                     f"from the same footage, at least {ba['min_gap_sec']:g} s later (the same place, transformed); "
                     "never two unrelated moments")
    if (st := pairs.get("steps")):
        lines.append(f"- the steps ({', '.join(st['roles'])}) from one footage keep the order they happen in")
    if (op := pairs.get("options")):
        lines.append(f"- options A and B ({', '.join(op['roles'])}) show different product parts; only the product's "
                     "own options, never another brand or a competitor's product")
    return lines


def text_limit(spec: SlotSpec, text_spec: dict | None = None, first: bool = False) -> int:
    """Characters a headline on this slot can have and still be fully readable on its own (PQ-5): the slot
    less the end card and the entry animation of the creative's text style (``text_spec``; render text_styles
    opaque_reading), at text_styles reading_time chars_per_sec; 0 = too short for any text."""
    sel = load_settings("selection")
    if "text_reading_time" not in sel.items:
        return int(sel.get("text_max_chars"))
    tcfg = load_settings("text_styles")
    rt = tcfg.get("reading_time")
    lead = entry_lead(text_spec or tcfg.get("style_defaults"), SAMPLE_TEXT, first, tcfg)
    avail = spec.duration - (spec.end_cut or 0.0) - lead
    if avail < rt["min_sec"] - 1e-6:
        return 0
    n = int(avail * rt["chars_per_sec"] + 1e-6)
    while n > 0 and reading_sec("x" * n, rt) > avail + 1e-6:
        n -= 1
    return min(n, int(sel.get("text_max_chars")))


def accent_budget_line(goal: str | None) -> str | None:
    """The code-generated "Accent budget" line of the render module (edit_tools.prompt_catalog, edit_tools.json
    accents)."""
    from app.p5_render.edit_tools import prompt_catalog

    return next((x for x in prompt_catalog(goal).splitlines() if x.startswith("Accent budget")), None)


def story_positions(template: Template) -> tuple[list[str], list[str]]:
    """Code-computed story position of each slot and of the cut after it (render edit_tools.positions)."""
    from app.p5_render.edit_tools import positions

    return positions([s.role for s in template.slots])


def beats_at(cat: Catalog, pos: str) -> list[str]:
    """Story-beat purposes that fit a position (edit_tools.json accents.purposes[*].at)."""
    return [k for k, v in (cat.accents.get("purposes") or {}).items() if pos in v.get("at", [])]


def _label_cfg(role: str) -> dict:
    """Measured-label thresholds; the P5 unchanged-screen label where the hold rule applies to the role."""
    sel = load_settings("selection")
    cfg = dict(sel.get("measure_labels"))
    if "rule_p5_same_screen" in sel.items:
        p5 = sel.get("rule_p5_same_screen")
        if role not in p5["hold_exempt_roles"]:
            cfg["max_hold_sec"] = p5["max_hold_sec"]
    return cfg


def build_prompt(template: Template, cands: list[list[ClipInfo]], brief: dict, purposes: dict[str, str],
                 measure: MeasureFn | None = None, pins: dict[int, tuple[str, int]] | None = None,
                 ec: EditContext | None = None, text_spec: dict | None = None) -> str:
    lines = [
        f"Product: {brief['product_name']} · Brand: {brief['brand_name']} · Category: {brief['category']}",
        f"Category terms: {json.dumps(brief.get('term_mapping') or {}, ensure_ascii=False)}",
        f"Campaign goal: {brief['goal']} · Channel: {brief['channel']} · Target length: {template.target_sec:g} s",
        f"Call to action (added by code in the closing): {brief.get('cta_text') or '(none)'}",
        f"Template source: {template.source}",
        "",
    ]
    if ec is not None:
        lines += edit_prompt(template, ec) + [""]
    lines.append("Slots and their candidates (choose exactly one candidate per slot):")
    spos, bpos = story_positions(template) if ec is not None and ec.catalog.accents else ([], [])
    for i, (spec, cs) in enumerate(zip(template.slots, cands, strict=True)):
        pin = (pins or {}).get(i)
        fixed = f" · FIXED by the user (brand-kit {pin[0]}): keep clip {pin[1]}" if pin else ""
        lines.append(f"\nslot {i + 1} · sequence {spec.sequence_index + 1} · role {spec.role} "
                     f"({purposes.get(spec.role, '')}) · length {spec.duration:.2f} s{fixed}")
        if "text_reading_time" in load_settings("selection").items:
            n = text_limit(spec, text_spec, i == 0)
            card = f" (the end card covers its last {spec.end_cut:.2f} s)" if spec.end_cut else ""
            lines.append(f"  on-screen text: at most {n} characters{card}" if n else
                         f"  on-screen text: none (too short to read){card}")
        if spec.number:  # G6 / G3: the number is a chip; a step run numbers each slot (templates.json numbered_by)
            lines.append(f"  step {spec.number}: code shows {spec.number} as a chip next to this sequence's headline; "
                         "write only the keyword")
        if spec.callback_of is not None and spec.callback_distinct:
            lines.append(f"  CALLBACK of slot {spec.callback_of + 1}: code repeats slot {spec.callback_of + 1}'s clip "
                         "here, another part of it (the library has too few fresh clips for these slots); answer "
                         "with the same clip_id")
        elif spec.callback_of is not None:
            lines.append(f"  CALLBACK of slot {spec.callback_of + 1}: code repeats slot {spec.callback_of + 1}'s clip "
                         f"here (the reward again, now earned); answer with the same clip_id")
        if ec is not None:
            allowed = ", ".join(tools_for(ec.catalog, SLOT, spec.role, ec.goal)) or "none"
            last = " · last slot: transition_out must be null" if i == len(template.slots) - 1 else ""
            lines.append(f"  treatments allowed: {allowed}{last}")
            if spos:
                here = ", ".join(beats_at(ec.catalog, spos[i])) or "none"
                cut = (f" · cut after it: {bpos[i]} (beats: {', '.join(beats_at(ec.catalog, bpos[i])) or 'none'})"
                       if i < len(bpos) else "")
                lines.append(f"  story position: {spos[i]} (beats: {here}){cut}")
        for c in cs:
            t = c.tags
            meas = ""
            if measure is not None:
                in_p, _, _ = window_in(spec, c)
                meas = " · " + label_text(measure(c.clip_id, in_p, round(min(c.end, in_p + spec.duration), 3)),
                                          _label_cfg(spec.role))
            lines.append(
                f"  - clip_id {c.clip_id} · source shot {source_label(c)} · "
                f"role score {c.role_scores.get(spec.score_role, 0.0):.2f} · "
                f"scale {t.get('scale')} · camera {t.get('camera')} · direction {t.get('direction')} · "
                f"product part: {t.get('product_part')} · setting: {t.get('setting')} · valence {c.valence} · "
                f"emotion {c.dominant_emotion} · hook types: {', '.join(c.hook_yes) or 'none'} · "
                f"length {c.length:.2f} s{meas}{screen_label(c)}{state_label(c)} · {c.description}")
    return "\n".join(lines)


def state_label(c: ClipInfo) -> str:
    """G7 (selection.json story_continuity): the product state the clip ends in (the observed state tags,
    else the description stages; rules.slot_stage), so the model can keep a how-to moving forward. Nothing when
    none is observed."""
    from app.p4_planning.rules import slot_stage

    sel = load_settings("selection")
    if "story_continuity" not in sel.items:
        return ""
    st = sel.get("story_continuity")["state"]
    k, _, _ = slot_stage(c.description, (c.tags or {}).get("product_part"), c.screen_shows, c.tags, st)
    return f" · product state: {st['stages'][k]['name'].replace('_', ' ')}" if k is not None else ""


def screen_label(c: ClipInfo) -> str:
    """The candidate line's screen observation (analysis screen_content.screen_shows): what a visible device
    screen shows and its orientation. Nothing when no screen is visible or the clip predates the field (unknown)."""
    ss = c.screen_shows or {}
    if not ss.get("value") or ss["value"] == "no_screen_visible":
        return ""
    o = ss.get("orientation")
    return f" · screen shows: {ss['value'].replace('_', ' ')}" + (f" ({o})" if o and o != "n/a" else "")


def pin_mode(cfg: Settings, name: str) -> str:
    """selection.json brand_pins: "fixed" (the pin is the slot's only candidate, Ç-21) or "candidate".

    A candidate pin is never forced: its clip competes like any other and is used only if it is among the slot's
    offered candidates. Without the item every pin is fixed."""
    return (cfg.get("brand_pins") if "brand_pins" in cfg.items else {}).get(name, "fixed")


def pin_offer_notes(pins: dict[int, tuple[str, int]], cands: list[list[ClipInfo]], template: Template,
                    clips: list[ClipInfo], cfg: Settings | None = None, measure: MeasureFn | None = None
                    ) -> list[str]:
    """Candidate-mode pins (slot index → (pin name, clip id)): whether each pinned clip is offered for its slot
    (the editor may choose it) or dropped, with every reason that applies: role score below the threshold, a UI or
    text panel (ui_panel), shorter than the slot, another clip of its source shot ranks higher, or its rank."""
    cfg = cfg or load_settings("selection")
    min_rs = cfg.get("candidates")["min_role_score"]
    ui = cfg.get("ui_panel") if "ui_panel" in cfg.items else None
    by_id = {c.clip_id: c for c in clips}
    notes = []
    for i, (name, cid) in sorted(pins.items()):
        spec = template.slots[i]
        offered = [c.clip_id for c in cands[i]]
        if cid in offered:
            notes.append(f"brand-kit {name} clip {cid}: offered for slot {i + 1} ({spec.role}) at rank "
                         f"{offered.index(cid) + 1} of {len(offered)}; not forced, the editor may choose it "
                         "(selection.json brand_pins)")
            continue
        c = by_id.get(cid)
        score = c.role_scores.get(spec.role, 0.0) if c else 0.0
        why = [f"{spec.role} role score {score:.2f}" + (f" < {min_rs:g}" if score < min_rs else "")]
        if c is not None:
            if ui is not None and spec.role in ui["roles"]:
                p = as_planned(i, spec, c, measure)
                if is_ui_panel(c.tags, p.measure, ui, cfg.get("measure_labels"), c.description,
                               overlay_hit(c, p.in_point, p.out_point)):
                    why.append("a UI or text panel (ui_panel)")
            if c.length < spec.duration:
                why.append(f"{c.length:.2f} s, shorter than the {spec.duration:.2f} s slot")
            ranked = ranked_for(spec, clips, cfg)
            ids = [x.clip_id for x in ranked]
            if cid in ids:
                why.append(f"rank {ids.index(cid) + 1}")
            elif score >= min_rs and c.length >= spec.duration:
                why.append("another clip of its source shot ranks higher")
        notes.append(f"brand-kit {name} clip {cid} not used for slot {i + 1}: {'; '.join(why)}; not among the "
                     f"{len(offered)} candidates offered (selection.json brand_pins)")
    return notes


def pin_of(pins: dict[int, tuple[str, int]] | None, index: int, clip_id: int) -> str | None:
    p = (pins or {}).get(index)
    return p[0] if p and p[1] == clip_id else None


def to_planned(template: Template, answer: dict, by_id: dict[int, ClipInfo], measure: MeasureFn | None = None,
               pins: dict[int, tuple[str, int]] | None = None) -> list[PlannedSlot]:
    picked = {int(s["slot"]): s for s in answer.get("slots", [])}
    fill_callbacks(template, answer)
    out = []
    for i, spec in enumerate(template.slots):
        a = picked.get(i + 1)
        if a is None or int(a["clip_id"]) not in by_id:
            continue
        c = by_id[int(a["clip_id"])]
        in_p, _, fit = window_in(spec, c)
        moved = distinct_window(spec, c, in_p, next((p for p in out if p.index == spec.callback_of), None))
        if moved != in_p:
            in_p, fit = moved, None
        out_p = round(min(c.end, in_p + spec.duration), 3)
        out.append(PlannedSlot(index=i, sequence_index=spec.sequence_index, role=spec.role, clip_id=c.clip_id,
                               shot_id=c.shot_id, clip_start=c.start, clip_end=c.end, in_point=in_p, out_point=out_p,
                               min_sec=spec.min_sec, max_sec=spec.max_sec,
                               role_score=c.role_scores.get(spec.score_role, 0.0), tags=c.tags, valence=c.valence,
                               dominant_emotion=c.dominant_emotion, on_screen_text=a.get("on_screen_text") or None,
                               measure=measure(c.clip_id, in_p, out_p) if measure else None,
                               pinned=pin_of(pins, i, c.clip_id), edit=a.get("edit"), beat=spec.beat,
                               callback_of=spec.callback_of, callback_distinct=spec.callback_distinct,
                               number=spec.number, fit=fit,
                               still_sec=window_still(c, in_p, visible_of(spec)), media_id=c.media_id,
                               hook_yes=list(c.hook_yes), speech=c.speech, source=c.source,
                               dup_group=c.dup_group, sentences=list(c.sentences) if spec.source_audio else None,
                               excluded=list(c.excluded), stretch=c.stretch, description=c.description,
                               screen_shows=c.screen_shows))
    return out


def fill_callbacks(template: Template, answer: dict) -> None:
    """payoff_first: code puts the hook's clip in its callback slot (whatever the answer says there)."""
    picked = {s.get("slot"): s for s in answer.get("slots", []) if isinstance(s, dict)}
    for i, spec in enumerate(template.slots):
        a, src = picked.get(i + 1), picked.get((spec.callback_of or 0) + 1)
        if spec.callback_of is not None and a is not None and src is not None and "clip_id" in src:
            a["clip_id"] = src["clip_id"]


def validate_edits(answer: dict, template: Template, ec: EditContext) -> list[str]:
    """Every edit pick must come from the catalog options for its slot, role and goal (code)."""
    errs = validate_video_edit(ec.catalog, answer.get("video_edit") or {}, ec.goal)
    edits = []
    for s in answer.get("slots", []):
        n = s.get("slot")
        if not isinstance(n, int) or not 1 <= n <= len(template.slots):
            continue
        errs += validate_slot_edit(ec.catalog, s.get("edit"), ec.slot_ctx(template, n - 1, s.get("on_screen_text")),
                                   ec.goal, ec.claim_terms)
        edits.append(s.get("edit"))
    return errs + per_video_errors(ec.catalog, edits)


def clean_edits(answer: dict, template: Template, ec: EditContext) -> list[str]:
    """After the last correction round: drop invalid picks, keep the clip choice (warning)."""
    dropped: list[str] = []
    ordered = sorted((s for s in answer.get("slots", []) if isinstance(s.get("slot"), int)
                      and 1 <= s["slot"] <= len(template.slots)), key=lambda s: s["slot"])
    for s in ordered:
        s["edit"], d = clean_slot_edit(ec.catalog, s.get("edit"),
                                       ec.slot_ctx(template, s["slot"] - 1, s.get("on_screen_text")), ec.goal,
                                       ec.claim_terms)
        dropped += d
    dropped += enforce_per_video(ec.catalog, [s.get("edit") for s in ordered])
    ve = answer.get("video_edit") or {}
    video, d = clean_video_edit(ec.catalog, ve, ec.goal)
    answer["video_edit"] = {**video, "rationale": str(ve.get("rationale") or "").strip()}
    return dropped + d


def validate_selection(answer: dict, template: Template, cands: list[list[ClipInfo]], schema: dict,
                       ec: EditContext | None = None) -> list[str]:
    errs = [f"schema: {e.message}" for e in Draft202012Validator(schema).iter_errors(answer)]
    if errs:
        return errs
    seen: set[int] = set()
    for s in answer["slots"]:
        n = s["slot"]
        if not 1 <= n <= len(template.slots):
            errs.append(f"slot {n} does not exist (slots are 1–{len(template.slots)})")
            continue
        if n in seen:
            errs.append(f"slot {n} answered twice")
        seen.add(n)
        allowed = [c.clip_id for c in cands[n - 1]]
        if s["clip_id"] not in allowed and template.slots[n - 1].callback_of is None:
            errs.append(f"slot {n}: clip_id {s['clip_id']} is not one of its candidates {allowed}")
        if not s["rationale"].strip():
            errs.append(f"slot {n}: rationale is empty")
    missing = sorted(set(range(1, len(template.slots) + 1)) - seen)
    if missing:
        errs.append(f"every slot needs a clip; missing slots {missing}")
    if ec is not None:
        errs += [f"edit: {e}" for e in validate_edits(answer, template, ec)]
    return errs


def correction_message(errs: list[str], issues: list[Issue], text_fix: list[Issue] | None = None) -> str:
    lines = ["Your answer has errors. Fix them and return the complete JSON again (all slots)."]
    lines += [f"- {e}" for e in errs]
    lines += [f"- {i.rule}: {i.message}" for i in retry_issues(issues)]  # v1.80: blocking and advisory_retry
    lines += correction_lines(text_fix or [])
    return "\n".join(lines)


@dataclass
class SelectionResult:
    answer: dict
    planned: list[PlannedSlot]
    issues: list[Issue]
    validation_errors: list[str]
    rounds: int
    logs: list[str]
    model_version: str
    dropped_edits: list[str] = field(default_factory=list)


def select_clips(provider: LLMProvider, instruction: str, template: Template, cands: list[list[ClipInfo]],
           brief: dict, category_terms: list[str], max_tokens: int, rounds: int,
           purposes: dict[str, str], measure: MeasureFn | None = None,
           pins: dict[int, tuple[str, int]] | None = None, ec: EditContext | None = None,
           distinct_words: dict[str, float] | None = None, context: Callable[[str], str] | None = None,
           text_check: Callable[[list[PlannedSlot]], list[Issue]] | None = None,
           correct_text: bool = False, end_card: dict | None = None,
           plan_ctx: dict | None = None) -> SelectionResult:
    """``context`` appends the brief context block to the prompt (None leaves it unchanged); ``text_check``
    adds the fact-check warnings of the on-screen texts, sent back in the correction rounds when ``correct_text``;
    ``end_card`` (the end card inside the closing) is used by the plan check text_reading_time; ``plan_ctx``
    ({"concept": {"concept", "hook_angle"}, "text_spec"}) by the concept and text checks."""
    schema = selection_schema(ec)
    by_id = {c.clip_id: c for cs in cands for c in cs}
    pctx = plan_ctx or {}
    ckw = {"end_card": end_card, "concept": pctx.get("concept"), "text_spec": pctx.get("text_spec")}
    if "hook_in_use" in load_settings("selection").items:  # the gate errs only when the footage can do it
        from app.p4_planning.rules import hook_eligible

        hk = load_settings("selection").get("hook_in_use")
        ckw["in_use_footage"] = any(hook_eligible(c.tags, hk) for cs in cands for c in cs)
    prompt = build_prompt(template, cands, brief, purposes, measure, pins, ec, pctx.get("text_spec"))
    parts = [TextPart(context(prompt) if context else prompt)]
    history: list[tuple[str, str]] = []
    logs: list[str] = []
    for attempt in range(rounds + 1):
        res = provider.complete_json(system=instruction, parts=parts, schema=schema, max_tokens=max_tokens, task=TASK,
                                     history=history)
        if res.log_path:
            logs.append(res.log_path)
        verrs = validate_selection(res.data, template, cands, schema, ec)
        schema_ok = not any(e.startswith("schema:") for e in verrs)
        planned = to_planned(template, res.data, by_id, measure, pins) if schema_ok else []
        issues = check_plan(planned, template.target_sec, category_terms, distinct_words=distinct_words,
                            **ckw) if planned else []
        if planned and text_check is not None:
            issues += text_check(planned)
        text_fix = [i for i in issues if i.rule == TEXT_RULE] if correct_text else []
        if (not verrs and not retry_issues(issues) and not text_fix) or attempt == rounds:
            dropped: list[str] = []
            if ec is not None and schema_ok:
                dropped = clean_edits(res.data, template, ec)
                verrs = [e for e in verrs if not e.startswith("edit: ")]
                planned = to_planned(template, res.data, by_id, measure, pins)
                issues = check_plan(planned, template.target_sec, category_terms, distinct_words=distinct_words,
                                    **ckw)
                if text_check is not None:
                    issues += text_check(planned)
            return SelectionResult(res.data, planned, issues, verrs, attempt, logs, res.model_version, dropped)
        history.append((res.raw_text, correction_message(verrs, issues, text_fix)))
    raise AssertionError("unreachable")  # pragma: no cover
