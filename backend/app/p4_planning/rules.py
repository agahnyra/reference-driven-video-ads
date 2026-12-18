"""Table 3.5 editing rules 1–6, plan checks and selection-priority checks (pure, no I/O).

Every issue names its rule, level (error / warning), the slots it concerns, a message and the source of the
rule from ``selection.json``. Errors go back to the model (at most twice) and block approval; warnings are
shown in the storyboard.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field, replace

from app.core.rules import RuleConfigError, Settings, load_settings
from app.p4_planning.template import concept_def


@dataclass
class PlannedSlot:
    index: int  # position in the whole plan (0-based)
    sequence_index: int
    role: str
    clip_id: int
    shot_id: int
    clip_start: float
    clip_end: float
    in_point: float
    out_point: float
    min_sec: float
    max_sec: float
    role_score: float
    tags: dict = field(default_factory=dict)
    valence: str | None = None
    dominant_emotion: str | None = None
    on_screen_text: str | None = None
    measure: dict | None = None  # measured window (motion, luma, dark lead-in, vertical fit)
    pinned: str | None = None  # "intro" / "outro" fixed by the project brand kit (Ç-21)
    edit: dict | None = None  # edit decisions (treatments, transition_out) from the catalog
    rationale_for_clip: int | None = None  # clip the model wrote the edit rationale for (None = this clip)
    beat: str | None = None  # concept beat of the slot's sequence (template SlotSpec.beat)
    callback_of: int | None = None  # payoff_first callback: repeats the clip of that slot on purpose
    callback_distinct: bool = False  # the callback must show another window of that clip (Ç-58)
    number: int | None = None  # three_reasons: the number its sequence's headline starts with
    fit: dict | None = None  # closing_action stats of the visible closing window (closing_stats)
    still_sec: float | None = None  # PQ-7: longest still run of the visible window (still_run; None unknown)
    media_id: int | None = None  # the clip's footage (concept_rules pairs and steps compare it)
    hook_yes: list[str] | None = None  # observed hook types of the clip (concept_rules role filters)
    speech: bool | None = None  # analysis L5 speech clip (None unknown; concept_rules role filters)
    source: tuple | None = None  # (shot_id, window start) of a long take (long_footage); None = the shot
    dup_group: int | None = None  # analysis L6 near-duplicate group (None = no duplicate)
    sentences: list[tuple[float, float]] | None = None  # a source-audio slot's spoken sentences (media s)
    excluded: list[tuple[float, float]] | None = None  # MEDIA.exclusions spans of the slot's media (media s)
    stretch: tuple[str, ...] = ()  # activity stretches the clip belongs to (activity_stretches)
    description: str | None = None  # G7: the observed clip description (state_continuity reads it)
    screen_shows: dict | None = None  # G7: analysis screen_content.screen_shows (state_continuity); None unknown
    pair_of: int | None = None  # before_after partner slot (Ç-98; concept_beats.pair_exempt; code fills it)

    @property
    def length(self) -> float:
        return round(self.out_point - self.in_point, 3)


@dataclass(frozen=True)
class Issue:
    rule: str
    level: str
    slots: list[int]
    message: str
    source: str
    ref: str

    def as_dict(self) -> dict:
        return asdict(self)


def stop_words(cfg: Settings, category_terms: list[str]) -> set[str]:
    tm = cfg.get("text_match")
    stop = {w.lower() for w in tm["stopwords"]}
    if tm.get("add_category_terms"):
        for t in category_terms:
            stop.update(_words(t))
    return stop


def distinct_setting_words(tags: list[dict], stop: set[str], max_df: float) -> dict[str, float]:
    """Setting-tag words used by at most ``max_df`` of the library's clips (editor rule P5, same place).

    A rare word such as 'market' names one place or screen; frequent ones ('gameplay', 'interface') do not."""
    if not tags:
        return {}
    df = Counter(w for t in tags for w in _words((t or {}).get("setting") or "") - stop)
    return {w: round(n / len(tags), 4) for w, n in sorted(df.items()) if n / len(tags) <= max_df}


class _Ctx:
    def __init__(self, cfg: Settings, category_terms: list[str]):
        self.cfg = cfg
        tm = cfg.get("text_match")
        self.min_jaccard = float(tm["min"])
        self.stop = stop_words(cfg, category_terms)
        self.issues: list[Issue] = []

    def add(self, key: str, level: str, slots: list[int], message: str, rule: str | None = None) -> None:
        self.issues.append(Issue(rule or key, level, slots, message, self.cfg.source(key), self.cfg.ref(key)))

    def same(self, a: str | None, b: str | None) -> bool:
        """Free-text tags (product part, setting) match when their word sets overlap enough."""
        if not a or not b:
            return False
        wa, wb = _words(a) - self.stop, _words(b) - self.stop
        if not wa or not wb:
            return a.strip().lower() == b.strip().lower()
        return len(wa & wb) / len(wa | wb) >= self.min_jaccard


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _tag(s: PlannedSlot, key: str) -> str | None:
    v = s.tags.get(key)
    return v if isinstance(v, str) and v else None


def in_use(tags: dict | None, rule: dict) -> bool:
    """Whether the clip shows the product doing its job (selection.json hook_in_use).

    The first of ``rule["tags"]`` the clip has answers "yes": the analysis clip_state tag product_in_use, else the
    category's phone_mounted."""
    for k in rule["tags"]:
        v = (tags or {}).get(k)
        if isinstance(v, str) and v:
            return v == "yes"
    return False


def hook_eligible(tags: dict | None, rule: dict) -> bool:
    """Slot 1 may use the clip: it shows the product in use and the product is identifiable (analysis
    product_identifiable not in rule["not_identifiable"])."""
    return in_use(tags, rule) and (tags or {}).get(rule["identifiable_tag"]) not in rule["not_identifiable"]


def hook_in_use_issues(c: _Ctx, ordered: list[PlannedSlot], rule: dict, footage: bool | None) -> None:
    """Check that the opening shows the product in use (selection.json hook_in_use).

    At least min_sec of the first head_sec comes from clips that show the product in use, and slot 1 shows an
    identifiable product. ``footage`` True (the library has such a clip) gives the configured level, False a
    warning, None (unknown) a warning; with None the check is skipped when no clip of the plan carries the tags,
    since there is no clip_state observation to judge."""
    if not ordered:
        return
    keys = [*rule["tags"], rule["identifiable_tag"]]
    if footage is None and not any(k in (s.tags or {}) for s in ordered for k in keys):
        return
    t, got = 0.0, 0.0
    for s in ordered:
        if t >= rule["head_sec"]:
            break
        if in_use(s.tags, rule):
            got += min(t + s.length, rule["head_sec"]) - t
        t += s.length
    level = rule["level"] if footage else "warning"  # None: not known whether the footage can do it
    if got < rule["min_sec"] - 1e-6:
        c.add("hook_in_use", level, [ordered[0].index],
              f"the first {rule['head_sec']:g} s show the product in use for {got:.2f} s (at least "
              f"{rule['min_sec']:g} s: a clip tagged {' or '.join(rule['tags'])} = yes, e.g. the phone on the "
              "holder); open on the product doing its job, not on a part in the hand"
              + ("" if footage is not False else " (no such clip in the footage)"), rule="hook_in_use")
    first = ordered[0]
    if (first.tags or {}).get(rule["identifiable_tag"]) in rule["not_identifiable"]:
        c.add("hook_in_use", level, [first.index],
              f"slot 1: the product is not identifiable in clip {first.clip_id} ({rule['identifiable_tag']} = "
              f"{first.tags.get(rule['identifiable_tag'])}); a stranger cannot tell what it is", rule="hook_in_use")


def is_static(m: dict | None, ml: dict) -> bool:
    """Measured static shot: low mean motion, or most frame steps static (a menu with a short animation)."""
    if not m:
        return False
    if m["motion"] < ml["static_max"]:
        return True
    return "static_share" in m and "static_share_min" in ml and m["static_share"] >= ml["static_share_min"]


def is_ui_panel(tags: dict | None, m: dict | None, ui: dict, ml: dict, description: str | None = None,
                overlay: bool = False) -> bool:
    """Whether a clip is a still UI or text panel (selection.json ui_panel).

    It is one when the observed main subject (product_part) names a panel (menu, popup, summary, screen, tooltip …),
    the observed clip description names an overlay drawn over the gameplay (description_words, e.g. a tile tooltip),
    the observed setting is UI-like and the measured window is static (is_static), or the caller found an observed
    overlay span inside the window (``overlay``). Observation by the model, decision by code."""
    if overlay:
        return True
    t = tags or {}
    if _words(t.get("product_part") or "") & set(ui["product_part_words"]):
        return True
    if description and _words(description) & set(ui.get("description_words") or []):
        return True
    return bool(_words(t.get("setting") or "") & set(ui["setting_words"])) and is_static(m, ml)


def weak_window_reasons(m: dict | None, ww: dict, still: bool = True, crisp: bool = False) -> list[str]:
    """Measured reasons a slot window reads as weak footage (selection.json weak_window; code).

    Near-still (only when ``still``; a role that may hold an image is exempt): most frame steps are still
    (static_share ≥ near_still_share_min), even when one short move at the cut lifts the mean motion, or most steps
    after a leading camera-move step are still (static_share_settled, editing.settled_still_share). Hazy in-point:
    the in-point's spatial contrast is below head_contrast_max and below head_contrast_ratio_max × the contrast of
    the rest of the window (it opens in haze or fog, then clears)."""
    if not m:
        return []
    out = []
    ss, settled = m.get("static_share"), m.get("static_share_settled")
    if still and ss is not None and ss >= ww["near_still_share_min"]:
        out.append(f"near-still ({ss:.0%} of frame steps still ≥ {ww['near_still_share_min']:.0%})")
    elif still and settled is not None and settled >= ww["near_still_share_min"]:
        out.append(f"near-still after the move at the cut ({settled:.0%} of the frame steps after it still ≥ "
                   f"{ww['near_still_share_min']:.0%})")
    ch, cr = m.get("contrast_head"), m.get("contrast_rest")
    if ch is not None and cr and ch < ww["head_contrast_max"] and ch < ww["head_contrast_ratio_max"] * cr:
        out.append(f"hazy in-point (contrast {ch:.3f} < {ww['head_contrast_max']:g} and {ch / cr:.0%} of the rest "
                   f"of the window < {ww['head_contrast_ratio_max']:.0%})")
    elif crisp and ch is not None and ch < ww["head_contrast_max"]:  # the first image of the video must be crisp
        out.append(f"soft opening (in-point contrast {ch:.3f} < {ww['head_contrast_max']:g})")
    return out


def no_action_reason(tags: dict | None, indicators: dict | None, ww: dict) -> str | None:
    """Report a clip that shows only camera motion and no product action (selection.json weak_window).

    That is a clip whose observed camera is a move that follows no subject (camera_only, e.g. a zoom) and whose
    image does not show the product working (action_indicator answered "no"). Observations by the model, decision
    by code; a clip without the tag or the answer is not judged."""
    cam = (tags or {}).get("camera")
    ans = (indicators or {}).get(ww["action_indicator"])
    if cam in ww["camera_only"] and ans == "no":
        return f"camera move without a product action (camera {cam}, {ww['action_indicator']} no)"
    return None


def sig_dist(a: list[float], b: list[float]) -> float:
    """Mean absolute difference of two frame signatures (screens.py; CIELAB thumbnails, 0–255 scale)."""
    if not a or len(a) != len(b):
        return float("inf")
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)


def mid_dark_share(m: dict | None) -> float:
    """Share of dark frames inside the window beyond a dark lead-in at its start (measure.py dark_share)."""
    if not m or "dark_share" not in m:
        return 0.0
    win = m.get("window_sec") or 0.0
    lead = (m.get("dark_lead_sec", 0.0) / win) if win > 0 else 0.0
    return max(0.0, round(m["dark_share"] - lead, 3))


def p5_cut(a: PlannedSlot, b: PlannedSlot, p5: dict) -> float | None:
    """P5(a): distance of the frames that meet at the cut a→b when below the limit, else None (pins skipped)."""
    ma, mb = a.measure or {}, b.measure or {}
    if a.pinned or b.pinned or "sig_last" not in ma or "sig_first" not in mb:
        return None
    dd = sig_dist(ma["sig_last"], mb["sig_first"])
    return dd if dd < p5["same_screen_max_dist"] else None


def p5_again(a: PlannedSlot, b: PlannedSlot, p5: dict) -> float | None:
    """P5(c): median-frame distance of two non-adjacent slots when below the limit, else None."""
    ma, mb = a.measure or {}, b.measure or {}
    # a brand-kit pin stays in the comparison: the other slot must not repeat the pinned screen
    if "same_screen_repeat_dist" not in p5 or (a.pinned and b.pinned) or "sig_med" not in ma or "sig_med" not in mb:
        return None
    dd = sig_dist(ma["sig_med"], mb["sig_med"])
    return dd if dd < p5["same_screen_repeat_dist"] else None


def p5_place(a: PlannedSlot, b: PlannedSlot, p5: dict, distinct_words: dict[str, float] | None
             ) -> tuple[list[str], float] | None:
    """P5(d): (shared rare setting words, visual distance) of two non-adjacent slots of different sequences that show
    the same place, else None."""
    ma, mb = a.measure or {}, b.measure or {}
    if ("same_place_max_df" not in p5 or not distinct_words or (a.pinned and b.pinned)
            or a.sequence_index == b.sequence_index or "sig_med" not in ma or "sig_med" not in mb):
        return None
    shared = sorted((_words(_tag(a, "setting") or "") & _words(_tag(b, "setting") or "")) & set(distinct_words))
    dd = sig_dist(ma["sig_med"], mb["sig_med"])
    if shared and dd < p5["same_place_visual_dist"] and dd >= p5.get("same_screen_repeat_dist", 0):
        return shared, dd
    return None


def source_key(shot_id: int, source: tuple | None) -> tuple:
    """The diversity and rule 3 source of a clip (selection.json long_footage).

    Its long-take window when analysis split the shot (source = (shot_id, window start)), else its shot."""
    return source if source is not None else (shot_id, None)


def same_source(a, b) -> bool:
    return source_key(a.shot_id, getattr(a, "source", None)) == source_key(b.shot_id, getattr(b, "source", None))


def part_words(part: str | None, stop: set[str]) -> set[str]:
    """The words of an observed product part (selection.json activity_stretch).

    Lower case, a plural s dropped ("slots" -> "slot"), stopwords left out."""
    words = re.findall(r"[a-z]+", (part or "").lower())
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words} - stop


def activity_stretches(clips: list[tuple[int, int, float, str | None]], cfg: dict) -> dict[int, tuple[str, ...]]:
    """Map each clip to the activity stretches it belongs to (selection.json activity_stretch).

    ``clips`` are (clip_id, media_id, start, product_part). In one media's clips in time order, a part word carried
    by >= min_clips clips that fill >= min_density of the range between its first and last carrier, and by
    <= max_media_share of the media's clips, is a stretch ``<media_id>:<word>``; its members are the carriers."""
    stop = set(cfg["stopwords"])
    by_media: dict[int, list[tuple[float, int, set[str]]]] = {}
    for cid, mid, start, part in clips:
        by_media.setdefault(mid, []).append((start, cid, part_words(part, stop)))
    out: dict[int, list[str]] = {}
    for mid, rows in by_media.items():
        rows.sort()
        for w in sorted(set().union(*(r[2] for r in rows))):
            idx = [i for i, r in enumerate(rows) if w in r[2]]
            if (len(idx) >= cfg["min_clips"] and len(idx) / (idx[-1] - idx[0] + 1) >= cfg["min_density"]
                    and len(idx) / len(rows) <= cfg["max_media_share"]):
                for i in idx:
                    out.setdefault(rows[i][1], []).append(f"{mid}:{w}")
    return {k: tuple(v) for k, v in out.items()}


def overlaps_excluded(start: float, end: float, spans: list[tuple[float, float]] | None) -> tuple | None:
    """The first excluded span (MEDIA.exclusions, media s) that the window start-end overlaps, or None.

    Used by selection.json excluded_spans."""
    return next(((a, b) for a, b in spans or [] if start < b - 1e-6 and end > a + 1e-6), None)


def same_dup(a, b, cfg: Settings) -> bool:
    """Two different clips that analysis grouped as near duplicates (L6; selection.json long_footage)."""
    return ("long_footage" in cfg.items and a.dup_group is not None and a.dup_group == b.dup_group
            and a.clip_id != b.clip_id)


def pair_conflicts(a: PlannedSlot, b: PlannedSlot, cfg: Settings | None = None,
                   distinct_words: dict[str, float] | None = None) -> list[str]:
    """Retried rules (issue_levels.retried) between two slots of one plan, with the same conditions as check_plan.

    Covers the plan check clip used twice, Table 3.5 rule 3 (same source shot across a cut), P5 (a) same screen
    across a cut, (c) same screen again, (d) same place, and two UI panel slots when ui_panel_max allows one. Used to
    filter the candidate lists before the model chooses (selection.json candidates.legal_pairs); check_plan stays
    the final check."""
    cfg = cfg or load_settings("selection")
    if a.index > b.index:
        a, b = b, a
    exempt = callback_exempt(a, b, cfg)
    out: list[str] = []
    pc = cfg.get("plan_checks")
    if pc["no_clip_twice"] and retried(pc["clip_twice_level"], cfg) and a.clip_id == b.clip_id:
        out.append("check_clip_twice")
    adjacent = b.index == a.index + 1
    if adjacent and retried(cfg.get("rule_3_jump_cut")["same_source_shot_level"], cfg) and same_source(a, b):
        out.append("rule_3")
    if same_dup(a, b, cfg) and retried(cfg.get("long_footage")["near_dup_level"], cfg):
        out.append("check_near_duplicate")
    if "rule_p5_same_screen" in cfg.items:
        p5 = cfg.get("rule_p5_same_screen")
        if adjacent and retried(p5["adjacent_level"], cfg) and p5_cut(a, b, p5) is not None:
            out.append("editor_same_screen")
        if not adjacent and retried(p5["repeat_level"], cfg) and p5_again(a, b, p5) is not None:
            out.append("editor_same_screen_again")
        if not adjacent and retried(p5["same_place_level"], cfg) and p5_place(a, b, p5, distinct_words) is not None:
            out.append("editor_same_place")
    if "ui_panel_max" in cfg.items:  # with a cap of one, two panel slots conflict wherever they are
        um = cfg.get("ui_panel_max")
        if um["max_per_creative"] == 1 and retried(um["level"], cfg) and len(counted_panels([a, b], cfg)) == 2:
            out.append("ui_panel_max")
    return [r for r in out if r not in exempt]


def callback_exempt(a: PlannedSlot, b: PlannedSlot, cfg: Settings) -> set[str]:
    """Repetition rules that do not apply between two slots that repeat each other on purpose.

    In payoff_first the callback slot repeats the hook's reward, so the rules in selection.json
    concept_beats.callback_exempt do not apply to that one pair (recorded exception)."""
    if "concept_beats" not in cfg.items:
        return set()
    cb = cfg.get("concept_beats")
    out: set[str] = set()
    if b.callback_of == a.index or a.callback_of == b.index:
        out |= set(cb["callback_exempt"])
    if a.pair_of is not None and a.pair_of == b.index and b.pair_of == a.index:  # before_after pair (Ç-98)
        out |= set(cb.get("pair_exempt") or [])
    return out


def concept_pair(roles: list[str], cdef: dict | None) -> tuple[int, int] | None:
    """The slot indices of a concept's templates.json before_after pair (Ç-98), or None without one.

    These are the first before-role and the first after-role slot, the two slots concept_issues compares. The pair
    shows the same place on purpose, so concept_beats.pair_exempt lists the repetition rules that do not apply
    between those two."""
    ba = ((cdef or {}).get("pairs") or {}).get("before_after")
    if not ba or ba["before"] not in roles or ba["after"] not in roles:
        return None
    return roles.index(ba["before"]), roles.index(ba["after"])


def with_pair(slots: list[PlannedSlot], pair: tuple[int, int] | None) -> list[PlannedSlot]:
    """The slots with pair_of set on the two slots of a concept pair (by slot index); copies, the input is kept."""
    if pair is None:
        return list(slots)
    b, a = pair
    return [replace(s, pair_of=a if s.index == b else b if s.index == a else None) for s in slots]


def accent_issues(c: _Ctx, ordered: list[PlannedSlot], rule: dict) -> None:
    from app.p5_render.edit_tools import is_accent, positions, purpose_issue

    try:
        et = load_settings("edit_tools")
        acfg, tools = et.get("accents"), et.get("tools")
    except (FileNotFoundError, RuleConfigError, KeyError):
        return
    if not any(s.edit for s in ordered):
        return
    spos, bpos = positions([s.role for s in ordered])
    n = 0
    for k, s in enumerate(ordered):
        e = s.edit or {}
        picks = [(t, spos[k], [s.index]) for t in e.get("treatments") or [] if isinstance(t, dict)]
        tr = e.get("transition_out")
        if isinstance(tr, dict) and k < len(bpos):
            picks.append((tr, bpos[k], [s.index, ordered[k + 1].index]))
        for t, pos, where in picks:
            tid = t.get("tool")
            if not is_accent(tid, tools, acfg):
                continue
            n += 1
            if e.get("source") == "user":  # user edits are kept as they are (R6)
                continue
            why = purpose_issue(tid, t.get("purpose"), pos, acfg)
            if why:
                c.add("rule_accent_purpose", rule["level"], where,
                      f"slot {s.index + 1}: {tid}: {why}; the render keeps an accent only at a fitting story beat",
                      rule="editor_accent_purpose")
    if n > acfg["max"]:
        c.add("rule_accent_purpose", rule["level"], [],
              f"{n} accents in the plan (at most {acfg['max']} per video); the render keeps the strongest story "
              "beats and drops the rest", rule="editor_accent_budget")


def is_panel_slot(s: PlannedSlot, cfg: Settings) -> bool:
    """The slot's clip is a still UI or text panel (is_ui_panel on its observed tags and measured window)."""
    if "ui_panel" not in cfg.items:
        return False
    return is_ui_panel(s.tags, s.measure, cfg.get("ui_panel"), cfg.get("measure_labels"))


def counted_panels(ordered: list[PlannedSlot], cfg: Settings) -> list[int]:
    """The panel slots that count against the selection.json ui_panel_max cap; brand-kit pins are exempt."""
    return [s.index for s in ordered if not s.pinned and is_panel_slot(s, cfg)]


def reading_sec(text: str, rt: dict) -> float:
    """Reading time of an on-screen text (text_styles.json reading_time).

    The same formula render holds a headline by (p5_render.service.reading_sec): its characters at chars_per_sec,
    never under min_sec."""
    return max(rt["min_sec"], len(text) / rt["chars_per_sec"])


def card_sec(length: float, end_card: dict | None, total: float | None = None) -> float:
    """Seconds at the end of a closing slot of ``length`` that the end card covers, as render computes them.

    That is min(end card sec, closing length − min_clip_sec). With the profile's beat_snap and the video ``total``,
    the card start moves to a downbeat or beat of ``end_card["grid"]`` through p5_render.style.snap_card (card
    between sec_min and beat_snap.sec_max, at least min_clip_sec of the closing shot before it). 0 without an end
    card."""
    if not end_card or not end_card.get("enabled"):
        return 0.0
    sec = max(0.0, min(end_card["sec"], length - end_card["min_clip_sec"]))
    grid = end_card.get("grid") or {}
    if total is None or not (end_card.get("beat_snap") or {}).get("enabled") or not grid.get("beats"):
        return sec
    from app.p5_render.style import snap_card

    return snap_card(total, sec, total - length, end_card, grid["beats"], grid.get("downbeats") or [])[0]


def end_card_cut(last: PlannedSlot, end_card: dict | None, total: float | None = None) -> float:
    """card_sec of the plan's last slot (0 unless it is the closing); ``total``: the video length (beat snap)."""
    if last.role != "closing":
        return 0.0
    return card_sec(last.length, end_card, total)


@dataclass
class TextWin:
    """A headline window as render draws it: output times of one text slot."""
    k: int  # position in the ordered plan
    index: int  # slot index
    start: float
    end: float
    lead: float  # entry animation before the text is fully shown (not readable time)
    need: float  # reading time
    why: str | None  # why it cannot continue into the next slot (None: no need, or it is held)
    held: bool
    fade: float = 0.0  # exit fade after the window (a tail into what follows, or a hard cut)
    on_word: dict | None = None  # the spoken keyword it starts on, or why it cannot ("late")

    @property
    def opaque(self) -> float:
        return self.end - self.start - self.lead


def edit_tool_specs() -> dict:
    try:
        return load_settings("edit_tools").get("tools")
    except (FileNotFoundError, RuleConfigError, KeyError):
        return {}


def join_sec(edit: dict | None, tools: dict) -> float:
    """Length of a slot's non-cut transition_out (params.sec or the edit_tools.json default); 0 for a cut."""
    tr = (edit or {}).get("transition_out")
    if not isinstance(tr, dict) or tr.get("tool") in (None, "cut"):
        return 0.0
    spec = ((tools.get(tr["tool"]) or {}).get("params") or {}).get("sec")
    if not spec:
        return 0.0
    v = (tr.get("params") or {}).get("sec")
    return float(v) if isinstance(v, int | float) else float(spec.get("default", 0.0))


SAMPLE_TEXT = "Sample headline of a few words"  # the entry lead before the text is known (prompt limits)


def slot_text_spec(edit: dict | None, default: dict | None, tcfg: Settings) -> dict:
    """The text style render draws a slot's headline with (p5_render.service): the headline tool's style and entry,
    else the creative's resolved style (``default``; None = text_styles style_defaults)."""
    spec = default or tcfg.get("style_defaults")
    if spec.get("text_system"):  # one text system: the headline tool's style and entry are replaced
        return spec
    for t in (edit or {}).get("treatments") or []:
        if isinstance(t, dict) and t.get("tool") == "headline":
            p = t.get("params") or {}
            if p.get("style") in (tcfg.get("styles") if "styles" in tcfg.items else {}):
                from app.p5_render.style import text_style_spec

                spec = text_style_spec(p["style"], tcfg)
            if p.get("entry") and p["entry"] != "style":
                spec = {**spec, "animation": {**spec["animation"], "in": p["entry"]}}
    return spec


def entry_lead(spec: dict, text: str, first: bool, tcfg: Settings) -> float:
    """Seconds before the render headline layer is fully readable (text_styles opaque_reading, PQ-3).

    Computed with p5_render.textstyle.entry_sec at the output fps; 0 when opaque_reading is off."""
    oq = tcfg.get("opaque_reading") if "opaque_reading" in tcfg.items else {}
    if not oq.get("enabled"):
        return 0.0
    from app.p5_render.textstyle import entry_sec

    return float(entry_sec(spec, text, int(load_settings("render").get("output")["fps"]), first, tcfg))


def exit_sec(spec: dict, text_spec: dict | None, tcfg: Settings) -> float:
    """Seconds the text system's exit takes off a held text's end (p5_render.service.exit_sec_of).

    That is exit_before_cut_sec plus the style's fade-out when fade tails are on (text_styles opaque_reading); 0
    without the production text system."""
    from app.p5_render.service import exit_sec_of

    oq = tcfg.get("opaque_reading") if "opaque_reading" in tcfg.items else {}
    return exit_sec_of(spec, (text_spec or {}).get("text_system"), bool(oq.get("enabled")))


def exit_fade(spec: dict) -> float:
    a = spec.get("animation") or {}
    return float(a.get("out_sec", 0.0)) if a.get("out") == "fade" else 0.0


def text_windows(ordered: list[PlannedSlot], end_card: dict | None, tcfg: Settings, cfg: Settings,
                 text_spec: dict | None = None, words: list | None = None) -> list[TextWin]:
    """The headline windows render draws (p5_render.service).

    Each window is the slot, less half of a non-cut transition on each side (text_reading_time.transitions), and
    ends at the end card in the closing. A headline shorter than its reading time plus its entry lead (text_styles
    opaque_reading) continues into the next slot when render may hold it: same sequence, no text of its own, and not
    a UI panel when text_styles panel_clearance.no_hold_into_ui_panel is on. The hold runs up to that slot's end and
    is taken only when it gains at least reading_time.min_gain_sec or its text is gone
    (text_system.exit_before_cut_sec) before the cut it holds over. The exit fade follows the window (``fade``).
    ``text_spec`` is the creative's resolved text style (None: text_styles style_defaults).

    With the voiceover's words (plan_meta.audio.subtitles.words, output seconds) and the text system's on_word rule,
    a headline after the hook starts on its spoken keyword or up to max_lead_sec before it, using the render
    functions p5_render.service.spoken_word and on_word_start as they are. It may carry across the next cut (no text
    of its own, not the CTA closing, not a UI panel; up to min_headline_gap_sec before the following headline and
    the end card). When even that leaves too little room it stays on the cut and ``on_word`` says "late". Render
    also requires the same picture area for the carry; this module does not know the render placement and assumes
    it (one source framing per plan)."""
    rt = tcfg.get("reading_time")
    tr = cfg.get("text_reading_time") if "text_reading_time" in cfg.items else {}
    pc = tcfg.get("panel_clearance") if "panel_clearance" in tcfg.items else {}
    no_panel_hold = bool(pc.get("enabled") and pc.get("no_hold_into_ui_panel"))
    tools = edit_tool_specs() if tr.get("transitions") else {}
    n = len(ordered)
    bounds, t = [], 0.0
    for s in ordered:
        bounds.append((t, t + s.length))
        t += s.length
    joins = [join_sec(s.edit, tools) for s in ordered[:-1]]
    cut = end_card_cut(ordered[-1], end_card, t) if ordered else 0.0
    ec_start = bounds[-1][1] - cut if ordered and cut > 0 else None

    def span(k: int) -> tuple[float, float]:
        a, b = bounds[k]
        if k > 0:
            a += joins[k - 1] / 2
        if k < n - 1:
            b -= joins[k] / 2
        if k == n - 1 and ec_start is not None:
            b = min(b, ec_start)
        return a, b

    ow_cfg = (((text_spec or {}).get("text_system") or {}).get("on_word") or {}) if words else {}
    gap_min = load_settings("qa").get("pq13_picture")["min_headline_gap_sec"] if ow_cfg.get("enabled") else 0.0
    # As in render headline_hold: a hold whose text is gone exit_before_cut_sec before its new end, no later than the
    # cut it holds over, is taken even under min_gain_sec (that guard only stops a sliver past the cut)
    gone_sec = float(((text_spec or {}).get("text_system") or {}).get("exit_before_cut_sec") or 0.0)
    out = []
    for k, s in enumerate(ordered):
        text = s.on_screen_text or ""
        if not text:
            continue
        a, b = span(k)
        spec = slot_text_spec(s.edit, text_spec, tcfg)
        lead = entry_lead(spec, text, k == 0, tcfg)
        need = reading_sec(text, rt)
        full = need + lead + exit_sec(spec, text_spec, tcfg)  # what a hold must give after the exit trim
        why, held, ow_rec, carry = None, False, None, None
        if ow_cfg.get("enabled") and k > 0:  # the text follows its spoken keyword
            from app.p5_render.service import on_word_start, spoken_word

            j = k + 1
            if ow_cfg.get("carry_cut") and j < n and not ordered[j].on_screen_text and not (
                    j == n - 1 and ordered[j].role == "closing" and cut == 0) and not (
                    no_panel_hold and is_panel_slot(ordered[j], cfg)):
                c_end = span(j)[1] if ec_start is None else min(span(j)[1], ec_start)
                if j + 1 < n and ordered[j + 1].on_screen_text:
                    c_end = min(c_end, bounds[j + 1][0] - gap_min)
                carry = c_end if c_end > b + 1e-6 else None
            ow = spoken_word(text, words, a, b, ow_cfg)
            if ow is None:
                ow_rec, carry = {"matched": False}, None
            else:
                at, ow_why = on_word_start(ow["start"], a, carry or b, full, ow_cfg)
                if at is None:
                    ow_rec, carry = {**ow, "late": True, "why": ow_why, "room_end": round(carry or b, 3)}, None
                else:
                    ow_rec = {**ow, "at": at, "why": ow_why}
                    a = max(a, at)
                    if not (carry and at + full + ow_cfg["min_hold_sec"] > b):
                        carry = None
        if carry is not None and rt["enabled"] and b - a < full - 1e-6:  # on-word carry (may cross a sequence)
            new = min(a + full, carry)
            if new - b >= rt["min_gain_sec"] - 1e-9 or new - gone_sec <= b + 1e-6:
                b, held = new, True
            else:
                why = "no room in the next slot before its end or the end card"
        elif rt["enabled"] and b - a < full - 1e-6:
            if k == n - 1:
                why = f"the end card covers its last {cut:.2f} s" if cut > 0 else "it is the last slot"
            else:
                q = ordered[k + 1]
                why = ("the next slot starts a new sequence" if q.sequence_index != s.sequence_index else
                       "the next slot has its own text" if q.on_screen_text or (
                           k + 1 == n - 1 and q.role == "closing" and cut == 0) else
                       "the next slot is a UI or text panel" if no_panel_hold and is_panel_slot(q, cfg) else None)
                if why is None:
                    new = min(a + full, span(k + 1)[1])
                    if new - b >= rt["min_gain_sec"] - 1e-9 or new - gone_sec <= b + 1e-6:
                        b, held = new, True
                    else:
                        why = "no room in the next slot before its end or the end card"
        out.append(TextWin(k, s.index, a, b, lead, need, why, held, exit_fade(spec), ow_rec))
    oq = tcfg.get("opaque_reading") if "opaque_reading" in tcfg.items else {}
    blockers = set(oq.get("tail_blockers") or [])
    total = bounds[-1][1] if bounds else 0.0
    for w in out:  # render fade_tail: the exit fade runs on after the window unless what follows blocks it
        x, y = w.end, w.end + w.fade
        if not oq.get("enabled") or w.fade <= 0 or ("video_end" in blockers and y > total + 1e-6) or (
                "end_card" in blockers and ec_start is not None and y > ec_start + 1e-6) or any(
                bounds[q][1] > x + 1e-6 and bounds[q][0] < y - 1e-6 and q != w.k and (
                    ("own_text" in blockers and ordered[q].on_screen_text) or
                    ("ui_panel" in blockers and is_panel_slot(ordered[q], cfg))) for q in range(n)):
            w.fade = 0.0
    tsys = (text_spec or {}).get("text_system") or {}
    if tsys.get("exit_before_cut_sec"):  # text system: the text (and its fade) is gone before the next cut
        floor = oq.get("min_window_sec", 0.0)  # the shortest window render draws
        for w in out:
            w.end = round(max(w.start + floor, w.end - tsys["exit_before_cut_sec"] - w.fade), 3)
    return out


def headline_min_lengths(ordered: list[PlannedSlot], text_spec: dict | None, tcfg: Settings,
                         cfg: Settings) -> list[float | None]:
    """The shortest length per slot at which its headline is fully readable on its own, without a hold into the next
    slot (text_reading_time as text_windows measures it): the reading time plus the entry lead (opaque_reading),
    the text system's exit (exit_before_cut_sec and the fade-out) and half of each non-cut transition. None for a
    slot without text or with reading time off. Audio's voice-led cut moves (beats.cuts_to_voice, audio 1.98) keep
    every headline slot at least this long, so a moved cut never creates a too-fast text (pure)."""
    rt = tcfg.get("reading_time")
    tr = cfg.get("text_reading_time") if "text_reading_time" in cfg.items else {}
    if not rt["enabled"]:
        return [None] * len(ordered)
    tools = edit_tool_specs() if tr.get("transitions") else {}
    joins = [join_sec(s.edit, tools) for s in ordered[:-1]]
    out: list[float | None] = []
    for k, s in enumerate(ordered):
        text = s.on_screen_text or ""
        if not text:
            out.append(None)
            continue
        spec = slot_text_spec(s.edit, text_spec, tcfg)
        half = (joins[k - 1] / 2 if k > 0 else 0.0) + (joins[k] / 2 if k < len(ordered) - 1 else 0.0)
        out.append(round(reading_sec(text, rt) + entry_lead(spec, text, k == 0, tcfg)
                         + exit_sec(spec, text_spec, tcfg) + half, 3))
    return out


def text_time_issues(c: _Ctx, ordered: list[PlannedSlot], tr: dict, tcfg: Settings,
                     end_card: dict | None, wins: list[TextWin] | None = None) -> None:
    """Check that every on-screen text is fully readable for its reading time (selection.json text_reading_time).

    The reading time comes from text_styles.json reading_time. The readable time is its window (text_windows) less
    the headline's entry animation (text_styles opaque_reading). The hook of its own sequence, the slot before the
    end card and a slot before a new sequence cannot be held, so their own time must be enough."""
    rt = tcfg.get("reading_time")
    if not rt["enabled"] or not ordered:
        return
    for w in wins if wins is not None else text_windows(ordered, end_card, tcfg, c.cfg):
        if w.opaque >= w.need - 1e-6:
            continue
        text = ordered[w.k].on_screen_text or ""
        held = (f"it cannot continue into the next slot: {w.why}" if w.why else
                "with the part of the next slot it continues into")
        fade = f" less {w.lead:.2f} s of entry animation" if w.lead else ""
        fix = (f"shorten it to at most {int(w.opaque * rt['chars_per_sec'] + 1e-6)} characters or leave it empty"
               if w.opaque >= rt["min_sec"] else "leave it empty or put the text on a longer slot")
        c.add("text_reading_time", tr["level"], [w.index],
              f"slot {w.index + 1}: on-screen text '{text}' has {len(text)} characters and needs {w.need:.2f} s to "
              f"read ({rt['chars_per_sec']} characters per second, at least {rt['min_sec']} s) but is fully readable "
              f"{max(0.0, w.opaque):.2f} s (shown {w.end - w.start:.2f} s{fade}; {held}); {fix}",
              rule="text_reading_time")


def on_word_issues(c: _Ctx, ordered: list[PlannedSlot], wins: list[TextWin], rule: dict) -> None:
    """Report headlines whose spoken keyword comes too late to read (selection.json text_on_word, N-9).

    Even entering max_lead_sec early and carrying across the next cut, such a headline starts on the cut, out of
    sync with the voice. The fix is a headline word the sentence says early, or a reordered sentence."""
    for w in wins:
        ow = w.on_word or {}
        if ow.get("late"):
            text = ordered[w.k].on_screen_text or ""
            c.add("text_on_word", rule["level"], [w.index],
                  f"slot {w.index + 1}: '{text}' — its spoken keyword '{ow.get('word')}' comes at {ow['start']:.2f} s, "
                  f"too late to read before {ow['room_end']:.2f} s ({ow.get('why')}); use a headline word the "
                  "sentence says earlier, or reorder the sentence so the keyword comes first",
                  rule="text_on_word")


def text_space_issues(c: _Ctx, ordered: list[PlannedSlot], wins: list[TextWin], end_card: dict | None) -> None:
    """Check headline spacing and text coverage (selection.json text_breath and text_coverage, PQ-13).

    Two headlines need a pause between them, and text covers at most a share of the video before the end card. A
    hard cut between two headlines on different slots counts as their breath (cut_counts, as in render QA N-13); the
    pause still applies within one shot (a non-cut transition, or a headline held across the cut). No stretch before
    the end card may run longer than text_coverage.max_untexted_sec without a headline (qa n13 max_untexted_sec)."""
    cfg = c.cfg
    starts, t = [], 0.0
    for s in ordered:
        starts.append(t)
        t += s.length
    tools = edit_tool_specs()
    if "text_breath" in cfg.items:
        tb = cfg.get("text_breath")
        ws = sorted(wins, key=lambda w: w.start)
        for p, q in zip(ws, ws[1:], strict=False):
            gap = q.start - p.end - p.fade  # the exit fade runs into the gap when nothing blocks it
            cut = (tb.get("cut_counts") and p.k < q.k and join_sec(ordered[q.k - 1].edit, tools) == 0.0
                   and p.end <= starts[q.k] + 1e-6)
            if not cut and gap < tb["min_gap_sec"] - 1e-6:
                c.add("text_breath", tb["level"], [p.index, q.index],
                      f"slots {p.index + 1} and {q.index + 1}: {max(0.0, gap):.2f} s between their headlines (at "
                      f"least {tb['min_gap_sec']:g} s without text so each one lands); leave one of them empty or "
                      "put the headline on another slot of its sequence", rule="text_breath")
    if "text_coverage" in cfg.items and ordered and wins:
        tc = cfg.get("text_coverage")
        whole = sum(s.length for s in ordered)
        total = whole - end_card_cut(ordered[-1], end_card, whole)
        share = sum(w.end - w.start + w.fade for w in wins) / total if total > 0 else 0.0
        if share > tc["max_share"] + 1e-6:
            c.add("text_coverage", tc["level"], [w.index for w in wins],
                  f"headlines are on screen {share:.0%} of the video before the end card (at most "
                  f"{tc['max_share']:.0%}); leave more slots without text", rule="text_coverage")
        if tc.get("max_untexted_sec"):
            free, t0 = [], 0.0
            for w in sorted(wins, key=lambda w: w.start) + [None]:
                a = min(w.start, total) if w else total
                if a - t0 > tc["max_untexted_sec"] + 1e-6:
                    free.append((t0, a))
                if w:
                    t0 = max(t0, min(w.end + w.fade, total))
            for a, b in free:
                ks = [k for k, st in enumerate(starts) if st < b - 1e-6 and st + ordered[k].length > a + 1e-6]
                c.add("text_coverage", tc["level"], [ordered[k].index for k in ks],
                      f"no headline from {a:.2f} to {b:.2f} s ({b - a:.2f} s, at most {tc['max_untexted_sec']:g} s "
                      "without text before the end card, render N-13): put a headline on one of these slots",
                      rule="text_coverage")


def hook_angle_issues(c: _Ctx, ordered: list[PlannedSlot], angle: str | None) -> None:
    """selection.json hook_angles (PQ-2): in a concept plan the hook slot carries a headline in the
    chosen angle (one of its patterns) and never a product definition."""
    ha = c.cfg.get("hook_angles")
    hook = ordered[0] if ordered and ordered[0].role == "hook" else None
    if hook is None or hook.pinned:
        return
    a = ha["angles"].get(angle or "") or {}
    want = f"{a['label']} ({a['hint']})" if a else "a question, a dare, a problem, a list or a POV"
    text = (hook.on_screen_text or "").strip()
    if not text:
        c.add("hook_angles", ha["level"], [hook.index],
              f"slot {hook.index + 1} (hook): the concept needs a hook headline: {want}", rule="hook_angle")
        return
    if any(re.search(p, text, re.IGNORECASE) for p in ha["definition"]):
        c.add("hook_angles", ha["level"], [hook.index],
              f"slot {hook.index + 1} (hook): '{text}' defines the product; a hook stops the scroll with {want}",
              rule="hook_definition")
    elif a and not any(re.search(p, text, re.IGNORECASE) for p in a["any"]):
        c.add("hook_angles", ha["level"], [hook.index],
              f"slot {hook.index + 1} (hook): '{text}' does not read as {want}", rule="hook_angle")


def role_filter_ok(flt: dict | None, hook_yes, speech: bool | None, m: dict | None = None) -> bool:
    """Whether a clip may fill a role under a concept's templates.json role_filters.

    hook_types_any: it shows at least one of these observed hook types; hook_types_none: it shows none of them;
    speech: it is (or is not) an analysis L5 speech clip (unknown counts as not speech); max_static_share: the
    measured window's still-step share stays at or below it (checked only when ``m`` is given: the concept stage and
    the plan checks have no window measure, the candidate lists do)."""
    if not flt:
        return True
    hy = set(hook_yes or [])
    if flt.get("hook_types_any") and not hy & set(flt["hook_types_any"]):
        return False
    if flt.get("hook_types_none") and hy & set(flt["hook_types_none"]):
        return False
    if "speech" in flt and bool(speech) != bool(flt["speech"]):
        return False
    if m is not None and flt.get("max_static_share") is not None and m.get("static_share") is not None \
            and m["static_share"] > flt["max_static_share"] + 1e-9:
        return False
    return True


def place_matcher(cfg: Settings | None = None):
    """A function telling whether two clips' setting tags name the same place.

    Used for selection.json concept_rules.before_after_same_setting; it matches with text_match, as
    editor_same_place does. With the option off every pair matches."""
    cfg = cfg or load_settings("selection")
    if not (cfg.get("concept_rules") if "concept_rules" in cfg.items else {}).get("before_after_same_setting"):
        return lambda a, b: True
    ctx = _Ctx(cfg, [])
    return lambda a, b: ctx.same((a or {}).get("setting"), (b or {}).get("setting"))


def part_key(tags: dict | None) -> str | None:
    """A product part as code compares it (concept_rules options): lower case, spaces collapsed; None when empty."""
    p = " ".join(str((tags or {}).get("product_part") or "").lower().split())
    return p or None


def concept_issues(c: _Ctx, ordered: list[PlannedSlot], cdef: dict) -> None:
    """The concepts' code rules on the planned slots (selection.json concept_rules).

    Covers pairs (before_after, steps, options), role_filters and text_roles; see templates.json concepts."""
    cr = c.cfg.get("concept_rules")
    first = {}
    for s in ordered:
        first.setdefault(s.role, s)
    pairs = cdef.get("pairs") or {}
    ba = pairs.get("before_after")
    if ba and ba["before"] in first and ba["after"] in first:
        b, a = first[ba["before"]], first[ba["after"]]
        place = (not cr.get("before_after_same_setting")) or c.same(b.tags.get("setting"), a.tags.get("setting"))
        if b.media_id is not None and a.media_id is not None and (
                a.media_id != b.media_id or a.in_point < b.in_point + ba["min_gap_sec"] - 1e-6 or not place):
            c.add("concept_rules", cr["pair_level"], [b.index, a.index],
                  f"slots {b.index + 1} (before) and {a.index + 1} (after): the after must show the same place "
                  f"('{b.tags.get('setting')}') from the same footage, at least {ba['min_gap_sec']:g} s later "
                  f"(before clip {b.clip_id} at {b.in_point:.1f} s, after clip {a.clip_id} at {a.in_point:.1f} s, "
                  f"'{a.tags.get('setting')}'); pick an after clip of the before's place", rule="concept_pair")
    st = pairs.get("steps")
    if st:
        steps = [first[r] for r in st["roles"] if r in first]
        for p, q in zip(steps, steps[1:], strict=False):
            if p.media_id is not None and p.media_id == q.media_id and q.in_point < p.in_point - 1e-6:
                c.add("concept_rules", cr["steps_level"], [p.index, q.index],
                      f"slots {p.index + 1} and {q.index + 1}: step {steps.index(q) + 1} happens earlier in the "
                      f"footage ({q.in_point:.1f} s) than step {steps.index(p) + 1} ({p.in_point:.1f} s); the steps "
                      "follow the order they happen in", rule="concept_steps")
    op = pairs.get("options")
    if op and all(r in first for r in op["roles"][:2]):
        a, b = first[op["roles"][0]], first[op["roles"][1]]
        if a.clip_id == b.clip_id or (part_key(a.tags) is not None and part_key(a.tags) == part_key(b.tags)):
            c.add("concept_rules", cr["options_level"], [a.index, b.index],
                  f"slots {a.index + 1} and {b.index + 1}: options A and B show the same thing "
                  f"('{part_key(a.tags)}'); pick two different product parts", rule="concept_options")
    for s in ordered:
        flt = (cdef.get("role_filters") or {}).get(s.role)
        if flt and not s.pinned and not role_filter_ok(flt, s.hook_yes, s.speech):
            c.add("concept_rules", cr["role_level"], [s.index],
                  f"slot {s.index + 1} ({s.role}): clip {s.clip_id} does not fit the concept's {s.role} "
                  f"({', '.join(f'{k} {v}' for k, v in flt.items() if k != 'max_static_share')})", rule="concept_role")
    tr = cdef.get("text_roles")
    if tr:
        extra = [s for s in ordered if s.role not in tr and (s.on_screen_text or "").strip()]
        if extra:
            c.add("concept_rules", cr["text_roles_level"], [s.index for s in extra],
                  f"slots {[s.index + 1 for s in extra]}: this concept carries headlines only on {tr}; leave these "
                  "slots without text", rule="concept_text_roles")


def counted(text: str, hr: dict) -> list[int]:
    """The counters of a headline ("3 adımda kur", "Bunda üç şey var"): their numbers."""
    words = {w: int(k) for k, ws in hr["number_words"].items() for w in ws}
    out = []
    for m in re.finditer(hr["counter"], text or "", re.IGNORECASE):
        tok = m.group(1).casefold()
        out.append(int(tok) if tok.isdigit() else words.get(tok, -1))
    return out


def headline_issues(c: _Ctx, ordered: list[PlannedSlot], hr: dict, text_spec: dict | None = None) -> None:
    """selection.json headline_rules (G6, N-9): keywords, not sentences
    (max_words, max_chars); no ordinal prefix (the number is a chip); a counter equals the numbered sequences."""
    n_numbered = len({s.number for s in ordered if s.number})
    for s in ordered:
        t = (s.on_screen_text or "").strip()
        if not t:
            continue
        where = f"slot {s.index + 1}"
        words = len(re.findall(r"\S+", t))
        if words > hr["max_words"] or len(t) > hr["max_chars"]:
            c.add("headline_rules", hr["level"], [s.index],
                  f"{where}: '{t}' has {words} words and {len(t)} characters; a headline is a keyword of at most "
                  f"{hr['max_words']} words and {hr['max_chars']} characters", rule="headline_length")
        if re.search(hr["ordinal_prefix"], t, re.IGNORECASE):
            c.add("headline_rules", hr["level"], [s.index],
                  f"{where}: '{t}' starts with a number or an ordinal and a colon; write only the keyword (code shows "
                  "the step number as a chip)", rule="headline_ordinal")
        for n in counted(t, hr):
            if n != n_numbered:
                c.add("headline_rules", hr["level"], [s.index],
                      f"{where}: '{t}' counts {n}, but the ad shows {n_numbered} numbered "
                      f"{'step' if n_numbered == 1 else 'steps'}; the counter must match", rule="headline_counter")
    if hr.get("one_style") and not (text_spec or {}).get("text_system"):  # a text system sets one style itself
        styles: dict[str, list[int]] = {}
        for s in ordered:
            if not (s.on_screen_text or "").strip():
                continue
            for t in (s.edit or {}).get("treatments") or []:
                if isinstance(t, dict) and t.get("tool") == "headline" and (t.get("params") or {}).get("style"):
                    styles.setdefault(t["params"]["style"], []).append(s.index)
        if len(styles) > 1:
            c.add("headline_rules", hr["level"], sorted(i for v in styles.values() for i in v),
                  f"the headlines use {len(styles)} text styles ({', '.join(sorted(styles))}); one ad keeps one style "
                  "(change only the entry per slot)", rule="headline_one_style")


def state_of(description: str | None, product_part: str | None, screen_shows: dict | None, st: dict) -> int | None:
    """The index of the highest product stage the observed clip shows (selection.json story_continuity.state, G7).

    A stage shows as a stage pattern in its description or product part; a visible device screen counts as
    screen_stage. None when no stage is observed."""
    text = f"{description or ''} {product_part or ''}"
    names = [x["name"] for x in st["stages"]]
    hits = [i for i, x in enumerate(st["stages"]) if any(re.search(p, text, re.IGNORECASE) for p in x["patterns"])]
    if (screen_shows or {}).get("value") in (st.get("screen_in_use") or []) and st.get("screen_stage") in names:
        hits.append(names.index(st["screen_stage"]))
    return max(hits) if hits else None


def slot_stage(description: str | None, product_part: str | None, screen_shows: dict | None, tags: dict | None,
               st: dict) -> tuple[int | None, str | None, dict | None]:
    """(stage index, source "tags" | "regex", the from_tags rule) of one clip (selection.json story_continuity.state).

    The analysis' observed state tags come first (the value at the clip's end; the first from_tags rule whose tag has
    that value), else the description stages (state_of); (None, None, None) when neither shows a stage."""
    names = [x["name"] for x in st["stages"]]
    for r in st.get("from_tags") or []:
        v = (tags or {}).get(r["tag"])
        if isinstance(v, str) and (v.partition("_to_")[2] or v) == r["value"]:
            return names.index(r["stage"]), "tags", r
    k = state_of(description, product_part, screen_shows, st)
    return (k, "regex", None) if k is not None else (None, None, None)


def story_issues(c: _Ctx, ordered: list[PlannedSlot], sc: dict, concept: str | None) -> None:
    """selection.json story_continuity (G7, N-10): in a how-to the product state never goes back
    (the hook and callbacks exempt); with a concept, the hook picture is paid off by a later slot."""
    st = sc["state"]
    names = [x["name"] for x in st["stages"]]
    found = [slot_stage(s.description, (s.tags or {}).get("product_part"), s.screen_shows, s.tags, st)
             for s in ordered]
    states = [k for k, _, _ in found]
    if concept in st["concepts"]:  # the same per-slot stage the render QA N-10 reads (plan_meta.story_state)
        best, at, at_rule = -1, None, None
        for s, (k, src, r) in zip(ordered, found, strict=True):
            if k is None or s.role in st["exempt_roles"] or s.callback_of is not None:
                continue
            if k < best:
                # a from_tags rule's own level (holder attached: a resting holder may read yes) softens only
                # the stage it gave the earlier slot; going back from a phone in use stays an error
                level = (at_rule or {}).get("level") or st["level"]
                c.add("story_continuity", level, [at.index, s.index],
                      f"slot {s.index + 1} shows the product {names[k]} ({src}), but slot {at.index + 1} already "
                      f"showed it {names[best]}: a how-to never goes back; use a clip of a later stage or reorder "
                      "the steps", rule="state_continuity")
            elif k > best:
                best, at, at_rule = k, s, r
    hook = [s for s in ordered if s.sequence_index == ordered[0].sequence_index] if ordered else []
    later = [(s, k) for s, k in zip(ordered, states, strict=True) if s not in hook]
    if hook and later and "hook_payoff" in sc and concept:  # a concept's hook opens a story to pay off
        def pays(h: PlannedSlot, hk: int | None) -> bool:
            hp, hs = (h.tags or {}).get("product_part"), (h.screen_shows or {}).get("value")
            return any(s.callback_of == h.index or s.clip_id == h.clip_id or (hp and c.same(hp, (s.tags or {}).get(
                "product_part"))) or (hk is not None and k == hk) or (hs and (s.screen_shows or {}).get("value") == hs)
                for s, k in later)
        if not any(pays(h, states[ordered.index(h)]) for h in hook):
            c.add("story_continuity", sc["hook_payoff"]["level"], [h.index for h in hook],
                  "nothing after the hook shows what the hook shows (its product part, its stage or its screen): "
                  "pay the hook picture off later in the ad", rule="hook_payoff")


def long_shot_issues(c: _Ctx, ordered: list[PlannedSlot], lc: dict) -> None:
    """selection.json long_shot_change (G3): a shot longer than max_plain_shot_sec
    carries a change inside it (a listed slot treatment, or on-screen text); the closing and source-audio slots are
    exempt."""
    for s in ordered:
        if s.length <= lc["max_plain_shot_sec"] + 1e-6 or s.role in lc["exempt_roles"] or (
                lc["exempt_source_audio"] and s.sentences is not None):
            continue
        tools = {t.get("tool") for t in (s.edit or {}).get("treatments") or [] if isinstance(t, dict)}
        if tools & set(lc["tools"]) or (lc["text_counts"] and (s.on_screen_text or "").strip()):
            continue
        c.add("long_shot_change", lc["level"], [s.index],
              f"slot {s.index + 1} holds {s.length:.2f} s with nothing changing inside it (over "
              f"{lc['max_plain_shot_sec']:g} s): add {', '.join(lc['tools'])} or a headline, or shorten it",
              rule="long_shot_change")


def no_room_for_text(cfg: Settings, ordered: list[PlannedSlot], s: PlannedSlot) -> bool:
    """Whether slot ``s`` has no room for a headline of its own (selection.json concept_beats.step_breath_exempt).

    Both neighbours carry a headline and ``s`` is shorter than two text_breath gaps plus the shortest reading time,
    so its own headline would break text_breath (render QA PQ-13 headline_gaps); the voiceover says that step."""
    if not cfg.get("concept_beats").get("step_breath_exempt") or "text_breath" not in cfg.items:
        return False
    i = next((k for k, x in enumerate(ordered) if x.index == s.index), None)
    if i is None or i == 0 or i == len(ordered) - 1:
        return False
    if not all((ordered[j].on_screen_text or "").strip() for j in (i - 1, i + 1)):
        return False
    gap = cfg.get("text_breath")["min_gap_sec"]
    return s.length < 2 * gap + load_settings("text_styles").get("reading_time")["min_sec"] - 1e-6


def beat_issues(c: _Ctx, ordered: list[PlannedSlot], text_roles: list[str] | None = None) -> None:
    """selection.json concept_beats (PQ-4): a numbered sequence's headline starts with its number.

    Every beat sequence after the hook should carry one headline (only the sequences of ``text_roles`` when the
    concept names them)."""
    cb = c.cfg.get("concept_beats")
    by_seq: dict[int, list[PlannedSlot]] = {}
    for s in ordered:
        by_seq.setdefault(s.sequence_index, []).append(s)
    for seq, ss in sorted(by_seq.items()):
        beat = ss[0].beat
        if not beat or seq == 0 or (text_roles and ss[0].role not in text_roles):
            continue
        texts = [s for s in ss if (s.on_screen_text or "").strip()]
        n = next((s.number for s in ss if s.number), None)
        where = f"slot {ss[0].index + 1}" if len(ss) == 1 else f"one of slots {[s.index + 1 for s in ss]}"
        chip = "headline_rules" in c.cfg.items and c.cfg.get("headline_rules").get("number_chip")
        steps = sorted({s.number for s in ss if s.number})
        if len(steps) > 1 and chip:  # numbered_by slot: every step slot carries its keyword
            bare = [s for s in ss if s.number and not (s.on_screen_text or "").strip()
                    and not no_room_for_text(c.cfg, ordered, s)]
            if bare:
                c.add("concept_beats", cb["numbered_level"], [s.index for s in bare],
                      f"sequence {seq + 1} ({beat}): steps {[s.number for s in bare]} need a keyword headline on "
                      f"slots {[s.index + 1 for s in bare]} (code shows each number as a chip)",
                      rule="concept_numbered")
        elif n and chip:  # G6: the number is a chip; the sequence needs a headline, not the digit
            if not texts:
                c.add("concept_beats", cb["numbered_level"], [s.index for s in ss],
                      f"sequence {seq + 1} ({beat}): thing {n} of the list needs a headline on {where} (code shows "
                      f"the {n} as a chip; never write it)", rule="concept_numbered")
        elif n:  # the digit or a number word (numbered_words)
            alts = [str(n), *(cb.get("numbered_words") or {}).get(str(n), [])]
            pat = cb["numbered_prefix"].replace("{n}", "(?:" + "|".join(re.escape(a) for a in alts) + ")")
            if not any(re.search(pat, s.on_screen_text or "", re.IGNORECASE) for s in texts):
                c.add("concept_beats", cb["numbered_level"], [s.index for s in ss],
                      f"sequence {seq + 1} ({beat}): its headline must start with '{n}' (thing {n} of the list) on "
                      f"{where}", rule="concept_numbered")
        elif not texts:
            c.add("concept_beats", cb["beat_text_level"], [s.index for s in ss],
                  f"sequence {seq + 1} ({beat}): no headline carries this beat on {where}", rule="concept_beat_text")


def still_run(diffs: list[float], fps: float, clip_start: float, in_p: float, visible: float, still_max: float,
              t0: float = 0.0) -> float | None:
    """selection.json still_window (PQ-7 no_still): seconds of the longest run of still samples (< still_max)
    in the window [in_p, in_p + visible] (samples as in closing_stats); None without samples there."""
    if fps <= 0 or not diffs:
        return None
    a = max(0, int(round((in_p - clip_start - t0) * fps)))
    seg = diffs[a:min(len(diffs), a + max(1, int(round(visible * fps))))]
    if not seg:
        return None
    best = cur = 0
    for x in seg:
        cur = cur + 1 if x < still_max else 0
        best = max(best, cur)
    return round(best / fps, 3)


def closing_stats(diffs: list[float], fps: float, clip_start: float, in_p: float, visible: float,
                  static_max: float, t0: float = 0.0, peak: list[float] | None = None,
                  guard_sec: float = 0.0, peak_share: float = 1.0, cut_guard_sec: float = 0.0) -> dict | None:
    """Motion of the visible closing window [in_p, in_p + visible] from the clip's motion samples (PQ-8).

    Sample k sits at clip_start + t0 + k / fps: preprocess motion_profile gives raw lag-pair samples with t0 = the
    pair midpoint, render measure.py gives frame differences with t0 = 0. Returns the seconds from the action peak to
    the window end and the still samples (raw < static_max) at its end.

    The render QA scans consecutive frames, so a sample counts only when its whole frame pair lies in the window: the
    pair reaches t0 on both sides of a motion_profile midpoint (lag 2 × t0), or one sample step after a measure.py
    sample. For the still tail, ``guard_sec`` (closing_action.edge_guard_sec) also leaves out the pairs that close to
    the end card, because pairs that reach the card can hide stillness just before it; the peak is searched up to
    the end card.

    Times follow the QA convention and are read from the earlier frame of a motion_profile lag pair (a pair shows
    motion until its later frame passes the end of the motion, so its midpoint reads lag/2 = t0 late). The still tail
    runs from the earlier frame of the trailing run's first still pair to the end card (the guarded pairs before the
    card count as still time), and the peak's distance is measured from its pair's earlier frame. measure.py samples
    (t0 = 0) are already consecutive frames and are read unchanged.

    The action peak is the earliest sample at or above ``peak_share`` × the window maximum, searched from
    ``cut_guard_sec`` after the in point (the QA scan's cut guard), on the raw samples (what the QA frame scan sees)
    and on ``peak`` (the camera-free local motion) when given. The later of the two distances is kept, since a camera
    move shortly before the end card can measure as strong as the card effect after it."""
    if fps <= 0 or not diffs:
        return None
    back, fwd = (t0, t0) if t0 > 0 else (0.0, 1.0 / fps)
    base = clip_start + t0
    eps = 1e-6
    a = max(0, math.ceil((in_p + back - base) * fps - eps))
    b = min(len(diffs), math.floor((in_p + visible - guard_sec - fwd - base) * fps + eps) + 1)  # still tail
    bp = min(len(diffs), math.floor((in_p + visible - fwd - base) * fps + eps) + 1)  # peak: up to the end card
    if b <= a or bp <= a:
        return None
    seg = diffs[a:b]
    tail = 0
    for x in reversed(seg):
        if x >= static_max:
            break
        tail += 1
    g = min(bp - a - 1, max(0, math.ceil((in_p + cut_guard_sec + back - base) * fps - eps) - a))
    end_t = in_p + visible

    shift = t0 if t0 > 0 else 0.0  # a motion_profile lag pair is read at its earlier frame (the QA convention)

    def before_end(series: list[float]) -> tuple[float, float]:
        part = series[a + g:bp]
        top = max(part)
        k = next(i for i, x in enumerate(part) if x >= peak_share * top - eps)
        return round(end_t - (base + (a + g + k) / fps - shift), 3), top
    dist, top = before_end(diffs)
    if peak and len(peak) == len(diffs):
        dist = max(dist, before_end(peak)[0])
    still = tail / fps if not shift or not tail else min(visible, end_t - (base + (b - tail) / fps - shift))
    return {"peak_before_end_sec": dist, "still_tail_sec": round(still, 3), "peak_motion": round(top, 3),
            "visible_sec": round(visible, 3)}


def closing_kwargs(ca: dict) -> dict:
    """closing_stats keyword arguments of selection.json closing_action."""
    return {"guard_sec": ca.get("edge_guard_sec", 0.0), "peak_share": ca.get("peak_share", 1.0),
            "cut_guard_sec": ca.get("cut_guard_sec", 0.0)}


def closing_ok(st: dict | None, ca: dict, static_max: float) -> bool:
    # min_peak_motion adds a margin over the still threshold: the motion_profile samples and the QA frame scan do not
    # share a scale, and a closing that peaked at 0.452 here was still read as still by QA
    return bool(st) and st["peak_motion"] >= max(static_max, ca.get("min_peak_motion", 0.0)) \
        and st["peak_before_end_sec"] <= ca["peak_before_end_sec"] + 1e-6 \
        and st["still_tail_sec"] <= ca["still_tail_max_sec"] + 1e-6


def covered(s: PlannedSlot, not_counted: list[str]) -> bool:
    """N-8: the slot's stored decisions hold a treatment (not one of ``not_counted``), it has on-screen text, or the
    transition after it is not a plain cut. A slot without decisions counts as bare: the profile recipe is not a
    decision for this clip."""
    if (s.on_screen_text or "").strip():
        return True
    e = s.edit or {}
    if any(isinstance(t, dict) and t.get("tool") not in not_counted for t in e.get("treatments") or []):
        return True
    t = e.get("transition_out")
    return isinstance(t, dict) and t.get("tool") not in (None, "cut")


def comprehension_issues(c: _Ctx, ordered: list[PlannedSlot], wins: list[TextWin], comp: dict) -> None:
    """Render QA N-13 category_by and brand_by, checked at draft time (selection.json n13_comprehension).

    It reads the qa.json naturalness.n13 values and uses the QA module's own matching (qa.category_noun, qa._says by
    prefix_letters), so draft and QA agree. A headline naming the category starts by category_by_sec; the brand is
    in a headline or spoken by brand_by_sec. ``comp`` = {"category": qa.category_noun(...), "brand":
    BRIEF.brand_name, "words": [[word, start, end], ...] (the take's words, else the narration estimate),
    "estimated": bool}; ``wins`` are timed on the same words (the render on-word headline start)."""
    from app.p5_render.qa import _keys, _says

    rule = c.cfg.get("n13_comprehension")
    n13 = load_settings("qa").get("naturalness")["n13"]
    n = n13["prefix_letters"]
    when = "estimated before the take" if comp.get("estimated") else "on the take"
    starts, t = [], 0.0
    for s in ordered:
        starts.append(t)
        t += s.length
    heads = sorted((w.start, (ordered[w.k].on_screen_text or "").replace("*", "")) for w in wins)

    def early(by: float) -> list[int]:
        return [s.index for s, st in zip(ordered, starts, strict=True) if st < by - 1e-6]

    cat = comp.get("category") or {}
    ck = _keys(cat.get("phrase") or "", 1)
    if ck:
        by = float(n13["category_by_sec"])
        first = next((a for a, txt in heads if _says(txt, ck, n)), None)
        if first is None or first > by + 1e-6:
            seen = "no headline names it" if first is None else f"the first headline naming it starts at {first:.2f} s"
            c.add("n13_comprehension", rule["level"], early(by),
                  f"the category '{cat.get('phrase')}' ({cat.get('source')}) must be in a headline that starts by "
                  f"{by:g} s ({seen}, {when}; render N-13 category_by): put it in the headline of a slot that starts "
                  f"by {by:g} s", rule="n13_category_by")
    bk = _keys(comp.get("brand") or "", 1)
    if bk:
        by = float(n13["brand_by_sec"])
        shown = next((a for a, txt in heads if _says(txt, bk, n)), None)
        spoken = next((float(w[1]) for w in comp.get("words") or [] if _says(str(w[0]), bk[:1], n)), None)
        first = min([x for x in (shown, spoken) if x is not None], default=None)
        if first is None or first > by + 1e-6:
            seen = ", ".join(f"{k} at {v:.2f} s" for k, v in (("shown", shown), ("spoken", spoken)) if v is not None)
            c.add("n13_comprehension", rule["level"], early(by),
                  f"the brand '{comp.get('brand')}' must be spoken or in a headline by {by:g} s ({seen or 'neither'}, "
                  f"{when}; render N-13 brand_by): say it in a sentence that starts by then, or put it in an early "
                  "headline", rule="n13_brand_by")


def check_plan(slots: list[PlannedSlot], target_sec: float, category_terms: list[str] | None = None,
               cfg: Settings | None = None, distinct_words: dict[str, float] | None = None,
               end_card: dict | None = None, tcfg: Settings | None = None, concept: dict | None = None,
               text_spec: dict | None = None, vo_words: list | None = None,
               in_use_footage: bool | None = None, comprehension: dict | None = None) -> list[Issue]:
    """``end_card`` ({"enabled", "sec", "min_clip_sec"}, the end card render puts inside the closing; None = no end
    card), ``tcfg`` (text_styles.json) and ``text_spec`` (the creative's resolved text style) are used by the text
    checks; ``concept`` ({"concept", "hook_angle"}) by the hook angle and beat checks."""
    cfg = cfg or load_settings("selection")
    c = _Ctx(cfg, category_terms or [])
    ordered = sorted(slots, key=lambda s: s.index)
    if concept and concept.get("concept"):  # mark the before_after pair (Ç-98; concept_beats.pair_exempt)
        pair = concept_pair([s.role for s in ordered], concept_def(concept["concept"]))
        ordered = with_pair(ordered, pair and (ordered[pair[0]].index, ordered[pair[1]].index))
    by_seq: dict[int, list[PlannedSlot]] = {}
    for s in ordered:
        by_seq.setdefault(s.sequence_index, []).append(s)

    # Rule 1: no valence conflict inside a sequence
    r1 = cfg.get("rule_1_valence")
    for seq, ss in by_seq.items():
        vals = {s.valence for s in ss if s.valence}
        for a, b in r1["conflicting"]:
            if a in vals and b in vals:
                c.add("rule_1_valence", r1["level"], [s.index for s in ss if s.valence in (a, b)],
                      f"sequence {seq + 1} mixes {a} and {b} valence", rule="rule_1")

    # Rule 2: in/out inside the analysed clip
    r2 = cfg.get("rule_2_bounds")
    eps = float(r2["epsilon_sec"])
    for s in ordered:
        if s.in_point < s.clip_start - eps or s.out_point > s.clip_end + eps or s.out_point <= s.in_point:
            c.add("rule_2_bounds", r2["level"], [s.index],
                  f"slot {s.index + 1}: in/out {s.in_point:.2f}–{s.out_point:.2f} s outside clip "
                  f"{s.clip_start:.2f}–{s.clip_end:.2f} s", rule="rule_2")

    r3 = cfg.get("rule_3_jump_cut")
    r5 = cfg.get("rule_5_direction")
    r6 = cfg.get("rule_6_short_slots")
    opposite = {frozenset(p) for p in r5["opposite"]}
    for a, b in zip(ordered, ordered[1:], strict=False):
        # Rule 3: no jump cuts (a long take's window is its own source)
        if same_source(a, b):
            c.add("rule_3_jump_cut", r3["same_source_shot_level"], [a.index, b.index],
                  f"slots {a.index + 1} and {b.index + 1} come from the same source shot", rule="rule_3")
        elif (_tag(a, "scale") and _tag(a, "scale") == _tag(b, "scale") and _tag(a, "camera") == _tag(b, "camera")
              and c.same(_tag(a, "product_part"), _tag(b, "product_part"))):
            c.add("rule_3_jump_cut", r3["same_scale_movement_part_level"], [a.index, b.index],
                  f"slots {a.index + 1} and {b.index + 1} share scale, camera movement and product part", rule="rule_3")
        # Rule 5: opposite movement directions
        da, db = _tag(a, "direction"), _tag(b, "direction")
        if da and db and frozenset((da, db)) in opposite:
            c.add("rule_5_direction", r5["level"], [a.index, b.index],
                  f"slots {a.index + 1} and {b.index + 1} move in opposite directions ({da} → {db})", rule="rule_5")
        # Rule 6: consecutive short slots share a product part, setting or dominant emotion
        if a.length < r6["max_sec"] and b.length < r6["max_sec"]:
            shared = any(
                (a.dominant_emotion and a.dominant_emotion == b.dominant_emotion) if k == "dominant_emotion"
                else c.same(_tag(a, k), _tag(b, k)) for k in r6["share_any_of"])
            if not shared:
                c.add("rule_6_short_slots", r6["level"], [a.index, b.index],
                      f"short slots {a.index + 1} and {b.index + 1} (< {r6['max_sec']:g} s) share no product part, "
                      "setting or dominant emotion", rule="rule_6")

    # Rule 4: scale wide → close, at most one step back per sequence; climax close or detail
    r4 = cfg.get("rule_4_scale")
    order = {s: i for i, s in enumerate(r4["order"])}
    for seq, ss in by_seq.items():
        idx = [(s, order[_tag(s, "scale")]) for s in ss if _tag(s, "scale") in order]
        backs = [b for (_, x), (b, y) in zip(idx, idx[1:], strict=False) if y < x]
        if len(backs) > r4["max_steps_back"]:
            c.add("rule_4_scale", r4["level"], [s.index for s in backs],
                  f"sequence {seq + 1} steps back in shot scale {len(backs)} times", rule="rule_4")
    for s in ordered:
        if s.role == "climax" and _tag(s, "scale") and _tag(s, "scale") not in r4["climax_scales"]:
            c.add("rule_4_scale", r4["level"], [s.index],
                  f"climax slot {s.index + 1} is {_tag(s, 'scale')}, not {' or '.join(r4['climax_scales'])}",
                  rule="rule_4")

    # Plan checks (errors)
    pc = cfg.get("plan_checks")
    hk = cfg.get("hook_in_use") if "hook_in_use" in cfg.items else None
    if hk is not None:
        hook_in_use_issues(c, ordered, hk, in_use_footage)
    for s in ordered:
        if pc["slot_range"] and not (s.min_sec - eps <= s.length <= s.max_sec + eps):
            c.add("plan_checks", pc["level"], [s.index],
                  f"slot {s.index + 1} lasts {s.length:.2f} s, template range {s.min_sec:.2f}–{s.max_sec:.2f} s",
                  rule="check_slot_range")
        if s.role_score < pc["min_role_score"] and not s.pinned:  # a pinned intro/outro is the user's choice
            gated = hk is not None and s.index == ordered[0].index and hook_eligible(s.tags, hk)
            c.add("plan_checks", "warning" if gated else pc["level"], [s.index],
                  f"slot {s.index + 1}: role score {s.role_score:.2f} < {pc['min_role_score']:g}"
                  + (" (allowed: the opening shows the product in use, hook_in_use; the floor applies after that "
                     "gate)" if gated else ""), rule="check_role_score")
    total = sum(s.length for s in ordered)
    tol = float(pc["total_tolerance"])
    if abs(total - target_sec) > tol * target_sec + eps:
        c.add("plan_checks", pc["level"], [s.index for s in ordered],
              f"total {total:.2f} s is outside {target_sec:g} s ± {tol:.0%}", rule="check_total")
    cb_exempt = set(cfg.get("concept_beats")["callback_exempt"]) if "concept_beats" in cfg.items else set()
    if pc["no_clip_twice"]:
        callbacks = {s.index for s in ordered if s.callback_of is not None and "check_clip_twice" in cb_exempt
                     and any(t.index == s.callback_of and t.clip_id == s.clip_id for t in ordered)}
        for clip_id, n in Counter(s.clip_id for s in ordered if s.index not in callbacks).items():
            if n > 1:
                c.add("plan_checks", pc["clip_twice_level"], [s.index for s in ordered if s.clip_id == clip_id],
                      f"clip {clip_id} is used {n} times", rule="check_clip_twice")
    if "concept_beats" in cfg.items:  # a distinct callback never shows the identical shot (Ç-58)
        for s in ordered:
            src = next((t for t in ordered if t.index == s.callback_of), None) if s.callback_distinct else None
            if src is not None and src.clip_id == s.clip_id and s.in_point < src.out_point - 1e-6 \
                    and src.in_point < s.out_point - 1e-6:
                c.add("concept_beats", cfg.get("concept_beats")["callback_window_level"], [src.index, s.index],
                      f"slot {s.index + 1} calls back slot {src.index + 1} with an overlapping window of clip "
                      f"{s.clip_id} ({s.in_point:.2f}-{s.out_point:.2f} s vs {src.in_point:.2f}-{src.out_point:.2f} "
                      "s): show another part of the clip", rule="callback_window")
    if "excluded_spans" in cfg.items:  # R9 / report §3.4: third-party content or a span the user excluded
        for s in ordered:
            hit = overlaps_excluded(s.in_point, s.out_point, s.excluded)
            if hit is not None:
                c.add("excluded_spans", cfg.get("excluded_spans")["level"], [s.index],
                      f"slot {s.index + 1} (clip {s.clip_id}, {s.in_point:.2f}-{s.out_point:.2f} s) overlaps the "
                      f"excluded span {hit[0]:.2f}-{hit[1]:.2f} s of its footage (third-party content or excluded by "
                      "the user); pick a clip outside it", rule="check_excluded_span")
    if "activity_stretch" in cfg.items:  # at most max_slots slots from one stretch of repeated activity
        ac = cfg.get("activity_stretch")
        members: dict[str, list[PlannedSlot]] = {}
        for s in ordered:
            if s.callback_of is None:
                for k in s.stretch:
                    members.setdefault(k, []).append(s)
        for k, ss in members.items():
            if len({s.clip_id for s in ss}) > ac["max_slots"]:
                c.add("activity_stretch", ac["level"], [s.index for s in ss],
                      f"slots {', '.join(str(s.index + 1) for s in ss)} all come from one stretch of the same "
                      f"repeated activity ('{k.split(':', 1)[1]}' in footage {k.split(':', 1)[0]}); use at most "
                      f"{ac['max_slots']} of them and show another moment of the product",
                      rule="check_activity_stretch")
    if "long_footage" in cfg.items:
        groups: dict[int, list[PlannedSlot]] = {}
        for s in ordered:
            if s.dup_group is not None:
                groups.setdefault(s.dup_group, []).append(s)
        for ss in groups.values():
            if len({s.clip_id for s in ss}) > 1 and not (  # a concept pair is not a duplicate (Ç-98)
                    len(ss) == 2 and "check_near_duplicate" in callback_exempt(ss[0], ss[1], cfg)):
                c.add("long_footage", cfg.get("long_footage")["near_dup_level"], [s.index for s in ss],
                      f"slots {', '.join(str(s.index + 1) for s in ss)} show near-duplicate pictures (clips "
                      f"{', '.join(str(s.clip_id) for s in ss)}, one near-duplicate group); keep one of them and "
                      "pick a different moment for the others", rule="check_near_duplicate")
        lf = cfg.get("long_footage")
        tol = lf.get("speech_cut_tolerance_sec", 0.0)
        for s in ordered:
            cut = [f"{name} {t:.2f} s" for name, t in (("starts", s.in_point), ("ends", s.out_point))
                   if s.sentences and any(a + tol < t < b - tol for a, b in s.sentences)]
            if cut and lf.get("speech_cut_level"):
                c.add("long_footage", lf["speech_cut_level"], [s.index],
                      f"slot {s.index + 1} plays the speaker's own sound and {' and '.join(cut)} inside a spoken "
                      "sentence; pick a window of the clip that starts and ends between sentences",
                      rule="check_speech_cut")

    # Editor rules (warnings; Ç-22): hook opens with motion, static shots stay short and never back to back,
    # a product part is not shown twice
    ml = cfg.get("measure_labels")
    h1 = cfg.get("rule_h1_hook_motion")
    hook = next((s for s in ordered if s.role == "hook"), None)
    if hook is not None and hook.measure and not hook.pinned:
        m = hook.measure
        if m["motion_head"] < h1["min_motion_head"]:
            c.add("rule_h1_hook_motion", h1["level"], [hook.index],
                  f"hook slot {hook.index + 1}: little motion in the first {ml['head_sec']:g} s "
                  f"({m['motion_head']:.2f} < {h1['min_motion_head']}); the first frames must stop the scroll",
                  rule="editor_hook_motion")
        if h1["no_dark_lead"] and m.get("dark_lead_sec", 0) > 0:
            c.add("rule_h1_hook_motion", h1["level"], [hook.index],
                  f"hook slot {hook.index + 1} fades in from dark ({m['dark_lead_sec']:.2f} s)",
                  rule="editor_hook_dark")
    p1 = cfg.get("rule_p1_static")
    static = [is_static(s.measure, ml) for s in ordered]
    for s, st in zip(ordered, static, strict=True):
        if st and s.length > p1["max_sec"] + eps:
            c.add("rule_p1_static", p1["level"], [s.index],
                  f"slot {s.index + 1}: static shot lasts {s.length:.2f} s (> {p1['max_sec']:g} s)",
                  rule="editor_static_length")
    for (a, sa), (b, sb) in zip(zip(ordered, static, strict=True), list(zip(ordered, static, strict=True))[1:],
                                strict=False):
        if sa and sb:
            c.add("rule_p1_static", p1["level"], [a.index, b.index],
                  f"slots {a.index + 1} and {b.index + 1} are both static shots", rule="editor_static_pair")
    if "rule_p4_dark_frames" in cfg.items and "dark_share_max" in ml:
        p4 = cfg.get("rule_p4_dark_frames")
        for s in ordered:
            share = mid_dark_share(s.measure)
            if not s.pinned and share > ml["dark_share_max"] + eps:
                c.add("rule_p4_dark_frames", p4["level"], [s.index],
                      f"slot {s.index + 1}: {share:.0%} dark frames inside the window (an in-source screen "
                      f"transition shows as a black flash); pick another candidate or move the in point",
                      rule="editor_dark_frames")
    # Editor rule P5: the same screen. Across a cut the two frames that meet must differ (Table 3.5 rule 3 extended
    # from the source shot to the measured image: error); inside a slot one unchanged screen is not held too long.
    if "rule_p5_same_screen" in cfg.items:
        p5 = cfg.get("rule_p5_same_screen")
        for a, b in zip(ordered, ordered[1:], strict=False):
            dd = p5_cut(a, b, p5)
            if dd is not None:
                c.add("rule_p5_same_screen", p5["adjacent_level"], [a.index, b.index],
                      f"slots {a.index + 1} and {b.index + 1} show the same screen across the cut (visual distance "
                      f"{dd:.1f} < {p5['same_screen_max_dist']:g}); choose a clip that looks different for one of "
                      f"them", rule="editor_same_screen")
        if "same_screen_repeat_dist" in p5:
            for i, a in enumerate(ordered):
                for b in ordered[i + 2:]:
                    dd = p5_again(a, b, p5)
                    if dd is not None and "editor_same_screen_again" not in callback_exempt(a, b, cfg):
                        c.add("rule_p5_same_screen", p5["repeat_level"], [a.index, b.index],
                              f"slots {a.index + 1} and {b.index + 1} show the same screen twice in the video (visual "
                              f"distance {dd:.1f} < {p5['same_screen_repeat_dist']:g}); choose a different screen for "
                              f"one of them", rule="editor_same_screen_again")
        if "same_place_max_df" in p5 and distinct_words:
            for i, a in enumerate(ordered):
                for b in ordered[i + 2:]:
                    hit = p5_place(a, b, p5, distinct_words)
                    if hit is not None and "editor_same_place" not in callback_exempt(a, b, cfg):
                        shared, dd = hit
                        c.add("rule_p5_same_screen", p5["same_place_level"], [a.index, b.index],
                              f"slots {a.index + 1} and {b.index + 1} show the same place twice ('{shared[0]}' in both "
                              f"settings: \"{_tag(a, 'setting')}\" / \"{_tag(b, 'setting')}\", visual distance "
                              f"{dd:.1f}); choose a different place for one of them", rule="editor_same_place")
        for s in ordered:
            hold = (s.measure or {}).get("hold_sec", 0.0)
            if s.pinned or s.role in p5["hold_exempt_roles"] or hold <= p5["max_hold_sec"] + eps:
                continue
            c.add("rule_p5_same_screen", p5["hold_level"], [s.index],
                  f"slot {s.index + 1}: one unchanged screen for {hold:.2f} s (> {p5['max_hold_sec']:g} s); choose a "
                  f"candidate with change on screen or a shorter hold", rule="editor_screen_hold")
    p2 = cfg.get("rule_p2_repetition")
    for k in p2["keys"]:
        for i, a in enumerate(ordered):
            for b in ordered[i + 2:]:
                if c.same(_tag(a, k), _tag(b, k)) and "editor_repetition" not in callback_exempt(a, b, cfg):
                    c.add("rule_p2_repetition", p2["level"], [a.index, b.index],
                          f"slots {a.index + 1} and {b.index + 1} show the same {k.replace('_', ' ')} "
                          f"({_tag(a, k)})", rule="editor_repetition")

    # Editor rule P3: a pattern interrupt every few seconds. A slot longer than max_sec without an interrupting
    # treatment holds one image too long; slots without edit decisions follow the render recipe and are not judged.
    if "rule_p3_pattern_interrupt" in cfg.items:
        p3 = cfg.get("rule_p3_pattern_interrupt")
        for s in ordered:
            if s.role in p3["exempt_roles"] or s.pinned or s.edit is None or s.length <= p3["max_sec"] + eps:
                continue
            tools = {t.get("tool") for t in (s.edit.get("treatments") or []) if isinstance(t, dict)}
            if not tools & set(p3["interrupt_tools"]):
                c.add("rule_p3_pattern_interrupt", p3["level"], [s.index],
                      f"slot {s.index + 1}: {s.length:.2f} s without a pattern interrupt (> {p3['max_sec']:g} s); "
                      f"cut it shorter, or if this slot is a story beat add one of {p3['interrupt_tools']} with "
                      "its purpose (clean is the default)", rule="editor_pattern_interrupt")

    # Story beats (edit_tools.json accents): an accent of the model must name a purpose that fits the code-computed
    # position and lists the tool as a device; more than the video maximum is reported. The render keeps or drops
    # accents deterministically, so these are informative warnings (no correction round).
    if "rule_accent_purpose" in cfg.items:
        accent_issues(c, ordered, cfg.get("rule_accent_purpose"))

    # R8: a model-written edit rationale must describe the slot's clip. After a clip replacement (UC11) the kept
    # rationale still explains the old clip until the editor rewrites it.
    if "rule_edit_rationale_stale" in cfg.items:
        rs = cfg.get("rule_edit_rationale_stale")
        for s in ordered:
            e = s.edit or {}
            if (e.get("source") == "model" and e.get("rationale") and s.rationale_for_clip is not None
                    and s.rationale_for_clip != s.clip_id):
                c.add("rule_edit_rationale_stale", rs["level"], [s.index],
                      f"slot {s.index + 1}: the edit rationale was written by the model for clip "
                      f"{s.rationale_for_clip}, but the slot now holds clip {s.clip_id}; rewrite it for this clip",
                      rule="edit_rationale_stale")

    # N-8 (G5): enough slots carry an accent, a headline or a non-cut transition
    if "edit_coverage" in cfg.items and any(s.edit is not None for s in ordered):
        ec_cfg = cfg.get("edit_coverage")
        bare = [s.index for s in ordered if not covered(s, ec_cfg["not_counted"])]
        share = 1 - len(bare) / len(ordered)
        if share < ec_cfg["min_share"] - 1e-9:
            c.add("edit_coverage", ec_cfg["level"], bare,
                  f"only {share:.0%} of the slots carry a treatment, a headline or a non-cut transition (at least "
                  f"{ec_cfg['min_share']:.0%}); slots {[i + 1 for i in bare]} have none", rule="edit_coverage")

    # Selection priority: story coherence (shown as warning)
    sc = cfg.get("story_coherence")
    for seq, ss in by_seq.items():
        if len(ss) < 2:
            continue
        best = 0
        for k in sc["keys"]:
            for s in ss:
                best = max(best, sum(1 for t in ss if c.same(_tag(s, k), _tag(t, k))))
        if best / len(ss) < sc["min_share"]:
            c.add("story_coherence", "warning", [s.index for s in ss],
                  f"sequence {seq + 1}: fewer than {sc['min_share']:.0%} of the clips share a product part or setting",
                  rule="priority_story_coherence")

    # On-screen text (R9 claims, readability)
    terms = [t.lower() for t in cfg.get("claim_terms")]
    max_chars = cfg.get("text_max_chars")
    for s in ordered:
        t = (s.on_screen_text or "").lower()
        if not t:
            continue
        hit = [w for w in terms if re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", t)]
        if hit:
            c.add("claim_terms", "warning", [s.index],
                  f"slot {s.index + 1}: on-screen text contains claim term(s) {hit}; confirm the claim is verified",
                  rule="r9_claim")
        if len(s.on_screen_text or "") > max_chars and "headline_rules" not in cfg.items:
            c.add("text_max_chars", "warning", [s.index],
                  f"slot {s.index + 1}: on-screen text has {len(s.on_screen_text or '')} characters (> {max_chars})",
                  rule="text_length")
    if "headline_rules" in cfg.items:
        headline_issues(c, ordered, cfg.get("headline_rules"), text_spec)
    if "long_shot_change" in cfg.items:
        long_shot_issues(c, ordered, cfg.get("long_shot_change"))
    if "story_continuity" in cfg.items:
        story_issues(c, ordered, cfg.get("story_continuity"), (concept or {}).get("concept"))
    if "text_reading_time" in cfg.items:
        tcfg = tcfg or load_settings("text_styles")
        wins = text_windows(ordered, end_card, tcfg, cfg, text_spec, vo_words)
        text_time_issues(c, ordered, cfg.get("text_reading_time"), tcfg, end_card, wins)
        text_space_issues(c, ordered, wins, end_card)
        if "text_on_word" in cfg.items:
            on_word_issues(c, ordered, wins, cfg.get("text_on_word"))
        if comprehension and "n13_comprehension" in cfg.items:
            cw = wins if not comprehension.get("estimated") else text_windows(
                ordered, end_card, tcfg, cfg, text_spec, comprehension.get("words"))
            comprehension_issues(c, ordered, cw, comprehension)

    # Concept hook angle and beats (PQ-2, PQ-4)
    if concept and concept.get("concept"):
        if "hook_angles" in cfg.items:
            hook_angle_issues(c, ordered, concept.get("hook_angle"))
        cdef = concept_def(concept["concept"]) or {}
        if "concept_beats" in cfg.items:
            beat_issues(c, ordered, cdef.get("text_roles"))
        if "concept_rules" in cfg.items:  # pairs, steps, options, role filters, text roles
            concept_issues(c, ordered, cdef)

    # PQ-13: no dark window; PQ-8: action just before the end card
    if "dark_clip" in cfg.items:
        dc = cfg.get("dark_clip")
        for s in ordered:
            lu = (s.measure or {}).get("luma_med")
            if not s.pinned and lu is not None and lu < ml["dark_max"]:
                c.add("dark_clip", dc["level"], [s.index],
                      f"slot {s.index + 1}: the window is dark (median brightness {lu:.2f} < {ml['dark_max']:g}); "
                      "choose a brighter candidate", rule="dark_clip")
    if "still_window" in cfg.items:  # PQ-7 no_still
        sw = cfg.get("still_window")
        for s in ordered:
            if not s.pinned and s.still_sec is not None and s.still_sec > sw["max_still_sec"] + 1e-6:
                c.add("still_window", sw["level"], [s.index],
                      f"slot {s.index + 1} ({s.role}): the window holds still for {s.still_sec:.1f} s (at most "
                      f"{sw['max_still_sec']:g} s); choose a moment of play or another candidate", rule="still_window")
    if "closing_action" in cfg.items and ordered:
        ca, last = cfg.get("closing_action"), ordered[-1]
        f = last.fit
        if last.role == "closing" and f and not last.pinned and not closing_ok(f, ca, ml["static_max"]):
            c.add("closing_action", ca["level"], [last.index],
                  f"slot {last.index + 1} (closing): the strongest motion is {f['peak_before_end_sec']:.2f} s before "
                  f"the end of its visible part (at most {ca['peak_before_end_sec']:g} s) and it ends with "
                  f"{f['still_tail_sec']:.2f} s of stillness (at most {ca["still_tail_max_sec"]:g} s); choose a "
                  "candidate with action right before the end card", rule="closing_action")

    # UI panels: at most max_per_creative (a still panel narrows the shared picture area of the whole video)
    if "ui_panel_max" in cfg.items:
        um = cfg.get("ui_panel_max")
        panels = counted_panels(ordered, cfg)
        if len(panels) > um["max_per_creative"]:
            c.add("ui_panel_max", um["level"], panels,
                  f"slots {[i + 1 for i in panels]} are still UI or text panels; at most {um['max_per_creative']} "
                  "per creative: choose a moment of play for the others", rule="ui_panel_max")
    return c.issues


def issue_levels(cfg: Settings | None = None) -> dict:
    """selection.json issue_levels: which levels block approval and which go back
    to the model in a build's correction rounds (advisory_retry: retried, never blocking; warning: neither)."""
    return (cfg or load_settings("selection")).get("issue_levels")


def blocks(level: str, cfg: Settings | None = None) -> bool:
    return level in issue_levels(cfg)["blocking"]


def retried(level: str, cfg: Settings | None = None) -> bool:
    return level in issue_levels(cfg)["retried"]


def advises(level: str, cfg: Settings | None = None) -> bool:
    """A recommendation the plan list counts (issue_levels.advisory): advisory_retry and warning."""
    return level in issue_levels(cfg)["advisory"]


def errors(issues: list[Issue], cfg: Settings | None = None) -> list[Issue]:
    """The issues that block approval (issue_levels.blocking)."""
    return [i for i in issues if blocks(i.level, cfg)]


def retry_issues(issues: list[Issue], cfg: Settings | None = None) -> list[Issue]:
    """The issues a build sends back to the model (issue_levels.retried): the blocking ones and advisory_retry."""
    return [i for i in issues if retried(i.level, cfg)]
